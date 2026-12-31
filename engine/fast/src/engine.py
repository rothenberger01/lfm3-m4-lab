"""LFM3-1.7B affine 4-bit verifier with transactional convolution and attention caches."""
from __future__ import annotations
from time import perf_counter as clock
from functools import lru_cache
import os
import mlx.core as mx
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.common import swiglu
import qmetal as qm
from drafter import DSpark,DFlash2,TAPS,greedy_path
from lookup import Lookup,ToolGrammar
from guarded import guarded,colnorm
from qkpack import qkpack

@lru_cache(maxsize=2)
def frequencies(policy,modelpath):
    import numpy as np
    if policy=="freq": return os.environ["FREQ"]
    from pathlib import Path
    f=np.load(os.environ["FREQ"],allow_pickle=False).astype("float64")
    path=Path(os.environ["MW"])/"cyrillic.json"
    if path.is_file() and os.environ.get("LFM4_PORTABLE_LOAD")!="1":
        import json,zlib,hashlib,base64
        bitmap=json.loads(path.read_text())
        with (Path(modelpath)/"tokenizer.json").open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        if digest==bitmap["tokenizer"] and bitmap["length"]==124893:
            raw=zlib.decompress(base64.b64decode(bitmap["bitmap_zlib_base64"],validate=True))
            if hashlib.sha256(raw).hexdigest()!=bitmap["raw_sha256"]:
                raise ValueError("Cyrillic bitmap checksum failed")
            mask=np.unpackbits(np.frombuffer(raw,dtype="u1"),count=124893)
            if mask.sum()!=bitmap["marked"]:raise ValueError("Invalid alphabet bitmap")
            f[:len(mask)]+=mask.astype("float64")*10.
            return f
    from tokenizers import Tokenizer
    import re
    vocab=Tokenizer.from_file(str(modelpath)+"/tokenizer.json")
    # Include every token containing Cyrillic and byte fragments that start D0/D1.
    for i in range(124893):
        text=vocab.decode([i])
        if re.search("[\u0400-\u04ff]",text) or (vocab.id_to_token(i) or "").endswith(("Ð","Ñ")):
            f[i]+=10.
    return f


def weights(p):
    return p.weight,p.scales,p.biases

def layer_weights(layer):
    if layer.is_attention_layer:
        att=layer.self_attn
        w0=qm.join(*[weights(p) for p in (att.q_proj,att.k_proj,att.v_proj,att.gate_proj)])
        w1=weights(att.o_proj)
    else:
        w0,w1=weights(layer.conv.in_proj),weights(layer.conv.out_proj)
    ff=layer.feed_forward
    return [w0,w1,qm.join(weights(ff.w1),weights(ff.w3)),weights(ff.w2)]

def greedy(logits):
    # Match mlx_lm.generate.generate_step, including BF16 log-softmax rounding.
    # The official generator reduces the entire [1,V] array. Reducing an
    # [M,V] batch by row can select a different reduction kernel in MLX.
    rows=logits.reshape(-1,logits.shape[-1])
    def pick(r):
        return mx.argmax(r-mx.logsumexp(r,keepdims=True),axis=-1)
    if rows.shape[0]==1:return pick(rows).reshape(logits.shape[:-1])
    return mx.concatenate([pick(rows[i:i+1]) for i in range(rows.shape[0])]).reshape(logits.shape[:-1])

class Context(list):
    """Chronological caches plus the phase of the MLX rotating cache."""
    origin=0

def prefill_steps(lm,prompt,need_taps=True,include_tail=True,prefix_flags=frozenset()):
    """Construct the same causal chunks as MLX-LM. Optionally leave the
    final input token to the native verifier instead of a second Q4 unpack."""
    model=lm.model
    cache=lm.make_cache()
    taps=[[] for _ in TAPS]
    z=None
    if not prompt:raise ValueError("Empty prompt")
    if prefix_flags and include_tail:raise ValueError("Do not modify the reference path")
    accelerated=bool(prefix_flags-{"stage","top"})
    parts=[prompt[i:min(len(prompt)-1,i+2048)] for i in range(0,len(prompt)-1,2048)]
    for part in parts+([prompt[-1:]] if include_tail else []):
        if not part:continue
        h=model.embed_tokens(mx.array([part]))
        masks={"conv":None,
               "full_attention":create_attention_mask(h,cache[model.fa_idx]),
               "sliding_attention":create_attention_mask(h,cache[model.swa_idx],window_size=256)}
        if accelerated:
            from prompt_ops import chunk
            h=chunk(model,h,cache,masks,taps if need_taps else None,prefix_flags)
        else:
            for i,(layer,c) in enumerate(zip(model.layers,cache)):
                h=layer(h,masks[layer.layer_type],cache=c)
                if need_taps and i in TAPS:taps[TAPS.index(i)].append(h)
        z=h
        if len(part)>1:mx.eval([c.state for c in cache],taps)
    if include_tail:
        logits=model.embed_tokens.as_linear(model.embedding_norm(z))
        first=greedy(logits)
        mx.eval(first)
    else:
        if len(prompt)<2:raise ValueError("The native tail requires a nonempty prefix")
        first=None
    ctx=Context()
    # When concatenation generated a cache longer than the rotating
    # window, the *next* one-token MLX update trims it immediately before
    # writing slot zero. A partial final chunk may have rotated already.
    ctx.origin=(len(prompt) if include_tail else len(prompt)-1)-min(256,cache[model.swa_idx]._idx)
    for layer,c in zip(model.layers,cache):
        if layer.layer_type=='conv':ctx.append(c[0])
        elif layer.layer_type=='sliding_attention':ctx.append((c._temporal_order(c.keys),c._temporal_order(c.values)))
        else:ctx.append(c.keys_and_values())
    return (first.item() if first is not None else None),ctx,[mx.concatenate(t,axis=1) for t in taps] if need_taps else []

def prefill(lm,prompt,need_taps=True):
    """Public MLX-LM prefill with its last-token split."""
    return prefill_steps(lm,prompt,need_taps,True)

def row_paths(tree):
    # Materialize Q-row ancestors in increasing depth order. Shape matches qm.attention.
    return mx.concatenate([(tree.depths[:,None]+1).astype(mx.uint32),
                           mx.argsort(mx.where(tree.mask,mx.arange(tree.mask.shape[0]),1000),axis=1).astype(mx.uint32)],axis=1)

class Target:
    @staticmethod
    def pack_mode(mode): return mode.startswith(('mma','magic'))
    def __init__(self,model,mode,*,stream_weights=False):
        self.model=model.model
        self.mode=mode
        self.guard=mode.startswith('guard')
        self.ring=self.guard or mode in ('strict','qmv','qmv4','qmv1','quad','pair','quad_sum','pair_sum','guard')
        self.exact=self.ring
        self.fuse='sand' in mode or self.ring or self.pack_mode(mode)
        self.gqa=mode not in ('mlx','base','plain')
        self.pack=mode.startswith(('mma','magic'))
        self.p=[]
        self.norms={}
        if stream_weights:
            if not mode.startswith(("burst","foldz","envelope","pair12","dict","blend","duet","af16")):raise ValueError("Streaming requires static prepacking")
            # One-use iterator. No list of all 24 concatenated gate and up
            # tensors survives construction of the native packed layers.
            self.p=map(layer_weights,self.model.layers)
        for layer in (() if stream_weights else self.model.layers):
            w0,w1,w2,w3=layer_weights(layer)
            ff=layer.feed_forward
            if self.pack:
                ws=[qm.pack(*w0),qm.pack(*w1),qm.pack_swiglu(weights(ff.w1),weights(ff.w3)),qm.pack(*w3)]
            else:ws=[w0,w1,w2,w3]
            if self.guard:
                for w in ws: self._norm(w)
            self.p.append(ws)
            mx.eval(ws)
        self.head=weights(self.model.embed_tokens)
        if self.pack:self.head=qm.pack(*self.head)
        mx.eval(self.head)
        if self.guard:
            self._norm(self.head)
            self.band=int(mode[5:] or 4)
            mx.clear_cache()

    def _norm(self,w):
        n=w[0].shape[0]
        ns=[]
        for i in range(0,n,8192):
            ns.append(colnorm(tuple(t[i:i+8192] for t in w)))
            mx.eval(ns[-1])
        self.norms[id(w)]=mx.concatenate(ns)
        mx.eval(self.norms[id(w)])


    def project(self,x,w,gated=False):
        if self.mode.startswith(("pair","quad")):
            return qm.qlinear(x,*w,mode=self.mode,gated=gated)
        if self.pack:
            y=qm.qlinear(x,w,mode=self.mode.split('-')[0],split=4,bn=16,gated=gated)
            return y
        if self.guard and x.shape[1]>1:
            y=guarded(x,w,self.norms[id(w)],band=self.band)[0]
        elif self.exact and x.shape[1]>1:
            y=qm.qlinear(x,*w,mode="qmv",rows=int(self.mode[-1]) if self.mode[-1].isdigit() else 2)
        else:
            y=mx.quantized_matmul(x,*w,transpose=True,group_size=64,bits=4)
        if gated:
            a,b=mx.split(y,2,axis=-1)
            y=swiglu(a,b)
        return y

    def step(self,tokens,pos,ctx,tree=None,need_taps=True):
        m=tokens.shape[1]
        if m>16:raise ValueError("M must fit a 16-row verifier")
        h=self.model.embed_tokens(tokens)
        x=self.model.layers[0].operator_norm(h)
        states=[]; taps=[]
        if tree is not None:
            absolute=tree.depths.astype(mx.int32)+pos
            paths=row_paths(tree) if self.gqa else None
        for i,(layer,p,old) in enumerate(zip(self.model.layers,self.p,ctx)):
            proj=self.project(x,p[0])
            if layer.is_attention_layer:
                a=layer.self_attn
                sw=layer.layer_type=="sliding_attention"
                hist=min(pos,255) if sw else pos
                q,k,v,g=qkpack(proj,a.q_norm.weight,a.k_norm.weight,old[0][:,:,-hist:,:],old[1][:,:,-hist:,:],
                             positions=pos if tree is None else absolute,
                             freqs=None if sw else a.rope._freqs)
                states.append((k,v))
                if self.gqa:
                    z=qm.attention(q,k,v,g,window=256 if sw else 0,paths=paths if tree is not None else None,ring_idx=(pos-self.origin)%256 if sw else None,dual=m>=8)
                else:
                    if tree is None:
                        mask="causal" if m>1 else None
                        if sw and hist+m>256:
                            d=hist+mx.arange(m)[:,None]-mx.arange(hist+m)[None,:]
                            mask=(d>=0)&(d<256)
                    else:
                        prefix=mx.broadcast_to(mx.ones((1,hist),mx.bool_),(m,hist))
                        if sw:prefix=mx.arange(hist)[None,:]>hist+tree.depths[:,None]-256
                        mask=mx.concatenate([prefix,tree.mask],axis=1)
                    z=mx.fast.scaled_dot_product_attention(q.transpose(0,2,1,3),k,v,scale=128**-.5,mask=mask)
                    z=(z.transpose(0,2,1,3)*mx.sigmoid(g)[...,None]).reshape(1,m,2048)
            else:
                z,st=qm.conv7(proj,layer.conv.conv.weight,old,tree.paths if tree is not None else None)
                states.append(st)
            r=self.project(z,p[1])
            if self.fuse:
                h,x=qm.sandwich(r,h,layer.post_operator_norm.weight,layer.ffn_norm.weight)
            else:
                h=h+layer.post_operator_norm(r)
                x=layer.ffn_norm(h)
            y=self.project(x,p[2],gated=True)
            r=self.project(y,p[3])
            post=self.model.layers[i+1].operator_norm if i<23 else self.model.embedding_norm
            if self.fuse:
                h,x=qm.sandwich(r,h,layer.post_ffn_norm.weight,post.weight)
            else:
                h=h+layer.post_ffn_norm(r)
                x=post(h)
            if need_taps and i in TAPS:taps.append(h)
        logits=self.project(x,self.head)
        return greedy(logits),states,taps

    @staticmethod
    def commit(states,m,rows,tree=None):
        n=len(rows)
        simple=rows==list(range(n))
        if not simple:idx=mx.array(rows)
        out=[]
        for st in states:
            if isinstance(st,tuple):
                if simple:
                    out.append(tuple(a[:,:,:a.shape[2]-m+n] for a in st))
                else:
                    out.append(tuple(mx.concatenate([a[:,:,:-m],mx.take(a[:,:, -m:],idx,axis=2)],axis=2) for a in st))
            elif simple:
                out.append(st[:,n:n+6,:])
            else:
                out.append(mx.take(st,tree.paths[rows[-1],1:],axis=1))
        return out

class Engine:
    def __init__(self,model,a,tokenizer=None):
        self.a=a; self.lm=model; self.tok=tokenizer
        self.target=Target(model,a.mode if not a.strict else "strict")
        self.d=None
        draft=a.draft if a.engine=='spec' else 'none'
        if draft not in ["none","lookup"]:
            cls=DFlash2 if draft in ('df','dual') else DSpark
            path=os.environ['DFLASH'] if cls is DFlash2 else os.environ['DSPARK']
            if draft=='dsq':path=os.environ["DSPARK_GGUF"]
            self.d=cls(path,model.model.embed_tokens,freq=frequencies(a.vocab_policy,a.model),vocab=a.vocab,topk=a.k,window=a.limit_draft)
        self.lookup=draft in ("lookup","mix","dual")
        if self.d is not None and not (2<=a.block<=self.d.max_n+1):raise ValueError("Bad draft width")

    def execute(self,case,cap):
        a,d=self.a,self.d
        prompt=case['tokens']; pos=len(prompt)
        start=clock()
        first,ctx,taps=prefill(self.lm,prompt,d is not None)
        self.target.origin=ctx.origin
        ids=[first]
        ttft=clock()-start
        s=d.new_state() if d is not None else None
        lookup=Lookup(prompt+ids) if self.lookup else None
        grammar=ToolGrammar(case['tools'],lambda text:self.tok.encode(text,add_special_tokens=False)) if self.lookup and self.tok and case.get("tools") else None
        trace=[]; counts=[]; sources={}; proposed=0; draft_ms=[]; verify_ms=[]
        rows=None
        while len(ids)<cap and ids[-1]!=124900:
            t0=clock()
            tree=None
            root=ids[-1]
            if d:
                d.commit(s,taps,rows=rows)
                assert s.offset==pos
            width=a.block-1
            tail,match=lookup.propose(width) if lookup else ([],0)
            hint=grammar.propose(lookup.ids,width) if grammar else []
            if hint and (not tail or match<4):tail,match=hint,5
            if tail and (not d or match>=5):
                src="lookup"; tokens=mx.array([[root]+tail])
            elif d:
                src=a.draft
                if a.tree:
                    tree=d.tree(root,s,n=width,nodes=a.tree,temperature=a.temp)
                    tokens=tree.tokens
                else:
                    dra=d.propose(root,s,n=width)
                    tokens=mx.concatenate([mx.array([[root]]),dra],axis=1)
            else:
                src="ar"; tokens=mx.array([[root]])
            if a.profile:mx.eval(tokens); mx.synchronize()
            t1=clock()
            answer,newctx,taps=self.target.step(tokens,pos,ctx,tree,d is not None)
            m=tokens.shape[1]
            mx.eval(answer,tokens,newctx,taps)
            pred=answer.tolist()[0]
            inp=tokens.tolist()[0]
            parents=tree.parents.tolist() if tree is not None else list(range(-1,m-1))
            rows,out=greedy_path(inp,parents,pred,limit=cap-len(ids),eos=124900)
            n=len(out)
            ctx=self.target.commit(newctx,m,rows,tree)
            if rows==list(range(n)):
                taps=[t[:,:n] for t in taps]
                row_commit=None
            else:row_commit=rows
            if lookup:lookup.extend(out)
            if a.trace:trace.append(dict(src=src,pos=pos,ids=inp,parents=parents,pred=pred,accepted=rows))
            rows=row_commit
            ids.extend(out); pos+=n; proposed+=m
            counts.append(n)
            stat=sources.setdefault(src,[0,0]);stat[0]+=1;stat[1]+=n
            if a.profile:
                draft_ms.append(1e3*(t1-t0))
                verify_ms.append(1e3*(clock()-t1))
        total=clock()-start
        return ids,ttft,total,dict(passes=len(counts),accepted_mean=sum(counts)/max(1,len(counts)),accepted=counts,
            sources=sources,verified_rows=proposed,draft_ms=draft_ms,verify_ms=verify_ms,trace=trace)
