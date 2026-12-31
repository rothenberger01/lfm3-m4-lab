"""One serial request stream. Reuse exactly one token-aligned prompt prefix.
Only the committed input state can survive. Draft errors never authorize output."""
import time
from ring import V2,module
import numpy as np
import mlx.core as mx
from engine import create_attention_mask,Context,TAPS,greedy
from prompt_ops import chunk,options,stage
from metal_graph import bits
from process_metrics import memory,state
from slices import cut,copy_state,source_size,pieces
clone=module(V2/"prefix_cache.py","_clone_lfm").clone
BLOCK=2048
def clock():
    return time.perf_counter_ns()/1e6
class Stream:
    early_prefix=False
    def __init__(self,q,grain=0,backup=False,anchor=None):
        self.q=q
        if grain and not q.v.proposer[0]:raise ValueError("Sub-chunks require a bounded draft")
        self.grain=grain
        self.use_backup=backup
        self.anchor=anchor
        assert q.a.native_tail and q.v.m==8 and q.v.device and not q.v.device.blend and not q.d.window
        self.original=q.finish_prompt
        self.reset=q.v.device.reset
        self.flags=options(q.a.prompt_ops)
        self.busy=False
        self.current=None
        self.arrival=None
        self.clear()
    def clear(self):
        self.snapshot=None
        self.draft_snapshot=None
        self.backup=self.draft_backup=None
        self.q.v.skip=0
    def point(self,pos,dual=True):
        aligned,profile=cut(pos,self.grain if dual else 0,self.early_prefix)
        if profile and self.anchor is not None:
            # Keep questions with different lengths on a common stable cut
            # inside their shared document, never beyond the current cut.
            base=profile[0]
            candidate=min(aligned,self.anchor//self.grain*self.grain)
            if candidate>=base+128:aligned=candidate
            else:aligned,profile=base,None
        return aligned,profile
    def compute(self,prompt):
        q=self.q
        h=q.lm.model
        pos=len(prompt)-1
        aligned,profile=self.point(pos,self.dual)
        backup=profile[0] if self.use_backup and profile else 0
        self.step["backup"]=backup
        ready=0
        early=None
        for main,draft in ((self.snapshot,self.draft_snapshot),(self.backup,self.draft_backup)):
            if main is None:continue
            ids,cache,taps,prev=main
            usable=prev is None or (profile==prev and len(ids)==aligned)
            if usable and len(ids)<=aligned and ids==tuple(prompt[:len(ids)]):
                self.snapshot,self.draft_snapshot=main,draft
                ready=len(ids)
                cache=[copy_state(c,clone)for c in cache]
                taps=[seq.copy() for seq in taps]if not self.dual else [[] for _ in TAPS]
                break
        if ready==0:
            self.clear()
            cache=q.lm.make_cache()
            taps=[[] for _ in TAPS]
        sparse=None
        if self.dual and q.v.proposer[0]:
            from draftwindow import Taps
            sparse=Taps(len(prompt),aligned,ready,*q.v.proposer,backup)
        def feed(part,start):
            z=h.embed_tokens(mx.array([part]))
            masks=dict(conv=None,full_attention=create_attention_mask(z,cache[h.fa_idx]),
                       sliding_attention=create_attention_mask(z,cache[h.swa_idx],window_size=256))
            whole=min(BLOCK,pos-start//BLOCK*BLOCK)
            with source_size(whole,len(part)):chunk(h,z,cache,masks,taps,self.flags)
            mx.eval([c.state for c in cache],taps)
            if sparse is not None:
                sparse.add(start,len(part),[x[0] for x in taps])
                for x in taps:x.clear()
        self.step.update(reused=ready,saved=aligned,draft_reused=(ready if self.dual else 0))
        def local_checkpoint():
            # Keep only convolution and rotating-cache values now. The six
            # full histories below will alias slices of the finer snapshot.
            return [None if layer.layer_type=="full_attention" else copy_state(c,clone)
                    for layer,c in zip(h.layers,cache,strict=True)]
        if backup and backup==ready:early=local_checkpoint()
        for i,j in pieces(ready,aligned):
            feed(prompt[i:j],i)
            if j==backup:early=local_checkpoint()
        if aligned>ready:
            saved=[copy_state(c,clone)for c in cache]
            mx.eval([c.state for c in saved])
            # When both states are retained, no five large feature arrays are
            # held here. A miss or early stop invalidates both together.
            self.snapshot=(tuple(prompt[:aligned]),saved,None if self.dual else [x.copy()for x in taps],profile)
        if not backup:self.backup=None
        elif early is not None:
            from mlx_lm.models.cache import KVCache
            small=[]
            for c,v in zip(self.snapshot[1],early,strict=True):
                if v is None:
                    assert type(c)is KVCache
                    v=KVCache.from_state((c.keys[:,:,:backup],c.values[:,:,:backup],backup))
                small.append(v)
            mx.eval([c.state for c in small])
            self.backup=(tuple(prompt[:backup]),small,None,None)
        elif self.use_backup:assert self.backup and len(self.backup[0])==backup
        if pos>aligned:feed(prompt[aligned:pos],aligned)
        ctx=Context()
        ctx.origin=pos-min(256,cache[h.swa_idx]._idx)
        for l,c in zip(h.layers,cache,strict=True):
            if l.layer_type=="conv":ctx.append(c[0])
            elif l.layer_type=="sliding_attention":ctx.append((c._temporal_order(c.keys),c._temporal_order(c.values)))
            else:ctx.append(c.keys_and_values())
        prefix=[mx.concatenate(a,axis=1)for a in taps]if taps[0]else None
        stage(ctx,prefix or [])
        return ctx,sparse if sparse is not None else prefix
    def finish(self,prompt):
        q=self.q;v=q.v;pos=len(prompt)-1
        if pos<(160 if self.early_prefix else BLOCK):
            self.clear()
            return self.original(prompt)
        t=clock();ctx,taps=self.compute(prompt)
        self.step["model_ms"]=clock()-t
        t=clock()
        v.skip=self.step["reused"] if self.dual else 0
        try:v.reset(ctx,pos)
        finally:v.skip=0
        self.step["reset_ms"]=clock()-t
        del ctx
        v.prepare(prompt[-1],pos,[])
        v.inputs[:]=prompt[-1];v.positions[:]=pos
        v.anc[:,0]=1;v.anc[:,1]=np.arange(v.m)
        v.anc7[:,:6]=np.arange(6);v.anc7[:,6]=6+np.arange(v.m)
        v.g.run("embed","advance")
        if np.isfinite(v.maxima[0])and v.maxima[0]>8:first=int(v.answers[0])
        else:
            logits=mx.array(v.g.view(v.logits,np.uint16,(v.m,128000))[0:1]).view(mx.bfloat16)
            first=int(greedy(logits).item())
        if not 0<=first<128000:raise ArithmeticError(first)
        tail=mx.array(v.features[0].copy()).view(mx.bfloat16).reshape(5,1,1,2048)
        if hasattr(taps,"select"):taps.add(pos,1,list(tail))
        else:taps=[mx.concatenate([a,tail[i]],axis=1) for i,a in enumerate(taps)] if taps else list(tail)
        v.prepare(first,pos+1,[0])
        v.g.run("commit","draft_ctx")
        return first,None,taps
    def draft(self,d,taps):
        start=clock();n=self.length
        old=self.step["draft_reused"]
        if self.q.v.proposer[0]:
            from draftwindow import reset as reset_window
            reset_window(self,d,taps)
        elif not old:
            self.reset(d,taps)
        else:
            assert old%2048==0 and all(x.shape[1]==n-old for x in taps)
            dev=self.q.v.device
            s=d.new_state()
            s.offset=old
            d.commit(s,taps)
            mx.eval(s.keys,s.values)
            assert s.offset==n and s.keys.shape[2]==n-old
            for buf,arr in ((dev.k,s.keys),(dev.val,s.values)):
                dev.g.view(buf,np.float16,(5,4,self.q.v.cap,128))[:,:,old:n]=bits(arr)
        self.step["draft_ms"]=clock()-start
        self.drafted=True
    def _run(self,c,mode):
        assert not self.busy and mode in ("cold","target","dual")
        assert 2<=c["cap"]<=4096 and len(c["tokens"])+c["cap"]<=self.q.v.cap-16
        q=self.q
        self.length=len(c["tokens"])
        self.step=dict(reused=0,saved=0,draft_reused=0,draft_ms=0.,model_ms=None,reset_ms=None)
        self.dual=mode=="dual";self.drafted=False;self.busy=True
        if mode!=self.current or mode=="cold":self.clear()
        self.current=mode
        if mode!="cold":q.finish_prompt=self.finish
        q.v.device.reset=self.draft
        q.v.advance.regs[3]=0
        try:
            start=clock()
            out,ttft,_,info=q.execute({"tokens":c["tokens"],"tools":c.get("tools")},c["cap"])
            elapsed=clock()-start
            if not self.drafted or info.get("conservative_fallback"):self.clear()
        except BaseException:
            self.clear()
            raise
        finally:
            if mode!="cold":del q.finish_prompt
            del q.v.device.reset
            self.busy=False
        n=len(out)
        # q.execute pre-encodes before the internal TTFT timer. 'outer_first'
        # includes that time via the actual first on_tokens callback below.
        first=self.arrival-start if self.arrival is not None else ttft*1000.
        assert 0<first<elapsed
        return dict(id=c["id"],mode=mode,input_hash=c["input_hash"],nt=self.length,
            n=n,ids=out,eos=out[-1]==124900,accepted=info["accepted"],
            fallback=info.get("conservative_fallback",False),inner_ttft_ms=ttft*1000,
            ttft_ms=first,total_ms=elapsed,after_tps=1000*(n-1)/(elapsed-first),thermal=state(),
            **self.step,**memory())
    def ask(self,c,mode="dual"):
        self.arrival=None
        def notify(tokens):
            if self.arrival is None:self.arrival=clock()
        assert self.q.on_tokens is None
        self.q.on_tokens=notify
        try:return self._run(c,mode)
        finally:self.q.on_tokens=None
