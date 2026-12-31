"""One in-memory checkpoint at an original 2048-token prefill boundary.

Only exact token prefixes are shared. No generated completion is reused.
In particular we never substitute a prefix computed by speculative decode
for a prefix that MLX-LM would process in prefill mode.
"""
from pathlib import Path
import numpy as np
import mlx.core as mx
from engine import TAPS,Context,create_attention_mask,greedy
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
from metal_graph import bits

BLOCK=2048

def clone(c):
    t=type(c)
    if t is ArraysCache:
        # The six recurrent rows are often a tiny view of a much larger
        # projection. Compact their exact bit patterns at the boundary.
        a,left,length=c.state
        assert len(a)==1 and left is None and length is None and a[0].dtype==mx.bfloat16
        b=mx.array(bits(a[0]).copy()).view(mx.bfloat16)
        return t.from_state(([b],None,None))
    if t not in (KVCache,RotatingKVCache):raise TypeError(t)
    k,v,*meta=c.state
    if t is KVCache:
        # The next append necessarily allocates new storage in this version.
        assert k.shape[2]==v.shape[2]==c.offset and c.offset % c.step==0
        return t.from_state((k,v,*meta))
    assert k.shape[2]==v.shape[2] and k.shape[2]>=c.max_size
    return t.from_state((mx.array(k),mx.array(v),*meta))

class PrefixBuffer:
    def __init__(self):
        self.clear()
    def clear(self):
        self.ids=()
        self.lm=None
        self.cache=None
        self.taps=None
        self.stats={}
    def __call__(self,lm,prompt,need_taps=True):
        if not prompt:raise ValueError('Empty prompt')
        want=bool(need_taps)
        n=len(prompt)
        reusable=(n-1)//BLOCK*BLOCK
        same=(self.lm is lm and self.cache is not None and (self.taps is not None)==want
              and reusable>=len(self.ids) and self.ids==tuple(prompt[:len(self.ids)]))
        if same:
            reused=len(self.ids)
            cache=[clone(c) for c in self.cache]
            taps=[t.copy() for t in self.taps] if want else []
        else:
            self.clear()
            reused=0
            cache=lm.make_cache()
            taps=[[] for _ in TAPS] if want else []
        model=lm.model
        def chunk(part):
            h=model.embed_tokens(mx.array([part]))
            masks={'conv':None,'full_attention':create_attention_mask(h,cache[model.fa_idx]),
                   'sliding_attention':create_attention_mask(h,cache[model.swa_idx],window_size=256)}
            for i,(layer,c) in enumerate(zip(model.layers,cache,strict=True)):
                h=layer(h,masks[layer.layer_type],cache=c)
                if want and i in TAPS:taps[TAPS.index(i)].append(h)
            if len(part)>1:mx.eval([c.state for c in cache],taps)
            return h
        for i in range(reused,reusable,BLOCK):
            chunk(prompt[i:i+BLOCK])
        if reusable>reused:
            snapshot=[clone(c) for c in cache]
            mx.eval([c.state for c in snapshot])
            self.ids=tuple(prompt[:reusable])
            self.lm=lm
            self.cache=snapshot
            self.taps=[t.copy() for t in taps] if want else None
        # MLX-LM intentionally runs the final token as a separate call.
        if reusable<n-1:chunk(prompt[reusable:-1])
        z=chunk(prompt[-1:])
        logits=model.embed_tokens.as_linear(model.embedding_norm(z))
        first=greedy(logits)
        mx.eval(first)
        ctx=Context()
        ctx.origin=n-cache[model.swa_idx]._idx
        for layer,c in zip(model.layers,cache,strict=True):
            if layer.layer_type=='conv':ctx.append(c[0])
            elif layer.layer_type=='sliding_attention':ctx.append((c._temporal_order(c.keys),c._temporal_order(c.values)))
            else:ctx.append(c.keys_and_values())
        self.stats=dict(input=n,checkpoint=reusable,reused=reused,fresh=n-reused)
        return first.item(),ctx,[mx.concatenate(t,axis=1) for t in taps] if want else []
