"""Proposal-only changes that require no additional decode dispatches.

The context projection and per-block attention projections have separate
Metal allocations already. At construction we can modify one without
changing the other. The selector still consumes the ordinary pair of FP16
codebooks. Its two basis changes are folded into the tables exactly once.
"""
import mlx.core as mx
import numpy as np

N=128000
FIELDS={"ctx_scale":(5,1024,64),"ctx_norm":(5,128),"edge_basis":(2,2,256,256)}


def validate(key,value,strength):
    if (key not in FIELDS or value.shape!=FIELDS[key] or value.dtype!=np.float32
        or not np.isfinite(value).all()):
        raise ValueError("Invalid draft update "+key)
    return mx.array(value)*float(strength)


def q4_values(raw,scale,dtype):
    """Reconstruct the Q4_0 draft's signed codes times half scales."""
    return (raw.reshape(*scale.shape,32)*scale[...,None]).reshape(raw.shape).astype(dtype)


def codes(pred,succ,edge,which,out=mx.float16):
    """Two frozen codes of one token, one output role, four basis changes.

    Adapt each code by a learned linear transform of that code and of the
    opposite role. Normalize the opposite role to the original length per
    token. The transformation is row-local even when training gathers only
    part of the vocabulary. There is no lookup outside these two rows.
    """
    own,cross=(pred,succ) if which==0 else (succ,pred)
    p=own.astype(mx.float32).reshape(-1,256)
    s=cross.astype(mx.float32).reshape(-1,256)
    ratio=mx.sqrt((mx.sum(p*p,axis=-1,keepdims=True)+1.e-10)/
                  (mx.sum(s*s,axis=-1,keepdims=True)+1.e-10))
    u=edge[which]
    result=(p+p@u[0]+(s@u[1])*ratio)
    return result.reshape(own.shape).astype(mx.float16).astype(out)


def install(d,extra,strength):
    if not extra:return 0
    if {"ctx_scale","ctx_norm"} & set(extra):
        if not {"ctx_scale","ctx_norm"}<=set(extra):raise ValueError("Partial context update")
        d.ctx_separate=True
        q,s,_=d.ctxkv
        if s.shape!=(5120,64) or d.knorm.shape!=(5,1,1,128):
            raise ValueError("Expected five context K/V matrices in Q4_0")
        k=validate("ctx_norm",extra["ctx_norm"],strength)
        delta=validate("ctx_scale",extra["ctx_scale"],strength).reshape(s.shape)
        new_s=(s.astype(mx.float32)*(1.+delta)).astype(mx.float16)
        d.ctxkv=(q,new_s,-8*new_s)
        d.knorm=(d.knorm.astype(mx.float32)+k[:,None,None,:]).astype(mx.float16)
        mx.eval(d.ctxkv,d.knorm)
        for x in (new_s,d.knorm):
            if not bool(mx.all(mx.isfinite(x)).item()):raise ValueError("Nonfinite context weight")
    if "edge_basis" in extra:
        mat=validate("edge_basis",extra["edge_basis"],strength)
        if d.pred.shape!=d.succ.shape or d.pred.shape!=(N,256):
            raise ValueError("Expected DFlash2 predecessor and successor tables")
        if float(strength)!=0.:
            # Always use the two original tables on the right-hand side.
            pt,st=d.pred,d.succ
            def table(which):
                # Bound live FP32 temporaries even if the allocator retains blocks.
                pieces=[]
                for start in range(0,N,8192):
                    part=slice(start,start+8192)
                    pieces.append(codes(pt[part],st[part],mat,which))
                    mx.eval(pieces[-1])
                res=mx.concatenate(pieces,axis=0)
                if not bool(mx.all(mx.isfinite(res)).item()):
                    raise ValueError("Nonfinite selector vector")
                return res
            d.pred=table(0)
            d.succ=table(1)
    return len(extra)
