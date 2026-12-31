"""DFlash2 context and vocabulary bases for distillation."""
import mlx.core as mx
from draft_context import FIELDS,q4_values,codes


def initialize(model,d,opt):
    boost=float(getattr(opt,"edge_gain",0.))
    if boost:
        model.param_shape["edge_basis"]=FIELDS["edge_basis"]
        model.strength["edge_basis"]=boost
    amount=float(getattr(opt,"context_gain",0.))
    installed=getattr(d,"ctx_separate",False)
    model.split_context=bool(amount or installed)
    if not model.split_context:return
    if amount and installed:raise ValueError("Do not stack context corrections")
    if amount:
        for key in ("ctx_scale","ctx_norm"):
            model.param_shape[key]=FIELDS[key]
            model.strength[key]=amount
    q,s,_=d.ctxkv
    ones=mx.ones_like(s)
    model.ctx_raw=mx.dequantize(q,ones,-8*ones,group_size=32,bits=4,dtype=mx.float16).reshape(5,1024,2048)
    model.ctx_s=s.reshape(5,1024,64)
    model.ctx_n=d.knorm.reshape(5,128)
    mx.eval(model.ctx_raw,model.ctx_s,model.ctx_n)


def context(model,p,w,i):
    name=f"{i}_qkv"
    kname=f"{i}_kn"
    if not model.split_context:return w[name][2048:],w[kname]
    s=model.ctx_s[i]
    n=model.ctx_n[i]
    if "ctx_scale" in p:
        if name in p:
            a=p[name][2048:]*model.strength[name]
            s=(s.astype(mx.float32)*(1.+a)).astype(mx.float16)
        s=(s.astype(mx.float32)*(1.+p["ctx_scale"][i]*model.strength["ctx_scale"])).astype(mx.float16)
        n=(w[kname].astype(mx.float32)+p["ctx_norm"][i]*model.strength["ctx_norm"]).astype(mx.float16)
    return q4_values(model.ctx_raw[i],s,model.dtype),n.astype(model.dtype)


def selected(model,p,ids,which):
    if "edge_basis" not in p:
        return (model.pred if which==0 else model.succ)[ids]
    mat=p["edge_basis"]*model.strength["edge_basis"]
    return codes(model.d.pred[ids],model.d.succ[ids],mat,which,model.dtype)
