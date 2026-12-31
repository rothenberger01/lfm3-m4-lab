"""Widen a pinned Metal verifier without mutating the reference and without
repacking the model. Only already available candidate chains are accepted.
The guarded algorithm has an empirical replay bound. It is evaluated separately
from the arithmetic-preserving 8-position experiments.
"""
import copy,os,time,sys,random,json,argparse
from collections import defaultdict
from setup_model import np,DATA,LAB,WORK,digest
from machinery import fork,add

from transforms import once,between
from process_metrics import memory,state


CURRENT=LAB/"data/ane"
FIELDS="ctl ids paths hist pos conv proj h x out q z gate act ff xr sums logits tapbuf top high".split()
def wider(base,width,sp=4,bn=16,band=4,other=None,style=None):
    """For mirror graphs only the original KV/cached weight storage is shared."""
    assert base.m==16 and base.mode=="guard4" and width in (4,8,12,16,20,24,28,32,40,48,56,64,72,80,88,96,112,128)
    assert sp in (1,2,4,8) and bn in (8,16,32) and band>0
    assert ((width+7)//8)*(bn//8)*sp*256<=32768
    b=base.g
    if style and set(style.split("_"))&{"tiled","both"}:
        from packet24 import attach_packed
        attach_packed(b)
    v,remap=expand(base,width)
    g=v.g;m=v.m
    return transform(v,b,remap,m,sp,bn,band,other,style)

def expand(base,m):
    b=base.g;v=copy.copy(base)
    v.m=m;v.g=g=fork(b)
    g.precision_cache=b.__dict__.setdefault("precision_cache",{})
    keys={}
    for name in FIELDS:
        i=getattr(base,name)
        sizes=dict(ctl=4*(10+m),conv=13*(m+6)*4096,paths=4*m*(m+1))
        count=sizes.get(name,g.sizes[i]*m//base.m)
        if name not in sizes:assert g.sizes[i]%base.m==0
        new=g.bytes(count);keys[i]=new;setattr(v,name,new)
    for dst,src,dtype,shape in [
       ("answers","top","u4",-1),("maxima","high","f4",-1),("features","tapbuf","u2",(m,10240)),
       ("inputs","ids","u4",-1),("controls","ctl","u4",-1),("anc","paths","u4",(m,m+1)),
       ("anc7","hist","u4",(m,7)),("positions","pos","u4",-1)]:
        setattr(v,dst,g.view(getattr(v,src),np.dtype(dtype),shape))
    v.short=g.view(v.conv,np.uint16,(13,6+m,2048))[:,:6]
    def remap(item):
        if isinstance(item,int):return keys.get(item,item)
        idx,off=item
        if idx==base.conv:
            assert off%((base.m+6)*4096)==0
            return (v.conv,off//(base.m+6)*(6+m))
        return keys.get(idx,idx),off
    return v,remap

def transform(v,b,remap,m,sp,bn,band,other,style):
    g=v.g
    for line in b.launches:
        name,w,h,t,buf=line
        p=b.sources[name].replace("constexpr int M=16;",f"constexpr int M={m};")
        args=list(map(remap,buf))
        if name=="commit_state":pass
        elif name.startswith("q_"):
            n,k=map(int,name.split("_")[1:])
            bn0=bn if n%bn==0 else 16
            part=sp
            if other:
                part,bn0=other.get(name,(part,bn0))
            assert n%bn0==0 and (m+7)//8*(bn0//8)*part*256<=32768
            p=once(p,"constexpr int SP=4;",f"constexpr int SP={part};")
            p=once(p,"constexpr int BN=16;",f"constexpr int BN={bn0};")
            p=once(p,"constexpr int BAND=4;",f"constexpr int BAND={band};")
            t=part*32;w=t*(n//bn0)
        elif name in ("attention_fa","attention_sw","tree7"):
            assert h%16==0
            h=h//16*m
        else:
            assert name.startswith(("sigma_","prepare_"))or name in ("embed","residual","residual_tap","maximum","swiglu"),name
            assert w%16==0
            w=w//16*m
        add(g,(name,w,h,t,args),p)
    g.names=b.names.copy()
    if style and "linear" in style.split("_"):
        from linear24 import specialize
        specialize(v)
        style="_".join(t for t in style.split("_") if t!="linear")
    if style:
        from defer24 import tune
        tune(g,m,style)
    try:g.compile()
    except BaseException:
        (WORK/"failedwide.metal").write_text(g.source or "")
        raise
    return v
