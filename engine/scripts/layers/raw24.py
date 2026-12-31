"""Test the wide guard against each calibrated M8 projection separately.
Any unpacking happens at initialisation, never during generation."""
from machinery import ensure,add
from types import SimpleNamespace
from precision24 import protect
def emit_raw(g,b,j,label,x,y):
    from metal_graph import metal
    from shared_weights import unfold
    import mlx.core as mx
    import numpy as np
    from guarded import colnorm
    import native_ops as op
    name,_,_,_,buf=b.launches[j+1]
    n,k,gated=map(int,name.split("_")[2:5])
    source,sp,bn,band,mode,*more=label.split("_")
    sp,bn,band=map(int,(sp,bn,band))
    assert n%bn==0 and sp in (1,2,4,8) and bn in (8,16,32)
    plane=more and more[0]in ("plane","direct")
    key=("plane" if plane else source,buf[0],n,k)
    if source=="res":
        assert not plane
        g.aux[key]=b.packed24[buf[0]]
    if key not in g.aux:
        if b.sizes[buf[0]]==n*(k//64)*36:
            w=unfold(mx.array(g.view(buf[0],np.uint32)),n,k,0,n,bool(gated))
        else:
            part="w13" if gated else "w0"
            layer=next(layer for i,layer in enumerate(b.l24layers) if b.names[f"{i}_{part}"]==j)
            if gated:
                ff=getattr(layer.feed_forward,"core",layer.feed_forward)
                seq=[ff.w1,ff.w3]
            elif layer.is_attention_layer:
                a=getattr(layer.self_attn,"core",layer.self_attn)
                seq=[a.q_proj,a.k_proj,a.v_proj,a.gate_proj]
            else:seq=[layer.conv.in_proj]
            w=tuple(mx.concatenate(batch,axis=0)for batch in zip(*(p.expand()for p in seq)))
            assert w[0].shape==(n,k//8)
        wn=colnorm(w)
        if plane:
            from plane24 import flags
            assert not gated
            flags(g,buf[0],w,n,k)
            g.aux[key]=[buf[0],buf[0],buf[0],g.copy(wn)]
        else:g.aux[key]=[g.copy(v)for v in (*w,wn)]
    xr=ensure(g,"raw_xr",8*4)
    tmp=ensure(g,"raw_swiglu",15360*8*2)if gated else y
    discard=ensure(g,"raw_discard",16)
    inp=[x,*g.aux[key],xr,tmp,discard]
    qname=f"q_{n}_{k}"
    g.__dict__.setdefault("precision_cache",{})
    # A transient command list lets the same transformations be reused for
    # a single layer and a complete wide graph.
    temp=SimpleNamespace(launches=[],sources={},precision_cache=(b.narrow_meta if "hfma"in more else g.precision_cache),
        bytes=g.bytes,view=g.view,source=None,constants=g.constants,names={},aux=g.aux,sizes=g.sizes)
    from metal_graph import Graph
    temp.add=Graph.add.__get__(temp)
    temp.add("sigma_"+str(k),"T X,float* XR",op.RMS,[x,xr],8*256,256,K=k)
    temp.add(qname,"T X,uint W,T S,T B,float WN,float XR,T* Y,float* RAW",
             metal("guarded"),inp,n//bn*sp*32,sp*32,M=8,N=n,K=k,SP=sp,BN=bn,BAND=band,REPLAY=True,REPORT=False)
    if gated:temp.add("swiglu","T A,T* Y",op.SWIGLU,[tmp,y],8*7680,256)
    if mode=="outer" or mode=="preserve":protect(temp,mode)
    else:assert mode=="base"
    if source=="res":
        from resident24 import change
        from packet24 import pack,fuseup
        temp.altered=set()
        if gated:fuseup(temp,8)
        if "pack"in more:pack(temp,8,"xpack")
        change(temp,8,qname,"single"in more,"pack"in more)
        if "hfma"in more:
            from hfma24 import fast
            temp.sources[qname]=fast(temp.sources[qname])
        if set(more)-{"hfma","pair","single","pack"}:
            from hot24 import rewrite,TAGS
            assert set(more)-{"hfma","pair","single","pack"}<=TAGS
            rewrite(temp,8,more)
        more=[]
    if plane:
        from plane24 import rearrange
        rearrange(temp,n,k,more.pop(0)=="plane")
    if more:
        from defer24 import tune
        tune(temp,8,"_".join(more))
    for line in temp.launches:
        nm=line[0];new=nm+"_L"+label if nm.startswith(("q_","loadx24_")) else nm
        if nm.startswith("sigma_")and "SX24" in temp.sources[nm]:new=nm+"_sxhot"
        add(g,line,temp.sources[nm],new)
