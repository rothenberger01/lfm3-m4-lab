"""One-copy draft weights. Reorder lanes once, preserving every Q4_0 coefficient."""
import mlx.core as mx
from metal_graph import metal
from qmetal import _kernel

def pack(w,planar):
    n,k=w[0].shape[0],w[0].shape[1]*8
    group=k//w[1].shape[1]
    assert group in (32,64) and k%128==0 and n%8==0
    return _kernel("draft_pack","W S B","P")(
        inputs=[w[0],w[1],w[2] if group==64 else w[1]],
        template=[("K",k),("N",n),("G",group),("PLANAR",planar)],
        grid=(n//8*(k//128)*32,1,1),threadgroup=(128,1,1),
        output_shapes=[(n//8,k//128,144)],output_dtypes=[mx.uint32])[0]

def body():
    raw=metal("draft4")
    start=raw.index("        uint n=start")
    end=raw.index("    }\n    #pragma",start)
    return raw[:start]+"""
        const uint tile=(start/8+t)*(K/128)+kk/128;
        const uint data=tile*(PLANAR?128:144);
        const uint meta=PLANAR?N*(K/8)+tile*16:data+128;
        ww[t]=*(device const uint4*)(P+data+4*lane);
        const half2 sb=as_type<half2>(P[meta+(lane>>1)]);
        if constexpr(AFFINE) { sc[t]=sb.x; off[t]=sb.y; }
        else sc[t]=sb[lane&1u];
"""+raw[end:]

def add(g,w,x,y,m,variant,prepacked=None):
    n,k=w[0].shape[0],w[0].shape[1]*8
    group=k//w[1].shape[1]
    planar=variant[0]=="p"
    bn,sp=map(int,variant[1:].split("x"))
    if n%bn or k%128 or bn%8 or not 1<=sp<=16 or not 8<=bn<=64:raise ValueError(variant)
    packed=g.copy(pack(w,planar)) if prepacked is None else prepacked
    name=f"d_pack_{n}_{k}_{m}_{group}_{variant}"
    g.add(name,"half X,uint P,half* Y",body(),[x,packed,y],n//bn*sp*32,sp*32,
          M=m,N=n,K=k,SP=sp,BN=bn,G=group,AFFINE=group==64,PLANAR=planar)
    return packed
