"""Use the two spare edge quarters of one extra MMA per affected pair."""
from fold_graph import read_kernel
from fold import fold_pack


def triple_shape(variant):
    if not 24<=variant<=33:
        raise ValueError("Use o24..o33")
    raw=variant in (24,26,27,29,30,32)
    triple=variant not in (24,33)
    direct=variant!=27
    q="half" if variant in (28,29,30) else "float"
    x="bfloat" if variant in (28,29) else "float"
    red=3 if variant in (31,32) else 1
    return raw,triple,direct,q,x,red


def add_triple(owner,w,x,y,gated=False,*,variant=26,packed=None):
    g=owner.g
    n,k=w[0].shape[0],w[0].shape[1]*8
    if owner.m!=8 or k not in (2048,7680) or n%16:
        raise ValueError("Expected M8,K=2048 or 7680 and N divisible by 16")
    raw,triple,direct,qf,xf,red=triple_shape(variant)
    if not hasattr(owner,"fold_xp"):
        owner.fold_xp=g.bytes(8*7680*2)
        owner.fold_mask=g.bytes(7680//64*4)
    if packed is None:
        packed=g.copy(fold_pack(*w,gated=gated,planar=True))
    meta=[owner.fold_xp,owner.sums,owner.fold_mask]
    g.add(f"sigma_triple_{k}_{int(triple)}_{int(raw)}","T X,T* XP,float* SUMS,uint* MASK",
          read_kernel("triple_x"),[x,*meta],k//64*32,128,K=k,TRIPLE=triple,RAW_CODE=raw)
    types=f"using QF={qf}; using XF={xf};\n"
    g.add(f"q_triple_{n}_{k}_{int(gated)}_{variant}","uint P,T XP,float SUMS,uint MASK,T* Y",
          types+read_kernel("triple8"),[packed,*meta,y],n//16*256,256,
          K=k,N=n,GATED=gated,TRIPLE=triple,RAW_CODE=raw,RAW_JOIN=direct,RED=red)
