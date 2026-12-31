"""Strict 16-row projections with shared Q4 codes and two interleaved X panels."""
from fold_graph import read_kernel
from transpose_graph import transpose_pack


def duet_shape(variant):
    if variant not in range(1,7):
        raise ValueError("Expected w1..w6")
    return (8 if variant<=3 else 16),(variant-1)%3


def add_duet(owner,w,x,y,gated=False,*,variant=2,packed=None,narrow=False):
    g=owner.g
    n,k=w[0].shape[0],w[0].shape[1]*8
    if owner.m!=16 or k not in (2048,7680) or n%16:
        raise ValueError("Expected 16 rows of an LFM3 projection")
    bn,style=duet_shape(variant)
    if not hasattr(owner,"duet_xp"):
        owner.duet_xp=g.bytes(16*7680*2)
        owner.duet_sums=g.bytes(16*7680//16*4)
        owner.duet_mask=g.bytes(2*7680//64*4)
    if packed is None:
        packed=g.copy(transpose_pack(*w,gated=gated,stream=bn==16))
    meta=[owner.duet_xp,owner.duet_sums,owner.duet_mask]
    if narrow:
        g.add(f"sigma_duet_half_{k}_{style}","T X,T* XP,float* SUMS,uint* MASK",
              read_kernel("duet_half_x"),[x,*meta],2*k//64*32,128,K=k,STYLE=style)
    else:
        g.add(f"sigma_duet_{k}","T X,T* XP,float* SUMS,uint* MASK",
              read_kernel("duet_x"),[x,*meta],2*k//64*32,128,K=k)
    tag="duet_half" if narrow else "duet"
    suffix=f"{n}_{k}_{int(gated)}_{variant}"
    g.add(f"q_{tag}_"+suffix,"uint P,T XP,float SUMS,uint MASK,T* Y",read_kernel(tag),
          [packed,*meta,y],n//bn*256,256,K=k,N=n,GATED=gated,BN=bn,STYLE=style)
