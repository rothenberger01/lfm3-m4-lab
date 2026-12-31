"""Pack adjacent K16 stripes together, varying the final reduction schedule."""
from fold_graph import read_kernel
from fold import fold_pack
from transpose_graph import transpose_pack


def add_burst(owner,w,x,y,gated=False,*,variant=1,packed=None,envelope=False):
    g=owner.g
    n,k=w[0].shape[0],w[0].shape[1]*8
    if owner.m!=8 or k not in (2048,7680) or n%16 or variant not in range(1,9):
        raise ValueError("Expected M8 and x1..x8")
    left=variant<=4
    red=(variant-1)%4
    if envelope:
        if variant>6:
            raise ValueError("Expected M8 and n1..n6")
        left=variant>=4
        red=0 if left else 1
    if not hasattr(owner,"fold_xp"):
        owner.fold_xp=g.bytes(8*7680*2)
        owner.fold_mask=g.bytes(7680//64*4)
    if packed is None:
        p=(transpose_pack(*w,gated=gated,stream=True) if left
           else fold_pack(*w,gated=gated,planar=True))
        packed=g.copy(p)
    meta=[owner.fold_xp,owner.sums,owner.fold_mask]
    tag="envelope" if envelope else "burst"
    g.add(f"sigma_{tag}_{k}_{int(left)}","T X,T* XP,float* SUMS,uint* MASK",
          read_kernel(tag+"_x"),[x,*meta],k//64*32,128,K=k,LEFT=left)
    suffix=f"{n}_{k}_{int(gated)}_{variant}"
    options={"STYLE":(variant-1)%3} if envelope else {}
    g.add(f"q_{tag}_"+suffix,"uint P,T XP,float SUMS,uint MASK,T* Y",read_kernel(tag+"8"),
          [packed,*meta,y],n//16*256,256,K=k,N=n,GATED=gated,LEFT=left,RED=red,**options)
