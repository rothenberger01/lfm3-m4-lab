"""One-request Q4 kernels for 1..16 candidate positions on the M4."""
from fold import fold_pack
from fold_graph import read_kernel


def add_panel(owner,w,x,y,gated=False,*,variant=3,packed=None):
    """Append one or two simultaneous position panels using the planar pack.

    1 uses 16 channels, 2 uses 8 except on fused SwiGLU, 3 and 4 enable
    one token per column pair for short last panels, with widths 16 and 8.
    """
    g,m=owner.g,owner.m
    n,k=w[0].shape[0],w[0].shape[1]*8
    if not 1<=m<=16 or k not in (2048,7680) or n%16 or variant not in (1,2,3,4):
        raise ValueError("Requires 1..16 tokens, model dimensions and variant 1..4")
    bn=16 if gated or variant in (1,3) else 8
    panels=(m+7)//8
    paired=variant in (3,4) and 1<=m%8<=4
    if not hasattr(owner,"panel_xp"):
        owner.panel_xp=g.bytes(panels*8*7680*2)
        owner.panel_sums=g.bytes(panels*8*7680//16*4)
        owner.panel_mask=g.bytes(panels*7680//64*4)
    if packed is None:
        packed=g.copy(fold_pack(*w,gated=gated,planar=True))
    meta=[owner.panel_xp,owner.panel_sums,owner.panel_mask]
    g.add(f"sigma_panel_{k}_{m}_{int(paired)}","T X,T* XP,float* SUMS,uint* MASK",
          read_kernel("panel_x"),[x,*meta],panels*k//64*32,128,K=k,M=m,PAIR=paired)
    suffix=f"{n}_{k}_{int(gated)}_{m}_{bn}_{int(paired)}"
    g.add("q_panel_"+suffix,"uint P,T XP,float SUMS,uint MASK,T* Y",read_kernel("panel"),
          [packed,*meta,y],n//bn*256,256,K=k,N=n,GATED=gated,BN=bn,M=m,PAIR=paired)
