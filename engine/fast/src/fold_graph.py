"""Use the eight-row exact grouped MMA in the fixed-geometry native graph."""
from pathlib import Path
from fold import fold_pack

HERE = Path(__file__).resolve().parent


def read_kernel(name):
    return (HERE / (name + ".metal")).read_text()


def add_fold(owner, w, x, y, gated=False, *, mode=1, planar=False, bf16=False, packed=None):
    """Append an activation preparation and one projection to owner.g.

    owner is the native Verifier or a benchmark with m=8, g and a reusable
    float32 sums buffer of at least 8*7680/16 entries. Input and output refer
    to buffer slots. Packing and graph specialization are outside decode.
    """
    g = owner.g
    n,k = w[0].shape[0],w[0].shape[1]*8
    if owner.m!=8 or k not in (2048,7680) or n%16 or mode not in (0,1,2,3):
        raise ValueError("Expected the M=8 model projection and mode 0..3")
    if not hasattr(owner,"fold_xp"):
        owner.fold_xp = g.bytes(8*7680*2)
        owner.fold_mask = g.bytes(7680//64*4)
    if packed is None:
        packed = g.copy(fold_pack(*w,gated=gated,planar=planar))
    meta = [owner.fold_xp,owner.sums,owner.fold_mask]
    g.add(f"sigma_fold_{k}_{mode}","T X,T* XP,float* SUMS,uint* MASK",read_kernel("fold_x"),
          [x,*meta],k//64*32,128,K=k,MODE=mode)
    suffix = f"{n}_{k}_{int(gated)}_{mode}_{int(planar)}_{int(bf16)}"
    shader = ("using F = bfloat;\n" if bf16 else "using F = float;\n") + read_kernel("fold8")
    g.add("q_fold_"+suffix,"uint P,T XP,float SUMS,uint MASK,T* Y",shader,
          [packed,*meta,y],n//16*256,256,K=k,N=n,GATED=gated,PLANAR=planar,MODE=mode)
