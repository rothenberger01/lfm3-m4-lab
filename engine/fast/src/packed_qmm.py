"""MLX 0.33.0 arithmetic on M4 directly from fold_pack(planar=True).

P is the same contiguous uint32 storage as the M8 verifier, including the
scale/bias plane. first and rows always refer to the original logical
matrix, before interleaving gate and up. Gated selects only the row layout.
"""
from functools import lru_cache
from pathlib import Path
import mlx.core as mx

_HERE=Path(__file__).resolve().parent
# (M subtiles per SIMD group, assign consecutive groups to M, local split sum).
PANELS={"tile_m":(2,True,False),"tall":(4,False,False),"tall_m":(4,True,False),
        "local32":(2,False,True),"local64":(4,False,True)}
VARIANTS=("tile","tile_t","reg16","reg32",*PANELS)


def partitions(m,rows,k):
    """The non-NAX transposed affine split-K rule, including small row slices."""
    tiles=((m+31)//32)*((rows+31)//32)
    groups=k//64
    parts=min(groups,max(1,512//tiles))
    while groups%parts:
        parts-=1
    return parts


def dispatch(m,rows,k):
    # This specialization assumes LFM3's aligned row-major BF16 activations.
    if 4<=m<=16 and rows>=512 and rows*k>=1<<20 and not k%128:
        return "mma",4
    threshold=15 if k<=4096 and rows<=4096 and (k>2048 or rows>2048) else 13
    if m<threshold:
        return "wide",8
    return "matrix",partitions(m,rows,k)


@lru_cache(None)
def kernel(name):
    return mx.fast.metal_kernel(
        name="lfm4_prefill_"+name,
        input_names=["S"] if name=="partition_sum" else ["X","P"],
        output_names=["Y"],
        source=(_HERE/(name+".metal")).read_text(),
        header="#include <metal_simdgroup_matrix>\n#include <metal_simdgroup>\n",
    )


def qmm(x,p,n,k,first,rows,gated=False,*,variant="tile",source_rows=None):
    if (k not in (2048,7680) or n%16 or first%16 or rows%16 or
            not 0<=first<first+rows<=n or p.size!=n*(k//64)*9):
        raise ValueError("Expected aligned LFM3 Q4 g64 planar matrix and slice")
    if p.dtype!=mx.uint32 or x.dtype!=mx.bfloat16:
        raise TypeError("Expected uint32 planar matrix and BF16 activations")
    if x.ndim not in (2,3) or (x.ndim==3 and x.shape[0]!=1) or x.shape[-1]!=k:
        raise ValueError("Expected M x K or 1 x M x K")
    m=x.size//k
    if m<2:
        raise ValueError("Use the one-token QMV path for M=1")
    out=x.shape[:-1]+(rows,)
    if source_rows is not None and not 4<=m<=source_rows:
        raise ValueError("Trimmed matrix needs at least four retained rows")
    # A short suffix of a longer batch must preserve the original K-split
    # and reduction order. Never derive its numeric path from its new size.
    which,s=dispatch(source_rows if source_rows is not None else m,rows,k)
    t=[("K",k),("N",n),("FIRST",first),("ROWS",rows),("GATED",bool(gated))]
    x=x.reshape(m,k)
    if which=="mma":
        return kernel("packed_mma")(
            inputs=[x,p],template=t+[("TM",(m+7)//8)],
            grid=(rows//16*128,1,1),threadgroup=(128,1,1),
            output_shapes=[out],output_dtypes=[mx.bfloat16])[0]
    if which=="wide":
        return kernel("packed_wide")(
            inputs=[x,p],template=t,
            grid=(rows*8,m,1),threadgroup=(64,1,1),
            output_shapes=[out],output_dtypes=[mx.bfloat16])[0]
    if variant not in VARIANTS:
        raise ValueError(f"Expected one of {VARIANTS}")
    # Keep runtime lengths in array shapes. P is re-viewed, never copied,
    # and P_shape[0] communicates the exact number of K partitions.
    swap,local=False,False
    if variant in PANELS and rows%32==0:
        name="packed_panel"
        tm,swap,local=PANELS[variant]
        extra=[("TM",tm),("SWIZZLE",swap),("LOCAL_SUM",local)]
        bm,bn,threads=tm*16,32,128
    elif variant.startswith("tile") and rows%32==0:
        name="packed_tile"
        extra=[("W_LEFT",variant=="tile_t")]
        bm,bn,threads=32,32,128
    else:
        name="packed_reg"
        bm,bn,threads=(16 if variant=="reg16" else 32),16,32
        extra=[("TM",bm//8)]
    gx,gy=rows//bn,(m+bm-1)//bm
    if swap:
        gx,gy=gy,gx
    split=s>1 and not local
    y=kernel(name)(
        inputs=[x,p.reshape(s,-1)],template=t+extra+[("SPLIT",split)],
        grid=(gx*threads,gy,s if split else 1),threadgroup=(threads,1,1),
        output_shapes=[(s,m,rows) if split else out],
        output_dtypes=[mx.float32 if split else mx.bfloat16])[0]
    if not split:
        return y
    return kernel("partition_sum")(
        inputs=[y],template=[],
        grid=(m*rows//4,1,1),threadgroup=(min(256,m*rows//4),1,1),
        output_shapes=[out],output_dtypes=[mx.bfloat16])[0]
