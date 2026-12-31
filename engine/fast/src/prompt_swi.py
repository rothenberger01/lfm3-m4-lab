"""Direct W13 -> SwiGLU -> W2 link in the M4 prompt matrix path.

TM small activation tiles are arranged in the *same* MMA lane order in
the W13 epilogue and W2 prologue. Only the final token uses ordinary
BF16 activations. Split-K (M <= 32) has a separate FP32 reduction pass.
"""
from functools import lru_cache
from pathlib import Path
import mlx.core as mx

ROOT=Path(__file__).resolve().parent

def generate(body,paired):
    from prefill17 import _replace
    # W1 and W3 for the same eight features are physically adjacent.
    body=_replace(body,"GATED ? (ch%(N/2))/8*2+(ch>=N/2) : ch/8","ch/8")
    if paired:
        body=_replace(body,
            "const uint last_row=group_first+((offset-center)*SG+sg)*R;",
            "const uint phys=group_first+((offset-center)*SG+sg)*R;\n"
            "    const uint last_row=(phys>>4)*8+(phys&7u)+((phys&8u) ? 7680u : 0u);")
    return body[:body.rindex("\n#pragma clang loop unroll(full)\nfor(int t=0;t<TM;t++)")]+(
        ROOT/"prompt_swi_epilogue.metal").read_text()


@lru_cache(None)
def reducer():
    from packed_fusion import _HEADER
    return mx.fast.metal_kernel(name="lfm4_swi_reduce",input_names=["S"],
        output_names=["Y"],source=(ROOT/"prompt_swi_reduce.metal").read_text(),header=_HEADER)


def reduce_pairs(y,size):
    # Only split of W13 used at M >= 17 is P=2.
    if y.ndim!=3 or y.shape[0]!=2 or y.shape[2]!=15360:
        raise ValueError("Expected two FP32 W13 parts")
    return reducer()(inputs=[y],template=[],grid=(size,1,1),threadgroup=(128,1,1),
                     output_shapes=[(size,)],output_dtypes=[mx.uint32])[0]


def fused(x,p13,p2,cfg,bank=None,v=None,r=4,trace=False):
    """Link two projections with no row-major W13 intermediate."""
    from prompt_matrix import project
    from mlx_lm.layers.common import swiglu
    if x.shape[-1]!=2048 or x.size//2048<=16 or cfg.get("tn")!=2:
        raise ValueError("Expected M >= 17 and paired W13 tiles")
    result=project(x,p13,15360,2048,0,15360,True,logical=7680,bank=bank,
                   tail=v,r=r,emit_swi=True,**cfg)
    last=None
    if v is not None:
        packed,both=result
        last=swiglu(*mx.split(both,2,axis=-1))
    else:packed=result
    # x supplies only the runtime number of rows for this second kernel.
    y=project(x,p2,2048,7680,0,2048,tail=last,r=r,prepared=packed,**cfg)
    if trace:return y,packed,last
    return mx.concatenate(y,axis=1) if v is not None else y
