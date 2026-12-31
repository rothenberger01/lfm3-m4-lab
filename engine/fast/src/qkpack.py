"""QK RMSNorm, both RoPE styles and chronological cache append in one M4 kernel."""
from functools import lru_cache
from pathlib import Path
import mlx.core as mx


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="lfm4_qkpack",
        input_names=["PROJ", "WQ", "WK", "OLDK", "OLDV", "POS", "FREQ"],
        output_names=["Q", "KC", "VC", "GATE"],
        source=Path(__file__).with_suffix(".metal").read_text(),
        ensure_row_contiguous=False,
    )


def qkpack(proj, qnorm, knorm, old_k, old_v, positions, *, freqs=None):
    """Return (q, k, v, raw_gate) directly consumable by qmetal.attention.

    proj [1,M,3088] = concat(Q,K,V,g). old_k and old_v [1,4,P,128]
    can be chronological slices as long as features are contiguous. Pass
    a vector of absolute int32 positions for a tree, or an int32 tensor
    [start] for a chain. freqs is attn.rope._freqs on full attention.
    With freqs=None use sliding attention (base 10000).
    """
    if proj.ndim != 3 or proj.shape[0] != 1 or proj.shape[2] != 3088:
        raise ValueError("Expected projection [1,M,3088]")
    m = proj.shape[1]
    if not 1 <= m <= 16 or qnorm.shape != (128,) or knorm.shape != (128,):
        raise ValueError("Expected 1..16 candidates and length-128 Q/K RMSNorm")
    if (old_k.ndim != 4 or old_k.shape[:2] != (1, 4) or old_k.shape[-1] != 128 or
            not old_k.shape[2] or old_v.shape != old_k.shape):
        raise ValueError("Expected nonempty K/V caches [1,4,P,128]")
    if any(a.dtype != mx.bfloat16 for a in (proj, qnorm, knorm, old_k, old_v)):
        raise ValueError("Requires BF16 activations, norm weights and caches")
    prev = old_k.shape[2]
    if isinstance(positions, int):
        positions = mx.array([positions], dtype=mx.int32)
    if positions.shape not in ((m,), (1,)) or positions.dtype != mx.int32:
        raise ValueError("Positions must be int32[1] or int32[M]")
    sw = freqs is None
    if not sw and (freqs.shape != (64,) or freqs.dtype != mx.float32):
        raise ValueError("Full attention expects a float32[64] frequency table")
    if sw:
        freqs = qnorm.view(mx.float32)
    shapes = [(1,m,16,128), (1,4,prev+m,128), (1,4,prev+m,128), (1,m,16)]
    return _kernel()(
        inputs=[mx.contiguous(proj), mx.contiguous(qnorm), mx.contiguous(knorm),
                old_k, old_v, mx.contiguous(positions), mx.contiguous(freqs)],
        template=[("T", proj.dtype), ("M", m), ("SW", sw), ("OFFSETS", positions.size > 1)],
        grid=((m*20 + prev*4)*32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=shapes, output_dtypes=[mx.bfloat16]*4)
