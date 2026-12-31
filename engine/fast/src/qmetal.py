"""M4 LFM3 kernels for one request, 1..16 rows, affine g64 Q4.

Packed weights are a pure permutation of words and BF16 scale/bias pairs.
All kernels are compiled by MLX at first use. No model is loaded on import.
"""
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def _kernel(name, args, outputs):
    return mx.fast.metal_kernel(
        name="lfm4_" + name,
        input_names=args.split(),
        output_names=outputs.split(),
        source=(ROOT / (name + ".metal")).read_text(),
        header="#include <metal_simdgroup_matrix>\n#include <metal_simdgroup>\n",
    )


def _dims(x):
    k = x.shape[-1]
    m = x.size // k
    if x.ndim not in (1, 2, 3) or (x.ndim == 3 and x.shape[0] != 1):
        raise ValueError("Only batch=1 is supported")
    if not 1 <= m <= 16:
        raise ValueError("Only 1..16 input rows are supported")
    if x.dtype != mx.bfloat16:
        raise TypeError("The reference LFM3 MLX model uses BF16 activations")
    return m, k


def _weights(weight, scales, biases):
    n, words = weight.shape
    k = words * 8
    if n % 16 or k % 128:
        raise ValueError("Affine Q4 requires N % 16 = K % 128 = 0")
    if scales.shape != (n, k // 64) or biases.shape != scales.shape:
        raise ValueError("Unexpected affine group shape")
    if weight.dtype != mx.uint32 or scales.dtype != mx.bfloat16 or biases.dtype != scales.dtype:
        raise TypeError("Expected U32 codes and BF16 affine coefficients")
    return n, k


def pack(weight, scales, biases):
    """Reorder a Q4 projection for MMA. Call and mx.eval once, before timing."""
    n, k = _weights(weight, scales, biases)
    threads = (n // 16) * (k // 128) * 64
    return _kernel("pack", "W S B", "P")(
        inputs=[weight, scales, biases], template=[("K", k)],
        grid=(threads, 1, 1), threadgroup=(min(256, threads), 1, 1),
        output_shapes=[(n // 16, k // 128, 288)], output_dtypes=[mx.uint32])[0]


def pack_swiglu(gate, up):
    """Pack two (weight, scales, biases) tuples; alternate 8 gate and 8 up channels."""
    n, k = _weights(*gate)
    if (n, k) != _weights(*up):
        raise ValueError("gate/up projections must have the same shape")

    def combine(a, b):
        w = a.shape[-1]
        return mx.stack((a.reshape(-1, 8, w), b.reshape(-1, 8, w)), axis=1).reshape(2*n, w)

    return pack(*(combine(a, b) for a, b in zip(gate, up)))


def lane_sums(x):
    """A separate sum for each vector of 16 inputs, reusable across projections."""
    m, k = _dims(x)
    if k % 16:
        raise ValueError("Input width must be a multiple of 16")
    threads = m * k // 16
    return _kernel("sums", "X", "TOTALS")(
        inputs=[x], template=[("T", x.dtype)],
        grid=(threads, 1, 1), threadgroup=(min(128, threads), 1, 1),
        output_shapes=[(m, k // 16)], output_dtypes=[mx.float32])[0]


def qlinear(x, weight, scales=None, biases=None, *, mode="qmv", rows=2,
            split=4, bn=16, gated=False, sums=None):
    """Apply a projection to x. For mma/magic pass pack(...) as the weight.

    qmv, pair and quad target per-token MLX order; mma targets its blocked order.
    For pair/quad SwiGLU pass join(gate, up). For MMA use pack_swiglu(gate, up).
    magic folds the nibble offset into the bias and must be validated separately.
    stripe is a mixed SIMD experiment and can differ inside each group of 16.
    """
    m, k = _dims(x)
    if mode in ("stripe", "stripe_sum", "stripe_half"):
        n, k0 = _weights(weight, scales, biases)
        if k != k0 or k % 512 or gated or bn not in (8, 16) or (bn == 16 and m > 8):
            raise ValueError("stripe needs K % 512 = 0, BN=8 or 16, at most 128 results per tile")
        pre = mode != "stripe"
        if pre:
            sums = lane_sums(x) if sums is None else sums
            if sums.dtype != mx.float32 or sums.shape != (m, k // 16):
                raise ValueError("Expected float32 lane_sums(x)")
        else:
            sums = x.view(mx.float32)
        return _kernel("stripe", "X W S B TOTALS", "Y")(
            inputs=[x, weight, scales, biases, sums],
            template=[("T", x.dtype), ("M", m), ("N", n), ("K", k), ("PRE", pre),
                      ("BN", bn), ("F", mx.float16 if mode == "stripe_half" else mx.float32)],
            grid=(n // bn * 1024, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[x.shape[:-1] + (n,)], output_dtypes=[x.dtype])[0]
    if mode in ("pair", "pair_sum", "quad", "quad_sum"):
        n, k0 = _weights(weight, scales, biases)
        if k != k0 or k % 512:
            raise ValueError("pair/quad needs K % 512 = 0")
        name = mode.split("_")[0]
        width = 2 if name == "pair" else 4
        pre = mode.endswith("_sum")
        if pre:
            sums = lane_sums(x) if sums is None else sums
            if sums.dtype != mx.float32 or sums.shape != (m, k // 16):
                raise ValueError("Expected float32 lane_sums(x)")
        else:
            sums = x.view(mx.float32)
        return _kernel(name, "X W S B TOTALS", "Y")(
            inputs=[x, weight, scales, biases, sums],
            template=[("T", x.dtype), ("M", m), ("N", n), ("K", k), ("PRE", pre),
                      ("GATED", gated)],
            grid=(n // width * 32, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[x.shape[:-1] + (n // 2 if gated else n,)], output_dtypes=[x.dtype])[0]
    if mode == "qmv":
        n, k0 = _weights(weight, scales, biases)
        if k != k0 or k % 512 or rows not in (1, 2, 4) or gated:
            raise ValueError("qmv needs K % 512 = 0, rows in (1,2,4), no gate")
        return _kernel("qmv", "X W S B", "Y")(
            inputs=[x, weight, scales, biases],
            template=[("T", x.dtype), ("M", m), ("N", n), ("K", k), ("R", rows)],
            grid=(n // rows * 32, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[x.shape[:-1] + (n,)], output_dtypes=[x.dtype])[0]
    if mode not in ("mma", "magic") or scales is not None or biases is not None:
        raise ValueError("Use qlinear(x, pack(...), mode='mma' or 'magic')")
    if weight.dtype != mx.uint32 or weight.ndim != 3 or weight.shape[1:] != (k // 128, 288) or k % 128:
        raise ValueError("Input and packed weight dimensions disagree")
    n = weight.shape[0] * 16
    if split not in (1, 2, 4, 8, 16) or bn not in (8, 16, 32) or n % bn:
        raise ValueError("Bad split factor or tile width")
    if gated and bn % 16:
        raise ValueError("Fused SwiGLU requires at least one pair of 8-channel tiles")
    return _kernel("mma", "X P", "Y")(
        inputs=[x, weight],
        template=[("T", x.dtype), ("M", m), ("N", n), ("K", k), ("BN", bn),
                  ("SPLIT", split), ("MAGIC", mode == "magic"), ("GATED", gated)],
        grid=(n // bn * split * 32, 1, 1), threadgroup=(split * 32, 1, 1),
        output_shapes=[x.shape[:-1] + (n // 2 if gated else n,)], output_dtypes=[x.dtype])[0]


def tree_paths(parents):
    """Return an [M,7] history/gate index map. Root's parent is -1."""
    if not 1 <= len(parents) <= 16:
        raise ValueError("Expected 1..16 parents")
    paths = []
    for i, p in enumerate(parents):
        if (i == 0 and p != -1) or (i > 0 and not 0 <= p < i):
            raise ValueError("Expected one root, then parent < child")
        prefix = [0, 1, 2, 3, 4, 5] if i == 0 else paths[p][-6:]
        paths.append(prefix + [6 + i])
    return mx.array(paths, dtype=mx.uint32)


def conv7(bcx, weight, history, paths=None):
    """Return (gated convolution, history + new B*X) for a chain or tree.

    For a chain commit t accepted inputs via states[:, t:t+6, :].
    For a tree ending at row i use states[:, paths[i, 1:], :].
    """
    m, k = _dims(bcx)
    c = k // 3
    if c != 2048 or k != 3 * c or bcx.ndim != 3:
        raise ValueError("Expected BCX [1,M,6144]")
    if weight.shape not in ((c, 7), (c, 7, 1)) or history.shape != (1, 6, c):
        raise ValueError("Expected weights [2048,7,1] and history [1,6,2048]")
    if weight.dtype != bcx.dtype or history.dtype != bcx.dtype:
        raise TypeError("BF16 required throughout")
    inputs = [bcx, weight, history]
    if paths is None:
        kernel = _kernel("conv7", "BCX W HIST", "Y STATES")
        grid = (c, 1, 1)
    else:
        if paths.shape != (m, 7) or paths.dtype != mx.uint32:
            raise ValueError("Use tree_paths(parents) for the tree index buffer")
        inputs.append(paths)
        kernel = _kernel("tree7", "BCX W HIST PATH", "Y STATES")
        grid = (c, m, 1)
    return kernel(inputs=inputs, template=[("T", bcx.dtype), ("M", m), ("C", c)],
                  grid=grid, threadgroup=(128, 1, 1),
                  output_shapes=[(1, m, c), (1, 6 + m, c)],
                  output_dtypes=[bcx.dtype, bcx.dtype])


def sandwich(update, residual, post, following):
    """Fuse h = residual + rms_norm(update, post); x = rms_norm(h, following)."""
    m, k = _dims(update)
    if k != 2048 or residual.shape != update.shape or post.shape != (k,) or following.shape != (k,):
        raise ValueError("Expected two equal ... x 2048 activations and two 2048 weights")
    if any(p.dtype != update.dtype for p in (residual, post, following)):
        raise TypeError("Expected BF16 weights and residuals")
    return _kernel("sandwich", "O H POST NEXT", "HOUT X")(
        inputs=[update, residual, post, following], template=[("T", update.dtype)],
        grid=(m * 512, 1, 1), threadgroup=(512, 1, 1),
        output_shapes=[residual.shape, residual.shape], output_dtypes=[update.dtype]*2)


def join(*projections):
    """Concatenate Q4 output channels once with no requantization, e.g. Q, K, V, gate."""
    if not projections:
        raise ValueError("Pass at least one projection")
    ks = {_weights(*p)[1] for p in projections}
    if len(ks) != 1:
        raise ValueError("All projections must have the same K")
    return tuple(mx.concatenate(parts, axis=0) for parts in zip(*projections))


def attention_paths(parents):
    """Create [M,M+1] tree rows containing count and chronological node indices."""
    m = len(parents)
    if not 1 <= m <= 16:
        raise ValueError("Expected 1..16 parents")
    chains = []
    for i, p in enumerate(parents):
        if (i == 0 and p != -1) or (i > 0 and not 0 <= p < i):
            raise ValueError("Expected one root, then parent < child")
        chains.append(([i] if i == 0 else chains[p] + [i]))
    return mx.array([[len(c)] + c + [0]*(m-len(c)) for c in chains], dtype=mx.uint32)


@lru_cache(maxsize=2)
def _attention_kernel(dual=False):
    return mx.fast.metal_kernel(
        name="lfm4_gqa2" if dual else "lfm4_gqa128", input_names=["Q", "Kcache", "Vcache", "GATE", "PATH", "SLOT"],
        output_names=["Y"], source=(ROOT / ("gqa2.metal" if dual else "attention.metal")).read_text(),
        ensure_row_contiguous=False,
    )


def attention(query, keys, values, gate, *, window=0, paths=None, ring_idx=None, dual=False):
    """GQA with implicit causality and post-sigmoid gate.

    Inputs Q, K/V must already include RoPE. K/V include all query candidates
    after a chronological prefix. Keys and values may be prefix views into larger
    [1,4,capacity,128] arrays; last dimension must be compact, base aligned to
    4 BF16 values. Accepts preallocated cache views without materializing a copy.
    ring_idx is MLX RotatingKVCache's next write slot before the first query.
    It only changes reduction order. It does not mutate or rotate cache storage.
    """
    if query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (16, 128):
        raise ValueError("Expected Q [1,M,16,128]")
    m = query.shape[1]
    if not 1 <= m <= 16 or window not in (0, 256):
        raise ValueError("M must be 1..16, window must be 0 or 256")
    if (keys.ndim != 4 or keys.shape[:2] != (1, 4) or keys.shape[2] < m or
            keys.shape[3] != 128 or values.shape != keys.shape or gate.shape != (1, m, 16)):
        raise ValueError("Expected K/V [1,4,prefix+M,128] and gate [1,M,16]")
    if any(x.dtype != mx.bfloat16 for x in (query, keys, values, gate)):
        raise TypeError("Expected BF16 Q/K/V and gate")
    tree = paths is not None
    if tree:
        if paths.shape != (m, m + 1) or paths.dtype != mx.uint32:
            raise ValueError("Use attention_paths(parents)")
        paths = mx.contiguous(paths)
    else:
        # A statically unreachable pointer, no mask allocation.
        paths = mx.contiguous(gate).view(mx.uint32)
    ring = ring_idx is not None
    if ring:
        if window != 256:
            raise ValueError("ring_idx applies only to a 256-token sliding window")
        if isinstance(ring_idx, int):
            ring_idx = mx.array([ring_idx & 255], dtype=mx.uint32)
        if ring_idx.dtype != mx.uint32 or ring_idx.shape != (1,):
            raise ValueError("Expected one uint32 write slot")
    else:
        ring_idx = paths
    return _attention_kernel(dual)(
        inputs=[mx.contiguous(query), keys, values, mx.contiguous(gate), paths, ring_idx],
        template=[("T", query.dtype), ("M", m), ("TREE", tree), ("WINDOW", window == 256),
                  ("RING", ring)],
        grid=(1024, m * (8 if dual else 16), 1), threadgroup=(1024, 1, 1),
        output_shapes=[(1, m, 2048)], output_dtypes=[query.dtype])[0]
