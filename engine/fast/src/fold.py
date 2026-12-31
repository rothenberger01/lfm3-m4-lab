"""Pack exact MLX Q4 codes for register reductions on the Apple M4."""
import mlx.core as mx
from qmetal import _kernel, _dims, _weights


def fold_pack(weight, scales, biases, *, gated=False, planar=False):
    n,k = _weights(weight, scales, biases)
    if k % 512:
        raise ValueError("Requires K divisible by 512")
    return _kernel("fold_pack", "W S B", "P")(
        inputs=[weight, scales, biases],
        template=[("K",k),("N",n),("GATED",gated),("PLANAR",planar)],
        grid=(n//8 * (k//64) * 32, 1, 1), threadgroup=(128,1,1),
        output_shapes=[(n//8,k//64,72)], output_dtypes=[mx.uint32])[0]


def fold_prepare(x, mode=1):
    m,k = _dims(x)
    if m!=8 or k%512 or mode not in (0,1,2,3):
        raise ValueError("Requires M=8, K divisible by 512, mode 0 to 3")
    return _kernel("fold_x", "X", "XP SUMS MASK")(
        inputs=[x], template=[("T",x.dtype), ("K",k), ("MODE",mode)],
        grid=(k//64*32,1,1), threadgroup=(128,1,1),
        output_shapes=[(k//64,4,32,4), (k//64,4,8), (k//64,)],
        output_dtypes=[x.dtype, mx.float32, mx.uint32])


def fold8(x, packed, *, gated=False, planar=False, mode=1, bf16=False):
    """Apply a matching fold_pack. Mode 0 omits the order correction."""
    m,k = _dims(x)
    n = packed.shape[0]*8
    if packed.shape != (n//8,k//64,72) or packed.dtype!=mx.uint32 or n%16:
        raise ValueError("Expected a matching fold_pack tensor")
    xp,sums,mask = fold_prepare(x,mode)
    return _kernel("fold8", "P XP SUMS MASK", "Y")(
        inputs=[packed,xp,sums,mask],
        template=[("T",x.dtype),("F",mx.bfloat16 if bf16 else mx.float32),
                  ("K",k),("N",n),("GATED",gated),("PLANAR",planar),("MODE",mode)],
        grid=(n//16*256,1,1), threadgroup=(256,1,1),
        output_shapes=[x.shape[:-1]+((n//2 if gated else n),)],output_dtypes=[x.dtype])[0]
