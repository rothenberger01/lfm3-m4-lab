"""Let prompt embeddings borrow the native transposed tied head.

Only the requested IDs are restored. The independent normalized fallback
still applies MLX's unmodified dequantize and quantized_matmul formulas.
"""
import mlx.core as mx
import mlx.nn as nn
from prepack_view import import_buffer
from qmetal import _kernel


def restore(table,ids=None):
    if table.dtype!=mx.uint32 or table.size!=128000*288:
        raise ValueError("Expected 128000 rows of 288 packed words")
    gather=ids is not None
    if gather:
        count=ids.size
        if count<1:raise ValueError("Invalid empty lookup")
        ids=mx.contiguous(ids.reshape(-1).astype(mx.uint32))
    else:
        ids=mx.zeros((1,),dtype=mx.uint32)
        count=128000
    return tuple(_kernel("tied_restore","P IDS","W S B")(
        inputs=[table,ids],template=[("GATHER",gather)],grid=(256*count,1,1),
        threadgroup=(128,1,1),output_shapes=[(count,256),(count,32),(count,32)],
        output_dtypes=[mx.uint32,mx.bfloat16,mx.bfloat16]))


class TiedEmbedding(nn.Module):
    def __init__(self,packed):
        super().__init__()
        self.packed=packed
        self.bits=4
        self.group_size=64
        self.mode="affine"

    def __call__(self,x):
        w,s,b=restore(self.packed,x)
        y=mx.dequantize(w,s,b,group_size=64,bits=4,mode="affine")
        return y.reshape(*x.shape,2048)

    def as_linear(self,x):
        w,s,b=restore(self.packed)
        return mx.quantized_matmul(x,w,s,b,transpose=True,group_size=64,bits=4,mode="affine")


def equal_bits(x,y):
    if x.shape!=y.shape or x.dtype!=y.dtype:return False
    if x.dtype==mx.bfloat16:x,y=x.view(mx.uint16),y.view(mx.uint16)
    return bool(mx.array_equal(x,y).item())


def attach(g,i,model,*,audit=False):
    # The head must already be transposed in the streaming 16-row layout.
    old=model.embed_tokens
    if (old.bits,old.group_size,old.weight.shape)!=(4,64,(128000,256)):
        raise ValueError("Unexpected MLX embedding")
    table=import_buffer(g,i)
    view=TiedEmbedding(table)
    if audit:
        controls=(old.weight,old.scales,old.biases)
        for a,b in zip(controls,restore(table),strict=True):
            if not equal_bits(a,b):raise ArithmeticError("Packed tied matrix changed bits")
        for start in range(0,128000,2048):
            ids=mx.arange(start,min(start+2048,128000))
            if not equal_bits(old(ids),view(ids)):raise ArithmeticError("Wrong token embedding")
        x=mx.sin(mx.arange(2048,dtype=mx.float32)*.3).reshape(1,1,2048).astype(mx.bfloat16)
        if not equal_bits(old.as_linear(x),view.as_linear(x)):raise ArithmeticError("Wrong tied projection")
    model.embed_tokens=view
    return int(table.size)*4
