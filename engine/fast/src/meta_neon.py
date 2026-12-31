"""AArch64 staging of affine metadata for the Metal graph.

All new paths preserve the two original BF16 words or reject the tensor.
The serializer accepts no library, symbol or output shape from a model.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np

@lru_cache(None)
def library():
    lib=ct.CDLL(str(Path(__file__).resolve().parents[1]/"bin/meta_neon.dylib"))
    pointer=ct.c_void_p
    p=lib.lfm_meta_pack
    p.argtypes=[pointer,pointer,ct.c_size_t,pointer,ct.c_int]
    p.restype=ct.c_int
    check=lib.lfm_meta_verify
    check.argtypes=[pointer,pointer,ct.c_size_t,ct.c_uint,ct.c_int,ct.c_int]
    check.restype=ct.c_int
    return p,check

def arrays(meta,output):
    if not isinstance(meta,np.ndarray) or meta.dtype!=np.uint32 or not meta.flags.c_contiguous:
        raise ValueError("Expected contiguous uint32 metadata")
    if (not isinstance(output,np.ndarray) or output.dtype!=np.uint16 or
        output.shape!=meta.shape or not output.flags.c_contiguous or
        not output.flags.writeable or np.shares_memory(output,meta)):
        raise ValueError("Need a separate writable ushort plane")

def check(meta,output,mode):
    arrays(meta,output)
    _,fn=library()
    return fn(meta.ctypes.data,output.ctypes.data,meta.size,mode.base,mode.wide,mode.zero)==1

def encode(meta,kind="neon",out=None,fallback=True):
    from mul16 import Format,encode as original
    if kind not in ("neon","divide"):raise ValueError("Select neon or divide")
    if out is None:out=np.empty(meta.shape,np.uint16)
    arrays(meta,out)
    if meta.size and not meta.size%8:
        desc=np.empty(3,np.uint32)
        fn,_=library()
        status=fn(meta.ctypes.data,out.ctypes.data,meta.size,desc.ctypes.data,int(kind=="neon"))
        if status<0:raise ArithmeticError("Metadata interface rejected shape")
        if status==0:
            mode=Format(int(desc[0]),bool(desc[1]),bool(desc[2]))
            return out,mode
    if fallback:
        code,mode=original(meta)
        if code is not None:
            out[:]=code
            return out,mode
    return None,None

def upload(g,raw,kind):
    from bank17 import QWORDS,N,K
    if raw.dtype!=np.uint32 or raw.shape!=(N*(K//64)*9,):raise ValueError("Expected interleaved W13")
    size=QWORDS*4+(N*K//64)*2
    slot=g.bytes(size)
    plane=g.view(slot,np.uint32)
    # This buffer becomes read-only after filling it here. Packing checks
    # the written header against all original FP32 scale/bias bit pairs.
    plane[:QWORDS]=raw[:QWORDS]
    result,mode=encode(raw[QWORDS:],kind,plane[QWORDS:].view(np.uint16))
    if result is None:raise ArithmeticError("Nonrepresentable W13 metadata")
    if not np.array_equal(raw[:QWORDS],plane[:QWORDS]):
        raise ArithmeticError("W13 payload transfer failed")
    g.constants.add(slot)
    return slot,mode
