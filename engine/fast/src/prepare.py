"""Host unpacking for draft tensors. GGUF metadata never supplies execution paths."""
import ctypes
from pathlib import Path
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=1)
def kernel():
    library=ctypes.CDLL(str(Path(__file__).resolve().parents[1]/"bin/prepare.dylib"))
    get=library.lfm_gguf_neon
    get.argtypes=[ctypes.c_int,ctypes.c_size_t,*([ctypes.c_void_p]*3)]
    get.restype=ctypes.c_int
    return get


def convert(blocks,fmt):
    if (fmt not in (2,8) or blocks.ndim!=3 or blocks.shape[-1]!={2:18,8:34}[fmt]
        or not blocks.flags.c_contiguous or blocks.dtype!=np.uint8):
        raise ValueError("Unexpected GGUF draft block")
    r,n,_=blocks.shape
    scales=None
    if fmt==2:
        out=np.empty((r,4*n),np.uint32)
        scales=np.empty((r,n),np.float16)
    else:
        out=np.empty((r,32*n),np.float16)
    if kernel()(fmt,r*n,blocks.ctypes.data,out.ctypes.data,scales.ctypes.data if fmt==2 else None):
        raise ValueError("Cannot unpack draft")
    return out,scales
