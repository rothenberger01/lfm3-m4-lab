"""Give MLX a read-only view of a native MTLBuffer via DLPack.

The unversioned capsule is deliberately private and consumed immediately.
The producer holds an independent strong reference to the MTLBuffer until
the consumer releases it. A rejected import is cleaned up explicitly.
"""
import ctypes as ct
import numpy as np
import mlx.core as mx
from metal_graph import ptr,declare,Ptr,Int

export=declare("weight_export",Ptr,Ptr,Int)
abandon=declare("weight_abandon",None,Ptr)
new_cap=ct.PYFUNCTYPE(ct.py_object,ct.c_void_p,ct.c_char_p,ct.c_void_p)(
    ("PyCapsule_New",ct.pythonapi))
release=declare("weight_capsule_release",None,Ptr)
live=declare("weight_live",Int)
NAME=b"dltensor"


class _Source:
    def __init__(self,cap):self.cap=cap
    def __dlpack_device__(self):return (8,0)
    def __dlpack__(self,stream=None,*,max_version=None,copy=None,dl_device=None):
        if self.cap is None or copy or dl_device not in (None,(8,0)):
            raise BufferError("Only a single direct Metal view is available.")
        cap,self.cap=self.cap,None
        return cap


def import_buffer(g,index):
    if index not in g.constants or g.placement:raise ValueError("Expected a shared Metal constant")
    address=ptr(g.g,index)
    h=export(g.g,index)
    if not h:raise ValueError("Empty or private weight buffer")
    try:
        capsule=new_cap(h,NAME,ct.cast(release,ct.c_void_p))
    except BaseException:
        abandon(h)
        raise
    tensor=mx.from_dlpack(_Source(capsule),copy=False)
    if tensor.size*4!=g.sizes[index] or tensor.dtype!=mx.uint32:
        raise RuntimeError("Inconsistent packed matrix shape")
    if np.asarray(tensor).ctypes.data!=address:
        raise RuntimeError("MLX changed the shared Metal pointer")
    return tensor
