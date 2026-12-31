"""One copy of the six full-attention stores for one serial request stream.
MLX consumes a non-owning view of the same two Metal buffers as verification.
A DLPack owner retains each MTLBuffer independently of the graph lifetime.

Every append writes fresh rows via the CPU only after the MLX producer has
finished. A subsequent MLX invocation reads a view ending at the new offset.
No MLX arithmetic is run on inactive slots or stale speculative candidates.
This is a serial protocol, not a concurrent mutable-array facility.
"""
import ctypes as ct
import numpy as np
import mlx.core as mx
from metal_graph import bits,ptr
from prepack_view import _Source,export,new_cap,release,abandon,NAME

def read_view(g,index):
    if g.placement or index in g.constants:raise ValueError("Expected shared mutable storage")
    address=ptr(g.g,index)
    t=export(g.g,index)
    if not address or not t:raise ValueError("Missing shared attention storage")
    try:cap=new_cap(t,NAME,ct.cast(release,ct.c_void_p))
    except BaseException:
        abandon(t)
        raise
    u=mx.from_dlpack(_Source(cap),copy=False)
    assert u.size*4==g.sizes[index] and u.dtype==mx.uint32
    a=u.view(mx.uint16)
    assert np.asarray(a).ctypes.data==address
    return a

class Owner:
    def __init__(self,v):
        from ring import offset
        assert v.proposer==(1024,64)
        self.keep=v.g
        self.planes={}
        arrays=[read_view(v.g,i) for i in (v.kc,v.vc)]
        assert sum(a.size*2 for a in arrays)==v.kv_bytes
        for kind,i in v.kinds:
            if kind=="conv" or i%2:continue
            start=offset(i,v.cap,True)*128
            size=4*v.cap*128
            assert start+size==offset(i+1,v.cap,True)*128
            mx_buffers=[]
            cpu=[]
            for a,id_ in zip(arrays,(v.kc,v.vc),strict=True):
                r=a[start:start+size].reshape(1,4,v.cap,128)
                c=v.viewkv(id_,i)
                assert np.asarray(r).ctypes.data==c.ctypes.data
                assert c.shape==r.shape[1:] and c.dtype==np.uint16 and c.flags.c_contiguous
                cpu.append(c)
                mx_buffers.append(r.view(mx.bfloat16))
            self.planes[i]=tuple(mx_buffers),tuple(cpu)
        assert set(self.planes)=={0,2,4,6,8,10}

def append(cpu,start,end,k,v):
    assert end>start>=0 and end<=cpu[0].shape[1]
    # eval is synchronous, both producers depend on the previous layer.
    # Never retain an unevaluated consumer across a write to an earlier row.
    mx.eval(k,v)
    for plane,source in zip(cpu,(k,v),strict=True):
        dst=plane[:,start:end,:]
        data=bits(source)[0]
        assert data.shape==dst.shape and data.dtype==dst.dtype
        np.copyto(dst,data,casting="no")
