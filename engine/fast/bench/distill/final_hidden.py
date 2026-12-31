"""Rebuild teaching features at the output of the final LFM3 layer.

Only for offline training. The fifth DFlash tap is the residual after layer
22. Layer 23 has a seven-tap convolution and no attention. Consequently the
logged residuals, the original first-chunk size, and the unmodified target
weights determine its final hidden states. The prefix itself is never used
as an output label. No hidden features are retained across files.
"""
from functools import lru_cache
import os
from pathlib import Path
import mlx.core as mx
import numpy as np
from qmetal import ROOT
from prompt_ops import conv7,sandwich
from bench_qmetal import Source,reference


@lru_cache(None)
def projection(indexed=False):
    # One independent SIMD group per four output channels and position.
    # An option reads only the 32 vocabulary rows recorded by the teacher.
    body=(ROOT/"qmv.metal").read_text().replace("X + m * K","X + thread_position_in_grid.y * K")
    body=body.replace("Y[m * N","Y[thread_position_in_grid.y * N")
    inputs=["X","W","S","B"]
    if indexed:
        body=body.replace("(row0 + r) * K","uint(Ids[thread_position_in_grid.y*N+row0+r]) * K")
        inputs+=["Ids"]
    return mx.fast.metal_kernel(name="teach_qmv_"+("rows" if indexed else "full"),
        input_names=inputs,output_names=["Y"],source=body)


def single(x,weights,ids=None):
    w,s,b=weights
    k=x.shape[-1]
    m=x.size//k
    width=w.shape[0] if ids is None else ids.shape[1]
    if (x.dtype!=mx.bfloat16 or w.dtype!=mx.uint32 or k!=w.shape[1]*8 or k%512 or width%4 or
        (ids is not None and (ids.shape[0]!=m or ids.dtype!=mx.int32))):
        raise ValueError("Unexpected single-token QMV shape")
    ins=[x,w,s,b] if ids is None else [x,w,s,b,ids]
    return projection(ids is not None)(inputs=ins,template=[("R",4),("M",1),("K",k),("N",width),("T",mx.bfloat16)],
        grid=(width//4*32,m,1),threadgroup=(min(128,width//4*32),1,1),
        output_shapes=[(*x.shape[:-1],width)],output_dtypes=[mx.bfloat16])[0]


class LastLayer:
    def __init__(self,path=None):
        src=Source(path or os.environ["TARGET"])
        def field(k):return src.tensor("layers.23."+k+".weight")
        self.n0=field("operator_norm")
        self.n1=field("post_operator_norm")
        self.n2=field("ffn_norm")
        self.n3=field("post_ffn_norm")
        self.n4=src.tensor("embedding_norm.weight")
        self.w=field("conv.conv").reshape(2048,7,1)
        self.ops=[src.proj(23,k) for k in ("in","out","w1","w3","w2")]
        mx.eval(self.ops,self.w,self.n0,self.n1,self.n2,self.n3,self.n4)

    def __call__(self,residual,prompt_len):
        # The archive contains one prefix chunk followed by ordinary
        # single-token arithmetic starting at the final prompt position.
        if not 1<=prompt_len<=min(residual.shape[0]-1,2049):
            raise ValueError("Expected one prompt chunk and at least one target")
        h=residual[None]
        w0,wo,w1,w3,w2=self.ops
        u=mx.fast.rms_norm(h,self.n0,1.e-5)
        b=prompt_len-1
        last=single(u[:,b:],w0)
        prefix=reference(u[:,:b],w0) if b else None
        bcx=mx.concatenate([prefix,last],axis=1) if b else last
        conv,_=conv7(bcx,self.w,mx.zeros((1,6,2048),mx.bfloat16),8)
        o=single(conv[:,prompt_len:],wo)
        h,x=sandwich(o,h[:,prompt_len:],self.n1,self.n2)
        g=single(x,w1)
        up=single(x,w3)
        y=single((g*mx.sigmoid(g))*up,w2)
        _,z=sandwich(y,h,self.n3,self.n4)
        return z[0]


def targets(layer,raw,prompt_len):
    if raw.dtype!=np.uint16 or raw.ndim!=3 or raw.shape[1:]!=(5,2048):
        raise TypeError("Expected the five archived BF16 residuals")
    x=mx.array(np.ascontiguousarray(raw[:,-1])).view(mx.bfloat16)
    z=mx.stop_gradient(layer(x,prompt_len))
    mx.eval(z)
    return z


def align_hidden(student,y,label,weights):
    # Weight dimensions by inverse output RMSNorm scale to compare latent
    # directions BEFORE the token head's large, fixed channel weights.
    z=label["future_hidden"].astype(mx.float32)
    pred=y.astype(mx.float32)
    inv=1./mx.maximum(mx.abs(student.out_weight.astype(mx.float32)),1.e-2)
    def unit(v):
        h=v*inv
        return h*mx.rsqrt(mx.sum(h*h,axis=-1,keepdims=True)+1.e-10)
    distance=1.-mx.sum(unit(pred)*unit(z),axis=-1)
    return mx.sum(weights*distance)/mx.maximum(1.,mx.sum(weights))
