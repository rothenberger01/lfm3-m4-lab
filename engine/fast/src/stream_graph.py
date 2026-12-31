"""Coalesce two neighboring 8-row tile loads for fixed-geometry M=8 Q4."""
import mlx.core as mx
from qmetal import _kernel, _weights
from fold_graph import read_kernel


def stream_pack(weight,scales,biases,*,gated=False):
    n,k=_weights(weight,scales,biases)
    if k%512:
        raise ValueError("The input width must be divisible by 512")
    return _kernel("stream_pack","W S B","P")(
        inputs=[weight,scales,biases],
        template=[("K",k),("N",n),("GATED",gated)],
        grid=(n//8*(k//64)*32,1,1),threadgroup=(128,1,1),
        output_shapes=[(n//16,k//64,144)],output_dtypes=[mx.uint32])[0]


def add_stream(owner,w,x,y,gated=False,*,variant=1,bf16=False,packed=None):
    g=owner.g
    n,k=w[0].shape[0],w[0].shape[1]*8
    # Combined Q + K + V + 16 gate channels have 3088 outputs. That
    # projection uses the 16-row t1 configuration even in a t3/t4 graph.
    if n==3088 and variant in (3,4):
        variant=1
    bn=16 if variant<=2 else 32
    dual=variant in (2,4)
    if owner.m!=8 or k not in (2048,7680) or n%bn or variant not in (1,2,3,4):
        raise ValueError("Requires M=8, supported widths and variant 1 to 4")
    if not hasattr(owner,"fold_xp"):
        owner.fold_xp=g.bytes(8*7680*2)
        owner.fold_mask=g.bytes(7680//64*4)
    if packed is None:
        packed=g.copy(stream_pack(*w,gated=gated))
    meta=[owner.fold_xp,owner.sums,owner.fold_mask]
    g.add(f"sigma_ftz_{k}_1","T X,T* XP,float* SUMS,uint* MASK",read_kernel("fold_ftz"),
          [x,*meta],k//64*32,128,K=k,MODE=1)
    suffix=f"{n}_{k}_{int(gated)}_{variant}_{int(bf16)}"
    shader=("using F = bfloat;\n" if bf16 else "using F = float;\n")+read_kernel("stream8")
    g.add("q_stream_"+suffix,"uint P,T XP,float SUMS,uint MASK,T* Y",shader,
          [packed,*meta,y],n//bn*256,256,K=k,N=n,GATED=gated,BN=bn,DUAL=dual)
