"""X is the left operand. A lane receives either two channels or gate/up."""
import mlx.core as mx
from fold_graph import read_kernel
from qmetal import _kernel,_weights

# Number of output channels, interleave pairs of tiles, rearrange activations.
FORMAT={
    1:(8,False,True),
    2:(16,False,True),
    3:(32,False,True),
    4:(16,True,True),
    5:(32,True,True),
    6:(16,False,False),
    7:(32,False,False),
    8:(16,True,False),
}


def transpose_pack(weight,scales,biases,*,gated=False,stream=False):
    n,k=_weights(weight,scales,biases)
    if k%512:
        raise ValueError("K must be divisible by 512")
    return _kernel("transpose_pack","W S B","P")(
        inputs=[weight,scales,biases],
        template=[("K",k),("N",n),("GATED",gated),("STREAM",stream)],
        grid=(n//8*(k//64)*32,1,1),threadgroup=(128,1,1),
        output_shapes=[(n//8,k//64,72)],output_dtypes=[mx.uint32])[0]


def add_transpose(owner,w,x,y,gated=False,*,variant=2,packed=None):
    g=owner.g
    n,k=w[0].shape[0],w[0].shape[1]*8
    if owner.m!=8 or k not in (2048,7680) or n%16 or variant not in FORMAT:
        raise ValueError("Requires M=8, known projections and a supported layout")
    bn,interleaved,prepare=FORMAT[variant]
    if n%bn:
        bn=16
    if not hasattr(owner,"fold_xp"):
        owner.fold_xp=g.bytes(8*7680*2)
        owner.fold_mask=g.bytes(7680//64*4)
    if packed is None:
        packed=g.copy(transpose_pack(*w,gated=gated,stream=interleaved))
    meta=[owner.sums,owner.fold_mask]
    g.add(f"sigma_transpose_{k}_{int(prepare)}","T X,T* XP,float* SUMS,uint* MASK",
          read_kernel("transpose_x"),[x,owner.fold_xp,*meta],k//64*32,128,K=k,PACK_X=prepare)
    suffix=f"{n}_{k}_{int(gated)}_{variant}"
    g.add("q_transpose_"+suffix,"uint P,T XP,float SUMS,uint MASK,T* Y",read_kernel("transpose8"),
          [packed,owner.fold_xp if prepare else x,*meta,y],n//bn*256,256,
          K=k,N=n,GATED=gated,BN=bn,STREAM=interleaved,PACK_X=prepare)
