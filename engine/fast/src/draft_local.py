"""Signed local attention path. Only affects proposals in the DFlash2 graph.

V[p-8:p] holds already accepted context. V[p:p+8] holds the known anchor
and seven masks of this step. Padding up to width 16 is not read here.
"""
import mlx.core as mx
import numpy as np

KEY="local_value"
GROUPS=(1,2,4,8,16,32)


def shape(groups):
    if groups not in GROUPS:raise ValueError("Local groups must divide the 32 four-vectors")
    # layer, KV head, channel group, query subhead, mask index, source index
    return (5,4,groups,4,8,16)


def install(raw,strength):
    if (raw.ndim!=6 or raw.shape!=shape(raw.shape[2]) or raw.dtype!=np.float32
        or not np.isfinite(raw).all()):
        raise ValueError("Malformed local value adapter")
    val=(raw*float(strength)).astype(np.float16)
    if not np.isfinite(val).all():raise ValueError("Local value overflow")
    return mx.array(val)


def apply(att,cv,v,pos,param):
    """Handle each training anchor separately, without spreading targets."""
    n=pos.size
    groups=param.shape[1]
    width=128//groups
    idx=pos[:,None]+mx.arange(-8,0,dtype=mx.int32)[None,:]
    prev=cv[0].transpose(1,0,2)[mx.maximum(0,idx)]
    prev=mx.where(idx[:,:,None,None]>=0,prev,mx.zeros_like(prev)).transpose(0,2,1,3)
    values=mx.concatenate([prev,v[:,:,:8,:]],axis=2)
    values=values.reshape(n,4,16,groups,width).transpose(0,1,3,2,4)
    delta=param.reshape(1,4,groups,32,16).astype(values.dtype)@values
    delta=delta.transpose(0,1,3,2,4).reshape(n,16,8,128)
    return (att.astype(mx.float32)+delta.astype(mx.float32)).astype(att.dtype)


LOCAL=r"""
uint t=thread_position_in_grid.x;
uint g=t%32, lane=t/32;
uint h=lane%16;
uint p=CTL[0];
uint feature=g*4;
const device half* src=V+((h/4)*CAP+p)*128+feature;
uint group=g/(32/GROUPS);
float4 acc=0;
#pragma clang loop unroll(full)
for(int j=0;j<16;j++){
    if(int(p)+j>=8){
        half4 v=*(device const half4*)(src+((j-8)*128));
        acc+=float(W[(lane*16+j)*GROUPS+group])*float4(v);
    }
}
device half4* a=(device half4*)(Z+t*4);
*a=half4(float4(*a)+acc);
"""


def packed(weights):
    # (4,g,4,8,16) -> (8,16,16,g)
    return mx.contiguous(weights.transpose(3,0,2,4,1))


def add(graph,ctl,val,out,weights,cap):
    graph.add("dlocal","uint CTL,half V,half* Z,half W",LOCAL,
              [ctl,val,out,graph.copy(packed(weights))],4096,128,
              GROUPS=weights.shape[1],CAP=cap)
