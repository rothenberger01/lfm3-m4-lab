"""Low-rank residuals on DFlash2 normalization outputs, independent of Q4.

Both the index and the coefficient order are fixed: 2*i and 2*i+1 are
the attention and FF inputs of layer i; 10 is the final normalized output.
None of these affect the shared context projection or LFM3.
"""
import mlx.core as mx
import numpy as np

SITES=11
K=2048
KEY="draft_ab"
RANKS=(16,32,64)


def shape(rank):
    if rank not in RANKS:raise ValueError("Choose draft rank 16, 32 or 64")
    return (SITES,2,rank,K)


def initial(rank):
    # Rademacher input sketch, unit expected variance for each component.
    # PCG64 and the seed define the exact matrix shared by all checkpoints.
    bits=np.random.Generator(np.random.PCG64(601927)).integers(0,2,(SITES,rank,K),dtype=np.int8)
    return ((bits.astype(np.float32)*2.-1.)*np.float32(K**-.5))


def weights(base,deltas,strength,dtype):
    a=(base+deltas[:,0]*strength).astype(dtype)
    b=(deltas[:,1]*strength).astype(dtype)
    return a,b


def install(raw,strength):
    if (raw.ndim!=4 or raw.shape!=shape(raw.shape[2]) or raw.dtype!=np.float32
            or not np.isfinite(raw).all()):
        raise ValueError("Incorrect rank adapter")
    a,b=weights(mx.array(initial(raw.shape[2])),mx.array(raw),strength,mx.float16)
    mx.eval(a,b)
    if not all(bool(mx.all(mx.isfinite(v)).item()) for v in (a,b)):
        raise ValueError("Rank adapter overflows FP16")
    return a,b


def apply(x,params,site):
    a,b=params
    z=x@a[site].T
    return x+(z@b[site])


# A row's dot uses 32-lane reduction. Reuse the same 2048 coefficients
# over TT consecutive rows. Different rows correspond to the same request.
DOWN=r"""
const uint lane=thread_index_in_simdgroup;
const uint id=thread_position_in_grid.x>>5;
const uint f=id%R;
const uint first=(id/R)*TT;
float acc[TT]={};
#pragma clang loop unroll(full)
for(uint j=lane*4;j<2048;j+=128){
    const float4 v=float4(*(device const half4*)(A+2048*f+j));
    #pragma clang loop unroll(full)
    for(int i=0;i<TT;i++)
        acc[i]+=dot(v,float4(*(device const half4*)(X+2048*(first+i)+j)));
}
#pragma clang loop unroll(full)
for(int i=0;i<TT;i++){
    const float a=simd_sum(acc[i]);
    if(lane==0)Z[(first+i)*R+f]=half(a);
}
"""

# Each SG expands all 8 positions and 8 columns. There is one writer
# per input element, and the read of X uses that same lane.
UP=r"""
const uint lane=thread_index_in_simdgroup;
const uint first=(thread_position_in_grid.x>>5)*8;
const uint r=((lane>>2)&4u)|((lane>>1)&3u);
const uint c=((lane>>1)&4u)|((lane&1u)*2u);
auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
#pragma clang loop unroll(full)
for(uint j=0;j<R;j+=8){
    simdgroup_matrix<half,8,8> z,b;
    const half2 x=*(device const half2*)(Z+r*R+j+c);
    const half2 w=*(device const half2*)(B+(j+r)*2048+first+c);
    z.thread_elements()[0]=x.x;
    z.thread_elements()[1]=x.y;
    b.thread_elements()[0]=w.x;
    b.thread_elements()[1]=w.y;
    simdgroup_multiply_accumulate(acc,z,b,acc);
}
device half2 *out=(device half2*)(X+r*2048+first+c);
*out+=half2(half(acc.thread_elements()[0]),half(acc.thread_elements()[1]));
"""


class Adapter:
    def __init__(self,g,params,tile=2):
        a,b=params
        rank=a.shape[1]
        if (tile not in (1,2,4,8) or a.shape!=b.shape or a.shape!=shape(rank)[:1]+(rank,K)
                or a.dtype!=mx.float16 or b.dtype!=mx.float16):
            raise ValueError("Unsupported draft rank tensors")
        self.g,self.rank,self.tile=g,rank,tile
        self.a,self.b=g.copy(a),g.copy(b)
        self.z=g.bytes(8*rank*2)
        self.n=0

    def add(self,x):
        rank,g,t=self.rank,self.g,self.tile
        if self.n>=SITES:raise ValueError("Too many adapter applications")
        offset=self.n*rank*K*2
        g.add(f"draft_down_{rank}_{t}","half X,half A,half* Z",DOWN,
              [x,(self.a,offset),self.z],rank*(8//t)*32,128,R=rank,TT=t)
        g.add(f"draft_up_{rank}","half Z,half B,half* X",UP,
              [self.z,(self.b,offset),x],(K//8)*32,128,R=rank)
        self.n+=1
