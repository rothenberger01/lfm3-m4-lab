"""Argmax with an upper-bound scan of the 3-bit plane and exact Q4 refinement.

Experimental, benchmark separately. The projection exposed to the caller has
a finite sentinel (-65536) for pruned entries. Only a greedy consumer may use it.
For small scores the whole row is restored for the MLX log-softmax tie test.
"""
import mlx.core as mx
from qmetal import _kernel
from metal_graph import metal

def pack(w):
    k,n=2048,128000
    if w[0].shape!=(n,256) or w[1].shape!=(n,32) or w[2].shape!=(n,32):raise ValueError("Q4 g64 LFM3 head only")
    return _kernel("slice3_pack","W S B","P")(
        inputs=list(w),template=[("N",n),("K",k)],grid=(k*n//32,1,1),
        threadgroup=(128,1,1),output_shapes=[(n,288)],output_dtypes=[mx.uint32])[0]

ABS=r"""
uint i=thread_position_in_grid.x;
const float2 v=abs(float2(*(device const vec<T,2>*)(X+2*i)));
const bool unsafe=any((v!=0.f)&(v<0x1.0p-80f)) || any(v>0x1.0p+80f) || !all(isfinite(v));
float s=simd_sum(v.x+v.y);
if(simd_any(unsafe))s=INFINITY;
if(!(i&31u))ABSX[i>>5]=s;
"""
ARGMAX=r"""
uint row=threadgroup_position_in_grid.x;
uint lane=thread_index_in_simdgroup;
uint sg=simdgroup_index_in_threadgroup;
uint t=sg*32+lane;
float top=-INFINITY;
uint which=0;
for(uint i=t;i<N;i+=512){
    float score=A[row*N+i];
    if(score>top){top=score;which=i;}
}
float peak=simd_max(top);
uint selected=simd_min(top==peak?which:uint(N));
threadgroup float scores[16];
threadgroup uint ids[16];
if(!lane){scores[sg]=peak;ids[sg]=selected;}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(!sg){
    float s=lane<16?scores[lane]:-INFINITY;
    float maxv=simd_max(s);
    uint vocab=min(simd_min(s==maxv?ids[lane&15u]:uint(N)),uint(N-1));
    EXACT
    if(!lane)LOWER[row]=float(exact_value);
}
"""
FILTER=r"""
const uint i=thread_position_in_grid.x;
const uint lane=thread_index_in_simdgroup;
const uint row=i/N;
const float lower=LOWER[row];
const float upper=U[i];
bool pending=lower<=8.f || !isfinite(lower) || !isfinite(upper) || float(T(upper))>=lower;
// A skipped row exists only with an exact lower bound >8. Use a finite
// sentinel so the generic invalid-logit detector does not request a retry.
T value=T(-65536.f);
while(simd_any(pending)){
    uint owner=simd_min(pending?lane:32u);
    uint vocab=((i&~31u)+owner)-row*N;
    EXACT
    if(lane==owner){value=exact_value;pending=false;}
}
Y[i]=value;
"""

def add(g,p,x,y,m,bn,sp,label):
    N=128000;K=2048
    if m!=8 or bn not in (8,16,32) or sp not in (2,4,8,16):raise ValueError("Only m=8")
    ax=g.bytes(m*32*4)
    a=g.bytes(m*N*4)
    u=g.bytes(m*N*4)
    low=g.bytes(m*4)
    g.mark(label+"_prep")
    g.add("slice_abs","T X,float* ABSX",ABS,[x,ax],m*K//2,256)
    g.mark(label+"_scan")
    g.add(f"slice3_scan_{bn}_{sp}","uint P,T X,float ABSX,float* A,float* U",
          "using F=float;\n"+metal("slice3_scan"),[p,x,ax,a,u],N//bn*sp*32,sp*32,N=N,K=K,BN=bn,SP=sp,FP16=False)
    g.mark(label+"_pick")
    g.add("slice_lower","uint P,T X,float A,float* LOWER",
          ARGMAX.replace("EXACT",metal("slice3_exact")),[p,x,a,low],m*512,512,N=N,K=K)
    g.mark(label+"_filter")
    g.add("slice_finish","uint P,T X,float U,float LOWER,T* Y",
          FILTER.replace("EXACT",metal("slice3_exact")),[p,x,u,low,y],m*N,256,N=N,K=K)
    g.mark(label+"_end")
    return a,u,low
