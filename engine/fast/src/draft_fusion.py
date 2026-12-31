"""Fused DFlash2 W_gate, W_up, SwiGLU for M=8. Output has 6144 columns."""
from draft_packed import body,pack


def source(split,swizzled):
    raw=body()
    if split:
        raw=raw.replace("const uint sub=simdgroup_index_in_threadgroup;",
                        """const uint sub=simdgroup_index_in_threadgroup%SP;
const uint which=simdgroup_index_in_threadgroup/SP;""")
    raw=raw[:raw.index("threadgroup float2 partial")]
    row="start/4+which" if split else "start/8+t"
    if not swizzled:row="start/8+which*(N/16)" if split else "start/16+t*(N/16)"
    raw=raw.replace("(start/8+t)",f"({row})")
    partial=("partial[which][sub][lane]=float2(acc[0][0].thread_elements()[0],acc[0][0].thread_elements()[1]);"
             if split else """#pragma clang loop unroll(full)
for(int t=0;t<2;t++)
    partial[t][sub][lane]=float2(acc[t][0].thread_elements()[0],acc[t][0].thread_elements()[1]);""")
    return raw+"\nthreadgroup float2 partial[2][SP][32];\n"+partial+r"""
threadgroup_barrier(mem_flags::mem_threadgroup);
if(simdgroup_index_in_threadgroup==0){
    float2 gate=0, up=0;
    #pragma clang loop unroll(full)
    for(int s=0;s<SP;s++){
        gate+=partial[0][s][lane];
        up+=partial[1][s][lane];
    }
    half2 a=half2(gate);
    half2 y=(a*half2(1.f/(1.f+fast::exp(-float2(a)))))*half2(up);
    const uint offset=threadgroup_position_in_grid.x*8+r;
    Y[c*(N/2)+offset]=y.x;
    Y[(c+1)*(N/2)+offset]=y.y;
}
"""


def weights(w,swizzled):
    if swizzled:
        w=tuple(a.reshape(2,-1,8,a.shape[-1]).transpose(1,0,2,3).reshape(a.shape) for a in w)
    return pack(w,True)


def add(g,w,x,y,style,prepacked=None):
    split=style%2==0
    swizzled=style>2
    n,k=w[0].shape[0],w[0].shape[1]*8
    if (n,k)!=(12288,2048) or k//w[1].shape[1]!=32:raise ValueError("DFlash M8 only")
    packed=g.copy(weights(w,swizzled)) if prepacked is None else prepacked
    sp=4
    threads=sp*32*(2 if split else 1)
    g.add(f"d_swiglu_{style}","half X,uint P,half* Y",source(split,swizzled),
          [x,packed,y],n//16*threads,threads,M=8,N=n,K=k,SP=sp,BN=8 if split else 16,
          G=32,AFFINE=False,PLANAR=True)
    return packed
