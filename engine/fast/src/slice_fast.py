"""Cheap conservative bound for the split-plane greedy head.

A token and a vocabulary item each provide a single 32-dimensional norm.
Per-row coefficients are precomputed at load time. No side information from
past generations is used by the scan or refinement.
"""
from metal_graph import metal
from slice3 import ARGMAX,FILTER
import mlx.core as mx

def norms(w,half,tight=False):
    s=mx.abs(w[1].astype(mx.float32))
    b=mx.abs(w[2].astype(mx.float32))
    # Wider half bound includes input / weight rounding and possible FTZ
    # of a nearly cancelled coefficient. The model's min nonzero affine
    # scale is 0.001220703125, its biases fit in [−0.272,0.207].
    r=.55*s+.002*b+.00013 if half else .512*s+.0005*b
    # In the scaled half variant the smallest normal coefficient is
    # 2^-14 / 512. The two conversions can each flush this much. The
    # gamma allowance also covers FP32 accumulation and the BF16 QMV.
    if tight:r=.515*s+.0013*b+3e-7
    return mx.sqrt(mx.sum(r*r,axis=1))*1.001

TOKEN=r"""
const uint i=thread_position_in_grid.x,l=thread_index_in_simdgroup;
const uint row=threadgroup_position_in_grid.x,sg=simdgroup_index_in_threadgroup;
float2 x=abs(float2(*(device const vec<T,2>*)(X+2*i)));
bool unsafe=any((x!=0.f)&(x<0x1.0p-80f))||any(x>(FP16?512.f:0x1.0p+80f))||!all(isfinite(x));
float sum=simd_sum(x.x+x.y);
if(simd_any(unsafe))sum=INFINITY;
threadgroup float v[32];
if(!l)v[sg]=sum*sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0){
    float n=sqrt(simd_sum(v[l]))*1.001f;
    if(!l)RX[row]=n;
}
"""

def body(half,tight=False):
    src=metal("slice3_scan")
    src=src.replace("float2 bounds[NT]={};","")
    a=src.index("    float2 sums[2]")
    b=src.index("    for(int t=0;t<NT;t++){",a)
    src=src[:a]+"    #pragma clang loop unroll(full)\n"+src[b:]
    a=src.index("        const uint2 sb")
    b=src.index("    }\n    #pragma",a)
    src=src[:a]+"""
        const uint sb=P[3*L+tile*16+r*2+(c>>2)];
        float scale=as_type<float>(sb<<16),bias=as_type<float>(sb&0xffff0000u);
        sc[t]=scale*2.f;
        b[t]=fma(scale,(FP16?.5f:-2047.5f),bias);
"""+src[b:]
    src=src.replace("half2 q=as_type<half2>(pair|0x64006400u)-1024.h;\n                float2 v=fma(float2(q),sc[t],b[t]);",
                    """half2 q=as_type<half2>(pair|0x64006400u);
                auto v="""+("fma(q-1024.h,half2(sc[t]),half2(b[t]));" if half else "fma(float2(q),float2(sc[t]),float2(b[t]));"))
    src=src.replace("F(x0[j])","F(x0[j]*(FP16?64.f:1.f))").replace("F(x1[j])","F(x1[j]*(FP16?64.f:1.f))")
    src=src.replace("threadgroup float4 sums","threadgroup float2 sums").replace("=float4(float(acc[t]","=float2(float(acc[t]").replace(",bounds[t]);",");")
    src=src.replace("float4 all=0;","float2 all=0;").replace("A[pos]=all[j];\n        U[pos]=all[j]+all[j+2]+0.00001f;","A[pos]=all[j]*(FP16?0.015625f:1.f);")
    if tight:
        src=src.replace("sc[t]=scale*2.f;","sc[t]=scale*1024.f;")
        src=src.replace("b[t]=fma(scale,(FP16?.5f:-2047.5f),bias);","b[t]=fma(scale,256.f,bias*512.f);")
        src=src.replace("FP16?0.015625f:1.f","FP16?0.000030517578125f:1.f")
    return "using F="+("half" if half else "float")+";\n"+src

def add(g,w,p,x,y,m,bn,sp,label,half=False,tight=False):
    N=128000;K=2048
    if m!=8 or bn not in (8,16,32) or sp not in (2,4,8,16):raise ValueError("Only m=8")
    ax=g.bytes(m*4)
    a=g.bytes(m*N*4)
    wn=g.copy(norms(w,half,tight))
    low=g.bytes(m*4)
    key="2" if tight else str(int(half))
    g.mark(label+"_prep")
    g.add("radius_x_"+key,"T X,float* RX",TOKEN,[x,ax],m*K//2,1024,FP16=half)
    g.mark(label+"_scan")
    g.add(f"slice3_fast_{bn}_{sp}_{key}","uint P,T X,float* A",
          body(half,tight),[p,x,a],N//bn*sp*32,sp*32,N=N,K=K,BN=bn,SP=sp,FP16=half)
    g.mark(label+"_pick")
    g.add("slice_lower","uint P,T X,float A,float* LOWER",
          ARGMAX.replace("EXACT",metal("slice3_exact")),[p,x,a,low],m*512,512,N=N,K=K)
    g.mark(label+"_filter")
    code=FILTER.replace("EXACT",metal("slice3_exact")).replace(
        "const float upper=U[i];","const float upper=A[i]+WN[i%N]*RX[row]+(FP16?.004f:.00001f);")
    g.add("slice_fast_finish_"+key,"uint P,T X,float A,float WN,float RX,float LOWER,T* Y",
          code,[p,x,a,wn,ax,low,y],m*N,256,N=N,K=K,FP16=half)
    g.mark(label+"_end")
    return a,(wn,ax,half),low
