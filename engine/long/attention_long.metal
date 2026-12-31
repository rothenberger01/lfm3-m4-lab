// Long-context tree attention. Algorithm derived from the MLX v0.33.0
// sdpa_vector variants (MIT, see ../fast/src/MLX-LICENSE.txt) and ref/gqa2.
// Each SIMD group owns stripes g and g+32 when MLX would run two kernels.
// Keep the intermediate BF16 round, but avoid writing the partials to DRAM.
const uint group=threadgroup_position_in_grid.y;
const uint m=group/(16/HQ);
const uint h=(group%(16/HQ))*HQ;
const uint base=m*16u+h;
const uint kv=h>>2;
const uint lane=thread_index_in_simdgroup;
const uint sg=simdgroup_index_in_threadgroup;
const uint prefix=CTL[0];
const uint end=prefix+clamp(PATH[m*9u],1u,8u);
const bool two=end>=4096u;
const uint stride=two?64u:32u;
using B4=vec<T,4>;
const device T* kp=Kcache+kv*(CAP*128)+4*lane;
const device T* vp=Vcache+kv*(CAP*128)+4*lane;
float4 q[HQ];
float4 acc[HQ][2]={};
float best[HQ][2],weight[HQ][2]={};
#pragma clang loop unroll(full)
for (int j=0;j<HQ;++j) {
    q[j]=float4(*(device const B4*)(Q+(base+j)*128+4*lane))*0.08838834764831845f;
    best[j][0]=best[j][1]=-3.402823466e+38f;
}
#pragma clang loop unroll(disable)
for (uint i=sg;i<end;i+=stride) {
    #pragma clang loop unroll(full)
    for(int part=0;part<2;++part) {
        const uint a=i+32u*part;
        if (part!=0 && (!two||a>=end)) continue;
        const uint source=a<prefix?a:prefix+min(7u,PATH[m*9u+1u+a-prefix]);
        const float4 key=float4(*(device const B4*)(kp+128u*source));
        const float4 val=float4(*(device const B4*)(vp+128u*source));
        #pragma clang loop unroll(full)
        for(int j=0;j<HQ;++j) {
            float z=0.0f;
            #pragma clang loop unroll(full)
            for (int c=0;c<4;++c) z+=q[j][c]*key[c];
            z=simd_sum(z);
            const float high=max(best[j][part],z);
            const float f=fast::exp(best[j][part]-high);
            const float e=fast::exp(z-high);
            weight[j][part]=weight[j][part]*f+e;
            acc[j][part]=acc[j][part]*f+e*val;
            best[j][part]=high;
        }
    }
}
// For HQ=2 the two arrays together use exactly 32 KiB.
threadgroup float4 stats[HQ][32];
threadgroup float4 values[HQ][31][32];
#pragma clang loop unroll(full)
for (int j=0;j<HQ;++j) if(lane==0)
    stats[j][sg]=float4(best[j][0],weight[j][0],best[j][1],weight[j][1]);
threadgroup_barrier(mem_flags::mem_threadgroup);
float denom[HQ];
float4 localValue[HQ];
#pragma clang loop unroll(full)
for (int j=0;j<HQ;++j) {
    const float4 st=stats[j][lane];
    const float peak=simd_max(max(st.x,st.z));
    const float f=fast::exp(st.x-peak);
    const float b=two?fast::exp(st.z-peak):0.0f;
    float d=f*st.y;
    if(two) {
        if constexpr(ROUND_MODE==0) d+=b*st.w;
        else if constexpr(ROUND_MODE==1) d=fma(b,st.w,d);
        else d=fma(f,st.y,b*st.w);
    }
    denom[j]=simd_sum(d);
    const float first=simd_shuffle(f,sg);
    const float second=simd_shuffle(b,sg);
    float4 v=first*acc[j][0];
    if(two) {
        // The one-row reference stores a BF16 numerator and FP32
        // normalization statistics at this exact point.
        const float4 a0=float4(B4(acc[j][0]));
        const float4 a1=float4(B4(acc[j][1]));
        v=first*a0;
        if constexpr(ROUND_MODE==0) v+=second*a1;
        else if constexpr(ROUND_MODE==1) v=fma(float4(second),a1,v);
        else v=fma(float4(first),a0,second*a1);
    }
    localValue[j]=v;
    if (lane!=sg) values[j][(lane^sg)-1u][(lane+2u*sg)&31u]=v;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for (int j=0;j<HQ;++j) {
    const float4 trans=(sg==lane)?localValue[j]:values[j][(sg^lane)-1u][(sg+2u*lane)&31u];
    const float4 numer=simd_sum(trans);
    if (lane==0u) {
        const T logit=GATE[base+j];
        const T e=T(metal::precise::exp(metal::abs(float(logit))));
        const auto side=1/(1+e);
        const T sig=(logit<0)?side:1-side;
        const B4 r=B4(numer/denom[j]);
        *(device B4*)(Y+(base+j)*128+4*sg)=WITH_GATE?r*sig:r;
    }
}
