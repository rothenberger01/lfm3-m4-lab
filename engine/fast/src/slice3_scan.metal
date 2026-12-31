// Visit the upper three bits of all 128,000 rows. For every token
// propagate an upper bound on the score if all omitted bits were optimal.
const uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint start=threadgroup_position_in_grid.x*BN;
const uint r=((lane>>2)&4u)|((lane>>1)&3u);
const uint c=((lane>>1)&4u)|((lane&1u)*2u);
constexpr uint NT=BN/8,L=N*K/32;
using Mat=simdgroup_matrix<float,8,8>;
using Input=simdgroup_matrix<F,8,8>;
using BT=vec<T,4>;
Mat acc[NT];
float2 bounds[NT]={};
#pragma clang loop unroll(full)
for (int t=0;t<NT;t++)acc[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
#pragma clang loop unroll(disable)
for(uint kk=sg*128;kk<K;kk+=SP*128) {
    uint3 words[NT];float sc[NT],b[NT];
    float2 sums[2];
    #pragma clang loop unroll(full)
    for (int p=0;p<2;p++)
        sums[p]=*(device const float2*)(ABSX+((c+p)*K+kk)/64);
    #pragma clang loop unroll(full)
    for(int t=0;t<NT;t++){
        const uint tile=(start/8+t)*(K/128)+kk/128;
        const uint idx=tile*32+lane;
        words[t]=uint3(*(device const uint2*)(P+2*idx),P[2*L+idx]);
        const uint2 sb=*(device const uint2*)(P+3*L+tile*16+2*r);
        float2 scales=as_type<float2>(sb<<16),biases=as_type<float2>(sb&0xffff0000u);
        sc[t]=scales[c>>2]*2.f;
        b[t]=biases[c>>2]+scales[c>>2]*.5f;
        // gamma bounds cover FP32 summation in both orders. The HF16 path
        // uses a separate, wider envelope for weight and input conversion.
        float2 radius=abs(scales)*(FP16?.55f:.512f)+abs(biases)*(FP16?.002f:.0005f);
        bounds[t]+=float2(dot(radius,sums[0]),dot(radius,sums[1]));
    }
    #pragma clang loop unroll(full)
    for(int part=0;part<4;part++){
        float4 x0=float4(*(device const BT*)(X+c*K+kk+r*16+4*part));
        float4 x1=float4(*(device const BT*)(X+(c+1)*K+kk+r*16+4*part));
        #pragma clang loop unroll(full)
        for(int j=0;j<4;j++){
            int a=part*4+j;
            Input x;
            x.thread_elements()[0]=F(x0[j]);
            x.thread_elements()[1]=F(x1[j]);
            #pragma clang loop unroll(full)
            for(int t=0;t<NT;t++){
                uint3 raw=words[t];
                uint pair;
                if(a<15) pair=(raw[a/5]>>(3*(a%5)))&0x70007u;
                else pair=((raw.x>>15)&0x10001u)|((raw.y>>14)&0x20002u)|((raw.z>>13)&0x40004u);
                half2 q=as_type<half2>(pair|0x64006400u)-1024.h;
                float2 v=fma(float2(q),sc[t],b[t]);
                Input w;
                w.thread_elements()[0]=F(v.x);
                w.thread_elements()[1]=F(v.y);
                simdgroup_multiply_accumulate(acc[t],w,x,acc[t]);
            }
        }
    }
}
threadgroup float4 sums[NT][SP][32];
#pragma clang loop unroll(full)
for(int t=0;t<NT;t++)
    sums[t][sg][lane]=float4(float(acc[t].thread_elements()[0]),float(acc[t].thread_elements()[1]),bounds[t]);
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for(uint t=sg;t<NT;t+=SP){
    float4 all=0;
    #pragma clang loop unroll(full)
    for(int j=0;j<SP;j++)all+=sums[t][j][lane];
    for(int j=0;j<2;j++){
        uint pos=(c+j)*N+start+8*t+r;
        A[pos]=all[j];
        U[pos]=all[j]+all[j+2]+0.00001f;
    }
}
