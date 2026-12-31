// Q3 screen with exact affine metadata. The K64 affine correction is
// applied after the eight 8x8 matrix operations. Only the bound may skip
// an entry, never a comparison to an approximate winner.
const uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint start=threadgroup_position_in_grid.x*BN;
const uint fr=((lane>>2)&4u)|((lane>>1)&3u);
const uint fc=((lane>>1)&4u)|((lane&1u)*2u);
constexpr uint PAIRS=BN/16,NT=BN/8,L=N*K/32;
using Mat=simdgroup_matrix<float,8,8>;
using Left=simdgroup_matrix<bfloat,8,8>;
using Right=simdgroup_matrix<half,8,8>;
float2 acc[NT]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=SP){
    uint3 words[PAIRS];
    float2 scale[NT],bias[NT];
    #pragma clang loop unroll(full)
    for(int p=0;p<PAIRS;p++){
        const uint tile=(start/16+p)*(K/64)+block;
        const uint id=tile*32+lane;
        words[p]=uint3(*(device const uint2*)(A+2*id),A[2*L+id]);
    }
    #pragma clang loop unroll(full)
    for(int t=0;t<NT;t++){
        const uint mtile=(start/8+t)*(K/64)+block;
        // DECODE
        scale[t]=2.f*sc;
        bias[t]=0.5f*sc+bs;
    }
    const uint4 e0=*(device const uint4*)(XP+(block*32+lane)*8);
    const uint4 e1=*(device const uint4*)(XP+(block*32+lane)*8+4);
    const float sx=Sums[block*8+fr];
    Mat dots[NT];
    #pragma clang loop unroll(full)
    for(int t=0;t<NT;t++)dots[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    #pragma clang loop unroll(full)
    for(int j=0;j<8;j++){
        const vec<T,2> x2=as_type<vec<T,2>>(j<4?e0[j]:e1[j-4]);
        Left x;
        x.thread_elements()[0]=x2.x;
        x.thread_elements()[1]=x2.y;
        #pragma clang loop unroll(full)
        for(int t=0;t<NT;t++){
            const int a=j+8*(t&1);
            const uint3 raw=words[t>>1];
            uint pair;
            if(a<15)pair=(raw[a/5]>>(3*(a%5)))&0x00070007u;
            else pair=((raw.x>>15)&0x10001u)|((raw.y>>14)&0x20002u)|((raw.z>>13)&0x40004u);
            const half2 q=RAW?as_type<half2>(pair):as_type<half2>(pair|0x64006400u)-1024.h;
            Right w;
            w.thread_elements()[0]=q.x;
            w.thread_elements()[1]=q.y;
            simdgroup_multiply_accumulate(dots[t],x,w,dots[t]);
        }
    }
    #pragma clang loop unroll(full)
    for (int t=0;t<NT;t++){
        const float2 p=float2(dots[t].thread_elements()[0],dots[t].thread_elements()[1]);
        acc[t]+=scale[t]*p+bias[t]*sx;
    }
}
threadgroup float2 sums[NT][SP][32];
#pragma clang loop unroll(full)
for(int t=0;t<NT;t++)sums[t][sg][lane]=acc[t];
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for(uint t=sg;t<NT;t+=SP){
    float2 all=0;
    #pragma clang loop unroll(full)
    for(int j=0;j<SP;j++)all+=sums[t][j][lane];
    *(device float2*)(Coarse+fr*N+start+t*8+fc)=all;
}
