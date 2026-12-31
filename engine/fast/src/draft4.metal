// A SIMD group covers 8x16 or 16x16. Draft matrices alone may use
// approximate FP16 arithmetic. Each lane consumes one Q4_0 group per tile.
const uint lane=thread_index_in_simdgroup;
const uint sub=simdgroup_index_in_threadgroup;
const uint start=threadgroup_position_in_grid.x*BN;
const uint r=((lane>>2)&4u)|((lane>>1)&3u);
const uint c=((lane>>1)&4u)|((lane&1u)*2u);
constexpr int NT=BN/8, MT=(M+7)/8;
using Tile=simdgroup_matrix<half,8,8>;
using FTile=simdgroup_matrix<float,8,8>;
FTile acc[NT][MT];
#pragma clang loop unroll(full)
for(int t=0;t<NT;t++)
    for(int m=0;m<MT;m++)
        acc[t][m]=make_filled_simdgroup_matrix<float,8,8>(0.f);

#pragma clang loop unroll(disable)
for (uint kk=sub*128;kk<K;kk+=128*SP) {
    uint4 ww[NT]; half sc[NT],off[NT];
    #pragma clang loop unroll(full)
    for(int t=0;t<NT;t++){
        uint n=start+8*t+r;
        uint base=n*K+kk+c*16;
        uint4 u=*(device const uint4*)(W+(base>>3));
        ww[t]=uint4((u.x&0xffffu)|(u.z<<16),(u.x>>16)|(u.z&0xffff0000u),
                    (u.y&0xffffu)|(u.w<<16),(u.y>>16)|(u.w&0xffff0000u));
        sc[t]=S[base/G];
        if constexpr (AFFINE) off[t]=B[base/G];
    }
    #pragma clang loop unroll(full)
    for(int g=0;g<4;g++){
        half4 xx[MT][2];
        #pragma clang loop unroll(full)
        for(int m=0;m<MT;m++)
            for(int j=0;j<2;j++){
                uint tok=m*8+c+j;
                xx[m][j]=tok<M ? *(device const half4*)(X+tok*K+kk+r*16+4*g) : half4(0);
            }
        #pragma clang loop unroll(full)
        for(int b=0;b<4;b++) {
            Tile xt[MT];
            #pragma clang loop unroll(full)
            for(int m=0;m<MT;m++) {
                xt[m].thread_elements()[0]=xx[m][0][b];
                xt[m].thread_elements()[1]=xx[m][1][b];
            }
            #pragma clang loop unroll(full)
            for(int t=0;t<NT;t++){
                uint val=((ww[t][g]>>(4*b))&0x000f000fu)|0x64006400u;
                half2 raw=as_type<half2>(val);
                half2 w;
                if constexpr(AFFINE) w=fma(raw-1024.h,half2(sc[t]),half2(off[t]));
                else w=(raw-1032.h)*sc[t];
                Tile wt;
                wt.thread_elements()[0]=w.x;
                wt.thread_elements()[1]=w.y;
                #pragma clang loop unroll(full)
                for(int m=0;m<MT;m++)
                    simdgroup_multiply_accumulate(acc[t][m],wt,xt[m],acc[t][m]);
            }
        }
    }
}
threadgroup float2 partial[NT*MT][SP][32];
#pragma clang loop unroll(full)
for(int t=0;t<NT;t++)
    for(int m=0;m<MT;m++)
        partial[t*MT+m][sub][lane]=float2(acc[t][m].thread_elements()[0],acc[t][m].thread_elements()[1]);
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for(uint job=sub;job<NT*MT;job+=SP){
    uint t=job/MT,m=job%MT;
    float2 v=0;
    #pragma clang loop unroll(full)
    for(int s=0;s<SP;s++)v+=partial[job][s][lane];
    uint tok=m*8+c;
    if(tok<M)Y[tok*N+start+8*t+r]=half(v.x);
    if(tok+1<M)Y[(tok+1)*N+start+8*t+r]=half(v.y);
}
