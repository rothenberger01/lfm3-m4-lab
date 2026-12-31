// Aligned 4..16-row affine_qmv_mma on a non-Ultra M4: four simdgroups
// stream K128 blocks. A lane's two weights are 16 K positions apart,
// and, unlike qmm_t, the affine result stays in FP32 before the MMA.
const uint m=uint(X_shape[0]);
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*16;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
const uint lane_base=(fr&4u)*8u+(fr&3u)*4u+((fc>>1)&1u);
using Mat=simdgroup_matrix<float,8,8>;
using BF4=vec<bfloat,4>;
Mat acc[2][TM];
#pragma clang loop unroll(full)
for (int n=0;n<2;++n) {
    #pragma clang loop unroll(full)
    for (int t=0;t<TM;++t) acc[n][t]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
}
#pragma clang loop unroll(disable)
for (uint bk=sg;bk<K/128;bk+=4) {
    uint4 codes[2];
    float2 scale,bias;
    #pragma clang loop unroll(full)
    for (int n=0;n<2;++n) {
        const uint ch=FIRST+first+n*8;
        const uint tile=GATED ? (ch%(N/2))/8*2+(ch>=N/2) : ch/8;
        const uint block=tile*(K/64)+bk*2+(fc>>2);
        const device uint* src=P+block*64+lane_base;
        codes[n]=uint4(src[0],src[2],src[16],src[18]);
        const uint sb=P[N*(K/8)+block*8+fr];
        scale[n]=as_type<float>(sb<<16);
        bias[n]=as_type<float>(sb&0xffff0000u);
    }
    #pragma clang loop unroll(full)
    for (int h=0;h<2;++h) {
        uint4 data[TM][2];
        #pragma clang loop unroll(full)
        for (int t=0;t<TM;++t) {
            #pragma clang loop unroll(full)
            for (int j=0;j<2;++j) {
                const uint row=t*8+fc+j;
                const uint off=row*K+bk*128+fr*16+h*8;
                data[t][j]=row<m ? *(device const uint4*)(X+off) : uint4(0);
            }
        }
        #pragma clang loop unroll(full)
        for (int j=0;j<8;++j) {
            Mat x[TM];
            #pragma clang loop unroll(full)
            for (int t=0;t<TM;++t) {
                x[t].thread_elements()[0]=float(as_type<BF4>(j<4 ? data[t][0].xy : data[t][0].zw)[j&3]);
                x[t].thread_elements()[1]=float(as_type<BF4>(j<4 ? data[t][1].xy : data[t][1].zw)[j&3]);
            }
            #pragma clang loop unroll(full)
            for (int n=0;n<2;++n) {
                const uint pair=(codes[n][j/2]>>(16*(j&1)+4*h))&0x0f0fu;
                const uint raw=(pair&15u)|((pair&0xf00u)<<8);
                const float2 q=float2(as_type<half2>(raw|0x64006400u)-1024.0h);
                const float2 val=fma(q,float2(scale[n]),float2(bias[n]));
                Mat w;
                w.thread_elements()[0]=val.x;
                w.thread_elements()[1]=val.y;
                #pragma clang loop unroll(full)
                for (int t=0;t<TM;++t)
                    simdgroup_multiply_accumulate(acc[n][t],w,x[t],acc[n][t]);
            }
        }
    }
}
threadgroup float2 partial[3][2][TM][32];
if (sg) {
    #pragma clang loop unroll(full)
    for (int n=0;n<2;++n) {
        #pragma clang loop unroll(full)
        for (int t=0;t<TM;++t)
            partial[sg-1][n][t][l]=float2(acc[n][t].thread_elements()[0],acc[n][t].thread_elements()[1]);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!sg) {
    #pragma clang loop unroll(full)
    for (int n=0;n<2;++n) {
        #pragma clang loop unroll(full)
        for (int t=0;t<TM;++t) {
            float2 pair=float2(acc[n][t].thread_elements()[0],acc[n][t].thread_elements()[1]);
            #pragma clang loop unroll(full)
            for (int j=0;j<3;++j) pair+=partial[j][n][t][l];
            const uint row=8*t+fc;
            if (row<m) Y[row*ROWS+first+8*n+fr]=bfloat(pair.x);
            if (row+1<m) Y[(row+1)*ROWS+first+8*n+fr]=bfloat(pair.y);
        }
    }
}
