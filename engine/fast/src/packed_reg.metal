// A single SIMD group handles either 16x16 or 32x16 outputs directly
// from planar codes. Also supports the narrow gate projection (16 rows).
const uint m=uint(X_shape[0]), parts=uint(P_shape[0]);
const uint l=thread_index_in_simdgroup;
const uint first=threadgroup_position_in_grid.x*16;
const uint row0=threadgroup_position_in_grid.y*TM*8;
const uint part=threadgroup_position_in_grid.z;
const uint blocks=(K/64)/parts;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using BF2=vec<bfloat,2>;
Mat acc[2][TM];
#pragma clang loop unroll(full)
for (int n=0;n<2;++n) {
    #pragma clang loop unroll(full)
    for (int t=0;t<TM;++t) acc[n][t]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
}
#pragma clang loop unroll(disable)
for (uint b=part*blocks;b<(part+1)*blocks;++b) {
    uint2 words[2];
    float2 sc,bias;
    #pragma clang loop unroll(full)
    for (int n=0;n<2;++n) {
        const uint ch=FIRST+first+n*8;
        const uint tile=GATED ? (ch%(N/2))/8*2+(ch>=N/2) : ch/8;
        const uint block=tile*(K/64)+b;
        words[n]=*(device const uint2*)(P+block*64+2*l);
        const uint sb=P[N*(K/8)+block*8+fr];
        sc[n]=as_type<float>(sb<<16);
        bias[n]=as_type<float>(sb&0xffff0000u);
    }
    #pragma clang loop unroll(full)
    for (int h=0;h<8;++h) {
        Mat w[2];
        #pragma clang loop unroll(full)
        for (int n=0;n<2;++n) {
            const uint raw=(words[n][h/4]>>(4*(h&3)))&0x000f000fu;
            const float2 q=float2(as_type<half2>(raw|0x64006400u)-1024.0h);
            const BF2 wt=BF2(fma(q,float2(sc[n]),float2(bias[n])));
            w[n].thread_elements()[0]=float(wt.x);
            w[n].thread_elements()[1]=float(wt.y);
        }
        #pragma clang loop unroll(full)
        for (int t=0;t<TM;++t) {
            const uint row=row0+t*8+fc;
            const uint off=row*K+b*64+8*h+fr;
            Mat x;
            x.thread_elements()[0]=row<m ? float(X[off]) : 0.0f;
            x.thread_elements()[1]=row+1<m ? float(X[off+K]) : 0.0f;
            #pragma clang loop unroll(full)
            for (int n=0;n<2;++n)
                simdgroup_multiply_accumulate(acc[n][t],w[n],x,acc[n][t]);
        }
    }
}
#pragma clang loop unroll(full)
for (int t=0;t<TM;++t) {
    #pragma clang loop unroll(full)
    for (int n=0;n<2;++n) {
        #pragma clang loop unroll(full)
        for (int j=0;j<2;++j) {
            const uint row=row0+t*8+fc+j;
            const uint col=first+n*8+fr;
            if (row<m) {
                const float v=acc[n][t].thread_elements()[j];
                if constexpr (SPLIT) *(device float*)(Y+(part*m+row)*ROWS+col)=v;
                else Y[row*ROWS+col]=bfloat(v);
            }
        }
    }
}
