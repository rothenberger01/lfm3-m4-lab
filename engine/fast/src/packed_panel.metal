// Candidate 64x32 or 32x32 output. Split-K boundaries retain the MLX
// 32x32 rule even with taller physical tiles. LOCAL_SUM eliminates the
// intermediate matrix by accumulating finished partitions on chip.
constexpr uint BM=TM*16;
const uint m=uint(X_shape[0]), parts=uint(P_shape[0]);
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=(SWIZZLE ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x)*32;
const uint row0=(SWIZZLE ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y)*BM;
const uint part=threadgroup_position_in_grid.z;
const uint blocks=(K/64)/parts;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
const uint tr=sg*8+fr;
const uint ch=FIRST+first+sg*8;
const uint tile=GATED ? (ch%(N/2))/8*2+(ch>=N/2) : ch/8;
const uint tm=(sg>>1)*8, tn=(sg&1u)*8;
const uint lx=sg*32+l;
const uint input_row=lx>>2, input_k=(lx&3u)*16;
using Mat=simdgroup_matrix<float,8,8>;
using BF2=vec<bfloat,2>;
threadgroup bfloat xs[BM*72];
threadgroup bfloat ws[32*72];
float2 sums[TM][2]={};
const uint stop=LOCAL_SUM ? parts : part+1;
#pragma clang loop unroll(disable)
for (uint slice=part;slice<stop;++slice) {
    Mat acc[TM][2];
    #pragma clang loop unroll(full)
    for (int t=0;t<TM;++t) {
        #pragma clang loop unroll(full)
        for (int n=0;n<2;++n)
            acc[t][n]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    #pragma clang loop unroll(disable)
    for (uint b=slice*blocks;b<(slice+1)*blocks;++b) {
        const uint block=tile*(K/64)+b;
        const uint2 words=*(device const uint2*)(P+block*64+2*l);
        const uint sb=P[N*(K/8)+block*8+fr];
        const float sc=as_type<float>(sb<<16);
        const float bias=as_type<float>(sb&0xffff0000u);
        uint4 input[TM];
        #pragma clang loop unroll(full)
        for (int i=0;i<TM;++i) {
            const uint row=row0+input_row+(i>>1)*32;
            const uint source=row*K+b*64+input_k+(i&1)*8;
            input[i]=row<m ? *(device const uint4*)(X+source) : uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i=0;i<TM;++i)
            *(threadgroup uint4*)(xs+(input_row+(i>>1)*32)*72+input_k+(i&1)*8)=input[i];
        #pragma clang loop unroll(full)
        for (int h=0;h<8;++h) {
            const uint raw=(words[h/4]>>(4*(h&3)))&0x000f000fu;
            const float2 q=float2(as_type<half2>(raw|0x64006400u)-1024.0h);
            const BF2 w=BF2(fma(q,float2(sc),float2(bias)));
            *(threadgroup BF2*)(ws+tr*72+h*8+fc)=w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int h=0;h<8;++h) {
            Mat x[TM],w[2];
            #pragma clang loop unroll(full)
            for (int i=0;i<TM;++i) {
                const uint px=(tm+i*16+fr)*72+h*8+fc;
                const BF2 xt=*(threadgroup BF2*)(xs+px);
                x[i].thread_elements()[0]=float(xt.x);
                x[i].thread_elements()[1]=float(xt.y);
            }
            #pragma clang loop unroll(full)
            for (int n=0;n<2;++n) {
                const uint pw=(tn+n*16+fc)*72+h*8+fr;
                w[n].thread_elements()[0]=float(ws[pw]);
                w[n].thread_elements()[1]=float(ws[pw+72]);
            }
            #pragma clang loop unroll(full)
            for (int t=0;t<TM;++t) {
                #pragma clang loop unroll(full)
                for (int j=0;j<2;++j) {
                    const int n=(t&1) ? 1-j : j;
                    simdgroup_multiply_accumulate(acc[t][n],x[t],w[n],acc[t][n]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int t=0;t<TM;++t) {
        #pragma clang loop unroll(full)
        for (int n=0;n<2;++n) {
            const float2 add=float2(acc[t][n].thread_elements()[0],acc[t][n].thread_elements()[1]);
            if constexpr (LOCAL_SUM) sums[t][n]+=add;
            else sums[t][n]=add;
        }
    }
}
#pragma clang loop unroll(full)
for (int t=0;t<TM;++t) {
    const uint row=row0+tm+t*16+fr;
    if (row<m) {
        #pragma clang loop unroll(full)
        for (int n=0;n<2;++n) {
            const uint col=first+tn+n*16+fc;
            if constexpr (SPLIT)
                *(device float2*)(Y+(part*m+row)*ROWS+col)=sums[t][n];
            else
                *(device BF2*)(Y+row*ROWS+col)=BF2(sums[t][n]);
        }
    }
}
