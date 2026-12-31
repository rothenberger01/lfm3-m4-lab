// 32 x 32 prefill output with four SIMD groups. Each group expands a
// physical tile of eight rows x 64 codes once, to shared BF16. The
// K8 sequence is increasing for every accumulator, as in MLX qmm_t.
const uint m=uint(X_shape[0]), parts=uint(P_shape[0]);
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*32;
const uint row0=threadgroup_position_in_grid.y*32;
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
threadgroup bfloat xs[32*72];
threadgroup bfloat ws[32*72];
Mat acc[2][2];
#pragma clang loop unroll(full)
for (int t=0;t<2;++t) {
    #pragma clang loop unroll(full)
    for (int n=0;n<2;++n)
        acc[t][n]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
}
#pragma clang loop unroll(disable)
for (uint b=part*blocks;b<(part+1)*blocks;++b) {
    const uint block=tile*(K/64)+b;
    const uint2 words=*(device const uint2*)(P+block*64+2*l);
    const uint sb=P[N*(K/8)+block*8+fr];
    const float sc=as_type<float>(sb<<16);
    const float bias=as_type<float>(sb&0xffff0000u);
    const uint source=(row0+input_row)*K+b*64+input_k;
    const uint4 a=row0+input_row<m ? *(device const uint4*)(X+source) : uint4(0);
    const uint4 c=row0+input_row<m ? *(device const uint4*)(X+source+8) : uint4(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *(threadgroup uint4*)(xs+input_row*72+input_k)=a;
    *(threadgroup uint4*)(xs+input_row*72+input_k+8)=c;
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
        Mat x[2],w[2];
        #pragma clang loop unroll(full)
        for (int i=0;i<2;++i) {
            const uint px=(tm+i*16)*72+h*8;
            const uint pw=(tn+i*16)*72+h*8;
            if constexpr (W_LEFT) {
                const BF2 wt=*(threadgroup BF2*)(ws+pw+fr*72+fc);
                w[i].thread_elements()[0]=float(wt.x);
                w[i].thread_elements()[1]=float(wt.y);
                x[i].thread_elements()[0]=float(xs[px+fc*72+fr]);
                x[i].thread_elements()[1]=float(xs[px+(fc+1)*72+fr]);
            } else {
                const BF2 xt=*(threadgroup BF2*)(xs+px+fr*72+fc);
                x[i].thread_elements()[0]=float(xt.x);
                x[i].thread_elements()[1]=float(xt.y);
                w[i].thread_elements()[0]=float(ws[pw+fc*72+fr]);
                w[i].thread_elements()[1]=float(ws[pw+(fc+1)*72+fr]);
            }
        }
        #pragma clang loop unroll(full)
        for (int t=0;t<2;++t) {
            #pragma clang loop unroll(full)
            for (int j=0;j<2;++j) {
                const int n=t ? 1-j : j;
                if constexpr (W_LEFT)
                    simdgroup_multiply_accumulate(acc[t][n],w[n],x[t],acc[t][n]);
                else
                    simdgroup_multiply_accumulate(acc[t][n],x[t],w[n],acc[t][n]);
            }
        }
    }
}
#pragma clang loop unroll(full)
for (int t=0;t<2;++t) {
    #pragma clang loop unroll(full)
    for (int n=0;n<2;++n) {
        #pragma clang loop unroll(full)
        for (int j=0;j<2;++j) {
            const uint row=row0+tm+t*16+(W_LEFT ? fc+j : fr);
            const uint col=first+tn+n*16+(W_LEFT ? fr : fc+j);
            if (row<m) {
                const float v=acc[t][n].thread_elements()[j];
                if constexpr (SPLIT) *(device float*)(Y+(part*m+row)*ROWS+col)=v;
                else Y[row*ROWS+col]=bfloat(v);
            }
        }
    }
}
