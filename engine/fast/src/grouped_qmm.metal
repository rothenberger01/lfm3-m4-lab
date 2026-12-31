// M >= 17 on Apple family 9. For W13, load gate/up in neighboring output
// tiles of the same SIMD group. For QKV, the x grid is the concatenation
// of the original per-projection split-K grids; reduce each independently.
constexpr uint BM=TM*16;
constexpr uint K=2048, N=W13 ? 15360 : 3088;
const uint m=uint(X_shape[0]);
const uint pq=uint(P_shape[0]), pk=uint(P_shape[1]);
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint job=SWIZZLE ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint row0=(SWIZZLE ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y)*BM;
constexpr uint QT=W13 ? 480 : 64;
const uint limit=QT*(LOCAL_SUM ? 1 : pq);
const bool kv=(!W13)&&(job>=limit);
const uint jid=kv ? job-limit : job;
const uint width=kv ? 32 : QT;
const uint first=(kv ? 2048 : 0)+(jid%width)*32;
const uint parts=kv ? pk : pq;
const uint part=LOCAL_SUM ? 0 : jid/width;
const uint blocks=(K/64)/parts;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
const uint tr=sg*8+fr;
const uint tile=first/8+(W13 ? (sg&1u)*2+(sg>>1) : sg);
const uint tm=(sg>>1)*8,tn=(sg&1u)*8;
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
    if (row>=m) continue;
    if constexpr (W13) {
        const uint col=first/2+tn+fc;
        if constexpr (SPLIT) {
            const uint pos=(part*m+row)*15360+col;
            *(device float2*)(Y+pos)=sums[t][0];
            *(device float2*)(Y+pos+7680)=sums[t][1];
        } else {
            const BF2 g=BF2(sums[t][0]),u=BF2(sums[t][1]);
            *(device BF2*)(Y+row*7680+col)=BF2(group_swi(g.x,u.x),group_swi(g.y,u.y));
        }
    } else {
        const uint stride=kv ? 512 : 2048;
        const uint base=first<2048 ? 0 : (first<2560 ? 2048 : 2560);
        const uint offset=first<2048 ? 0 : m*(pq*2048+(first<2560 ? 0 : pk*512));
        #pragma clang loop unroll(full)
        for (int n=0;n<2;++n) {
            const uint col=first-base+tn+16*n+fc;
            if constexpr (SPLIT)
                *(device float2*)(Y+offset+(part*m+row)*stride+col)=sums[t][n];
            else
                *(device BF2*)(Y+base*m+row*stride+col)=BF2(sums[t][n]);
        }
    }
}
