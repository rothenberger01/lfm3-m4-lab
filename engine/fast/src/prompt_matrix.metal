// W reads are unchanged from planar register QMM. X is packed once for
// the whole matrix, so the main loop has no checks for row tails and
// no scattered loads of single activation elements. Keep FP32 sums.
const uint m=uint(Original_shape[0]), parts=uint(P_shape[0]);
const uint l=thread_index_in_simdgroup;
const uint nt=threadgroup_position_in_grid.x/ROWSPLIT;
const uint panel=(threadgroup_position_in_grid.x%ROWSPLIT)+threadgroup_position_in_grid.y*ROWSPLIT;
const uint first=(nt*SG+simdgroup_index_in_threadgroup)*TN*8;
const uint row0=panel*TM*8;
if(row0>=m)return;
const uint part=threadgroup_position_in_grid.z;
const uint blocks=(K/64)/parts;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using F=simdgroup_matrix<float,8,8>;
using V=simdgroup_matrix<DATA,8,8>;
using BF2=vec<bfloat,2>;
F acc[TN][TM];
#pragma clang loop unroll(full)
for(int n=0;n<TN;n++){
    #pragma clang loop unroll(full)
    for(int t=0;t<TM;t++)acc[n][t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
}
#pragma clang loop unroll(disable)
for(uint b=part*blocks;b<(part+1)*blocks;b++){
    uint2 words[TN];
    float sc[TN],bias[TN];
    #pragma clang loop unroll(full)
    for(int n=0;n<TN;n++){
        const uint ch=FIRST+first+n*8;
        const uint tile=GATED ? (ch%(N/2))/8*2+(ch>=N/2) : ch/8;
        const uint block=tile*(K/64)+b;
        words[n]=*(device const uint2*)(P+block*64+2*l);
        const uint sb=P[N*(K/8)+block*8+fr];
        sc[n]=as_type<float>(sb<<16);
        bias[n]=as_type<float>(sb&0xffff0000u);
    }
    #pragma clang loop unroll(full)
    for(int u=0;u<2;u++){
        uint4 packed[TM];
        #pragma clang loop unroll(full)
        for(int t=0;t<TM;t++){
            uint off=((panel*TM+t)*(K/64)+b)*256+u*128+4*l;
            packed[t]=*(device const uint4*)(A+off);
        }
        #pragma clang loop unroll(full)
        for(int h=0;h<4;h++){
            V w[TN];
            #pragma clang loop unroll(full)
            for(int n=0;n<TN;n++){
                const uint raw=(words[n][u]>>(4*h))&0x000f000fu;
                const float2 q=float2(as_type<half2>(raw|0x64006400u)-1024.0h);
                const BF2 wt=BF2(fma(q,float2(sc[n]),float2(bias[n])));
                w[n].thread_elements()[0]=DATA(wt.x);
                w[n].thread_elements()[1]=DATA(wt.y);
            }
            #pragma clang loop unroll(full)
            for(int t=0;t<TM;t++){
                V x;
                const BF2 a=as_type<BF2>(packed[t][h]);
                x.thread_elements()[0]=DATA(a.x);
                x.thread_elements()[1]=DATA(a.y);
                #pragma clang loop unroll(full)
                for(int j=0;j<TN;j++){
                    int n=(t&1) ? TN-1-j : j;
                    simdgroup_multiply_accumulate(acc[n][t],w[n],x,acc[n][t]);
                }
            }
        }
    }
}
#pragma clang loop unroll(full)
for(int t=0;t<TM;t++){
    #pragma clang loop unroll(full)
    for(int n=0;n<TN;n++){
        #pragma clang loop unroll(full)
        for(int j=0;j<2;j++){
            const uint row=row0+t*8+fc+j;
            const uint col=first+n*8+fr;
            if(row<m){
                const float v=acc[n][t].thread_elements()[j];
                if constexpr(SPLIT) *(device float*)(Y+(part*m+row)*ROWS+col)=v;
                else Y[row*ROWS+col]=bfloat(v);
            }
        }
    }
}
