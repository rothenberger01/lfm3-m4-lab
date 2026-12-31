// Half input and Q4/128 are exact in the guarded range. Matrix products
// accumulate into FP32. A rejected stripe reuses the four independent
// K4 products of the original FP32 kernel, even when its sum is safe.
// STYLE=0 lockstep, STYLE=1 independent masks, STYLE=2 narrow safe only.
constexpr int NT=BN/8;
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*BN;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using Narrow=simdgroup_matrix<half,8,8>;
using B4=vec<T,4>;
using B2=vec<T,2>;
float4 totals[NT][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    uint2 words[NT];
    float2 scale[NT],bias[NT];
    if constexpr (NT==2) {
        const uint tile=(first/16)*(K/64)+block;
        const uint4 w=*(device const uint4*)(P+tile*128+4*l);
        words[0]=w.xy;
        words[1]=w.zw;
    }
    #pragma clang loop unroll(full)
    for (int nt=0;nt<NT;++nt) {
        const uint tile=(first/8+nt)*(K/64)+block;
        if constexpr (NT==1) words[nt]=*(device const uint2*)(P+tile*64+2*l);
        const uint2 sb=*(device const uint2*)(P+N*(K/8)+tile*8+fc);
        scale[nt]=as_type<float2>(sb<<16);
        bias[nt]=as_type<float2>(sb&0xffff0000u);
    }
    const uint2 mask=*((device const uint2*)(MASK+2*block));
    #pragma clang loop unroll(full)
    for (int part=0;part<4;++part) {
        const uint stripe=block*4+part;
        const uint4 v=*(device const uint4*)(XP+((stripe*8+fr)*4+fc/2)*8);
        const float2 sx=*(device const float2*)(SUMS+(stripe*8+fr)*2);

        const uint flags=(mask[part/2]>>(8*(part&1)))&7u;
        const bool wide=(flags&(STYLE==2 ? 7u : 4u))!=0;
        float2 p[NT][2]={};
        if (!wide) {
            Narrow x[2][2],w[NT][2];
            #pragma clang loop unroll(full)
            for (int panel=0;panel<2;++panel) {
                const half4 u=as_type<half4>(panel==0 ? v.xy : v.zw);
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    x[panel][h].thread_elements()[0]=u[2*h];
                    x[panel][h].thread_elements()[1]=u[2*h+1];
                }
            }
            #pragma clang loop unroll(full)
            for (int nt=0;nt<NT;++nt) {
                const uint raw=words[nt][part/2]>>(8*(part&1));
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    const uint d=(raw>>(4*h))&0x000f000fu;
                    const half2 q=as_type<half2>(d|0x48004800u) - 8.0h;
                    w[nt][h].thread_elements()[0]=q.x;
                    w[nt][h].thread_elements()[1]=q.y;
                }
            }
            if (STYLE==2 || !(flags&3u)) {
                #pragma clang loop unroll(full)
                for (int nt=0;nt<NT;++nt) {
                    Mat a=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    Mat b=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(a,x[0][0],w[nt][0],a);
                    simdgroup_multiply_accumulate(b,x[1][0],w[nt][0],b);
                    simdgroup_multiply_accumulate(a,x[0][1],w[nt][1],a);
                    simdgroup_multiply_accumulate(b,x[1][1],w[nt][1],b);
                    p[nt][0]=float2(a.thread_elements()[0],a.thread_elements()[1]);
                    p[nt][1]=float2(b.thread_elements()[0],b.thread_elements()[1]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (int panel=0;panel<2;++panel) {
                    if (STYLE==0 || (flags&(1u<<panel))) {
                        #pragma clang loop unroll(full)
                        for (int h=0;h<2;++h) {
                            #pragma clang loop unroll(full)
                            for (int g=0;g<2;++g) {
                                Narrow sub;
                                sub.thread_elements()[0]=fc/4==g ? x[panel][h].thread_elements()[0] : 0.0h;
                                sub.thread_elements()[1]=fc/4==g ? x[panel][h].thread_elements()[1] : 0.0h;
                                #pragma clang loop unroll(full)
                                for (int nt=0;nt<NT;++nt) {
                                    Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                                    simdgroup_multiply_accumulate(dot,sub,w[nt][h],dot);
                                    p[nt][panel]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                                }
                            }
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (int nt=0;nt<NT;++nt) {
                            Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            simdgroup_multiply_accumulate(dot,x[panel][0],w[nt][0],dot);
                            simdgroup_multiply_accumulate(dot,x[panel][1],w[nt][1],dot);
                            p[nt][panel]=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                        }
                    }
                }
            }
        } else {
            Mat w[NT][2];
            #pragma clang loop unroll(full)
            for (int nt=0;nt<NT;++nt) {
                const uint raw=words[nt][part/2]>>(8*(part&1));
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    const uint d=(raw>>(4*h))&0x000f000fu;
                    const half2 q=as_type<half2>(d|0x64006400u) - 1024.0h;
                    w[nt][h].thread_elements()[0]=float(q.x);
                    w[nt][h].thread_elements()[1]=float(q.y);
                }
            }
            #pragma clang loop unroll(full)
            for (int panel=0;panel<2;++panel) {
                const B4 u=as_type<B4>(panel==0 ? v.xy : v.zw);
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    #pragma clang loop unroll(full)
                    for (int g=0;g<2;++g) {
                        Mat sub;
                        sub.thread_elements()[0]=fc/4==g ? float(u[2*h]) : 0.0f;
                        sub.thread_elements()[1]=fc/4==g ? float(u[2*h+1]) : 0.0f;
                        #pragma clang loop unroll(full)
                        for (int nt=0;nt<NT;++nt) {
                            Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            simdgroup_multiply_accumulate(dot,sub,w[nt][h],dot);
                            p[nt][panel]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                        }
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int nt=0;nt<NT;++nt) {
            const float2 lo=scale[nt]*p[nt][0]+sx.x*bias[nt];
            const float2 hi=scale[nt]*p[nt][1]+sx.y*bias[nt];
            totals[nt][part]+=float4(lo,hi);
        }
    }
}
threadgroup float4 red[NT][32][9];
#pragma clang loop unroll(full)
for (int nt=0;nt<NT;++nt) {
    const float4 low=totals[nt][0]+totals[nt][1];
    const float4 high=totals[nt][2]+totals[nt][3];
    red[nt][l][sg]=low+high;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx=sg*4+(l>>3), column=l&7u;
const uint token=((idx>>2)&4u)|((idx>>1)&3u);
const uint c=((idx>>1)&4u)|((idx&1u)*2u);
#pragma clang loop unroll(full)
for (int nt=0;nt<NT;++nt) {
    float4 v=red[nt][idx][column];
    v+=simd_shuffle_xor(v,1u);
    v+=simd_shuffle_xor(v,2u);
    v+=simd_shuffle_xor(v,4u);
    if (!column) {
        const uint chan=first+nt*8+c;
        #pragma clang loop unroll(full)
        for (int panel=0;panel<2;++panel) {
            const uint row=token+8*panel;
            const float2 pair=panel==0 ? v.xy : v.zw;
            if constexpr (GATED) {
                const T gate=T(pair.x), up=T(pair.y);
                const T ex=T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail=1/(1+ex);
                const T sig=(gate<0) ? tail : 1-tail;
                Y[row*(N/2)+chan/2]=(gate*sig)*up;
            } else {
                *((device B2*)(Y+row*N+chan))=B2(pair);
            }
        }
    }
}
