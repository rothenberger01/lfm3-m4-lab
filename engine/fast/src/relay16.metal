// Verification of a single sequence, two adjacent panels of 8 tokens.
// K32 halves the number of live accumulators. A panel's sums always
// traverse K in steps of 512 before the original adjacent-lane tree.
constexpr int SP=SMALL ? 16 : 8;
constexpr int PARTS=SMALL ? 2 : 4;
constexpr int PAIRS=PARTS/2;
constexpr int PITCH=SP+(XOR_PAD ? 0 : 1);
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint tile=threadgroup_position_in_grid.x, first=tile*16;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using Fast=simdgroup_matrix<F,8,8>;
using B4=vec<T,4>;
using B2=vec<T,2>;
float4 totals[2][PARTS]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/(16*PARTS);block+=SP) {
    const uint cell=tile*(K/64)+(SMALL ? block/2 : block);
    const uint4 sb=*(device const uint4*)(P+N*(K/8)+cell*16+2*fc);
    const float4 scale=as_type<float4>(sb<<16), bias=as_type<float4>(sb&0xffff0000u);
    uint2 words[PAIRS];
    if constexpr (SMALL) {
        words[0]=*(device const uint2*)(P+((tile*(K/32)+block)*32+l)*2);
    } else {
        const uint4 v=*(device const uint4*)(P+cell*128+4*l);
        words[0]=v.xz;
        words[1]=v.yw;
    }
    #pragma clang loop unroll(full)
    for (int j=0;j<PAIRS;++j) {
        const uint pair=block*PAIRS+j;
        const float4 sx=*(device const float4*)(SUMS+(pair*8+fr)*4);
        const uint mask=MASK[pair];
        #pragma clang loop unroll(full)
        for (int side=0;side<2;++side) {
            const uint part=2*j+side, stripe=pair*2+side;
            const uint4 v=*(device const uint4*)(XP+((stripe*8+fr)*4+fc/2)*8);
            const uint flags=(mask>>(4*side))&7u;
            float2 p[2][2]={};
            if (!flags) {
                Fast x[2][2];
                #pragma clang loop unroll(full)
                for (int panel=0;panel<2;++panel) {
                    const uint2 bits=panel==0 ? v.xy : v.zw;
                    const vec<F,4> u=NARROW ? vec<F,4>(as_type<half4>(bits)) : vec<F,4>(as_type<B4>(bits));
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        x[panel][h].thread_elements()[0]=u[2*h];
                        x[panel][h].thread_elements()[1]=u[2*h+1];
                    }
                }
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    const uint raw=words[j][nt]>>(8*side);
                    Fast w[2];
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        const uint d=(raw>>(4*h))&0x000f000fu;
                        const half2 q=NARROW ? as_type<half2>(d|0x48004800u)-8.0h
                                             : as_type<half2>(d|0x64006400u)-1024.0h;
                        w[h].thread_elements()[0]=F(q.x);
                        w[h].thread_elements()[1]=F(q.y);
                    }
                    Mat a=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    Mat b=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(a,x[0][0],w[0],a);
                    simdgroup_multiply_accumulate(b,x[1][0],w[0],b);
                    if constexpr (ENVELOPE) {
                        Mat c=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        Mat d=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(c,x[0][1],w[1],c);
                        simdgroup_multiply_accumulate(d,x[1][1],w[1],d);
                        p[nt][0]=float2(c.thread_elements()[0],c.thread_elements()[1]);
                        p[nt][1]=float2(d.thread_elements()[0],d.thread_elements()[1]);
                    } else {
                        simdgroup_multiply_accumulate(a,x[0][1],w[1],a);
                        simdgroup_multiply_accumulate(b,x[1][1],w[1],b);
                    }
                    p[nt][0]+=float2(a.thread_elements()[0],a.thread_elements()[1]);
                    p[nt][1]+=float2(b.thread_elements()[0],b.thread_elements()[1]);
                }
            } else {
                // A panel that needs no split remains on the two-MMA path.
                // Both panels were stored in BF16 in this case.
                Mat w[2][2];
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    const uint raw=words[j][nt]>>(8*side);
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        const uint d=(raw>>(4*h))&0x000f000fu;
                        const half2 q=as_type<half2>(d|0x64006400u)-1024.0h;
                        w[nt][h].thread_elements()[0]=float(q.x);
                        w[nt][h].thread_elements()[1]=float(q.y);
                    }
                }
                #pragma clang loop unroll(full)
                for (int panel=0;panel<2;++panel) {
                    const float4 u=float4(as_type<B4>(panel==0 ? v.xy : v.zw));
                    if (flags&(1u<<panel)) {
                        #pragma clang loop unroll(full)
                        for (int h=0;h<2;++h) {
                            #pragma clang loop unroll(full)
                            for (int g=0;g<2;++g) {
                                Mat sub;
                                sub.thread_elements()[0]=fc/4==g ? u[2*h] : 0.0f;
                                sub.thread_elements()[1]=fc/4==g ? u[2*h+1] : 0.0f;
                                #pragma clang loop unroll(full)
                                for (int nt=0;nt<2;++nt) {
                                    Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                                    simdgroup_multiply_accumulate(dot,sub,w[nt][h],dot);
                                    p[nt][panel]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                                }
                            }
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (int h=0;h<2;++h) {
                            Mat sub;
                            sub.thread_elements()[0]=u[2*h];
                            sub.thread_elements()[1]=u[2*h+1];
                            #pragma clang loop unroll(full)
                            for (int nt=0;nt<2;++nt) {
                                Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                                simdgroup_multiply_accumulate(dot,sub,w[nt][h],dot);
                                p[nt][panel]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                            }
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                const float2 s=nt==0 ? scale.xy : scale.zw;
                const float2 b=nt==0 ? bias.xy : bias.zw;
                totals[nt][part]+=float4(s*p[nt][0]+sx[2*side]*b,s*p[nt][1]+sx[2*side+1]*b);
            }
        }
    }
}
threadgroup float4 red[2][32][PITCH];
#pragma clang loop unroll(full)
for (int nt=0;nt<2;++nt) {
    float4 low=totals[nt][0]+totals[nt][1];
    if constexpr (!SMALL) low+=totals[nt][2]+totals[nt][3];
    red[nt][l][XOR_PAD ? (sg^(l&(SP-1))) : sg]=low;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx=sg*(32/SP)+l/SP, column=l&(SP-1);
const uint src=XOR_PAD ? (column^(idx&(SP-1))) : column;
const uint token=((idx>>2)&4u)|((idx>>1)&3u);
const uint c=((idx>>1)&4u)|((idx&1u)*2u);
#pragma clang loop unroll(full)
for (int nt=0;nt<2;++nt) {
    float4 v=red[nt][idx][src];
    v+=simd_shuffle_xor(v,1u);
    v+=simd_shuffle_xor(v,2u);
    v+=simd_shuffle_xor(v,4u);
    if constexpr (SMALL) v+=simd_shuffle_xor(v,8u);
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
