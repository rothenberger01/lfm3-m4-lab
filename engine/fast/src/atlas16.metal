// Transposed, interleaved N16 weights are shared with the M8 graph.
// Four N8 tiles can reuse one full M16 load. The ordinary path consists
// of two K8 products for every row. Optional products restore the exact
// MLX K4 order using a second, sparsely populated, activation buffer.
constexpr int NT=BN/8, SP=SMALL ? 16 : 8, PARTS=SMALL ? 2 : 4;
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*BN;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using Fast=simdgroup_matrix<F,8,8>;
using B4=vec<T,4>;
using B2=vec<T,2>;
float4 totals[NT][PARTS]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/(16*PARTS);block+=SP) {
    const uint cell=SMALL ? block/2 : block;
    uint2 words[NT];
    float2 scale[NT],bias[NT];
    #pragma clang loop unroll(full)
    for (int j=0;j<NT/2;++j) {
        const uint pos=(first/16+j)*(K/64)+cell;
        const uint4 u=*(device const uint4*)(P+pos*128+4*l);
        words[j*2]=u.xy;
        words[j*2+1]=u.zw;
    }
    #pragma clang loop unroll(full)
    for (int nt=0;nt<NT;++nt) {
        const uint pos=(first/8+nt)*(K/64)+cell;
        const uint2 sb=*(device const uint2*)(P+N*(K/8)+pos*8+fc);
        scale[nt]=as_type<float2>(sb<<16);
        bias[nt]=as_type<float2>(sb&0xffff0000u);
    }
    #pragma clang loop unroll(full)
    for (int j=0;j<PARTS/2;++j) {
        const uint pair=block*(PARTS/2)+j;
        const float4 sx=*(device const float4*)(SUMS+(pair*8+fr)*4);
        const uint mask=MASK[pair];
        #pragma clang loop unroll(full)
        for (int side=0;side<2;++side) {
            const uint part=2*j+side, stripe=pair*2+side;
            const uint flags=(mask>>(8*side))&31u;
            const uint address=((stripe*8+fr)*4+fc/2)*8;
            const uint4 base=*(device const uint4*)(XP+address);
            const uint4 extra=flags ? *(device const uint4*)(XT+address) : uint4(0);
            const uint idx=SMALL ? (block&1u) : j;
            #pragma clang loop unroll(full)
            for (int nt=0;nt<NT;++nt) {
                const uint raw=words[nt][idx]>>(8*side);
                float2 p[2]={};
                if (NARROW && (flags&16u)) {
                    // Out-of-range X was stored as two separate BF16
                    // quarters in both panels, including the FTZ fix.
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        const uint d=(raw>>(4*h))&0x000f000fu;
                        const half2 q=as_type<half2>(d|0x64006400u)-1024.0h;
                        Mat w;
                        w.thread_elements()[0]=float(q.x);
                        w.thread_elements()[1]=float(q.y);
                        #pragma clang loop unroll(full)
                        for (int i=0;i<2;++i) {
                            #pragma clang loop unroll(full)
                            for (int panel=0;panel<2;++panel) {
                                const uint bits=(i ? extra : base)[2*panel+h];
                                const float2 v=float2(as_type<B2>(bits));
                                Mat sub;
                                sub.thread_elements()[0]=v.x;
                                sub.thread_elements()[1]=v.y;
                                Mat z=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                                simdgroup_multiply_accumulate(z,sub,w,z);
                                p[panel]+=float2(z.thread_elements()[0],z.thread_elements()[1]);
                            }
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        const uint d=(raw>>(4*h))&0x000f000fu;
                        const half2 q=NARROW ? as_type<half2>(d|0x48004800u)-8.0h
                                             : as_type<half2>(d|0x64006400u)-1024.0h;
                        Fast w;
                        w.thread_elements()[0]=F(q.x);
                        w.thread_elements()[1]=F(q.y);
                        #pragma clang loop unroll(full)
                        for (int panel=0;panel<2;++panel) {
                            const uint bits=base[2*panel+h];
                            const vec<F,2> v=NARROW ? vec<F,2>(as_type<half2>(bits)) : vec<F,2>(as_type<B2>(bits));
                            Fast sub;
                            sub.thread_elements()[0]=v.x;
                            sub.thread_elements()[1]=v.y;
                            Mat z=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            simdgroup_multiply_accumulate(z,sub,w,z);
                            p[panel]+=float2(z.thread_elements()[0],z.thread_elements()[1]);
                        }
                        #pragma clang loop unroll(full)
                        for (int panel=0;panel<2;++panel) {
                            if (flags&(1u<<(2*panel+(PREFIX ? h : 1)))) {
                                const uint bits=extra[2*panel+h];
                                const vec<F,2> v=NARROW ? vec<F,2>(as_type<half2>(bits)) : vec<F,2>(as_type<B2>(bits));
                                Fast sub;
                                sub.thread_elements()[0]=v.x;
                                sub.thread_elements()[1]=v.y;
                                Mat z=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                                simdgroup_multiply_accumulate(z,sub,w,z);
                                p[panel]+=float2(z.thread_elements()[0],z.thread_elements()[1]);
                            }
                        }
                    }
                }
                const float2 lo=scale[nt]*p[0]+sx[2*side]*bias[nt];
                const float2 hi=scale[nt]*p[1]+sx[2*side+1]*bias[nt];
                totals[nt][part]+=float4(lo,hi);
            }
        }
    }
}
threadgroup float4 red[NT][32][SP];
#pragma clang loop unroll(full)
for (int nt=0;nt<NT;++nt) {
    float4 low=totals[nt][0]+totals[nt][1];
    if constexpr (!SMALL) low+=totals[nt][2]+totals[nt][3];
    red[nt][l][sg^(l&(SP-1))]=low;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx=sg*(32/SP)+l/SP, column=l&(SP-1);
const uint src=column^(idx&(SP-1));
const uint token=((idx>>2)&4u)|((idx>>1)&3u);
const uint c=((idx>>1)&4u)|((idx&1u)*2u);
#pragma clang loop unroll(full)
for (int nt=0;nt<NT;++nt) {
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
