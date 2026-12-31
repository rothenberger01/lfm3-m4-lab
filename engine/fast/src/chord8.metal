// Two MMA8 dots for safe stripes. If at most one token in each pair
// needs repair, a third MMA produces the outside quarters D0 and D3
// of each repaired token. The other two MMAs compute D1 and D2, and
// concurrently compute both K8 products of the safe path. A collision
// or an out-of-range input always takes the four-dot fallback.
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*16;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using B4=vec<T,4>;
using Active=vec<XF,4>;
using Q2=vec<QF,2>;
constexpr bool SCALED=TYPE_MODE>=1 && TYPE_MODE<=3;
using Weight=simdgroup_matrix<QF,8,8>;
using Input=simdgroup_matrix<XF,8,8>;
float2 totals[2][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    uint2 words[2];
    float2 scale,bias;
    #pragma clang loop unroll(full)
    for (int nt=0;nt<2;++nt) {
        const uint tile=(first/8+nt)*(K/64)+block;
        words[nt]=*(device const uint2*)(P+tile*64+2*l);
        const uint sb=P[N*(K/8)+tile*8+fr];
        scale[nt]=as_type<float>(sb<<16);
        bias[nt]=as_type<float>(sb&0xffff0000u);
    }
    const uint mask=MASK[block];
    #pragma clang loop unroll(full)
    for (int pair=0;pair<2;++pair) {
        const uint4 data=*(device const uint4*)(XP+((block*2+pair)*32+l)*8);
        const float4 ss=*(device const float4*)(SUMS+(block*4+fc/2)*8+4*pair);
        #pragma clang loop unroll(full)
        for (int side=0;side<2;++side) {
            const int part=pair*2+side;
            const float2 sx=side==0 ? ss.xy : ss.zw;
            const uint plan=(mask>>(8*part))&255u;
            float2 p[2]={};
            if (SCALED && plan==254u) {
                // XP stores unscaled corrected BF16 on this stripe. Keep
                // the ordinary four K4 products for every out-of-range row.
                const B4 v=as_type<B4>(side==0 ? data.xy : data.zw);
                using Wide=simdgroup_matrix<T,8,8>;
                using Code=simdgroup_matrix<half,8,8>;
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    Code coef[2];
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<2;++nt) {
                        const uint d=(words[nt][pair]>>(8*side+4*h))&0x000f000fu;
                        const half2 q=as_type<half2>(d|0x64006400u)-1024.0h;
                        coef[nt].thread_elements()[0]=q.x;
                        coef[nt].thread_elements()[1]=q.y;
                    }
                    #pragma clang loop unroll(full)
                    for (int g=0;g<2;++g) {
                        Wide sub;
                        sub.thread_elements()[0]=fr/4==g ? v[2*h] : T(0);
                        sub.thread_elements()[1]=fr/4==g ? v[2*h+1] : T(0);
                        #pragma clang loop unroll(full)
                        for (int nt=0;nt<2;++nt) {
                            Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            simdgroup_multiply_accumulate(dot,coef[nt],sub,dot);
                            p[nt]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                        }
                    }
                }
            } else {
                const Active v=as_type<Active>(side==0 ? data.xy : data.zw);
                Input x[2];
                Weight w[2][2];
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    x[h].thread_elements()[0]=XF(v[2*h]);
                    x[h].thread_elements()[1]=XF(v[2*h+1]);
                }
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    const uint raw=words[nt][pair]>>(8*side);
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        const uint r=raw&(0x000f000fu<<(4*h));
                        Q2 q;
                        if constexpr (TYPE_MODE==0) {
                            // A BF16 mantissa represents the integers 128..143.
                            const uint d=(raw>>(4*h))&0x000f000fu;
                            q=Q2(as_type<vec<T,2>>(d|0x43004300u)-vec<T,2>(T(128)));
                        } else if constexpr (TYPE_MODE==1 || TYPE_MODE==2) {
                            q=Q2(h ? as_type<half2>(r|0x38003800u)-0.5h :
                                     as_type<half2>(r|0x48004800u)-8.0h);
                        } else if constexpr (TYPE_MODE==3) {
                            q=Q2(as_type<half2>(r));
                        } else {
                            const uint d=(raw>>(4*h))&0x000f000fu;
                            q=Q2(as_type<half2>(d|0x64006400u)-1024.0h);
                        }
                        w[nt][h].thread_elements()[0]=QF(q.x);
                        w[nt][h].thread_elements()[1]=QF(q.y);
                    }
                }
                if (!plan) {
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<2;++nt) {
                        Mat dot0=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        Mat dot1=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(dot0,w[nt][0],x[0],dot0);
                        simdgroup_multiply_accumulate(dot1,w[nt][1],x[1],dot1);
                        p[nt]=float2(dot0.thread_elements()[0],dot0.thread_elements()[1])
                             +float2(dot1.thread_elements()[0],dot1.thread_elements()[1]);
                    }
                } else if (plan<254u) {
                    // Low K half of the first token supplies D0 (first K4)
                    // to the outside dot and D1 (last K4) to the first dot.
                    Input edges=x[0], mid0=x[0], mid1=x[1];
                    edges.thread_elements()[0]=fr<4 ? XF(v.x) : XF(0);
                    edges.thread_elements()[1]=fr<4 ? XF(0) : XF(v.z);
                    mid0.thread_elements()[0]=fr<4 ? XF(0) : XF(v.x);
                    mid1.thread_elements()[0]=fr<4 ? XF(v.z) : XF(0);
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<2;++nt) {
                        Weight boundary;
                        #pragma clang loop unroll(full)
                        for (int i=0;i<2;++i)
                            boundary.thread_elements()[i]=fc<4 ? w[nt][0].thread_elements()[i]
                                                                : w[nt][1].thread_elements()[i];
                        Mat outside=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        Mat inner0=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        Mat inner1=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(outside,boundary,edges,outside);
                        simdgroup_multiply_accumulate(inner0,w[nt][0],mid0,inner0);
                        simdgroup_multiply_accumulate(inner1,w[nt][1],mid1,inner1);
                        const float first_dot=((outside.thread_elements()[0]+inner0.thread_elements()[0])
                                               +inner1.thread_elements()[0])+outside.thread_elements()[1];
                        const float second_dot=inner0.thread_elements()[1]+inner1.thread_elements()[1];
                        const float2 both=float2(first_dot,second_dot);
                        p[nt]=(plan&(2u<<fc)) ? both.yx : both;
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        #pragma clang loop unroll(full)
                        for (int g=0;g<2;++g) {
                            Input sub;
                            sub.thread_elements()[0]=fr/4==g ? x[h].thread_elements()[0] : XF(0);
                            sub.thread_elements()[1]=fr/4==g ? x[h].thread_elements()[1] : XF(0);
                            #pragma clang loop unroll(full)
                            for (int nt=0;nt<2;++nt) {
                                Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                                simdgroup_multiply_accumulate(dot,w[nt][h],sub,dot);
                                p[nt]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                            }
                        }
                    }
                }
                if constexpr (TYPE_MODE==3) {
                    p[0]*=16384.0f;
                    p[1]*=16384.0f;
                }
            }
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) totals[nt][part]+=scale[nt]*p[nt]+sx*bias[nt];
        }
    }
}
// Each RED stage moves one binary level from SIMD shuffles into registers.
// No arithmetic association changes. RED=3 has one active SIMDgroup.
constexpr uint COUNT=8u>>RED;
constexpr uint STEP=1u<<RED;
threadgroup float4 red[32][9];
float4 packed=float4(0.0f);
#pragma clang loop unroll(full)
for (int nt=0;nt<2;++nt) {
    const float2 low=totals[nt][0]+totals[nt][1];
    const float2 high=totals[nt][2]+totals[nt][3];
    if (!nt) packed.xy=low+high;
    else packed.zw=low+high;
}
if constexpr (RED==3) red[sg*4+l/8][l%8]=packed;
else red[l][sg]=packed;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg<COUNT) {
    const uint idx=sg*(32/COUNT)+(l/COUNT),column=l%COUNT;
    const uint r=((idx>>2)&4u)|((idx>>1)&3u);
    const uint c=((idx>>1)&4u)|((idx&1u)*2u);
    float4 parts[STEP];
    #pragma clang loop unroll(full)
    for (int j=0;j<STEP;++j) {
        if constexpr (RED==3) parts[j]=red[j*4+idx/8][idx%8];
        else parts[j]=red[idx][column*STEP+j];
    }
    #pragma clang loop unroll(full)
    for (int width=1;width<STEP;width*=2) {
        #pragma clang loop unroll(full)
        for (int j=0;j<STEP;j+=2*width) parts[j]+=parts[j+width];
    }
    float4 v=parts[0];
    if constexpr (COUNT>=2) v+=simd_shuffle_xor(v,1u);
    if constexpr (COUNT>=4) v+=simd_shuffle_xor(v,2u);
    if constexpr (COUNT>=8) v+=simd_shuffle_xor(v,4u);
    float2 y[2]={v.xy,v.zw};
    if (!column) {
        if constexpr (GATED) {
            #pragma clang loop unroll(full)
            for (int j=0;j<2;++j) {
                const T gate=T(y[0][j]);
                const T up=T(y[1][j]);
                const T ex=T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail=1/(1+ex);
                const T sig=(gate<0) ? tail : 1-tail;
                const uint target=(c+j)*(N/2)+first/2+r;
                Y[target]=(gate*sig)*up;
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                Y[c*N+first+nt*8+r]=T(y[nt].x);
                Y[(c+1)*N+first+nt*8+r]=T(y[nt].y);
            }
        }
    }
}
