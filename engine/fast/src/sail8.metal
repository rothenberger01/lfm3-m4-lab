// K=2048. All four rounds share one mask word loaded before the
// loop. The host can emit a second loop without split branches when
// all sixteen K16 products are certified for reordering.
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*16;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using B4=vec<T,4>;
const uint flags=MASK[sg];
float2 totals[2][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    constexpr bool CLEAN=false;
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
    const uint mask=CLEAN ? 0u : (flags>>(8*(block/8)))&31u;
    #pragma clang loop unroll(full)
    for (int pair=0;pair<2;++pair) {
        const uint4 data=*(device const uint4*)(XP+((block*2+pair)*32+l)*8);
        const float4 ss=*(device const float4*)(SUMS+(block*4+fc/2)*8+4*pair);
        #pragma clang loop unroll(full)
        for (int side=0;side<2;++side) {
            const int part=pair*2+side;
            const B4 v=as_type<B4>(side==0 ? data.xy : data.zw);
            const float2 sx=side==0 ? ss.xy : ss.zw;
            Mat x[2],w[2][2];
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                x[h].thread_elements()[0]=float(v[2*h]);
                x[h].thread_elements()[1]=float(v[2*h+1]);
            }
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                const uint raw=words[nt][pair]>>(8*side);
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    half2 q;
                    if (RAW_CODE && !(mask&16u)) {
                        q=as_type<half2>(raw&(0x000f000fu<<(4*h)));
                    } else {
                        const uint d=(raw>>(4*h))&0x000f000fu;
                        q=as_type<half2>(d|0x64006400u)-1024.0h;
                    }
                    w[nt][h].thread_elements()[0]=float(q.x);
                    w[nt][h].thread_elements()[1]=float(q.y);
                }
            }
            float2 p[2]={};
            if (!(mask&(1u<<part))) {
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    Mat dot0=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    Mat dot1=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(dot0,w[nt][0],x[0],dot0);
                    if constexpr (ENVELOPE) {
                        simdgroup_multiply_accumulate(dot1,w[nt][1],x[1],dot1);
                        p[nt]=float2(dot0.thread_elements()[0],dot0.thread_elements()[1])
                             +float2(dot1.thread_elements()[0],dot1.thread_elements()[1]);
                    } else {
                        simdgroup_multiply_accumulate(dot0,w[nt][1],x[1],dot0);
                        p[nt]=float2(dot0.thread_elements()[0],dot0.thread_elements()[1]);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    #pragma clang loop unroll(full)
                    for (int g=0;g<2;++g) {
                        Mat sub;
                        sub.thread_elements()[0]=fr/4==g ? x[h].thread_elements()[0] : 0.0f;
                        sub.thread_elements()[1]=fr/4==g ? x[h].thread_elements()[1] : 0.0f;
                        #pragma clang loop unroll(full)
                        for (int nt=0;nt<2;++nt) {
                            Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            simdgroup_multiply_accumulate(dot,w[nt][h],sub,dot);
                            p[nt]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                        }
                    }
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
