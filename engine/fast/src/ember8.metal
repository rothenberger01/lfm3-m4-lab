// Read the activation payload in two uint4 loads per K64, then reuse
// a single float4 (LEFT) or two float4 registers for all activation sums.
// The N16 code plane is the existing y4 (LEFT) or z1 storage format.
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*16;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using Fast=simdgroup_matrix<F,8,8>;
using B4=vec<T,4>;
using B2=vec<T,2>;
float2 totals[2][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    uint2 words[2];
    float2 scale[2],bias[2];
    if constexpr (LEFT) {
        const uint tile=first/16*(K/64)+block;
        const uint4 w=*(device const uint4*)(P+tile*128+4*l);
        words[0]=w.xy;
        words[1]=w.zw;
    }
    #pragma clang loop unroll(full)
    for (int nt=0;nt<2;++nt) {
        const uint tile=(first/8+nt)*(K/64)+block;
        const uint meta=N*(K/8)+tile*8;
        if constexpr (LEFT) {
            const uint2 sb=*(device const uint2*)(P+meta+fc);
            scale[nt]=as_type<float2>(sb<<16);
            bias[nt]=as_type<float2>(sb&0xffff0000u);
        } else {
            words[nt]=*(device const uint2*)(P+tile*64+2*l);
            const uint sb=P[meta+fr];
            scale[nt]=float2(as_type<float>(sb<<16));
            bias[nt]=float2(as_type<float>(sb&0xffff0000u));
        }
    }
    const uint mask=MASK[block];
    const float4 sums=LEFT ? *(device const float4*)(SUMS+(block*8+fr)*4) : float4(0.0f);
    #pragma clang loop unroll(full)
    for (int pair=0;pair<2;++pair) {
        const uint loc=LEFT ? fr*4+fc/2 : l;
        const uint4 data=*(device const uint4*)(XP+((block*2+pair)*32+loc)*8);
        const float4 ss=LEFT ? sums : *(device const float4*)(SUMS+(block*4+fc/2)*8+4*pair);
        #pragma clang loop unroll(full)
        for (int side=0;side<2;++side) {
            const int part=pair*2+side;
            const uint2 payload=side==0 ? data.xy : data.zw;
            const float2 sx=LEFT ? float2(ss[part]) : (side==0 ? ss.xy : ss.zw);
            float2 p[2]={};
            if (BLOCK_FAST ? mask!=0u : (mask&(1u<<part))!=0) {
                const B4 v=as_type<B4>(payload);
                Mat x[2],w[2][2];
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    x[h].thread_elements()[0]=float(v[2*h]);
                    x[h].thread_elements()[1]=float(v[2*h+1]);
                }
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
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
                for (int h=0;h<2;++h) {
                    #pragma clang loop unroll(full)
                    for (int g=0;g<2;++g) {
                        Mat sub;
                        const bool on=(LEFT ? fc : fr)/4==g;
                        sub.thread_elements()[0]=on ? x[h].thread_elements()[0] : 0.0f;
                        sub.thread_elements()[1]=on ? x[h].thread_elements()[1] : 0.0f;
                        #pragma clang loop unroll(full)
                        for (int nt=0;nt<2;++nt) {
                            Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            if constexpr (LEFT) simdgroup_multiply_accumulate(dot,sub,w[nt][h],dot);
                            else simdgroup_multiply_accumulate(dot,w[nt][h],sub,dot);
                            p[nt]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                        }
                    }
                }
            } else {
                const vec<F,4> v=ALGORITHM==2 ? vec<F,4>(as_type<B4>(payload)) :
                                             vec<F,4>(as_type<half4>(payload));
                Fast x[2];
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    x[h].thread_elements()[0]=v[2*h];
                    x[h].thread_elements()[1]=v[2*h+1];
                }
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    const uint raw=words[nt][pair]>>(8*side);
                    Fast w[2];
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        // Both nibble positions stay where they are. The
                        // normal path adjusts the exponent of the offset.
                        // The raw path interprets half subnormal bit patterns.
                        const uint d=raw&(0x000f000fu<<(4*h));
                        const half2 q=ALGORITHM==0 ?
                              (h ? as_type<half2>(d|0x38003800u)-0.5h :
                                   as_type<half2>(d|0x48004800u)-8.0h)
                              : as_type<half2>(d);
                        w[h].thread_elements()[0]=F(q.x);
                        w[h].thread_elements()[1]=F(q.y);
                    }
                    Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    if constexpr (LEFT) {
                        simdgroup_multiply_accumulate(dot,x[0],w[0],dot);
                        simdgroup_multiply_accumulate(dot,x[1],w[1],dot);
                    } else {
                        simdgroup_multiply_accumulate(dot,w[0],x[0],dot);
                        simdgroup_multiply_accumulate(dot,w[1],x[1],dot);
                    }
                    p[nt]=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                    if constexpr (ALGORITHM==1) p[nt]*=16384.0f;
                }
            }
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt)
                totals[nt][part]+=scale[nt]*p[nt]+sx*bias[nt];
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
                const T gate=LEFT ? T(y[j].x) : T(y[0][j]);
                const T up=LEFT ? T(y[j].y) : T(y[1][j]);
                const T ex=T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail=1/(1+ex);
                const T sig=(gate<0) ? tail : 1-tail;
                const uint target=LEFT ? r*(N/2)+first/2+j*4+c/2 : (c+j)*(N/2)+first/2+r;
                Y[target]=(gate*sig)*up;
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                if constexpr (LEFT)
                    *((device B2*)(Y+r*N+first+nt*8+c))=B2(y[nt]);
                else {
                    Y[c*N+first+nt*8+r]=T(y[nt].x);
                    Y[(c+1)*N+first+nt*8+r]=T(y[nt].y);
                }
            }
        }
    }
}
