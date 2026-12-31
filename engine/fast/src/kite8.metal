// Four K64 rounds in each SIMDgroup. Each lane expands a pair of
// affine coefficients once and broadcasts them to four compute lanes
// in its own round. The inner loop has no dependent metadata load.
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*16;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
const uint job=first/16*8+sg;
const uint index=job*32+l;
using Mat=simdgroup_matrix<float,8,8>;
using B4=vec<T,4>;
uint2 owned;
uint4 preload[4];
if constexpr (PREFETCH) {
    #pragma clang loop unroll(full)
    for (int i=0;i<4;++i) preload[i]=*(device const uint4*)(P+(job*4+i)*128+4*l);
}
if constexpr (CODEC==0) {
    owned=*(device const uint2*)(A+2*index);
} else {
    const uint2 key=uint2(as_type<ushort2>(A[index]));
    if constexpr (CODEC==1) {
        const device uint* lut=A+N*(K/128);
        owned=uint2(lut[key.x],lut[key.y]);
    } else {
        // Except for the special all-zero group, this checkpoint uses
        // s = round_bf16(-b/z). For z in [7,15], non-ties differ from a
        // half-ulp by at least 1/30 of an ulp. Host encoding checks every
        // word. The inverse table is resident in the SIMDgroup itself.
        const float negInv=-1.0f/float(max(l,1u));
        #pragma clang loop unroll(full)
        for (int j=0;j<2;++j) {
            const uint z=max(1u,(key[j]>>11)&15u);
            const uint biasword=((key[j]&0x87ffu)|0x3800u)<<16;
            const float b=as_type<float>(biasword);
            const float raw=CODEC==2 ? b*simd_shuffle(negInv,z) : -b/float(z);
            const uint s=(as_type<uint>(raw)+32768u)>>16;
            owned[j]=key[j] ? (s|biasword) : 46039u;
        }
    }
}
float2 totals[2][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    const uint i=block/8;
    const uint owner=i*8+fr;
    const uint2 sb=simd_shuffle(owned,owner);
    const float2 scale=as_type<float2>(sb<<16),bias=as_type<float2>(sb&0xffff0000u);
    const uint pos=CLUSTERED ? job*4+i : (first/16)*(K/64)+block;
    const uint4 coefs=PREFETCH ? preload[i] : *(device const uint4*)(P+pos*128+4*l);
    const uint mask=MASK[block];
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
                const uint raw=coefs[2*nt+pair]>>(8*side);
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    const uint d=(raw>>(4*h))&0x000f000fu;
                    const half2 q=as_type<half2>(d|0x64006400u)-1024.0h;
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
                    simdgroup_multiply_accumulate(dot1,w[nt][1],x[1],dot1);
                    p[nt]=float2(dot0.thread_elements()[0],dot0.thread_elements()[1])
                         +float2(dot1.thread_elements()[0],dot1.thread_elements()[1]);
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
threadgroup float4 red[32][9];
const float2 a=(totals[0][0]+totals[0][1])+(totals[0][2]+totals[0][3]);
const float2 b=(totals[1][0]+totals[1][1])+(totals[1][2]+totals[1][3]);
red[l][sg]=float4(a,b);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg<4) {
    const uint idx=sg*8+l/4, column=l%4;
    const uint r=((idx>>2)&4u)|((idx>>1)&3u);
    const uint c=((idx>>1)&4u)|((idx&1u)*2u);
    float4 v=red[idx][2*column]+red[idx][2*column+1];
    v+=simd_shuffle_xor(v,1u);
    v+=simd_shuffle_xor(v,2u);
    if (!column) {
        if constexpr (GATED) {
            #pragma clang loop unroll(full)
            for (int j=0;j<2;++j) {
                const T gate=T(v[j]), up=T(v[j+2]);
                const T ex=T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail=1/(1+ex);
                const T sig=(gate<0) ? tail : 1-tail;
                Y[(c+j)*(N/2)+first/2+r]=(gate*sig)*up;
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                Y[c*N+first+nt*8+r]=T(v[2*nt]);
                Y[(c+1)*N+first+nt*8+r]=T(v[2*nt+1]);
            }
        }
    }
}
