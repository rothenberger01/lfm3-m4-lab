// X[8,16] @ integer_codes[16,8]. Adjacent columns in the output
// fragment now refer to adjacent channels, or to a gate/up pair.
// The ordered scalar QMV sum and the FP32 reduction tree are unchanged.
constexpr int NT=BN/8;
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*BN;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using B4=vec<T,4>;
using B2=vec<T,2>;
float2 totals[NT][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    uint2 words[NT];
    float2 scale[NT],bias[NT];
    if constexpr (STREAM) {
        #pragma clang loop unroll(full)
        for (int pair=0;pair<NT/2;++pair) {
            const uint tile=(first/16+pair)*(K/64)+block;
            const uint4 w=*(device const uint4*)(P+tile*128+4*l);
            words[2*pair]=w.xy;
            words[2*pair+1]=w.zw;
        }
    }
    #pragma clang loop unroll(full)
    for (int nt=0;nt<NT;++nt) {
        const uint tile=(first/8+nt)*(K/64)+block;
        if constexpr (!STREAM)
            words[nt]=*(device const uint2*)(P+tile*64+2*l);
        const uint2 sb=*(device const uint2*)(P+N*(K/8)+tile*8+fc);
        scale[nt]=as_type<float2>(sb<<16);
        bias[nt]=as_type<float2>(sb&0xffff0000u);
    }
    const uint mask=MASK[block];
    #pragma clang loop unroll(full)
    for (int part=0;part<4;++part) {
        const uint stripe=block*4+part;
        const bool split=(mask&(1u<<part))!=0;
        B4 v;
        if constexpr (PACK_X) {
            v=*(device const B4*)(XP+(stripe*8+fr)*16+2*fc);
        } else {
            const device T* rawx=XP+fr*K+stripe*16+fc;
            v=B4(*(device const B2*)rawx,*(device const B2*)(rawx+8));
            if (split) {
                const ushort4 raw=as_type<ushort4>(v);
                const ushort4 limit=(ushort4(1,5,1,5)+ushort4(4u*(fc&3u)))<<7;
                v=as_type<B4>(select(raw&ushort4(0x8000),raw,(raw&ushort4(0x7fff))>=limit));
            }
        }
        const float sx=SUMS[stripe*8+fr];
        Mat x[2],w[NT][2];
        #pragma clang loop unroll(full)
        for (int h=0;h<2;++h) {
            x[h].thread_elements()[0]=float(v[2*h]);
            x[h].thread_elements()[1]=float(v[2*h+1]);
        }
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
        float2 p[NT]={};
        if (split) {
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                #pragma clang loop unroll(full)
                for (int g=0;g<2;++g) {
                    Mat sub;
                    sub.thread_elements()[0]=fc/4==g ? x[h].thread_elements()[0] : 0.0f;
                    sub.thread_elements()[1]=fc/4==g ? x[h].thread_elements()[1] : 0.0f;
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<NT;++nt) {
                        Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(dot,sub,w[nt][h],dot);
                        p[nt]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                    }
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt=0;nt<NT;++nt) {
                Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                simdgroup_multiply_accumulate(dot,x[0],w[nt][0],dot);
                simdgroup_multiply_accumulate(dot,x[1],w[nt][1],dot);
                p[nt]=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
            }
        }
        #pragma clang loop unroll(full)
        for (int nt=0;nt<NT;++nt)
            totals[nt][part]+=scale[nt]*p[nt]+sx*bias[nt];
    }
}
threadgroup float2 red[NT][32][9];
#pragma clang loop unroll(full)
for (int nt=0;nt<NT;++nt) {
    const float2 low=totals[nt][0]+totals[nt][1];
    const float2 high=totals[nt][2]+totals[nt][3];
    red[nt][l][sg]=low+high;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx=sg*4+(l>>3), column=l&7u;
const uint token=((idx>>2)&4u)|((idx>>1)&3u);
const uint c=((idx>>1)&4u)|((idx&1u)*2u);
#pragma clang loop unroll(full)
for (int nt=0;nt<NT;++nt) {
    float2 v=red[nt][idx][column];
    v+=simd_shuffle_xor(v,1u);
    v+=simd_shuffle_xor(v,2u);
    v+=simd_shuffle_xor(v,4u);
    if (!column) {
        const uint chan=first+nt*8+c;
        if constexpr (GATED) {
            const T gate=T(v.x), up=T(v.y);
            const T ex=T(metal::precise::exp(metal::abs(float(gate))));
            const auto tail=1/(1+ex);
            const T sig=(gate<0) ? tail : 1-tail;
            Y[token*(N/2)+chan/2]=(gate*sig)*up;
        } else {
            *((device B2*)(Y+token*N+chan))=B2(v);
        }
    }
}
