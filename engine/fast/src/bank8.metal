// Reorder only cache lines. Both operand choices preserve the same
// FP32 arithmetic, FTZ rules and reduction tree as z1 and y4.
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint cell=threadgroup_position_in_grid.x, first=cell*16;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using B4=vec<T,4>;
using B2=vec<T,2>;
float2 totals[2][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    const uint bank=(cell/NC)*(K/64)+block;
    const uint within=cell%NC;
    const uint start=bank*(LOCAL_META ? 144u : 128u)*NC;
    const uint data=start+within*128;
    const uint meta=(LOCAL_META ? start+NC*128 : N*(K/8)+bank*NC*16)+within*16;
    uint2 words[2];
    float2 scale[2],bias[2];
    if constexpr (LEFT) {
        const uint4 w=*(device const uint4*)(P+data+4*l);
        words[0]=w.xy;
        words[1]=w.zw;
    }
    #pragma clang loop unroll(full)
    for (int nt=0;nt<2;++nt) {
        if constexpr (LEFT) {
            const uint2 sb=*(device const uint2*)(P+meta+nt*8+fc);
            scale[nt]=as_type<float2>(sb<<16);
            bias[nt]=as_type<float2>(sb&0xffff0000u);
        } else {
            words[nt]=*(device const uint2*)(P+data+nt*64+2*l);
            const uint sb=P[meta+nt*8+fr];
            scale[nt]=float2(as_type<float>(sb<<16));
            bias[nt]=float2(as_type<float>(sb&0xffff0000u));
        }
    }
    const uint mask=MASK[block];
    #pragma clang loop unroll(full)
    for (int part=0;part<4;++part) {
        const uint stripe=block*4+part;
        const uint off=LEFT ? (stripe*8+fr)*16+2*fc : (stripe*32+l)*4;
        const B4 v=*(device const B4*)(XP+off);
        const float2 sx=LEFT ? float2(SUMS[stripe*8+fr]) : *(device const float2*)(SUMS+stripe*8+fc);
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
        float2 p[2]={};
        if (mask&(1u<<part)) {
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
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                if constexpr (LEFT) {
                    simdgroup_multiply_accumulate(dot,x[0],w[nt][0],dot);
                    simdgroup_multiply_accumulate(dot,x[1],w[nt][1],dot);
                } else {
                    simdgroup_multiply_accumulate(dot,w[nt][0],x[0],dot);
                    simdgroup_multiply_accumulate(dot,w[nt][1],x[1],dot);
                }
                p[nt]=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
            }
        }
        #pragma clang loop unroll(full)
        for (int nt=0;nt<2;++nt)
            totals[nt][part]+=scale[nt]*p[nt]+sx*bias[nt];
    }
}
threadgroup float2 red[2][32][9];
#pragma clang loop unroll(full)
for (int nt=0;nt<2;++nt) {
    const float2 low=totals[nt][0]+totals[nt][1];
    const float2 high=totals[nt][2]+totals[nt][3];
    red[nt][l][sg]=low+high;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx=sg*4+(l>>3), column=l&7u;
const uint r=((idx>>2)&4u)|((idx>>1)&3u);
const uint c=((idx>>1)&4u)|((idx&1u)*2u);
float2 y[2];
#pragma clang loop unroll(full)
for (int nt=0;nt<2;++nt) {
    float2 v=red[nt][idx][column];
    v+=simd_shuffle_xor(v,1u);
    v+=simd_shuffle_xor(v,2u);
    v+=simd_shuffle_xor(v,4u);
    y[nt]=v;
}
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
