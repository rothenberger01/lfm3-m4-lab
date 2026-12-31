// Exact z1 arithmetic with alternative load schedules. Eight SIMDgroups
// retain four neighboring K16 accumulations each. The K loop is strictly
// ordered, with independent work on the next memory address hoisted into
// the previous iteration. STRIPED uses one aligned uint2 for two channels
// of the same K32 half. HALF_NEXT refills that pair at its last use.
const uint l = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x*16;
const uint fr = ((l>>2)&4u) | ((l>>1)&3u);
const uint fc = ((l>>1)&4u) | ((l&1u)*2u);
constexpr uint COUNT=K/512;
using Mat = simdgroup_matrix<float,8,8>;
using B4 = vec<T,4>;
const device uint2* codes = (device const uint2*)(P+first*(K/8));
const device uint* meta = P+N*(K/8)+first*(K/64);
const device B4* act = (device const B4*)XP;
const device float2* sum = (device const float2*)SUMS;
uint2 halves[2], pending_sb;
uint pending_mask;
B4 pending_x;
float2 pending_sum;
if constexpr (NEXT) {
    if constexpr (STRIPED) {
        halves[0] = codes[sg*64+l];
        halves[1] = codes[sg*64+32+l];
        pending_sb = *(device const uint2*)(meta+sg*16+fr*2);
    } else {
        const uint2 low = codes[sg*32+l];
        const uint2 high = codes[(sg+K/64)*32+l];
        halves[0] = uint2(low.x,high.x);
        halves[1] = uint2(low.y,high.y);
        pending_sb = uint2(meta[sg*8+fr],meta[(sg+K/64)*8+fr]);
    }
    pending_mask=MASK[sg];
    if constexpr (EARLY_X) {
        pending_x=act[sg*128+l];
        pending_sum=sum[sg*16+fc/2];
    }
}
float2 totals[2][4]={};
// OUTER_UNROLL
#pragma clang loop unroll(disable)
for (uint iter=0;iter<COUNT;++iter) {
    const uint block=sg+8*iter;
    const uint next_block=block+8;
    const bool more=iter+1<COUNT;
    if constexpr (!NEXT) {
        if constexpr (STRIPED) {
            halves[0] = codes[block*64+l];
            halves[1] = codes[block*64+32+l];
            pending_sb = *(device const uint2*)(meta+block*16+fr*2);
        } else {
            const uint2 low = codes[block*32+l];
            const uint2 high = codes[(block+K/64)*32+l];
            halves[0] = uint2(low.x,high.x);
            halves[1] = uint2(low.y,high.y);
            pending_sb = uint2(meta[block*8+fr],meta[(block+K/64)*8+fr]);
        }
        pending_mask=MASK[block];
    }
    const uint mask=pending_mask;
    const float2 scale=as_type<float2>(pending_sb<<16);
    const float2 bias=as_type<float2>(pending_sb&0xffff0000u);
    uint2 current[2];
    if constexpr (!HALF_NEXT) {
        current[0]=halves[0];
        current[1]=halves[1];
    }
    B4 first_x;
    float2 first_sum;
    if constexpr (EARLY_X) {
        first_x=pending_x;
        first_sum=pending_sum;
    }
    if constexpr (NEXT) {
        if (more) {
            pending_mask=MASK[next_block];
            if constexpr (STRIPED) {
                pending_sb=*(device const uint2*)(meta+next_block*16+fr*2);
                if constexpr (!HALF_NEXT) {
                    halves[0]=codes[next_block*64+l];
                    halves[1]=codes[next_block*64+32+l];
                }
            } else {
                pending_sb=uint2(meta[next_block*8+fr],meta[(next_block+K/64)*8+fr]);
                const uint2 low = codes[next_block*32+l];
                const uint2 high = codes[(next_block+K/64)*32+l];
                halves[0] = uint2(low.x,high.x);
                halves[1] = uint2(low.y,high.y);
            }
            if constexpr (EARLY_X) {
                pending_x=act[next_block*128+l];
                pending_sum=sum[next_block*16+fc/2];
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int part=0;part<4;++part) {
        const uint stripe=block*4+part;
        const B4 v=EARLY_X && part==0 ? first_x : act[stripe*32+l];
        const float2 sx=EARLY_X && part==0 ? first_sum : sum[stripe*4+fc/2];
        Mat x[2],a[2][2];
        #pragma clang loop unroll(full)
        for (int h=0;h<2;++h) {
            x[h].thread_elements()[0]=float(v[2*h]);
            x[h].thread_elements()[1]=float(v[2*h+1]);
        }
        const uint2 raw=(HALF_NEXT ? halves[part/2] : current[part/2])>>(8*(part&1));
        #pragma clang loop unroll(full)
        for (int nt=0;nt<2;++nt) {
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                const uint d=(raw[nt]>>(4*h))&0x000f000fu;
                const half2 q=as_type<half2>(d|0x64006400u)-1024.0h;
                a[nt][h].thread_elements()[0]=float(q.x);
                a[nt][h].thread_elements()[1]=float(q.y);
            }
        }
        // A low or high pair is now dead until the next K64 block.
        if (HALF_NEXT && (part&1) && more)
            halves[part/2]=codes[next_block*64+32*(part/2)+l];
        float2 p[2];
        if (mask&(1u<<part)) {
            p[0]=p[1]=float2(0.0f);
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                #pragma clang loop unroll(full)
                for (int g=0;g<2;++g) {
                    Mat masked;
                    masked.thread_elements()[0]=fr/4==g ? x[h].thread_elements()[0] : 0.f;
                    masked.thread_elements()[1]=fr/4==g ? x[h].thread_elements()[1] : 0.f;
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<2;++nt) {
                        Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(dot,a[nt][h],masked,dot);
                        p[nt]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                    }
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                simdgroup_multiply_accumulate(dot,a[nt][0],x[0],dot);
                simdgroup_multiply_accumulate(dot,a[nt][1],x[1],dot);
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
for (int nt=0; nt<2; ++nt) {
    const float2 low = totals[nt][0] + totals[nt][1];
    const float2 high = totals[nt][2] + totals[nt][3];
    red[nt][l][sg] = low + high;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx = sg*4 + (l >> 3), column = l & 7u;
const uint r = ((idx >> 2) & 4u) | ((idx >> 1) & 3u);
const uint tok = ((idx >> 1) & 4u) | ((idx & 1u)*2u);
float2 y[2];
#pragma clang loop unroll(full)
for (int nt=0; nt<2; ++nt) {
    float2 v = red[nt][idx][column];
    v += simd_shuffle_xor(v,1u);
    v += simd_shuffle_xor(v,2u);
    v += simd_shuffle_xor(v,4u);
    y[nt] = v;
}
if (!column) {
    if constexpr (GATED) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const T gate = T(y[0][j]), up = T(y[1][j]);
            const T ex = T(metal::precise::exp(metal::abs(float(gate))));
            const auto tail = 1 / (1 + ex);
            const T sig = (gate < 0) ? tail : 1 - tail;
            Y[(tok+j)*(N/2) + first/2 + r] = (gate * sig) * up;
        }
    } else {
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < 2; ++nt) {
            Y[tok*N + first + nt*8 + r] = T(y[nt].x);
            Y[(tok+1)*N + first + nt*8 + r] = T(y[nt].y);
        }
    }
}
