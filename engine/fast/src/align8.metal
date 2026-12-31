// Fast path: match powers of two in activations to the packed Q4
// nibbles. A ushort converts exactly to float. The original correction
// path is retained unchanged whenever the K16 order certificate fails.
constexpr int NT = BN / 8;
const uint l = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x * BN;
const uint fr = ((l >> 2) & 4u) | ((l >> 1) & 3u);
const uint fc = ((l >> 1) & 4u) | ((l & 1u) * 2u);
using Input = simdgroup_matrix<float,8,8>;
using Mat = simdgroup_matrix<float,8,8>;
using B4 = vec<T,4>;
float2 totals[NT][4] = {};
#pragma clang loop unroll(disable)
for (uint block = sg; block < K / 64; block += 8) {
    uint2 words[NT];
    float2 coeff[NT];
    if constexpr (STREAM) {
        #pragma clang loop unroll(full)
        for (int pair = 0; pair < NT/2; ++pair) {
            const uint tile = (first/16 + pair)*(K/64) + block;
            const uint4 w = *(device const uint4*)(P+tile*128+4*l);
            words[2*pair] = w.xy;
            words[2*pair+1] = w.zw;
            const uint2 sb = *(device const uint2*)(P+N*(K/8)+tile*16+fr*2);
            const float2 s = as_type<float2>(sb << 16);
            const float2 b = as_type<float2>(sb & 0xffff0000u);
            coeff[2*pair] = float2(s.x,b.x);
            coeff[2*pair+1] = float2(s.y,b.y);
        }
    } else {
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            const uint tile = (first/8 + nt) * (K/64) + block;
            words[nt] = *(device const uint2*)(P+tile*64+2*l);
            const uint sb=P[N*(K/8)+tile*8+fr];
            coeff[nt]=float2(as_type<float>(sb<<16),as_type<float>(sb&0xffff0000u));
        }
    }
    const uint mask = MASK[block];
    #pragma clang loop unroll(full)
    for (int part = 0; part < 4; ++part) {
        const B4 inputs = *((device const B4*)(XP + ((block*4+part)*32+l)*4));
        const float2 sx = *(device const float2*)(SUMS + (block*4+part)*8 + fc);
        Input x[2], a[NT][2];
        #pragma clang loop unroll(full)
        for (int h=0; h<2; ++h) {
            x[h].thread_elements()[0] = float(inputs[2*h]);
            x[h].thread_elements()[1] = float(inputs[2*h+1]);
        }
        float2 p[NT];
        if (mask & (1u<<part)) {
            #pragma clang loop unroll(full)
            for (int nt = 0; nt < NT; ++nt) {
                const uint raw = words[nt][part/2] >> (8*(part&1));
                #pragma clang loop unroll(full)
                for (int h=0; h<2; ++h) {
                    const uint codes = (raw >> (h*4)) & 0x000f000fu;
                    const half2 q = as_type<half2>(codes | 0x64006400u) - 1024.0h;
                    a[nt][h].thread_elements()[0] = float(q.x);
                    a[nt][h].thread_elements()[1] = float(q.y);
                }
            }
            #pragma clang loop unroll(full)
            for (int nt=0; nt<NT; ++nt) p[nt] = float2(0.0f);
            #pragma clang loop unroll(full)
            for (int h=0; h<2; ++h) {
                    #pragma clang loop unroll(full)
                    for (int g=0; g<2; ++g) {
                        Input masked;
                        masked.thread_elements()[0] = (fr/4==g ? x[h].thread_elements()[0] : 0.0f);
                        masked.thread_elements()[1] = (fr/4==g ? x[h].thread_elements()[1] : 0.0f);
                        #pragma clang loop unroll(full)
                        for (int nt=0; nt<NT; ++nt) {
                            Mat dot = make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            simdgroup_multiply_accumulate(dot,a[nt][h],masked,dot);
                            p[nt] += float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                        }
                    }
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt = 0; nt < NT; ++nt) {
                const uint raw = words[nt][part/2];
                #pragma clang loop unroll(full)
                for (int h=0; h<2; ++h) {
                    const uint shift=8*(part&1)+4*h;
                    const uint codes=raw & (0x000f000fu<<shift);
                    if constexpr (DECODE==1) {
                        const ushort2 q=as_type<ushort2>(codes);
                        a[nt][h].thread_elements()[0]=float(q.x);
                        a[nt][h].thread_elements()[1]=float(q.y);
                    } else if constexpr (DECODE==2) {
                        const half2 q=half2(as_type<ushort2>(codes));
                        a[nt][h].thread_elements()[0]=float(q.x);
                        a[nt][h].thread_elements()[1]=float(q.y);
                    } else {
                        // q*2^-24 or q*2^-20 encoded as an FP16 subnormal.
                        // Reject this variant on devices that flush half on cast.
                        const half2 q=as_type<half2>(codes >> (8*(part&1)));
                        a[nt][h].thread_elements()[0]=float(q.x);
                        a[nt][h].thread_elements()[1]=float(q.y);
                    }
                }
                Mat dot = make_filled_simdgroup_matrix<float,8,8>(0.0f);
                simdgroup_multiply_accumulate(dot,a[nt][0],x[0],dot);
                simdgroup_multiply_accumulate(dot,a[nt][1],x[1],dot);
                p[nt] = float2(dot.thread_elements()[0],dot.thread_elements()[1]);
            }
        }
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt)
            totals[nt][part] += coeff[nt].x * p[nt] + sx * coeff[nt].y;
    }
}
threadgroup float2 red[NT][32][9];
#pragma clang loop unroll(full)
for (int nt=0; nt<NT; ++nt) {
    const float2 low = totals[nt][0] + totals[nt][1];
    const float2 high = totals[nt][2] + totals[nt][3];
    red[nt][l][sg] = low + high;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx = sg*4 + (l >> 3), column = l & 7u;
const uint r = ((idx >> 2) & 4u) | ((idx >> 1) & 3u);
const uint tok = ((idx >> 1) & 4u) | ((idx & 1u)*2u);
float2 y[NT];
#pragma clang loop unroll(full)
for (int nt=0; nt<NT; ++nt) {
    float2 v = red[nt][idx][column];
    v += simd_shuffle_xor(v,1u);
    v += simd_shuffle_xor(v,2u);
    v += simd_shuffle_xor(v,4u);
    y[nt] = v;
}
if (!column) {
    if constexpr (GATED) {
        #pragma clang loop unroll(full)
        for (int pair=0; pair<NT/2; ++pair) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const T gate = T(y[2*pair][j]), up = T(y[2*pair+1][j]);
                const T ex = T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail = 1 / (1 + ex);
                const T sig = (gate < 0) ? tail : 1 - tail;
                Y[(tok+j)*(N/2) + first/2 + 8*pair + r] = (gate * sig) * up;
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            Y[tok*N + first + nt*8 + r] = T(y[nt].x);
            Y[(tok+1)*N + first + nt*8 + r] = T(y[nt].y);
        }
    }
}
