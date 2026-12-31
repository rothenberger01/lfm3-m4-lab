// Use the two ordinary K8 products for every stripe, including
// exceptional positions. Their inputs are masked only where necessary.
// METHOD 1 evaluates the two missing 4-term sums by separate MMA products.
// METHOD 2 combines the missing outer quarters of a single exceptional
// position in one 8x8 product. Each lane then owns both corrections.
// A collision within a pair takes one more MMA. The result follows the
// measured M4 MLX reduction tree (((D0+D1)+D2)+D3).
const uint l = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x * 16;
const uint fr = ((l >> 2) & 4u) | ((l >> 1) & 3u);
const uint fc = ((l >> 1) & 4u) | ((l & 1u) * 2u);
using Input = simdgroup_matrix<F,8,8>;
using Mat = simdgroup_matrix<float,8,8>;
using B4 = vec<T,4>;
float2 totals[2][4] = {};
#pragma clang loop unroll(disable)
for (uint block = sg; block < K / 64; block += 8) {
    uint2 words[2];
    float2 coeff[2];
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < 2; ++nt) {
        const uint tile = (first/8 + nt) * (K/64) + block;
        const uint data = tile * (PLANAR ? 64 : 72);
        const uint meta = PLANAR ? N*(K/8) + tile*8 : data + 64;
        words[nt] = *(device const uint2*)(P + data + 2*l);
        const uint sb = P[meta + fr];
        coeff[nt] = float2(as_type<float>(sb << 16), as_type<float>(sb & 0xffff0000u));
    }
    const uint mask = MASK[block];
    #pragma clang loop unroll(full)
    for (int part = 0; part < 4; ++part) {
        const B4 inputs = *((device const B4*)(XP + ((block*4+part)*32+l)*4));
        const float2 sx = *(device const float2*)(SUMS + (block*4+part)*8 + fc);
        Input x[2], a[2][2];
        #pragma clang loop unroll(full)
        for (int h=0; h<2; ++h) {
            x[h].thread_elements()[0] = F(inputs[2*h]);
            x[h].thread_elements()[1] = F(inputs[2*h+1]);
        }
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < 2; ++nt) {
            const uint raw = words[nt][part/2] >> (8*(part&1));
            #pragma clang loop unroll(full)
            for (int h=0; h<2; ++h) {
                const uint codes = (raw >> (h*4)) & 0x000f000fu;
                const half2 q = as_type<half2>(codes | 0x64006400u) - 1024.0h;
                a[nt][h].thread_elements()[0] = F(q.x);
                a[nt][h].thread_elements()[1] = F(q.y);
            }
        }
        float2 partial[2][2];
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < 2; ++nt) {
            #pragma clang loop unroll(full)
            for (int h=0; h<2; ++h) {
                Mat dot = make_filled_simdgroup_matrix<float,8,8>(0.0f);
                simdgroup_multiply_accumulate(dot,a[nt][h],x[h],dot);
                partial[nt][h] = float2(dot.thread_elements()[0],dot.thread_elements()[1]);
            }
        }
        const uint flags = (mask >> (8*part)) & 255u;
        float2 p[2];
        if (flags) {
            const B4 aux = *((device const B4*)(XR + ((block*4+part)*32+l)*4));
            if constexpr (METHOD==1) {
                float2 extra[2][2];
                #pragma clang loop unroll(full)
                for (int h=0; h<2; ++h) {
                    Input v;
                    v.thread_elements()[0] = F(aux[2*h]);
                    v.thread_elements()[1] = F(aux[2*h+1]);
                    #pragma clang loop unroll(full)
                    for (int nt=0; nt<2; ++nt) {
                        Mat dot = make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(dot,a[nt][h],v,dot);
                        extra[nt][h] = float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                    }
                }
                #pragma clang loop unroll(full)
                for (int nt=0; nt<2; ++nt)
                    p[nt] = ((partial[nt][0] + extra[nt][0]) + partial[nt][1]) + extra[nt][1];
            } else {
                const uint pair = (flags >> fc) & 3u;
                const bool collision = (flags & (flags >> 1) & 85u) != 0;
                Input q[2],v;
                v.thread_elements()[0] = F(aux.x);
                v.thread_elements()[1] = F(aux.y);
                float2 front[2], back[2];
                #pragma clang loop unroll(full)
                for (int nt=0; nt<2; ++nt) {
                    q[nt].thread_elements()[0] = fc<4 ? a[nt][0].thread_elements()[0] : a[nt][1].thread_elements()[0];
                    q[nt].thread_elements()[1] = fc<4 ? a[nt][0].thread_elements()[1] : a[nt][1].thread_elements()[1];
                    Mat dot = make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(dot,q[nt],v,dot);
                    const float f = dot.thread_elements()[0], b = dot.thread_elements()[1];
                    front[nt] = float2((pair & 1u) ? f : 0.f,(pair & 2u) ? f : 0.f);
                    back[nt] = float2((pair & 1u) ? b : 0.f,(pair & 2u) ? b : 0.f);
                }
                if (collision) {
                    v.thread_elements()[0] = F(aux.z);
                    v.thread_elements()[1] = F(aux.w);
                    #pragma clang loop unroll(full)
                    for (int nt=0; nt<2; ++nt) {
                        Mat dot = make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(dot,q[nt],v,dot);
                        if (pair==3u) {
                            front[nt].y = dot.thread_elements()[0];
                            back[nt].y = dot.thread_elements()[1];
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (int nt=0; nt<2; ++nt)
                    p[nt] = ((front[nt] + partial[nt][0]) + partial[nt][1]) + back[nt];
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt=0; nt<2; ++nt) p[nt] = partial[nt][0] + partial[nt][1];
        }
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < 2; ++nt)
            totals[nt][part] += coeff[nt].x * p[nt] + sx * coeff[nt].y;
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
