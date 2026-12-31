// [BN,K] . [K, ceil(M/8)*8] via Apple SIMD-group MMA; no MPP/tensor ops.
// Blocked over output channels and split along K. All accumulators are fp32.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x * BN;
const uint fr = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
const uint fc = ((lane >> 1) & 4u) | ((lane & 1u) * 2u);
constexpr int NT = BN / 8;
constexpr int MT = (M + 7) / 8;
using Mat = simdgroup_matrix<float,8,8>;
Mat acc[MT][NT];
#pragma clang loop unroll(full)
for (int mt = 0; mt < MT; ++mt) {
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        acc[mt][nt].thread_elements()[0] = 0.0f;
        acc[mt][nt].thread_elements()[1] = 0.0f;
    }
}
#pragma clang loop unroll(disable)
for (uint bk = sg; bk < K / 128; bk += SPLIT) {
    uint4 words[NT];
    float sc[NT], shift[NT];
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        const uint ch = first + 8 * nt;
        const uint base = ((ch >> 4) * (K / 128) + bk) * 288;
        const uint sub = (ch >> 3) & 1u;
        words[nt] = *((device const uint4*)(P + base + sub * 128 + lane * 4));
        const uint sb = P[base + 256 + 16 * sub + fr * 2 + (fc >> 2)];
        const float s = as_type<float>(sb << 16);
        const float b = as_type<float>(sb & 0xffff0000u);
        sc[nt] = s;
        shift[nt] = MAGIC ? fma(-1024.0f, s, b) : b;
    }
    // For every 128 columns, each lane consumes two token rows x 16 inputs.
    // fr indexes k/16, fc selects two tokens, transposing X in registers.
    #pragma clang loop unroll(full)
    for (int g = 0; g < 4; ++g) {
        vec<T,4> xs[MT][2];
        #pragma clang loop unroll(full)
        for (int mt = 0; mt < MT; ++mt) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const uint token = 8 * mt + fc + j;
                const uint col = bk * 128 + fr * 16 + g * 4;
                xs[mt][j] = token < M ? *((device const vec<T,4>*)(X + token * K + col))
                                      : vec<T,4>(0);
            }
        }
        #pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            Mat a[NT];
            #pragma clang loop unroll(full)
            for (int nt = 0; nt < NT; ++nt) {
                const uint bits = ((words[nt][g] >> (4 * q)) & 0x000f000fu) | 0x64006400u;
                const half2 raw = as_type<half2>(bits);
                const float2 v = MAGIC ? float2(raw) : float2(raw - 1024.0h);
                const float2 deq = fma(v, float2(sc[nt]), float2(shift[nt]));
                a[nt].thread_elements()[0] = deq.x;
                a[nt].thread_elements()[1] = deq.y;
            }
            #pragma clang loop unroll(full)
            for (int mt = 0; mt < MT; ++mt) {
                Mat b;
                b.thread_elements()[0] = float(xs[mt][0][q]);
                b.thread_elements()[1] = float(xs[mt][1][q]);
                #pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt)
                    simdgroup_multiply_accumulate(acc[mt][nt], a[nt], b, acc[mt][nt]);
            }
        }
    }
}
// Keep group 0 in registers while the other groups publish their partial sums.
threadgroup float2 partial[(SPLIT > 1 ? SPLIT - 1 : 1) * NT * MT * 32];
if (sg > 0) {
    #pragma clang loop unroll(full)
    for (int mt = 0; mt < MT; ++mt) {
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            const uint i = (((sg - 1) * MT + mt) * NT + nt) * 32 + lane;
            partial[i] = float2(acc[mt][nt].thread_elements()[0],
                                acc[mt][nt].thread_elements()[1]);
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    #pragma clang loop unroll(full)
    for (int mt = 0; mt < MT; ++mt) {
        float2 out[NT];
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            out[nt] = float2(acc[mt][nt].thread_elements()[0],
                             acc[mt][nt].thread_elements()[1]);
            #pragma clang loop unroll(full)
            for (int k = 0; k < SPLIT - 1; ++k)
                out[nt] += partial[((k * MT + mt) * NT + nt) * 32 + lane];
        }
        #pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const uint token = 8 * mt + fc + j;
            if (token >= M) continue;
            if constexpr (GATED) {
                // Gate/up packed in alternating 8-row tiles. Restore BF16
                // projection outputs before applying silu(gate)*up.
                #pragma clang loop unroll(full)
                for (int nt = 0; nt < NT / 2; ++nt) {
                    const T gate = T(out[2 * nt][j]);
                    const T up = T(out[2 * nt + 1][j]);
                    const T ex = T(metal::precise::exp(metal::abs(float(gate))));
                    const auto tail = 1 / (1 + ex);
                    const T sig = (gate < 0) ? tail : 1 - tail;
                    Y[token * (N / 2) + first / 2 + nt * 8 + fr] = (gate * sig) * up;
                }
            } else {
                #pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt)
                    Y[token * N + first + nt * 8 + fr] = T(out[nt][j]);
            }
        }
    }
}
