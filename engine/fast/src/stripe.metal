// One SIMD-group represents one of the 32 reduction lanes of scalar QMV.
// A subgroup computes 8 outputs for 8 tokens using two 8x8 MMA instructions
// over K=16. Apply the affine transform after the 16-element dot, matching
// the location of the QMV scale and bias. Reduce the 32 stripes last.
// This deliberately differs from dequantizing a block before GEMM.
const uint lane = thread_index_in_simdgroup;
const uint stripe = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x * BN;
const uint fr = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
const uint fc = ((lane >> 1) & 4u) | ((lane & 1u) * 2u);
constexpr int NT = BN / 8, MT = (M + 7) / 8;
using Input = simdgroup_matrix<F, 8, 8>;
using Result = simdgroup_matrix<float, 8, 8>;
float2 totals[NT][MT] = {};
#pragma clang loop unroll(disable)
for (uint k = stripe * 16; k < K; k += 512) {
    Input b[MT][2];
    float2 sumx[MT];
    #pragma clang loop unroll(full)
    for (int mt = 0; mt < MT; ++mt) {
        const uint token = mt * 8 + fc;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const uint row = token + j;
            const uint entry = row * K + k;
            b[mt][0].thread_elements()[j] = row < M ? F(X[entry + fr]) : F(0);
            b[mt][1].thread_elements()[j] = row < M ? F(X[entry + fr + 8]) : F(0);
            if constexpr (PRE) sumx[mt][j] = row < M ? TOTALS[entry >> 4] : 0.0f;
            else sumx[mt][j] = float(b[mt][0].thread_elements()[j]) + float(b[mt][1].thread_elements()[j]);
        }
        if constexpr (!PRE) {
            sumx[mt] += simd_shuffle_xor(sumx[mt], 2u);
            sumx[mt] += simd_shuffle_xor(sumx[mt], 4u);
            sumx[mt] += simd_shuffle_xor(sumx[mt], 16u);
        }
    }
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        const uint addr = (first + nt*8 + fr) * K + k;
        const float s = float(S[addr >> 6]);
        const float z = float(B[addr >> 6]);
        const device uchar* codes = (const device uchar*)W + (addr + fc) / 2;
        Input a[2];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const uint v = uint(codes[j * 4]);
            a[j].thread_elements()[0] = F(v & 15u);
            a[j].thread_elements()[1] = F(v >> 4);
        }
        #pragma clang loop unroll(full)
        for (int mt = 0; mt < MT; ++mt) {
            Result dotp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(dotp, a[0], b[mt][0], dotp);
            simdgroup_multiply_accumulate(dotp, a[1], b[mt][1], dotp);
            const float2 pair = float2(dotp.thread_elements()[0], dotp.thread_elements()[1]);
            totals[nt][mt] += s * pair + sumx[mt] * z;
        }
    }
}
// Store partial sums transposed with a pad to reduce bank conflicts.
threadgroup float2 red[NT][MT][32][33];
#pragma clang loop unroll(full)
for (int nt = 0; nt < NT; ++nt)
    for (int mt = 0; mt < MT; ++mt)
        red[nt][mt][lane][stripe] = totals[nt][mt];
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint row = ((stripe >> 2) & 4u) | ((stripe >> 1) & 3u);
const uint tok = ((stripe >> 1) & 4u) | ((stripe & 1u) * 2u);
#pragma clang loop unroll(full)
for (int nt = 0; nt < NT; ++nt) {
    #pragma clang loop unroll(full)
    for (int mt = 0; mt < MT; ++mt) {
        const float2 v = simd_sum(red[nt][mt][stripe][lane]);
        if (lane == 0) {
            const uint t = mt * 8 + tok, r = first + nt * 8 + row;
            if (t < M) Y[t*N + r] = T(v.x);
            if (t + 1 < M) Y[(t+1)*N + r] = T(v.y);
        }
    }
}
