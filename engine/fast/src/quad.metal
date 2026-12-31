// Wider exact-order QMV. A group handles either four regular outputs or two
// gate + two up projections from the unmodified [gate;up] row layout.
// In the latter case sigmoid and both BF16 multiplies stay in the epilogue.
const uint lane = thread_index_in_simdgroup;
const uint gid = thread_position_in_grid.x >> 5;
const uint n = gid * (GATED ? 2 : 4);
const uint row2 = GATED ? n + N / 2 : n + 2;
float4 acc[M] = {};
#pragma clang loop unroll(disable)
for (uint k = lane * 16; k < K; k += 512) {
    const uint a0 = n * K + k;
    const uint a1 = a0 + K, a2 = row2 * K + k, a3 = a2 + K;
    const ushort4 lo0 = *(device const ushort4*)(W + a0 / 8);
    const ushort4 hi0 = *(device const ushort4*)(W + a1 / 8);
    const ushort4 lo1 = *(device const ushort4*)(W + a2 / 8);
    const ushort4 hi1 = *(device const ushort4*)(W + a3 / 8);
    const uint4 words01 = uint4(lo0) | (uint4(hi0) << 16);
    const uint4 words23 = uint4(lo1) | (uint4(hi1) << 16);
    const float4 scale = float4(float(S[a0 / 64]), float(S[a1 / 64]), float(S[a2 / 64]), float(S[a3 / 64]));
    const float4 bias = float4(float(B[a0 / 64]), float(B[a1 / 64]), float(B[a2 / 64]), float(B[a3 / 64]));
    half4 coeffs[4][4];
    #pragma clang loop unroll(full)
    for (int g = 0; g < 4; ++g) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const uint2 words = uint2(words01[g], words23[g]);
            const uint2 vals = ((words >> (j*4)) & 0x000f000fu) | 0x64006400u;
            coeffs[g][j] = as_type<half4>(vals) - 1024.0h;
        }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {
        float4 dotp = float4(0.0f);
        float sx = 0.0f;
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const float4 x = float4(*((const device vec<T,4>*)(X + m * K + k + g * 4)));
            if constexpr (!PRE) sx += x.x + x.y + x.z + x.w;
            dotp += x.x * float4(coeffs[g][0]) + x.y * float4(coeffs[g][1])
                  + x.z * float4(coeffs[g][2]) + x.w * float4(coeffs[g][3]);
        }
        if constexpr (PRE) sx = TOTALS[(m * K + k) / 16];
        acc[m] += scale * dotp + sx * bias;
    }
}
#pragma clang loop unroll(full)
for (int m = 0; m < M; ++m) {
    const float4 y = simd_sum(acc[m]);
    if (lane == 0) {
        if constexpr (GATED) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const T gate = T(y[j]);
                const T up = T(y[2 + j]);
                const T ex = T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail = 1 / (1 + ex);
                const T sig = (gate < 0) ? tail : 1 - tail;
                Y[m * (N / 2) + n + j] = (gate * sig) * up;
            }
        } else {
            *((device vec<T,4>*)(Y + m * N + n)) = vec<T,4>(y);
        }
    }
}
