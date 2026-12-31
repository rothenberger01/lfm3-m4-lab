// Two output rows per SIMD group. Decode the four unsigned nibbles from
// both rows together into exact half2 integers. This moves four power-of-2
// scales out of the per-token loop and keeps the input vector untouched.
const uint lane = thread_index_in_simdgroup;
const uint n = (thread_position_in_grid.x >> 5) * (GATED ? 1 : 2);
float2 acc[M] = {};
#pragma clang loop unroll(disable)
for (uint k = lane * 16; k < K; k += 512) {
    const uint a0 = n * K + k;
    const uint a1 = a0 + (GATED ? N / 2 : 1) * K;
    const ushort4 lo = *(device const ushort4*)(W + a0 / 8);
    const ushort4 hi = *(device const ushort4*)(W + a1 / 8);
    const uint4 words = uint4(lo) | (uint4(hi) << 16);
    const float2 scale = float2(float(S[a0 / 64]), float(S[a1 / 64]));
    const float2 bias = float2(float(B[a0 / 64]), float(B[a1 / 64]));
    half2 coeffs[4][4];
    #pragma clang loop unroll(full)
    for (int g = 0; g < 4; ++g) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const uint pair = ((words[g] >> (j*4)) & 0x000f000fu) | 0x64006400u;
            coeffs[g][j] = as_type<half2>(pair) - 1024.0h;
        }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {
        float2 dotp = float2(0.0f);
        float sx = 0.0f;
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const float4 x = float4(*((const device vec<T,4>*)(X + m * K + k + g * 4)));
            if constexpr (!PRE) sx += x.x + x.y + x.z + x.w;
            dotp += x.x * float2(coeffs[g][0]) + x.y * float2(coeffs[g][1])
                  + x.z * float2(coeffs[g][2]) + x.w * float2(coeffs[g][3]);
        }
        if constexpr (PRE) sx = TOTALS[(m * K + k) / 16];
        acc[m] += scale * dotp + sx * bias;
    }
}
#pragma clang loop unroll(full)
for (int m = 0; m < M; ++m) {
    const float2 y = simd_sum(acc[m]);
    if (lane == 0) {
        if constexpr (GATED) {
            const T gate = T(y.x);
            const T up = T(y.y);
            const T ex = T(metal::precise::exp(metal::abs(float(gate))));
            const auto tail = 1 / (1 + ex);
            const T sig = (gate < 0) ? tail : 1 - tail;
            Y[m * (N / 2) + n] = (gate * sig) * up;
        } else {
            *((device vec<T,2>*)(Y + m * N + n)) = vec<T,2>(y);
        }
    }
}
