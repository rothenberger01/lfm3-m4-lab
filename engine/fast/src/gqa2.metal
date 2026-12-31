// Each threadgroup evaluates two query heads sharing a KV head, still
// matching the single-token vector path's reduction stripes.
const uint hq = (threadgroup_position_in_grid.y & 7u) * 2u;
const uint m = threadgroup_position_in_grid.y >> 3;
const uint hk = hq >> 2;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint prefix = uint(Kcache_shape[2]) - M;
const uint logical_len = prefix + (TREE ? clamp(PATH[m * (M + 1)], 1u, uint(M)) : m + 1);
const uint lo = WINDOW ? uint(max(0, int(logical_len) - 256)) : 0u;
const uint query_index = m * 16 + hq;
using B4 = vec<T, 4>;
const device T* kp = Kcache + hk * Kcache_strides[1] + 4 * lane;
const device T* vp = Vcache + hk * Vcache_strides[1] + 4 * lane;
float4 q[2], out[2];
float high[2], sum[2];
#pragma clang loop unroll(full)
for (int j = 0; j < 2; ++j) {
    q[j] = float4(*((device const B4*)(Q + (query_index + j) * 128 + 4 * lane))) * 0.08838834764831845f;
    out[j] = 0.0f;
    sum[j] = 0.0f;
    high[j] = -3.402823466e38f;
}
const uint next_slot = (RING && logical_len >= 256)
    ? ((SLOT[0] + logical_len - prefix) & 255u) : 0u;
for (uint scan = lo + sg; scan < logical_len; scan += 32) {
    const uint p = RING ? lo + ((scan - lo - next_slot) & 255u) : scan;
    uint src = p;
    if constexpr (TREE) {
        if (p >= prefix)
            src = prefix + min(uint(M - 1), PATH[m * (M + 1) + 1 + p - prefix]);
    }
    const float4 key = float4(*((device const B4*)(kp + src * Kcache_strides[2])));
    const float4 value = float4(*((device const B4*)(vp + src * Vcache_strides[2])));
    #pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j) {
        float score = 0;
        #pragma clang loop unroll(full)
        for (int f = 0; f < 4; ++f) score += q[j][f] * key[f];
        score = simd_sum(score);
        const float hnew = max(high[j], score);
        const float fade = fast::exp(high[j] - hnew);
        const float prob = fast::exp(score - hnew);
        out[j] = out[j] * fade + prob * value;
        sum[j] = sum[j] * fade + prob;
        high[j] = hnew;
    }
}
// Omit the 32 diagonal cells. Those values remain in the producing
// threads' registers. Shared storage = 2*(32*8 + 31*32*16) = 32256 bytes.
threadgroup float2 stats[2][32];
threadgroup float4 lanes[2][31][32];
#pragma clang loop unroll(full)
for (int j = 0; j < 2; ++j) {
    if (lane == 0) stats[j][sg] = float2(high[j], sum[j]);
    // The XOR of two distinct indices is in [1,31]. For fixed XOR,
    // lane + 2*sg modulo 32 uniquely determines both indices bit by bit.
    if (lane != sg) lanes[j][(lane ^ sg) - 1][(lane + 2*sg) & 31] = out[j];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for (int j = 0; j < 2; ++j) {
    const float2 reduction = stats[j][lane];
    const float factor = fast::exp(reduction.x - simd_max(reduction.x));
    const float denom = simd_sum(reduction.y * factor);
    const float4 other = (sg == lane) ? out[j] : lanes[j][(sg ^ lane) - 1][(sg + 2*lane) & 31];
    const float4 numer = simd_sum(other * factor);
    if (lane == 0) {
        const T logit = GATE[query_index + j];
        const T e = T(metal::precise::exp(metal::abs(float(logit))));
        const auto side = 1 / (1 + e);
        const T sig = (logit < 0) ? side : 1 - side;
        *((device B4*)(Y + (query_index + j) * 128 + 4 * sg)) = B4(numer / denom) * sig;
    }
}
