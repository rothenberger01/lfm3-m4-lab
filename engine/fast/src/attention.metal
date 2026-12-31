// One group of 32 SIMD groups per (query, head), four features per lane.
// Fold causal/window/tree indexing into the key loop. This keeps each stripe
// in fp32 registers and exchanges all four features in a single barrier.
// Layout: Q [1,M,16,128], K/V [1,4,P+M,128], GATE [1,M,16].
const uint hq = threadgroup_position_in_grid.y & 15;
const uint m = threadgroup_position_in_grid.y >> 4;
const uint hk = hq >> 2;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint prefix = uint(Kcache_shape[2]) - M;
const uint logical_len = prefix + (TREE ? clamp(PATH[m * (M + 1)], 1u, uint(M)) : (m + 1));
const uint lo = WINDOW ? uint(max(0, int(logical_len) - 256)) : 0u;
const uint query_index = m * 16 + hq;
using B4 = vec<T, 4>;
const float4 q = float4(*((device const B4*)(Q + query_index * 128 + 4 * lane))) * 0.08838834764831845f;
const device T* kp = Kcache + hk * Kcache_strides[1] + 4 * lane;
const device T* vp = Vcache + hk * Vcache_strides[1] + 4 * lane;
float high = -3.402823466e38f;
float sum = 0.0f;
float4 out = 0.0f;
// Reproduce the physical scan order of MLX RotatingKVCache, even when
// the stored context is chronological and includes several uncommitted rows.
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
    float score = 0;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) score += q[j] * key[j];
    score = simd_sum(score);
    const float hnew = max(high, score);
    const float fade = fast::exp(high - hnew);
    const float prob = fast::exp(score - hnew);
    out = out * fade + prob * value;
    sum = sum * fade + prob;
    high = hnew;
}
threadgroup float2 stats[32];
threadgroup float4 lanes[32][33];
if (lane == 0) stats[sg] = float2(high, sum);
lanes[lane][sg] = out;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float2 reduction = stats[lane];
const float factor = fast::exp(reduction.x - simd_max(reduction.x));
const float denom = simd_sum(reduction.y * factor);
const float4 numer = simd_sum(lanes[sg][lane] * factor);
if (lane == 0) {
    const T logit = GATE[query_index];
    const T e = T(metal::precise::exp(metal::abs(float(logit))));
    const auto side = 1 / (1 + e);
    const T sig = (logit < 0) ? side : 1 - side;
    *((device B4*)(Y + query_index * 128 + 4 * sg)) = B4(numer / denom) * sig;
}
