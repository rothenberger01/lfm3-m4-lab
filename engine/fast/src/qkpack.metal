// A single dispatch normalizes and rotates all 20 heads, extracts the
// sigmoid-gate inputs, and appends K and V to chronological cache views.
// One SIMD-group owns exactly 128 elements. No cross-group synchronization.
const uint row = thread_position_in_grid.x >> 5;
const uint lane = thread_index_in_simdgroup;
const uint width = lane * 4;
const uint prev = uint(OLDK_shape[2]);
const uint stride = prev + M;
using B4 = vec<T,4>;
if (row < M * 20) {
    const uint pos = row / 20, head = row % 20;
    const uint src = pos * 3088 + head * 128 + width;
    const B4 v = *(device const B4*)(PROJ + src);
    const B4 w = (head < 16) ? *((device const B4*)(WQ + width))
                              : *((device const B4*)(WK + width));
    float sum = 0;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float x = float(v[j]);
        sum += x * x;
    }
    const float inv = precise::rsqrt(simd_sum(sum) * (1.0f / 128.0f) + 1.0e-5f);
    const B4 norm = B4(float4(v) * inv) * w;
    const float4 a = float4(norm);
    const float4 b = simd_shuffle_xor(a, 16u);
    const uint at = OFFSETS ? uint(POS[pos]) : (uint(POS[0]) + pos);
    const uint base = width & 63u;
    float4 rot;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const uint u = base + j;
        const float freq = SW ? exp2((-float(u) / 64.0f) * 13.287712379549449f)
                              : (1.0f / FREQ[u]);
        const float theta = float(at) * freq;
        const float cs = fast::cos(theta);
        const float sn = fast::sin(theta);
        rot[j] = lane < 16 ? a[j] * cs - b[j] * sn : b[j] * sn + a[j] * cs;
    }
    if (head < 16) {
        *((device B4*)(Q + (pos * 16 + head) * 128 + width)) = B4(rot);
        if (!lane) GATE[pos * 16 + head] = PROJ[pos * 3088 + 3072 + head];
    } else {
        const uint out = ((head - 16) * stride + prev + pos) * 128 + width;
        *((device B4*)(KC + out)) = B4(rot);
        *((device B4*)(VC + out)) = *((device const B4*)(PROJ + src + 512));
    }
} else {
    // (head, sequence) -> flattened index with four contiguous channels per lane.
    const uint past = row - M * 20;
    const uint h = past & 3u, t = past >> 2;
    const uint dst = (h * stride + t) * 128 + width;
    const uint oi = uint(h * OLDK_strides[1] + t * OLDK_strides[2]) + width;
    const uint vi = uint(h * OLDV_strides[1] + t * OLDV_strides[2]) + width;
    *((device B4*)(KC + dst)) = *((device const B4*)(OLDK + oi));
    *((device B4*)(VC + dst)) = *((device const B4*)(OLDV + vi));
}
