// Fused post RMSNorm -> BF16 residual -> next RMSNorm, two barriers for two
// distinct shared arrays. Keep the BF16 rounding points of mlx.fast.rms_norm.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint t = sg * 32 + lane;
const uint start = threadgroup_position_in_grid.x * 2048 + t * 4;
threadgroup float squares[2][16];
using B4 = vec<T,4>;
const B4 update = *((device const B4*)(O + start));
const B4 residual = *((device const B4*)(H + start));
const B4 post = *((device const B4*)(POST + 4 * t));
const B4 next = *((device const B4*)(NEXT + 4 * t));
B4 a = update;
#pragma clang loop unroll(full)
for (int step = 0; step < 2; ++step) {
    float local = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float f = float(a[j]);
        local += f * f;
    }
    const float s = simd_sum(local);
    if (!lane) squares[step][sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float all = simd_sum(lane < 16 ? squares[step][lane] : 0.0f);
    const float inv = metal::precise::rsqrt(all * (1.0f / 2048.0f) + 1.0e-5f);
    const B4 normalized = B4(float4(a) * inv);
    if (step == 0) {
        // MLX writes normalized*post to a BF16 tensor before the residual
        // addition. Even two BF16 statements can be contracted to one FMA by
        // Metal. Round the exact BF16 product explicitly, nearest ties-to-even.
        const uint4 product = as_type<uint4>(float4(normalized) * float4(post));
        const uint4 rounded = (product + 0x7fffu + ((product >> 16) & 1u)) & 0xffff0000u;
        a = B4(float4(residual) + as_type<float4>(rounded));
        *((device B4*)(HOUT + start)) = a;
    } else {
        *((device B4*)(X + start)) = normalized * next;
    }
}
