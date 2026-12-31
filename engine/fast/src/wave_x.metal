// Group x vectors by their consuming SIMD lanes. This optional gather also
// computes the exact same four sums of four elements as the original QMV.
const uint idx = thread_position_in_grid.x;
const uint lane = idx & 31u, step = idx >> 5;
const uint token = step / (K / 512), k = step % (K / 512);
float s = 0.0f;
#pragma clang loop unroll(full)
for (int g = 0; g < 4; ++g) {
    const vec<T,4> raw = *((device const vec<T,4>*)(X + idx * 16 + g * 4));
    const float4 v = float4(raw);
    s += v.x + v.y + v.z + v.w;
    const uint idx_out = ((k * M + token) * 4 + g) * 32 + lane;
    *((device vec<U,4>*)(XW + idx_out * 4)) = vec<U,4>(raw);
}
SUMS[idx] = s;
