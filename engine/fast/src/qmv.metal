// Same logical lane decomposition as MLX affine_qmv_fast for g64, b4.
// One SIMD group handles R output channels for every verified row.
// 16 inputs per lane per iteration. qdot uses float with packed nibble masks.
const uint lane = thread_index_in_simdgroup;
const uint row0 = (thread_position_in_grid.x / 32) * R;
constexpr int STEP = 512;
float acc[M][R] = {};
#pragma clang loop unroll(disable)
for (uint k = lane * 16; k < K; k += STEP) {
    ushort4 q[R];
    float s[R], b[R];
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        const uint off = (row0 + r) * K + k;
        q[r] = *((const device ushort4*)(W + off / 8));
        s[r] = float(S[off / 64]);
        b[r] = float(B[off / 64]);
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {
        float sumx = 0.0f;
        float prod[R] = {};
        #pragma clang loop unroll(full)
        for (int u = 0; u < 4; ++u) {
            const float4 a = float4(*((const device vec<T,4>*)(X + m * K + k + u * 4)));
            sumx += a.x + a.y + a.z + a.w;
            const float4 t = a * float4(1.0f, 0.0625f, 0.00390625f, 0.000244140625f);
            #pragma clang loop unroll(full)
            for (int r = 0; r < R; ++r) {
                const ushort v = q[r][u];
                prod[r] += t.x * (v & 0x000f) + t.y * (v & 0x00f0)
                         + t.z * (v & 0x0f00) + t.w * (v & 0xf000);
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r)
            acc[m][r] += s[r] * prod[r] + sumx * b[r];
    }
}
#pragma clang loop unroll(full)
for (int m = 0; m < M; ++m) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        const float v = simd_sum(acc[m][r]);
        if (lane == 0) Y[m * N + row0 + r] = T(v);
    }
}
