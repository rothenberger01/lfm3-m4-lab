// Four channels x 512 inputs per tile. Every SIMD lane consumes its own
// 32 contiguous code bytes split into two coalesced uint4 loads. All 8
// groups of four 32-bit BF16 metadata pairs share the final cache line.
const uint id = thread_position_in_grid.x;
const uint lane = id & 31u, tile = id >> 5;
const uint n0 = (tile / (K / 512)) * (GATED ? 2 : 4);
const uint n2 = n0 + (GATED ? N/2 : 2);
const uint k = (tile % (K / 512)) * 512 + lane * 16;
const uint a0 = n0 * K + k, a2 = n2 * K + k;
const ushort4 a = *((device const ushort4*)(W + (a0 >> 3)));
const ushort4 b = *((device const ushort4*)(W + ((a0+K) >> 3)));
const ushort4 c = *((device const ushort4*)(W + (a2 >> 3)));
const ushort4 d = *((device const ushort4*)(W + ((a2+K) >> 3)));
device uint4* dst = (device uint4*)P + tile * 72;
dst[lane] = uint4(a) | (uint4(b) << 16);
dst[lane + 32] = uint4(c) | (uint4(d) << 16);
if ((lane & 3u) == 0u) {
    const uint4 off = uint4(a0, a0 + K, a2, a2 + K) >> 6;
    uint4 sb;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j)
        sb[j] = uint(as_type<ushort>(S[off[j]])) | (uint(as_type<ushort>(B[off[j]])) << 16);
    dst[64 + (lane >> 2)] = sb;
}
