// Each simd lane owns four contiguous Q4 codes within every K16 stripe.
// MMA columns 0..7 visit original K indices (0,1,4,5,8,9,12,13), then
// (2,3,6,7,10,11,14,15). A lane therefore owns a complete scalar dot4
// when a given input needs the strict MLX order. No second weight fetch.
const uint tid = thread_position_in_grid.x;
const uint block = tid >> 5, l = tid & 31u;
const uint r = ((l >> 2) & 4u) | ((l >> 1) & 3u);
const uint c = ((l >> 1) & 4u) | ((l & 1u) * 2u);
const uint tile = block / (K / 64);
const uint b = GATED ? ((tile >> 1) * 8 + r + (tile & 1u) * (N/2)) : tile*8 + r;
const uint addr = b * (K / 64) + block % (K / 64);
const device ushort* raw = (device const ushort*)(W + addr * 8);
uint2 comp = uint2(0u);
#pragma clang loop unroll(full)
for (int part = 0; part < 4; ++part) {
    const uint v = uint(raw[4*part + c/2]);
    const uint d = (v & 15u) | ((v >> 4) & 240u) |
                   ((v & 240u) << 12) | ((v & 61440u) << 8);
    comp[part/2] |= d << (8*(part & 1));
}
*((device uint2*)(P + 72 * block + 2*l)) = comp;
if (!c) P[block * 72 + 64 + r] = uint(as_type<ushort>(S[addr])) |
                                (uint(as_type<ushort>(B[addr])) << 16);
