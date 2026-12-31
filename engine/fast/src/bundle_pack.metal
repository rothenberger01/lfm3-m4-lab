// Tile = eight channels by 64 inputs. Every lane gets two contiguous
// words, each containing four pairs of nibbles in 8x8 MMA register order.
const uint tid = thread_position_in_grid.x;
const uint block = tid >> 5, l = tid & 31;
const uint r = ((l >> 2) & 4u) | ((l >> 1) & 3u);
const uint c = ((l >> 1) & 4u) | ((l & 1u) * 2u);
const uint b = (block / (K / 64)) * 8 + r;
const uint g = block % (K / 64);
const uint addr = b * (K / 64) + g;
const device uint4* raw = (device const uint4*)(W + addr * 8);
uint2 comp;
#pragma clang loop unroll(full)
for (int t = 0; t < 2; ++t) {
    const uint4 q = (raw[t] >> (4*c)) & 0xffu;
    const uint4 d = (q & 15u) | ((q & 0xf0u) << 12);
    comp[t] = d.x | (d.y << 4) | (d.z << 8) | (d.w << 12);
}
*((device uint2*)(P + 72 * block + 2*l)) = comp;
if (!c) P[block * 72 + 64 + r] = uint(as_type<ushort>(S[addr])) |
                                (uint(as_type<ushort>(B[addr])) << 16);
