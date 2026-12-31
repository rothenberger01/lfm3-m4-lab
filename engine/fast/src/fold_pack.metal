// Four contiguous original K16 stripes are assigned to one SIMDgroup.
// The two halves of a uint carry the two columns of the 8x8 register.
// PLANAR places all code bytes before contiguous scale/bias entries.
const uint tid = thread_position_in_grid.x;
const uint block = tid >> 5, l = tid & 31u;
const uint r = ((l >> 2) & 4u) | ((l >> 1) & 3u);
const uint c = ((l >> 1) & 4u) | ((l & 1u) * 2u);
const uint tile = block / (K / 64);
const uint b = GATED ? ((tile >> 1) * 8 + r + (tile & 1u) * (N/2)) : tile*8 + r;
const uint addr = b * (K / 64) + block % (K / 64);
const device uint4* raw = (device const uint4*)(W + addr * 8);
uint2 comp;
#pragma clang loop unroll(full)
for (int t = 0; t < 2; ++t) {
    const uint4 q = (raw[t] >> (4*c)) & 0xffu;
    const uint4 d = (q & 15u) | ((q & 0xf0u) << 12);
    comp[t] = d.x | (d.y << 4) | (d.z << 8) | (d.w << 12);
}
const uint data = block * (PLANAR ? 64 : 72);
const uint meta = PLANAR ? N*(K/8) + block*8 : data + 64;
*((device uint2*)(P + data + 2*l)) = comp;
if (!c) P[meta+r] = uint(as_type<ushort>(S[addr])) |
                    (uint(as_type<ushort>(B[addr])) << 16);
