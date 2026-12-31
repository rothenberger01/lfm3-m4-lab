// A lane reads codes for two 8-row tiles in one 16-byte transaction.
// The two associated metadata entries occupy one aligned uint2.
// Q4 codes, BF16 scales and BF16 biases are each copied exactly once.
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
const uint id = (tile/2)*(K/64) + block % (K/64);
const uint data = id*128 + l*4 + (tile&1u)*2;
const uint meta = N*(K/8) + id*16 + 2*r + (tile&1u);
*((device uint2*)(P+data)) = comp;
if (!c) P[meta] = uint(as_type<ushort>(S[addr])) |
                  (uint(as_type<ushort>(B[addr])) << 16);
