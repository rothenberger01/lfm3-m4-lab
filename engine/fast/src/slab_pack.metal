// A K32 stripe per SIMDgroup, two or four neighboring 8-row output
// tiles in each contiguous load. The BF16 metadata is still shared by
// two K32 stripes, with exactly one physical copy per group of 64.
constexpr int NT=BN/8;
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
const uint id = (tile/NT)*(K/64) + block % (K/64);
const uint data = (id*64 + l)*NT + tile%NT;
const uint meta = N*(K/8) + (id*8 + r)*NT + tile%NT;
P[data] = comp.x;
P[data+32*NT] = comp.y;
if (!c) P[meta] = uint(as_type<ushort>(S[addr])) |
                  (uint(as_type<ushort>(B[addr])) << 16);
