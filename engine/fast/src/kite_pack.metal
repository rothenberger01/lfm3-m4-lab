// Each 16x2048 slab contains eight independent SIMDgroup jobs.
// Their metadata consists of two affine pairs per lane, one load.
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
const uint local=block%(K/64), sg=local%8, it=local/8;
const uint job=(tile/2)*8+sg;
const uint batch=CLUSTERED ? job*4+it : (tile/2)*(K/64)+local;
*((device uint2*)(P+batch*128+4*l+2*(tile&1u)))=comp;
if (!c) A[(job*32+it*8+r)*2+(tile&1u)] =
    uint(as_type<ushort>(S[addr])) | (uint(as_type<ushort>(B[addr]))<<16);
