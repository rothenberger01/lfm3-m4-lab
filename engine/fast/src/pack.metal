// One 16x128 tile: 32 lanes x 2 row groups x 4 words + 32 scale/bias pairs.
// Every lane gets four words in the exact order of its 8x8 MMA operands.
// Each word has codes [0..3] in low half and [16..19] in high half,
// incrementing by 4 for subsequent words.
const uint i = thread_position_in_grid.x;
const uint tile = i >> 6, sub = (i >> 5) & 1u, lane = i & 31u;
const uint fr = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
const uint fc = ((lane >> 1) & 4u) | ((lane & 1u) * 2u);
const uint r = (tile / (K / 128)) * 16 + sub * 8 + fr;
const uint k = (tile % (K / 128)) * 128 + fc * 16;
const uint4 codes = *(device const uint4*)(W + (r * K + k) / 8);
const uint4 packed = uint4(
    (codes.x & 0xffffu) | (codes.z << 16),
    (codes.x >> 16) | (codes.z & 0xffff0000u),
    (codes.y & 0xffffu) | (codes.w << 16),
    (codes.y >> 16) | (codes.w & 0xffff0000u));
*(device uint4*)(P + tile * 288 + sub * 128 + 4 * lane) = packed;
if (!(lane & 1u)) {
    const uint idx = (r * K + k) / 64;
    const uint sb = uint(as_type<ushort>(S[idx])) | (uint(as_type<ushort>(B[idx])) << 16);
    P[tile * 288 + 256 + sub * 16 + fr * 2 + (fc >> 2)] = sb;
}
