// Input-dependent exactness test, amortized across all channels. If each
// x_i is a multiple of u then every partial sum of q_i*x_i is representable
// as FP32 whenever 15*max(sum(x+),sum(x-)) <= 2^24*u, since 0 <= q_i <= 15.
// u is the power of two at the lowest nonzero bit over all significands.
// Margins cover FP32 rounding in both nonnegative sums and their product.
const uint i = thread_position_in_grid.x, l = i & 31u, block = i >> 5;
const uint pos = (l & 7u)*K + block*64 + (l >> 3)*16;
const device vec<T,4>* a = (device const vec<T,4>*)(X+pos);
float sum = 0, pos_mag = 0, neg_mag = 0;
uint hi = 0, lo = 255, unit = 255;
#pragma clang loop unroll(full)
for (int j=0; j<4; ++j) {
    const vec<T,4> raw = a[j];
    const float4 v = float4(raw);
    sum += v.x + v.y + v.z + v.w;
    const float4 positive = max(v,0.0f), negative = max(-v,0.0f);
    pos_mag += positive.x + positive.y + positive.z + positive.w;
    neg_mag += negative.x + negative.y + negative.z + negative.w;
    const ushort4 bits = as_type<ushort4>(raw) & ushort4(0x7fff);
    #pragma clang loop unroll(full)
    for (int p=0; p<4; ++p) {
        const uint e = uint(bits[p] >> 7);
        if (bits[p]) {
            unit = min(unit, e + ctz(128u | (uint(bits[p]) & 127u)));
            hi = max(hi,e);
            lo = min(lo,e);
        }
    }
}
const float threshold = as_type<float>(min(unit+17u,254u) << 23);
const bool exact = lo >= 16u && hi <= 232u && max(pos_mag, neg_mag) * 15.0001f <= threshold;
const uint mask = simd_sum(exact ? 0u : (1u << l));
if (!l) MASK[block] = mask;
SUMS[i] = sum;
const uint fr = ((l >> 2) & 4u) | ((l >> 1) & 3u);
const uint fc = ((l >> 1) & 4u) | ((l & 1u) * 2u);
const uint off = (fr & 1u) + ((fr >> 1) * 4u);
#pragma clang loop unroll(full)
for (int part = 0; part < 4; ++part) {
    const device T* payload = X + fc*K + block*64 + part*16 + off;
    const vec<T,4> data = vec<T,4>(payload[0], payload[K], payload[2], payload[K+2]);
    *((device vec<T,4>*)(XP + ((block*4 + part)*32 + l)*4)) = data;
}
