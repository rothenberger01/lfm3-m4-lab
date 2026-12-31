// Every signed BF16 input is a multiple of 2^(unit-134). For nonnegative
// integer Q4 products, any partial sum is bounded by 15 times the larger
// of the sums of positive and negative input magnitudes. Reordering is
// exact when the resulting multiple has at most 24 significant bits.
// Otherwise the GEMM must reproduce the four-term grouping of scalar MLX.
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
    {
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
}
const float threshold = as_type<float>(min(unit+17u,254u) << 23);
const bool exact = lo >= 16u && hi <= (DECODE==3 ? 230u : 232u) &&
                   max(pos_mag, neg_mag) * 15.0001f <= threshold;
const uint flag = 1u << (l >> 3);
const uint mask = simd_or(exact ? 0u : flag);
if (!l) MASK[block] = mask;
SUMS[i] = sum;
const uint fr = ((l >> 2) & 4u) | ((l >> 1) & 3u);
const uint fc = ((l >> 1) & 4u) | ((l & 1u) * 2u);
#pragma clang loop unroll(full)
for (int part = 0; part < 4; ++part) {
    const device T* payload = X + fc*K + block*64 + part*16 + fr;
    const vec<T,4> data = vec<T,4>(payload[0], payload[K], payload[8], payload[K+8]);
    // MLX multiplies by nibble masks 0xF, 0xF0, ... after first dividing
    // activation j by 2^(4j). On M4 that first operation flushes its FP32
    // subnormal outputs to signed zero. BF16 and FP32 share exponent fields.
    // Reproduce this only for the matrix product. The bias uses original x.
    const ushort4 raw = as_type<ushort4>(data);
    const ushort threshold_bits = ushort((1u + 4u*(fr&3u)) << 7);
    const ushort4 corrected = select(raw & ushort4(0x8000),raw,
                                    (raw & ushort4(0x7fff)) >= ushort4(threshold_bits));
    // An exact K16 stripe uses the physical packed nibble directly.
    // Downscale X once so (q << d) * (x / 2^d) == q*x. The exponent
    // guard above ensures all rescaled nonzero operands stay normal.
    // DECODE 3 directly tests conversion of tiny half values on this GPU.
    ushort4 scaled=corrected;
    if (!(mask & (1u<<part))) {
        const uint shift0 = 8*(part&1);
        const uint shift1 = shift0+4;
        const ushort4 adjust = DECODE==3
            ? ushort4(24,24,20,20) << 7
            : ushort4(shift0,shift0,shift1,shift1) << 7;
        const ushort4 value = DECODE==3 ? corrected+adjust : corrected-adjust;
        scaled=select(value,corrected,(corrected & ushort4(0x7fff))==ushort4(0));
    }
    *((device vec<T,4>*)(XP + ((block*4 + part)*32 + l)*4)) = as_type<vec<T,4>>(scaled);
}
