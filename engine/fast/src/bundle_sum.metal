// Assess each group of 16 original BF16 activations once per step.
// If each x_i is a multiple of u, then all partial sums for q in [0,15]
// are exact integers times u whenever 15*sum(abs(x)) <= 2^24*u.
// The low nonzero bit of the BF16 significand tightens the common unit.
const uint id = thread_position_in_grid.x;
const device vec<T,4>* src = (device const vec<T,4>*)X + id * 4;
float sx = 0.0f, mag = 0.0f;
uint emin = 255, emax = 0, unit = 255;
#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) {
    const vec<T,4> raw = src[i];
    const float4 a = float4(raw);
    sx += a.x + a.y + a.z + a.w;
    const float4 b = abs(a);
    mag += b.x + b.y + b.z + b.w;
    const ushort4 bits = as_type<ushort4>(raw) & ushort4(0x7fff);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const uint expv = uint(bits[j] >> 7);
        const uint mantissa = 128u | (uint(bits[j]) & 127u);
        if (bits[j]) {
            emin = min(emin, expv);
            emax = max(emax, expv);
            unit = min(unit, expv + ctz(mantissa));
        }
    }
}
// A rounded upper margin covers additions used in mag. Avoid extreme
// exponents and FTZ inputs. Zero groups can be evaluated in either order.
const float bound = as_type<float>(min(unit + 17u, 254u) << 23);
const bool exact = (emin >= 16u && emax <= 232u && mag * 15.0001f <= bound);
SUMS[id] = sx;
CHECK[id] = exact ? 0u : 1u;
