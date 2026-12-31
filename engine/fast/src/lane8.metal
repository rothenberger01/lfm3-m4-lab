// Eight positions. Two FP32 8x8 matrix operations form a dot16 of raw
// integer codes and BF16 activations. Recompute every exceptional token
// in four adjacent lanes without reading any weight twice. In that path
// preserve the scalar reference's scaled input and four-term grouping.
const uint l = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x * BN;
const uint fr = ((l >> 2) & 4u) | ((l >> 1) & 3u);
const uint fc = ((l >> 1) & 4u) | ((l & 1u) * 2u);
constexpr int NT = BN / 8;
using Mat = simdgroup_matrix<float,8,8>;
using B4 = vec<T,4>;
float2 totals[NT][4] = {};
#pragma clang loop unroll(disable)
for (uint block = sg; block < K / 64; block += 8) {
    uint2 words[NT];
    float2 coeff[NT];
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        const uint idx = ((first/8 + nt) * (K/64) + block) * 72;
        words[nt] = *(device const uint2*)(P + idx + l*2);
        const uint sb = P[idx + 64 + fr];
        coeff[nt] = float2(as_type<float>(sb << 16), as_type<float>(sb & 0xffff0000u));
    }
    const uint mask = MASK[block];
    #pragma clang loop unroll(full)
    for (int part = 0; part < 4; ++part) {
        const uint col = block * 64 + part * 16;
        const float4 inputs = float4(*((device const B4*)(XP + ((block*4+part)*32+l)*4)));
        const float2 sx = *(device const float2*)(SUMS + (block*4+part)*8 + fc);
        Mat x0, x1;
        x0.thread_elements()[0] = inputs.x;
        x0.thread_elements()[1] = inputs.y;
        x1.thread_elements()[0] = inputs.z;
        x1.thread_elements()[1] = inputs.w;
        float2 p[NT];
        uint raw[NT];
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            Mat a0, a1;
            raw[nt] = words[nt][part/2] >> (8*(part&1));
            const half2 lo = as_type<half2>((raw[nt] & 0x000f000fu) | 0x64006400u) - 1024.0h;
            const half2 hi = as_type<half2>(((raw[nt] >> 4) & 0x000f000fu) | 0x64006400u) - 1024.0h;
            a0.thread_elements()[0] = float(lo.x);
            a0.thread_elements()[1] = float(lo.y);
            a1.thread_elements()[0] = float(hi.x);
            a1.thread_elements()[1] = float(hi.y);
            Mat res = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            simdgroup_multiply_accumulate(res,a0,x0,res);
            simdgroup_multiply_accumulate(res,a1,x1,res);
            p[nt] = float2(res.thread_elements()[0],res.thread_elements()[1]);
        }
        if constexpr (REPAIR != 0) {
            uint flags = (mask >> (part * 8)) & 255u;
            #pragma clang loop unroll(disable)
            while (flags) {
                const uint token = ctz(flags);
                flags &= flags - 1;
                const float4 b = float4(*((device const B4*)(X + token*K + col + 2*fc)));
                #pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt) {
                    const uint q = raw[nt];
                    float d;
                    if constexpr (REPAIR == 1) {
                        // Strict MLX reference, including exponent shifts.
                        const float4 z = b * float4(1.0f,0.0625f,0.00390625f,0.000244140625f);
                        d = z.x * float(q & 15u) + z.y * float((q >> 12) & 240u)
                          + z.z * float((q << 4) & 3840u) + z.w * float((q >> 8) & 61440u);
                    } else {
                        // Coefficients already decoded for MMA, same product
                        // on ordinary inputs where BF16 -> scaled FP32 is exact.
                        const half2 lo = as_type<half2>((q & 0x000f000fu) | 0x64006400u) - 1024.0h;
                        const half2 hi = as_type<half2>(((q >> 4) & 0x000f000fu) | 0x64006400u) - 1024.0h;
                        d = b.x * float(lo.x) + b.y * float(lo.y)
                          + b.z * float(hi.x) + b.w * float(hi.y);
                    }
                    const ushort base = ushort(l & ~9u);
                    const float ordered = simd_shuffle(d,base) + simd_shuffle(d,ushort(base|1))
                                        + simd_shuffle(d,ushort(base|8)) + simd_shuffle(d,ushort(base|9));
                    if (token == fc) p[nt].x = ordered;
                    if (token == fc + 1) p[nt].y = ordered;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt)
            totals[nt][part] += coeff[nt].x * p[nt] + sx * coeff[nt].y;
    }
}
threadgroup float2 red[NT][32][33];
#pragma clang loop unroll(full)
for (int nt = 0; nt < NT; ++nt)
    for (int part = 0; part < 4; ++part)
        red[nt][l][sg * 4 + part] = totals[nt][part];
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for (int v = 0; v < 4; ++v) {
    const uint idx = sg * 4 + v;
    const uint r = (((idx >> 2) & 4u) | ((idx >> 1) & 3u));
    const uint tok = ((idx >> 1) & 4u) | ((idx & 1u) * 2u);
    float2 y[NT];
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt)
        y[nt] = simd_sum(red[nt][idx][l]);
    if (l == 0) {
        if constexpr (GATED) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const T gate = T(y[0][j]);
                const T up = T(y[NT-1][j]);
                const T ex = T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail = 1 / (1 + ex);
                const T sig = (gate < 0) ? tail : 1 - tail;
                Y[(tok+j)*(N/2) + first/2 + r] = (gate * sig) * up;
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt = 0; nt < NT; ++nt) {
                Y[tok*N + first + nt*8 + r] = T(y[nt].x);
                Y[(tok+1)*N + first + nt*8 + r] = T(y[nt].y);
            }
        }
    }
}
