// Matrix engine for exactly eight positions. Original W is only used by
// repair mode 1; mode 2 reconstructs exceptional input groups from P.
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
        const uint risky = (mask >> (part * 8 + fc)) & 3u;
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            Mat a0, a1;
            const uint raw = words[nt][part/2] >> (8*(part&1));
            const half2 lo = as_type<half2>((raw & 0x000f000fu) | 0x64006400u) - 1024.0h;
            const half2 hi = as_type<half2>(((raw >> 4) & 0x000f000fu) | 0x64006400u) - 1024.0h;
            a0.thread_elements()[0] = float(lo.x);
            a0.thread_elements()[1] = float(lo.y);
            a1.thread_elements()[0] = float(hi.x);
            a1.thread_elements()[1] = float(hi.y);
            Mat res = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            simdgroup_multiply_accumulate(res,a0,x0,res);
            simdgroup_multiply_accumulate(res,a1,x1,res);
            float2 p = float2(res.thread_elements()[0],res.thread_elements()[1]);
            if constexpr (REPAIR != 0) {
                if (risky) {
                    ushort4 u;
                    if constexpr (REPAIR == 1) {
                        const uint row = first + 8*nt + fr;
                        u = *(device const ushort4*)(W + (row*K+col)/8);
                    } else {
                        // Reconstruct [q0..q3], [q4..q7], [q8..q11], [q12..q15].
                        const uint base = ((first/8 + nt) * (K/64) + block) * 72 + (l & ~9u) * 2 + part/2;
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 2; ++i) {
                            const uint x = P[base + i*16] >> (8*(part&1));
                            const uint y = P[base + i*16 + 2] >> (8*(part&1));
                            u[i] = ushort((x & 15u) | ((x >> 12) & 240u) |
                                         ((y & 15u) << 8) | ((y >> 4) & 61440u));
                            u[i+2] = ushort(((x >> 4) & 15u) | ((x >> 16) & 240u) |
                                         ((y & 240u) << 4) | ((y >> 8) & 61440u));
                        }
                    }
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 2; ++j) {
                        if (risky & (1u << j)) {
                            const device B4* src = (device const B4*)(X + (fc+j)*K+col);
                            float z = 0.0f;
                            #pragma clang loop unroll(full)
                            for (int v=0; v<4; ++v) {
                                const float4 b = float4(src[v]) * float4(1.0f, 0.0625f, 0.00390625f, 0.000244140625f);
                                z += b.x * (u[v] & 15u) + b.y * (u[v] & 240u)
                                   + b.z * (u[v] & 3840u) + b.w * (u[v] & 61440u);
                            }
                            p[j] = z;
                        }
                    }
                }
            }
            totals[nt][part] += coeff[nt].x * p + sx * coeff[nt].y;
        }
    }
}
threadgroup float2 red[NT][32][33];
#pragma clang loop unroll(full)
for (int nt = 0; nt < NT; ++nt)
    for (int part = 0; part < 4; ++part)
        red[nt][l][sg * 4 + part] = totals[nt][part];
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for (int nt = 0; nt < NT; ++nt) {
    #pragma clang loop unroll(full)
    for (int v = 0; v < 4; ++v) {
        const uint idx = sg * 4 + v;
        const uint row = first + nt*8 + (((idx >> 2) & 4u) | ((idx >> 1) & 3u));
        const uint tok = ((idx >> 1) & 4u) | ((idx & 1u) * 2u);
        const float2 result = simd_sum(red[nt][idx][l]);
        if (l == 0) {
            Y[tok*N+row] = T(result.x);
            Y[(tok+1)*N+row] = T(result.y);
        }
    }
}
