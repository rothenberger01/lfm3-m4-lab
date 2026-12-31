// Four outputs x M candidate rows. The BF16 quantization is unchanged.
// Powers of two are eliminated by decoding into exactly represented integer
// nibbles. Only integer codes use half. Accumulations remain float.
const uint lane = thread_index_in_simdgroup;
const uint channel = thread_position_in_grid.x >> 5;
const uint n = channel * (GATED ? 2 : 4);
constexpr uint step_size = K / 512;
const device uint4* wtiles = (device const uint4*)P + channel * step_size * 72;
float4 acc[M] = {};
#pragma clang loop unroll(disable)
for (uint kk = 0; kk < step_size; ++kk) {
    const device uint4* block = wtiles + kk*72;
    const uint4 u = block[lane], v = block[32 + lane];
    const uint4 sb = block[64 + (lane >> 2)];
    const float4 scale = as_type<float4>(sb << 16);
    const float4 bias = as_type<float4>(sb & 0xffff0000u);
    // Keep this loop's operand order fixed when changing the tile schedule.
    auto load_x = [&](uint m, uint g) -> float4 {
        const uint ix = PACK_X ? (((kk * M + m) * 4 + g) * 32 + lane) * 4
                               : (m * K + kk * 512 + lane * 16 + g * 4);
        return float4(*((device const vec<U,4>*)(X + ix)));
    };
    auto decode = [&](int g, int j) -> half4 {
        const uint2 pair = uint2(u[g], v[g]) >> (4*j);
        if constexpr (INT4) {
            return half4(as_type<ushort4>(pair & 0x000f000fu));
        } else {
            return as_type<half4>((pair & 0x000f000fu) | 0x64006400u) - 1024.0h;
        }
    };
    if constexpr (BY_COL) {
        float4 dots[M] = {};
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const float4 a = float4(decode(g,0)), b = float4(decode(g,1));
            const float4 c = float4(decode(g,2)), d = float4(decode(g,3));
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) {
                const float4 x = load_x(m,g);
                dots[m] += x.x * a + x.y * b + x.z * c + x.w * d;
            }
        }
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m) {
            float sx = SUMS[(m*step_size + kk)*32 + lane];
            acc[m] += scale * dots[m] + sx * bias;
        }
    } else {
        half4 q[4][4];
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g)
            for (int j = 0; j < 4; ++j)
                q[g][j] = decode(g,j);
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m) {
            float4 dp = 0;
            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const float4 x = load_x(m,g);
                dp += x.x * float4(q[g][0]) + x.y * float4(q[g][1])
                    + x.z * float4(q[g][2]) + x.w * float4(q[g][3]);
            }
            float sx = SUMS[(m*step_size+kk)*32 + lane];
            acc[m] += scale * dp + sx * bias;
        }
    }
}
#pragma clang loop unroll(full)
for (int m = 0; m < M; ++m) {
    const float4 y = simd_sum(acc[m]);
    if (lane == 0) {
        if constexpr (GATED) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const T gate = T(y[j]);
                const T up = T(y[2 + j]);
                const T ex = T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail = 1 / (1 + ex);
                const T sig = (gate < 0) ? tail : 1 - tail;
                Y[m * (N / 2) + n + j] = (gate * sig) * up;
            }
        } else {
            *((device vec<T,4>*)(Y + m * N + n)) = vec<T,4>(y);
        }
    }
}
