// One-time conversion of a read-only Q4_0/Q8_0 draft. Apple M4, 128-bit NEON.
// All lengths are checked by the Python wrapper before calling this routine.
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

static inline void pair_of_blocks(const uint8_t *p, uint8_t *out, uint16_t *sc) {
    std::memcpy(sc, p, 2);
    std::memcpy(sc+1, p+18, 2);
    const uint8x16_t u = vld1q_u8(p+2);
    const uint8x16_t v = vld1q_u8(p+20);
    const uint8x16_t even = vuzp1q_u8(u, v);
    const uint8x16_t odd = vuzp2q_u8(u, v);
    const uint8x16_t low = vdupq_n_u8(15);
    const uint8x16_t a = vbslq_u8(low,even,vshlq_n_u8(odd,4));
    const uint8x16_t b = vbslq_u8(low,vshrq_n_u8(even,4),odd);
    vst1q_u8(out,vcombine_u8(vget_low_u8(a),vget_low_u8(b)));
    vst1q_u8(out+16,vcombine_u8(vget_high_u8(a),vget_high_u8(b)));
}

extern "C" int lfm_gguf_neon(int format,size_t groups,const uint8_t *src,
                             uint8_t *out,uint16_t *scales) {
    if (!src || !out || groups==0) return 1;
    if (format==2 && scales) {
        while (groups>=2) {
            pair_of_blocks(src,out,scales);
            scales+=2;src+=36;out+=32;groups-=2;
        }
        if (groups) {
            std::memcpy(scales,src,2);
            for (size_t j=0; j<8; ++j) {
                const uint8_t a=src[2+2*j], b=src[3+2*j];
                out[j]=(a&15)|(b<<4);
                out[j+8]=(a>>4)|(b&240);
            }
        }
        return 0;
    }
    if (format==8) {
        for (size_t i=0; i<groups; ++i) {
            uint16_t val;
            std::memcpy(&val,src,2);
            float16x8_t s=vreinterpretq_f16_u16(vdupq_n_u16(val));
            #pragma clang loop unroll(full)
            for (int j=0; j<4; ++j) {
                int8x8_t q=vreinterpret_s8_u8(vld1_u8(src+2+8*j));
                float16x8_t x=vcvtq_f16_s16(vmovl_s8(q));
                vst1q_u8(out+16*j,vreinterpretq_u8_f16(vmulq_f16(x,s)));
            }
            src+=34;out+=64;
        }
        return 0;
    }
    return 2;
}
