// Exact affine g64 metadata packing. ARM64 AdvSIMD. No approximation
// is trusted: every stored ushort is read back and both BF16 fields
// must reconstruct the original word before the result may be used.
#include <arm_neon.h>
#include <cstdint>
#include <cstddef>
#include <cstring>

namespace {
using U=uint32x4_t;
using F=float32x4_t;
inline U V(unsigned a){return vdupq_n_u32(a);}
inline F asf(U x){return vreinterpretq_f32_u32(x);}
inline U asu(F x){return vreinterpretq_u32_f32(x);}

template<bool Wide> inline U expand(U h,unsigned base,bool has_zero) {
    U scale=vaddq_u32(vandq_u32(h,V(Wide?0x87ff:0x83ff)),V(base));
    U z=Wide?vaddq_u32(vandq_u32(vshrq_n_u32(h,11),V(7)),V(7)):
             vandq_u32(vshrq_n_u32(h,10),V(15));
    U bits=asu(vmulq_f32(vnegq_f32(asf(vshlq_n_u32(scale,16))),vcvtq_f32_u32(z)));
    U bias=vaddq_u32(vandq_u32(bits,V(0xffff0000)),
                      vshlq_n_u32(vandq_u32(h,V(0x4000)),2));
    U word=vorrq_u32(bias,scale);
    return has_zero?vbslq_u32(vceqq_u32(h,V(0)),V(46039),word):word;
}

template<bool Wide,bool Estimate> inline U compress(U word,unsigned base) {
    const U scale=vandq_u32(word,V(65535));
    const F sf=vnegq_f32(asf(vshlq_n_u32(scale,16)));
    const F bf=asf(vandq_u32(word,V(0xffff0000)));
    // vrecpe is only an index proposal. A bad index will be detected in
    // the independent verification pass, followed by an exact fallback.
    F ratio=Estimate?vmulq_f32(bf,vrecpeq_f32(sf)):vdivq_f32(bf,sf);
    U z=vcvtnq_u32_f32(ratio);
    const F prod=vmulq_f32(sf,vcvtq_f32_u32(z));
    U adj=vsubq_u32(vshrq_n_u32(word,16),vshrq_n_u32(asu(prod),16));
    U idx=Wide?vshlq_n_u32(vsubq_u32(z,V(7)),11):vshlq_n_u32(z,10);
    const U unique=vceqq_u32(word,V(46039));
    U valid=vandq_u32(vcgeq_u32(z,V(7)),vcleq_u32(z,V(Wide?14:15)));
    valid=vandq_u32(valid,vcleq_u32(adj,V(1)));
    U packed=vorrq_u32(vsubq_u32(scale,V(base)),vorrq_u32(idx,vshlq_n_u32(adj,14)));
    // A zero is the narrow sentinel only. Invalid inputs are never silently
    // accepted: the round-trip pass also rejects zero in all other cells.
    return vbslq_u32(vbicq_u32(valid,unique),packed,V(0));
}

template<bool Wide> bool verify(const uint32_t* in,const uint16_t* code,
                                size_t n,unsigned base,bool has_zero) {
    U diff=V(0);
    for(size_t i=0;i<n;i+=8) {
        uint16x8_t pair=vld1q_u16(code+i);
        U a=vmovl_u16(vget_low_u16(pair)),b=vmovl_high_u16(pair);
        if constexpr(Wide){
            // A wide all-zero code denotes offset zero at z=7, which is legal.
        } else {
            U minz=V(7);
            U x=vandq_u32(vshrq_n_u32(a,10),V(15)),y=vandq_u32(vshrq_n_u32(b,10),V(15));
            U bad_x=vcltq_u32(x,minz),bad_y=vcltq_u32(y,minz);
            if(has_zero){
                bad_x=vbicq_u32(bad_x,vceqq_u32(a,V(0)));
                bad_y=vbicq_u32(bad_y,vceqq_u32(b,V(0)));
            }
            diff=vorrq_u32(diff,vorrq_u32(bad_x,bad_y));
        }
        U left=veorq_u32(expand<Wide>(a,base,has_zero),vld1q_u32(in+i));
        U right=veorq_u32(expand<Wide>(b,base,has_zero),vld1q_u32(in+i+4));
        diff=vorrq_u32(diff,vorrq_u32(left,right));
    }
    return vmaxvq_u32(diff)==0;
}

template<bool Wide,bool Estimate>
bool store_codes(const uint32_t* in,uint16_t* out,size_t n,unsigned base,bool zero) {
    for(size_t i=0;i<n;i+=8){
        U x=compress<Wide,Estimate>(vld1q_u32(in+i),base);
        U y=compress<Wide,Estimate>(vld1q_u32(in+i+4),base);
        vst1q_u16(out+i,vcombine_u16(vmovn_u32(x),vmovn_u32(y)));
    }
    return verify<Wide>(in,out,n,base,zero);
}
}

// Return 1 for an unsupported tensor. The caller keeps the uncompressed
// tensor or uses the scalar policy. No writes occur outside the exact n.
extern "C" int lfm_meta_pack(const uint32_t* in,uint16_t* out,size_t n,
                              uint32_t* info,int estimate) {
    if(!in || !out || !info || !n || n%8)return -1;
    U lo=V(65535),hi=V(0),has=V(0),invalid=V(0);
    for(size_t i=0;i<n;i+=4){
        U w=vld1q_u32(in+i);
        U s=vandq_u32(w,V(0x7fff));
        U b=vandq_u32(vshrq_n_u32(w,16),V(0x7fff));
        // Subnormal magnitudes are deliberately delegated to the slow path.
        invalid=vorrq_u32(invalid,vorrq_u32(vcltq_u32(s,V(128)),vcgeq_u32(vmaxq_u32(s,b),V(0x7f80))));
        U zero=vceqq_u32(w,V(46039));
        lo=vminq_u32(lo,vbslq_u32(zero,V(65535),s));
        hi=vmaxq_u32(hi,vbicq_u32(s,zero));
        has=vorrq_u32(has,zero);
    }
    unsigned a=vminvq_u32(lo),b=vmaxvq_u32(hi);
    if(vmaxvq_u32(invalid) || b<a || b-a>=2048)return 1;
    bool wide=b-a>=1024,zero=vmaxvq_u32(has)!=0;
    if(wide && zero)return 1;
    unsigned choices[2][4]={{14848,14720,14976,a},{13696,13632,13568,a}};
    unsigned base=a;
    for(unsigned v:choices[wide])if(v<=a && b-v<(wide?2048u:1024u)){base=v;break;}
    bool ok=false;
    if(estimate)ok=wide?store_codes<true,true>(in,out,n,base,zero):store_codes<false,true>(in,out,n,base,zero);
    if(!ok)ok=wide?store_codes<true,false>(in,out,n,base,zero):store_codes<false,false>(in,out,n,base,zero);
    if(!ok)return 1;
    info[0]=base;info[1]=unsigned(wide);info[2]=unsigned(zero);
    return 0;
}

extern "C" int lfm_meta_verify(const uint32_t* in,const uint16_t* out,
                                size_t n,unsigned base,int wide,int zero) {
    if(!in || !out || !n || n%8 || (wide && zero))return 0;
    return wide?verify<true>(in,out,n,base,zero):verify<false>(in,out,n,base,zero);
}
