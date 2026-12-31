// The K64 activation buffer contains two interleaved K16 pairs. Pack
// the sum vectors along the K dimension, retaining scalar addition order.
const uint i=thread_position_in_grid.x, l=i&31u, block=i>>5;
const uint token=l&7u, part=l>>3;
const uint pos=token*K+block*64+part*16;
using B4=vec<T,4>;
const device B4* src=(device const B4*)(X+pos);
// Each row of eight activations has a mask byte. Rows within a pair
// can swap places to give one position its own 4-term partial sums.
float sx=0.0f;
float4 positive,negative;
uint lo=255,hi=0;
uint4 unit=uint4(255u);
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const B4 raw=src[j];
    const float4 x=float4(raw);
    sx+=x.x+x.y+x.z+x.w;
    const float4 p=max(x,0.0f), n=max(-x,0.0f);
    positive[j]=p.x+p.y+p.z+p.w;
    negative[j]=n.x+n.y+n.z+n.w;
    const ushort4 u=as_type<ushort4>(raw), bits=u&ushort4(0x7fff);
    #pragma clang loop unroll(full)
    for (int b=0;b<4;++b) {
        if (bits[b]) {
            const uint e=uint(bits[b]>>7);
            lo=min(lo,e);
            hi=max(hi,e);
            unit[j]=min(unit[j],e+ctz(128u|(uint(bits[b])&127u)));
        }
    }
}
const float p01=positive.x+positive.y, n01=negative.x+negative.y;
const float p23=positive.z+positive.w, n23=negative.z+negative.w;
const uint u01=min(unit.x,unit.y), u23=min(unit.z,unit.w);
const uint u012=min(u01,unit.z);
const bool range=lo>=16u && hi<=232u;
const bool prefix=max(p01+positive.z,n01+negative.z)*15.0001f<=as_type<float>(min(u012+17u,254u)<<23);
const bool suffix=max(p23,n23)*15.0001f<=as_type<float>(min(u23+17u,254u)<<23);
const bool exact=range && prefix && suffix;
const uint unsafe=simd_or(exact ? 0u : (1u<<l));
// Mode 1 uses exact BF16 X*128. Modes 2 and 3 must fit in the
// normal half range after multiplying X by 128 or by (1024,64).
const bool outside=TYPE_MODE==1 ? hi>247u :
                   TYPE_MODE==2 ? (lo<106u || hi>135u) :
                   TYPE_MODE==3 ? (lo<107u || hi>132u) : false;
const uint wide=simd_or(outside ? (1u<<part) : 0u);
uint mask=0u;
SUMS[(block*4+token/2)*8+part*2+(token&1u)]=sx;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
const ushort limit=ushort((1u+4u*(fr&3u))<<7);
#pragma clang loop unroll(full)
for (int pair=0;pair<2;++pair) {
    uint2 packed[2];
    #pragma clang loop unroll(full)
    for (int side=0;side<2;++side) {
        const device T* a=X+fc*K+block*64+pair*32+side*16+fr;
        const ushort4 bits=as_type<ushort4>(B4(a[0],a[K],a[8],a[K+8]));
        const ushort4 sign=bits&ushort4(0x8000), mag=bits&ushort4(0x7fff);
        const uint chunk=2*pair+side;
        const uint risk=(unsafe>>(8*chunk))&255u;
        const bool collision=(risk&(risk>>1)&85u)!=0;
        const bool use_wide=(wide&(1u<<chunk))!=0;
        const bool rotate=!collision && !use_wide && (risk&(2u<<fc));
        // 254 and 255 each have at least one pair collision. Thus neither
        // can occur as a genuine swap plan.
        const uint plan=use_wide ? 254u : (collision ? 255u : risk);
        mask|=plan<<(8*chunk);
        ushort4 v=select(sign,bits,mag>=ushort4(limit));
        if (!use_wide) {
            if constexpr (TYPE_MODE==1) {
                v=select(sign,bits+ushort4(7u<<7),mag>=ushort4(limit));
            } else if constexpr (TYPE_MODE==2 || TYPE_MODE==3) {
                const ushort4 shift=TYPE_MODE==2 ? ushort4(7) : ushort4(10,10,6,6);
                const ushort4 scaled=(mag-((ushort4(112)-shift)<<7))<<3;
                v=sign|select(scaled,ushort4(0),mag==ushort4(0));
            }
        }
        packed[side]=as_type<uint2>(rotate ? v.yxwz : v);
    }
    *((device uint4*)(XP+((block*2+pair)*32+l)*8))=uint4(packed[0],packed[1]);
}
if (!l) MASK[block]=mask;
