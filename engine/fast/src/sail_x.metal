// The K64 activation buffer contains two interleaved K16 pairs. Pack
// the sum vectors along the K dimension, retaining scalar addition order.
const uint i=thread_position_in_grid.x, l=i&31u, block=i>>5;
const uint token=l&7u, part=l>>3;
const uint pos=token*K+block*64+part*16;
using B4=vec<T,4>;
const device B4* src=(device const B4*)(X+pos);
// Each of the eight SIMDgroups owns four K64 rounds interleaved
// across K=2048. Its four mask bytes are stored as a single word.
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
const uint u=min(u01,u23);
const bool full=max(p01+p23,n01+n23)*15.0001f<=as_type<float>(min(u+17u,254u)<<23);
const bool exact=range && (ENVELOPE ? prefix && suffix : full);
const uint mask=simd_or((exact ? 0u : (1u<<part))|((RAW_CODE && hi>230u) ? 16u : 0u));
if (!l) ((device uchar*)MASK)[(block&7u)*4+block/8]=uchar(mask);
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
        const ushort4 boost=RAW_CODE && !(mask&16u) ? ushort4(24,24,20,20)<<7 : ushort4(0);
        const ushort4 v=select(sign,bits+boost,mag>=ushort4(limit));
        packed[side]=as_type<uint2>(v);
    }
    *((device uint4*)(XP+((block*2+pair)*32+l)*8))=uint4(packed[0],packed[1]);
}
