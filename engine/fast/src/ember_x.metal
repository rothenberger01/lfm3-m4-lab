// The K64 activation buffer contains two interleaved K16 pairs. Pack
// the sum vectors along the K dimension, retaining scalar addition order.
const uint i=thread_position_in_grid.x, l=i&31u, block=i>>5;
const uint token=l&7u, part=l>>3;
const uint pos=token*K+block*64+part*16;
using B4=vec<T,4>;
const device B4* src=(device const B4*)(X+pos);
float sx=0.0f, positive=0.0f, negative=0.0f;
uint lo=255,hi=0,unit=255;
ushort4 original[4];
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const B4 raw=src[j];
    const float4 x=float4(raw);
    sx+=x.x+x.y+x.z+x.w;
    const float4 p=max(x,0.0f), n=max(-x,0.0f);
    positive+=p.x+p.y+p.z+p.w;
    negative+=n.x+n.y+n.z+n.w;
    const ushort4 u=as_type<ushort4>(raw), bits=u&ushort4(0x7fff);
    if constexpr (LEFT) original[j]=u;
    #pragma clang loop unroll(full)
    for (int b=0;b<4;++b) {
        if (bits[b]) {
            const uint e=uint(bits[b]>>7);
            lo=min(lo,e);
            hi=max(hi,e);
            unit=min(unit,e+ctz(128u|(uint(bits[b])&127u)));
        }
    }
}
const float bound=as_type<float>(min(unit+17u,254u)<<23);
// The two K8 halves use x * (2^a,2^b). ALGORITHM 0 uses a=b=7,
// ALGORITHM 1 uses (10,6) and corrects the dot by 2^14. ALGORITHM 2
// uses (24,20) on BF16 before a conventional FP32 multiply.
const bool fits=ALGORITHM==0 ? (lo>=106u && hi<=135u) :
                ALGORITHM==1 ? (lo>=107u && hi<=132u) :
                               (lo>=16u && hi<=230u);
const bool exact=fits && max(positive,negative)*15.0001f<=bound;
const uint risk=simd_or(exact ? 0u : (1u<<part));
const uint mask=BLOCK_FAST && risk ? 15u : risk;
if (!l) MASK[block]=mask;
if constexpr (LEFT) {
    SUMS[(block*8+token)*4+part]=sx;
    uint2 corrected[4];
    #pragma clang loop unroll(full)
    for (int j=0;j<4;++j) {
        const ushort4 bits=original[j], mag=bits&ushort4(0x7fff), sign=bits&ushort4(0x8000);
        const ushort shift=ALGORITHM==0 ? 7 : (ALGORITHM==1 ? 10 : 24)-(j>=2 ? 4 : 0);
        const ushort4 scaled=ALGORITHM==2 ? (mag+ushort4(shift<<7)) :
                             ((mag-ushort4((112u-shift)<<7))<<3);
        const ushort4 fast=sign|select(scaled,ushort4(0),mag==ushort4(0));
        const ushort4 threshold=ushort4(1,5,9,13)<<7;
        const ushort4 slow=select(sign,bits,mag>=threshold);
        corrected[j]=as_type<uint2>((mask&(1u<<part)) ? slow : fast);
    }
    #pragma clang loop unroll(full)
    for (int j=0;j<4;++j) {
        const uint a=corrected[j/2][j&1], b=corrected[j/2+2][j&1];
        const uint base=((block*2+part/2)*8+token)*4+j;
        *((device uint2*)(XP+base*8+(part&1u)*4))=uint2(a,b);
    }
} else {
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
            const ushort4 mag=bits&ushort4(0x7fff), sign=bits&ushort4(0x8000);
            const ushort4 shift=ALGORITHM==0 ? ushort4(7) :
                                (ALGORITHM==1 ? ushort4(10,10,6,6) : ushort4(24,24,20,20));
            const ushort4 scaled=ALGORITHM==2 ? (mag+(shift<<7)) : ((mag-((ushort4(112)-shift)<<7))<<3);
            const ushort4 fast=sign|select(scaled,ushort4(0),mag==ushort4(0));
            const ushort4 slow=select(sign,bits,mag>=ushort4(limit));
            packed[side]=as_type<uint2>((mask&(1u<<(2*pair+side))) ? slow : fast);
        }
        *((device uint4*)(XP+((block*2+pair)*32+l)*8))=uint4(packed[0],packed[1]);
    }
}
