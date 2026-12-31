// Materialize a K4 suffix only when a second dot is necessary. The
// unconditional path always evaluates one MMA for each K8 region.
const uint i=thread_position_in_grid.x, l=i&31u;
const uint stripe=i>>4, row=i&15u, panel=row>>3;
using B4=vec<T,4>;
const device B4* src=(device const B4*)(X+row*K+stripe*16);
float sx=0.0f;
float4 positive,negative;
uint lo=255,hi=0;
uint4 unit=uint4(255u);
ushort4 original[4];
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const B4 raw=src[j];
    const float4 x=float4(raw);
    sx+=x.x+x.y+x.z+x.w;
    const float4 p=max(x,0.0f), n=max(-x,0.0f);
    positive[j]=p.x+p.y+p.z+p.w;
    negative[j]=n.x+n.y+n.z+n.w;
    original[j]=as_type<ushort4>(raw);
    const ushort4 bits=original[j]&ushort4(0x7fff);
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
// If every sum of terms 0..11 and every sum of terms 8..15 is
// representable, two independent K8 results reproduce the final
// rounding. A running K16 accumulator requires the stronger test.
const float p01=positive.x+positive.y, n01=negative.x+negative.y;
const float p23=positive.z+positive.w, n23=negative.z+negative.w;
const uint u01=min(unit.x,unit.y), u23=min(unit.z,unit.w);
const uint u012=min(u01,unit.z);
const bool range=lo>=16u && hi<=232u;
const bool prefix=max(p01+positive.z,n01+negative.z)*15.0001f<=as_type<float>(min(u012+17u,254u)<<23);
const bool suffix=max(p23,n23)*15.0001f<=as_type<float>(min(u23+17u,254u)<<23);
const bool early=range && max(p01,n01)*15.0001f<=as_type<float>(min(u01+17u,254u)<<23);
const bool exact=range && prefix && suffix;
const bool fits=lo>=106u && hi<=135u;
const uint split=exact ? 0u : ((PREFIX && early) ? 2u : 3u);
const uint risk=(split<<(2*panel))|((NARROW && !fits) ? 31u : 0u);
const uint shift=8*(stripe&1u);
const uint mask=simd_or(risk<<shift);
if (!l) MASK[i>>5]=mask;
const uint mode=(mask>>(shift+2*panel))&3u;
const bool wide=!NARROW || ((mask>>shift)&16u)!=0;
SUMS[((stripe/2)*8+(row&7u))*4+(stripe&1u)*2+panel]=sx;
uint2 encoded[4];
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const ushort4 u=original[j], mag=u&ushort4(0x7fff), sign=u&ushort4(0x8000);
    if (wide) {
        const ushort4 threshold=ushort4(1,5,9,13)<<7;
        encoded[j]=as_type<uint2>(select(sign,u,mag>=threshold));
    } else {
        const ushort4 moved=(mag-ushort4(105u<<7))<<3;
        encoded[j]=as_type<uint2>(sign|select(moved,ushort4(0),mag==ushort4(0)));
    }
}
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const uint a=encoded[j/2][j&1], b=encoded[j/2+2][j&1];
    const uint dst=((stripe*8+(row&7u))*4+j)*8+panel*4;
    const uint2 input=uint2(a,b);
    const uint2 tail=(j<2) ? uint2(0) : uint2((mode&1u) ? a : 0u,(mode&2u) ? b : 0u);
    *((device uint2*)(XP+dst))=input^tail;
    if ((mask>>shift)&15u) *((device uint2*)(XT+dst))=tail;
}
