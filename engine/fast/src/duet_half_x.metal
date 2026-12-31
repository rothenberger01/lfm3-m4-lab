// A normal BF16 x with exponent field in [106,135] maps exactly to a
// normal binary16 x*128. The binary16 significand has 3 more fraction
// bits, filled with zeros. The companion matrix stores q/128. If one
// value does not fit, the whole K16 stripe uses the original BF16 path.
const uint i=thread_position_in_grid.x, l=i&31u;
const uint stripe=i>>4, row=i&15u, panel=row>>3;
using B4=vec<T,4>;
const device B4* src=(device const B4*)(X+row*K+stripe*16);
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
    original[j]=as_type<ushort4>(raw);
    const ushort4 bits=original[j]&ushort4(0x7fff);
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
const bool exact=lo>=16u && hi<=232u && max(positive,negative)*15.0001f<=bound;
const bool fits=lo>=106u && hi<=135u;
const uint risk=(exact ? 0u : 1u<<panel)|(fits ? 0u : 4u);
const uint shift=8*(stripe&1u);
const uint mask=simd_or(risk<<shift);
if (!l) MASK[i>>5]=mask;
const bool wide=((mask>>shift)&(STYLE==2 ? 7u : 4u))!=0;
SUMS[(stripe*8+(row&7u))*2+panel]=sx;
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
    *((device uint2*)(XP+((stripe*8+(row&7u))*4+j)*8+panel*4))=uint2(a,b);
}
