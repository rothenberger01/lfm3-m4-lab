// Prepare both eight-position panels in a single dispatch. One uint4
// contains two BF16 pairs for each of the two matrix left operands.
// A lane needs one float2 for both associated unscaled activation sums.
const uint i=thread_position_in_grid.x, l=i&31u, job=i>>5;
const uint panel=job&1u, block=job>>1;
const uint row=l&7u, stripe=block*4+(l>>3);
using B4=vec<T,4>;
const device B4* src=(device const B4*)(X+(panel*8+row)*K+stripe*16);
float sx=0.0f, positive=0.0f, negative=0.0f;
uint lo=255,hi=0,unit=255;
uint2 corrected[4];
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const B4 raw=src[j];
    const float4 x=float4(raw);
    sx+=x.x+x.y+x.z+x.w;
    const float4 p=max(x,0.0f), n=max(-x,0.0f);
    positive+=p.x+p.y+p.z+p.w;
    negative+=n.x+n.y+n.z+n.w;
    const ushort4 u=as_type<ushort4>(raw), bits=u&ushort4(0x7fff);
    const ushort4 threshold=ushort4(1,5,9,13)<<7;
    corrected[j]=as_type<uint2>(select(u&ushort4(0x8000),u,bits>=threshold));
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
const uint mask=simd_or(exact ? 0u : (1u<<(l>>3)));
if (!l) MASK[job]=mask;
SUMS[(stripe*8+row)*2+panel]=sx;
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const uint a=corrected[j/2][j&1], b=corrected[j/2+2][j&1];
    *((device uint2*)(XP+((stripe*8+row)*4+j)*8+panel*4))=uint2(a,b);
}
