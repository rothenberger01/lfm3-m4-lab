// One read of the input vector feeds both the exactness test and a
// K-major pair layout. The two K8 fragments share one aligned B4 load.
const uint i=thread_position_in_grid.x, l=i&31u, block=i>>5;
const uint pos=(l&7u)*K+block*64+(l>>3)*16;
using B4=vec<T,4>;
const device B4* src=(device const B4*)(X+pos);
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
    if constexpr (PACK_X) {
        const ushort4 threshold=ushort4(1,5,9,13)<<7;
        corrected[j]=as_type<uint2>(select(u&ushort4(0x8000),u,bits>=threshold));
    }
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
if (!l) MASK[block]=mask;
SUMS[i]=sx;
if constexpr (PACK_X) {
    #pragma clang loop unroll(full)
    for (int j=0;j<2;++j) {
        const uint2 a=corrected[j], b=corrected[j+2];
        *((device uint4*)(XP+i*16+8*j))=uint4(a.x,b.x,a.y,b.y);
    }
}
