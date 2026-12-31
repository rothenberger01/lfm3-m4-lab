// Prepare one or two panels of eight positions. For a short last panel
// each active position can own two columns. The two K4 partials inside
// each K8 MMA then reach the output separately, without a repair pass.
constexpr int MT=(M+7)/8;
const uint i=thread_position_in_grid.x, l=i&31u, job=i>>5;
const uint block=job%(K/64), panel=job/(K/64);
const bool paired=PAIR && panel==MT-1;
const uint row=panel*8+(l&7u);
const uint pos=min(row,uint(M-1))*K + block*64 + (l>>3)*16;
using B4=vec<T,4>;
const device B4* src=(device const B4*)(X+pos);
float sum=0.0f, positive=0.0f, negative=0.0f;
uint lo=255, hi=0, unit=255;
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const B4 raw=row<M ? src[j] : B4(0);
    const float4 v=float4(raw);
    sum+=v.x + v.y + v.z + v.w;
    if (!paired) {
        const float4 a=max(v,0.0f), b=max(-v,0.0f);
        positive+=a.x+a.y+a.z+a.w;
        negative+=b.x+b.y+b.z+b.w;
        const ushort4 bits=as_type<ushort4>(raw)&ushort4(0x7fff);
        #pragma clang loop unroll(full)
        for (int p=0;p<4;++p) {
            if (bits[p]) {
                const uint e=uint(bits[p]>>7);
                lo=min(lo,e);
                hi=max(hi,e);
                unit=min(unit,e+ctz(128u|(uint(bits[p])&127u)));
            }
        }
    }
}
const float threshold=as_type<float>(min(unit+17u,254u)<<23);
const bool safe=lo>=16u && hi<=232u && max(positive,negative)*15.0001f<=threshold;
const uint mask=simd_or(safe ? 0u : (1u<<(l>>3)));
if (!l) MASK[job]=mask;
SUMS[i]=sum;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
const uint token=panel*8+(paired ? fc/2 : fc);
#pragma clang loop unroll(full)
for (int part=0;part<4;++part) {
    const device T* payload=X+min(token,uint(M-1))*K+block*64+part*16+fr;
    B4 data=B4(0);
    if (paired) {
        if (token<M) {
            data[fr<4 ? 0 : 1]=payload[0];
            data[fr<4 ? 2 : 3]=payload[8];
        }
    } else {
        if (token<M) {data.x=payload[0]; data.z=payload[8];}
        if (token+1<M) {data.y=payload[K]; data.w=payload[K+8];}
    }
    const ushort4 raw=as_type<ushort4>(data);
    const ushort limit=ushort((1u+4u*(fr&3u))<<7);
    const ushort4 corrected=select(raw & ushort4(0x8000),raw,
                                   (raw & ushort4(0x7fff))>=ushort4(limit));
    *((device B4*)(XP+((job*4+part)*32+l)*4))=as_type<B4>(corrected);
}
