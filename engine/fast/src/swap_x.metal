// One SIMDgroup classifies 32 independent K16 input vectors.
// Reuse the FTZ correction and conservative exactness test of z1.
// MASK contains one byte of scheduling information per stripe.
const uint i=thread_position_in_grid.x, l=i&31u, block=i>>5;
const uint pos=(l&7u)*K+block*64+(l>>3)*16;
using B4=vec<T,4>;
const device B4* a=(device const B4*)(X+pos);
float sx=0.0f, positive=0.0f, negative=0.0f;
uint lo=255, hi=0, unit=255;
bool early=false;
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    const B4 raw=a[j];
    const float4 v=float4(raw);
    sx+=v.x+v.y+v.z+v.w;
    const float4 p=max(v,0.0f), n=max(-v,0.0f);
    positive+=p.x+p.y+p.z+p.w;
    negative+=n.x+n.y+n.z+n.w;
    const ushort4 bits=as_type<ushort4>(raw)&ushort4(0x7fff);
    #pragma clang loop unroll(full)
    for (int b=0;b<4;++b) {
        if (bits[b]) {
            const uint e=uint(bits[b]>>7);
            lo=min(lo,e);
            hi=max(hi,e);
            unit=min(unit,e+ctz(128u|(uint(bits[b])&127u)));
        }
    }
    if (PREFIX && j==1) {
        const float lim=as_type<float>(min(unit+17u,254u)<<23);
        early=lo>=16u && hi<=232u && max(positive,negative)*15.0001f<=lim;
    }
}
const float lim=as_type<float>(min(unit+17u,254u)<<23);
const bool exact=lo>=16u && hi<=232u && max(positive,negative)*15.0001f<=lim;
const uint risk=simd_sum(exact ? 0u : (1u<<l));
const uint early_risk=simd_or(early ? 0u : (1u<<(l>>3)));
SUMS[i]=sx;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
uint mask=0;
#pragma clang loop unroll(full)
for (int part=0; part<4; ++part) {
    const uint flags=(risk>>(part*8))&255u;
    const uint id=((block*4+part)*32+l)*4;
    const device T* in=X+fc*K+block*64+part*16+fr;
    const B4 orig(in[0],in[K],in[8],in[K+8]);
    const ushort4 raw=as_type<ushort4>(orig);
    const ushort threshold=ushort((1u+4u*(fr&3u))<<7);
    const ushort4 bits=select(raw&ushort4(0x8000),raw,(raw&ushort4(0x7fff))>=ushort4(threshold));
    const B4 x=as_type<B4>(bits);
    B4 data=x;
    uint plan=0;
    if (flags) {
        B4 backup=B4(0);
        if constexpr (PREFIX) {
            // Keep the first K8 together if exact for all eight positions.
            const bool split_first=(early_risk&(1u<<part))!=0;
            plan=split_first ? 2u : 1u;
            if (fr>=4) {
                if (split_first) {
                    backup.x=x.x; backup.y=x.y;
                    data.x=T(0); data.y=T(0);
                }
                backup.z=x.z; backup.w=x.w;
                data.z=T(0); data.w=T(0);
            }
        } else {
            // Always split the first token of every pair. Rotate the pair
            // only if the second position is the one requiring correction.
            // Any collision triggers the fully split four-MMA path.
            const bool collision=(flags & (flags>>1) & 85u)!=0;
            const bool swap=!collision && (flags&(2u<<fc));
            plan=collision ? 255u : flags;
            const B4 u=swap ? x.yxwz : x;
            data=u;
            if (fr<4) {
                backup.x=u.x;
                data.x=T(0);
                if (collision) {backup.z=u.y; data.y=T(0);}
            } else {
                backup.y=u.z;
                data.z=T(0);
                if (collision) {backup.w=u.w; data.w=T(0);}
            }
        }
        *((device B4*)(XR+id))=backup;
    }
    *((device B4*)(XP+id))=data;
    mask|=plan<<(part*8);
}
if (!l) MASK[block]=mask;
