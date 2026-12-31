// Fused post RMSNorm -> BF16 residual -> next RMSNorm, two barriers for two
// distinct shared arrays. Keep the BF16 rounding points of mlx.fast.rms_norm.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint t = sg * 32 + lane;
const uint start = threadgroup_position_in_grid.x * 2048 + t * 4;
threadgroup float squares[2][16];
using B4 = vec<T,4>;
const B4 update = *((device const B4*)(O + start));
const B4 residual = *((device const B4*)(H + start));
const B4 post = *((device const B4*)(POST + 4 * t));
const B4 next = *((device const B4*)(NEXT + 4 * t));
B4 a = update;
#pragma clang loop unroll(full)
for (int step = 0; step < 2; ++step) {
    float local = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float f = float(a[j]);
        local += f * f;
    }
    const float s = simd_sum(local);
    if (!lane) squares[step][sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float all = simd_sum(lane < 16 ? squares[step][lane] : 0.0f);
    const float inv = metal::precise::rsqrt(all * (1.0f / 2048.0f) + 1.0e-5f);
    const B4 normalized = B4(float4(a) * inv);
    if (step == 0) {
        // MLX writes normalized*post to a BF16 tensor before the residual
        // addition. Even two BF16 statements can be contracted to one FMA by
        // Metal. Round the exact BF16 product explicitly, nearest ties-to-even.
        const uint4 product = as_type<uint4>(float4(normalized) * float4(post));
        const uint4 rounded = (product + 0x7fffu + ((product >> 16) & 1u)) & 0xffff0000u;
        a = B4(float4(residual) + as_type<float4>(rounded));
        *((device B4*)(H + start)) = a;
        if constexpr (TAP) *((device B4*)(TAPS+threadgroup_position_in_grid.x*10240+4*t))=a;
    } else {
        a=normalized*next;
        if constexpr (WRITE_X) *((device B4*)(X + start))=a;
    }
}

// Four adjacent lanes make one K16. Compute the BF16 activation sum
// with four separate left-to-right local sums, preserving MLX order.
const uint row=threadgroup_position_in_grid.x;
const uint stripe=t>>2, part=stripe&3u, block=stripe>>2;
const uint quarter=t&3u, base=lane&~3u;
const float4 f=float4(a);
const float4 p=max(f,0.0f), n=max(-f,0.0f);
const float sum=f.x+f.y+f.z+f.w;
const float2 pn=float2(p.x+p.y+p.z+p.w,n.x+n.y+n.z+n.w);
const ushort4 raw=as_type<ushort4>(a),mag=raw&ushort4(0x7fff);
uint unit=255u;
#pragma clang loop unroll(full)
for (int j=0;j<4;++j) {
    if (mag[j]) {
        const uint e=uint(mag[j]>>7);
        unit=min(unit,(e>=16u && e<=232u) ? e+ctz(128u|(uint(mag[j])&127u)) : 0u);
    }
}
const float2 p01=pn+simd_shuffle_xor(pn,1u);
const uint u01=min(unit,simd_shuffle_xor(unit,1u));
const float2 p23=simd_shuffle_xor(p01,2u);
const uint u23=simd_shuffle_xor(u01,2u);
bool exact;
if constexpr (ENVELOPE) {
    const float2 p012=p01+simd_shuffle(pn,ushort(base+2u));
    const uint u012=min(u01,simd_shuffle(unit,ushort(base+2u)));
    const bool a12=max(p012.x,p012.y)*15.0001f<=as_type<float>(min(u012+17u,254u)<<23);
    const bool b8=max(p23.x,p23.y)*15.0001f<=as_type<float>(min(u23+17u,254u)<<23);
    exact=min(u01,u23)>0u && a12 && b8;
} else {
    const float2 total=p01+p23;
    const uint u=min(u01,u23);
    exact=u>0u && max(total.x,total.y)*15.0001f<=as_type<float>(min(u+17u,254u)<<23);
}
// The byte path leaves one byte per row and K128 for the consumer.
// In the atomic path the embedding kernel clears the per-layer bitmap.
// Each SIMDgroup writes at most two nonzero nibbles.
const uint mask=simd_or(quarter==0 && !exact ? (1u<<((t>>2)&7u)) : 0u);
if constexpr (ATOMIC_MASK) {
    if (!lane && (mask&15u))
        atomic_fetch_or_explicit((device atomic_uint*)(MASK+2*sg),mask&15u,memory_order_relaxed);
    if (!lane && (mask>>4))
        atomic_fetch_or_explicit((device atomic_uint*)(MASK+2*sg+1),mask>>4,memory_order_relaxed);
} else {
    if (!lane) ((device uchar*)MASK)[sg*8+row]=uchar(mask);
}
const float sx=sum+simd_shuffle(sum,ushort(base+1u))
                  +simd_shuffle(sum,ushort(base+2u))
                  +simd_shuffle(sum,ushort(base+3u));
if (!quarter) {
    const uint off=LEFT ? (block*8+row)*4+part : (block*4+row/2)*8+part*2+(row&1u);
    SUMS[off]=sx;
}
const ushort4 limit=ushort4(1,5,9,13)<<7;
const ushort4 fixed=select(raw&ushort4(0x8000),raw,mag>=limit);
if constexpr (LEFT || PAIRS) {
    const uint2 mine=as_type<uint2>(fixed);
    const uint2 peer=simd_shuffle_xor(mine,2u);
    const uint low=quarter<2 ? mine.x : peer.y;
    const uint high=quarter<2 ? peer.x : mine.y;
    // One lane owns k, k+1, k+8, k+9 after exchanging half a K16.
    const uint j=2u*(quarter&1u)+(quarter>>1);
    if constexpr (LEFT) {
        const uint index=((stripe/2*8+row)*4+j)*8+(stripe&1u)*4u;
        *((device uint2*)(XP+index))=uint2(low,high);
    } else {
        const uint fr=2u*j;
        const uint loc=((fr&4u)<<2)|((fr&3u)<<1)|((row&4u)<<1)|((row&2u)>>1);
        const uint index=(stripe/2*32+loc)*8+(stripe&1u)*4u+(row&1u)*2u;
        *((device uint*)(XP+index))=(low&65535u)|(high<<16);
        *((device uint*)(XP+index+16))=(low>>16)|(high&0xffff0000u);
    }
} else {
    // Direct BF16 scatter, preserving the original x6 register layout.
    const uint loc=((quarter&1u)<<4)|((row&4u)<<1)|((row&2u)>>1);
    const uint index=(stripe/2*32+loc)*8+(stripe&1u)*4u+(row&1u)+(quarter&2u);
    #pragma clang loop unroll(full)
    for (int j=0;j<4;++j) XP[index+j*16]=as_type<T>(fixed[j]);
}
