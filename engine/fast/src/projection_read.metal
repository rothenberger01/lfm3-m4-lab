// Diagnostic only. The stream path consumes each contiguous uint4 once.
// The tiled path reproduces the K64 address sequence of n1, including four
// readers of each scale/bias word. Every physical word affects a checked sum.
const uint l=thread_index_in_simdgroup;
if constexpr (LINEAR) {
    const uint id=thread_position_in_grid.x;
    const uint4 p=((device const uint4*)P)[id];
    const uint checksum=simd_sum((p.x+p.y)+(p.z+p.w));
    if (!l) Y[id>>5]=checksum;
} else {
    const uint sg=simdgroup_index_in_threadgroup;
    const uint group=threadgroup_position_in_grid.x;
    const uint fr=((l>>2)&4u)|((l>>1)&3u);
    uint2 q=uint2(0);
    uint coefficients=0;
    #pragma clang loop unroll(disable)
    for (uint block=sg;block<K/64;block+=8) {
        #pragma clang loop unroll(full)
        for (int nt=0;nt<2;++nt) {
            const uint tile=(group*2+nt)*(K/64)+block;
            q+=*(device const uint2*)(P+tile*64+2*l);
            coefficients+=P[N*(K/8)+tile*8+fr];
        }
    }
    const uint checksum=simd_sum(q.x+q.y+coefficients);
    if (!l) Y[group*8+sg]=checksum;
}
