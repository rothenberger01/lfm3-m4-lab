// Matrix A holds X and matrix B holds Q4 codes. Each lane owns a
// pair of output channels at one K coordinate. With a fused MLP the
// pair is gate_i/up_i. This is a permutation of the original Q4 data.
const uint tid=thread_position_in_grid.x;
const uint job=tid>>5, l=tid&31u;
const uint tile=job/(K/64), block=job%(K/64);
const uint r=((l>>2)&4u)|((l>>1)&3u);
const uint c=((l>>1)&4u)|((l&1u)*2u);
const uint row0=GATED ? tile*4+c/2 : tile*8+c;
const uint row1=GATED ? row0+N/2 : row0+1;
const uint idx0=row0*(K/64)+block, idx1=row1*(K/64)+block;
const device uint4* src0=(device const uint4*)(W+idx0*8);
const device uint4* src1=(device const uint4*)(W+idx1*8);
uint2 words;
#pragma clang loop unroll(full)
for(int half_idx=0;half_idx<2;++half_idx) {
    const uint4 a=(src0[half_idx]>>(4*r))&15u;
    const uint4 b=(src1[half_idx]>>(4*r))&15u;
    const uint4 both=a|(b<<16);
    words[half_idx]=both.x|(both.y<<4)|(both.z<<8)|(both.w<<12);
}
// Pair tiles for all loads. The K32 layout separates the two halves
// of each K64 cell. The K64 layout coalesces them in one uint4.
const uint cell=(tile/2)*(K/64)+block;
if constexpr (SMALL) {
    P[(2*cell  )*64+2*l+(tile&1u)]=words.x;
    P[(2*cell+1)*64+2*l+(tile&1u)]=words.y;
} else {
    *((device uint2*)(P+cell*128+4*l+2*(tile&1u)))=words;
}
if (!r) {
    const uint meta=N*(K/8)+cell*16+2*c+2*(tile&1u);
    const uint2 s=uint2(as_type<ushort>(S[idx0]),as_type<ushort>(S[idx1]));
    const uint2 b=uint2(as_type<ushort>(B[idx0]),as_type<ushort>(B[idx1]));
    *((device uint2*)(P+meta))=s|(b<<16);
}
