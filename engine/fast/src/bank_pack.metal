// A bank contains NC adjacent groups of 16 output channels at common K64.
// Its code bytes are contiguous. Metadata follows the bank when LOCAL_META
// is selected, otherwise all metadata follows all codes in a second plane.
// With LEFT=true a lane holds codes for two channels at one K coordinate.
// With LEFT=false it holds two neighboring K values for a single channel.
const uint tid=thread_position_in_grid.x, job=tid>>5, l=tid&31u;
const uint tile=job/(K/64), block=job%(K/64);
const uint r=((l>>2)&4u)|((l>>1)&3u);
const uint c=((l>>1)&4u)|((l&1u)*2u);
const uint cell=tile/2, half_cell=tile&1u;
const uint bank=(cell/NC)*(K/64)+block;
const uint within=cell%NC;
const uint start=bank*(LOCAL_META ? 144u : 128u)*NC;
const uint data=start+within*128;
const uint meta=(LOCAL_META ? start+NC*128 : N*(K/8)+bank*NC*16)+within*16+half_cell*8;
uint2 words;
if constexpr (LEFT) {
    const uint row0=GATED ? tile*4+c/2 : tile*8+c;
    const uint row1=GATED ? row0+N/2 : row0+1;
    const uint idx0=row0*(K/64)+block, idx1=row1*(K/64)+block;
    const device uint4* src0=(device const uint4*)(W+idx0*8);
    const device uint4* src1=(device const uint4*)(W+idx1*8);
    #pragma clang loop unroll(full)
    for(int i=0;i<2;++i) {
        const uint4 a=(src0[i]>>(4*r))&15u;
        const uint4 b=(src1[i]>>(4*r))&15u;
        const uint4 both=a|(b<<16);
        words[i]=both.x|(both.y<<4)|(both.z<<8)|(both.w<<12);
    }
    *((device uint2*)(P+data+4*l+2*half_cell))=words;
    if (!r) {
        const uint2 s=uint2(as_type<ushort>(S[idx0]),as_type<ushort>(S[idx1]));
        const uint2 b=uint2(as_type<ushort>(B[idx0]),as_type<ushort>(B[idx1]));
        *((device uint2*)(P+meta+c))=s|(b<<16);
    }
} else {
    const uint row=GATED ? cell*8+r+half_cell*(N/2) : tile*8+r;
    const uint addr=row*(K/64)+block;
    const device uint4* raw=(device const uint4*)(W+addr*8);
    #pragma clang loop unroll(full)
    for(int i=0;i<2;++i) {
        const uint4 q=(raw[i]>>(4*c))&0xffu;
        const uint4 d=(q&15u)|((q&0xf0u)<<12);
        words[i]=d.x|(d.y<<4)|(d.z<<8)|(d.w<<12);
    }
    *((device uint2*)(P+data+64*half_cell+2*l))=words;
    if (!c) P[meta+r]=uint(as_type<ushort>(S[addr]))|
                      (uint(as_type<ushort>(B[addr]))<<16);
}
