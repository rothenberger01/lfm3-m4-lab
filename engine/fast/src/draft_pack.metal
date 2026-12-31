// One-off layout change. Codes are kept 4-bit, never dequantized in memory.
// Each 8-row tile occupies 128 words plus 16 words for scale/bias.
// Both g32 Q4_0 and g64 affine occupy exactly 18 bytes per 32 values.
uint id=thread_position_in_grid.x,l=id&31u,tile=id>>5;
uint r=((l>>2)&4u)|((l>>1)&3u);
uint c=((l>>1)&4u)|((l&1u)*2u);
uint n=8*(tile/(K/128))+r;
uint base=n*K+128*(tile%(K/128))+c*16;
uint4 u=*(device const uint4*)(W+(base>>3));
uint4 v=uint4((u.x&0xffffu)|(u.z<<16),(u.x>>16)|(u.z&0xffff0000u),
              (u.y&0xffffu)|(u.w<<16),(u.y>>16)|(u.w&0xffff0000u));
uint data=tile*(PLANAR?128:144);
uint meta=PLANAR?N*(K/8)+tile*16:data+128;
*(device uint4*)(P+data+4*l)=v;
if(!(c&2u)) {
    uint ix=base/G;
    half2 sb;
    if constexpr(G==32) sb=half2(S[ix],S[ix+1]);
    else sb=half2(S[ix],B[ix]);
    P[meta+(l>>1)]=as_type<uint>(sb);
}
