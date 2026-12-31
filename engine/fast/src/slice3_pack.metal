// Exactly reversible 3+1 bit planes. One lane per 32 coefficients,
// two stripes of 16. The sixteenth pair occupies the unused high bits
// in the six halfwords of the 3-bit plane. All offsets are in uints.
uint idx=thread_position_in_grid.x;
uint tile=idx>>5, l=idx&31u;
uint r=((l>>2)&4u)|((l>>1)&3u), c=((l>>1)&4u)|((l&1u)*2u);
uint row=tile/(K/128)*8+r;
uint addr=row*K+(tile%(K/128))*128+c*16;
uint4 u=*(device const uint4*)(W+addr/8);
uint3 hi=0; uint lo=0;
#pragma clang loop unroll(full)
for(uint j=0;j<16;j++){
    uint pair=((u[j>>3]>>(4*(j&7)))&15u)|(((u[2+(j>>3)]>>(4*(j&7)))&15u)<<16);
    lo|=(pair&0x10001u)<<j;
    uint q=(pair>>1)&0x70007u;
    if(j<15) hi[j/5]|=q<<(3*(j%5));
    else for(uint t=0;t<3;t++)hi[t]|=((q>>t)&0x10001u)<<15;
}
constexpr uint L=N*K/32;
*(device uint2*)(P+idx*2)=hi.xy;
P[2*L+idx]=hi.z;
if(!(c&2))P[3*L+tile*16+r*2+(c>>2)]=uint(as_type<ushort>(S[addr/64]))|(uint(as_type<ushort>(B[addr/64]))<<16);
P[3*L+L/2+idx]=lo;
