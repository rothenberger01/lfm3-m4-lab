// Recover the original four adjacent nibbles in a split-plane tied embedding.
uint k4=CHUNK*4;
uint r=token&7u, col=(k4>>5)&3u;
uint tile=(token/8)*16+k4/128;
uint idx=tile*32+((r&4u)<<2)+((r&3u)<<1)+((col&2u)<<2)+(col&1u);
constexpr uint stride=128000*2048/32;
uint shift=k4&16u;
uint3 codes=uint3(*(device const uint2*)(P+2*idx),P[2*stride+idx])>>shift;
uint lo=P[3*stride+stride/2+idx]>>shift;
uint sb=P[3*stride+16*tile+2*r+(col>>1)];
T s=as_type<T>(ushort(sb)), b=as_type<T>(ushort(sb>>16));
uint w=0;
#pragma clang loop unroll(full)
for(uint j=0;j<4;j++){
    uint a=(k4&15u)+j;
    uint q;
    if(a<15)q=(codes[a/5]>>(3*(a%5)))&7u;
    else q=((codes.x>>15)&1u)|((codes.y>>14)&2u)|((codes.z>>13)&4u);
    w|=(2*q+((lo>>a)&1u))<<(4*j);
}
