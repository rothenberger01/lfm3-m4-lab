// Inverse of transpose_pack(..., gated=False, stream=True) for head
// [128000,2048]. The low and high half-words hold adjacent vocabulary
// entries. Consecutive K coordinates in a group of four are eight
// uint words apart. Restore the original packed low sixteen bits.
const uint k4=CHUNK*4u;
const uint tile=token>>3, block=k4>>6;
const uint loc=((k4&4u)<<2)|((token&4u)<<1)|((token&2u)>>1);
const uint pos=((tile>>1)*32u+block)*128u+4u*loc+2u*(tile&1u)+((k4>>5)&1u);
const uint shift=(token&1u)*16u+((k4>>3)&3u)*4u;
const uint meta=128000u*256u+(tile*32u+block)*8u+(token&7u);
const uint sb=P[meta];
T s=as_type<T>(ushort(sb)), b=as_type<T>(ushort(sb>>16));
uint w=((P[pos]>>shift)&15u)|(((P[pos+8]>>shift)&15u)<<4)|
             (((P[pos+16]>>shift)&15u)<<8)|(((P[pos+24]>>shift)&15u)<<12);
