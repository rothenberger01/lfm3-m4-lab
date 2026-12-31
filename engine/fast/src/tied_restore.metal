// Inverse of transpose_pack(gated=false, stream=true) for K=2048.
// A request for just M vocabulary rows reads exactly those rows' tiles.
// The rare full as_linear fallback uses row numbers 0..127999 instead.
const uint idx=thread_position_in_grid.x;
const uint row=idx>>8;
const uint token=GATHER ? min(uint(IDS[row]),127999u) : row;
const uint tile=token>>3;
const uint word=idx&255u;
const uint block=word>>3;
const uint tag=((token&4u)<<1)|((token&2u)>>1);
const uint pos=((tile>>1)*32u+block)*128u+4u*tag+2u*(tile&1u)+((word>>2)&1u);
const uint shift=(token&1u)*16u+(word&3u)*4u;
uint out=0;
#pragma clang loop unroll(full)
for(uint i=0;i<4;++i){
    out|=(((P[pos+8*i]>>shift)&15u)|(((P[pos+64+8*i]>>shift)&15u)<<16))<<(i*4);
}
W[idx]=out;
if((word&7u)==0){
    const uint sb=P[128000u*256u+(tile*32u+block)*8u+(token&7u)];
    S[idx>>3]=as_type<bfloat>(ushort(sb));
    B[idx>>3]=as_type<bfloat>(ushort(sb>>16));
}
