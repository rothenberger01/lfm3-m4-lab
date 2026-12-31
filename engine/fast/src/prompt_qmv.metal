// One exact one-row MLX dot against the same planar table used in prefill.
// The SIMD group owns R output channels, all within one eight-row tile.
// Logical input coordinates: i=16*lane+512*s. Each K64 group contributes
// four pairs for lanes k/16 = 0..3, each member covering two adjacent nibbles.
const uint lane_v=thread_index_in_simdgroup;
const uint real_row=FIRST+last_row;
const uint tile_v=GATED ? (real_row%(N/2))/8*2+(real_row>=N/2) : real_row/8;
float sum_v[R]={};
#pragma clang loop unroll(disable)
for (uint k=16u*lane_v;k<K;k+=512u) {
    const uint block=tile_v*(K/64)+(k>>6);
    const uint ix=block*64+((k>>5)&1u);
    const uint shift=(k&16u)>>1;
    uint4 code[R];
    float scale[R],bias[R];
    #pragma clang loop unroll(full)
    for (int r=0;r<R;r++) {
        const uint fr=(real_row+r)&7u;
        const uint idx=ix+(fr&4u)*8u+(fr&3u)*4u;
        code[r]=uint4(P[idx],P[idx+2],P[idx+16],P[idx+18])>>shift;
        const uint sb=P[N*(K/8)+block*8+fr];
        scale[r]=as_type<float>(sb<<16);
        bias[r]=as_type<float>(sb&0xffff0000u);
    }
    float prod[R]={},sx=0.f;
    #pragma clang loop unroll(full)
    for (int p=0;p<4;p++) {
        const float4 a=float4(*(device const vec<bfloat,4>*)(V+k+4*p));
        sx+=a.x+a.y+a.z+a.w;
        const float4 t=a*float4(1.f,0x1p-4f,0x1p-8f,0x1p-12f);
        #pragma clang loop unroll(full)
        for (int r=0;r<R;r++) {
            const uint2 w=((p&1) ? code[r].zw : code[r].xy)>>(4*(p>>1));
            const uint4 nibble=uint4(w.x,w.x>>16,w.y,w.y>>16)&15u;
            prod[r]+=t.x*float(nibble.x)+t.y*float(nibble.y<<4)
                    +t.z*float(nibble.z<<8)+t.w*float(nibble.w<<12);
        }
    }
    #pragma clang loop unroll(full)
    for (int r=0;r<R;r++) sum_v[r]+=scale[r]*prod[r]+sx*bias[r];
}
#pragma clang loop unroll(full)
for(int r=0;r<R;r++){
    float value=simd_sum(sum_v[r]);
    if(!lane_v)Z[last_row+r]=bfloat(value);
}
