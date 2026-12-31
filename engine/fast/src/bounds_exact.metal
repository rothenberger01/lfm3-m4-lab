// MLX QMV order on the original head shared with the token lookup.
// Inputs: uint row, vocab, lane. Output: T exact_value.
float acc=0;
const uint base=(vocab/16)*32u;
const uint loc=((vocab&4u)<<1)|((vocab&2u)>>1);
const uint offset=4u*loc+2u*((vocab>>3)&1u);
#pragma clang loop unroll(disable)
for(uint k=16*lane;k<K;k+=512){
    const uint block=k/64;
    const uint sb=P[N*(K/8)+((vocab/8)*32+block)*8+(vocab&7u)];
    const float scale=as_type<float>(sb<<16),bias=as_type<float>(sb&0xffff0000u);
    const uint pos=(base+block)*128+offset+((k>>5)&1u);
    const uint shift=(vocab&1u)*16u+((k>>3)&3u)*4u;
    uint4 a=uint4(P[pos],P[pos+8],P[pos+16],P[pos+24])>>shift;
    uint4 b=uint4(P[pos+64],P[pos+72],P[pos+80],P[pos+88])>>shift;
    float p=0,s=0;
    #pragma clang loop unroll(full)
    for (int g=0;g<4;g++) {
        float4 v=float4(*(device const vec<T,4>*)(X+row*K+k+4*g));
        s+=v.x+v.y+v.z+v.w;
        const float4 w=float4((((g&1)?b:a)>>(4*(g/2)))&15u);
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            if((as_type<uint>(v[j])&0x7fffffffu)<((1u+4u*j)<<23))v[j]=copysign(0.f,v[j]);
        }
        p+=v.x*w.x+v.y*w.y+v.z*w.z+v.w*w.w;
    }
    acc+=scale*p+s*bias;
}
const T exact_value=T(simd_sum(acc));
