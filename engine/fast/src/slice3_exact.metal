// All 32 lanes compute a single output in the MLX QMV arithmetic order.
// Variables: uint row, vocab, lane. The result is BF16 exact_value.
float acc=0;
#pragma clang loop unroll(disable)
for(uint k=16*lane;k<K;k+=512){
    const uint tile=(vocab/8)*(K/128)+k/128;
    const uint col=(k>>5)&3u, r=vocab&7u;
    const uint id=tile*32+((r&4u)<<2)+((r&3u)<<1)+((col&2u)<<2)+(col&1u);
    constexpr uint stride=N*K/32;
    const uint2 h=*(device const uint2*)(P+2*id);
    const uint sb=P[3*stride+16*tile+r*2+(col>>1)];
    const float scale=as_type<float>(sb<<16),bias=as_type<float>(sb&0xffff0000u);
    const uint shift=k&16u;
    const uint3 hi=uint3(h,P[2*stride+id])>>shift;
    const uint lo=P[3*stride+stride/2+id]>>shift;
    float p=0,s=0;
    #pragma clang loop unroll(full)
    for(uint g=0;g<4;g++) {
        float4 v=float4(*(device const vec<T,4>*)(X+row*K+k+4*g));
        s+=v.x+v.y+v.z+v.w;
        float4 w;
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++) {
            const uint a=4*g+j;
            uint q;
            if(a<15) q=(hi[a/5]>>(3*(a%5)))&7u;
            else q=((hi.x>>15)&1u)|((hi.y>>14)&2u)|((hi.z>>13)&4u);
            w[j]=float(2*q+((lo>>a)&1u));
            if((as_type<uint>(v[j])&0x7fffffffu)<((1u+4u*j)<<23))v[j]=copysign(0.f,v[j]);
        }
        p+=v.x*w.x+v.y*w.y+v.z*w.z+v.w*w.w;
    }
    acc+=scale*p+s*bias;
}
const T exact_value=T(simd_sum(acc));
