// Independent QMV for one row against the transposed/tied head. Nibble
// (lo16,hi16) at a single K position corresponds to two adjacent words
// in vocabulary order. Coalesce reads, keep the MLX reduction order.
const uint lane=thread_index_in_simdgroup;
const uint first=(thread_position_in_grid.x/32)*R;
const uint base=(first/16)*32u;
float2 acc[R/2]={};
#pragma clang loop unroll(disable)
for(uint k=16*lane;k<K;k+=512){
    const uint block=k>>6;
    const uint pos=(base+block)*128+((k>>5)&1u);
    const uint shift=((k>>3)&3u)*4u;
    uint4 a[R/2],b[R/2];
    float2 sc[R/2],bs[R/2];
    #pragma clang loop unroll(full)
    for (int i=0;i<R/2;i++){
        const uint vocab=first+2*i;
        const uint loc=((vocab&4u)<<1)|((vocab&2u)>>1);
        const uint start=pos+4u*loc+2u*((vocab>>3)&1u);
        const uint ix=N*(K/8)+((vocab/8)*32+block)*8+(vocab&7u);
        const uint2 sb=*(device const uint2*)(P+ix);
        sc[i]=as_type<float2>(sb<<16);
        bs[i]=as_type<float2>(sb&0xffff0000u);
        a[i]=uint4(P[start],P[start+8],P[start+16],P[start+24])>>shift;
        b[i]=uint4(P[start+64],P[start+72],P[start+80],P[start+88])>>shift;
    }
    float s=0;
    float2 p[R/2]={};
    #pragma clang loop unroll(full)
    for(int g=0;g<4;g++){
        float4 v=float4(*(device const vec<bfloat,4>*)(X+k+4*g));
        s+=v.x+v.y+v.z+v.w;
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            if((as_type<uint>(v[j])&0x7fffffffu)<((1u+4u*j)<<23))v[j]=copysign(0.f,v[j]);
        }
        #pragma clang loop unroll(full)
        for (int i=0;i<R/2;i++){
            const uint4 raw=(((g&1)?b[i]:a[i])>>(4*(g/2)))&0x000f000fu;
            float2 w0=float2(as_type<ushort2>(raw.x)),w1=float2(as_type<ushort2>(raw.y));
            float2 w2=float2(as_type<ushort2>(raw.z)),w3=float2(as_type<ushort2>(raw.w));
            p[i]+=v.x*w0+v.y*w1+v.z*w2+v.w*w3;
        }
    }
    #pragma clang loop unroll(full)
    for(int i=0;i<R/2;i++)acc[i]+=sc[i]*p[i]+s*bs[i];
}
#pragma clang loop unroll(full)
for(int i=0;i<R/2;i++){
    float2 w=simd_sum(acc[i]);
    if(!lane){
        Z[first+2*i]=bfloat(w.x);
        Z[first+2*i+1]=bfloat(w.y);
    }
}
