// Gate slice at M=4..12 and the optional M=2..3 path. Eight lanes
// reduce a row's K64 groups in strides of eight. Each lane sums one
// K8 dot at a time with no intermediate BF16 weight conversion.
const uint l=thread_index_in_simdgroup;
const uint row=thread_position_in_grid.x>>3, t=thread_position_in_grid.y;
const uint channel=FIRST+row, r=channel&7u;
const uint tile=GATED ? (channel%(N/2))/8*2+(channel>=N/2) : channel/8;
const uint k_lane=l&7u;
const uint lane_base=(r&4u)*4u+(r&3u)*2u;
float total=0.0f;
#pragma clang loop unroll(disable)
for (uint b=k_lane;b<K/64;b+=8) {
    const uint block=tile*(K/64)+b;
    const uint sb=P[N*(K/8)+block*8+r];
    const float scale=as_type<float>(sb<<16);
    const float bias=as_type<float>(sb&0xffff0000u);
    const device uint* src=P+block*64+2*lane_base;
    const uint4 low=*(device const uint4*)src;
    const uint4 high=*(device const uint4*)(src+16);
    #pragma clang loop unroll(full)
    for (int h=0;h<8;++h) {
        const uint4 x=*(device const uint4*)(X+t*K+b*64+8*h);
        float sum=0.0f;
        #pragma clang loop unroll(full)
        for (int j=0;j<8;++j) {
            const int shift=16*(j&1)+4*(h&3);
            const uint word=j<4 ? low[(j&2)+h/4] : high[(j&2)+h/4];
            const float q=float((word>>shift)&15u);
            const float w=fma(q,scale,bias);
            const vec<bfloat,4> v=as_type<vec<bfloat,4>>(j<4 ? x.xy : x.zw);
            sum+=float(v[j&3])*w;
        }
        total+=sum;
    }
}
total+=simd_shuffle_down(total,4);
total+=simd_shuffle_down(total,2);
total+=simd_shuffle_down(total,1);
if (!k_lane) Y[t*ROWS+row]=bfloat(total);
