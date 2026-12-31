// One SIMD group prepares an 8x64 panel with lanes (token r, column pair c).
const uint tid=thread_position_in_grid.x,l=tid&31u,block=tid>>5;
const uint r=((l>>2)&4u)|((l>>1)&3u);
const uint c=((l>>1)&4u)|((l&1u)*2u);
float sum=0;
uint4 words[2];
#pragma clang loop unroll(full)
for(int j=0;j<8;j++){
    const float2 x=float2(*(device const vec<T,2>*)(X+r*2048+block*64+j*8+c));
    sum+=x.x+x.y;
    // Raw half 0x000q is q * 2^-24. The factor is restored in X before
    // the matrix instructions. The regular path uses integer values 0..7.
    words[j/4][j%4]=as_type<uint>(vec<T,2>(x*(RAW?0x1p24f:1.f)));
}
sum+=simd_shuffle_xor(sum,1u);
sum+=simd_shuffle_xor(sum,8u);
if(!c)Sums[block*8+r]=sum;
*(device uint4*)(XP+tid*8)=words[0];
*(device uint4*)(XP+tid*8+4)=words[1];
