// One SIMD group packs 16 rows x K64, omitting only the bit that is
// covered by the conservative bound. P stays unchanged for exact replay.
const uint tid=thread_position_in_grid.x;
const uint job=tid>>5,l=tid&31u;
const uint4 src=*(device const uint4*)(P+job*128+4*l);
uint3 words=uint3(0u);
#pragma clang loop unroll(full)
for (int j=0;j<16;j++) {
    const uint pair=(src[j/4]>>(4*(j&3)+1))&0x00070007u;
    if(j<15)words[j/5]|=pair<<(3*(j%5));
    else {
        words[0]|=(pair&0x00010001u)<<15;
        words[1]|=(pair&0x00020002u)<<14;
        words[2]|=(pair&0x00040004u)<<13;
    }
}
*(device uint2*)(A+2*tid)=words.xy;
A[2*(N*K/32)+tid]=words.z;
