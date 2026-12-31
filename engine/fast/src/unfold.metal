// Exact inverse of fold_pack(..., planar=True). Each thread restores a
// 64-weight row segment including the two original 16-bit coefficient words.
// The Q,K,V,gate and gate/up matrices are materialized one slice at a time.
const uint idx=thread_position_in_grid.x;
if(idx>=ROWS*(K/64))return;
const uint row=idx/(K/64)+FIRST;
const uint r=row&7u;
const uint tile=GATED ? ((row%(N/2))>>3)*2+(row>=N/2) : row/8;
const uint block=tile*(K/64)+idx%(K/64);
const uint base=block*64+2*((r&4u)*4+(r&3u)*2);
const uint4 lo=*(device const uint4*)(P+base);
const uint4 hi=*(device const uint4*)(P+base+16);
const uint4 shifts=uint4(0,4,8,12);
#pragma clang loop unroll(full)
for(uint t=0;t<2;t++){
    uint4 o=0;
    #pragma clang loop unroll(full)
    for(uint c=0;c<4;c++){
        const uint a=c<2 ? lo[(c&1u)*2+t] : hi[(c&1u)*2+t];
        const uint4 b=uint4(a)>>shifts;
        o|=((b&15u)|((b>>12)&240u))<<(c*8);
    }
    *(device uint4*)(W+idx*8+t*4)=o;
}
const uint sb=P[N*(K/8)+block*8+r];
S[idx]=as_type<bfloat>(ushort(sb));
B[idx]=as_type<bfloat>(ushort(sb>>16));
