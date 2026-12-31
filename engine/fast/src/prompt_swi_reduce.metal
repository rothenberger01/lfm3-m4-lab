// The virtual rows are present only in packed Y. Split-K partials
// stay single precision until MLX's ordinary BF16 projection rounding.
const uint i=thread_position_in_grid.x;
const uint l=(i>>2)&31u, h=(i&3u)+((i>>5)&4u);
const uint col=((i>>8)%120)*64u+h*8u+((l>>2)&4u)+((l>>1)&3u);
const uint row=(i/(120*256))*8u+((l>>1)&4u)+((l&1u)*2u);
const uint m=uint(S_shape[1]);
const uint stride=m*15360;
using BF2=vec<bfloat,2>;
BF2 out(0);
#pragma clang loop unroll(full)
for(int j=0;j<2;j++){
    if(row+j<m){
        const uint at=(row+j)*15360+col;
        bfloat gate=bfloat((0.f+S[at])+S[at+stride]);
        bfloat up=bfloat((0.f+S[at+7680])+S[at+7680+stride]);
        out[j]=group_swi(gate,up);
    }
}
Y[i]=as_type<uint>(out);
