// Transpose a single prefix panel into pairs of consecutive MMA columns.
// Adjacent threads emit one uint4 per lane. Coordinates are independent
// of the output projection; at most TM*8-1 virtual rows are zero-filled.
const uint id=thread_position_in_grid.x;
const uint l=id&31u, part=(id>>5)&1u, b=id>>6;
const uint t=thread_position_in_grid.y;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
const uint m=uint(X_shape[0]);
const uint j=(t*8+fc);
const uint at=j*K+b*64+part*32+fr;
uint4 u;
#pragma clang loop unroll(full)
for(int h=0;h<4;h++){
    const bfloat a=j<m ? X[at+8*h] : bfloat(0);
    const bfloat d=j+1<m ? X[at+8*h+K] : bfloat(0);
    u[h]=as_type<uint>(vec<bfloat,2>(a,d));
}
*(device uint4*)(A+(t*(K/64)*64+id)*4)=u;
