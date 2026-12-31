// W13 partials have shape [parts,M,2,7680]. The QKV partials are
// [pq,M,2048], [pk,M,512], [pk,M,512] in one contiguous allocation.
// QKV uses a metadata-only shape [pq,pk,M,2048/pk+1024/pq].
const uint i=thread_position_in_grid.x;
const device float4* src=(device const float4*)S;
using BF4=vec<bfloat,4>;
if constexpr (W13) {
    const uint stride=uint(S_shape[1])*(15360/4);
    const uint pos=(i/(7680/4))*(15360/4)+i%(7680/4);
    float4 g=0.0f,u=0.0f;
    #pragma clang loop unroll(disable)
    for (uint j=0;j<uint(S_shape[0]);++j) {
        g+=src[pos+j*stride];
        u+=src[pos+j*stride+7680/4];
    }
    BF4 out;
    #pragma clang loop unroll(full)
    for (int b=0;b<4;++b)
        out[b]=group_swi(bfloat(g[b]),bfloat(u[b]));
    ((device BF4*)Y)[i]=out;
} else {
    const uint pq=uint(S_shape[0]),pk=uint(S_shape[1]),m=uint(S_shape[2]);
    const uint q=m*(2048/4),k=m*(512/4);
    const bool isq=i<q, isv=i>=q+k;
    const uint count=isq ? pq : pk;
    const uint stride=isq ? q : k;
    const uint pos=isq ? i : (i+q*(pq-1)+(isv ? k*(pk-1) : 0));
    float4 total=0.0f;
    #pragma clang loop unroll(disable)
    for (uint j=0;j<count;++j) total+=src[pos+j*stride];
    ((device BF4*)Y)[i]=BF4(total);
}
