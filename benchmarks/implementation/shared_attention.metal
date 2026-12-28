// For each key/value stream a SIMD group loads one stripe for multiple
// tree queries. Arithmetic order and BF16 partials match attention_long.
// For short inputs the existing single-pass kernel does all the work.
const uint prefix=CTL[0];
if(prefix<THRESH)return;
const uint group=threadgroup_position_in_grid.y;
const uint stripe=thread_position_in_grid.x>>5;
const uint baseRow=(group/(16/HP))*RP;
const uint baseHead=(group%(16/HP))*HP;
const uint kv=baseHead>>2;
const uint lane=thread_index_in_simdgroup;
using B4=vec<T,4>;
const device T* kp=Kcache+kv*(CAP*128)+4*lane;
const device T* vp=Vcache+kv*(CAP*128)+4*lane;
constexpr int N=HP*RP;
float4 q[N],acc[N]={};
float best[N],weight[N]={};
#pragma clang loop unroll(full)
for(int j=0;j<N;j++){
    const uint row=baseRow+j/HP, head=baseHead+j%HP;
    q[j]=float4(*(device const B4*)(Q+(row*16+head)*128+4*lane))*0.08838834764831845f;
    best[j]=-3.402823466e+38f;
}
uint i=stripe;
#pragma clang loop unroll(disable)
for(;i<prefix;i+=64u){
    const float4 key=float4(*(device const B4*)(kp+128u*i));
    const float4 val=float4(*(device const B4*)(vp+128u*i));
    #pragma clang loop unroll(full)
    for(int j=0;j<N;j++){
        // ONLINE_REDUCE
    }
}
// Each stripe contains at most one more element from a tree of 8 nodes.
// The history was common, the branch-specific term must be evaluated separately.
if(i-prefix<8u) {
    #pragma clang loop unroll(full)
    for(int j=0;j<N;j++){
        const uint row=baseRow+j/HP;
        if(i-prefix<clamp(PATH[row*9u],1u,8u)){
            const uint pick=prefix+min(7u,PATH[row*9u+1u+i-prefix]);
            const float4 key=float4(*(device const B4*)(kp+128u*pick));
            const float4 val=float4(*(device const B4*)(vp+128u*pick));
            // ONLINE_REDUCE
        }
    }
}
#pragma clang loop unroll(full)
for (int j=0;j<N;j++) {
    const uint row=baseRow+j/HP,head=baseHead+j%HP;
    const uint dest=(row*16u+head)*64u+stripe;
    *(device B4*)(PART+dest*128u+4*lane)=B4(acc[j]);
    if(lane==0u) *(device float2*)(COLS+dest*2u)=float2(best[j],weight[j]);
}
