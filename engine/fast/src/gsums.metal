// One threadgroup per query. Each lane-reduced pair of features covers a Q4 group.
uint row=threadgroup_position_in_grid.x;
uint lane=thread_index_in_simdgroup;
uint sg=simdgroup_index_in_threadgroup;
threadgroup float part[8];
float sum=0;
for(uint group=sg;group<K/64;group+=8){
    float2 x=float2(*(device const vec<T,2>*)(X+row*K+group*64+lane*2));
    sum+=dot(x,x);
    float v=simd_sum(x.x+x.y);
    if(lane==0) XS[row*(K/64)+group]=v;
}
float contrib=simd_sum(sum);
if(!lane)part[sg]=contrib;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(!sg){
    float total=simd_sum(lane<8?part[lane]:0.f);
    if(!lane)XR[row]=sqrt(total*(1.f/K));
}
