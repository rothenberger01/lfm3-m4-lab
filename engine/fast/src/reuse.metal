// Use earlier material in this same request to bias the proposal lattice.
// History contains the prompt, the first token, and only committed successors.
// Match a suffix up to 32 tokens, favor the most recent equally long example.
const uint t=thread_index_in_threadgroup, l=thread_index_in_simdgroup;
const uint sg=simdgroup_index_in_threadgroup;
const uint end=CTL[0], root=CTL[3];
uint best=0;
for (uint i=t; i<end; i+=256) {
    if(History[i]!=root)continue;
    uint len=1;
    uint cap=min(i+1,32u);
    while (len<cap && History[i-len]==History[end-len])len++;
    if(len>=MINLEN)best=max(best,(len<<12)|i);
}
threadgroup uint group[8];
best=simd_max(best);
if(!l)group[sg]=best;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(!sg) {
    uint v=simd_max(l<8?group[l]:0u);
    if(l<N){
        uint at=v&4095u;
        uint len=v>>12;
        // Do not continue beyond the observed source. No future or stale
        // request IDs are read.
        uint next=at+1+l;
        uint id=(len && next<=end)?History[next]:0xffffffffu;
        float confidence=min(1.f,float(len)/6.f);
        float tail=1.f/(1.f+0.12f*float(l));
        Hint[l]=uint2(id,as_type<uint>(Boost[0]*confidence*tail));
    }
}
