constexpr uint WIDTH=PERM==-1 ? 31 : 32;
threadgroup float4 shared[BATCH][WIDTH*32];
threadgroup float2 slots[BATCH][PERM==-1 ? 32 : 1];
const uint ls=((lane<<1)&31u)^((lane>>4)*5u);
const uint ss=((sg<<1)&31u)^((sg>>4)*5u);
const uint wl=PERM==0 ? lane : PERM==1 ? lane^sg : PERM==2 ? lane^ss :
              PERM==3 ? ls^sg : (lane+2u*sg)&31u;
const uint rl=PERM==0 ? sg : PERM==1 ? lane^sg : PERM==2 ? sg^ls :
              PERM==3 ? ss^lane : (sg+2u*lane)&31u;
const uint dl=PERM==0 ? lane : PERM==1 ? 0u : PERM==4 ? (lane*3u)&31u : ls^lane;
const uint wr=sg*32u+wl,rd=lane*32u+rl,meta=lane*32u+dl;
#pragma clang loop unroll(full)
for(int first=0;first<HEADS;first+=BATCH){
    if(first)threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for(int t=0;t<BATCH;t++){
        const uint j=first+t;
        if constexpr(PERM==-1){
            if (lane==0) slots[t][sg]=float2(high[j],sum[j]);
            if (lane!=sg) shared[t][((lane^sg)-1u)*32u+((lane+2u*sg)&31u)]=out[j];
        } else {
            shared[t][wr]=lane==sg ? float4(high[j],sum[j],0.f,0.f) : out[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for(int t=0;t<BATCH;t++){
        const uint j=first+t;
        float2 reduction;
        float4 other=out[j];
        if constexpr(PERM==-1){
            reduction=slots[t][lane];
            if(sg!=lane) other=shared[t][((lane^sg)-1u)*32u+((sg+2u*lane)&31u)];
        } else {
            reduction=shared[t][meta].xy;
            if(sg!=lane) other=shared[t][rd];
        }
        const float factor=fast::exp(reduction.x-simd_max(reduction.x));
        const float denom=simd_sum(reduction.y*factor);
        const float4 numer=simd_sum(other*factor);
        // GATED_OUTPUT
    }
}
