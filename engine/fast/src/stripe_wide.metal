// M4 exact attention, 8 or 16 groups process all 32 MLX softmax stripes.
// R only changes which set of stripes each thread owns. NEVER change the
// sequence of additions within a stripe or its final simd_sum lane.
constexpr uint R=32/WG;
constexpr uint J=HEADS;
constexpr uint B=BATCH;
const uint hq=(threadgroup_position_in_grid.y%(16/J))*J;
const uint m=threadgroup_position_in_grid.y/(16/J);
const uint hk=hq>>2;
const uint lane=thread_index_in_simdgroup;
const uint sg=simdgroup_index_in_threadgroup;
const uint prefix=CTL[0];
const uint length=prefix+DEPTH;
const uint lo=WINDOW ? uint(max(0,int(length)-256)) : 0u;
const uint query=m*16+hq;
using B4=vec<TYPE,4>;
const device B4* kp=(const device B4*)(Kcache+hk*CAP*128)+lane;
const device B4* vp=(const device B4*)(Vcache+hk*CAP*128)+lane;
const uint next_slot=WINDOW && length>=256 ? (CTL[1]+length-prefix)&255u : 0u;
float4 query_x[J],state[R][J];
float high[R][J],sum[R][J];
#pragma clang loop unroll(full)
for(int j=0;j<J;j++){
    query_x[j]=float4(*(device const B4*)(Q+(query+j)*128+lane*4))*0.08838834764831845f;
    #pragma clang loop unroll(full)
    for(int r=0;r<R;r++){
        state[r][j]=0.f;
        high[r][j]=-3.402823466e38f;
        sum[r][j]=0.f;
    }
}
#pragma clang loop unroll(disable)
for(uint at=lo+sg;at<length;at+=32){
    #pragma clang loop unroll(full)
    for(int r=0;r<R;r++){
        const uint scan=at+r*WG;
        if(scan>=length)continue;
        const uint p=WINDOW ? lo+((scan-lo-next_slot)&255u) : scan;
        const uint src=SOURCE;
        const float4 key=float4(kp[src*32]),value=float4(vp[src*32]);
        #pragma clang loop unroll(full)
        for(int j=0;j<J;j++){
            float s=0.0f;
            #pragma clang loop unroll(full)
            for(int i=0;i<4;i++)s+=query_x[j][i]*key[i];
            s=simd_sum(s);
            const float top=max(high[r][j],s);
            const float alpha=fast::exp(high[r][j]-top);
            const float weight=fast::exp(s-top);
            state[r][j]=state[r][j]*alpha+value*weight;
            sum[r][j]=sum[r][j]*alpha+weight;
            high[r][j]=top;
        }
    }
}
// Diagonal entries can be kept in a register. Their shared memory slot
// stores the log-sum-exp statistics for the whole stripe.
threadgroup float4 shared[B][32][32];
const uint ls=((lane<<1)&31u)^((lane>>4)*5u);
const uint diag=PERM ? (lane^ls) : lane;
#pragma clang loop unroll(full)
for(int first=0;first<J;first+=B){
    if(first)threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for(int r=0;r<R;r++){
        const uint stripe=sg+r*WG;
        const uint ss=((stripe<<1)&31u)^((stripe>>4)*5u);
        const uint addr=PERM ? (lane^ss) : lane;
        #pragma clang loop unroll(full)
        for(int t=0;t<B;t++){
            const uint j=first+t;
            shared[t][stripe][addr]=stripe==lane ?
                float4(high[r][j],sum[r][j],0.f,0.f) : state[r][j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for(int t=0;t<B;t++){
        const uint j=first+t;
        const float2 stat=shared[t][lane][diag].xy;
        const float f=fast::exp(stat.x-simd_max(stat.x));
        const float denom=simd_sum(stat.y*f);
        #pragma clang loop unroll(full)
        for(int r=0;r<R;r++){
            const uint col=sg+r*WG;
            const uint addr=PERM ? (col^ls) : col;
            const float4 other=lane==col ? state[r][j] : shared[t][lane][addr];
            const float4 num=simd_sum(other*f);
            if(!lane){
                WRITE_OUT
            }
        }
    }
}
