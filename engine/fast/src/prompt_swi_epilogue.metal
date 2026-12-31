
// The lane holds both rows of the W2 input pair before any scatter.
#pragma clang loop unroll(full)
for(int t=0;t<TM;t++){
    const uint tile=first/16;
    const uint dest=((panel*TM+t)*120+tile/8)*256+((tile>>2)&1u)*128+l*4+(tile&3u);
    if constexpr(SPLIT) {
        // Store two gate values, then two up values in the partition.
        const uint pos=(part*m+row0+t*8+fc)*15360+tile*8+fr;
        #pragma clang loop unroll(full)
        for(int j=0;j<2;j++){
            if(row0+t*8+fc+j<m){
                *(device float*)(Y+pos+j*15360)=acc[0][t].thread_elements()[j];
                *(device float*)(Y+pos+j*15360+7680)=acc[1][t].thread_elements()[j];
            }
        }
    } else {
        BF2 values;
        #pragma clang loop unroll(full)
        for(int j=0;j<2;j++){
            const bfloat gate=bfloat(acc[0][t].thread_elements()[j]);
            const bfloat up=bfloat(acc[1][t].thread_elements()[j]);
            values[j]=group_swi(gate,up);
        }
        Y[dest]=as_type<uint>(values);
    }
}
