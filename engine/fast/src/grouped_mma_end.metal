// The common body processes two adjacent physical tiles together. With
// W13 these are the gate and up projections of the same eight channels.
if (!sg) {
    #pragma clang loop unroll(full)
    for (int t=0;t<TM;++t) {
        float2 totals[2];
        #pragma clang loop unroll(full)
        for (int n=0;n<2;++n) {
            float2 pair=float2(acc[n][t].thread_elements()[0],acc[n][t].thread_elements()[1]);
            #pragma clang loop unroll(full)
            for (int j=0;j<3;++j) pair+=partial[j][n][t][l];
            totals[n]=pair;
        }
        #pragma clang loop unroll(full)
        for (int j=0;j<2;++j) {
            const uint row=t*8+fc+j;
            if (row>=m) continue;
            if constexpr (W13) {
                Y[row*7680+first/2+fr]=group_swi(bfloat(totals[0][j]),bfloat(totals[1][j]));
            } else {
                const uint stride=first<2048 ? 2048 : 512;
                const uint base=first<2048 ? 0 : (first<2560 ? 2048 : 2560);
                #pragma clang loop unroll(full)
                for (int n=0;n<2;++n)
                    Y[base*m+row*stride+first-base+8*n+fr]=bfloat(totals[n][j]);
            }
        }
    }
}
