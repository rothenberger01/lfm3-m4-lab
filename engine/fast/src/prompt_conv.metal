// Each SIMD lane streams one channel. Reuse the same six preceding
// products for U aligned timesteps, retaining MLX's two BF16 cuts.
const int c = int(thread_position_in_grid.x);
const int first = int(thread_position_in_grid.y) * U;
const int length = BCX_shape[1];
const int step = 2048;
T coeff[7], row[6+U];
#pragma clang loop unroll(full)
for (int j=0;j<7;++j) coeff[j]=W[c*7+j];
#pragma clang loop unroll(full)
for (int j=0;j<6+U;++j) {
    const int t=first+j-6;
    if (t<0) row[j]=HIST[(t+6)*step+c];
    else if (t<length) {
        const int at=t*3*step+c;
        row[j]=BCX[at]*BCX[at+2*step];
    } else row[j]=T(0);
}
#pragma clang loop unroll(full)
for (int i=0;i<U;++i) {
    if (first+i<length) {
        float sum=0.f;
        #pragma clang loop unroll(full)
        for (int k=0;k<7;++k) sum=fma(float(row[i+k]),float(coeff[k]),sum);
        Y[(first+i)*step+c]=T(sum)*BCX[(first+i)*3*step+c+step];
    }
}
// Only the last tile publishes history, in chronological order. A short
// second chunk can retain entries from HIST. There is no in-place update.
if (first+U>=length) {
    #pragma clang loop unroll(full)
    for (int j=0;j<6;++j) LAST[j*step+c]=row[length-first+j];
}
