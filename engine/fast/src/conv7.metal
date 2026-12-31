// LFM3: B * X -> width-7 depthwise causal convolution -> multiply by C.
// One thread per feature. A request has at most 16 candidate rows.
// HIST is chronological with the six oldest inputs first. STATES contains
// HIST followed by all new B*X rows, so promotion is a contiguous slice.
const uint c = thread_position_in_grid.x;
T width[7];
T history[6 + M];
#pragma clang loop unroll(full)
for (int j = 0; j < 7; ++j)
    width[j] = W[c * 7 + j];
#pragma clang loop unroll(full)
for (int j = 0; j < 6; ++j) {
    const T val = HIST[j * C + c];
    history[j] = val;
    STATES[j * C + c] = val;
}
#pragma clang loop unroll(full)
for (int i = 0; i < M; ++i) {
    const uint off = i * (3 * C) + c;
    const T v = BCX[off] * BCX[off + 2 * C];
    STATES[(i + 6) * C + c] = v;
    history[i + 6] = v;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 7; ++j)
        acc = fma(float(history[i + j]), float(width[j]), acc);
    Y[i * C + c] = T(acc) * BCX[off + C];
}
