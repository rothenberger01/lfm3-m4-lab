// PATH is M x 7 chronological indices into [history, candidate rows].
// Each output is independent. Avoid cross-thread hazards by recomputing B*X.
const uint channel = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint offset = row * 3 * C + channel;
if (row == 0) {
    #pragma clang loop unroll(full)
    for (int t = 0; t < 6; ++t)
        STATES[t * C + channel] = HIST[t * C + channel];
}
float acc = 0.0f;
#pragma clang loop unroll(full)
for (int j = 0; j < 7; ++j) {
    const uint pos = min(uint(5 + M), PATH[row * 7 + j]);
    T val;
    if (pos < 6)
        val = HIST[pos * C + channel];
    else {
        const uint src = (pos - 6) * 3 * C + channel;
        val = BCX[src] * BCX[src + 2 * C];
    }
    if (j == 6) STATES[(row + 6) * C + channel] = val;
    acc = fma(float(val), float(W[channel * 7 + j]), acc);
}
Y[row * C + channel] = T(acc) * BCX[offset + C];
