// One FP32 sum per 16 BF16 inputs. Matches the four groups used by QMV.
const uint index = thread_position_in_grid.x;
const device vec<T,4>* in4 = (const device vec<T,4>*) X + index*4;
float s = 0.0f;
#pragma clang loop unroll(full)
for (int j=0; j<4; ++j) {
    const float4 v = float4(in4[j]);
    s += v.x + v.y + v.z + v.w;
}
TOTALS[index] = s;
