// MLX steel_gemm_splitk_accum sums *in increasing partition order* and
// rounds to BF16 only once. The shape gives [partitions, M, rows].
const uint i=thread_position_in_grid.x;
const uint stride=uint(S_shape[1])*uint(S_shape[2])/4;
const device float4* src=(device const float4*)S;
float4 total(0.0f);
#pragma clang loop unroll(disable)
for (uint part=0;part<uint(S_shape[0]);++part)
    total+=src[part*stride+i];
((device vec<bfloat,4>*)Y)[i]=vec<bfloat,4>(total);
