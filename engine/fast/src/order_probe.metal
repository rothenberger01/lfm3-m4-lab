// Identify FP32 reduction order from BF16 cancellation triples. A test
// contains two opposite large terms and one small term. The output is the
// small term exactly when the opposite terms meet before the small term.
using Mat = simdgroup_matrix<float,8,8>;
using HalfMat = simdgroup_matrix<half,8,8>;
const uint id = thread_position_in_grid.x >> 5;
const uint lane = thread_index_in_simdgroup;
const uint row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
const uint col = ((lane >> 1) & 4u) | ((lane & 1u)*2u);
const device T* a = X + 16*id;
Mat w = make_filled_simdgroup_matrix<float,8,8>(float(ONE[0]));
HalfMat wh = make_filled_simdgroup_matrix<half,8,8>(half(ONE[0]));
Mat seq = make_filled_simdgroup_matrix<float,8,8>(0.0f);
Mat hseq = seq;
Mat independent[2];
Mat swapped = seq;
Mat sectors[4];
#pragma clang loop unroll(full)
for(int i=0; i<2; ++i) {
    Mat b = make_filled_simdgroup_matrix<float,8,8>(float(a[8*i+row]));
    HalfMat bh = make_filled_simdgroup_matrix<half,8,8>(half(a[8*i+row]));
    Mat c;
    c.thread_elements()[0] = float(a[8*i+col]);
    c.thread_elements()[1] = float(a[8*i+col+1]);
    simdgroup_multiply_accumulate(seq,w,b,seq);
    simdgroup_multiply_accumulate(hseq,wh,bh,hseq);
    simdgroup_multiply_accumulate(swapped,c,w,swapped);
    independent[i] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_multiply_accumulate(independent[i],w,b,independent[i]);
}
#pragma clang loop unroll(full)
for(int i=0; i<4; ++i) {
    Mat b = make_filled_simdgroup_matrix<float,8,8>(row<4 ? float(a[4*i+row]) : 0.0f);
    sectors[i] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_multiply_accumulate(sectors[i],w,b,sectors[i]);
}
float ref = 0.0f, separate = 0.0f;
#pragma clang loop unroll(full)
for (int i=0; i<4; ++i) {
    const float4 t = float4(*(device const vec<T,4>*)(a+4*i)) * float4(1.f,0.0625f,0.00390625f,0.000244140625f);
    const uint v = ONE[1];
    ref += t.x * (v & 15u) + t.y * (v & 240u) + t.z * (v & 3840u) + t.w * (v & 61440u);
    separate += sectors[i].thread_elements()[0];
}
if (lane==0) {
    Y[6*id] = ref;
    Y[6*id+1] = seq.thread_elements()[0];
    Y[6*id+2] = independent[0].thread_elements()[0] + independent[1].thread_elements()[0];
    Y[6*id+3] = hseq.thread_elements()[0];
    Y[6*id+4] = swapped.thread_elements()[0];
    Y[6*id+5] = separate;
}
