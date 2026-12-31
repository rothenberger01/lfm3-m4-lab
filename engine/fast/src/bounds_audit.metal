// The independent x2 kernel evaluated *every* coefficient. Check the
// conservative bound on every token and bit equality on every survivor.
const uint i=thread_position_in_grid.x,l=thread_index_in_simdgroup;
const uint row=i/N;
const float lo=LOW[row];
const float u=COARSE[i]+WN[i%N]*RX[row]+0.00001f;
const float hi=float(T(u));
const float y=float(GOLD[i]);
const bool safe=isfinite(lo)&&lo>8.f&&isfinite(u);
const bool active=!safe || hi>=lo;
const uint4 err=uint4(safe && hi<y, active && as_type<ushort>(GOLD[i])!=as_type<ushort>(CAND[i]),
                     !active && y>=lo, !active && float(CAND[i])!=-65536.f);
uint kept=simd_sum(uint(active));
const uint4 faults=simd_sum(err);
device atomic_uint* d=(device atomic_uint*)COUNTERS;
if(!l) {
    atomic_fetch_add_explicit(&d[0],1u,memory_order_relaxed);
    if(kept)atomic_fetch_add_explicit(&d[1],kept,memory_order_relaxed);
    #pragma clang loop unroll(full)
    for(int j=0;j<4;++j)if(faults[j])atomic_fetch_add_explicit(&d[j+2],faults[j],memory_order_relaxed);
}
