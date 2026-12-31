// Re-fit DFlash2 only. One SIMD group per 32 coefficients.
// Search both orientations of [-8,7] with several clipping levels and a
// closed-form weighted least-squares scale. Keep the original if superior.
const uint t=thread_position_in_grid.x,l=thread_index_in_simdgroup,g=t>>5;
const float w=float(W[t]);
const float a=ACT?float(Activity[t%K]):1.0f;
float maxp=simd_max(max(w,0.0f)),maxn=simd_max(max(-w,0.0f));
float best_scale=float(D[g]);
int best_code=int((P[t>>3]>>((l&7)*4))&15u)-8;
float r=w-float(half(best_code)*D[g]);
float best=simd_sum(a*r*r);
float init=best;
if(maxp+maxn>0.0f) {
    #pragma clang loop unroll(disable)
    for (int v=0;v<2*SCANS;v++) {
        const float dir=(v&1)?-1.0f:1.0f;
        const float clip=1.10f-0.45f*float(v>>1)/float(SCANS-1);
        float s=dir*max(maxn/(dir>0.0f?8.0f:7.0f),maxp/(dir>0.0f?7.0f:8.0f))*clip;
        #pragma clang loop unroll(full)
        for(int i=0;i<ITERS;i++){
            float q=clamp(rint(w/s),-8.0f,7.0f);
            float num=simd_sum(a*q*w);
            float den=simd_sum(a*q*q);
            if (den>0.f) s=num/den;
        }
        half delta=half(s);
        if (delta!=0.h){
            float code=clamp(rint(w/float(delta)),-8.0f,7.0f);
            float gap=w-float(half(code)*delta);
            float error=simd_sum(a*gap*gap);
            if (error<best){
                best=error;
                best_scale=float(delta);
                best_code=int(code);
            }
        }
    }
}
uint word=uint(best_code+8)<<((l&7u)*4u);
word|=simd_shuffle_xor(word,1u);
word|=simd_shuffle_xor(word,2u);
word|=simd_shuffle_xor(word,4u);
if(!(l&7u))Q[t>>3]=word;
if(!l){
    S[g]=half(best_scale);
    if constexpr (REPORT) {
        Cost[2*g]=init;
        Cost[2*g+1]=best;
    }
}
