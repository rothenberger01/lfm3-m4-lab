// Q4 affine g64, no repacking. SIMDgroup 8x8 accumulates FP32 from exact
// q*scale+b. Near bfloat16 rounding boundaries replay scalar MLX order.
// The replay band is tunable and empirical. It is NOT a proof of equivalence.
// When REPORT, also emit the unrounded MMA values to diagnose misses.
const uint l=thread_index_in_simdgroup;
const uint sg=simdgroup_index_in_threadgroup;
const uint start=threadgroup_position_in_grid.x * BN;
const uint r=((l>>2)&4u)|((l>>1)&3u);
const uint c=((l>>1)&4u)|((l&1u)*2u);
constexpr int NT=BN/8, MT=(M+7)/8;
using Tile=simdgroup_matrix<float,8,8>;
Tile acc[NT][MT];
#pragma clang loop unroll(full)
for(int t=0;t<NT;t++)
    for(int m=0;m<MT;m++)acc[t][m]=make_filled_simdgroup_matrix<float,8,8>(0.f);

#pragma clang loop unroll(disable)
for (uint kk=sg*128;kk<K;kk+=128*SP){
    uint4 ww[NT]; float sc[NT],off[NT];
    #pragma clang loop unroll(full)
    for(int t=0;t<NT;t++){
        uint n=start+8*t+r;
        uint base=n*K+kk+c*16;
        uint4 u=*(device const uint4*)(W+(base>>3));
        ww[t]=uint4((u.x&0xffffu)|(u.z<<16),(u.x>>16)|(u.z&0xffff0000u),
                    (u.y&0xffffu)|(u.w<<16),(u.y>>16)|(u.w&0xffff0000u));
        sc[t]=float(S[base>>6]);
        off[t]=fma(-1024.f,sc[t],float(B[base>>6]));
    }
    #pragma clang loop unroll(full)
    for(int g=0;g<4;g++){
        vec<T,4> xx[MT][2];
        #pragma clang loop unroll(full)
        for(int m=0;m<MT;m++)
            for(int j=0;j<2;j++){
                uint tok=m*8+c+j;
                xx[m][j]=tok<M ? *(device const vec<T,4>*)(X+tok*K+kk+r*16+4*g) : vec<T,4>(0);
            }
        #pragma clang loop unroll(full)
        for(int b=0;b<4;b++){
            Tile xt[MT];
            #pragma clang loop unroll(full)
            for(int m=0;m<MT;m++){
                xt[m].thread_elements()[0]=float(xx[m][0][b]);
                xt[m].thread_elements()[1]=float(xx[m][1][b]);
            }
            #pragma clang loop unroll(full)
            for(int t=0;t<NT;t++){
                uint val=((ww[t][g]>>(4*b))&0x000f000fu)|0x64006400u;
                float2 w=fma(float2(as_type<half2>(val)),float2(sc[t]),float2(off[t]));
                Tile wt;
                wt.thread_elements()[0]=w.x;
                wt.thread_elements()[1]=w.y;
                #pragma clang loop unroll(full)
                for(int m=0;m<MT;m++)
                    simdgroup_multiply_accumulate(acc[t][m],wt,xt[m],acc[t][m]);
            }
        }
    }
}
threadgroup float2 partial[NT*MT][SP][32];
#pragma clang loop unroll(full)
for(int t=0;t<NT;t++)
    for(int m=0;m<MT;m++)partial[t*MT+m][sg][l]=float2(acc[t][m].thread_elements()[0],acc[t][m].thread_elements()[1]);
threadgroup_barrier(mem_flags::mem_threadgroup);
// Spread replay jobs over all SIMD groups. Each lane owns a (row, token).
constexpr uint JOBS=BN*8*MT;
#pragma clang loop unroll(full)
for(uint block=0;block<JOBS;block+=SP*32){
    uint job=block+sg*32+l;
    if(job<JOBS){
        uint t=job/(64*MT), m=(job/64)%MT;
        uint ql=(job/2)%32;
        uint ch=start+t*8+(((ql>>2)&4u)|((ql>>1)&3u));
        uint tok=m*8+(((ql>>1)&4u)|((ql&1u)*2u))+(l&1u);
        float v=0;
        #pragma clang loop unroll(full)
        for(int a=0;a<SP;a++)v+=partial[t*MT+m][a][ql][l&1u];
        if constexpr (REPORT) if(tok<M) RAW[tok*N+ch]=v;
        if constexpr (REPLAY) {
            float mid=as_type<float>((as_type<uint>(v)&0xffff0000u)|0x8000u);
            float sigma=WN[ch]*XR[min(tok,uint(M-1))];
            float tol=float(BAND)*1.0e-6f*(sigma+abs(v));
            float distance=abs(v-mid);
            if ((as_type<uint>(v)&0x007f0000u)==0u) {
                float lower=as_type<float>((as_type<uint>(v)&0xffff0000u)-0x8000u);
                distance=min(distance,abs(v-lower));
            }
            bool need=tok<M && distance<=tol;
            uint flags=simd_sum(need ? (1u<<l) : 0u);
            while(flags!=0u) {
                uint lane=ctz(flags);
                flags&=flags-1;
                uint nr=simd_shuffle(ch,lane);
                uint mr=simd_shuffle(tok,lane);
                float y=0.0f;
                #pragma clang loop unroll(disable)
                for(uint k=16*l;k<K;k+=512) {
                    uint base=nr*K+k;
                    ushort4 u=*(device const ushort4*)(W+base/8);
                    float dotp=0.f, sx=0.f;
                    #pragma clang loop unroll(full)
                    for(int g=0;g<4;g++){
                        float4 x=float4(*(device const vec<T,4>*)(X+mr*K+k+4*g));
                        sx+=x.x+x.y+x.z+x.w;
                        ushort w=u[g];
                        dotp+=x.x*(w&15u)+x.y*((w>>4)&15u)+x.z*((w>>8)&15u)+x.w*(w>>12);
                    }
                    y+=float(S[base/64])*dotp+sx*float(B[base/64]);
                }
                y=simd_sum(y);
                if(l==lane)v=y;
            }
        }
        if(tok<M)Y[tok*N+ch]=T(v);
    }
}
