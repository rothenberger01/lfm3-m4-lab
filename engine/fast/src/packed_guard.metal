// Prepack 16x128 Q4 tiles. With CENTER enabled the exact dequantization
// identity is (q-8)*s + (bias+8*s). (q-8) is in [-8,7]. The centered
// coefficient of a BF16 scale has at most eleven significant bits. The
// group offsets multiply separately reduced FP32 sums of 64 inputs.
// Replay with the original QMV lane order near ambiguous rounding points.
const uint l=thread_index_in_simdgroup;
const uint sg=simdgroup_index_in_threadgroup;
const uint start=threadgroup_position_in_grid.x * BN;
const uint r=((l>>2)&4u)|((l>>1)&3u);
const uint c=((l>>1)&4u)|((l&1u)*2u);
constexpr int NT=BN/8, MT=(M+7)/8;
using Tile=simdgroup_matrix<float,8,8>;
using HTile=simdgroup_matrix<half,8,8>;
float2 offset[NT][MT]={};
// Power-of-two rescaling preserves BF16 inputs on their way through
// half multipliers. For a row RMS=r and K<=7680, max|x|<=sqrt(K)*r.
// Choose 256<=r*rescale<512 so the maximum stays below 45000.
float2 rescale[MT];
#pragma clang loop unroll(full)
for(int m=0;m<MT;m++) {
    rescale[m]=float2(64.f);
    if constexpr(SCALED) {
        for(int j=0;j<2;j++){
            uint tok=min(uint(M-1),uint(m*8+c+j));
            uint e=as_type<uint>(max(XR[tok],1.e-20f))>>23;
            rescale[m][j]=as_type<float>((262u-e)<<23);
        }
    }
}
constexpr float WFACT=SCALED?1024.f:1.f;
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
        uint base=((n/16)*(K/128)+kk/128)*288;
        ww[t]=*(device const uint4*)(P+base+((n/8)&1)*128+4*l);
        uint2 sb=*(device const uint2*)(P+base+256+2*(n&15u));
        float2 sc2=as_type<float2>(sb<<16u);
        float2 b2=as_type<float2>(sb&0xffff0000u);
        sc[t]=sc2[c>>2];
        off[t]=fma(-1024.f,sc[t],b2[c>>2]);
        if constexpr(CENTER){
            float2 adjust=fma(8.f,sc2,b2);
            #pragma clang loop unroll(full)
            for(int m=0;m<MT;m++)
                for(int j=0;j<2;j++){
                    uint tok=m*8+c+j;
                    if(tok<M) {
                        float2 total=*(device const float2*)(XS+(tok*K+kk)/64);
                        offset[t][m][j]+=dot(adjust,total);
                    }
                }
        }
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
            Tile xt[MT]; HTile xh[MT];
            #pragma clang loop unroll(full)
            for(int m=0;m<MT;m++){
                if constexpr(CENTER){
                    xh[m].thread_elements()[0]=half(float(xx[m][0][b])*rescale[m].x);
                    xh[m].thread_elements()[1]=half(float(xx[m][1][b])*rescale[m].y);
                }
                xt[m].thread_elements()[0]=float(xx[m][0][b]);
                xt[m].thread_elements()[1]=float(xx[m][1][b]);
            }
            #pragma clang loop unroll(full)
            for(int t=0;t<NT;t++){
                uint val=((ww[t][g]>>(4*b))&0x000f000fu)|0x64006400u;
                if constexpr(CENTER){
                    half2 centered=(as_type<half2>(val)-1032.h)*half(sc[t]*WFACT);
                    HTile wt;
                    wt.thread_elements()[0]=centered.x;
                    wt.thread_elements()[1]=centered.y;
                    #pragma clang loop unroll(full)
                    for(int m=0;m<MT;m++)simdgroup_multiply_accumulate(acc[t][m],wt,xh[m],acc[t][m]);
                } else {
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
}
threadgroup float2 partial[NT*MT][SP][32];
#pragma clang loop unroll(full)
for(int t=0;t<NT;t++)
    for(int m=0;m<MT;m++) {
        float2 a=float2(acc[t][m].thread_elements()[0],acc[t][m].thread_elements()[1]);
        if constexpr(CENTER)a=a*(1.f/(WFACT*rescale[m]))+offset[t][m];
        partial[t*MT+m][sg][l]=a;
    }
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
            if constexpr(SCALED) if(sigma==0.f)v=0.f;
            float tol=float(BAND)*1.0e-6f*(sigma+abs(v));
            float distance=abs(v-mid);
            if ((as_type<uint>(v)&0x007f0000u)==0u) {
                float lower=as_type<float>((as_type<uint>(v)&0xffff0000u)-0x8000u);
                distance=min(distance,abs(v-lower));
            }
            bool need=tok<M && (!isfinite(v) || (distance<=tol && sigma>0));
            uint flags=simd_sum(need ? (1u<<l) : 0u);
            while(flags!=0u) {
                uint lane=ctz(flags);
                flags&=flags-1;
                uint nr=simd_shuffle(ch,lane);
                uint mr=simd_shuffle(tok,lane);
                float y=0.0f;
                #pragma clang loop unroll(disable)
                for(uint k=16*l;k<K;k+=512) {
                    uint base=(nr/16*(K/128)+k/128)*288;
                    uint loc=((nr&4u)<<2)|((nr&3u)<<1)|((k&64u)>>3)|((k&32u)>>5);
                    uint4 u=(*(device const uint4*)(P+base+((nr/8)&1)*128+4*loc))>>((k&16u));
                    uint coef=P[base+256+2*(nr&15u)+((k>>6)&1)];
                    float scale=as_type<float>(coef<<16u);
                    float bias=as_type<float>(coef&0xffff0000u);
                    float dotp=0.f, sx=0.f;
                    #pragma clang loop unroll(full)
                    for(int g=0;g<4;g++){
                        float4 x=float4(*(device const vec<T,4>*)(X+mr*K+k+4*g));
                        sx+=x.x+x.y+x.z+x.w;
                        ushort w=u[g];
                        dotp+=x.x*(w&15u)+x.y*((w>>4)&15u)+x.z*((w>>8)&15u)+x.w*(w>>12);
                    }
                    y+=scale*dotp+sx*bias;
                }
                y=simd_sum(y);
                if(l==lane)v=y;
            }
        }
        if(tok<M)Y[tok*N+ch]=T(v);
    }
}
