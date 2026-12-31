// Share every load of Q4 blocks across one or two eight-row panels.
// A final panel of <=4 positions can use even and odd output columns
// as separate K4 partial sums, preserving scalar order with only two MMA.
constexpr int MT=(M+7)/8, NT=BN/8;
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*BN;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using B4=vec<T,4>;
float2 totals[NT][MT][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    uint2 words[NT];
    float2 coeff[NT];
    #pragma clang loop unroll(full)
    for (int nt=0;nt<NT;++nt) {
        const uint tile=(first/8+nt)*(K/64)+block;
        words[nt]=*(device const uint2*)(P+tile*64+2*l);
        const uint sb=P[N*(K/8)+tile*8+fr];
        coeff[nt]=float2(as_type<float>(sb<<16),as_type<float>(sb&0xffff0000u));
    }
    uint mask[MT];
    #pragma clang loop unroll(full)
    for (int mt=0;mt<MT;++mt) mask[mt]=MASK[mt*(K/64)+block];
    #pragma clang loop unroll(full)
    for (int part=0;part<4;++part) {
        Mat a[NT][2];
        #pragma clang loop unroll(full)
        for (int nt=0;nt<NT;++nt) {
            const uint raw=words[nt][part/2]>>(8*(part&1));
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                const uint d=(raw>>(4*h))&0x000f000fu;
                const half2 v=as_type<half2>(d|0x64006400u) - 1024.0h;
                a[nt][h].thread_elements()[0]=float(v.x);
                a[nt][h].thread_elements()[1]=float(v.y);
            }
        }
        #pragma clang loop unroll(full)
        for (int mt=0;mt<MT;++mt) {
            const uint stripe=(mt*(K/64)+block)*4+part;
            const B4 v=*((device const B4*)(XP+(stripe*32+l)*4));
            Mat x[2];
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                x[h].thread_elements()[0]=float(v[2*h]);
                x[h].thread_elements()[1]=float(v[2*h+1]);
            }
            if (PAIR && mt==MT-1) {
                const float sx=SUMS[stripe*8+fc/2];
                #pragma clang loop unroll(full)
                for (int nt=0;nt<NT;++nt) {
                    Mat left=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    Mat right=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(left,a[nt][0],x[0],left);
                    simdgroup_multiply_accumulate(right,a[nt][1],x[1],right);
                    const float p=left.thread_elements()[0] + left.thread_elements()[1]
                                 +right.thread_elements()[0] + right.thread_elements()[1];
                    totals[nt][mt][part].x+=coeff[nt].x*p+sx*coeff[nt].y;
                }
            } else {
                const float2 sx=*(device const float2*)(SUMS+stripe*8+fc);
                float2 p[NT]={};
                if (mask[mt] & (1u<<part)) {
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        #pragma clang loop unroll(full)
                        for (int g=0;g<2;++g) {
                            Mat masked;
                            masked.thread_elements()[0]=fr/4==g ? x[h].thread_elements()[0] : 0.0f;
                            masked.thread_elements()[1]=fr/4==g ? x[h].thread_elements()[1] : 0.0f;
                            #pragma clang loop unroll(full)
                            for (int nt=0;nt<NT;++nt) {
                                Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                                simdgroup_multiply_accumulate(dot,a[nt][h],masked,dot);
                                p[nt]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                            }
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<NT;++nt) {
                        Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(dot,a[nt][0],x[0],dot);
                        simdgroup_multiply_accumulate(dot,a[nt][1],x[1],dot);
                        p[nt]=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                    }
                }
                #pragma clang loop unroll(full)
                for (int nt=0;nt<NT;++nt)
                    totals[nt][mt][part]+=coeff[nt].x*p[nt]+sx*coeff[nt].y;
            }
        }
    }
}
threadgroup float2 red[NT][MT][32][9];
#pragma clang loop unroll(full)
for (int nt=0;nt<NT;++nt) {
    #pragma clang loop unroll(full)
    for (int mt=0;mt<MT;++mt) {
        const float2 low=totals[nt][mt][0]+totals[nt][mt][1];
        const float2 high=totals[nt][mt][2]+totals[nt][mt][3];
        red[nt][mt][l][sg]=low+high;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx=sg*4+(l>>3), column=l&7u;
const uint r=((idx>>2)&4u)|((idx>>1)&3u);
const uint tok=((idx>>1)&4u)|((idx&1u)*2u);
#pragma clang loop unroll(full)
for (int mt=0;mt<MT;++mt) {
    const bool short_panel=PAIR && mt==MT-1;
    float2 y[NT];
    #pragma clang loop unroll(full)
    for (int nt=0;nt<NT;++nt) {
        float2 v=red[nt][mt][idx][column];
        v+=simd_shuffle_xor(v,1u);
        v+=simd_shuffle_xor(v,2u);
        v+=simd_shuffle_xor(v,4u);
        y[nt]=v;
    }
    if (!column) {
        #pragma clang loop unroll(full)
        for (int j=0;j<2;++j) {
            const uint token=mt*8+(short_panel ? tok/2 : tok+j);
            if (token<M && (!short_panel || j==0)) {
                if constexpr (GATED) {
                    const T gate=T(y[0][j]), up=T(y[NT-1][j]);
                    const T ex=T(metal::precise::exp(metal::abs(float(gate))));
                    const auto tail=1/(1+ex);
                    const T sig=(gate<0) ? tail : 1-tail;
                    Y[token*(N/2)+first/2+r]=(gate*sig)*up;
                } else {
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<NT;++nt)
                        Y[token*N+first+nt*8+r]=T(y[nt][j]);
                }
            }
        }
    }
}
