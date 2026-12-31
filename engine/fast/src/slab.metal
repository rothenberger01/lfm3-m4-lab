// Two adjacent original K16 reduction lanes are accumulated per
// SIMDgroup. Retain the scalar binary tree and share one vector load
// across every row panel. Up to four 8-row channel tiles per group.
constexpr int MT=(M+7)/8, NT=BN/8;
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*BN;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Input=simdgroup_matrix<F,8,8>;
using Mat=simdgroup_matrix<float,8,8>;
using QV=vec<uint,NT>;
using B4=vec<T,4>;
float2 totals[NT][MT][2]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/32;block+=16) {
    const uint tile=(first/BN)*(K/32)+block;
    const QV words=*(device const QV*)(P+(tile*32+l)*NT);
    const QV sb=*(device const QV*)(P+N*(K/8)+((tile/2)*8+fr)*NT);
    float2 coeff[NT];
    #pragma clang loop unroll(full)
    for (int nt=0;nt<NT;++nt)
        coeff[nt]=float2(as_type<float>(sb[nt]<<16),as_type<float>(sb[nt]&0xffff0000u));
    uint mask[MT];
    #pragma clang loop unroll(full)
    for (int mt=0;mt<MT;++mt)
        mask[mt]=MASK[mt*(K/64)+(block>>1)]>>(2*(block&1u));
    #pragma clang loop unroll(full)
    for (int part=0;part<2;++part) {
        Input a[NT][2];
        #pragma clang loop unroll(full)
        for (int nt=0;nt<NT;++nt) {
            const uint raw=words[nt]>>(8*part);
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                const uint d=(raw>>(4*h))&0x000f000fu;
                if constexpr (BFCODE) {
                    using B2=vec<bfloat,2>;
                    const B2 v=as_type<B2>(d|0x43004300u)-B2(bfloat(128));
                    a[nt][h].thread_elements()[0]=F(v.x);
                    a[nt][h].thread_elements()[1]=F(v.y);
                } else {
                    const half2 v=as_type<half2>(d|0x64006400u) - 1024.0h;
                    a[nt][h].thread_elements()[0]=F(v.x);
                    a[nt][h].thread_elements()[1]=F(v.y);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int mt=0;mt<MT;++mt) {
            const uint stripe=(mt*(K/32)+block)*2+part;
            const B4 v=*((device const B4*)(XP+(stripe*32+l)*4));
            Input x[2];
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                x[h].thread_elements()[0]=F(v[2*h]);
                x[h].thread_elements()[1]=F(v[2*h+1]);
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
                            Input masked;
                            masked.thread_elements()[0]=fr/4==g ? x[h].thread_elements()[0] : F(0);
                            masked.thread_elements()[1]=fr/4==g ? x[h].thread_elements()[1] : F(0);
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
threadgroup float2 red[NT][MT][32][17];
#pragma clang loop unroll(full)
for (int nt=0;nt<NT;++nt) {
    #pragma clang loop unroll(full)
    for (int mt=0;mt<MT;++mt) {
        red[nt][mt][l][sg]=totals[nt][mt][0]+totals[nt][mt][1];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx=sg*2+(l>>4), column=l&15u;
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
        v+=simd_shuffle_xor(v,8u);
        y[nt]=v;
    }
    if (!column) {
        #pragma clang loop unroll(full)
        for (int j=0;j<2;++j) {
            const uint token=mt*8+(short_panel ? tok/2 : tok+j);
            if (token<M && (!short_panel || j==0)) {
                if constexpr (GATED) {
                    #pragma clang loop unroll(full)
                    for (int pair=0;pair<NT/2;++pair) {
                        const T gate=T(y[2*pair][j]), up=T(y[2*pair+1][j]);
                        const T ex=T(metal::precise::exp(metal::abs(float(gate))));
                        const auto tail=1/(1+ex);
                        const T sig=(gate<0) ? tail : 1-tail;
                        Y[token*(N/2)+first/2+pair*8+r]=(gate*sig)*up;
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<NT;++nt)
                        Y[token*N+first+nt*8+r]=T(y[nt][j]);
                }
            }
        }
    }
}
