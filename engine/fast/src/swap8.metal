// Exact qdot16 paths with 2, 3 or 4 matrix operations. PREFIX uses the
// first-eight test. Otherwise pair-swap moves the exceptional token to
// the first column in each pair before multiplication, restoring its slot
// before applying the unpermuted affine metadata and accumulating in K.
const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
const uint first=threadgroup_position_in_grid.x*16;
const uint fr=((l>>2)&4u)|((l>>1)&3u);
const uint fc=((l>>1)&4u)|((l&1u)*2u);
using Mat=simdgroup_matrix<float,8,8>;
using B4=vec<T,4>;
float2 totals[2][4]={};
#pragma clang loop unroll(disable)
for (uint block=sg;block<K/64;block+=8) {
    uint2 words[2];
    float2 coeff[2];
    #pragma clang loop unroll(full)
    for (int nt=0;nt<2;++nt) {
        const uint tile=(first/8+nt)*(K/64)+block;
        words[nt]=*(device const uint2*)(P+tile*64+2*l);
        const uint sb=P[N*(K/8)+tile*8+fr];
        coeff[nt]=float2(as_type<float>(sb<<16),as_type<float>(sb&0xffff0000u));
    }
    const uint mask=MASK[block];
    #pragma clang loop unroll(full)
    for (int part=0;part<4;++part) {
        const uint id=((block*4+part)*32+l)*4;
        const B4 inputs=*((device const B4*)(XP+id));
        const float2 sx=*(device const float2*)(SUMS+(block*4+part)*8+fc);
        Mat x[2],a[2][2];
        #pragma clang loop unroll(full)
        for (int h=0;h<2;++h) {
            x[h].thread_elements()[0]=float(inputs[2*h]);
            x[h].thread_elements()[1]=float(inputs[2*h+1]);
        }
        #pragma clang loop unroll(full)
        for (int nt=0;nt<2;++nt) {
            const uint raw=words[nt][part/2]>>(8*(part&1));
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                const uint d=(raw>>(4*h))&0x000f000fu;
                const half2 q=as_type<half2>(d|0x64006400u)-1024.0h;
                a[nt][h].thread_elements()[0]=float(q.x);
                a[nt][h].thread_elements()[1]=float(q.y);
            }
        }
        const uint plan=(mask>>(8*part))&255u;
        float2 p[2], primary[2][2];
        if (!HOT || plan) {
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {
                    Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(dot,a[nt][h],x[h],dot);
                    primary[nt][h]=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                }
            }
        }
        if (plan) {
            const B4 extra=*((device const B4*)(XR+id));
            Mat aux[2];
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {
                aux[h].thread_elements()[0]=float(extra[2*h]);
                aux[h].thread_elements()[1]=float(extra[2*h+1]);
            }
            if constexpr (PREFIX) {
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    float2 v=primary[nt][0];
                    if (plan==2) {
                        Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(dot,a[nt][0],aux[0],dot);
                        v+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                    }
                    Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(dot,a[nt][1],aux[1],dot);
                    p[nt]=(v+primary[nt][1])+float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    Mat ends;
                    ends.thread_elements()[0]=fc<4 ? a[nt][0].thread_elements()[0] : a[nt][1].thread_elements()[0];
                    ends.thread_elements()[1]=fc<4 ? a[nt][0].thread_elements()[1] : a[nt][1].thread_elements()[1];
                    Mat outer=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(outer,ends,aux[0],outer);
                    const float left=((outer.thread_elements()[0]+primary[nt][0].x)
                                      +primary[nt][1].x)+outer.thread_elements()[1];
                    if (plan==255u) {
                        Mat other=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(other,ends,aux[1],other);
                        const float right=((other.thread_elements()[0]+primary[nt][0].y)
                                           +primary[nt][1].y)+other.thread_elements()[1];
                        p[nt]=float2(left,right);
                    } else {
                        const float right=primary[nt][0].y+primary[nt][1].y;
                        p[nt]=(plan&(2u<<fc)) ? float2(right,left) : float2(left,right);
                    }
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                if constexpr (HOT) {
                    Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(dot,a[nt][0],x[0],dot);
                    simdgroup_multiply_accumulate(dot,a[nt][1],x[1],dot);
                    p[nt]=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                } else p[nt]=primary[nt][0]+primary[nt][1];
            }
        }
        #pragma clang loop unroll(full)
        for (int nt=0;nt<2;++nt)
            totals[nt][part]+=coeff[nt].x*p[nt]+sx*coeff[nt].y;
    }
}
threadgroup float2 red[2][32][9];
#pragma clang loop unroll(full)
for (int nt=0; nt<2; ++nt) {
    const float2 low = totals[nt][0] + totals[nt][1];
    const float2 high = totals[nt][2] + totals[nt][3];
    red[nt][l][sg] = low + high;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint idx = sg*4 + (l >> 3), column = l & 7u;
const uint r = ((idx >> 2) & 4u) | ((idx >> 1) & 3u);
const uint tok = ((idx >> 1) & 4u) | ((idx & 1u)*2u);
float2 y[2];
#pragma clang loop unroll(full)
for (int nt=0; nt<2; ++nt) {
    float2 v = red[nt][idx][column];
    v += simd_shuffle_xor(v,1u);
    v += simd_shuffle_xor(v,2u);
    v += simd_shuffle_xor(v,4u);
    y[nt] = v;
}
if (!column) {
    if constexpr (GATED) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const T gate = T(y[0][j]), up = T(y[1][j]);
            const T ex = T(metal::precise::exp(metal::abs(float(gate))));
            const auto tail = 1 / (1 + ex);
            const T sig = (gate < 0) ? tail : 1 - tail;
            Y[(tok+j)*(N/2) + first/2 + r] = (gate * sig) * up;
        }
    } else {
        #pragma clang loop unroll(full)
        for (int nt = 0; nt < 2; ++nt) {
            Y[tok*N + first + nt*8 + r] = T(y[nt].x);
            Y[(tok+1)*N + first + nt*8 + r] = T(y[nt].y);
        }
    }
}
