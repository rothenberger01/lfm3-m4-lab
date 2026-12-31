            // Every stripe starts with the same two MMAs. Repairing a pair
            // reuses both results as D1 and D2 of its first column. At most
            // one of the two columns needs the extra MMA unless plan>=254.
            if constexpr (!PREPARE) {
                if (fr<4) {
                    if (plan) x[0].thread_elements()[0]=XF(0);
                    if (plan>=254u) x[0].thread_elements()[1]=XF(0);
                } else {
                    if (plan) x[1].thread_elements()[0]=XF(0);
                    if (plan>=254u) x[1].thread_elements()[1]=XF(0);
                }
            }
            float2 p[2], d1[2], d2[2];
            #pragma clang loop unroll(full)
            for (int nt=0;nt<2;++nt) {
                Mat a=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                Mat b=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                simdgroup_multiply_accumulate(a,w[nt][0],x[0],a);
                simdgroup_multiply_accumulate(b,w[nt][1],x[1],b);
                d1[nt]=float2(a.thread_elements()[0],a.thread_elements()[1]);
                d2[nt]=float2(b.thread_elements()[0],b.thread_elements()[1]);
                p[nt]=d1[nt]+d2[nt];
            }
            if (plan) {
                using Pair=vec<T,2>;
                const Pair ends=PREPARE ? as_type<Pair>(FRINGE[(block*4+part)*32+l])
                                        : (fr<4 ? v.xy : v.zw);
                Weight boundary[2];
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    #pragma clang loop unroll(full)
                    for (int i=0;i<2;++i)
                        boundary[nt].thread_elements()[i]=fc<4 ? w[nt][0].thread_elements()[i]
                                                               : w[nt][1].thread_elements()[i];
                }
                #pragma clang loop unroll(full)
                for (int token=0;token<2;++token) {
                    if (!token || plan>=254u) {
                        Input edge;
                        edge.thread_elements()[0]=fr<4 ? XF(ends[token]) : XF(0);
                        edge.thread_elements()[1]=fr<4 ? XF(0) : XF(ends[token]);
                        #pragma clang loop unroll(full)
                        for (int nt=0;nt<2;++nt) {
                            Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            simdgroup_multiply_accumulate(dot,boundary[nt],edge,dot);
                            p[nt][token]=((dot.thread_elements()[0]+d1[nt][token])
                                          +d2[nt][token])+dot.thread_elements()[1];
                        }
                    }
                }
                const bool rotate=plan<254u && (plan&(2u<<fc));
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt)
                    p[nt]=rotate ? p[nt].yx : p[nt];
            }
