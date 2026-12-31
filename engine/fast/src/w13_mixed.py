"""Fuse the precision certificate and the range check for raw Q4 on M4.

The low and high nibbles can be read directly as half subnormal bit
patterns.  In that case a *certified* stripe is pre-scaled by 2**24 and
2**20.  An uncertified stripe is *always* stored in ordinary BF16 with
the MLX FTZ correction, so the fallback needs no second runtime check.
No change to the packed matrix, the compact metadata order or the graph.
"""
def replace(src,a,b):
    if src.count(a)!=1:
        raise ValueError(f"Unexpected kernel source near {a!r}")
    return src.replace(a,b)


def shape(v):
    if not 1<=v<=8:
        raise ValueError(v)
    # 0=ordinary half, 1=raw half, 2=normalized half q/128.
    return (0,1,2,1)[(v-1)%4], v in (4,8), v>=5


def precompute(src,v):
    code,_,running=shape(v)
    if running:
        src=replace(src,"const bool exact_pair=range && prefix && suffix;",
                """const float bound=as_type<float>(min(min(u01,u23)+17u,254u)<<23);
const bool exact_pair=range && max(p01+p23,n01+n23)*15.0001f<=bound;""")
    if code:
        if code==1:
            src=replace(src,"hi<=232u","hi<=230u")
        boost="ushort4(24,24,20,20)" if code==1 else "ushort4(7)"
        src=replace(src,"packed[side]=as_type<uint2>(v);",f"""
            const bool clean=(mask&(1u<<(2*pair+side)))==0u;
            const ushort4 delta={boost}<<7;
            const ushort4 lifted=select(v,v+delta,(v&ushort4(0x7fff))!=ushort4(0));
            packed[side]=as_type<uint2>(clean ? lifted : v);""")
    return src


def projection(src,v):
    code,fp32,running=shape(v)
    qf,xf=("float","float") if fp32 else ("half","T")
    src=replace(src,"using Mat=simdgroup_matrix<float,8,8>;",f"""
using Mat=simdgroup_matrix<float,8,8>;
using Weight=simdgroup_matrix<{qf},8,8>;
using Input=simdgroup_matrix<{xf},8,8>;""")
    begin=src.index("            Mat x[2],w[2][2];")
    done=src.index("            #pragma clang loop unroll(full)\n            for (int nt=0;nt<2;++nt)\n                totals[nt][part]",begin)
    ordinary="as_type<half2>(((raw>>(4*h))&0x000f000fu)|0x64006400u)-1024.0h"
    decode=(ordinary,
            "as_type<half2>(raw&(0x000f000fu<<(4*h)))",
            """h ? as_type<half2>((raw&0x00f000f0u)|0x38003800u)-0.5h
                                 : as_type<half2>((raw&0x000f000fu)|0x48004800u)-8.0h""")[code]
    # Interleave the two independent input halves for a single N8 tile,
    # allowing the second tile to reuse the same coefficient registers.
    core=f"""
            Input x[2];
            #pragma clang loop unroll(full)
            for (int h=0;h<2;++h) {{
                x[h].thread_elements()[0]={xf}(v[2*h]);
                x[h].thread_elements()[1]={xf}(v[2*h+1]);
            }}
            float2 p[2]={{}};
            if ((mask&(1u<<part))==0u) {{
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {{
                    const uint raw=words[nt][pair]>>(8*side);
                    Weight w[2];
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {{
                        const half2 q={decode};
                        w[h].thread_elements()[0]={qf}(q.x);
                        w[h].thread_elements()[1]={qf}(q.y);
                    }}
                    Mat a=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(a,w[0],x[0],a);
"""
    if running:
        core+="""
                    simdgroup_multiply_accumulate(a,w[1],x[1],a);
                    p[nt]=float2(a.thread_elements()[0],a.thread_elements()[1]);
"""
    else:
        core+="""
                    Mat b=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                    simdgroup_multiply_accumulate(b,w[1],x[1],b);
                    p[nt]=float2(a.thread_elements()[0],a.thread_elements()[1])
                         +float2(b.thread_elements()[0],b.thread_elements()[1]);
"""
    core+=f"""
                }}
            }} else {{
                #pragma clang loop unroll(full)
                for (int h=0;h<2;++h) {{
                    Weight w[2];
                    #pragma clang loop unroll(full)
                    for (int nt=0;nt<2;++nt) {{
                        const uint raw=words[nt][pair]>>(8*side);
                        const half2 q={ordinary};
                        w[nt].thread_elements()[0]={qf}(q.x);
                        w[nt].thread_elements()[1]={qf}(q.y);
                    }}
                    #pragma clang loop unroll(full)
                    for (int t=0;t<2;++t) {{
                        Input split;
                        split.thread_elements()[0]=fr/4==t ? x[h].thread_elements()[0] : {xf}(0);
                        split.thread_elements()[1]=fr/4==t ? x[h].thread_elements()[1] : {xf}(0);
                        #pragma clang loop unroll(full)
                        for (int nt=0;nt<2;++nt) {{
                            Mat dot=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                            simdgroup_multiply_accumulate(dot,w[nt],split,dot);
                            p[nt]+=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
                        }}
                    }}
                }}
            }}
"""
    return src[:begin]+core+src[done:]
