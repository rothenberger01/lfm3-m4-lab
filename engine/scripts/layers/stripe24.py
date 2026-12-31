"""Exact K-stripe schedules for 8 x Q4. No zero pruning based on magnitude."""
from transforms import once,between
from machinery import ensure

def right_angle(g,a,p,sb,buf,kind):
    """Compute the outside/inner split once per K16/row, reuse it across N.
    The first token of a pair may need all four K4 products. Its outside pieces
    D0 and D3 share one MMA, leaving two K8 dot products for the other token.
    If both need all four, retain the original dense four-dot fallback.
    """
    tmp=ensure(g,"edges",7680*8)
    a=once(a,"){\nconstexpr int K=",f", device uint* EDGE [[buffer({len(sb)})]]){{\nconstexpr int K=")
    sb.append(tmp)
    p=once(p,"){\nconstexpr int K=",f", device const uint* EDGE [[buffer({len(buf)})]]){{\nconstexpr int K=")
    buf.append(tmp)
    a=once(a,"packed[side]=as_type<uint2>(rotate ? v.yxwz : v);", """
        ushort4 ordered=rotate ? v.yxwz : v;
        uint edge=0;
        if(plan>0 && plan<254u){
            if(fr<4){
                edge=uint(ordered.x);
                ordered.x=0;
            }else{
                edge=uint(ordered.z)<<16;
                ordered.z=0;
            }
        }
        EDGE[(block*4+chunk)*32+l]=edge;
        packed[side]=as_type<uint2>(ordered);""")
    p=between(p,"                Input edges=x[0], mid0=x[0], mid1=x[1];","                #pragma clang loop unroll(full)", """
                Input edges;
                const vec<T,2> ex=as_type<vec<T,2>>(EDGE[(block*4+part)*32+l]);
                edges.thread_elements()[0]=XF(ex.x);
                edges.thread_elements()[1]=XF(ex.y);
""")
    p=p.replace(",mid0,",",x[0],").replace(",mid1,",",x[1],")
    if kind=="hoist":
        fast=p.index("            if (!plan)")
        a0=p.index("                #pragma clang loop unroll(full)",fast)
        a1=p.index("                    p[nt]=",a0)
        b0=p.index("            } else if (TRIPLE",a1)
        b1=p.index("                Input edges;",b0)
        b2=p.index("                #pragma clang loop unroll(full)",b1)
        b3=p.index("                    Mat inner0=",b2)
        b4=p.index("                    simdgroup_multiply_accumulate(outside",b3)
        b5=p.index("                    simdgroup_multiply_accumulate(inner0",b4)
        b6=p.index("                    const float first_dot=",b5)
        b7=p.index("                }\n            } else {",b6)
        dots=p[a0:a1]
        body=p[b2:b3];body=body[body.index("                    Weight boundary;"):]
        end=p[b6:b7].replace("inner0.","dot0.").replace("inner1.","dot1.")
        p=(p[:fast]+"            if (plan<254u) {\n"+dots+
            "                    if (!plan){\n"+p[a1:b0].rsplit("}",1)[0]+
            "} else {\n"+p[b1:b2]+body+p[b4:b5]+end+"                    }\n"+p[b7:])
    return a,p

def early(b,s,k,a,p,style):
    src="sigma_envelope_2048_0"
    a=b.sources[src].replace(src,s).replace("int K=2048;","int K="+str(k)+";")
    p=once(p,"const uint plan=(mask>>(8*part))&255u;","const uint plan=uint((mask&(1u<<part))!=0);")
    p=between(p,"            } else if (TRIPLE","            } else {\n                #pragma clang loop unroll(full)\n                for (int h=0;h<2;++h)", "")
    p=once(p,"                    for (int g=0;g<2;++g) {","""                    for (int g=0;g<2;++g) {
                        const bool dense=(h==0 && (mask&(16u<<part))==0) || !plan;
                        if(dense && g)continue;""")
    p=p.replace("=fr/4==g ?","=(dense || fr/4==g) ?")
    if style=="halves":p=once(p,"if (!plan)","if (false)")
    return a,p
def short(p):
    """Remove the branch for four-dot collisions from the inner blocks
    by computing their K4 contributions with two extra K8 dot products.
    Leave the same four scalar additions."""
    start=p.index("            } else {\n                #pragma clang loop unroll(full)\n                for (int h=0;h<2;++h)")
    end=p.index("            #pragma clang loop unroll(full)\n            for (int nt=0;nt<2;++nt) totals",start)
    return p[:start]+"""
            } else {
                #pragma clang loop unroll(full)
                for (int nt=0;nt<2;++nt) {
                    #pragma clang loop unroll(full)
                    for (int h=0;h<2;++h) {
                        Input lo,hi;
                        #pragma clang loop unroll(full)
                        for(int v=0;v<2;++v){
                            lo.thread_elements()[v]=fr<4 ? x[h].thread_elements()[v] : XF(0);
                            hi.thread_elements()[v]=fr>=4 ? x[h].thread_elements()[v] : XF(0);
                        }
                        Mat a=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        Mat b=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                        simdgroup_multiply_accumulate(a,w[nt][h],lo,a);
                        simdgroup_multiply_accumulate(b,w[nt][h],hi,b);
                        p[nt]+=float2(a.thread_elements()[0],a.thread_elements()[1]);
                        p[nt]+=float2(b.thread_elements()[0],b.thread_elements()[1]);
                    }
                }
            }
"""+p[end:]
