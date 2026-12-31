"""Optional exact-math candidates for history-only online softmax.
Only candidates shown to preserve BF16 output are allowed in full benchmarks.
Per-lane QK sums and the stripe reduction order are never permuted.
"""
DOT="""
            float z=0.0f;
            #pragma clang loop unroll(full)
            for (int c=0;c<4;++c) z+=q[j][c]*key[c];
            z=simd_sum(z);
"""
COMMON="""
                const float e=fast::exp(z-best[j]);
                weight[j]+=e;
                acc[j]+=e*val;
"""
INCREASE="""
                const float f=fast::exp(best[j]-z);
                weight[j]=weight[j]*f+1.0f;
                acc[j]=acc[j]*f+val;
                best[j]=z;
"""
FULL="""
                const float high=max(best[j],z);
                const float scale_exp=fast::exp(-abs(best[j]-z));
                const float f=(best[j]>=z)?1.0f:scale_exp;
                const float e=(best[j]>=z)?scale_exp:1.0f;
                weight[j]=weight[j]*f+e;
                acc[j]=acc[j]*f+e*val;
                best[j]=high;
"""
SPLIT="""
            if (z<=best[j]) {
"""+COMMON+"""
            } else {
"""+INCREASE+"""
            }
"""
START="""
    #pragma clang loop unroll(full)
    for(int j=0;j<N;j++) {
"""
END="\n    }\n"
def replace(src,method):
    if not method:return src
    # The second // ONLINE_REDUCE site processes only 0-2 selected nodes
    # per lane, often with a different branch per query. Leave it alone.
    i=src.index("for(;i<prefix;i+=64u)")
    i=src.index("#pragma clang loop unroll(full)",i)
    j=src.index("\n}\n// Each stripe",i)
    assert src[i:j].count("simd_sum(")==1
    if method==1:
        text=START+DOT+SPLIT+END
    elif method in (2,3,4):
        dots="\n    float scores[N];bool stable=true;\n"+START+DOT+"""
            scores[j]=z;
            stable=stable && z<=best[j];
        }
"""
        main=START+"        const float z=scores[j];\n"
        if method==2:
            text=dots+"    if(stable){"+main+COMMON+END+"    }else{"+main+FULL+END+"    }"
        else:
            text=dots+main+(SPLIT if method==3 else FULL)+END
    elif method==5:
        # Explicit loads prior to arithmetic in the next iteration. No
        # speculative access past prefix, even when a stripe is empty.
        beg=src.index('uint i=stripe;')
        p=src.index('for(;i<prefix;i+=64u)',beg)
        opening=src[beg+len('uint i=stripe;'):p]
        text="""
uint i=stripe;
if(i<prefix){
    B4 next_key=*(device const B4*)(kp+128u*i);
    B4 next_val=*(device const B4*)(vp+128u*i);
"""+opening+"""
    for(;i<prefix;i+=64u) {
        const float4 key=float4(next_key);
        const float4 val=float4(next_val);
        if(i+64u<prefix){
            next_key=*(device const B4*)(kp+128u*(i+64u));
            next_val=*(device const B4*)(vp+128u*(i+64u));
        }
"""+START+DOT+FULL+END+"    }\n"
        return src[:beg]+text+src[j:]
    elif method in (6,7):
        # Four independent queries evaluated by four component reductions.
        # A vector simd_sum has the same SIMD group as each scalar simd_sum.
        d="""
    float4 scores=0.0f;
    #pragma clang loop unroll(full)
    for(int c=0;c<4;c++){
        scores+=float4(q[0][c],q[1][c],q[2][c],q[3][c])*key[c];
    }
    scores=simd_sum(scores);
"""
        text=d+START+"        const float z=scores[j];\n"+(SPLIT if method==6 else FULL)+END
    elif method in range(8,16):
        # Same stable path as m2. Compare the compiler's treatment of a
        # rounded product followed by an add vs one fused operation.
        common=COMMON
        if method==8:
            term="const float4 rounded=e*val; acc[j]=acc[j]+rounded;"
        if method==9:
            term="acc[j]=fma(acc[j],float4(1.0f),e*val);"
        if method==10:
            term="acc[j]+=fma(float4(e),val,float4(0.0f));"
        if method==11:
            term="acc[j]=fma(float4(e),val,acc[j]);"
        if method==12:
            term="{\n#pragma clang fp contract(off)\nacc[j]+=e*val;\n}"
        if method==13:
            term="acc[j]+=e*val;"
            common=common.replace("z-best[j]","-abs(best[j]-z)")
        if method==14:
            term="acc[j]=fma(float4(1.0f),acc[j],e*val);"
            common=common.replace("z-best[j]","-abs(best[j]-z)")
        if method==15:
            term="acc[j]+=e*val;"
        common=common.replace("acc[j]+=e*val;",term)
        dots="\n    float scores[N];bool stable=true;\n"+START+DOT+"""
            scores[j]=z;
            stable=stable && z<=best[j];
        }
"""
        main=START+"        const float z=scores[j];\n"
        if method==15:
            # Keep the original two-multiply recurrence and original rounding
            # sequence for the accumulator. Drop only the unnecessary new max
            # and the scalar weight rescaling when no score exceeds the max.
            common=COMMON.replace("acc[j]+=e*val;",
                "const float f=(z>best[j])?e:1.0f;acc[j]=acc[j]*f+e*val;")
        text=dots+"    if(stable){"+main+common+END+"    }else{"+main+FULL+END+"    }"
    else:raise ValueError(method)
    return src[:i]+text+src[j:]
