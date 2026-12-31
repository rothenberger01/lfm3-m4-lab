"""M4 mixed MMA. Use exact 2^9 rescaling when all activations fit a normal half."""
from fold import fold_pack
from metal_graph import metal


def packed_prep(variant):
    src=metal("fold_ftz")
    # lo/hi are minima/maxima of nonzero raw BF16 exponents, before FTZ.
    # For [2^-23,128), X*512 fits an IEEE normal half and q/512 exactly.
    src=src.replace("const uint mask =","const bool fit=lo>=104u && hi<134u;\nconst uint mask =")
    src=src.replace("(early ? 0u : (flag << 4))","(fit ? 0u : (flag << 4))")
    if variant==1:return src
    expr={2:"(mask & (17u<<part))",3:"(mask & (16u<<part))",4:"(mask&240u)",5:"(mask&240u)"}[variant]
    # The slow path keeps the original BF16 input bit pattern, including
    # the corrections applied for the MLX nibble shifts.
    return src.replace("= as_type<vec<T,4>>(corrected);",f"""= {expr} ?
        as_type<vec<T,4>>(corrected) :
        as_type<vec<T,4>>(half4(float4(as_type<vec<T,4>>(corrected))*512.0f));""")


def prep(variant):
    raw=packed_prep(variant)
    return (raw.replace('(device vec<T,4>*)','(device ushort4*)')
               .replace('as_type<vec<T,4>>(corrected) :','corrected :')
               .replace('= as_type<vec<T,4>>(corrected);','= corrected;')
               .replace('as_type<vec<T,4>>(half4(float4(as_type<vec<T,4>>(corrected))*512.0f))',
                        '(raw & ushort4(0x8000)) | select(ushort4(0),ushort4(((raw & ushort4(0x7fff))-ushort4(103u<<7))<<3),(raw & ushort4(0x7fff)) != ushort4(0))'))

def _body(variant):
    src=metal("fold8").replace("using Input = simdgroup_matrix<F,8,8>;","")
    a=src.index("        Input x[2]")
    b=src.index("        #pragma clang loop unroll(full)\n        for (int nt = 0; nt < 2; ++nt)\n            totals")
    code=src[a:b].replace("        float2 p[2];","")
    def kernel(use_half,condition=None):
        name="half" if use_half else "float"
        t=f"using F={name};using Input=simdgroup_matrix<F,8,8>;\n"+code
        if use_half:
            if variant==1:
                t=t.replace("F(inputs[2*h])","F(float(inputs[2*h])*512.f)").replace("F(inputs[2*h+1])","F(float(inputs[2*h+1])*512.f)")
            else:
                t=t.replace("F(inputs[2*h])","as_type<half>(inputs[2*h])").replace("F(inputs[2*h+1])","as_type<half>(inputs[2*h+1])")
            t=t.replace("0x64006400u) - 1024.0h","0x40004000u) - 2.0h")
        return t if condition is None else t.replace("if (split) {","if constexpr ("+condition+") {")
    if variant<5:
        unsafe="(mask & (17u<<part))" if variant<=2 else "(mask & (16u<<part))" if variant==3 else "(mask&240u)"
        first=kernel(False,"true" if variant!=4 else None)
        second=kernel(True,"false" if variant<=2 else None)
        return src[:a]+"float2 p[2];\nif ("+unsafe+") {\n"+first+"} else {\n"+second+"}\n"+src[b:]
    # One branch per K64 instead of per K16.
    first=src.index("    #pragma clang loop unroll(full)\n    for (int part")
    finish=src.index("\n}\nthreadgroup float2 red",b)
    return (src[:first]+"if (mask&240u){\n"+src[first:a]+"float2 p[2];\n"+kernel(False)+src[b:finish]
            +"\n}else{\n"+src[first:a]+"float2 p[2];\n"+kernel(True)+src[b:finish]+"\n}"+src[finish:])


def body(variant):
    raw=_body(variant-4 if variant>=6 else variant)
    if variant>=6:
        # Experiment: keep the product out of the half-subnormal interval.
        # Compare an integer q against q/512 with the same scaled X.
        raw=raw.replace("0x40004000u) - 2.0h","0x64006400u) - 1024.0h")
        at=raw.index("using F=half;")
        end=raw.index("totals[nt][part] +=",at)
        code=raw[at:end].replace("float2(dot.thread_elements()[0],dot.thread_elements()[1]);",
             "float2(dot.thread_elements()[0],dot.thread_elements()[1])*0.001953125f;")
        raw=raw[:at]+code+raw[end:]
    return (raw.replace('using B4 = vec<T,4>;','using B4 = ushort4;')
            .replace('F(inputs[2*h])','F(as_type<bfloat>(inputs[2*h]))')
            .replace('F(inputs[2*h+1])','F(as_type<bfloat>(inputs[2*h+1]))')
            .replace('float(inputs[2*h])','float(as_type<bfloat>(inputs[2*h]))')
            .replace('float(inputs[2*h+1])','float(as_type<bfloat>(inputs[2*h+1]))'))

def add_half(owner,w,x,y,gated=False,*,variant=1,packed=None):
    g=owner.g
    n,k=w[0].shape[0],w[0].shape[1]*8
    if owner.m!=8 or k not in (2048,7680) or n%16 or not 1<=variant<=9:
        raise ValueError("Expected M8, variant 1..9")
    if not hasattr(owner,"fold_xp"):
        owner.fold_xp=g.bytes(8*7680*2)
        owner.fold_mask=g.bytes(7680//64*4)
    if packed is None:packed=g.copy(fold_pack(*w,gated=gated,planar=True))
    meta=[owner.fold_xp,owner.sums,owner.fold_mask]
    g.add(f"sigma_half_{k}_{variant}","T X,ushort* XP,float* SUMS,uint* MASK",prep(variant-4 if variant>=6 else variant),
          [x,*meta],k//64*32,128,K=k,MODE=1)
    g.add(f"q_half_{n}_{k}_{int(gated)}_{variant}","uint P,ushort XP,float SUMS,uint MASK,T* Y",body(variant),
          [packed,*meta,y],n//16*256,256,K=k,N=n,GATED=gated,PLANAR=True,MODE=1)
