"""Change placement of independent SIMD groups without reordering a stripe."""
from ring import one
PRESETS=["4x1x8","4x1x4","2x2x4","4x2x4","4x2x8","8x1x4","1x4x4","2x4x4","8x2x2"]
def variants():
    keys=[]
    for shape in PRESETS:
        r,h,s=map(int,shape.split("x"))
        per_head=32//(r*h)
        for c in sorted({0,2,per_head}):
            for exp in (0,1):
                for unroll in (1,2):
                    if not c and not exp and unroll==1:key=shape
                    else:key=shape+f"_c{c}e{exp}u{unroll}"
                    keys.append(key)
    return keys
def transform(src,width,h,r,sg,config):
    import re
    local=config.startswith("b")
    match=re.fullmatch(r"[bc](0|1|2|4|8|16)e([01])u([124])",config)
    if not match:raise ValueError(config)
    c,e,u=map(int,match.groups())
    if c:
        z=width//r
        per=z*(4//h)
        if per%c:raise ValueError((r,h,width,c))
        a=src.index("const uint group=threadgroup_position_in_grid.y;")
        b=src.index("const uint lane=",a)
        src=src[:a]+f"""
// Contiguous threadgroups feed C sets of queries from the same KV head.
// A stripe still contains exactly i, i+64, i+128,... in that order.
const uint item=threadgroup_position_in_grid.y*{64//sg}u+threadgroup_position_in_grid.x;
const uint pack=item%{c}u+item/{c*64//sg}u*{c}u;
const uint stripe=((item/{c}u)%{64//sg}u)*{sg}u+simdgroup_index_in_threadgroup;
const uint kv=pack/{per}u;
const uint baseRow=pack%{z}u*RP;
const uint baseHead=kv*4u+((pack/{z}u)%{4//h}u)*HP;
"""+src[b:]
    if local:
        # Reuse a stripe within a threadgroup. The bijection in Stripes
        # now acts on individual SIMD groups with band=64, lanes=1.
        assert 1<=c<=sg and sg%c==0
        a=src.index("const uint item=threadgroup_position_in_grid.y")
        b=src.index("const uint kv=pack/",a)
        src=src[:a]+f"""
const uint item=(threadgroup_position_in_grid.y*{64//sg}u+threadgroup_position_in_grid.x)*{sg}u+simdgroup_index_in_threadgroup;
const uint pack=item%{c}u+item/{c*64}u*{c}u;
const uint stripe=(item/{c}u)%64u;
"""+src[b:]
    if u!=1:src=one(src,"#pragma clang loop unroll(disable)\nfor(;i<prefix;i+=64u)","#pragma clang loop unroll_count("+str(u)+")\nfor(;i<prefix;i+=64u)")
    if e:
        old="""const float f=fast::exp(best[j]-high);
            const float e=fast::exp(z-high);"""
        assert src.count(old)==2
        src=src.replace(old,"""const float scale_exp=fast::exp(-abs(best[j]-z));
            const float f=(best[j]>=z)?1.0f:scale_exp;
            const float e=(best[j]>=z)?scale_exp:1.0f;""")
    return src
