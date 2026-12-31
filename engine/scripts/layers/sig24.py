"""Tightly scoped ways to compute activation risk and pack BF16 words."""
from transforms import once,between
from engine24 import key_of
import re
def sigma(p,style):
    if style in ("vector","vsum","sign","bits"):
        p=between(p,"    #pragma clang loop unroll(full)\n    for (int b=0;b<4;++b)","}\nconst float p01=","""
    const uint4 be=uint4(bits);
    const uint4 ev=be>>7u;
    const uint4 uv=ev+ctz((be&127u)|128u);
    const uint4 ex=select(uint4(255u),ev,be!=uint4(0));
    const uint4 ux=select(uint4(255u),uv,be!=uint4(0));
    lo=min(lo,min(min(ex.x,ex.y),min(ex.z,ex.w)));
    hi=max(hi,max(max(ev.x,ev.y),max(ev.z,ev.w)));
    unit[j]=min(min(ux.x,ux.y),min(ux.z,ux.w));
""")
    if style in ("sign","vsum"):
        p=between(p,"    const float4 p=max(x,0.0f)","    const ushort4 u=","""
    const float4 ax=abs(x);
    const float vabs=(ax.x+ax.y)+(ax.z+ax.w);
    const float vsign=(x.x+x.y)+(x.z+x.w);
    positive[j]=vabs+vsign;
    negative[j]=vabs-vsign;
""")
        p=p.replace("15.0001f","7.5002f")
    if style in ("bits","small"):
        # Cheaper but stricter sufficient bound: all products are multiples
        # of 2^(u-134). The sum of 16 codes is <=16*15*255*2^(hi-134).
        # hi-u<=8 -> 16*15*255*256 < 2^24. Includes each sub-sum.
        for v in ("exact_pair","exact"):
            if "const bool "+v+"="in p:
                p=re.sub("const bool "+v+"=[^;]+;",
                "const bool "+v+"=range && hi<=min(u01,u23)+8u;",p)
    if style=="straight":
        p=once(p,"if (bits[b]) {","{")
        p=once(p,"const uint e=uint(bits[b]>>7);","const uint e=bits[b]?uint(bits[b]>>7):255u;")
        p=once(p,"hi=max(hi,e);","hi=max(hi,uint(bits[b]>>7));")
    return p
def change(g,how):
    for i,(name,w,h,t,b)in enumerate(g.launches):
        if not g.names["0_w0"]<=i<g.names["lm_head"]or not name.startswith("sigma_"):continue
        key=key_of(g.launches[i+1][0])
        spec=how.get(key,how.get("any"))
        if not spec:continue
        new=name+"_stage_"+key+"_"+spec;p=g.sources[name]
        for flag in spec.split("_"):
            if flag.isdigit():
                t=int(flag)
                assert w%t==0 and t%32==0
            else:p=sigma(p,flag)
        p=once(p,"void "+name+"(","void "+new+"(")
        assert g.sources.setdefault(new,p)==p
        g.launches[i]=(new,w,h,t,b)
