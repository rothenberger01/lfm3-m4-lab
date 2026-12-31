"""Independent, optional microexperiments applied AFTER the locked plan.
Each mode reuses its eligibility mask, precision, rounding threshold, K chunks,
and order of scalar sum operations. The original candidate is the control.
"""
import numpy as np,re
from transforms import once,between
from machinery import ensure
from packet24 import extend

TAGS={"lookup","saved","qx","sx","splitx","branch","direct","maskor","shrink"}
def table():
    s=np.arange(65536,dtype=np.uint32)
    exp=(s&0x83ff)+14848
    z=((s>>10)&15).astype(np.float32)
    bias=-(exp<<16).view(np.float32)*z
    return (exp|((bias.view(np.uint32)&0xffff0000)+((s&0x4000)<<2))).astype(np.uint32)
def cache(g,name,buf,p,tags):
    assert "S[" not in p and "device const T* S "in p
    if "lookup"in tags:
        key=("lk",)
        if key not in g.aux:
            f=table();g.aux[key]=g.bytes(f.nbytes,f)
        buf[2]=g.aux[key]
        if "const uint scale_word=" in p:
            p=re.sub(r"        const uint scale_word=.*?\n        (sb(?:\.[xy])?)=scale_word\|[^\n]+",
                    r"        \1=((device const uint*)S)[idcode];",p,flags=re.DOTALL)
            assert "const uint scale_word="not in p
    else:
        key=("md",buf[1])
        if key not in g.aux:
            size=15360*2048
            v=g.view(buf[1],np.uint16)
            assert len(v)==size//4+size//64
            c=np.ascontiguousarray(table()[v[size//4:]])
            g.aux[key]=g.bytes(c.nbytes,c)
        buf[2]=g.aux[key]
        if "const uint scale_word="in p:
            p=re.sub(r"        const uint idcode=uint\(\*\(\(device const ushort\*\)\(W\+N\*\(K/8\)\)\+([^\n]+?)\)\);\n        const uint scale_word=.*?\n        (sb(?:\.[xy])?)=scale_word\|[^\n]+",
                       r"        \2=((device const uint*)S)[\1];",p,flags=re.DOTALL)
            assert "const uint scale_word="not in p
    return p

def fast_dot(p):
    # In a planar tile the 4 lanes contain nibbles (0,8) (1,9),
    # (2,10) (3,11), ... . No conversion back to 16 consecutive codes.
    # All multiplications of one BF16 by a nibble are exact FP32. Preserve
    # the parenthesization of the four per-group additions from guarded.
    assert "const uint4 raw="in p
    p=between(p,"                    const uint4 a=(raw&15u)","                    uint sb","")
    left="                        ushort w=u[g];";end="                    }\n                    y+="
    return between(p,left,end,r"""                        uint a=raw[(g&1u)*2u]>>(4u*(g>>1));
                        uint b=raw[(g&1u)*2u+1u]>>(4u*(g>>1));
                        dotp+=x.x*(a&15u)+x.y*((a>>16)&15u)+x.z*(b&15u)+x.w*((b>>16)&15u);
""")

SX=r"""
for(uint j=sg*32+l;j<K/16;j+=256){
    float h=0.f;
    #pragma clang loop unroll(full)
    for(uint b=0;b<4;b++){
        float4 a=float4(*(device const vec<T,4>*)(X+row*K+16*j+4*b));
        h+=a.x+a.y+a.z+a.w;
    }
    SX24[row*(K/16)+j]=h;
}
"""
def partials(g,m):
    # The RMS kernel and new scalar sums load the same X. No extra commands.
    slot=ensure(g,"sum16",m*(7680//16)*4)
    changed=set()
    for i,(name,w,h,t,buf)in enumerate(g.launches):
        sigma=name.startswith("sigma_")
        if not (name.startswith("q_")or sigma):continue
        if name not in changed:
            p=g.sources[name];changed.add(name)
            if sigma:
                assert "uint sg=simdgroup_index_in_threadgroup;"in p and t==256
                p=once(p,"){\nuint row=",", device float* SX24 [[buffer(2)]]){\nuint row=")if "){\nuint row="in p else p.replace("){\n",", device float* SX24 [[buffer(2)]]){\n",1)
                p=once(p,"float s=0;",SX+"float s=0;")
            else:
                p=extend(p,"float","SX24",len(buf))
                p=once(p,"float dotp=0.f, sx=0.f;","float dotp=0.f, sx=SX24[(mr*K+k)/16];")
                p=once(p,"sx+=x.x+x.y+x.z+x.w;","")
            g.sources[name]=p
        g.launches[i]=(name,w,h,t,[*buf,slot])

def rewrite(g,m,opts):
    tags=set(opts)&TAGS
    if not tags:return
    if "sx" in tags:partials(g,m)
    changed=set()
    for i,(name,w,h,t,buf)in enumerate(g.launches):
        if not name.startswith("q_"):continue
        p=g.sources[name]
        if name=="q_15360_2048" and tags&{"lookup","saved"}:
            p=cache(g,name,buf,p,tags)
        if name in changed:continue
        changed.add(name)
        if "qx" in tags and "128000"not in name:p=fast_dot(p)
        if "maskor" in tags:p=once(p,"uint flags=simd_sum(need ?","uint flags=simd_or(need ?")
        if "branch"in tags:
            p=once(p,"uint flags=simd_sum(need ?","uint flags=simd_any(need) ? simd_sum(need ?")
            p=once(p,"(1u<<l) : 0u);","(1u<<l) : 0u) : 0u;")
        if "direct" in tags:
            # Convert packed pairs by extracting lower and upper ushort.
            x="half2 w=fma(as_type<half2>(val)-1024.0h,"
            assert x in p
            p=once(p,x,"half2 w=fma(half2(as_type<ushort2>(val)&ushort2(15u)),")
        if "shrink"in tags:
            # Keep the fast path straight-line instead of unrolling all four
            # K micro-blocks twice. Matrix order is unchanged.
            p=p.replace("#pragma clang loop unroll(full)\n    for(int g=0;g<4;g++){",
                        "#pragma clang loop unroll(disable)\n    for(int g=0;g<4;g++){")
        if "splitx"in tags:
            p=p.replace("#pragma clang loop unroll(full)\n        for(int b=0;b<4;b++){",
                        "#pragma clang loop unroll_count(2)\n        for(int b=0;b<4;b++){")
        g.sources[name]=p
