"""Pure permutations of Q4 words. The original P (also used during prefill) is kept intact."""
from setup_model import np
from transforms import once,between

FORM={
    "tile":((0,2,3,4,1,5),"first/16*(K/64)+block"),
    "lane":((0,3,2,4,1,5),"(first/16*8+block%8)*(K/512)+block/8"),
    "wave":((2,0,3,4,1,5),"(block/8*(N/16)+first/16)*8+block%8"),
    "column":((2,3,0,4,1,5),"block*(N/16)+first/16"),
    "adj":((0,2,3,1,4,5),"first/16*(K/64)+block"),
}
def relayout(g,p,buf,n,k,key):
    b=buf[0]
    assert isinstance(b,int)
    idx=("words",key,b)
    perm,expr=FORM[key]
    if idx not in g.aux:
        a=g.view(b,np.uint32)[:n*k//8].reshape(n//16,2,k//512,8,32,2)
        rot=np.ascontiguousarray(a.transpose(perm))
        assert np.array_equal(rot.transpose(np.argsort(perm)),a)
        g.aux[idx]=g.bytes(rot.nbytes,rot)
    arg=len(buf)
    buf.append(g.aux[idx])
    p=once(p,"){\nconstexpr int K=",f", device const uint* A [[buffer({arg})]]){{\nconstexpr int K=")
    if "const uint wtile="in p:
        p=between(p,"    const uint wtile=","*64+2*l);","")
        p=once(p,"*64+2*l);\n    words[1]=*(device const uint2*)(P+(wtile+K/64)*64+2*l);","")
    else:
        p=once(p,"words[nt]=*(device const uint2*)(P+tile*64+2*l);","")
    fast="""const uint4 two=*(device const uint4*)(A+ord*128+l*4);
    words[0]=two.xy; words[1]=two.zw;"""if key!="adj" else """words[0]=*(device const uint2*)(A+ord*128+l*2);
    words[1]=*(device const uint2*)(A+ord*128+64+l*2);"""
    return once(p,"    uint2 words[2];",f"    uint2 words[2];\n    const uint ord={expr};\n    "+fast)
def change_codeblock(g,b,p,buf,n,k,how):
    """Prepare the metadata of tile pairs next to each other for a vector load."""
    import mul16
    from transforms import once,between
    code=buf[5] if len(buf)>5 else None
    index=("metadata",how,buf[0])
    kind="ushort"if how=="codes"else"uint"
    if index not in g.aux:
        if code is not None:
            ci,off=(code if isinstance(code,tuple)else(code,0))
            raw=g.view(ci,np.uint16)[off//2:off//2+n*k//64]
            mode=mul16.Format(14848,False,"_14848_0_1"in p)
            if how=="pairs":raw=mul16.decode(raw,mode)
            if k==7680:raw=raw.reshape(n//16,k//64,8,2).transpose(0,3,1,2)
        else:
            raw=g.view(buf[0],np.uint32)[n*k//8:n*k//8+n*k//64]
            if how=="codes":
                raw,mode=mul16.encode(raw)
                if mode is None or mode.wide or mode.zero:
                    return p
                g.aux[("base",buf[0])]=mode.base
        x=np.ascontiguousarray(raw.reshape(n//16,2,k//64,8).transpose(0,2,3,1))
        g.aux[index]=g.bytes(x.nbytes,x)
    arg=len(buf);buf.append(g.aux[index])
    p=once(p,"){\nconstexpr int K=",f", device const {kind}* U [[buffer({arg})]]){{\nconstexpr int K=")
    main="""const uint wtile=first/8*(K/64)+block;
    words[0]=*(device const uint2*)(P+wtile*64+2*l);
    words[1]=*(device const uint2*)(P+(wtile+K/64)*64+2*l);
    const uint offset=((first/16*(K/64)+block)*8+fr)*2;
"""
    if how=="codes":
        assert "_14848_0_1" not in p
        main+="""const uint2 mc=uint2(*(device const ushort2*)(U+offset));
    const uint2 ms=((mc&0x83ffu)+14848u)<<16;
    const float2 mz=float2(((mc>>10)&15u));
    const float2 sc=as_type<float2>(ms);
    const uint2 mr=as_type<uint2>(-sc*mz);
    const float2 bs=as_type<float2>((mr&0xffff0000u)+((mc&0x4000u)<<2));
"""
    else:
        main+="""const uint2 mc=*(device const uint2*)(U+offset);
    const float2 sc=as_type<float2>(mc<<16),bs=as_type<float2>(mc&0xffff0000u);
"""
    main+=("float2 scale=sc,bias=bs;\n" if "using QF="in p
          else "float2 scale[2]={float2(sc.x),float2(sc.y)},bias[2]={float2(bs.x),float2(bs.y)};\n")
    if not code and how=="codes":main=main.replace("14848u",str(g.aux[("base",buf[0])])+"u")
    return between(p,"    float2 scale","    const uint mask=MASK", "    "+main)
