"""Software pipelining and alternative exact reductions for Apple's SIMD groups."""
from transforms import once,between
import re

def anticipatory(p,which):
    kernel="for (uint block=sg;block<K/64;block+=8) {"
    leading="#pragma clang loop unroll(disable)\n"
    assert leading+kernel in p
    mid="    const uint mask=MASK[block];"
    i=p.index("    uint2 words[2];")
    j=p.index(mid,i)
    seq=p[i:j]
    assert "A+"not in seq
    where="    const uint wtile=first/8*(K/64)+block;"
    if "const uint wtile=" in seq:
        a=seq.index(where)
        b=seq.index("*64+2*l);",seq.index("words[1]="))+len("*64+2*l);")
        seq=seq[:a]+seq[b:]
    else:
        seq=once(seq,"words[nt]=*(device const uint2*)(P+tile*64+2*l);","")
    seq=once(seq,"    uint2 words[2];","    uint2 words[2]={held0,held1};")
    p=p[:i]+seq+p[j:]
    base="""const uint base=first/8*(K/64)*64+2*l;
uint2 held0=*(device const uint2*)(P+base+sg*64);
uint2 held1=*(device const uint2*)(P+base+(sg+K/64)*64);
"""
    refill="""const uint future=block+8<K/64 ? block+8 : block;
    held0=*(device const uint2*)(P+base+future*64);
    held1=*(device const uint2*)(P+base+(future+K/64)*64);
"""
    if which=="guard":
        refill="""if(block+8<K/64){
    held0=*(device const uint2*)(P+base+(block+8)*64);
    held1=*(device const uint2*)(P+base+(block+8+K/64)*64);
    }
"""
    if which=="resupply":
        refill="""const uint future=block+8<K/64 ? block+8 : block;\n"""
        a=p.index("    for (int pair=0;pair<2;++pair) {")
        c=p.index("        for (int side=0;side<2;++side) {",a)
        b=p.rindex("        #pragma clang loop unroll(full)",a,c)
        p=p[:b]+"""        if(pair==0) held0=*(device const uint2*)(P+base+future*64);
        else held1=*(device const uint2*)(P+base+(future+K/64)*64);
"""+p[b:]
    if which=="all":
        if "const uint loc=LEFT"in p:
            p=once(p,"+loc)*8);","+l)*8);")
        base+="""uint4 heldx0=*(device const uint4*)(XP+((sg*2)*32+l)*8);
uint4 heldx1=*(device const uint4*)(XP+((sg*2+1)*32+l)*8);
uint heldm=MASK[sg];
"""
        p=once(p,"const uint4 data=*(device const uint4*)(XP+((block*2+pair)*32+l)*8);","const uint4 data=pair ? xnext1 : xnext0;")
        refill+="""
    const uint4 xnext0=heldx0,xnext1=heldx1;
    heldx0=*(device const uint4*)(XP+((future*2)*32+l)*8);
    heldx1=*(device const uint4*)(XP+((future*2+1)*32+l)*8);
    const uint mask=heldm;
    heldm=MASK[future];
"""
        p=once(p,mid,"    "+refill)
    else:p=once(p,mid,"    "+refill+mid)
    return once(p,leading+kernel,base+leading+kernel)

def sharded(p,n,tile,t,where):
    """Use a different number of SIMD groups without changing any FP32 sum."""
    from w13_grove import SCHEDULE,shader
    groups,tiles,unroll=SCHEDULE[int(where[1:])]
    if n%(16*tiles):tiles=1
    return shader(p,groups,tiles,unroll),n//16*groups*32,groups*tiles*32

def narrow(p,n):
    """One N8 tile per TG. Keep identical K64 stripes and weight layout."""
    assert "GATED=false" in p
    p=once(p,"const uint first=threadgroup_position_in_grid.x*16;","const uint first=threadgroup_position_in_grid.x*8;")
    if "words[1]=*(device"in p:
        p=once(p,"words[1]=*(device const uint2*)(P+(wtile+K/64)*64+2*l);","")
    if "idx16="in p:
        p=once(p,"const uint2 mc=uint2(*(device const ushort2*)(C+idx16+2*fr));",
            "const uint2 mc=uint2(uint(C[idx16+2*fr+(first/8%2)]));")
    p=p.replace("nt<2;","nt<1;")
    p=once(p,"threadgroup float4 red[32][9]","threadgroup float2 red[32][9]")
    p=once(p,"float4 packed=float4(0.0f);","float2 packed=float2(0.0f);")
    p=once(p,"if (!nt) packed.xy=low+high;\n    else packed.zw=low+high;","packed=low+high;")
    p=once(p,"float4 parts[STEP]","float2 parts[STEP]")
    p=once(p,"float4 v=parts[0]","float2 v=parts[0]")
    p=p[:p.index("    float2 y[2]={v.xy,v.zw};")]+"""
    if (!column) {
        Y[c*N+first+r]=T(v.x);
        Y[(c+1)*N+first+r]=T(v.y);
    }
}
}
"""
    return p
