"""Lossless, 16-bit per-group affine parameters for MLX Q4.

A metadata entry is an index to the original concatenated BF16 words, never
a dequantized or fitted coefficient. Codes, reduction order and tie handling
are unchanged. The dictionary is local to one projection and prepacked once.
"""
import numpy as np
from metal_graph import bits
from fold import fold_pack
from transpose_graph import transpose_pack
from burst_graph import add_burst


def pack(w,gated=False,variant=2,check=False):
    if variant not in (1,2,3,4,5,6):raise ValueError("Unknown dictionary layout")
    left=variant==4
    n,k=w[0].shape[0],w[0].shape[1]*8
    raw=bits(transpose_pack(*w,gated=gated,stream=True) if left else
             fold_pack(*w,gated=gated,planar=True)).reshape(-1)
    codes=n*k//8
    meta=raw[codes:]
    assert raw.dtype==np.uint32 and meta.size==n*k//64
    lut,ids,c=np.unique(meta,return_inverse=True,return_counts=True)
    if lut.size>65536:raise ValueError("Q4 metadata exceeds ushort domain")
    if variant!=1:
        perm=np.argsort(-c,kind="stable")
        inv=np.empty(len(perm),np.uint16)
        inv[perm]=np.arange(len(perm),dtype=np.uint16)
        lut=lut[perm]
        ids=inv[ids]
    ids=ids.astype(np.uint16,copy=False).reshape(-1)
    if variant in (5,6):
        ids=ids.reshape(n//16,2,k//64,8).transpose(0,2,3,1).copy().reshape(-1)
    out=np.empty(codes+len(ids)//2+lut.size,dtype=np.uint32)
    out[:codes]=raw[:codes]
    out[codes:codes+len(ids)//2]=ids.view(np.uint32)
    out[-lut.size:]=lut
    if check:
        assert np.array_equal(out[:codes],raw[:codes])
        indices=out[codes:codes+len(ids)//2].view(np.uint16)
        if variant in (5,6):
            indices=indices.reshape(n//16,k//64,8,2).transpose(0,3,1,2).reshape(-1)
        assert np.array_equal(out[-lut.size:][indices],meta)
    return out


def replace(src,pattern,change):
    if src.count(pattern)!=1:raise ValueError("Unknown specialization for "+pattern)
    return src.replace(pattern,change)


def shader(src,variant):
    src=replace(src,"float2 totals[2][4]={};",r"""
constexpr uint CODES=N*(K/8);
const device ushort* idx=(device const ushort*)(P+CODES);
const device uint* LUT=P+CODES+N*(K/128);
float2 totals[2][4]={};""")
    if variant==4:
        return replace(src,"const uint2 sb=*(device const uint2*)(P+meta+fc);",r"""
            const ushort2 ix=*(device const ushort2*)(idx+(meta-CODES)+fc);
            const uint2 sb=uint2(LUT[ix.x],LUT[ix.y]);""")
    if variant in (1,2):fetch="const uint sb=LUT[idx[meta-CODES+fr]];"
    elif variant==3:fetch=r"""
            const uint a=idx[meta-CODES+fr];
            const uint sb=LUT[simd_shuffle(a,(l&22u))];"""
    elif variant in (5,6):
        head=r"""
    const uint entry=((first/16)*(K/64)+block)*16;
    const ushort2 which=*(device const ushort2*)(idx+entry+2*fr);
    uint2 dictCodes=uint2(LUT[which.x],LUT[which.y]);
"""
        if variant==6:
            head=r"""
    const uint entry=((first/16)*(K/64)+block)*16;
    const uint single=LUT[idx[entry+(l&15u)]];
    const uint2 dictCodes=uint2(simd_shuffle(single,2u*fr),simd_shuffle(single,2u*fr+1u));
"""
        src=replace(src,"uint2 words[2];",head+"    uint2 words[2];")
        fetch="const uint sb=dictCodes[nt];"
    else:raise ValueError(variant)
    return replace(src,"const uint sb=P[meta+fr];",fetch)


def add(owner,w,x,y,gated=False,variant=2,packed=None,check=False):
    g=owner.g
    left=variant==4
    if packed is None:
        packed=g.copy(pack(w,gated,variant,check))
    add_burst(owner,w,x,y,gated,variant=2 if left else 1,packed=packed,envelope=not left)
    name,width,h,t,args=g.launches[-1]
    unique=name+f"_table_{variant}"
    if unique not in g.sources:
        g.sources[unique]=shader(g.sources[name].replace("void "+name+"(","void "+unique+"("),variant)
    g.launches[-1]=(unique,width,h,t,args)
    return packed


def embedding(draft=False,left=False):
    if left:from compact_left import compact_embedding
    else:from native_ops import compact_embedding
    src=compact_embedding(draft)
    return replace(src,"uint sb=P[meta];",r"""uint sb=P[128000u*272u+
        ((device const ushort*)(P+128000u*256u))[meta-128000u*256u]];""")
