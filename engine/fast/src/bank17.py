"""Reversible 17 x 128-byte W13 slabs for one M4 SIMDgroup.

The compact C header has 8 rows x 4 steps x 2 words of 16 bits. Each
step's 16 x 64 Q4 codes need four further 128-byte lines. A whole group
of eight SIMDgroups consumes exactly 17 KiB. No padding or duplicated C.
"""
import numpy as np
from mul16 import encode,decode
from mul16_w13 import rotate

N,K=15360,2048
QWORDS=N*K//8
TILES=N//16
LAYOUTS=("tile","strip","vector","tail","phase")
ALL_LAYOUTS=("plane","rotate",*LAYOUTS)


def pack(raw,layout,code=None,mode=None,*,audit=True):
    raw=np.asarray(raw).reshape(-1)
    if raw.size!=N*(K//64)*9 or raw.dtype!=np.uint32 or layout not in ALL_LAYOUTS:
        raise ValueError("Expected a planar, interleaved Q4 W13 projection")
    if code is None:
        code,mode=encode(raw[QWORDS:])
    if mode is None:
        raise ValueError("This W13 tensor does not support the lossless compact encoding")
    q=raw[:QWORDS].reshape(TILES,2,4,8,32,2)
    header=rotate(code).reshape(-1).view(np.uint32).reshape(TILES,8,32)
    out=np.empty((TILES,4352),np.uint32)
    if layout in ("plane","rotate"):
        flat=out.reshape(-1)
        flat[:QWORDS]=raw[:QWORDS]
        flat[QWORDS:]=(code.reshape(-1).view(np.uint32) if layout=="plane"
                       else header.reshape(-1))
    elif layout in ("tile","phase"):
        out[:,:256]=header.reshape(TILES,256)
        a=out[:,256:]
        if layout=="tile":
            a[:]=q.reshape(TILES,4096)
        else:
            a.reshape(TILES,4,8,32,2,2)[:]=q.transpose(0,2,3,4,1,5)
    else:
        v=out.reshape(TILES,8,544)
        head,body=(v[:,:,512:],v[:,:,:512]) if layout=="tail" else (v[:,:,:32],v[:,:,32:])
        head[:]=header
        if layout=="strip":
            body.reshape(TILES,8,4,2,32,2)[:]=q.transpose(0,3,2,1,4,5)
        else:
            body.reshape(TILES,8,4,32,2,2)[:]=q.transpose(0,3,2,4,1,5)
    out=out.reshape(-1)
    if audit:
        restored=restore(out,mode,layout)
        if not np.array_equal(restored,raw):
            raise ArithmeticError(f"{layout} did not restore the original Q4 and BF16 words")
    return out,mode


def restore(p,mode,layout):
    p=np.asarray(p)
    if p.size!=TILES*4352 or p.dtype!=np.uint32 or layout not in ALL_LAYOUTS:
        raise ValueError("Wrong W13 bank shape")
    original=np.empty(N*(K//64)*9,np.uint32)
    target=original[:QWORDS].reshape(TILES,2,4,8,32,2)
    if layout in ("plane","rotate"):
        original[:QWORDS]=p.reshape(-1)[:QWORDS]
        head=p.reshape(-1)[QWORDS:]
        if layout=="plane":
            original[QWORDS:]=decode(head.view(np.uint16),mode)
            return original
    elif layout in ("tile","phase"):
        v=p.reshape(TILES,4352)
        head,body=v[:,:256],v[:,256:]
        if layout=="tile":
            target[:]=body.reshape(target.shape)
        else:
            target[:]=body.reshape(TILES,4,8,32,2,2).transpose(0,4,1,2,3,5)
    else:
        v=p.reshape(TILES,8,544)
        head,body=(v[:,:,512:],v[:,:,:512]) if layout=="tail" else (v[:,:,:32],v[:,:,32:])
        if layout=="strip":
            target[:]=body.reshape(TILES,8,4,2,32,2).transpose(0,3,2,1,4,5)
        else:
            target[:]=body.reshape(TILES,8,4,32,2,2).transpose(0,4,2,1,3,5)
    c=np.ascontiguousarray(head).view(np.uint16).reshape(TILES,8,8,4,2)
    original[QWORDS:]=decode(c.transpose(0,4,3,1,2).reshape(-1),mode)
    return original


def transform(src,layout,direct=False):
    """Replace only the address generation in a c7, h7c7 or h8c7 kernel."""
    if layout not in LAYOUTS:
        raise ValueError(layout)
    arg=", device const ushort* C [[buffer(5)]]"
    if src.count(arg)!=1:
        raise ValueError("Expected compact metadata as the sixth argument")
    src=src.replace(arg,"")
    first=src.index("const uint roster=")
    second=src.index("float2 totals[2][4]",first)
    load=src.index("    uint2 words[2];",second)
    end=src.index("const ushort2 code=",load)
    after=src.index("\n",end)
    if layout in ("tile","phase"):
        prefix="""const uint tile_base=(first/16u)*4352u;
const uint header_base=tile_base+sg*32u+4u*fr;
const uint payload=tile_base+256u;
"""
    else:
        prefix=f"""const uint slab=((first/16u)*8u+sg)*544u;
const uint header_base=slab+{512 if layout=="tail" else 0}u+4u*fr;
const uint payload=slab+{0 if layout=="tail" else 32}u;
"""
    if direct:
        code="const ushort2 code=as_type<ushort2>(P[header_base+(block>>3)]);"
    else:
        prefix+="uint4 rotor=*(device const uint4*)(P+header_base);\n"
        code="const ushort2 code=as_type<ushort2>(rotor.x); rotor=rotor.yzwx;"
    if layout=="tile":
        body="""
    uint2 words[2];
    const uint pos=payload+block*64u+2u*l;
    words[0]=*(device const uint2*)(P+pos);
    words[1]=*(device const uint2*)(P+pos+2048u);
"""
    elif layout=="strip":
        body="""
    uint2 words[2];
    const uint pos=payload+(block>>3)*128u+2u*l;
    words[0]=*(device const uint2*)(P+pos);
    words[1]=*(device const uint2*)(P+pos+64u);
"""
    else:
        step="block" if layout=="phase" else "(block>>3)"
        body=f"""
    uint2 words[2];
    const uint pos=payload+{step}*128u+4u*l;
    const uint4 v17=*(device const uint4*)(P+pos);
    words[0]=v17.xy;
    words[1]=v17.zw;
"""
    return src[:first]+prefix+src[second:load]+body+code+src[after:]


def attach(g,i,p,layout,direct=False):
    """Replace C+P for one already specialized W13 launch. No new kernel."""
    name,w,h,t,bufs=g.launches[i]
    if not name.endswith("c7") or len(bufs)!=6 or g.sizes[p]!=TILES*4352*4:
        raise ValueError(f"Expected c7 and 17 KiB per tile, got {name}")
    tag=f"{name}_bank_{layout}_{int(direct)}"
    if tag not in g.sources:
        src=g.sources[name].replace("void "+name+"(","void "+tag+"(")
        g.sources[tag]=transform(src,layout,direct)
    g.launches[i]=(tag,w,h,t,[p,*bufs[1:5]])
