"""Exact BF16 sigmoid or SiLU tables. Generated once by MLX before decoding.

This maps a single scalar to its activation. No token, sequence, projection,
or model output is cached. All 65536 inputs are compared for compact layouts.
"""
from functools import lru_cache
import numpy as np
import mlx.core as mx
from metal_graph import bits
from burst_graph import add_burst


def slots(words):
    magnitude=words&0x7fff
    finite=np.clip(magnitude,0x3b70,0x42c0)-0x3b70
    return np.where(magnitude>0x7f80,1920+(magnitude&127),finite)


@lru_cache(None)
def table(kind):
    raw=np.arange(65536,dtype=np.uint32)
    x=mx.array(raw.astype(np.uint16)).view(mx.bfloat16)
    sigma=mx.sigmoid(x)
    if kind==4:
        return bits(x*sigma)
    vals=bits(sigma)
    if kind==1:
        return vals
    if kind not in (2,3):
        raise ValueError("Table kind must be 1..4")
    # Below 0x3b70, exp(abs(g)) rounds to one in BF16. Above 0x42c0
    # (96), exp overflows. The last 127 indices retain all NaN payloads.
    s=slots(raw)
    index=2048*(raw>>15)+s if kind==2 else 2*s+(raw>>15)
    small=np.zeros(4096,dtype=np.uint16)
    small[index]=vals
    if not np.array_equal(small[index],vals):
        bad=np.flatnonzero(small[index]!=vals)
        raise ArithmeticError(f"Unsupported sigmoid plateaus for {len(bad)} BF16 codes")
    return small


def emit_silu(kind):
    """Metal expression shared by the isolated audit and full W13."""
    code="const uint code=uint(as_type<ushort>(gate));\n"
    if kind==4:
        return code+"const T active=as_type<T>(TABLE[code]);\n"
    if kind==1:
        code+="const T sig=as_type<T>(TABLE[code]);\n"
    else:
        code+="""
const uint mag=code&0x7fffu;
const uint low=clamp(mag,0x3b70u,0x42c0u)-0x3b70u;
const uint slot=mag>0x7f80u ? (1920u+(mag&127u)) : low;
"""
        if kind==2:
            code+="const T sig=as_type<T>(TABLE[slot+((code>>4)&2048u)]);\n"
        elif kind==3:
            code+="""
const uint both=((device const uint*)TABLE)[slot];
const T sig=as_type<T>(ushort(both>>((code>>11)&16u)));
"""
        else:
            raise ValueError(kind)
    return code+"const T active=gate*sig;\n"


def replace(source,old,new):
    if source.count(old)!=1:
        raise ValueError(f"Kernel changed around {old}")
    return source.replace(old,new)


def add_silu(owner,w,x,y,gated=False,*,variant=2,packed=None):
    if not gated or not 1<=variant<=9:
        raise ValueError("i1..i9 apply only to M8 gated FF")
    kind=(variant-1)%4+1 if variant<9 else 2
    g=owner.g
    if not hasattr(owner,"silu_tables"):
        owner.silu_tables={}
    if kind not in owner.silu_tables:
        owner.silu_tables[kind]=g.copy(table(kind))
    add_burst(owner,w,x,y,gated,variant=1 if variant<=4 else 6,
              envelope=variant<=4,packed=packed)
    name,width,height,threads,args=g.launches[-1]
    tag=f"{name}_silu{variant}"
    if tag not in g.sources:
        source=replace(g.sources[name],"void "+name+"(","void "+tag+"(")
        source=replace(source,"){\nconstexpr",", device const ushort* TABLE [[buffer(5)]]){\nconstexpr")
        source=replace(source,"""const T ex=T(metal::precise::exp(metal::abs(float(gate))));
                const auto tail=1/(1+ex);
                const T sig=(gate<0) ? tail : 1-tail;""",emit_silu(kind))
        source=replace(source,"Y[target]=(gate*sig)*up;","Y[target]=active*up;")
        if variant==9:
            source=replace(source,"constexpr int RED=1;","constexpr int RED=3;")
        g.sources[tag]=source
    g.launches[-1]=(tag,width,height,threads,[*args,owner.silu_tables[kind]])
