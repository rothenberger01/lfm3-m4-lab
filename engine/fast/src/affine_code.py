"""A lossless two-byte encoding of MLX affine Q4 pairs, for this checkpoint.

For every nonzero group, s=RN_bf16(-b/z) and 7<=z<=15. Bias magnitude
needs just 11 payload bits for exponents 112..127. Store sign + 4-bit z +
11 bits of b. Explicitly handle zero groups, a projection with extreme
exponents stays in the ordinary layout. An unsupported tensor never silently
rounds to the closest code. All transformed pairs are checked on the host.
"""
from metal_graph import bits
from fold import fold_pack
from transpose_graph import transpose_pack
from burst_graph import add_burst
import numpy as np
from affine_table import replace


def code(meta):
    s=meta&65535
    b=meta>>16
    ss=(s<<16).view('f4')
    bb=(b<<16).view('f4')
    z=np.rint(-bb/ss).astype('u4')
    zero=z==0
    if np.any(zero & ((s!=46039)|(b!=0))):
        raise ValueError("Unsupported all-zero coefficient")
    ok=(z>=7)&(z<=15)&((b&0x7800)==0x3800)
    if not np.all(ok|zero):return None
    q=((b&0x87ff)|(z<<11)).astype('u2')
    if not np.array_equal(decode(q),meta):raise ArithmeticError("Lossy affine metadata")
    return q


def decode(q):
    q=q.astype('u4')
    z=(q>>11)&15
    b=(q&0x87ff)|0x3800
    raw=-(b<<16).view(np.float32)/np.maximum(1,z).astype('f4')
    s=((raw.view('u4')+32768)>>16).astype('u4')
    return np.where(z==0,np.uint32(46039),s|(b<<16))


def pack(w,gated=False,left=False):
    n,k=w[0].shape[0],w[0].shape[1]*8
    data=bits(transpose_pack(*w,gated=gated,stream=True) if left else
              fold_pack(*w,gated=gated,planar=True)).reshape(-1)
    total=n*k//8
    q=code(data[total:])
    if q is None:return data,False,False
    zero=bool(np.any(q==0))
    return np.concatenate([data[:total],q.view('u4')]),True,zero


def restore(index,var,zero):
    # At this exponent range arithmetic is normal in FP32. A nonzero
    # fractional distance from a half-grid is at least 1/30 of a BF16 ULP.
    # For powers of two the quotient is already exactly representable.
    raw=f"uint code=uint({index});\n"+r"""
            uint z=(code>>11)&15u;
            float bias0=as_type<float>(((code&0x87ffu)|0x3800u)<<16);
"""
    if zero:raw+="            z=max(z,1u);\n"
    if var%3==1:
        raw+="            float k0=-bias0/float(z);\n"
    elif var%3==2:
        raw+="            float k0=bias0*simd_shuffle(negInv,z);\n"
    else:
        raw+="            float k0=bias0*(1.f/-float(z));\n"
    raw+=r"""
            uint sc0=(as_type<uint>(k0)+32768u)&0xffff0000u;
"""
    if zero:raw+="            if(!code){sc0=46039u<<16;bias0=0.f;}\n"
    return raw


def shader(src,var,zero):
    pre="""const device ushort* indices=(device const ushort*)(P+N*(K/8));\n"""
    if var%3==2:pre+="const float negInv=-1.f/float(max(l,1u));\n"
    src=replace(src,"float2 totals[2][4]={};",pre+"float2 totals[2][4]={};")
    if var>3:
        return replace(src,"""const uint2 sb=*(device const uint2*)(P+meta+fc);
            scale[nt]=as_type<float2>(sb<<16);
            bias[nt]=as_type<float2>(sb&0xffff0000u);""",r"""
            const ushort2 both=*(device const ushort2*)(indices+tile*8+fc);
            #pragma clang loop unroll(full)
            for(int j=0;j<2;j++){
                """+restore("both[j]",var,zero)+r"""
                scale[nt][j]=as_type<float>(sc0);
                bias[nt][j]=bias0;
            }""")
    return replace(src,"""const uint sb=P[meta+fr];
            scale[nt]=float2(as_type<float>(sb<<16));
            bias[nt]=float2(as_type<float>(sb&0xffff0000u));""",
            restore("indices[tile*8+fr]",var,zero)+r"""
            scale[nt]=float2(as_type<float>(sc0));
            bias[nt]=float2(bias0);""")


def add(owner,w,x,y,gated=False,variant=1,packed=None):
    g=owner.g
    left=variant>3
    if packed is None:
        payload,compressed,zero=pack(w,gated,left)
        packed=(g.copy(payload),compressed,zero)
    slot,compressed,zero=packed
    add_burst(owner,w,x,y,gated,variant=2 if left else 1,packed=slot,envelope=not left)
    if compressed:
        name,width,height,t,args=g.launches[-1]
        tag=name+f"_af_{variant}_{int(zero)}"
        if tag not in g.sources:
            g.sources[tag]=shader(g.sources[name].replace("void "+name+"(","void "+tag+"("),variant,zero)
        g.launches[-1]=(tag,width,height,t,args)
    return packed


def embedding(draft=False,left=False):
    if left:from compact_left import compact_embedding
    else:from native_ops import compact_embedding
    src=compact_embedding(draft)
    code=restore("((device const ushort*)(P+128000u*256u))[meta-128000u*256u]",1,False)
    return replace(src,"uint sb=P[meta];",code+"uint sb=(sc0>>16)|as_type<uint>(bias0);")
