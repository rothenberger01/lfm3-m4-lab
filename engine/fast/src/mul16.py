"""Lossless, 16-bit MLX g64 metadata by multiplication and a one-bit correction.

For 7<=z<=15 and S=round_bf16(-B/z), -S*z in FP32 is exact. The wanted B is
the truncated BF16 word or its neighbor away from zero. Verify that invariant
for every element before accepting the conversion. Any unsupported tensor
keeps its original 32-bit pair. The code plane is never altered.
"""
import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Format:
    base:int
    wide:bool
    zero:bool

    @property
    def tag(self):
        return f"{self.base}_{int(self.wide)}_{int(self.zero)}"


def decode(c,mode):
    v=c.astype('u4')
    mask=0x87ff if mode.wide else 0x83ff
    s=(v&mask)+mode.base
    z=((v>>11)&7)+7 if mode.wide else (v>>10)&15
    prod=-(s<<16).view('f4')*z.astype('f4')
    b=(prod.view('u4')&0xffff0000)+((v&0x4000)<<2)
    restored=s|b
    if mode.zero:
        restored=np.where(v==0,np.uint32(46039),restored)
    return restored


def encode(meta):
    meta=np.asarray(meta,dtype='u4')
    s=meta&65535
    b=meta>>16
    sf=(s<<16).view('f4')
    bf=(b<<16).view('f4')
    if not np.all((sf!=0)&np.isfinite(sf)&np.isfinite(bf)):
        return None,None
    z=np.rint(-bf/sf).astype('i4')
    zero=z==0
    has_zero=bool(zero.any())
    if not np.all(((z>=7)&(z<=15)) | (zero & (s==46039) & (b==0))):
        return None,None
    prod=-sf*z.astype('f4')
    adjust=b.astype('i4')-(prod.view('u4')>>16).astype('i4')
    if not np.all((adjust==0)|(adjust==1)|zero):
        return None,None
    mag=(s&0x7fff)[~zero]
    if not mag.size:
        return None,None
    lo,hi=int(mag.min()),int(mag.max())
    wide=hi-lo>=1024
    if wide and (hi-lo>=2048 or has_zero or int(z.max())>14):
        return None,None
    span=2048 if wide else 1024
    # Prefer a small set of shared specialization constants across layers.
    choices=(13696,13632,13568,lo) if wide else (14848,14720,14976,lo)
    base=next(v for v in choices if v<=lo and hi-v<span)
    mode=Format(base,wide,has_zero)
    zz=z.astype('u4')
    bits=((zz-7)<<11) if wide else (zz<<10)
    raw=(s-np.uint32(base))|bits|(adjust.astype('u4')<<14)
    if has_zero:
        raw=np.where(zero,np.uint32(0),raw)
    c=raw.astype('u2')
    if not np.array_equal(decode(c,mode),meta):
        raise ArithmeticError("Metadata conversion lost a BF16 bit")
    return c,mode


def reorder(code,n,k,pair=False):
    if not pair:
        return code.reshape(-1)
    v=code.reshape(n//16,2,k//64,8)
    out=v.transpose(0,2,3,1).copy()
    if not np.array_equal(out.transpose(0,3,1,2),v):
        raise ArithmeticError("Invalid paired metadata")
    return out.reshape(-1)


def source_decode(expr,mode,dim,method):
    u,f=('uint','float') if dim==1 else (f'uint{dim}',f'float{dim}')
    s='(mc&0x87ffu)' if mode.wide else '(mc&0x83ffu)'
    z='(((mc>>11)&7u)+7u)' if mode.wide else '((mc>>10)&15u)'
    code=f'''
    const {u} mc={u}({expr});
    const {u} ms=({s}+{mode.base}u)<<16;
    const {f} mz={f}({z});
    const {f} mf=as_type<{f}>(ms);
    const {u} mr=as_type<{u}>(-mf*mz);
    '''
    if method==1:
        code+=f'const {u} mb=(mr&0xffff0000u)+((mc&0x4000u)<<2);\n'
    elif method==2:
        code+=f'const {u} mb=(mr+((mc&0x4000u)<<2))&0xffff0000u;\n'
    else:
        raise ValueError(method)
    if mode.zero:
        code+=f'''
    const {f} sc=select(mf,{f}(as_type<float>(46039u<<16)),mc==0u);
    const {f} bs=select(as_type<{f}>(mb),{f}(0.0f),mc==0u);
    '''
    else:
        code+=f'const {f} sc=mf, bs=as_type<{f}>(mb);\n'
    return code


def shader(src,mode,variant,left,trip):
    # Modes 1/2 use adjacent 8-row tiles, 3/4 a paired 16-row vector
    # fetch, 5/6 decode half as many values using adjacent lane shuffles.
    if variant not in range(1,7) or (left and trip):
        raise ValueError("Expected variants 1..6")
    method=1+(variant-1)%2
    start=src.index("    uint2 words[2];")
    end=src.index("    const uint mask=MASK[block];",start)
    code="""
    uint2 words[2];
    float2 scale,bias;
""" if trip else """
    uint2 words[2];
    float2 scale[2],bias[2];
"""
    if left:
        code+="""
    const uint wtile=first/16*(K/64)+block;
    const uint4 allw=*(device const uint4*)(P+wtile*128+4*l);
    words[0]=allw.xy;
    words[1]=allw.zw;
"""
    else:
        code+="""
    const uint wtile=first/8*(K/64)+block;
    words[0]=*(device const uint2*)(P+wtile*64+2*l);
    words[1]=*(device const uint2*)(P+(wtile+K/64)*64+2*l);
"""
    if variant<=2:
        code+="""
    #pragma clang loop unroll(full)
    for (int nt=0;nt<2;++nt) {
        const uint idx=((first/8+nt)*(K/64)+block)*8;
"""
        code+=source_decode("*(device const ushort2*)(C+idx+fc)" if left else "C[idx+fr]",
                            mode,2 if left else 1,method)
        code+=("scale[nt]=sc; bias[nt]=bs;" if left or trip else
               "scale[nt]=float2(sc); bias[nt]=float2(bs);")
        code+="\n    }\n"
    else:
        code+="    const uint idx16=(first/16*(K/64)+block)*16;\n"
        if left:
            if variant<=4:
                code+=source_decode("*(device const ushort4*)(C+idx16+2*fc)",mode,4,method)
                code+="scale[0]=sc.xz;scale[1]=sc.yw;bias[0]=bs.xz;bias[1]=bs.yw;\n"
            else:
                code+=source_decode("*(device const ushort2*)(C+idx16+2*(fc+(fr&1u)))",mode,2,method)
                code+="""
    const float2 s0=simd_shuffle(sc,l&~2u),s1=simd_shuffle(sc,l|2u);
    const float2 b0=simd_shuffle(bs,l&~2u),b1=simd_shuffle(bs,l|2u);
    scale[0]=float2(s0.x,s1.x);scale[1]=float2(s0.y,s1.y);
    bias[0]=float2(b0.x,b1.x);bias[1]=float2(b0.y,b1.y);
"""
        else:
            if variant<=4:
                code+=source_decode("*(device const ushort2*)(C+idx16+2*fr)",mode,2,method)
                code+="const float2 scales=sc, biases=bs;\n"
            else:
                code+=source_decode("C[idx16+2*fr+(l&1u)]",mode,1,method)
                code+="""
    const float2 scales=float2(simd_shuffle(sc,l&~1u),simd_shuffle(sc,l|1u));
    const float2 biases=float2(simd_shuffle(bs,l&~1u),simd_shuffle(bs,l|1u));
"""
            if trip:
                code+="scale=scales; bias=biases;\n"
            else:
                code+="scale[0]=float2(scales.x);scale[1]=float2(scales.y);\n"
                code+="bias[0]=float2(biases.x);bias[1]=float2(biases.y);\n"
    return src[:start]+code+src[end:]



# Ordering is W13 / W2 / conv.in / attn.qkvg / output / tied head.
SHAPES=((15360,2048),(2048,7680),(6144,2048),(3088,2048),(2048,2048),(128000,2048))


def specialize(g,recipe):
    """Install exact decoder metadata without altering any prefill view.

    The original buffer remains available to MLX and the embedding kernel.
    This first version trades extra resident bytes for a smaller read set.
    """
    if "+" in recipe:
        from mul16_w13 import specialize as w13
        return w13(g,recipe,specialize)
    if len(recipe)!=6 or any(x not in '0123456' for x in recipe):
        raise ValueError("Use six digits 0..6 for W13,W2,in,QKVG,out,head")
    g.sources=g.sources.copy()
    g.launches=g.launches.copy()
    g.sizes=g.sizes.copy()
    ledger={"extra_bytes":0,"matrices":0,"ordinary":0,"recipe":recipe}
    seen=[0]*6
    for i,(name,width,height,threads,args) in enumerate(g.launches):
        if not name.startswith(("q_envelope_","q_triple_","q_burst_")):continue
        n,k,gated,kernel=map(int,name.split('_')[2:6])
        idx=SHAPES.index((n,k))
        seen[idx]+=1
        variant=int(recipe[idx])
        if not variant:continue
        left=idx==5
        trip=name.startswith('q_triple_')
        if not (left and name.startswith("q_burst_") and kernel==2 or
                not left and name.startswith("q_envelope_") and kernel==1 or
                not left and trip and 24<=kernel<=33):
            raise ValueError(f"Unsupported packed weights in {name}")
        p=args[0]
        assert g.sizes[p]==n*(k//64)*36 and len(args)==5
        # Do not copy the code plane. Read the last 4 B per group only.
        meta=g.view(p,np.uint32)[n*(k//8):]
        if getattr(g,"meta_pack","python")!="python":
            from meta_neon import encode as cpu_encode
            code,mode=cpu_encode(meta,g.meta_pack)
        else:code,mode=encode(meta)
        if code is None:
            ledger["ordinary"]+=1
            continue
        slot=g.copy(reorder(code,n,k,variant>2))
        ledger["extra_bytes"]+=int(code.nbytes)
        ledger["matrices"]+=1
        new=f"{name}_mul{variant}_{mode.tag}"
        if new not in g.sources:
            src=g.sources[name].replace("void "+name+"(","void "+new+"(")
            extra=f", device const ushort* C [[buffer({len(args)})]]){{\nconstexpr"
            assert "){\nconstexpr" in src
            src=src.replace("){\nconstexpr",extra,1)
            g.sources[new]=shader(src,mode,variant,left,trip)
        g.launches[i]=(new,width,height,threads,[*args,slot])
    if seen!=[24,24,13,11,24,1]:
        raise ValueError(f"Expected every LFM3 projection once. Got {seen}")
    kernels={t[0] for t in g.launches}
    g.sources={name:src for name,src in g.sources.items() if name in kernels}
    return ledger
