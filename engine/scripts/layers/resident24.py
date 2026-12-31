"""Multi-width verification with M8's original planar projection data and KV.
All launches in a session are serial. Only the confirmed causal path survives.
The selected Carry wrapper resumes M8 after correcting an incorrect proposal."""
from wide24 import expand,WORK,np,once,between,add
from types import SimpleNamespace
from machinery import ensure
from precision24 import exceptions,protect
from linear24 import specialize
from packet24 import pack,fuseup
from plane24 import REPAIR,READ
import re

def prepare(q,raw_head=True):
    """Only column norms, flags and (optionally) alternate head order persist."""
    from metal_graph import bits
    from guarded import colnorm
    from shared_weights import unfold
    from tied import restore
    import mlx.core as mx
    b=q.v.g
    if hasattr(b,"packed24") and (not raw_head or b.raw_head):return
    b.__dict__.setdefault("precision_cache",{})
    b.__dict__.setdefault("packed24",{})
    b.__dict__.setdefault("narrow_meta",{})
    b.raw_head=raw_head
    for idx in range(b.names["embed"],b.names["advance"]):
        name,_,_,_,args=b.launches[idx]
        if not name.startswith("q_"):continue
        src=args[0]
        n,k,gated=map(int,name.split("_")[2:5])
        if src in b.packed24 and n!=128000:continue
        if gated:
            assert n==15360 and b.bank17.slots[src].tag=="14848_0_0" and b.bank17.layout=="plane"
            lay=next(layer for i,layer in enumerate(q.lm.model.layers)if b.names[f"{i}_w13"]+1==idx)
            ff=getattr(lay.feed_forward,"core",lay.feed_forward)
            w=[mx.concatenate(batch,axis=0)for batch in zip(ff.w1.expand(),ff.w3.expand())]
        elif n==128000:
            assert q.v.packed_head==src
            w=restore(q.lm.model.embed_tokens.packed)
        else:
            assert b.sizes[src]==n*(k//64)*36
            w=unfold(mx.array(b.view(src,np.uint32)),n,k,0,n)
        wn=colnorm(w);mx.eval(wn,*w)
        raw=[bits(z)for z in w]
        def read(a,t,shape=-1):
            return raw[0 if a==src else a].view(t).reshape(shape)
        assert src>2
        exceptions(SimpleNamespace(precision_cache=b.precision_cache,view=read),[None,src,1,2],n,k,16)
        # A fast half fma may use the original s and b directly only if
        # both parameters AND every actually used decoded coefficient fit.
        mask=b.precision_cache[src,n,k].copy()
        for a in raw[1:]:
            z=(a.astype(np.uint32)<<16).view(np.float32)
            mask|=(z.astype(np.float16).astype(np.float32)!=z).reshape(-1,8,k//128,2).any(axis=(1,3))
        b.narrow_meta[src,n,k]=mask
        meta=[src,src,src]
        if n==128000 and raw_head:
            meta=[b.bytes(u.nbytes,u)for u in raw]
            b.precision_cache[(meta[0],n,k)]=b.precision_cache[(src,n,k)]
        b.packed24[src]=[*meta,b.copy(wn)]
        del raw,w,wn
    assert len(b.packed24)==97
    mx.clear_cache()

META=r"""
        const uint idcode=uint(*((device const ushort*)(W+N*(K/8))+IDX24));
        const uint scale_word=(idcode&0x83ffu)+14848u;
        const float z=float((idcode>>10u)&15u);
        const float neg=-as_type<float>(scale_word<<16u)*z;
        const uint OUT24=scale_word|((as_type<uint>(neg)&0xffff0000u)+((idcode&0x4000u)<<2u));
"""
def metadata(idx,dst,gated):
    if gated:return "{\n"+META.replace("IDX24",idx).replace("const uint OUT24=",dst+"=")+"}\n"
    return dst+"=W[N*(K/8)+"+idx+"];\n"
def repair(gated):
    p=REPAIR
    if gated:p=p.replace("nr/8","2*((nr%(N/2))/8)+nr/(N/2)")
    return once(p,"uint sb=W[N*(K/8)+block*8+ri];","uint sb;\n"+metadata("block*8+ri","sb",gated))

def code_pair(gated):
    p=READ
    p=once(p,"uint2 sb=uint2(W[N*(K/8)+block*8+r],W[N*(K/8)+(block+1)*8+r]);",
             "uint2 sb;\n"+metadata("block*8+r","sb.x",gated)+metadata("(block+1)*8+r","sb.y",gated))
    return p
def code_single(gated):
    return """    uint4 ww[NT]; float sc[NT],off[NT];
    #pragma clang loop unroll(full)
    for(int t=0;t<NT;t++){
        uint block=(start/8+t)*(K/64)+kk/64+(l>>3&1u);
        uint pos=block*64+2*(l&~8u);
        uint2 a=*(device const uint2*)(W+pos);
        uint2 b=*(device const uint2*)(W+pos+16);
        ww[t]=uint4(a,b);
        uint sb;
"""+metadata("block*8+r","sb",gated)+"""
        sc[t]=as_type<float>(sb<<16);
        off[t]=fma(-1024.f,sc[t],as_type<float>(sb&0xffff0000u));
    }
"""
def change(g,m,bname,single,xp):
    p=g.sources[bname]
    _,n,k=bname.split("_")
    n,k=int(n),int(k)
    gated=n==15360
    assert not gated or "int BN=16;"in p
    left="    uint4 ww[NT]; float sc[NT],off[NT];"
    stop="    #pragma clang loop unroll(full)\n    for(int g=0;g<4;g++){"
    load=code_single(gated) if single else code_pair(gated)
    assert p.count(left)==2
    parts=p.split(left)
    p=parts[0]+"".join(load+t[t.index(stop):]for t in parts[1:])
    if not single:
        p=p.replace("float2(sc[t]),float2(off[t])","float2(sc[t][g/2]),float2(off[t][g/2])")
    coord="64*(r/4)+32*(g%2)+4*(g/2)+8*u+(r%4)"if single else "32*g+8*u+r"
    if xp:
        kernel="loadx24_"+str(k)
        if kernel not in g.altered:
            a=g.sources[kernel]
            g.altered.add(kernel)
            start=a.index("const uint tok=tile%MT*8+c")
            a=a[:start]+"""const uint tok=tile%MT*8+c;
vec<T,4> aa=vec<T,4>(0),bb=vec<T,4>(0);
#pragma clang loop unroll(full)
for(uint u=0;u<4;u++){
    uint col=tile/MT*128+"""+coord.replace("g","j")+""";
    if(tok<M)aa[u]=X[tok*K+col];
    if(tok+1<M)bb[u]=X[(tok+1)*K+col];
}
XX[id]=uint4(as_type<uint2>(aa),as_type<uint2>(bb));
}
"""
            g.sources[kernel]=a
    else:
        old="xx[m][j]=tok<M ? *(device const vec<T,4>*)(X+tok*K+kk+r*16+4*g) : vec<T,4>(0);"
        assert p.count(old)==2
        p=p.replace(old,"for(uint u=0;u<4;u++)xx[m][j][u]=tok<M ? X[tok*K+kk+"+coord+"] : T(0);")
    p=once(p,"                    uint base=nr*K+k;","")
    p=once(p,"                    ushort4 u=*(device const ushort4*)(W+base/8);",repair(gated))
    p=once(p,"float(S[base/64])*dotp+sx*float(B[base/64])",
               "as_type<float>(sb<<16)*dotp+sx*as_type<float>(sb&0xffff0000u)")
    g.sources[bname]=p

def make(q,width,sp=4,bn=16,band=4,style="single"):
    from metal_graph import metal
    import native_ops as op
    tags=set(style.split("_"))
    single="single"in tags
    xp="pack"in tags
    warmed=tags&{"full","up","down","other","head","body","part","ff"}
    from hot24 import TAGS,rewrite
    assert len(warmed)<=1 and tags-warmed-TAGS<={"single","pair","pack","all","nocopy","hfma","hint"} and ("pair"in tags)!=single
    raw_head="all"not in tags
    prepare(q,raw_head)
    base=q.v
    assert base.m==8 and bn==16 and width%8==0 and width*sp<=512
    if warmed:
        import warm24
        assert not raw_head
        cache=warm24.select(base.g,next(iter(warmed)),single)
    v,remap=expand(base,width)
    g=v.g;b=base.g
    if "hfma"in tags:
        assert not raw_head and not warmed
        g.precision_cache=b.narrow_meta
    v.device=v.advance=None
    g.altered=set()
    def clone(idx):
        name,w,h,t,buf=b.launches[idx]
        p=b.sources[name].replace("constexpr int M=8;",f"constexpr int M={width};")
        if name in ("attention_fa","attention_sw","tree7"):
            h=h//8*width
        elif name!="commit_state":
            assert name.startswith("prepare_")or name in ("embed","residual","residual_tap","maximum"),name
            w=w//8*width
        add(g,(name,w,h,t,list(map(remap,buf))),p)
    g.mark("commit");clone(b.names["commit"])
    def mm(idx):
        s,_,_,_,sb=b.launches[idx]
        name,_,_,_,args=b.launches[idx+1]
        assert name.startswith("q_") and s.startswith("sigma_")
        n,k,gated=map(int,name.split("_")[2:5])
        x=remap(sb[0]);y=remap(args[4])
        assert not gated or y==v.ff
        g.add(f"sigma_{k}","T X,float* XR",op.RMS,[x,v.xr],width*256,256,K=k)
        g.add(f"q_{n}_{k}","T X,uint W,T S,T B,float WN,float XR,T* Y,float* RAW",
              metal("guarded"),[x,*b.packed24[args[0]],v.xr,v.act if gated else y,v.sums],
              n//bn*sp*32,sp*32,M=width,N=n,K=k,SP=sp,BN=bn,BAND=band,REPLAY=True,REPORT=False)
        if gated:g.add("swiglu","T A,T* Y",op.SWIGLU,[v.act,y],width*7680,256)
    idx=b.names["embed"]
    lookup={i:l for l,i in b.names.items()if idx<=i<b.names["advance"]}
    while idx<b.names["advance"]:
        if idx in lookup:g.mark(lookup[idx])
        if b.launches[idx][0].startswith("sigma_"):
            mm(idx);idx+=2
        else:clone(idx);idx+=1
    taps=g.sources["residual_tap"]
    specialize(v)
    if "nocopy" not in tags:g.sources["residual_tap"]=taps
    v.retained24="nocopy" not in tags
    v.shared24=True
    protect(g,"outer")
    fuseup(g,width)
    if xp:
        pack(g,width,"xpack")
        i=g.names["lm_head"]+1
        nm="loadx24_2048";z="loadx24_head"
        assert g.launches[i][0]==nm
        g.launches[i]=(z,*g.launches[i][1:])
        g.sources[z]=once(g.sources[nm],"void "+nm+"(","void "+z+"(")
    for name in list(g.sources):
        if not name.startswith("q_"):continue
        if "128000_"in name:
            if not raw_head:
                from transposed24 import transpose
                transpose(g,xp)
        else:change(g,width,name,single,xp)
    if warmed:warm24.use(g,cache)
    if "hfma"in tags:
        from hfma24 import fast
        for key in list(g.sources):
            if key.startswith("q_"):
                g.sources[key]=fast(g.sources[key])
    if tags&TAGS:rewrite(g,width,tags)
    if "hint" in tags:g.hint=256
    g.sources={n:g.sources[n]for n in dict.fromkeys(l[0]for l in g.launches)}
    try:g.compile()
    except BaseException:
        (WORK/"resident-failed.metal").write_text(g.source or "")
        raise
    return v

def enter(q,v,n,ids):
    """KV are already at the right addresses. Copy only 13 six-step histories."""
    root=q.v
    assert root.cap==v.cap and v.kc==root.kc and v.vc==root.vc
    if len(ids)>1:
        assert root.controls[0]==n and root.controls[3]==ids[-1] and root.advance.regs[4]==0
        root.g.run("commit","draft_ctx")
    v.short[:]=root.g.view(root.conv,np.uint16,(13,14,2048))[:,:6]
    v.origin=root.origin
