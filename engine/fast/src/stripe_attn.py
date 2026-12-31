"""GQA reduction layouts for 128 features and 32 chronological stripes."""
from metal_graph import metal

LAYOUTS=("base","single","base4","diag1","diag2","diag4","xor2","xor4","fold2","fold4",
         "swirl2","swirl4","wave2","wave4")
WIDE=tuple(f"g{wg}_{j}{b}{p}" for wg in (8,16,32) for j,b in ((1,1),(2,1),(2,2),(4,1),(4,2)) for p in (0,1))

def wide(label,m,capacity,draft,window):
    wg,attr=label[1:].split("_")
    n,b,perm=map(int,attr)
    args=dict(M=m,CAP=capacity,HEADS=n,WG=int(wg),BATCH=b,PERM=bool(perm),WINDOW=window)
    if draft:
        sig="uint CTL,half Q,half Kcache,half Vcache,half* Y"
        dtype,depth,idx="half","16u","p"
        write="*(device B4*)(Y+(query+j)*128+4*col)=B4(num/denom);"
    else:
        sig="T Q,T Kcache,T Vcache,T GATE,uint PATH,uint CTL,T* Y"
        dtype="T"
        depth="clamp(PATH[m*(M+1)],1u,uint(M))"
        idx="p<prefix ? p : prefix+min(uint(M-1),PATH[m*(M+1)+1+p-prefix])"
        write="""
                const T logit=GATE[query+j];
                const T e=T(metal::precise::exp(metal::abs(float(logit))));
                const auto side=1/(1+e);
                const T sig=(logit<0) ? side : 1-side;
                *(device B4*)(Y+(query+j)*128+4*col)=B4(num/denom)*sig;
        """
    code=metal("stripe_wide").replace("DEPTH",depth).replace("TYPE",dtype)
    code=code.replace("SOURCE",idx).replace("WRITE_OUT",write)
    return code,sig,m*(16//n),args

def plan(label,m,capacity,draft=False,window=False):
    if draft and window:raise ValueError("The draft has full context")
    if label in WIDE:return wide(label,m,capacity,draft,window)
    if label not in LAYOUTS:raise ValueError(label)
    src=metal("gqa2")
    args=dict(M=m,CAP=capacity)
    count={"single":1,"base":2,"base4":4}.get(label)
    count=count or int(label[-1])
    if not draft:
        src=src.replace("uint(Kcache_shape[2]) - M","CTL[0]").replace("SLOT[0]","CTL[1]")
        args.update(WINDOW=window,RING=window,TREE=True)
        signature="T Q,T Kcache,T Vcache,T GATE,uint PATH,uint CTL,T* Y"
    else:
        signature="uint CTL,half Q,half Kcache,half Vcache,half* Y"
        src=src[:src.index("const uint prefix")] + """
const uint prefix=CTL[0];
const uint logical_len=prefix+BLOCK;
const uint lo=0;
""" + src[src.index("const uint query_index"):]
        src=src.replace("vec<T, 4>","half4").replace("device T*","device half*")
        src=src[:src.index("const uint next_slot")]+"""
for(uint src=sg;src<logical_len;src+=32){
"""+src[src.index("    const float4 key"):]
        src=src[:src.index("        const T logit")] + """
        *((device B4*)(Y+(query_index+j)*128+4*sg))=B4(numer/denom);
    }
}
"""
        args.update(BLOCK=16)
    for kv in ("K","V"):
        src=src.replace(kv+"cache_strides[1]","(CAP*128)").replace(kv+"cache_strides[2]","128")
    if label=="base":
        return src,signature,m*8,args
    # Group queries with exactly the same K/V prefix and the same path.
    decide=f"""
const uint hq=(threadgroup_position_in_grid.y%{16//count})*{count};
const uint m=threadgroup_position_in_grid.y/{16//count};
"""
    i=src.index("// Omit")
    body=decide+src[src.index("const uint hk"):i].replace("[2]","[HEADS]").replace("j < 2;","j < HEADS;")
    args["HEADS"]=count
    # Each cell of a 32 x 32 matrix is a float4. Keep the diagonal
    # vector values in their own registers and store the stats there.
    # The permutation applies to both writes and transposed reads.
    kind=label.rstrip("124")
    layouts=dict(diag=0,xor=1,fold=2,swirl=3,wave=4,base=-1,single=-1)
    args.update(PERM=layouts[kind],BATCH=min(count,2))
    end=src[src.index("    if (lane == 0) {"):]
    code=body+metal("stripe_attn").replace("// GATED_OUTPUT",end.rstrip()[:-1])
    if args["PERM"]>=0:
        code=code.replace("threadgroup float2 slots[BATCH][PERM==-1 ? 32 : 1];","")
        code=code.replace("if (lane==0) slots[t][sg]=float2(high[j],sum[j]);","")
        code=code.replace("reduction=slots[t][lane];","")
    return code,signature,m*(16//count),args

def issue(g,name,buffers,label,m,cap,draft=False,window=False):
    code,sig,h,args=plan(label,m,cap,draft,window)
    threads=32*args.get("WG",32)
    g.add(name,sig,code,buffers,threads,threads,h,**args)


def replace(g,spec,m,cap,a):
    """Replace the three attention pipelines, keeping all existing slots."""
    if m!=8 or a.block!=8 or not a.pad or a.draft!="df":
        raise ValueError("Attention specialisation needs padded DFlash2 M8")
    names=("attention_fa","attention_sw","datt")
    keys=spec.split(",")
    if len(keys)==1:keys*=3
    if len(keys)!=3:raise ValueError("Choose full,sliding,draft layouts")
    for name,key,n in zip(names,keys,(6,5,5),strict=True):
        if key=="base":continue
        indices=[i for i,l in enumerate(g.launches) if l[0]==name]
        if len(indices)!=n:raise ValueError("Unexpected attention geometry")
        del g.sources[name]
        for i in indices:
            _,_,h,_,slots=g.launches[i]
            if h!=64:raise ValueError("Expected 64 head pairs")
            issue(g,name,slots,key,m,cap,name=="datt",name=="attention_sw")
            g.launches[i]=g.launches.pop()
