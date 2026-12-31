"""Fuse producers with K16 preparation. All changes are local to a new graph."""
from machinery import add,ensure
from transforms import once,between
import re

def combine_tree(g,i,threads):
    # Each workgroup owns exactly the 8x64 output needed by a single SIMD group
    # in the preparation of the following W1. Adjacent groups need no barrier.
    op,w,h,t,ob=g._prior[i]
    s,sw,sh,st,sb=g._prior[i+1]
    assert op=="tree7" and s.startswith("sigma_triple_2048") and ob[-1]==sb[0] and len(sb)==4
    a=g.sources[s].split("){\n",1)[1].rsplit("}",1)[0]
    b=g.sources[op].split("){\n",1)[1].rsplit("}",1)[0]
    b=once(b,"const uint channel = thread_position_in_grid.x;","const uint channel = (linear%64)+group*64;")
    b=once(b,"const uint row = thread_position_in_grid.y;","const uint row = linear/64;")
    b=once(b,"Y[row * C + channel] =","X[linear] =")
    a=once(a,"const uint i=thread_position_in_grid.x, l=i&31u, block=i>>5;","const uint l=lid,block=group;")
    a=once(a,"token*K+block*64+part*16","token*64+part*16")
    a=once(a,"X+fc*K+block*64+pair*32","X+fc*64+pair*32")
    a=a.replace("a[K]","a[64]").replace("a[K+8]","a[64+8]").replace("device ","threadgroup ").replace("*((threadgroup uint4*)(XP","*((device uint4*)(XP")
    part="""
const uint lid=thread_index_in_threadgroup,group=threadgroup_position_in_grid.x;
threadgroup T X[512];
#pragma clang loop unroll(disable)
for(uint linear=lid;linear<512;linear+=TG) {
"""+b+"""
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(lid<32){
"""+a+"\n}\n"
    g.add("combine_"+s+"_"+str(threads),
            "T BCX,T W,T* STATES,uint PATH,T* XP,float* SUMS,uint* MASK",part,
            [*ob[:4],*sb[1:]],32*threads,threads,TG=threads)

def merge_norm(g,i,mode,index):
    from fuse_sandwich import body,_consumer
    op,w,h,t,ob=g._prior[i]
    s,sw,sh,st,sb=g._prior[i+1]
    q,qw,qh,qt,qb=g._prior[i+2]
    assert op in ("residual","residual_tap") and s.startswith("sigma_envelope_2048") and ob[4]==sb[0]
    assert sb[1:]==qb[1:4] and (w,h,t)==(4096,1,512) and len(sb)==4
    gate="_15360_" in q; atomic=mode.endswith("a");pairs="p"in mode
    how=mode[0]
    assert how in "oclb"
    sample=list(sb[1:]);args=list(qb)
    if atomic:
        sample[2]=args[3]=(g.aux["clearmask"],index*128)
    text=body()
    shape="s_"+str(int(gate))+"_"+mode
    # Ordinary: compute integer nibbles. Bumped: boost normal inputs only
    # in the certified branch. Lift: also materialize a second scratch copy.
    use_extra=gate and how=="l"
    force_scalar=use_extra
    if force_scalar:pairs=False
    p=g.sources[q]
    extra=""
    if gate:
        assert "_w13_h8" in q
        text=once(text,"e<=232u","e<=230u")
        if how=="c"or how=="o":
            p=once(p,"const half2 q=as_type<half2>(raw&(0x000f000fu<<(4*h)));",
                "const half2 q=as_type<half2>(((raw>>(4*h))&0x000f000fu)|0x64006400u)-1024.0h;")
        if how=="b":
            p=once(p,"const B4 v=as_type<B4>(side==0 ? data.xy : data.zw);",
                """const ushort4 before=as_type<ushort4>(side==0 ? data.xy : data.zw);
            const ushort4 boosted=select(before,before+(ushort4(24,24,20,20)<<7),(before&ushort4(0x7fff))!=ushort4(0));
            const B4 v=as_type<B4>((mask&(1u<<part))==0u?boosted:before);""")
            if pairs:
                p=once(p,"as_type<ushort4>(side==0 ? data.xy : data.zw)","as_type<ushort4>(side==0 ? data.xy : data.zw).xzyw")
                pairs=False
                write_pairs=True
        if use_extra:
            idx=ensure(g,"lift24",8*2048*2)
            extra=",T* FAST"
            sample.append(idx)
            text=once(text,"for (int j=0;j<4;++j) XP[index+j*16]=as_type<T>(fixed[j]);","""for (int j=0;j<4;++j) {
        const ushort v=fixed[j];
        XP[index+j*16]=as_type<T>(v);
        FAST[index+j*16]=as_type<T>(ushort((v&0x7fffu)==0u ? v : v+((quarter<2 ? 24 : 20)<<7)));
    }""")
            p=once(p,"){\nconstexpr int K=",f", device const T* FAST [[buffer({len(args)})]]){{\nconstexpr int K=")
            args.append(idx)
            p=once(p,"const B4 v=as_type<B4>(side==0 ? data.xy : data.zw);","""const B4 v=(mask&(1u<<part))==0u ?
               *(device const B4*)(FAST+((block*2+pair)*32+loc)*8+side*4) :
               as_type<B4>(side==0 ? data.xy : data.zw);""")
    g.add("l24_"+op+shape,
          "T O,T* H,T POST,T NEXT,T* X,T* TAPS,T* XP,float* SUMS,uint* MASK"+extra,
          text,[*ob,*sample],w,t,TAP=op=="residual_tap",LEFT=False,ENVELOPE=not gate,
          PAIRS=("p"in mode and not force_scalar),WRITE_X=False,ATOMIC_MASK=atomic)
    alias=q+"_consumer_"+mode
    if not atomic and gate and how in ("b","l"):
        p=once(p,"const uint mask=MASK[block];","""
    const uint2 masks=*(device const uint2*)(MASK+2*(block>>1));
    const uint rawmask=(masks.x|masks.y)>>((block&1u)*4u);
    const uint mask=rawmask|(rawmask>>8)|(rawmask>>16)|(rawmask>>24);""")
        p=once(p,"void "+q+"(","void "+alias+"(")
    else:p=_consumer(p,q,alias,pairs,atomic)
    add(g,(alias,qw,qh,qt,args),p)

def stop_guard(g):
    # advance always runs, so the last successful step still saves low logits.
    end=g.names["advance"];reg=g.launches[end][-1][5]
    for i in range(end):
        n,w,h,t,b=g.launches[i]
        if not n.endswith("_guarded"):
            nm=n+"_guarded"
            if nm not in g.sources:
                src=g.sources[n]
                a=src.index("){")
                src=src[:a]+f", device const uint* ENDED [[buffer({len(b)})]])"+src[a+1:]
                g.sources[nm]=once(src,"void "+n+"(","void "+nm+"(").replace("){\n","){\nif(ENDED[3])return;\n",1)
            g.launches[i]=(nm,w,h,t,[*b,reg])

def adjust(g,plan):
    joins=plan.get("join",{})
    tree=int(plan.get("tree",0))
    sigma=plan.get("sigma",{})
    prior=g._prior=g.launches
    g.launches=[]
    def pick(i):
        if i+2>=len(prior)or prior[i][0] not in ("residual","residual_tap"):return None
        if not prior[i+1][0].startswith("sigma_envelope_2048"):return None
        return joins.get("w13"if "_15360_"in prior[i+2][0]else "w0")
    if any(t.endswith("a") for t in joins.values()):
        slot=ensure(g,"clearmask",48*128)
        n,w,h,t,args=prior[g.names["embed"]]
        assert n=="embed"
        src=g.sources[n];at=src.index("){")
        src=src[:at]+f", device uint* CLEAR [[buffer({len(args)})]]"+src[at:]
        src=src[:src.rindex("}")]+"\nif(thread_position_in_grid.x<1536u)CLEAR[thread_position_in_grid.x]=0u;\n}\n"
        g.sources[n]=src;prior[g.names["embed"]]=(n,w,h,t,[*args,slot])
    nmerge=0
    mapping={}
    i=0
    while i<len(prior):
        line=prior[i]
        mapping[i]=len(g.launches)
        if tree and line[0]=="tree7":
            combine_tree(g,i,tree)
            mapping[i+1]=len(g.launches)
            i+=2;continue
        how=pick(i)
        if how:
            merge_norm(g,i,how,nmerge);nmerge+=1
            mapping[i+1]=mapping[i+2]=len(g.launches)-1
            i+=3;continue
        g.launches.append(line);i+=1
    mapping[i]=len(g.launches)
    g.names={name:mapping[j] for name,j in g.names.items()}
    del g._prior
    if sigma:
        from sig24 import change
        change(g,sigma)
    if plan.get("earlypack"):
        from overlap24 import overlap
        overlap(g,plan["earlypack"])
    if plan.get("stop"):stop_guard(g)
