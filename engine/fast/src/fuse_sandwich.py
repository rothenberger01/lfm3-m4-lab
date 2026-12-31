"""Combine eligible sandwich + input preparation in a native M8 graph.

Fusion only rewrites explicit residual / sigma / projection triples with
the same activation and prepared buffers. It preserves stage boundaries,
the original embedding values and the last residual. Draft launches are untouched.
The pass also accepts Graph.mirror(), so A/B uses the same weight buffers.
"""
from pathlib import Path
from functools import lru_cache
import re


@lru_cache(None)
def body():
    return Path(__file__).with_suffix(".metal").read_text()


def _replace(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"Expected one occurrence of {old!r} in the native Metal source")
    return text.replace(old,new)


def _consumer(source,name,alias,pairs,atomic):
    source=_replace(source,"kernel void "+name+"(","kernel void "+alias+"(")
    if not atomic:
        source=_replace(source,"const uint mask=MASK[block];","""
    const uint2 masks=*(device const uint2*)(MASK+2*(block>>1));
    const uint mask=(masks.x|masks.y)>>((block&1u)*4u);""")
        source=_replace(source,"mask&(1u<<part)","mask&(0x01010101u<<part)")
    if pairs:
        old="as_type<B4>(side==0 ? data.xy : data.zw)"
        source=_replace(source,old,old+".xzyw")
    return source


def fuse(graph,variant):
    """Return the number of eliminated dispatches.

    Variant 1 writes scalar BF16 values. Variant 2 groups row pairs into
    uint words. Both retain the row-major activation for diagnostics.
    Variants 3 and 4 omit its store. Variants 5 and 6 clear masks once,
    then atomically set just the unsafe bits. Zero leaves the graph intact.
    """
    if not variant:
        return 0
    if variant not in (1,2,3,4,5,6) or graph.source is not None:
        raise ValueError("Fusion requires an uncompiled graph and a variant from 1 to 6")
    old=graph.launches
    # A Graph.mirror shares these references with its parent until copied.
    graph.launches=[]
    graph.sources=graph.sources.copy()
    atomic=variant>=5
    if atomic:
        if "embed" not in graph.names or old[graph.names["embed"]][0]!="embed":
            raise ValueError("Atomic masks require the native embedding stage")
        graph.sizes=graph.sizes.copy()
        mask_pool=graph.bytes(48*32*4)
    index={}
    count=0
    i=0
    while i<len(old):
        index[i]=len(graph.launches)
        name,width,height,threads,buffers=old[i]
        if atomic and name=="embed":
            if width!=4096 or height!=1:
                raise ValueError("Unexpected embedding launch geometry")
            embed=graph.sources[name]
            extra=f", device uint* CLEAR [[buffer({len(buffers)})]]"
            split=embed.index("){\n")
            embed=embed[:split]+extra+embed[split:]
            split=embed.rindex("\n}")
            embed=embed[:split]+"\nif(thread_position_in_grid.x<1536u) CLEAR[thread_position_in_grid.x]=0u;"+embed[split:]
            graph.sources[name]=embed
            graph.launches.append((name,width,height,threads,[*buffers,mask_pool]))
            i+=1
            continue
        match=None
        if (i+2<len(old) and name in ("residual","residual_tap") and
            (width,height,threads)==(4096,1,512) and i>=graph.names.get("embed",0)):
            match=re.fullmatch(r"sigma_(envelope|burst)_2048_([01])",old[i+1][0])
        if match:
            kind,orient=match.groups()
            left=orient=="1"
            _,_,_,_,activation=old[i+1]
            q,w,h,t,args=old[i+2]
            shape=re.fullmatch(r"q_"+kind+r"_(15360|6144|3088)_2048_([01])_([0-9])",q)
            supported=(shape and ((kind=="envelope" and shape[3]=="1" and not left) or
                                  (kind=="burst" and shape[3]==("1" if left else "6"))))
            if supported and activation[0]==buffers[4] and args[1:4]==activation[1:]:
                pair=variant%2==0 and not left
                stem=f"{kind}_{int(left)}_{variant}"
                if atomic:
                    if count>=48:
                        raise ValueError("Too many normalization stages")
                    args=list(args)
                    activation=list(activation)
                    args[3]=activation[3]=(mask_pool,count*128)
                graph.add(name+"_fused_"+stem,
                          "T O,T* H,T POST,T NEXT,T* X,T* TAPS,T* XP,float* SUMS,uint* MASK",
                          body(),[*buffers,*activation[1:]],width,threads,
                          TAP=name=="residual_tap",LEFT=left,ENVELOPE=kind=="envelope",
                          PAIRS=pair,WRITE_X=variant<=2,ATOMIC_MASK=atomic)
                index[i+1]=index[i+2]=len(graph.launches)
                alias=q if atomic and not pair else q+"_fused_"+str(variant)
                if alias not in graph.sources:
                    graph.sources[alias]=_consumer(graph.sources[q],q,alias,pair,atomic)
                graph.launches.append((alias,w,h,t,args))
                i+=3
                count+=1
                continue
        graph.launches.append(old[i])
        i+=1
    index[len(old)]=len(graph.launches)
    graph.names={label:index[value] for label,value in graph.names.items()}
    used={item[0] for item in graph.launches}
    graph.sources={name:src for name,src in graph.sources.items() if name in used}
    if not count:
        raise ValueError("No eligible M8 residual-to-projection chain. Use pair12, envelope, envelope2 or burst6")
    return count


def expected_payload(raw,*,left=False,paired=False):
    """Independent bit-level reference for native_check when X is not stored."""
    import numpy as np
    a=np.asarray(raw,dtype=np.uint16).reshape(8,128,16)
    limit=np.array([1,5,9,13]*4,np.uint16)<<7
    a=np.where((a&0x7fff)>=limit,a,a&0x8000)
    idx=np.arange(32)
    if left:
        token,k=idx//4,idx%4*2
        seq=(a[token,:,k],a[token,:,k+1],a[token,:,k+8],a[token,:,k+9])
    else:
        token=((idx>>1)&4)|((idx&1)*2)
        k=((idx>>2)&4)|((idx>>1)&3)
        seq=(a[token,:,k],a[token+1,:,k],a[token,:,k+8],a[token+1,:,k+8])
        if paired:
            seq=(seq[0],seq[2],seq[1],seq[3])
    return np.stack(seq,axis=-1).reshape(32,64,2,4).transpose(1,0,2,3).copy()
