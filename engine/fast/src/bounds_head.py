"""Single-beam greedy search with a three-bit upper bound and exact replay.

Only makes sense for the greedy path. Never expose filtered rows as logits.
All exact replay reads the original transposed Q4 and both BF16 parameters.
"""
from dataclasses import dataclass
import numpy as np

from metal_graph import metal
from mul16 import encode,decode,source_decode
from slice3 import ARGMAX,FILTER

N,K,M=128000,2048,8
TOKEN=r"""
const uint i=thread_position_in_grid.x,l=thread_index_in_simdgroup;
const uint row=threadgroup_position_in_grid.x,sg=simdgroup_index_in_threadgroup;
const auto raw=*(device const vec<T,2>*)(X+2*i);
const ushort2 h=as_type<ushort2>(raw)&0x7fffu;
const float2 x=abs(float2(raw));
const bool unsafe=any((h!=ushort2(0))&(h<ushort2(82<<7))) || any(h>ushort2(172<<7));
float sum=simd_sum(x.x+x.y);
if(simd_any(unsafe))sum=INFINITY;
threadgroup float v[32];
if(!l)v[sg]=sum*sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0){
    const float n=sqrt(simd_sum(v[l]))*1.001f;
    if(!l)RX[row]=n;
}
"""


@dataclass
class Screen:
    head:int
    codes:int
    packed_meta:int
    radius:int
    fmt:object


def build(g,p):
    """Initialize an immutable screening plane. Never called on the hot path."""
    if g.sizes[p]!=N*288*4:raise ValueError("Expected the transposed M8 LFM3 tied table")
    constant=p in g.constants
    meta=g.view(p,np.uint32)[N*(K//8):]
    if constant:g.constants.add(p)
    code,fmt=encode(meta)
    if code is None or not np.array_equal(meta.reshape(-1),decode(code,fmt).reshape(-1)):
        raise ValueError("Ineligible for compressed head metadata")
    sb=meta.reshape(N//8,K//64,8)
    # All magnitudes here are finite and comfortably away from FP32
    # underflow; the exact stage uses the original words.
    s=np.abs((sb<<16).view("f4"))
    b=np.abs((sb&0xffff0000).view("f4"))
    if not (np.isfinite(s).all() and np.isfinite(b).all() and
            np.min(s)>=2.**-16 and np.max(s)<1. and np.max(b)<1. and
            np.min(b[b!=0],initial=1.)>=2.**-20):
        raise ValueError("Expected normal Q4 g64 head metadata in the supported range")
    rw=.512*s+.0005*b
    norm=(np.sqrt(np.sum(rw*rw,axis=1,dtype=np.float64))*1.001).astype("f4").reshape(-1)
    codes=g.bytes(3*N*K//8)
    prep=g.mirror()
    prep.launches=[]
    prep.sources={}
    prep.names={}
    prep.add("bound_codes","uint P,uint* A",metal("bounds_pack"),[p,codes],N*K//32,256,N=N,K=K)
    prep.compile()
    prep.run()
    g.constants.add(codes)
    return Screen(p,codes,g.copy(code),g.copy(norm),fmt)


def add(g,b,x,y,*,label,bn,sp,raw=False,compress=True):
    if bn not in (16,32,64) or sp not in (1,2,4,8,16):
        raise ValueError("Unexpected tile")
    name=f"b{bn}_{sp}_{int(raw)}_{int(compress)}"
    coarse=g.bytes(N*M*4)
    packed=g.bytes(K*M*2)
    sums=g.bytes(M*(K//64)*4)
    ax=g.bytes(M*4)
    lower=g.bytes(M*4)
    g.mark(label+"_prep")
    g.add("bound_x_"+str(int(raw)),"T X,uint* XP,float* Sums",metal("bounds_x"),
          [x,packed,sums],32*(K//64),128,RAW=raw)
    g.add("bound_norm_x","T X,float* RX",TOKEN,[x,ax],K*M//2,1024)
    if compress:
        meta_type="ushort"
        meta=b.packed_meta
        code=source_decode("*(device const ushort2*)(C+mtile*8+fc)",b.fmt,2,2)
    else:
        meta_type="uint"
        meta=b.head
        code="""
        const uint2 sb=*(device const uint2*)(C+N*(K/8)+mtile*8+fc);
        const float2 sc=as_type<float2>(sb<<16),bs=as_type<float2>(sb&0xffff0000u);
        """
    g.mark(label+"_scan")
    g.add("bound_scan_"+name,"uint A,"+meta_type+" C,uint XP,float Sums,float* Coarse",
          metal("bounds_scan").replace("// DECODE",code),
          [b.codes,meta,packed,sums,coarse],N//bn*sp*32,sp*32,N=N,K=K,BN=bn,SP=sp,RAW=raw)
    g.mark(label+"_pick")
    exact=metal("bounds_exact")
    g.add("bound_pick","uint P,T X,float A,float* LOWER",ARGMAX.replace("EXACT",exact),
          [b.head,x,coarse,lower],M*512,512,N=N,K=K)
    g.mark(label+"_filter")
    code=FILTER.replace("EXACT",exact).replace("const float upper=U[i];",
         "const float upper=A[i]+WN[i%N]*RX[row]+0.00001f;")
    g.add("bound_replay","uint P,T X,float A,float WN,float RX,float LOWER,T* Y",code,
          [b.head,x,coarse,b.radius,ax,lower,y],M*N,256,N=N,K=K)
    g.mark(label+"_end")
    return coarse,ax,lower


def install(g,variant,audit=False):
    """Replace only x2, before compiling a fresh or mirrored command list.

    The head plane also backs the tied embedding. The original words stay
    read-only. The proposal-only vocabulary chooser can use all approximate
    scores. It cannot affect the target argmax.
    """
    if g.source is not None:raise ValueError("Attach before compiling")
    if not variant.startswith(("rc","rm","nc","nm")):
        raise ValueError("Expected a 3-bit head variant such as rc16x4")
    bn,sp=map(int,variant[2:].split("x"))
    a,d=g.names["lm_head"],g.names["argmax"]
    orig=g.launches
    if (d-a!=2 or orig[a+1][0]!="q_burst_128000_2048_0_2" or
            orig[d][0]!="maximum" or g.indirect or g.placement):
        raise ValueError("Expected direct M8 head x2 in shared memory")
    x=orig[a][-1][0]
    p,_,_,_,y=orig[d-1][-1]
    g.launches=[]
    g.sources=g.sources.copy()
    g.names=g.names.copy()
    g.sizes=g.sizes.copy()
    screen=build(g,p)
    coarse,rx,lower=add(g,screen,x,y,label="search",bn=bn,sp=sp,
                         raw=variant[0]=="r",compress=variant[1]=="c")
    if audit:
        # Leave the filtered result on the active generation path. A
        # parallel reference value here means a distinct, *serial* launch.
        gold=g.bytes(M*N*2)
        name,w,h,t,old=orig[d-1]
        g.launches.extend([orig[a],(name,w,h,t,[*old[:-1],gold])])
        counts=g.copy(np.zeros(6,np.uint32))
        g.add("bound_audit","T GOLD,T CAND,float COARSE,float WN,float RX,float LOW,uint* COUNTERS",
              metal("bounds_audit"),[gold,y,coarse,screen.radius,rx,lower,counts],M*N,256,N=N)
        g.bound_check=g.view(counts,np.uint32)
    change=len(g.launches)-(d-a)
    g.names={k:(i+a if k.startswith("search_") else i+change if i>=d else i)
             for k,i in g.names.items()}
    g.launches=orig[:a]+g.launches+orig[d:]
    for j,(name,w,h,t,args) in enumerate(g.launches):
        if name=="topic_rank":
            if args[1]!=y or g.sources[name].count("const T* Logits")!=1:
                raise ValueError("Unexpected adaptive vocabulary")
            g.sources[name]=g.sources[name].replace("const T* Logits","const float* Logits")
            g.launches[j]=(name,w,h,t,[args[0],coarse,*args[2:]])
    required={q[0] for q in g.launches}
    g.sources={k:s for k,s in g.sources.items() if k in required}
    g.bound_variant=variant
    return screen
