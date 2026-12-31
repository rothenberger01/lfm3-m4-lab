"""Separate dense accumulation from exact-order replay in the wide path.
The tolerance and the exact replay formula come unmodified from guard4.
Queue has room for every candidate, including the whole output head.
"""
from transforms import once,between
from machinery import add,ensure
import re

def defer(g,m,style,only=None):
    old=g.launches;g.launches=[];mapping={}
    mask="mask"in style
    nmax=128000 if not only or "q_128000_2048"in only else 15360
    jobs=ensure(g,"replay_jobs",4*(1+m*nmax if not mask else m*nmax//32+512))
    count=ensure(g,"replay_count",4)
    for idx,(name,w,h,t,buf) in enumerate(old):
        mapping[idx]=len(g.launches)
        selected=name.startswith("q_")and (not only or name in only)
        if not selected:
            if not mask and name.startswith("sigma_") and (not only or old[idx+1][0]in only):
                p=g.sources[name]
                p=once(p,"){\n",", device atomic_uint* CNT [[buffer(2)]]){\n") if p.count("){\n")==1 else p.replace("){\n",", device atomic_uint* CNT [[buffer(2)]]){\n",1)
                p=once(p,"uint row=threadgroup_position_in_grid.x;","""uint row=threadgroup_position_in_grid.x;
if(row==0 && simdgroup_index_in_threadgroup==0 && thread_index_in_simdgroup==0)
    atomic_store_explicit(CNT,0u,memory_order_relaxed);""")
                add(g,(name,w,h,t,[*buf,count]),p,name+"_reset")
            else:g.launches.append(old[idx])
            continue
        assert len(buf)==8 and old[idx-1][0].startswith("sigma_")
        n,k=map(int,name.split("_")[1:])
        p=g.sources[name]
        bn=int(re.search("int BN=(\\d+);",p)[1])
        assert m%8==0
        # RAW was unused when REPORT=false.
        p=once(p,"device float* RAW [[buffer(7)]]","device uint* IDS [[buffer(7)]]"+("" if mask else ", device atomic_uint* CNT [[buffer(8)]]"))
        p=once(p,"if constexpr (REPORT) if(tok<M) RAW[tok*N+ch]=v;","")
        start=p.index("            uint flags=simd_sum(need")
        end=p.index("        }\n        if(tok<M)Y",start)
        if mask:
            code="""            uint flags=simd_or(need ? (1u<<l) : 0u);
            if(l==0u) IDS[((start/BN)*JOBS+job)/32u]=flags;
"""
        elif "lane"in style:
            code="""            if(need){
                uint slot=atomic_fetch_add_explicit(CNT,1u,memory_order_relaxed);
                IDS[slot]=tok*N+ch;
            }
"""
        else:
            code="""            uint flags=simd_or(need ? (1u<<l) : 0u);
            if(flags){
                uint off=0u;
                if(l==0u) off=atomic_fetch_add_explicit(CNT,popcount(flags),memory_order_relaxed);
                off=simd_broadcast_first(off);
                if(need)IDS[off+popcount(flags&((1u<<l)-1u))]=tok*N+ch;
            }
"""
        body=p[p.index("                float y=0.0f;",start):p.index("                if(l==lane)v=y;",start)]
        s=p[:start]+code+p[end:]
        args=[*buf[:7],jobs]+([]if mask else [count])
        add(g,(name,w,h,t,args),s,name+"_split")
        common="T X,uint W,T S,T B,T* Y,uint IDS"
        if mask:
            head="""
const uint group=thread_position_in_grid.x>>5;
const uint l=thread_index_in_simdgroup;
constexpr uint MT=(M+7)/8, JOBS=BN*8*MT;
uint flags=IDS[group];
while(flags){
    const uint bit=ctz(flags);
    flags&=flags-1u;
    const uint global_job=group*32+bit;
    const uint start=global_job/JOBS*BN,job=global_job%JOBS;
    const uint t=job/(64*MT), m=(job/64)%MT;
    const uint ql=(job/2)%32;
    const uint nr=start+t*8+(((ql>>2)&4u)|((ql>>1)&3u));
    const uint mr=m*8+(((ql>>1)&4u)|((ql&1u)*2u))+(bit&1u);
"""
            groups=m*n//32
            args=[*buf[:4],buf[6],jobs]
        else:
            head="""
const uint group=thread_position_in_grid.x>>5;
const uint l=thread_index_in_simdgroup;
const uint num=CNT[0];
for(uint slot=group;slot<num;slot+=GROUPS){
    const uint key=IDS[slot];
    const uint nr=key%N,mr=key/N;
"""
            groups=max(128,min(4096,((m*n//176+31)//32)*32))
            if "dense"in style:groups=max(256,min(8192,((m*n//64+31)//32)*32))
            common+=",uint CNT"
            args=[*buf[:4],buf[6],jobs,count]
        g.add("finish_"+name,common,head+body+"""
    if(l==0)Y[mr*N+nr]=T(y);
}
""",args,groups*32,128 if groups%4==0 else 32,M=m,N=n,K=k,BN=bn,GROUPS=groups)
    mapping[len(old)]=len(g.launches)
    g.names={nm:mapping[j]for nm,j in g.names.items()}

def tune(g,m,style):
    if not style or style=="base":return
    for tag in style.split("_"):
        if tag in ("defer","lane","mask","dense"):
            defer(g,m,tag)
        elif tag in ("outer","mixed","pure","preserve"):
            from precision24 import protect
            protect(g,tag)
        elif tag in ("bf","bfh","bfw","half"):
            for name in list(g.sources):
                if not name.startswith("q_"):continue
                p=g.sources[name]
                if tag in ("bf","bfh","bfw"):
                    p=once(p,"Tile xt[MT];","simdgroup_matrix<bfloat,8,8> xt[MT];")
                    p=p.replace("]=float(xx[","]=bfloat(xx[")
                if tag in ("half","bfh"):
                    p=once(p,"Tile wt;","simdgroup_matrix<half,8,8> wt;")
                g.sources[name]=p
        elif tag in ("tiled","xpack","both","chunk","row","reload","fixed"):
            from packet24 import pack
            pack(g,m,tag)
        elif tag=="fuse":
            from packet24 import fuseup
            fuseup(g,m)
        else:raise ValueError(tag)
    used={l[0]for l in g.launches}
    g.sources={k:p for k,p in g.sources.items()if k in used}
