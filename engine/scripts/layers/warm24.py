"""Optional, bounded, in-RAM derived FP16 tiles. Never write model files.
Only tiles whose present Q4 coefficients have exact binary16 representations
are read. The authoritative Q4 is retained for every boundary replay."""
from machinery import fork
from transforms import once
from packet24 import extend
import re
def select(b,kind,single):
    d=b.__dict__.setdefault("warm24",{})
    result={}
    q=0
    for name,w,h,t,args in b.launches[b.names["embed"]:b.names["advance"]]:
        if not name.startswith("q_"):continue
        n,k=map(int,name.split("_")[2:4])
        gate=n==15360
        stage="head" if n==128000 else ("up" if gate else ("down"if k==7680 else "other"))
        place=kind=="full" or (kind=="body"and stage!="head") or (kind=="ff"and stage in ("up","down")) or stage==kind or (kind=="part"and stage=="up"and q//4<8)
        q+=1
        if not place:continue
        key=(args[0],single)
        if key not in d:
            # Never persist more than one half representation per weight.
            if sum(b.sizes[entry["buffer"]]for entry in d.values())+n*k*2>3460000000:raise MemoryError()
            d[key]=dict(buffer=b.bytes(n*k*2),ready=False,n=n,k=k)
        result[args[0]]=d[key]
    assert q==97 and result
    return result

def rewrite(p,idx,lane=False):
    nt="constexpr int NT=BN/8;"
    assert "int BN=16;"in p and p.count("uint4 ww[NT];")==2
    start=p.rindex("    uint4 ww[NT];")
    split=p.index("    #pragma clang loop unroll(full)\n    for(int g=0;g<4;g++){",start)
    end=p.index("                simdgroup_matrix<half,8,8> wt;",split)
    cursor=p.index("                uint val=",split)
    parts=p[cursor:end]
    assert parts.count("float2 w=")==1
    code=r"""
constexpr int NT=2,BN=16;
const uint l=thread_index_in_simdgroup;
const uint item=thread_position_in_grid.x/32;
const uint kk=(item%(K/128))*128,start=item/(K/128)*BN;
const uint r=((l>>2)&4u)|((l>>1)&3u);
const uint c=((l>>1)&4u)|((l&1u)*2u);
"""+p[start:split]+r"""
#pragma clang loop unroll(full)
for(int t=0;t<NT;t++){
    for(int g=0;g<4;g++){
        uint4 packet;
        #pragma clang loop unroll(full)
        for(int b=0;b<4;b++){
"""+parts+r"""
            packet[b]=as_type<uint>(half2(w));
        }
        DEST[(item*NT+t)*128+g*32+l]=packet;
    }
}
"""
    base="((start/BN)*(K/128)+kk/128)"
    fragment=p[split:cursor]
    at=fragment.index("        vec<T,4> xx[MT][2];")
    fragment=fragment[:at]+"""
        uint4 ww[NT];
        #pragma clang loop unroll(full)
        for(int t=0;t<NT;t++)ww[t]=D16[("""+base+"""*NT+t)*128+g*32+l];
"""+fragment[at:]
    p=p[:start]+fragment+"                half2 w=as_type<half2>(ww[t][g*0+b]);\n"+p[end:]
    p=extend(p,"uint4","D16",idx)
    return code,p
def use(g,weights):
    pre=fork(g)
    done=[];mapped={}
    for i,(name,w,h,t,args) in enumerate(g.launches):
        if not name.startswith("q_")or args[1]not in weights:continue
        entry=weights[args[1]]
        z=entry["buffer"];n=entry["n"];k=entry["k"]
        if name not in mapped:
            code,p=rewrite(g.sources[name],len(args))
            alias=name+"_warm"
            g.sources[alias]=once(p,"void "+name+"(","void "+alias+"(")
            mapped[name]=(alias,code)
        alias,code=mapped[name]
        if not entry["ready"]:
            pre.add("form_"+name,"uint W,uint4* DEST",code,[args[1],z],
                    (n//16)*(k//128)*32,128 if (n//16)*(k//128)%4==0 else 32,N=n,K=k)
            done.append(entry)
        g.launches[i]=(alias,w,h,t,[*args,z])
    if done:
        pre.compile()
        g.cache_build_ms=pre.run()
        for d in done:d["ready"]=True
    g.cache_bytes=sum(g.sizes[z["buffer"]]for z in weights.values())
