"""Guarded wide verifier. Switch operand width only for representable W tiles.
No weight, activation, sum or actual replay is read from a benchmark file.
All tests are done on unique input weights at model setup, then cached in RAM.
"""
from setup_model import np
from transforms import once,between
import re

def exceptions(g,args,n,k,bn):
    cache=g.precision_cache
    key=(args[1],n,k)
    if key not in cache:
        j=k//64
        w=g.view(args[1],np.uint32,(n,j,8))
        s,b=[(g.view(a,np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(n,j)for a in args[2:4]]
        exp=np.arange(0,32,4,dtype=np.uint32)
        bad=np.zeros((n,j),bool)
        q=np.arange(16,dtype=np.float32)
        for block in range(0,n,1024):
            ids=slice(block,block+1024)
            scale=s[ids];off=b[ids]
            d=scale[:,:,None]*q+off[:,:,None]
            assert np.isfinite(d).all()
            # Match the fma layout in the original shader, including the 1024 offset.
            assert np.array_equal(d,(q+1024.)*scale[:,:,None]+(off-1024.*scale)[:,:,None])
            risk=d!=d.astype(np.float16).astype(np.float32)
            y,x=np.nonzero(risk.any(axis=2))
            if len(y):
                codes=((w[ids][y,x,:,None]>>exp)&15).reshape(-1,64)
                bad[y+block,x]=np.take_along_axis(risk[y,x],codes,axis=1).any(axis=1)
        cache[key]=bad.reshape(-1,8,k//128,2).any(axis=(1,3))
    mask=cache[key].reshape(n//bn,bn//8,k//128).any(axis=1)
    return np.ascontiguousarray(mask,dtype=np.uint8)
def typed(p,xt=True):
    if xt:
        p=once(p,"Tile xt[MT];","simdgroup_matrix<bfloat,8,8> xt[MT];")
        p=p.replace("]=float(xx[","]=bfloat(xx[")
    return once(p,"Tile wt;","simdgroup_matrix<half,8,8> wt;")
def protect(g,mode,skiphead=False):
    m0=0;count=0
    for i,(name,w,h,t,buf)in enumerate(g.launches):
        if not name.startswith("q_") or (skiphead and "128000"in name):continue
        p=g.sources[name]
        n,k=map(int,name.split("_")[1:])
        bn=int(re.search("constexpr int BN=(\\d+);",p)[1])
        a=exceptions(g,buf,n,k,bn)
        assert a.shape==(n//bn,k//128)
        # Only a 1-byte eligibility flag per tile. Reused across all 8..128 rows.
        m0+=int(a.sum());count+=a.size
        dst=g.bytes(a.nbytes,a)
        g.launches[i]=(name,w,h,t,[*buf,dst])
    g.flag_count=(m0,count)
    for name,p in list(g.sources.items()):
        if not name.startswith("q_")or (skiphead and "128000"in name):continue
        pos=p.index("){\n")
        p=p[:pos]+", device const uchar* RISK [[buffer(8)]]"+p[pos:]
        mark="for (uint kk=sg*128;kk<K;kk+=128*SP){"
        check="\n    const bool wide=bool(RISK[start/BN*(K/128)+kk/128]);\n"
        p=once(p,mark,mark+check)
        if mode in ("outer","preserve"):
            start=p.index("    uint4 ww[NT];")
            end=p.index("\n}\nthreadgroup float2 partial",start)
            core=p[start:end]
            p=p[:start]+"    if(wide){\n"+core+"\n    }else{\n"+typed(core,mode=="outer")+"\n    }"+p[end:]
        elif mode in ("mixed","pure","both16"):
            # Keep the fast path and the wide path in the same K loop.
            if mode!="pure":
                p=once(p,"Tile xt[MT];","simdgroup_matrix<bfloat,8,8> xt[MT];")
                p=p.replace("]=float(xx[","]=bfloat(xx[")
            start=p.index("                Tile wt;")
            end=p.index("\n            }\n",start)
            body=p[start:end]
            p=p[:start]+"                if(wide){\n"+body+"\n                }else{\n"+typed(body,False)+"\n                }\n"+p[end:]
        else:raise ValueError(mode)
        g.sources[name]=p
