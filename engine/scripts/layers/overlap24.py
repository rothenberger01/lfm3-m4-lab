"""Let groups prepare W2 while other groups are still computing W13.
Per workgroup compute a self-contained slice of columns. Missing rows of
different upstream blocks are NEVER read. One group barrier before local sigma.
"""
from transforms import once,between
from machinery import add,ensure
import re

def make(p,a,groups,tiles,strategy):
    import w13_grove
    # 8 N16 tiles generate exactly 64 gated outputs. All rows are present.
    assert tiles==8 and groups in (1,2,4) and "GATED=true;" in p
    p=w13_grove.shader(p,groups,tiles,1)
    left=p.index("    float2 y[2]={v.xy,v.zw};")
    end=p.index("                Y[target]=(gate*sig)*up;",left)
    p=p[:end]+"""                X[(c+j)*64+((first/2)%64)+r]=(gate*sig)*up;
            }
        }
    }
}
"""
    # For this shader W13 uses LEFT=false; remove dead branch containing global stores.
    p=once(p,"device T* Y [[buffer(4)]]","device T* XP2 [[buffer(4)]]")
    p=once(p,"device const ushort* C [[buffer(5)]]",
    "device const ushort* C [[buffer(5)]], device float* SS2 [[buffer(6)]], device uint* MM2 [[buffer(7)]]")
    p=once(p,"float4 value=float4(0.0f);","threadgroup T X[512];\nfloat4 value=float4(0.0f);")
    a=a.split("){\n",1)[1].rsplit("}",1)[0]
    a=once(a,"const uint i=thread_position_in_grid.x, l=i&31u, block=i>>5;","const uint block=threadgroup_position_in_grid.x;")
    a=once(a,"token*K+block*64+part*16","token*64+part*16")
    a=once(a,"X+fc*K+block*64+pair*32","X+fc*64+pair*32")
    a=a.replace("a[K]","a[64]").replace("a[K+8]","a[64+8]").replace("device ","threadgroup ")
    a=a.replace("*((threadgroup uint4*)(XP","*((device uint4*)(XP2").replace("SUMS[","SS2[").replace("MASK[","MM2[")
    a=once(a,"constexpr int K=7680;","")
    return p+"threadgroup_barrier(mem_flags::mem_threadgroup);\nif(sg==0u){\n"+a+"\n}\n}\n"

def overlap(g,how):
    old=g.launches;g.launches=[]
    mapping={}
    i=0;total=0
    while i<len(old):
        mapping[i]=len(g.launches)
        n,w,h,t,b=old[i]
        if not n.startswith("q_envelope_15360_"):
            g.launches.append(old[i]);i+=1;continue
        s,sw,sh,st,sb=old[i+1]
        assert len(b)==6 and len(sb)==4 and s.startswith("sigma_triple_7680") and b[4]==sb[0]
        # Original graph reuses one set of buffers for W13 inputs and W2
        # inputs. They now overlap in time, so reserve a disjoint second set.
        later=[ensure(g,"after13_"+str(idx),g.sizes[idx]) for idx in sb[1:]]
        assert not set(later).intersection(b[1:4])
        q,w2,h2,t2,qb=old[i+2]
        assert q.startswith("q_triple_2048_7680_") and qb[1:4]==sb[1:]
        old[i+2]=(q,w2,h2,t2,[qb[0],*later,*qb[4:]])
        sb=[sb[0],*later]
        groups=int(how)
        name=n+"_overlap_"+str(groups)
        p=make(g.sources[n],g.sources[s],groups,8,0)
        threads=groups*8*32
        add(g,(n,120*threads,1,threads,[*b[:4],sb[1],b[5],*sb[2:]]),p,name)
        mapping[i+1]=len(g.launches)
        total+=1;i+=2
    assert total==24
    mapping[len(old)]=len(g.launches)
    g.names={n:mapping[v] for n,v in g.names.items()}
