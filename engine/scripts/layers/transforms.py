"""Isolated, reversible patches to one archived Metal projection at a time."""
import re
from machinery import add,ensure
def once(s,a,b):
    assert s.count(a)==1,(s[:45],a,s.count(a))
    return s.replace(a,b)
def between(s,a,b,replacement,start=0):
    i=s.index(a,start);j=s.index(b,i+len(a))
    return s[:i]+replacement+s[j:]
def newtypes(p,t):
    wf={"h":"half","b":"bfloat","f":"float"}[t[0]]
    xf={"h":"half","b":"bfloat","f":"float"}[t[1]]
    assert xf!="half"
    if "using QF=" in p:
        return once(p,"using QF=half; using XF=bfloat;",f"using QF={wf}; using XF={xf};")
    if "using Weight="not in p:
        p=once(p,"Mat x[2],w[2][2];","Input x[2]; Weight w[2][2];")
        p=once(p,"Mat sub;","Input sub;")
        p=once(p,"using B4","using Weight=simdgroup_matrix<float,8,8>;\nusing Input=simdgroup_matrix<float,8,8>;\nusing B4")
    p=once(p,"using Weight=simdgroup_matrix<float","using Weight=simdgroup_matrix<"+wf)
    p=once(p,"using Input=simdgroup_matrix<float","using Input=simdgroup_matrix<"+xf)
    p=p.replace("float(q.",wf+"(q.").replace("float(v[2*",xf+"(v[2*")
    p=p.replace(": float(0)",": "+xf+"(0)").replace("] : 0.0f;","] : "+xf+"(0);")
    return p

def splitreduce(g,p,line,new,style,n,gated):
    """Keep the 8 ordered independent K stripes, varying GPU scheduling."""
    name,width,height,t,buf=line
    assert (width,height,t)==(n//16*256,1,256)
    chunk=int(style[1])
    tmp=ensure(g,"partials",960*8*32*16)
    p=once(p,"device T* Y [[buffer(4)]]","device float4* Y [[buffer(4)]]")
    order="tile=gid/8, sg=gid%8" if style[0]=="p" else "tile=gid%(N/16), sg=gid/(N/16)"
    p=between(p,"const uint l=thread_index_in_simdgroup","const uint fr=",
        f"""const uint l=thread_index_in_simdgroup, gid=threadgroup_position_in_grid.x*{chunk}+simdgroup_index_in_threadgroup;
const uint {order},first=tile*16;
""")
    end=p[p.index("float2 y[2]={v.xy,v.zw};"):].rstrip()[:-1]
    p=p[:p.index("if constexpr (RED==3) red")]+"Y[(tile*8+sg)*32+l]=packed;\n}\n"
    p=once(p,"threadgroup float4 red[32][9];","")
    a=list(buf);a[4]=tmp
    add(g,(name,width,height,32*chunk,a),p,new)
    g.add("combine_"+name,"float4 X,T* Y","""
using B2=vec<T,2>;
const uint pos=thread_position_in_grid.x, idx=pos%32, first=pos/32*16;
const uint r=((idx>>2)&4u)|((idx>>1)&3u);
const uint c=((idx>>1)&4u)|((idx&1u)*2u);
const uint column=0;
{
float4 a[8];
#pragma clang loop unroll(full)
for (uint i=0;i<8;i++) a[i]=X[(pos/32*8+i)*32+idx];
float4 v=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
"""+end,[tmp,buf[4]],n*2,128 if n%64==0 else 32,N=n,GATED=bool(gated),LEFT=False)

def emit(g,b,j,label,x,y):
    if label.startswith(("raw_","res_")):
        from raw24 import emit_raw
        return emit_raw(g,b,j,label,x,y)
    s,sw,sh,st,sb=b.launches[j]
    sb=list(sb)
    name,w,h,t,bb=b.launches[j+1]
    buf=list(bb);buf[4]=y
    a=b.sources[s];p=b.sources[name]
    n,k,gated=map(int,name.split("_")[2:5])
    split=None
    assert re.fullmatch("[a-zA-Z0-9_]+",label)
    new=name+"_L"+label if label!="ref" else None
    for flag in label.split("_"):
        if flag=="ref":continue
        elif re.fullmatch("r[0123]",flag):p=once(p,"int RED=1;","int RED="+flag[1]+";")
        elif re.fullmatch("[pz][1248]",flag):split=flag
        elif re.fullmatch("[hfb][fb]",flag):p=newtypes(p,flag)
        elif flag in ("vector","vsum","bits","small","straight"):
            from sig24 import sigma
            a=sigma(a,flag)
        elif flag.startswith("tg") and flag[2:].isdigit():
            st=int(flag[2:])
            assert sw%st==0 and st%32==0
        elif flag in ("lead","guard","resupply","all"):
            from pipeline24 import anticipatory
            p=anticipatory(p,flag)
        elif re.fullmatch("g[0-9]+",flag):
            from pipeline24 import sharded
            p,w,t=sharded(p,n,w,t,flag)
        elif flag=="slim":
            from pipeline24 import narrow
            p=narrow(p,n);w*=2
        elif flag in ("edges","hoist"):
            from stripe24 import right_angle
            a,p=right_angle(g,a,p,sb,buf,flag)
        elif flag in ("early","halves"):
            from stripe24 import early
            a,p=early(b,s,k,a,p,flag)
        elif flag=="short":
            from stripe24 import short
            p=short(p)
        elif flag in ("tile","lane","wave","column","adj"):
            from layout24 import relayout
            p=relayout(g,p,buf,n,k,flag)
        elif flag in ("pairs","codes"):
            from layout24 import change_codeblock
            p=change_codeblock(g,b,p,buf,n,k,flag)
            if flag=="codes":new+="_"+str(g.aux.get(("base",buf[0]),0))
        elif flag in ("raw","full4","simple"):
            if flag=='raw':
                a=once(a,"RAW_CODE=false","RAW_CODE=true");p=once(p,"RAW_CODE=false","RAW_CODE=true")
            else:
                a=once(a,"TRIPLE=true","TRIPLE=false");p=once(p,"TRIPLE=true","TRIPLE=false")
                if flag=="full4":p=once(p,"if (!plan)","if (false)")
        elif flag=="full":
            p=once(p,"unroll(disable)","unroll(full)")
        elif flag in ("u2","u3","u4","u5"):
            p=once(p,"unroll(disable)","unroll_count("+flag[1]+")")
        else:raise ValueError(flag)
    add(g,(s,sw,sh,st,[x,*sb[1:]]),a,s+"_L"+label if a!=b.sources[s] else None)
    line=(name,w,h,t,buf)
    if split:splitreduce(g,p,line,new,split,n,gated)
    else:add(g,line,p,new)
