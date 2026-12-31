"""Prepare K128 operands for a matrix SIMD group, with an exact raw replay path.
A W packet is only a permutation of 16-bit Q4 segments, without extra arithmetic."""
import re
from setup_model import np
from transforms import once,between
from machinery import ensure
def matrix(g,i,n,k):
    memo=g.__dict__.setdefault("packets",{})
    if i in memo:return memo[i]
    rows=g.view(i,np.uint16,(n//8,8,k//128,4,8))
    out=np.empty((n//8,k//128,32,8),np.uint16)
    l=np.arange(32);r=((l>>2)&4)|((l>>1)&3);c=((l>>2)&2)|(l&1)
    dest=(r*4+c)[:,None]*8+np.array([0,4,1,5,2,6,3,7])[None,:]
    assert np.array_equal(np.sort(dest.ravel()),np.arange(256))
    for p in range(0,n//8,256):
        x=rows[p:p+256].transpose(0,2,1,3,4).reshape(-1,k//128,256)
        out[p:p+256]=x[:,:,dest]
    memo[i]=g.bytes(out.nbytes,out)
    return memo[i]
def attach_packed(b):
    for name,_,_,_,buf in b.launches:
        if name.startswith("q_"):
            n,k=map(int,name.split("_")[1:])
            matrix(b,buf[1],n,k)
COPY=r"""
const uint id=thread_position_in_grid.x;
const uint l=id%32, j=(id/32)%4, tile=id/128;
const uint r=((l>>2)&4u)|((l>>1)&3u);
const uint c=((l>>1)&4u)|((l&1u)*2u);
const uint tok=tile%MT*8+c, col=tile/MT*128+r*16+4*j;
uint4 p=uint4(0);
if(tok<M)p.xy=*(device const uint2*)(X+tok*K+col);
if(tok+1<M)p.zw=*(device const uint2*)(X+(tok+1)*K+col);
XX[id]=p;
"""
def extend(p,ty,who,idx):
    at=p.index("){\n")
    return p[:at]+f", device const {ty}* {who} [[buffer({idx})]]"+p[at:]
def pack(g,m,tag):
    xpack=tag in ("xpack","both")
    wpack=tag in ("tiled","both")
    assert xpack or wpack
    if xpack:
        mt=(m+7)//8
        xp=ensure(g,"XPraw",mt*8*7680*2)
    old=g.launches;g.launches=[];mapping={};done=set()
    for idx,line in enumerate(old):
        mapping[idx]=len(g.launches)
        name,w,h,t,buf=line
        if not name.startswith("q_"):
            g.launches.append(line);continue
        n,k=map(int,name.split("_")[1:])
        p=g.sources[name];args=list(buf)
        if wpack:
            if name not in done:
                p=extend(p,"uint4","Z24",len(args))
                assert p.count("uint4 u=*(device const uint4*)(W+")==p.count("uint4 ww[NT]")
                p=re.sub(r"uint4 u=\*\(device const uint4\*\)\(W\+.+?\n        sc\[t\]=",
                       "ww[t]=Z24[((n/8)*(K/128)+kk/128)*32+l];\n        sc[t]=",p,flags=re.S)
            args.append(matrix(g,buf[1],n,k))
        if xpack:
            if name not in done:
                p=extend(p,"uint4","XX24",len(args))
                left="for(int m=0;m<MT;m++)\n            for(int j=0;j<2;j++){"
                repl="""for(int m=0;m<MT;m++){
                uint4 zz=XX24[((kk/128*MT+m)*4+g)*32+l];
                xx[m][0]=as_type<vec<T,4>>(zz.xy);
                xx[m][1]=as_type<vec<T,4>>(zz.zw);
            }
"""
                assert p.count(left)==p.count("uint4 ww[NT]")>0
                while left in p:p=between(p,left,"        #pragma clang loop unroll(full)\n        for(int b=0;",repl)
            g.add(f"loadx24_{k}","T X,uint4* XX",COPY,[buf[0],xp],k*mt,128,K=k,M=m,MT=mt)
            args.append(xp)
        g.sources[name]=p;done.add(name)
        g.launches.append((name,w,h,t,args))
    mapping[len(old)]=len(g.launches)
    g.names={k:mapping[j]for k,j in g.names.items()}

def fuseup(g,m):
    """Pair gate/up projections in one threadgroup. Rebuild the tile flag for
    the nonadjacent rows. Preserve the two BF16 roundings and the precise exp."""
    key="q_15360_2048"; n,k=15360,2048
    if key not in g.sources:return
    old=g.launches;g.launches=[];maps={}
    p=g.sources[key]
    assert "int BN=16;"in p and p.count("uint n=start+8*t+r;")==p.count("uint4 ww[NT]")>0
    for i,(name,w,h,t,args) in enumerate(old):
        maps[i]=len(g.launches)
        if name=="swiglu":
            assert old[i-1][0]==key
            continue
        if name==key:
            assert old[i+1][0]=="swiglu" and args[6]==old[i+1][4][0] and "RISK" in p
            args=list(args)
            args[6]=old[i+1][4][1]
            v=g.precision_cache[(args[1],n,k)]
            mask=np.ascontiguousarray(v.reshape(2,n//16,k//128).any(axis=0),dtype=np.uint8)
            assert mask.nbytes==g.sizes[args[8]]
            g.view(args[8],np.uint8)[:]=mask.ravel()
        g.launches.append((name,w,h,t,args))
    maps[len(old)]=len(g.launches)
    g.names={k:maps[i]for k,i in g.names.items()}
    p=p.replace("uint n=start+8*t+r;","uint n=start/2+(N/2)*t+r;")
    p=once(p,"uint ch=start+t*8+","uint ch=start/2+(N/2)*t+")
    p=between(p,"for(uint block=0;block<JOBS;","        uint t=job/",r"""for(uint block=0;block<JOBS/2;block+=SP*32){
    uint adj=block+sg*32+l;
    if(adj<JOBS/2) {
        T gate_val=0;
        #pragma clang loop unroll(full)
        for(uint which=0;which<2;which++) {
            uint job=adj+which*(JOBS/2);
""")
    p=once(p,"        if(tok<M)Y[tok*N+ch]=T(v);",r"""
            if(!which)gate_val=T(v);
            else if(tok<M) {
                T g=gate_val,up=T(v);
                T ex=T(metal::precise::exp(metal::abs(float(g))));
                const auto tail=1/(1+ex);
                T sig=(g<0) ? tail : 1-tail;
                Y[tok*(N/2)+ch-N/2]=(g*sig)*up;
            }
        }""")
    g.sources[key]=p
