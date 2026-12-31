"""Read the existing Q4 planar codes *directly*, retaining exact-order scalar replay.
The accumulator follows K=0,8,...,120 in each stripe, hence X has to be
permuted as well. No additional permanent copy of the weights is made."""
from setup_model import np
from machinery import ensure
from precision24 import exceptions
from types import SimpleNamespace
from transforms import once,between
def flags(g,src,w,n,k):
    from metal_graph import bits
    assert g.sizes[src]==n*(k//64)*36
    raw=[bits(u)for u in w]
    cache=g.__dict__.setdefault("precision_cache",{})
    def view(a,t,shape=-1):
        return raw[0 if a==src else a].view(t).reshape(shape)
    assert src not in (1,2)
    exceptions(SimpleNamespace(precision_cache=cache,view=view),[None,src,1,2],n,k,8)

PACK=r"""
const uint id=thread_position_in_grid.x;
const uint l=id%32, group=id/32;
const uint r=((l>>2)&4u)|((l>>1)&3u);
const uint c=((l>>1)&4u)|((l&1u)*2u);
const uint at=c*K+group*32+r;
vec<T,4> a,b;
#pragma clang loop unroll(full)
for(uint i=0;i<4;i++){
    a[i]=X[at+i*8];b[i]=X[at+K+i*8];
}
XX[id]=uint4(as_type<uint2>(a),as_type<uint2>(b));
"""
READ=r"""    uint4 ww[NT]; float2 sc[NT],off[NT];
    #pragma clang loop unroll(full)
    for(int t=0;t<NT;t++){
        uint block=(start/8+t)*(K/64)+kk/64;
        uint2 a=*(device const uint2*)(W+block*64+2*l);
        uint2 b=*(device const uint2*)(W+(block+1)*64+2*l);
        ww[t]=uint4(a,b);
        uint2 sb=uint2(W[N*(K/8)+block*8+r],W[N*(K/8)+(block+1)*8+r]);
        sc[t]=as_type<float2>(sb<<16);
        off[t]=fma(float2(-1024.f),sc[t],as_type<float2>(sb&0xffff0000u));
    }
"""
REPAIR=r"""                    const uint block=(nr/8)*(K/64)+k/64;
                    const uint ri=nr%8;
                    const uint pos=block*64+2*((ri&4u)*4+(ri&3u)*2)+((k>>5)&1u);
                    const uint4 raw=uint4(W[pos],W[pos+2],W[pos+16],W[pos+18])>>((k>>1)&8u);
                    const uint4 a=(raw&15u)|((raw>>12)&240u);
                    const uint4 b=((raw>>4)&15u)|((raw>>16)&240u);
                    ushort4 u=ushort4(a.x|(a.y<<8),a.z|(a.w<<8),b.x|(b.y<<8),b.z|(b.w<<8));
                    uint sb=W[N*(K/8)+block*8+ri];
"""
def rearrange(g,n,k,packed=True):
    name=f"q_{n}_{k}"
    p=g.sources[name]
    assert "int M=8;" in p and "RISK" in p
    left="    uint4 ww[NT]; float sc[NT],off[NT];"
    stop="    #pragma clang loop unroll(full)\n    for(int g=0;g<4;g++){"
    assert p.count(left)==2
    while left in p:p=between(p,left,stop,READ)
    p=p.replace("float2(sc[t]),float2(off[t])","float2(sc[t][g/2]),float2(off[t][g/2])")
    if packed:
        from packet24 import extend
        xp=ensure(g,"xplane",8*7680*2)
        p=extend(p,"uint4","XX",9)
        sigma,q=g.launches
        g.launches=[sigma]
        g.add(f"plane_x_{k}","T X,uint4* XX",PACK,[q[-1][0],xp],k,128,K=k)
        g.launches.append((*q[:-1],[*q[-1],xp]))
        left="for(int m=0;m<MT;m++)\n            for(int j=0;j<2;j++){"
        repl="""for(int m=0;m<MT;m++){
            uint4 xxraw=XX[(kk/32+g)*32+l];
            xx[m][0]=as_type<vec<T,4>>(xxraw.xy);
            xx[m][1]=as_type<vec<T,4>>(xxraw.zw);
        }
"""
        assert p.count(left)==2
        while left in p:p=between(p,left,"        #pragma clang loop unroll(full)\n        for(int b=0;",repl)
    else:
        p=p.replace("xx[m][j]=tok<M ? *(device const vec<T,4>*)(X+tok*K+kk+r*16+4*g) : vec<T,4>(0);",
                    "for(uint u=0;u<4;u++)xx[m][j][u]=X[tok*K+kk+32*g+8*u+r];")
    p=once(p,"                    uint base=nr*K+k;","")
    p=once(p,"                    ushort4 u=*(device const ushort4*)(W+base/8);",REPAIR)
    p=once(p,"float(S[base/64])*dotp+sx*float(B[base/64])",
               "as_type<float>(sb<<16)*dotp+sx*as_type<float>(sb&0xffff0000u)")
    g.sources[name]=p
