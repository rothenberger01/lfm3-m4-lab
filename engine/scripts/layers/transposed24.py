"""Read the tied vocabulary directly. One SIMD lane reads one K coordinate
and two rows. Its XOR-2 neighbour exchanges the second coordinate so both
lanes can use the same MMA layout as the 24 internal blocks."""
from transforms import once
LOAD=r"""    uint4 ww[NT]; float2 sc[NT],off[NT];
    const uint oi=((c&4u)*4+(c&3u)*2+(r&4u)*2+((r>>1)&1u))+(r&1u)*2;
    #pragma clang loop unroll(full)
    for(uint s0=0;s0<2;s0++){
        const uint page=(start/16)*(K/64)+kk/64+s0;
        const uint4 me=*(device const uint4*)(W+page*128+4*oi);
        const uint4 peer=simd_shuffle_xor(me,2);
        const uint4 q=(r&1u)? ((peer>>16)|(me&0xffff0000u)) : ((me&0xffffu)|(peer<<16));
        ww[0][2*s0]=q.x;ww[0][2*s0+1]=q.y;
        ww[1][2*s0]=q.z;ww[1][2*s0+1]=q.w;
    }
    #pragma clang loop unroll(full)
    for(int t=0;t<NT;t++){
        const uint block=(start/8+t)*(K/64)+kk/64;
        uint2 sb=uint2(W[N*(K/8)+block*8+r],W[N*(K/8)+(block+1)*8+r]);
        sc[t]=as_type<float2>(sb<<16);
        off[t]=fma(float2(-1024.f),sc[t],as_type<float2>(sb&0xffff0000u));
    }
"""
REPLAY=r"""                    const uint block=(nr/8)*(K/64)+k/64;
                    const uint tag=((nr&4u)<<1)|((nr&2u)>>1);
                    const uint pos=((nr/16)*(K/64)+k/64)*128u+4u*tag+2u*((nr/8)&1u)+((k>>5)&1u);
                    const uint shift=(nr&1u)*16u+((k>>1)&8u);
                    uint2 raw=uint2(0);
                    #pragma clang loop unroll(full)
                    for(uint i=0;i<4;i++) {
                        uint2 both=uint2(W[pos+i*8],W[pos+64+i*8])>>shift;
                        raw|=((both&15u)|((both&240u)<<12))<<(i*4);
                    }
                    ushort4 u=ushort4(raw.x,raw.y,raw.x>>16,raw.y>>16);
                    uint sb=W[N*(K/8)+block*8+(nr%8)];
"""
def transpose(g,xp):
    name="q_128000_2048";p=g.sources[name]
    assert "int BN=16;"in p
    left="    uint4 ww[NT]; float sc[NT],off[NT];"
    stop="    #pragma clang loop unroll(full)\n    for(int g=0;g<4;g++){"
    assert p.count(left)==2
    parts=p.split(left)
    p=parts[0]+"".join(LOAD+t[t.index(stop):]for t in parts[1:])
    p=p.replace("float2(sc[t]),float2(off[t])","float2(sc[t][g/2]),float2(off[t][g/2])")
    if xp:
        key="loadx24_head";x=g.sources[key]
        g.sources[key]=x[:x.index("const uint tok=tile%MT*8+c")]+"""
const uint tok=tile%MT*8+c;
vec<T,4> aa=vec<T,4>(0),bb=vec<T,4>(0);
#pragma clang loop unroll(full)
for(uint u=0;u<4;u++){
    uint col=tile/MT*128+32*j+8*u+r;
    if(tok<M)aa[u]=X[tok*K+col];
    if(tok+1<M)bb[u]=X[(tok+1)*K+col];
}
XX[id]=uint4(as_type<uint2>(aa),as_type<uint2>(bb));
}
"""
    else:
        old="xx[m][j]=tok<M ? *(device const vec<T,4>*)(X+tok*K+kk+r*16+4*g) : vec<T,4>(0);"
        assert p.count(old)==2
        p=p.replace(old,"for(uint u=0;u<4;u++)xx[m][j][u]=tok<M ? X[tok*K+kk+32*g+8*u+r] : T(0);")
    p=once(p,"                    uint base=nr*K+k;","")
    p=once(p,"                    ushort4 u=*(device const ushort4*)(W+base/8);",REPLAY)
    p=once(p,"float(S[base/64])*dotp+sx*float(B[base/64])","as_type<float>(sb<<16)*dotp+sx*as_type<float>(sb&0xffff0000u)")
    g.sources[name]=p
