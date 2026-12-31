"""Kernels not needed by the standalone MLX version."""
# CTL: current absolute position, rotation, committed row count, unused,
# [six convolution history slots], [M accepted row indices].
COMMIT=r"""
const uint i=thread_position_in_grid.x;
const uint n=CTL[2];
if(!n) return;
using B4=vec<T,4>;
if(i < 13*512) {
    uint layer=i/512, ch=(i%512)*4;
    device T *a=CONV+layer*(6+M)*2048+ch;
    #pragma clang loop unroll(full)
    for (uint j=0;j<6;j++)
        *(device B4*)(a+2048*j)=*(device B4*)(a+2048*CTL[4+j]);
} else {
    uint col=i-13*512, head=col/32, ch=4*(col%32);
    uint offset=(head*CAP+CTL[0]-n)*128+ch;
    // Source indices are increasing and never smaller than their destinations.
    for (uint j=0;j<n;j++) {
        uint dst=offset+128*j, src=offset+128*CTL[10+j];
        if (src!=dst) {
            *(device B4*)(KC+dst)=*(device B4*)(KC+src);
            *(device B4*)(VC+dst)=*(device B4*)(VC+src);
        }
    }
}
"""
EMBED=r"""
uint t=thread_position_in_grid.x;
uint row=t/512, g=t%512, k=g*4;
uint start=IDS[row]*2048+k;
uint w=(W[start/8]>>((k&4u)*4u));
T scale=S[start/64], bias=B[start/64];
using B4=vec<T,4>;
B4 a;
float s=0;
#pragma clang loop unroll(full)
for(int j=0;j<4;j++){
    uchar d=uchar((w>>(4*j))&15u);
    a[j]=scale*d+bias;
    s+=float(a[j])*float(a[j]);
}
*(device B4*)(H+t*4)=a;
uint lane=thread_index_in_simdgroup;
uint sg=simdgroup_index_in_threadgroup;
threadgroup float partial[16];
s=simd_sum(s);
if(!lane)partial[sg]=s;
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv=precise::rsqrt(simd_sum(lane<16?partial[lane]:0.f)*(1.f/2048.f)+1e-5f);
*(device B4*)(X+t*4)=B4(float4(a)*inv)*(*(device const B4*)(PRE+k));
"""
RMS=r"""
uint row=threadgroup_position_in_grid.x;
uint l=thread_index_in_simdgroup;
uint sg=simdgroup_index_in_threadgroup;
float s=0;
for(uint i=(sg*32+l)*4;i<K;i+=1024){
    float4 x=float4(*(device const vec<T,4>*)(X+row*K+i));
    s+=dot(x,x);
}
threadgroup float sums[8];
s=simd_sum(s);
if(!l)sums[sg]=s;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(!sg) {
    float m=simd_sum(l<8?sums[l]:0.f);
    if(!l) XR[row]=sqrt(m*(1.f/K));
}
"""
SWIGLU=r"""
uint t=thread_position_in_grid.x;
uint idx=(t/7680)*15360+t%7680;
T g=A[idx], up=A[idx+7680];
T ex=T(metal::precise::exp(metal::abs(float(g))));
const auto tail=1/(1+ex);
T sig=(g<0) ? tail : 1-tail;
Y[t]=(g*sig)*up;
"""
MAXIMUM=r"""
uint row=threadgroup_position_in_grid.x;
uint l=thread_index_in_simdgroup;
uint sg=simdgroup_index_in_threadgroup;
uint t=sg*32+l;
float best=-INFINITY;
uint idx=0;
#pragma clang loop unroll(disable)
for(uint i=t;i<128000;i+=512){
    float a=float(A[row*128000+i]);
    // A non-finite score invalidates the fast raw-argmax certificate.
    // Raise a sentinel maximum and defer the whole submission to MLX.
    a=isfinite(a)?a:INFINITY;
    idx=(a>best)?i:idx;
    best=max(a,best);
}
float m=simd_max(best);
uint n=simd_min(best==m?idx:128000u);
threadgroup float vals[16];
threadgroup uint loc[16];
if(l==0){vals[sg]=m;loc[sg]=n;}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(!sg){
    float b=l<16?vals[l]:-INFINITY;
    float peak=simd_max(b);
    uint win=simd_min(l<16 && b==peak?loc[l]:128000u);
    if(!l){OUT[row]=win;HIGH[row]=peak;}
}
"""


def compact_embedding(draft=False,split=False):
    """Look up a token in the very same packed allocation used by the output projection."""
    if draft:
        from draft_ops import TOKENS
        raw=TOKENS
    else:
        raw=EMBED.replace("uint start=IDS[row]*2048+k;","uint token=IDS[row];\nuint start=token*2048+k;")
    prefix=raw[:raw.index("uint start=")]
    rest=raw[raw.index("half4 h;" if draft else "using B4="):]
    packed=r"""
uint k4=CHUNK*4;
uint r=token%8,tile=token/8;
uint block=(tile/(STREAM?2:1))*32+(k4/64);
uint loc=((r&4u)<<2)|((r&3u)<<1)|((k4&4u)<<1);
uint pos=block*(STREAM?128:64)+(STREAM?(tile&1u)*2u:0u)+loc*(STREAM?4:2)+((k4>>5)&1u);
uint meta=128000*256+block*(STREAM?16:8)+(STREAM?2*r+(tile&1u):r);
uint sb=P[meta];
T s=as_type<T>(ushort(sb)), b=as_type<T>(ushort(sb>>16));
uint shift=(k4>>3&3u)*4u;
uint a0=P[pos]>>shift, a1=P[pos+(STREAM?4:2)]>>shift;
uint w=(a0&15u)|((a0>>12)&240u)|((a1&15u)<<8)|((a1>>4)&0xf000u);
"""
    if split:
        from metal_graph import metal
        packed=metal("slice3_lookup")
    packed=packed.replace("CHUNK","ch" if draft else "g")
    if not draft:
        packed=packed.replace("T s=as_type","T qscale=as_type")
        rest=rest.replace("scale*d+bias","qscale*d+b")
    return prefix+packed+rest
