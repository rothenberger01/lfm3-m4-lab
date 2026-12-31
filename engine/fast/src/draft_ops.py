"""MSL bodies for the DFlash2 graph. FP16 inputs here are draft-only tensors."""
# The target has written taps in BF16, in verified tree row order.
TAPS=r"""
uint t=thread_position_in_grid.x;
uint row=t/2560;
uint src=CTL[10+min(row,max(1u,CTL[2])-1)];
if(row<CTL[2])
    *(device half4*)(X+4*t)=half4(float4(*(device const vec<T,4>*)(F+10240*src+4*(t%2560))));
else *(device half4*)(X+4*t)=half4(0);
"""
NORM=r"""
uint t=thread_position_in_grid.x;
uint row=t/512, ch=t%512;
uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
half4 a=*(device const half4*)(H+4*t);
if constexpr(RES){
    half4 x=*(device const half4*)(Y+4*t);
    half4 prev=row?*(device const half4*)(Y+4*t-2048):half4(0);
    half d0=DYN[row*512+256+ch/4],d1=DYN[row*512+384+ch/4];
    half4 w0=*(device const half4*)(BASE+4096+4*ch)+d0;
    half4 w1=*(device const half4*)(BASE+6144+4*ch)+d1;
    a+=w0*x+w1*prev;
    *(device half4*)(H+4*t)=a;
}
float4 v=float4(a);
float sum=simd_sum(dot(v,v));
threadgroup float sm[16];
if(!lane)sm[sg]=sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv=precise::rsqrt(simd_sum(lane<16?sm[lane]:0.f)*(1.f/2048.f)+1e-5f);
*(device half4*)(X+4*t)=half4(v*inv)*(*(device const half4*)(NORM+4*ch));
"""
PRE=r"""
uint t=thread_position_in_grid.x;
uint row=t/512,ch=t%512;
half4 a=*(device const half4*)(X+4*t);
half4 prev=row?*(device const half4*)(X+4*t-2048):half4(0);
half4 w0=*(device const half4*)(BASE+4*ch)+DYN[row*512+ch/4];
half4 w1=*(device const half4*)(BASE+2048+4*ch)+DYN[row*512+128+ch/4];
*(device half4*)(Y+4*t)=w0*a+w1*prev;
"""
GATED=r"""
uint t=thread_position_in_grid.x;
uint idx=(t/1536)*12288+4*(t%1536);
half4 a=*(device const half4*)(GU+idx);
half4 b=*(device const half4*)(GU+idx+6144);
*(device half4*)(FF+4*t)=(a*half4(1.f/(1.f+fast::exp(-float4(a)))))*b;
"""
TOKENS=r"""
uint t=thread_position_in_grid.x;
uint row=t/512,ch=t%512;
uint token=row?124893u:CTL[3];
uint start=token*2048+4*ch;
uint w=W[start/8]>>(16*(ch&1));
T s=S[start/64], b=B[start/64];
half4 h;
#pragma clang loop unroll(full)
for(int j=0;j<4;j++){
    uchar q=uchar((w>>(4*j))&15u);
    h[j]=half(float(T(s*q+b)));
}
*(device half4*)(H+4*t)=h;
"""
# This single shader handles both prompt feature K/V and dynamic Q/K/V.
# Temporary mask rows never become history. Repeating pre-RoPE K and V
# reconstitutes the trained block width at the cost of the shorter query.
POSITIONS=r"""
uint t=thread_position_in_grid.x;
uint lane=thread_index_in_simdgroup;
uint pair=t/32;
uint row=pair/20, h=pair%20, f=lane*4;
if constexpr(CONTEXT) {
    if(row>=CTL[2])return;
}
bool is_q=!CONTEXT && h<16;
if(is_q && row>=WIDTH)return;
uint layer=CONTEXT?h/4:0;
uint index=CONTEXT?h%4:h-16;
uint src=CONTEXT ? row*5120+layer*1024+(h%4)*128+f :
                   min(uint(WIDTH-1),row)*3072+h*128+f;
uint pos=CONTEXT?CTL[0]-CTL[2]+row:CTL[0]+row;
float4 raw=float4(*(device const half4*)(Y+src));
half4 w=*(device const half4*)((is_q?WQ:WK)+layer*128+f);
float inv=precise::rsqrt(simd_sum(dot(raw,raw))*(1.f/128.f)+1.e-5f);
float4 u=float4(half4(raw*inv)*w);
float4 z=simd_shuffle_xor(u,16u);
float4 freq=*(device const float4*)(FREQ+(f&63u));
float4 theta=float(pos)*freq;
half4 out=half4(u*fast::cos(theta)+(lane<16?-z:z)*fast::sin(theta));
if(is_q){
    *(device half4*)(Q+(row*16+h)*128+f)=out;
} else {
    uint dst=((layer*4+index)*CAP+pos)*128+f;
    *(device half4*)(KEY+dst)=out;
    *(device half4*)(VALUE+dst)=*(device const half4*)(Y+src+512);
}
"""
# Output path maps in the exact layout expected by attention and tree7.
MAP=r"""
if(lane<=N) {
    Tokens[lane]=uint(token);
    Parents[lane]=parent;
    Pos[lane]=CTL[0]+depth;
    uint base=lane*(N+2);
    A[base]=depth+1;
    uint bits=path;
    for (uint k=0;k<=depth;k++){
        A[base+1+k]=ctz(bits);
        bits&=bits-1;
    }
    uint hist=5u;
    for(int k=6;k>=0;k--){
        uint value;
        if(path){
            uint last=31u-clz(path);
            value=6+last;
            path^=1u<<last;
        } else value=hist--;
        P[lane*7+k]=value;
    }
}
"""


# An outlier in DFlash2's last FFN residual can exceed 65504 even
# though the inputs, the output of RMSNorm and the teacher are finite.
# Rescue only overflowing lanes, preserving all ordinary FP16 operations.
# The normalization uses the *unsaturated* sum. H is unused after the
# final residual; bound its half-precision representation in case a
# diagnostic reads it. This shader never sees the main model's weights.
RESCUE = r"""
uint t=thread_position_in_grid.x;
uint row=t/512, ch=t%512;
uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
half4 a=*(device const half4*)(H+4*t);
half4 x=*(device const half4*)(Y+4*t);
half4 prev=row?*(device const half4*)(Y+4*t-2048):half4(0);
half d0=DYN[row*512+256+ch/4],d1=DYN[row*512+384+ch/4];
half4 w0=*(device const half4*)(BASE+4096+4*ch)+d0;
half4 w1=*(device const half4*)(BASE+6144+4*ch)+d1;
float4 v;
if constexpr (WIDE) {
    v=float4(a)+(float4(w0)*float4(x)+float4(w1)*float4(prev));
} else {
    half4 fast=a+(w0*x+w1*prev);
    v=float4(fast);
    if(!all(isfinite(v))) {
        float4 wide=float4(a)+(float4(w0)*float4(x)+float4(w1)*float4(prev));
        v=select(wide,v,isfinite(v));
    }
}
v=select(float4(0.0f),v,isfinite(v));
*(device half4*)(H+4*t)=half4(clamp(v,-65504.0f,65504.0f));
""" + NORM[NORM.index("float sum=simd_sum"):]


def safe_selection(tile,merge):
    """Assign unusable proposals the lowest finite score in both scans."""
    for j in ("p","j"):
        word=f"float(X[row * V + {j}])"
        score=f"(isfinite({word}) ? {word} : -65504.0f)"
        tile=tile.replace(word,score)
        merge=merge.replace(word,score)
    return tile,merge
