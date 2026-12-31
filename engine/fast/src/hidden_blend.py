"""A proposal-only residual correction using already accepted target states.

Only the two most recent states from the SAME request are retained. The CPU
does not examine those states or make any decision based on the new token.
"""
import numpy as np

BASIS=r"""
const uint n=CTL[2];
if(!n)return;
const uint band=threadgroup_position_in_grid.x;
const uint lane=thread_index_in_simdgroup,sub=simdgroup_index_in_threadgroup;
const uint ch=thread_index_in_threadgroup*4;
using B4=vec<T,4>;
const float4 weight=float4(*(device const B4*)(NORM+ch));
device half4* dst=(device half4*)(B+2048*band+ch);
if(n==1u)dst[3072]=dst[0];
threadgroup float totals[2][16];
#pragma clang loop unroll(full)
for (uint i=0;i<2;i++){
    if(i<n){
        uint row=CTL[9+n-i];
        const device B4* src=(device const B4*)(Taps+row*10240+ch);
        float4 a=band==5 ? float4(*(device const B4*)(Final+row*2048+ch)) : float4(src[band*512]);
        if(band)a-=float4(src[(band-1)*512]);
        a*=weight;
        float s=simd_sum(dot(a,a));
        if(!lane)totals[i][sub]=s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv=precise::rsqrt(simd_sum(lane<16?totals[i][lane]:0.f)*(1.f/2048)+1.e-12f);
        dst[i*3072]=half4(a*inv);
    }
}
"""

SHIFT=r"""
const uint row=threadgroup_position_in_grid.x;
const uint lane=thread_index_in_simdgroup,sub=simdgroup_index_in_threadgroup;
const uint ch=thread_index_in_threadgroup*4;
const uint idx=row*2048+ch;
const half4 y=*(device const half4*)(X+idx);
if(!CTL[2] || row>=DEPTH) {
    *(device half4*)(Y+idx)=y;
    return;
}
const float4 a=float4(y);
threadgroup float totals[16];
const float s=simd_sum(dot(a,a));
if(!lane)totals[sub]=s;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rms=sqrt(simd_sum(lane<16?totals[lane]:0.f)*(1.f/2048)+1.e-12f);
float4 delta=0;
#pragma clang loop unroll(full)
for(uint b=0;b<12;b++) {
    float4 u=float4(*(device const half4*)(Basis+b*2048+ch));
    delta+=Coef[row*12+b]*u;
}
*(device half4*)(Y+idx)=half4(a+rms*delta);
"""


class HiddenBlend:
    def __init__(self,device,a):
        if a.block!=8 or device.m!=8 or a.draft!="df":
            raise ValueError("Calibrated for the 8-position DFlash2 proposer")
        v=device.v
        self.g=g=device.g
        with np.load(a.blend,allow_pickle=False) as data:
            raw=data['static_base']
            if raw.shape!=(7,12) or int(data["version"])!=1 or int(data['history'])!=2:
                raise ValueError("Mismatched residual adapter")
            beta=(np.tanh(raw)*float(data['static_scale'])*a.blend_alpha).astype(np.float32)
        if not np.isfinite(beta).all():raise ValueError("Invalid adapter")
        self.coef=g.copy(beta)
        self.depth=a.blend_depth
        self.dest=g.bytes(7*2048*2)
        self.buf=g.bytes(2*6*2048*2)
        self.host=g.view(self.buf,np.float16)
        g.add("draft_history","uint CTL,T Taps,T Final,T NORM,half* B",BASIS,
              [v.ctl,v.tapbuf,v.h,g.copy(v.t.model.embedding_norm.weight),self.buf],6*512,512)
    def input(self,device):
        self.g.add("draft_shift","uint CTL,half X,half Basis,float Coef,half* Y",SHIFT,
                   [device.v.ctl,(device.x,2048*2),self.buf,self.coef,self.dest],7*512,512,
                   DEPTH=self.depth)
        return self.dest
    def reset(self):
        self.host.fill(0.)
