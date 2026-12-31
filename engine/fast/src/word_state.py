"""Optional rank-32 state for choosing seven DFlash2 proposals.

The state is discarded at the end of each tree. Only the proposal path
uses it. All accepted words still come from the full verified target.
"""
from pathlib import Path
import hashlib,json
import numpy as np


def read(path,calibration=None):
    with np.load(path,allow_pickle=False) as f:
        recipe=json.loads(str(f["recipe"]))
        if recipe["version"]!=1:raise ValueError("Wrong word-state version")
        cfg=recipe["training"]
        if cfg["rank"]!=32:raise ValueError("The M4 state uses exactly 32 coordinates")
        cal=hashlib.sha256(Path(calibration).read_bytes()).hexdigest() if calibration else None
        if recipe["feature"]["calibration"]!=cal:
            raise ValueError("State trained on a different draft")
        spec=dict(y=(96,2048),h=(96,256),prior=(96,256),pair=(96,256),
                  token=(32,256),bias=(7,96),raw=(7,2))
        p={k:f[k] for k in spec}
        for k,v in p.items():
            if v.shape!=spec[k] or v.dtype!=np.float32 or not np.isfinite(v).all():
                raise ValueError("Invalid correction tensor "+k)
    return p,cfg["history"],cfg["scale_only"]


def lattice(g,code,p,strength):
    if not np.isfinite(strength) or abs(strength)>3:raise ValueError("Invalid multiplier")
    correction=1.+float(strength)*p["raw"]
    old="Temp[1]*corr + Unary[row * Q + sg]"
    if old not in code:raise ValueError("Check selector source")
    code=code.replace(old,"Adjust[row*2+1]*Temp[1]*corr + Adjust[row*2]*Unary[row * Q + sg]")
    return code,",float Adjust",[g.copy(correction.astype(np.float32))]


# One simdgroup per channel of a shared feature of each of seven depths.
# Absorb the 1/sqrt(D) factor of the learned linear map into rsqrt(sum).
CONTEXT=r"""
const uint lane=thread_index_in_simdgroup;
const uint row=thread_position_in_grid.y;
const uint j=thread_position_in_grid.x/32;
float x=0.0f,h=0.0f,nx=0.0f,nh=0.0f;
#pragma clang loop unroll(full)
for(uint i=lane*4; i<2048; i+=128){
    float4 a=float4(*(device const half4*)(X+row*2048+i));
    float4 w=float4(*(device const half4*)(WX+j*2048+i));
    x+=dot(a,w);nx+=dot(a,a);
    if(i<256){
        float4 b=float4(*(device const half4*)(Hp+row*256+i));
        float4 u=float4(*(device const half4*)(WH+j*256+i));
        h+=dot(b,u);nh+=dot(b,b);
    }
}
float z=simd_sum(x)*rsqrt(simd_sum(nx)+.002048f)+simd_sum(h)*rsqrt(simd_sum(nh)+.000256f);
if(!lane)CTX[row*96+j]=isfinite(z)?z+Bias[row*96+j]:0.f;
"""

# All paths leading to the same predecessor share these gate coefficients.
# Only 112 candidate codes and 97 possible incoming gates are needed.
GATES=r"""
const uint lane=thread_index_in_simdgroup;
const uint u=thread_position_in_grid.y;
const uint row=u/16, rank=u%16;
const uint j=thread_position_in_grid.x/32;
const uint word=uint(Words[u]);
const uint prev=row?uint(Words[u-16]):CTL[3];
float nc=0.0f,na=0.0f,nb=0.0f,t=0.0f;
float3 s=0.0f,r=0.0f;
#pragma clang loop unroll(full)
for(uint i=lane*4;i<256;i+=128){
    const float4 a=float4(*(device const half4*)(Pred+prev*256+i));
    const float4 h=float4(*(device const half4*)(Hp+row*256+i));
    const float4 b=a*h;
    const float4 c=float4(*(device const half4*)(Succ+word*256+i));
    na+=dot(a,a);nb+=dot(b,b);nc+=dot(c,c);
    t+=dot(c,float4(*(device const half4*)(WT+j*256+i)));
    #pragma clang loop unroll(full)
    for(uint d=0;d<3;d++){
        uint pos=(32*d+j)*256+i;
        s[d]+=dot(a,float4(*(device const half4*)(WA+pos)));
        r[d]+=dot(b,float4(*(device const half4*)(WB+pos)));
    }
}
float3 z=simd_sum(s)*rsqrt(simd_sum(na)+.000256f)+simd_sum(r)*rsqrt(simd_sum(nb)+.000256f);
float v=simd_sum(t)*rsqrt(simd_sum(nc)+.000256f);
if(!lane){
    for(uint d=0;d<3;d++) z[d]+=CTX[96*row+32*d+j];
    float keep=HISTORY?1.f/(1.f+exp(.8f-z.x)):0.f;
    float fresh=2.f*tanh(z.z)/(1.f+exp(-z.y));
    Gate[u*32+j]=all(isfinite(z))?float2(keep,(1.f-keep)*fresh):float2(0);
    Code[u*32+j]=isfinite(v)?v:0.f;
}
"""

# Run in a single simdgroup. The old frontier keeps the corrected children's
# exact probabilities, so siblings do not recompute a different state.
INIT=r"""
threadgroup float Memory[8*32];
threadgroup float Choices[8*16];
Memory[lane]=Gate[lane].y;
threadgroup_barrier(mem_flags::mem_threadgroup);
float sum0=0.f;
if(lane<Q){
    for(uint j=0;j<32;j++)sum0+=Memory[j]*Code[lane*32+j];
}
float original=lane<Q?LogP[lane]:-INFINITY;
float changed=original+sum0*Gain[0];
const float m0=simd_max(original),m1=simd_max(changed);
const float norm=log(simd_sum(exp(changed-m1)))-log(simd_sum(exp(original-m0)));
float init=changed-((m1-m0)+norm);
if(lane<Q)Choices[lane]=init;
threadgroup_barrier(mem_flags::mem_threadgroup);
"""
STEP=r"""
    float a=-INFINITY,b=-INFINITY;
    if(lane<Q && !(taken&(1u<<lane)))a=prev_score+Choices[p*16+lane];
    if(d<M){
        float2 uv=Gate[(d*16+r)*32+lane];
        Memory[child*32+lane]=uv.x*Memory[p*32+lane]+uv.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float delta=0.f;
        if(lane<Q){
            for(uint j=0;j<32;j++)delta+=Memory[child*32+j]*Code[(d*16+lane)*32+j];
        }
        float s=lane<Q?LogP[(d*16+r)*16+lane]:-INFINITY;
        float v=s+delta*Gain[0];
        float low=simd_max(s),high=simd_max(v);
        float correction=(high-low)+(log(simd_sum(exp(v-high)))-log(simd_sum(exp(s-low))));
        if(lane<Q){
            Choices[child*16+lane]=v-correction;
            b=next+(v-correction);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def plan(g,body,state,x,strength,temp):
    p,history,scale_only=state
    if scale_only:return body,"",[]
    label,_,_,_,args=g.launches[-1]
    if label!="dlattice":raise ValueError("Missing base lattice")
    words,ctl,pred,succ,hp=args[0],args[3][0],args[4],args[5],args[6]
    ctx=g.bytes(7*96*4);gate=g.bytes(112*32*8);code=g.bytes(112*32*4)
    def w(key):return g.copy(p[key].astype(np.float16))
    g.add("word_context","half X,half Hp,half WX,half WH,float Bias,float* CTX",CONTEXT,
          [x,hp,w("y"),w("h"),g.copy(p["bias"]),ctx],96*32,128,7)
    g.add("word_gates","int Words,uint CTL,half Pred,half Succ,half Hp,half WA,half WB,half WT,float CTX,float2* Gate,float* Code",
          GATES,[words,ctl,pred,succ,hp,w("prior"),w("pair"),w("token"),ctx,gate,code],
          32*32,128,112,HISTORY=bool(history))
    start=body.index("float init =")
    stop=body.index("float best =",start)
    body=body[:start]+INIT+body[stop:]
    start=body.index("    float a = -INFINITY, b = -INFINITY;")
    stop=body.index("    float pa =",start)
    body=body[:start]+STEP+body[stop:]
    gain=g.copy(np.array([strength/(temp*np.sqrt(32.))],dtype=np.float32))
    return body,",float2 Gate,float Code,float Gain",[gate,code,gain]
