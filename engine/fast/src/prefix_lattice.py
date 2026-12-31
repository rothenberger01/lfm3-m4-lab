"""Lagged token interactions on the 7 x 16 DFlash2 proposal lattice.

Proposal-only. Like the local selector, this uses 256 pretrained predecessor
and successor coordinates. The added term can depend on the chosen path,
not only the most recent word. All pair scores are evaluated in parallel.
"""
import numpy as np

PAIRS=r"""
const uint sg=thread_position_in_grid.x>>5;
const uint lane=thread_index_in_simdgroup;
const uint candidate=sg%16, earlier=(sg/16)%16;
const uint pair=sg/256;
// Fifteen (depth,earlier-position) pairs. The first mask is at position
// 1. Exclude the anchor, which was already an explicit input to DFlash2.
const uint depth=(pair<1?2:pair<3?3:pair<6?4:pair<10?5:6);
const uint j=1+pair-(depth-1)*(depth-2)/2;
const uint lag=depth-j-1;
const uint u=Words[(j-1)*16+earlier];
const uint w=Words[depth*16+candidate];
float total=0.0f;
#pragma clang loop unroll(full)
for(uint part=0;part<2;part++){
    uint off=128*part+4*lane;
    const device half4* base=(device const half4*)(Coefficients+lag*3*256+off);
    float4 a=float4(*(device const half4*)(Pred+u*256+off));
    float4 b=float4(*(device const half4*)(Succ+w*256+off));
    float4 h=float4(*(device const half4*)(Hp+depth*256+off));
    float4 k=float4(*(device const half4*)(Hp+j*256+off));
    float4 f=float4(base[0])*h+float4(base[64])*k+float4(base[128]);
    total+=dot(a*f,b);
}
float s=simd_sum(total);
if(!lane)Pair[sg]=isfinite(s)?(s/Temp[0]):0.f;
"""

# One threadgroup per tree. A child stores a packed nibble for every
# prefix rank. Rows already evaluated keep their corrected distribution.
START=r"""
uint ranks=0;
threadgroup float Choices[8*16];
if(lane<16)Choices[lane]=LogP[lane];
threadgroup_barrier(mem_flags::mem_threadgroup);
"""

STEP=r"""
    const uint before=simd_shuffle(ranks,p);
    float a=-INFINITY,b=-INFINITY;
    if (lane<Q && !(taken & (1u<<lane)))
        a=prev_score+Choices[p*16+lane];
    if(d<M){
        float s=lane<Q?LogP[(d*Q+r)*Q+lane]:-INFINITY;
        if(d>=2){
            float delta=0.0f;
            #pragma clang loop unroll(full)
            for(uint j=1;j<=5;j++){
                uint pair=(d-1)*(d-2)/2+(j-1);
                uint idx=(before>>(4*(j-1)))&15;
                if(j<d && lane<Q)delta+=Pair[pair*256+idx*16+lane];
            }
            // Renormalize within exactly the same shortlist mass. When
            // delta is identically zero, s is preserved bit-for-bit.
            float m0=simd_max(s), m1=simd_max(s+delta);
            float q0=log(simd_sum(exp(s-m0)));
            float q1=log(simd_sum(exp(s+delta-m1)));
            s=s+(delta-((m1-m0)+(q1-q0)));
        }
        if(lane<Q) {
            Choices[child*16+lane]=s;
            b=next+s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane==child)ranks=before|(r<<(4*(d-1)));
"""

def expand(body):
    begin=body.index("    float a = -INFINITY, b = -INFINITY;")
    end=body.index("    float pa =",begin)
    body=body[:begin]+STEP+body[end:]
    return body.replace("int token =",START+"\nint token =",1)


def plan(g,weights,body):
    table=np.asarray(weights,dtype=np.float16)
    if table.shape!=(5,3,256) or not np.isfinite(table).all():raise ValueError("Invalid lag coefficients")
    args=g.launches[-1]
    if args[0]!="dlattice":raise ValueError("Expected the DFlash2 selector")
    inputs=args[-1]
    pair=g.bytes(15*16*16*4)
    coeff=g.copy(table)
    g.add("dprefix","int Words,half Pred,half Succ,half Hp,half Coefficients,float Temp,float* Pair",
          PAIRS,[inputs[0],inputs[4],inputs[5],inputs[6],coeff,inputs[7],pair],15*16*16*32,128)
    return expand(body),",float Pair",[pair]
