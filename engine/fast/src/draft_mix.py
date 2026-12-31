"""A static, signed residual map over the eight DFlash2 query slots.

Each group shares one 8x8 delta, with identity represented implicitly.
Only already-computed rows of the SAME neural draft are mixed. The matrix
never connects independent anchors, verifier branches, or different requests.
"""
import mlx.core as mx
import numpy as np
import draft_ops

GROUPS=(1,16,32,64,128,256,512,2048)
KEY="mix_slots"

def dimensions(groups):
    if groups not in GROUPS:raise ValueError("Unsupported residual group count")
    return (10,groups,8,8)

def install(raw,strength):
    if (raw.ndim!=4 or raw.shape!=dimensions(raw.shape[1]) or
            raw.dtype!=np.float32 or not np.isfinite(raw).all()):
        raise ValueError("Bad signed residual table")
    v=(mx.array(raw)*strength).astype(mx.float16)
    mx.eval(v)
    if not mx.all(mx.isfinite(v)).item():raise ValueError("Unrepresentable mixer")
    return v


def apply(h,w,i):
    """Training map. k = g*channels+c. w shape (10,groups,output,input)."""
    if w is None:return h
    n,b,d=h.shape
    groups=w.shape[1]
    if b!=8 or d!=2048:raise ValueError("Only an M8 draft has eight slots")
    r=d//groups
    raw=h.reshape(n,b,groups,r).transpose(2,1,0,3).reshape(groups,b,n*r).astype(mx.float32)
    # Exactly zero delta is the unmodified student. All channels share
    # the existing rounding boundary between adjacent sublayers.
    out=raw+w[i].astype(mx.float32)@raw
    return out.reshape(groups,b,n,r).transpose(2,1,0,3).reshape(n,b,d).astype(h.dtype)


# Split the regular residual only when a mixer is actually installed.
# RAW is not aliased with H, so no thread can read a neighbor's newer row.
_STORE=draft_ops.RESCUE[:draft_ops.RESCUE.index("*(device half4*)(H+4*t)=")]+r"""
*(device float4*)(RAW+4*t)=v;
"""
_MIX=r"""
uint t=thread_position_in_grid.x, row=t/512, ch=t%512;
uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
float4 r=0;
#pragma clang loop unroll(full)
for(uint j=0;j<8u;j++) {
    float4 x=*(device const float4*)(RAW+2048*j+4*ch);
    uint off=(row*8u+j)*G;
    if constexpr(G==2048) r+=x*float4(*(device const half4*)(W+off+4*ch));
    else r+=x*float(W[off+(4*ch)/(2048u/G)]);
}
float4 v=*(device const float4*)(RAW+4*t)+r;
// Match rounding of the ordinary FP16 residual for non-final sublayers.
// Wide residuals retain their range before an RMS norm, even at the end.
if(!FINAL && !WIDE){
    float4 short_v=float4(half4(v));
    v=select(v,short_v,isfinite(short_v));
}
v=select(float4(0),v,isfinite(v));
*(device half4*)(H+4*t)=half4(clamp(v,-65504.0f,65504.0f));
"""+draft_ops.NORM[draft_ops.NORM.index("float sum=simd_sum"):]


class Mixer:
    def __init__(self,draft,d,a):
        if (not draft.df or draft.width!=8 or draft.m!=8 or not a.pad or
                draft.residual not in ("rescue","wide")):
            raise ValueError("Residual mixer requires padded M8 DFlash2 with overflow protection")
        self.g=draft.g
        self.scratch=self.g.bytes(8*2048*4)
        self.groups=int(d.mixer.shape[1])
        if tuple(d.mixer.shape)!=dimensions(self.groups):raise ValueError("Invalid mixer geometry")
        self.layers=[self.g.copy(mx.contiguous(d.mixer[i].transpose(1,2,0))) for i in range(10)]
        self.slot=0

    def pair(self,draft,norm,base):
        i=self.slot
        self.slot+=1
        wide=draft.residual=="wide"
        self.g.add("dres","half H,half Y,half DYN,half BASE,float* RAW",_STORE,
                   [draft.h,draft.y,draft.dyn,base,self.scratch],4096,512,WIDE=wide)
        self.g.add("dmix_final" if i==9 else "dmix",
                   "float RAW,half W,half NORM,half* H,half* X",_MIX,
                   [self.scratch,self.layers[i],self.g.copy(norm),draft.h,draft.x],4096,512,
                   G=self.groups,FINAL=i==9,WIDE=wide)
