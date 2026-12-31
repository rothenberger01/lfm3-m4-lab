"""Pack the shared activation matrix once per prompt projection.

This path targets matrix arithmetic only. A final vector can be joined
in the same launch, keeping its different arithmetic entirely separate.
"""
from pathlib import Path
import mlx.core as mx
from functools import lru_cache
from packed_qmm import kernel,dispatch

ROOT=Path(__file__).resolve().parent
HEADER="#include <metal_simdgroup_matrix>\n#include <metal_simdgroup>\n"


def geometry(m,rows,mode):
    """Use only sizes. No prompt or token values are examined."""
    if m<=16 or rows%64:return None
    choices={"panel3":(3,4),"panel4":(3,4,5),"panel6":(3,4,6),"panel8":(3,4,5,6,7,8),
             "panelcut":(3,4,6),"panelmix":(2,3,4,5,6)}
    if mode not in choices:raise ValueError(mode)
    pad=lambda t:((m+8*t-1)//(8*t))*t
    tm=min(choices[mode],key=lambda t:(pad(t),abs(t-4),-t))
    if mode=="panelcut" and pad(tm)>=pad(4):return None
    return dict(tm=tm,tn=2,sg=2 if tm==4 else 4,dtype="bfloat")


@lru_cache(None)
def packing():
    return mx.fast.metal_kernel(name="lfm4_prompt_matrix_pack",input_names=["X"],
        output_names=["A"],source=(ROOT/"prompt_matrix_pack.metal").read_text(),header=HEADER)


def with_vector(body,meta):
    from prompt_joint import vector_code
    # A group processes SG*TN*8 matrix channels. Assign the vector's
    # SG*R channels to neighbouring groups covering the identical weights.
    prefix=body[:body.index("const uint nt=")]
    rest=body[body.index("const uint blocks="):]
    link=r"""
const uint panels=(m+8*TM-1)/(8*TM);
constexpr uint tails=(8*TN)/R;
const uint gid=threadgroup_position_in_grid.x;
const uint batch=gid/(panels*parts+tails), offset=gid%(panels*parts+tails);
const uint center=panels*parts/2;
const uint group_first=batch*SG*TN*8;
const uint sg=simdgroup_index_in_threadgroup;
if(offset>=center && offset<center+tails) {
    const uint last_row=group_first+((offset-center)*SG+sg)*R;
"""
    epilogue=r"""
    return;
}
const uint index=offset-(offset>=center+tails ? tails : 0);
const uint part=index/panels,panel=index%panels;
const uint first=group_first+sg*TN*8;
const uint row0=panel*TM*8;
"""
    # V is the last row. The existing matrix type named V is local.
    rest=rest.replace("using V=","using Activation=").replace("V w[","Activation w[").replace("V x;","Activation x;")
    return prefix+link+vector_code(meta)+epilogue+rest


@lru_cache(None)
def shader(dtype,meta,paired,emit_swi=False):
    if dtype not in ("float","bfloat"):raise ValueError("Invalid MMA inputs")
    name="lfm4_prompt_matrix_"+dtype
    hdr=HEADER
    if meta:
        from prefill17 import header,source
        layout,mode=meta
        hdr+=header(layout,mode)
        code=source("prompt_matrix")
        name+=f"_w17_{layout}_{mode.tag}"
    else:
        code=(ROOT/"prompt_matrix.metal").read_text()
    ins=["A","P","Original"]
    outs=["Y"]
    if paired:
        code=with_vector(code,meta)
        ins.append("V")
        outs.append("Z")
        name+="_joint"
    if emit_swi:
        from packed_fusion import _HEADER
        from prompt_swi import generate
        hdr=_HEADER+hdr[len(HEADER):]
        code=generate(code,paired)
        name+="_swi"
    return mx.fast.metal_kernel(name=name,input_names=ins,output_names=outs,
                                 source=code.replace("DATA",dtype),header=hdr)


def project(x,p,n,k,first,rows,gated=False,*,tm=4,tn=2,sg=2,dtype="bfloat",neighbor=1,
            tail=None,r=4,logical=None,bank=None,emit_swi=False,prepared=None):
    from prompt_joint import representation
    meta=representation(p,n,k,gated,bank)
    if (tm not in range(1,9) or tn not in (1,2,4) or sg not in (1,2,4,8)
        or neighbor not in (1,2,4) or first%8 or rows%(sg*tn*8) or not 0<=first<first+rows<=n or
        p.dtype!=mx.uint32 or x.dtype!=mx.bfloat16 or k not in (2048,7680) or
        x.shape[-1]!=(k if prepared is None else 2048) or
        n%16 or (logical and (not gated or logical!=rows//2))):
        raise ValueError("Invalid MMA shape")
    if emit_swi and (n,k,first,rows,logical,tn)!=(15360,2048,0,15360,7680,2):
        raise ValueError("SwiGLU requires both projections")
    m=x.size//x.shape[-1]
    route,s=dispatch(m,logical or rows,k)
    if route!="matrix":raise ValueError("This experiment targets the split QMM path only")
    paired=tail is not None
    if paired and (tail.dtype!=mx.bfloat16 or tail.size!=k or r not in (1,2,4,8)):
        raise ValueError("Expected one BF16 vector")
    panels=(m+8*tm-1)//(8*tm)
    v=x.reshape(m,-1)
    if prepared is not None:
        if (prepared.dtype!=mx.uint32 or prepared.size!=panels*tm*k*4 or
            (n,k,rows,first)!=(2048,7680,2048,0)):
            raise ValueError("Unexpected W2 packed input")
        a=prepared
    else:
        a=packing()(inputs=[v],template=[("K",k)],grid=(k,panels*tm,1),threadgroup=(128,1,1),
               output_shapes=[(panels*tm*k*4,)],output_dtypes=[mx.uint32])[0]
    neighbor=min(neighbor,panels)
    split=s>1
    types=[("K",k),("N",n),("FIRST",first),("ROWS",rows),("GATED",gated),
           ("TM",tm),("TN",tn),("SG",sg),("SPLIT",split),("ROWSPLIT",neighbor)]
    out=(*x.shape[:-1],rows)
    ins=[a,p.reshape(s,-1),v]
    shapes=[(s,m,rows) if split else out]
    dt=[mx.float32 if split else mx.bfloat16]
    if emit_swi:
        words=panels*tm*7680*4
        if not split:
            shapes=[(words,)]
            dt=[mx.uint32]
    grid=(rows//(8*tn)*32*neighbor,(panels+neighbor-1)//neighbor,s)
    if paired:
        types.append(("R",r))
        ins.append(tail)
        shapes.append((*tail.shape[:-1],rows))
        dt.append(mx.bfloat16)
        grid=(rows//(8*tn)*32*(panels*s+8*tn//r),1,1)
    y,*side=shader(dtype,meta,paired,emit_swi)(inputs=ins,template=types,grid=grid,threadgroup=(32*sg,1,1),
                                     output_shapes=shapes,output_dtypes=dt)
    if split and emit_swi:
        from prompt_swi import reduce_pairs
        y=reduce_pairs(y,words)
    elif split:
        y=kernel("partition_sum")(inputs=[y],template=[],grid=(m*rows//4,1,1),
                   threadgroup=(min(256,m*rows//4),1,1),output_shapes=[out],
                   output_dtypes=[mx.bfloat16])[0]
    return (y,side[0]) if paired else y
