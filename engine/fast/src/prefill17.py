"""Exact MLX prompt operations on one W13 allocation, 34 bytes per group.

The production arithmetic is read from the installed packed_*.metal,
grouped_qmm.metal and unfold.metal files. The only changes inside those
kernels are address generation and restoration of S/B from one code.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import mlx.core as mx
import packed_qmm as qmm
import packed_fusion as fused
import qmetal
from bank17 import N,K,TILES,QWORDS,ALL_LAYOUTS
from mul16 import Format,source_decode

HOME=Path(qmetal.__file__).resolve().parent


def header(layout,mode):
    """block is the original planar N8 tile index times 32 plus K64 index."""
    pair_stride=4 if layout in ("vector","tail","phase") else 2
    if layout in ("plane","rotate"):
        codes="block*64u"
        metadata=f"{QWORDS}u+job*32u"
    elif layout in ("tile","phase"):
        codes="cell*4352u+256u+"+("(block&63u)*64u" if layout=="tile"
                                  else "(block&31u)*128u+nt*2u")
        metadata="cell*4352u+(block&7u)*32u"
    elif layout in ("strip","vector","tail"):
        codes="job*544u+"+("0u" if layout=="tail" else "32u")
        codes+="+step*128u+nt*"+("64u" if layout=="strip" else "2u")
        metadata="job*544u"+("+512u" if layout=="tail" else "")
    else:
        raise ValueError(layout)
    key=(f"((device const ushort*)(raw+{QWORDS}u))[block*8u+row]" if layout=="plane"
         else f"((raw[{metadata}+row*4u+step]>>(16u*nt))&0xffffu)")
    idx="""
    const uint cell=block>>6u, nt=(block>>5u)&1u;
    const uint job=cell*8u+(block&7u), step=(block>>3u)&3u;
"""
    return f"""
inline uint w17_base(uint block) {{
{idx}
    return {codes};
}}
inline uint2 w17_pair(device const uint* raw,uint block,uint lane) {{
    const uint pos=w17_base(block)+lane*{pair_stride}u;
    return *(device const uint2*)(raw+pos);
}}
inline uint4 w17_quad(device const uint* raw,uint block,uint lane) {{
    return uint4(w17_pair(raw,block,lane),w17_pair(raw,block,lane+1u));
}}
inline uint4 w17_gather(device const uint* raw,uint block,uint base) {{
    const uint pos=w17_base(block)+(base>>1)*{pair_stride}u+(base&1u);
    return uint4(raw[pos],raw[pos+{pair_stride}u],raw[pos+{8*pair_stride}u],raw[pos+{9*pair_stride}u]);
}}
inline uint w17_sb(device const uint* raw,uint block,uint row) {{
{idx}
    {source_decode(key,mode,1,1)}
    return (as_type<uint>(sc)>>16)|as_type<uint>(bs);
}}
"""


def _replace(src,a,b):
    if src.count(a)!=1:
        raise ValueError(f"Expected one occurrence of {a!r}")
    return src.replace(a,b)


def source(name):
    path="packed_mma" if name=="grouped_mma" else name
    s=(HOME/(path+".metal")).read_text()
    if name=="grouped_mma":
        marker="\nif (!sg) {"
        s=s[:s.index(marker)]+"\n"+(HOME/"grouped_mma_end.metal").read_text()
    row="r" if name in ("packed_wide","unfold") else "fr"
    s=_replace(s,f"P[N*(K/8)+block*8+{row}]",f"w17_sb(P,block,{row})")
    if name in ("grouped_mma","packed_mma"):
        s=_replace(s,"const device uint* src=P+block*64+lane_base;","")
        s=_replace(s,"uint4(src[0],src[2],src[16],src[18])","w17_gather(P,block,lane_base)")
    elif name=="unfold":
        s=_replace(s,"const uint base=block*64+2*((r&4u)*4+(r&3u)*2);",
                     "const uint base=((r&4u)*4+(r&3u)*2);")
        s=_replace(s,"*(device const uint4*)(P+base)","w17_quad(P,block,base)")
        s=_replace(s,"*(device const uint4*)(P+base+16)","w17_quad(P,block,base+8u)")
    elif name=="packed_wide":
        s=_replace(s,"const device uint* src=P+block*64+2*lane_base;","")
        s=_replace(s,"*(device const uint4*)src","w17_quad(P,block,lane_base)")
        s=_replace(s,"*(device const uint4*)(src+16)","w17_quad(P,block,lane_base+8u)")
    else:
        s=_replace(s,"*(device const uint2*)(P+block*64+2*l)","w17_pair(P,block,l)")
    if "P+" in s or "P[" in s:
        raise ValueError(f"Unpatched planar address in {name}")
    return s


@lru_cache(None)
def kernel(name,layout,mode):
    expand=name=="unfold"
    return mx.fast.metal_kernel(
        name=f"lfm4_w17_{layout}_{mode.tag}_{name}",
        input_names=["P"] if expand else ["X","P"],
        output_names=["W","S","B"] if expand else ["Y"],
        source=source(name),header=fused._HEADER+header(layout,mode))


@dataclass(frozen=True,eq=False)
class Bank:
    data:mx.array
    layout:str
    mode:Format

    def __post_init__(self):
        if (self.data.dtype!=mx.uint32 or self.data.size!=TILES*4352
                or self.layout not in ALL_LAYOUTS):
            raise ValueError("Expected 34-byte W13 buffer")

    def op(self,name):
        return kernel(name,self.layout,self.mode)

    def template(self,first,rows):
        if first%16 or rows%16 or not 0<=first<first+rows<=N:
            raise ValueError("Expected aligned W13 slice")
        return [("K",K),("N",N),("FIRST",first),("ROWS",rows),("GATED",True)]

    def expand(self,first,rows=7680):
        return tuple(self.op("unfold")(
            inputs=[self.data],template=self.template(first,rows),
            grid=(rows*(K//64),1,1),threadgroup=(128,1,1),
            output_shapes=[(rows,K//8),(rows,K//64),(rows,K//64)],
            output_dtypes=[mx.uint32,mx.bfloat16,mx.bfloat16]))

    @staticmethod
    def length(x):
        if (x.dtype!=mx.bfloat16 or x.ndim not in (2,3) or x.shape[-1]!=K
                or (x.ndim==3 and x.shape[0]!=1) or not x.size):
            raise ValueError("Expected one BF16 sequence of width 2048")
        return x.size//K

    def project(self,x,first,rows=7680,variant="tile_m"):
        m=self.length(x)
        out=(*x.shape[:-1],rows)
        spec=self.template(first,rows)
        if m==1:
            w,s,b=self.expand(first,rows)
            return mx.quantized_matmul(x,w,scales=s,biases=b,transpose=True,
                                       group_size=64,bits=4,mode="affine")
        which,parts=qmm.dispatch(m,rows,K)
        x=x.reshape(m,K)
        if which=="wide":
            return self.op("packed_wide")(
                inputs=[x,self.data],template=spec,
                grid=(rows*8,m,1),threadgroup=(64,1,1),
                output_shapes=[out],output_dtypes=[mx.bfloat16])[0]
        if which=="mma":
            return self.op("packed_mma")(
                inputs=[x,self.data],template=spec+[("TM",(m+7)//8)],
                grid=(rows//16*128,1,1),threadgroup=(128,1,1),
                output_shapes=[out],output_dtypes=[mx.bfloat16])[0]
        if variant not in qmm.VARIANTS:
            raise ValueError(variant)
        swap,local=False,False
        if variant in qmm.PANELS and rows%32==0:
            name="packed_panel"
            tm,swap,local=qmm.PANELS[variant]
            extra=[("TM",tm),("SWIZZLE",swap),("LOCAL_SUM",local)]
            bm,bn,threads=tm*16,32,128
        elif variant.startswith("tile") and rows%32==0:
            name="packed_tile"
            extra=[("W_LEFT",variant=="tile_t")]
            bm,bn,threads=32,32,128
        else:
            name="packed_reg"
            bm,bn,threads=(16 if variant=="reg16" else 32),16,32
            extra=[("TM",bm//8)]
        gx,gy=rows//bn,(m+bm-1)//bm
        if swap:
            gx,gy=gy,gx
        split=parts>1 and not local
        y=self.op(name)(
            inputs=[x,self.data.reshape(parts,-1)],template=spec+extra+[("SPLIT",split)],
            grid=(gx*threads,gy,parts if split else 1),threadgroup=(threads,1,1),
            output_shapes=[(parts,m,rows) if split else out],
            output_dtypes=[mx.float32 if split else mx.bfloat16])[0]
        if not split:
            return y
        return qmm.kernel("partition_sum")(
            inputs=[y],template=[],grid=(m*rows//4,1,1),
            threadgroup=(min(256,m*rows//4),1,1),output_shapes=[out],
            output_dtypes=[mx.bfloat16])[0]

    def w13(self,x,variant="tile_m"):
        m=self.length(x)
        if variant not in fused.CONFIGS:
            raise ValueError(variant)
        if m<4:
            gate=self.project(x,0,variant=variant)
            up=self.project(x,7680,variant=variant)
            return (gate*mx.sigmoid(gate))*up
        out=(*x.shape[:-1],7680)
        x=x.reshape(m,K)
        if m<=16:
            return self.op("grouped_mma")(
                inputs=[x,self.data],template=[("K",K),("N",N),("FIRST",0),
                 ("GATED",False),("TM",(m+7)//8),("W13",True)],
                grid=(N//16*128,1,1),threadgroup=(128,1,1),
                output_shapes=[out],output_dtypes=[mx.bfloat16])[0]
        parts=qmm.partitions(m,7680,K)
        tm,swap,local=fused.CONFIGS[variant]
        split=not local and parts>1
        gx=480*(parts if split else 1)
        gy=(m+tm*16-1)//(tm*16)
        if swap:
            gx,gy=gy,gx
        y=self.op("grouped_qmm")(
            inputs=[x,self.data.reshape(parts,1,-1)],
            template=[("TM",tm),("SWIZZLE",swap),("LOCAL_SUM",local),
                      ("W13",True),("SPLIT",split)],
            grid=(gx*128,gy,1),threadgroup=(128,1,1),
            output_shapes=[(parts,m,2,7680) if split else out],
            output_dtypes=[mx.float32 if split else mx.bfloat16])[0]
        if not split:
            return y
        return fused._kernel("grouped_sum")(
            inputs=[y],template=[("W13",True)],grid=(m*7680//4,1,1),
            threadgroup=(256,1,1),output_shapes=[out],
            output_dtypes=[mx.bfloat16])[0]
