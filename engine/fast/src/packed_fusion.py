"""LFM3 M4 prompt-only QKV and W13+SwiGLU on the shared planar Q4 buffer.

Install after all ordinary PackedLinear layers are attached. Both wrappers
delegate to their original layers for M < 4 and when set_prefill(lm,None).
"""
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import scaled_dot_product_attention
from packed_qmm import partitions,PANELS

_HERE=Path(__file__).resolve().parent
CONFIGS={"tile":(2,False,False),**PANELS}
_HEADER="""
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>
using namespace metal;
inline bfloat group_swi(bfloat gate,bfloat up) {
    const bfloat ex=bfloat(metal::precise::exp(metal::abs(float(gate))));
    const auto tail=1/(1+ex);
    const bfloat sig=(gate<0) ? tail : 1-tail;
    return (gate*sig)*up;
}
"""


@lru_cache(None)
def _kernel(name):
    if name=="grouped_mma":
        # The first two consecutive physical tiles are gate/up in W13.
        # Bypass the per-slice addressing in packed_mma by setting GATED=False.
        src=(_HERE/"packed_mma.metal").read_text()
        marker="\nif (!sg) {"
        if src.count(marker)!=1:
            raise ValueError("Unexpected packed_mma epilogue")
        body=src[:src.index(marker)]+"\n"+(_HERE/"grouped_mma_end.metal").read_text()
    else:
        body=(_HERE/(name+".metal")).read_text()
    return mx.fast.metal_kernel(name="lfm4_prefill_"+name,
        input_names=["S"] if name=="grouped_sum" else ["X","P"],
        output_names=["Y"],header=_HEADER,source=body)


def _group(x,p,ff,variant):
    if x.ndim not in (2,3) or x.shape[-1]!=2048 or (x.ndim==3 and x.shape[0]!=1):
        raise ValueError("Expected M x 2048 or 1 x M x 2048")
    m=x.size//2048
    n=15360 if ff else 3088
    if (m<4 or p.dtype!=mx.uint32 or x.dtype!=mx.bfloat16 or p.size!=n*288):
        raise ValueError("Expected M>=4 and a planar LFM3 W13 or QKVG allocation")
    if variant not in CONFIGS:
        raise ValueError(f"Grouped kernel must be one of {list(CONFIGS)}")
    x=x.reshape(m,2048)
    out=(m*7680 if ff else m*3072,)
    if m<=16:
        return _kernel("grouped_mma")(
            inputs=[x,p],
            template=[("K",2048),("N",n),("FIRST",0),("GATED",False),
                      ("TM",(m+7)//8),("W13",ff)],
            grid=((15360 if ff else 3072)//16*128,1,1),threadgroup=(128,1,1),
            output_shapes=[out],output_dtypes=[mx.bfloat16])[0]
    # The two FF projections each have 7680 rows. Q and K/V have different
    # split counts, so a naïve concatenation into one wider linear changes
    # the association and occasionally the BF16 output.
    pq=partitions(m,7680 if ff else 2048,2048)
    pk=1 if ff else partitions(m,512,2048)
    tm,swap,local=CONFIGS[variant]
    split=not local and max(pq,pk)>1
    sx,sy=(pq,pk) if split else (1,1)
    gx=480*sx if ff else (64*sx+32*sy)
    gy=(m+tm*16-1)//(tm*16)
    if swap:
        gx,gy=gy,gx
    partial=(pq,m,2,7680) if ff else (pq,pk,m,2048//pk+1024//pq)
    y=_kernel("grouped_qmm")(
        inputs=[x,p.reshape(pq,pk,-1)],
        template=[("TM",tm),("SWIZZLE",swap),("LOCAL_SUM",local),("W13",ff),("SPLIT",split)],
        grid=(gx*128,gy,1),threadgroup=(128,1,1),
        output_shapes=[partial if split else out],
        output_dtypes=[mx.float32 if split else mx.bfloat16])[0]
    if split:
        y=_kernel("grouped_sum")(inputs=[y],template=[("W13",ff)],
            grid=(out[0]//4,1,1),threadgroup=(256,1,1),
            output_shapes=[out],output_dtypes=[mx.bfloat16])[0]
    return y


def w13(x,p,variant="tile_m"):
    """Fused swiglu(W1(x), W3(x)). The result is the BF16 input for W2."""
    return _group(x,p,True,variant).reshape(*x.shape[:-1],7680)


def qkv(x,p,variant="tile_m"):
    """Three independent contiguous BF16 matrices. Gate is a separate projection."""
    m=x.size//2048
    raw=_group(x,p,False,variant)
    return tuple(a.reshape(*x.shape[:-1],n)
                 for a,n in zip(mx.split(raw,[2048*m,2560*m]),(2048,512,512)))


class GroupedFF(nn.Module):
    def __init__(self,ff,override):
        super().__init__()
        self.core=ff
        self._override=override

    def __call__(self,x):
        ff=self.core
        variant=ff.w1._variant
        if not variant or x.size//2048<4:
            return ff(x)
        choice=self._override or (variant if variant in CONFIGS else "tile_m")
        if hasattr(ff.w1,"bank_w13"):
            return ff.w2(ff.w1.bank_w13(x,choice))
        return ff.w2(w13(x,ff.w1.planar,choice))


class GroupedAttention(nn.Module):
    def __init__(self,attn,override):
        super().__init__()
        self.core=attn
        self._override=override

    def __call__(self,x,mask=None,cache=None):
        a=self.core
        variant=a.q_proj._variant
        b,m,_=x.shape
        if not variant or m<4:
            return a(x,mask=mask,cache=cache)
        choice=self._override or (variant if variant in CONFIGS else "tile_m")
        q,k,v=qkv(x,a.q_proj.planar,choice)
        q=a.q_norm(q.reshape(b,m,a.n_heads,a.head_dim)).transpose(0,2,1,3)
        k=a.k_norm(k.reshape(b,m,a.n_kv_heads,a.head_dim)).transpose(0,2,1,3)
        v=v.reshape(b,m,a.n_kv_heads,a.head_dim).transpose(0,2,1,3)
        pos=0 if cache is None else cache.offset
        q,k=a.rope(q,offset=pos),a.rope(k,offset=pos)
        if cache is not None:
            k,v=cache.update_and_fetch(k,v)
        y=scaled_dot_product_attention(q,k,v,cache=cache,mask=mask,scale=a.scale)
        gate=mx.sigmoid(a.gate_proj(x))
        y=y.transpose(0,2,1,3)*gate[...,None]
        return a.o_proj(y.reshape(b,m,-1))


def set_groups(lm,*,ff=True,attn=True,ff_variant=None,attn_variant=None):
    """Change only attached PackedLinear layers, preserving the original objects.

    ff=False,attn=False unwraps the modules. Overrides, if supplied, select
    physical tiling only, with all arithmetic still chosen from the row count.
    """
    from shared_weights import PackedLinear
    for choice in (ff_variant,attn_variant):
        if choice is not None and choice not in CONFIGS:
            raise ValueError(f"Unsupported grouped variant {choice}")
    counts=[0,0]
    for layer in lm.model.layers:
        if isinstance(layer.feed_forward,GroupedFF):
            layer.feed_forward=layer.feed_forward.core
        f=layer.feed_forward
        if ff and isinstance(f.w1,PackedLinear):
            if (f.w1.planar is not f.w3.planar or
                f.w1.args!=(15360,2048,0,7680,True) or f.w3.args!=(15360,2048,7680,7680,True)):
                raise ValueError("W13 needs one interleaved shared planar matrix")
            layer.feed_forward=GroupedFF(f,ff_variant)
            counts[0]+=1
        if not layer.is_attention_layer:
            continue
        if isinstance(layer.self_attn,GroupedAttention):
            layer.self_attn=layer.self_attn.core
        a=layer.self_attn
        if attn and isinstance(a.q_proj,PackedLinear):
            p=a.q_proj.planar
            for proj,start,n in ((a.q_proj,0,2048),(a.k_proj,2048,512),(a.v_proj,2560,512)):
                if proj.planar is not p or proj.args!=(3088,2048,start,n,False):
                    raise ValueError("QKV needs a single shared planar matrix")
            layer.self_attn=GroupedAttention(a,attn_variant)
            counts[1]+=1
    return tuple(counts)


def configure(lm,profile):
    """Choose fixed M4 prompt projections. The selector never sees content."""
    if profile not in (None,"ff","attention","all","auto"):
        raise ValueError("Invalid grouped prompt profile")
    ff=profile in ("ff","all","auto")
    attn=profile in ("attention","all","auto")
    counts=set_groups(lm,ff=ff,attn=attn,attn_variant="local32" if profile=="auto" else None)
    if counts!=(24*int(ff),11*int(attn)):
        raise ValueError("Need --shared-weights all for grouped attention")
    return counts
