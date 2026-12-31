"""Optional BF16 prompt operations. Never used by the MLX reference."""
from functools import lru_cache
import mlx.core as mx
from qmetal import _kernel
from drafter import TAPS

@lru_cache(maxsize=64)
def options(profile):
    if profile in ("none",None):return frozenset()
    parts=profile.split(",")
    if (len(set(parts))!=len(parts) or
        set(parts)-{"sand","conv1","conv4","conv8","conv16","stage","top",
                    "joint1","joint2","joint4","joint8","near2","near4",
                    "jointlite4","jointgroup4","jointfold4","short","last6","head4",
                    "panel3","panel4","panel6","panel8","panelcut","panelmix","deliver","wideff"} or
        ({"deliver","wideff"} & set(parts) and not any(k.startswith("panel") for k in parts)) or
        ("wideff" in parts and "sand" not in parts) or
        sum(k.startswith("panel") for k in parts)>1 or
        ("short" in parts and any(k.startswith(("joint","near")) for k in parts)) or
        sum(k.startswith(("joint","near")) for k in parts)>1 or
        sum(k.startswith("conv") for k in parts)>1):
        raise ValueError("Choose one prompt path and at most one conv width")
    return frozenset(parts)

def sandwich(update,residual,post,following):
    batch,m,k=update.shape
    if (batch!=1 or k!=2048 or residual.shape!=update.shape or
        post.shape!=(2048,) or following.shape!=(2048,) or
        any(p.dtype!=mx.bfloat16 for p in (update,residual,post,following))):
        raise ValueError("Need BF16 LFM3 sandwich norm")
    return _kernel("sandwich","O H POST NEXT","HOUT X")(
        inputs=[update,residual,post,following],template=[("T",mx.bfloat16)],
        grid=(m*512,1,1),threadgroup=(512,1,1),
        output_shapes=[update.shape]*2,output_dtypes=[mx.bfloat16]*2)

def conv7(bcx,w,history,tile):
    batch,m,k=bcx.shape
    if (batch!=1 or k!=6144 or m<1 or w.shape!=(2048,7,1) or
            history.shape!=(1,6,2048) or tile not in (1,4,8,16) or
            any(x.dtype!=mx.bfloat16 for x in (bcx,w,history))):
        raise ValueError("Need BF16 LFM3 width-7 convolution")
    return _kernel("prompt_conv","BCX W HIST","Y LAST")(
        inputs=[bcx,w,history],template=[("T",mx.bfloat16),("U",tile)],
        grid=(2048,(m+tile-1)//tile,1),threadgroup=(128,1,1),
        output_shapes=[(1,m,2048),(1,6,2048)],output_dtypes=[mx.bfloat16]*2)

def recent(op,x):
    """Only six chronological inputs survive the final causal convolution."""
    if x.shape[1]<=6:return op(x)
    from packed_qmm import qmm
    if op.args!=(6144,2048,0,6144,False):
        raise ValueError("Expected the final full Q4 projection")
    return qmm(x[:,-6:],op.planar,*op.args,variant="tile_m",source_rows=x.shape[1])

def chunk(model,h,cache,masks,taps,flags):
    """Process only the prefix. The graph can drop the last FFN as usual."""
    norm="sand" in flags
    tile=next((int(v[4:]) for v in flags if v.startswith("conv")),0)
    zeros=mx.zeros((1,6,2048),dtype=mx.bfloat16) if tile else None
    layers=model.layers
    wide=None
    if "wideff" in flags:
        from prompt_matrix import geometry
        from prompt_swi import fused
        wide=geometry(h.shape[1],15360,next(k for k in flags if k.startswith("panel")))
    x=layers[0].operator_norm(h)
    for i,(layer,c) in enumerate(zip(layers,cache,strict=True)):
        if layer.is_attention_layer:
            r=layer.self_attn(x,mask=masks[layer.layer_type],cache=c)
        elif not tile:
            r=layer.conv(x,mask=None,cache=c)
        else:
            op=layer.conv
            if c.lengths is not None or op.bias:raise ValueError("Need unpadded causal conv without bias")
            if "last6" in flags and i==len(layers)-1 and i not in TAPS and x.shape[1]>6:
                b,_,a=mx.split(recent(op.in_proj,x),3,axis=-1)
                c[0]=b*a
                c.advance(x.shape[1])
                return None
            out,c[0]=conv7(op.in_proj(x),op.conv.weight,zeros if c[0] is None else c[0],tile)
            c.advance(x.shape[1])
            r=op.out_proj(out)
        if i==len(layers)-1 and i not in TAPS:
            # Only the keys/values or the six B*x rows of this layer are live.
            return None
        follow=layers[i+1].operator_norm if i+1<len(layers) else model.embedding_norm
        if norm:
            h,ff=sandwich(r,h,layer.post_operator_norm.weight,layer.ffn_norm.weight)
            if wide:
                module=getattr(layer.feed_forward,"core",layer.feed_forward)
                y=fused(ff,module.w1.planar,module.w2.planar,wide,getattr(module.w1,"_bank17",None))
            else:y=layer.feed_forward(ff)
            h,x=sandwich(y,h,layer.post_ffn_norm.weight,follow.weight)
        else:
            h=h+layer.post_operator_norm(r)
            h=h+layer.post_ffn_norm(layer.feed_forward(layer.ffn_norm(h)))
            x=follow(h)
        if taps is not None and i in TAPS:taps[TAPS.index(i)].append(h)
    return h

def stage(ctx,taps):
    """Pack strided K/V cache views in one evaluation before host transfer."""
    for i,c in enumerate(ctx):
        ctx[i]=tuple(mx.contiguous(x) for x in c) if isinstance(c,tuple) else mx.contiguous(c)
    mx.eval(ctx,taps)
