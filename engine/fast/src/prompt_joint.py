"""Issue prompt QMM and its final, differently rounded QMV in a single grid.

The two computations have separate outputs and never merge partial sums.
Adjacent threadgroups are assigned to the same 32 output channels so the
read-only L2 cache can serve loads from both paths. No assumed scheduling
guarantee, no state kept across commands or user prompts.
"""
from pathlib import Path
from functools import lru_cache
import mlx.core as mx
from packed_qmm import qmm,dispatch,kernel

HERE=Path(__file__).resolve().parent
HEADER="#include <metal_simdgroup_matrix>\n#include <metal_simdgroup>\n"

def vector_code(meta):
    q=(HERE/"prompt_qmv.metal").read_text()
    if meta:
        from prefill17 import _replace
        q=_replace(q,"P[N*(K/8)+block*8+fr]","w17_sb(P,block,fr)")
        q=_replace(q,"ix=block*64+","ix=")
        q=_replace(q,"uint4(P[idx],P[idx+2],P[idx+16],P[idx+18])",
                   "w17_gather(P,block,idx)")
    return q

@lru_cache(None)
def make(link,meta=None):
    header17=""
    label=link
    if meta:
        from prefill17 import header
        layout,mode=meta
        header17=header(layout,mode)
        label+=f"_w17_{layout}_{mode.tag}"
    if link=="pair_head":
        source=(HERE/"prompt_head.metal").read_text()
        inputs=["X","P"]
        outputs=["Z"]
    elif link=="head":
        q=(HERE/"bounds_exact.metal").read_text()
        source="""const uint row=0, lane=thread_index_in_simdgroup;
const uint vocab=thread_position_in_grid.x/32;
using T=bfloat;
"""+q+"""
if(!lane)Z[vocab]=exact_value;
"""
        inputs=["X","P"]
        outputs=["Z"]
    else:
        q=vector_code(meta)
        if link=="single":
            source="const uint last_row=(thread_position_in_grid.x/32u)*R;\n"+q
            inputs=["V","P"]
            outputs=["Z"]
        else:
            main=(HERE/"packed_panel.metal").read_text()
            if meta:
                from prefill17 import source
                main=source("packed_panel")
            prefix=main[:main.index("const uint first=")]
            rest=main[main.index("const uint blocks="):]
            header=r"""
constexpr uint tails=8/R;
const uint panels=(m+BM-1)/BM;
const uint idx=threadgroup_position_in_grid.x;
const uint tc=idx%(panels*parts+tails);
const uint first=32u*(idx/(panels*parts+tails));
const uint center=(panels*parts)/2u;
if(tc>=center && tc<center+tails){
    const uint last_row=first+((tc-center)*4+sg)*R;
"""
            finish=r"""
    return;
}
const uint t=tc-(tc>=center+tails ? tails : 0u);
const uint part=t/panels,row0=(t%panels)*BM;
"""
            source=prefix+header+q+finish+rest
            inputs=["X","V","P"]
            outputs=["Y","Z"]
    return mx.fast.metal_kernel(name="lfm4_prompt_joint_"+label,input_names=inputs,
                                output_names=outputs,source=source,header=HEADER+header17)


def representation(p,n,k,gated,bank):
    if bank is None:
        if p.size!=n*(k//64)*9:raise ValueError("Unexpected Q4 plane dimensions")
        return None
    if not gated or n!=15360 or k!=2048 or p is not bank.data:
        raise ValueError("Bank17 is only available for the combined W13")
    return bank.layout,bank.mode


def vector(v,p,n,k,first,rows,gated=False,r=2,bank=None):
    meta=representation(p,n,k,gated,bank)
    if (r not in (1,2,4,8) or first%8 or rows%8 or first+rows>n or n%8
        or first<0 or rows<=0 or k not in (2048,7680) or
        p.dtype!=mx.uint32 or v.dtype!=mx.bfloat16 or v.size!=k):
        raise ValueError("Expected one bfloat row and an aligned planar Q4 matrix")
    return make("single",meta)(inputs=[v,p],template=[("R",r),("N",n),("K",k),("FIRST",first),
                       ("GATED",bool(gated))],grid=(rows//r*32,1,1),
                       threadgroup=(min(128,rows//r*32),1,1),
                       output_shapes=[(*v.shape[:-1],rows)],output_dtypes=[mx.bfloat16])[0]


def head(v,p,r=1):
    if p.dtype!=mx.uint32 or p.size!=128000*288 or v.size!=2048 or v.dtype!=mx.bfloat16:
        raise ValueError("Unexpected tied embedding")
    if r not in (1,2,4,8,16):raise ValueError("Need 1,2,4,8 or 16 vocabulary rows per SIMD")
    settings=[("N",128000),("K",2048)]+([("R",r)] if r>1 else [])
    return make("head" if r==1 else "pair_head")(inputs=[v,p],template=settings,grid=(128000//r*32,1,1),
                        threadgroup=(128,1,1),output_shapes=[(*v.shape[:-1],128000)],
                        output_dtypes=[mx.bfloat16])[0]


def joint(x,v,p,n,k,first,rows,gated=False,*,r=2,link=True,logical=None,bank=None,packed=None):
    meta=representation(p,n,k,gated,bank)
    if (r not in (1,2,4,8) or min(first,rows)<0 or not rows or first%16 or rows%16 or
        first+rows>n or n%16 or k not in (2048,7680) or
        v.dtype!=mx.bfloat16 or x.dtype!=mx.bfloat16 or p.dtype!=mx.uint32 or
        x.shape[-1]!=k or v.shape[-1]!=k or v.size!=k):
        raise ValueError("Need a prefix, one final vector and one aligned Q4 matrix")
    m=x.size//k
    which,s=dispatch(m,logical or rows,k)
    if logical and (not gated or logical!=rows//2 or not link or which!="matrix"):
        raise ValueError("A combined gate/up matrix needs the original K-split rule")
    if not link or which!="matrix" or rows%32:
        y=bank.project(x,first,rows) if bank else qmm(x,p,n,k,first,rows,gated,variant="tile_m")
        return y,vector(v,p,n,k,first,rows,gated,r=r,bank=bank)
    if packed:
        from prompt_matrix import project,geometry
        cfg=geometry(m,rows,packed)
        if cfg:
            return project(x,p,n,k,first,rows,gated,tail=v,r=r,logical=logical,bank=bank,**cfg)
    split=s>1
    ex=[("R",r),("N",n),("K",k),("FIRST",first),("ROWS",rows),("GATED",bool(gated)),
        ("TM",2),("SPLIT",split),("LOCAL_SUM",False)]
    out=(*x.shape[:-1],rows)
    groups=(rows//32)*(((m+31)//32)*s+8//r)
    y,last=make("linked",meta)(inputs=[x.reshape(m,k),v,p.reshape(s,-1)],template=ex,
                 grid=(groups*128,1,1),threadgroup=(128,1,1),
                 output_shapes=[(s,m,rows) if split else out,(*v.shape[:-1],rows)],
                 output_dtypes=[mx.float32 if split else mx.bfloat16,mx.bfloat16])
    if split:
        y=kernel("partition_sum")(inputs=[y],template=[],grid=(m*rows//4,1,1),
                   threadgroup=(min(256,m*rows//4),1,1),output_shapes=[out],
                   output_dtypes=[mx.bfloat16])[0]
    return y,last

def finish(engine,prompt,flags,variant):
    """Preserve one-row quantization and attention on the final position.

    This path is intentionally restricted to a single contiguous prompt
    chunk of 4..512 rows followed by one input token. No inference state is
    taken from another request. No proposal decoding is run before TTFT.
    """
    from mlx_lm.layers.attention import scaled_dot_product_attention,create_attention_mask
    from mlx_lm.layers.common import swiglu
    from prompt_ops import sandwich,conv7,recent
    from engine import Context,TAPS,greedy
    from shared_weights import PackedLinear
    m=len(prompt)-1
    if not 4<=m<=512:raise ValueError("Use the single-chunk path")
    v=engine.v
    lm=engine.lm
    model=lm.model
    r=int(variant[-1])
    link=variant.startswith("joint")
    lite=variant.startswith(("jointlite","jointgroup","jointfold"))
    grouped=variant.startswith(("jointgroup","jointfold"))
    fold=variant.startswith("jointfold")
    packed=next((k for k in flags if k.startswith("panel")),None)
    deliver=None
    if packed and "deliver" in flags:
        from prompt_matrix import geometry
        from prompt_swi import fused
        deliver=geometry(m,15360,packed)
    tile=next((int(z[4:]) for z in flags if z.startswith("conv")),8)
    layers=model.layers
    if lite and (len(layers)!=24 or layers[-1].is_attention_layer or max(TAPS)>=23):
        raise ValueError("Last prompt layer must be a convolution with no draft tap")
    h=model.embed_tokens(mx.array([prompt]))
    if not hasattr(model.embed_tokens,"packed"):raise ValueError("Need tied embedding")
    cache=lm.make_cache()
    zeros=mx.zeros((1,6,2048),mx.bfloat16)
    taps=[]
    def separate(op,x,*,combined=False):
        if not isinstance(op,PackedLinear):
            raise ValueError("Use --shared-weights all")
        n,k,first,rows,gated=op.args
        if combined:
            if rows!=7680 or n!=15360 or first:raise ValueError("Expected the first FFN gate")
            logical,rows=rows,n
        else:logical=None
        a,b=joint(x[:,:-1],x[:,-1:],op.planar,n,k,first,rows,gated,
                  link=link,r=r,logical=logical,bank=getattr(op,"_bank17",None),packed=packed)
        return a,b
    def pair(op,x,**kw):
        return mx.concatenate(separate(op,x,**kw),axis=1)
    def tail(op,x):
        return vector(x[:,-1:],op.planar,*op.args,r=r)
    def projection(op,x,c,window):
        # Keep SDPA dispatches and the order in the rotating cache as in
        # mlx-lm, including the first single-token update after 256 rows.
        a=getattr(op,"core",op)
        outputs=[]
        if grouped:
            from packed_fusion import qkv
            p=a.q_proj.planar
            prefix=qkv(x[:,:-1],p,"local32")
            last=vector(x[:,-1:],p,3088,2048,0,3088,False,r=r)
            q1,k1,v1,g1=mx.split(last,[2048,2560,3072],axis=-1)
            halves=(prefix,(q1,k1,v1))
            g=mx.concatenate([a.gate_proj(x[:,:-1]),g1],axis=1)
        else:
            q=pair(a.q_proj,x)
            k=pair(a.k_proj,x)
            val=pair(a.v_proj,x)
            halves=[(q[:,j],k[:,j],val[:,j]) for j in (slice(0,m),slice(m,m+1))]
        for j,(q,k,val) in zip((slice(0,m),slice(m,m+1)),halves,strict=True):
            n=m if j.start==0 else 1
            mask=create_attention_mask(x[:,j],c,window_size=window)
            qr=a.q_norm(q.reshape(1,n,a.n_heads,a.head_dim)).transpose(0,2,1,3)
            kr=a.k_norm(k.reshape(1,n,a.n_kv_heads,a.head_dim)).transpose(0,2,1,3)
            vr=val.reshape(1,n,a.n_kv_heads,a.head_dim).transpose(0,2,1,3)
            offset=c.offset
            qr,kr=a.rope(qr,offset=offset),a.rope(kr,offset=offset)
            kk,vv=c.update_and_fetch(kr,vr)
            z=scaled_dot_product_attention(qr,kk,vv,cache=c,mask=mask,scale=a.scale)
            outputs.append(z.transpose(0,2,1,3))
        gates=mx.sigmoid(g if grouped else pair(a.gate_proj,x))
        y=mx.concatenate(outputs,axis=1)*gates[...,None]
        return pair(a.o_proj,y.reshape(1,m+1,2048))
    x=layers[0].operator_norm(h)
    for i,(layer,c) in enumerate(zip(layers,cache,strict=True)):
        trim=lite and i==len(layers)-1
        if layer.is_attention_layer:
            z=projection(layer.self_attn,x,c,256 if layer.layer_type=="sliding_attention" else None)
        else:
            op=layer.conv
            if c.lengths is not None or op.bias:raise ValueError("Need unpadded causal conv without bias")
            if trim and "last6" in flags and m>6:
                current=mx.concatenate([recent(op.in_proj,x[:,:-1]),tail(op.in_proj,x)],axis=1)
            else:
                current=pair(op.in_proj,x)
            out,c[0]=conv7(current,op.conv.weight,zeros,tile)
            c.advance(m+1)
            # The last convolution's cache is complete here. No other
            # position in this layer can affect any future output.
            if trim:
                z=tail(op.out_proj,out)
                h=h[:,-1:]
            else:
                z=pair(op.out_proj,out)
        h,u=sandwich(z,h,layer.post_operator_norm.weight,layer.ffn_norm.weight)
        ff=getattr(layer.feed_forward,"core",layer.feed_forward)
        if trim or fold:
            bank=getattr(ff.w1,"_bank17",None)
            both=vector(u[:,-1:],ff.w1.planar,15360,2048,0,15360,True,r=r,bank=bank)
            mid=swiglu(*mx.split(both,2,axis=-1))
            if trim:
                y=tail(ff.w2,mid)
            else:
                from packed_fusion import w13
                prefix=bank.w13(u[:,:-1],"tile_m") if bank else w13(u[:,:-1],ff.w1.planar,"tile_m")
                y=pair(ff.w2,mx.concatenate([prefix,mid],axis=1))
        elif link and deliver:
            y=fused(u[:,:-1],ff.w1.planar,ff.w2.planar,deliver,
                    getattr(ff.w1,"_bank17",None),u[:,-1:],r)
        elif link and dispatch(m,7680,2048)[0]=="matrix":
            ga,up=mx.split(pair(ff.w1,u,combined=True),2,axis=-1)
            y=pair(ff.w2,swiglu(ga,up))
        else:
            ga,up=pair(ff.w1,u),pair(ff.w3,u)
            y=pair(ff.w2,swiglu(ga,up))
        follow=layers[i+1].operator_norm if i+1<len(layers) else model.embedding_norm
        h,x=sandwich(y,h,layer.post_ffn_norm.weight,follow.weight)
        if i in TAPS:taps.append(h)
    logits=head(x[:,-1:],model.embed_tokens.packed,r=4 if "head4" in flags else 1)
    top=greedy(logits)
    ctx=Context()
    ctx.origin=m+1-min(256,cache[model.swa_idx]._idx)
    for layer,c in zip(layers,cache,strict=True):
        if layer.layer_type=="conv":ctx.append(c[0])
        elif layer.layer_type=="sliding_attention":
            ctx.append((c._temporal_order(c.keys),c._temporal_order(c.values)))
        else:ctx.append(c.keys_and_values())
    if "stage" in flags:
        for i,c in enumerate(ctx):
            ctx[i]=tuple(mx.contiguous(x) for x in c) if isinstance(c,tuple) else mx.contiguous(c)
    mx.eval(top,ctx,taps)
    v.reset(ctx,m+1)
    if getattr(engine,"capture_prompt_logits",False):engine.prompt_scores=logits
    engine.prompt_joined=True
    return int(top.item()),None,taps
