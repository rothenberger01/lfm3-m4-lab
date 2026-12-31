"""Optional single-copy storage for the verifier and MLX prefill.

The native decode graph keeps all its permanent weight matrices unchanged.
For the prompt we either materialize the exact MLX Q4 layout just before
each projection, or operate on the native packing directly. Small norms,
the causal filter and embeddings stay in their original MLX representation.
"""
import mlx.core as mx
import mlx.nn as nn
from prepack_view import import_buffer
from qmetal import _kernel


def unfold(p,n,k,first,rows,gated=False):
    if (k%64 or n%8 or not 0<=first<first+rows<=n or (gated and n%16)
            or p.dtype!=mx.uint32 or p.size!=n*(k//64)*9):
        raise ValueError("Unsupported planar weight slice")
    arrays=_kernel("unfold","P","W S B")(
        inputs=[p],template=[("K",k),("N",n),("GATED",gated),("FIRST",first),("ROWS",rows)],
        grid=(rows*(k//64),1,1),threadgroup=(128,1,1),
        output_shapes=[(rows,k//8),(rows,k//64),(rows,k//64)],
        output_dtypes=[mx.uint32,mx.bfloat16,mx.bfloat16])
    return tuple(arrays)


class PackedLinear(nn.Module):
    def __init__(self,p,n,k,first,rows,gated):
        super().__init__()
        self.planar=p
        self.args=(n,k,first,rows,gated)
        self.bits=4
        self.group_size=64
        self.mode="affine"
        self._variant=None

    def expand(self):
        return unfold(self.planar,*self.args)

    def __call__(self,x):
        if self._variant and x.size//x.shape[-1]>=4:
            from packed_qmm import qmm
            return qmm(x,self.planar,*self.args,variant=self._variant)
        weight,scales,biases=self.expand()
        return mx.quantized_matmul(x,weight,scales=scales,biases=biases,transpose=True,
                                   group_size=64,bits=4,mode="affine")


def attach(g,i,layer,which,audit=False):
    """Replace one layer after it has been packed. Never use the reference
    input arrays for verification or keep a copy beyond this step."""
    if which not in ("ff","all"):raise ValueError("Expected ff or all")
    ff=layer.feed_forward
    jobs=[("w13",ff,("w1","w3")),("w2",ff,("w2",))]
    if which=="all":
        if layer.is_attention_layer:
            jobs.extend((("w0",layer.self_attn,("q_proj","k_proj","v_proj","gate_proj")),
                         ("w1",layer.self_attn,("o_proj",))))
        else:
            jobs.extend((("w0",layer.conv,("in_proj",)),("w1",layer.conv,("out_proj",))))
    replacements=[]
    shared=0
    for tag,parent,keys in jobs:
        idx=g.names[f"{i}_{tag}"]+1
        name,_,_,_,inputs=g.launches[idx]
        if not name.startswith(("q_envelope_","q_triple_")):
            raise ValueError(f"Unsupported layout {name}")
        n,k,gated=map(int,name.split("_")[2:5])
        b=inputs[0]
        constructor=PackedLinear
        if tag=="w13" and hasattr(g,"bank17"):
            from shared17 import factory
            constructor=factory(g,b)
        elif g.sizes[b]!=n*(k//64)*36:
            raise ValueError("Incorrect metadata")
        p=import_buffer(g,b)
        offset=0
        shared+=g.sizes[b]
        for key in keys:
            proj=getattr(parent,key)
            rows,width=proj.weight.shape
            if (width*8!=k or proj.weight.dtype!=mx.uint32 or proj.bits!=4 or
                proj.group_size!=64 or proj.mode!="affine" or "bias" in proj or
                proj.scales.dtype!=mx.bfloat16 or proj.biases.dtype!=mx.bfloat16):
                raise ValueError("Only the pinned LFM3 Q4 g64 affine weights are supported")
            new=constructor(p,n,k,offset,rows,bool(gated))
            if audit:
                orig=(proj.weight,proj.scales.view(mx.uint16),proj.biases.view(mx.uint16))
                w,s,z=new.expand()
                check=(w,s.view(mx.uint16),z.view(mx.uint16))
                if not all(bool(mx.array_equal(a,c).item()) for a,c in zip(orig,check)):
                    raise ValueError(f"Unpack mismatch at {i}.{tag}.{key}")
            replacements.append((parent,key,new))
            offset+=rows
        if offset!=n:raise ValueError("Partial matrix")
    for parent,key,new in replacements:
        setattr(parent,key,new)
    return shared


def set_prefill(model,variant):
    """Select a prompt kernel without rebuilding the decode graph."""
    from packed_qmm import VARIANTS
    if variant not in (None,*VARIANTS):
        raise ValueError("Unsupported prefill kernel")
    n=0
    for _,layer in model.named_modules():
        if isinstance(layer,PackedLinear):
            layer._variant=variant
            n+=1
    if not n:
        raise ValueError("Packed prefill requires --shared-weights")
    return n
