"""Optional single-copy bridge for native W13 and MLX prefill.

Opt in via --metadata 142000+h8@plane or 142000+h8c7@vector.
Before the graph is compiled, compact and verify each W13 projection
once. The verifier and both MLX projections reference that same buffer.
The other five projection classes still use mul16.specialize unchanged.
"""
from dataclasses import dataclass,field
from functools import partial

import mlx.core as mx
from bank17 import ALL_LAYOUTS,K,N,QWORDS,TILES,attach,pack
from burst_graph import add_burst
from fold import fold_pack
from metal_graph import bits
from mul16 import shader
from mul16_w13 import CHOICES,specialize_one
from prefill17 import Bank
from shared_weights import PackedLinear


@dataclass
class Plan:
    recipe:str
    label:str
    layout:str
    direct:bool
    slots:dict=field(default_factory=dict)

    def describe(self,ledger):
        if len(self.slots)!=24:
            raise ValueError(f"Expected 24 compact W13 matrices, got {len(self.slots)}")
        # Existing extra_bytes measures newly allocated auxiliary buffers in
        # the other projection classes. There is no extra W13 allocation.
        count=len(self.slots)
        ledger.update(recipe=self.recipe,w13_path=self.label,w13_count=count,
                      w13_layout=self.layout,w13_direct=self.direct,
                      w13_allocation=count*TILES*4352*4,
                      w13_saved_vs_planar=count*N*(K//64)*2,
                      w13_saved_vs_auxiliary=count*N*(K//64)*4)
        ledger["matrices"]+=count


def configure(g,recipe):
    requested,_,layout=recipe.partition("@")
    direct=layout.endswith("_load")
    layout=layout.removesuffix("_load")
    base,_,label=requested.partition("+")
    label=label or "m1"
    if (len(base)!=6 or base[0]!="1" or any(c not in "0123456" for c in base)
            or label not in ("m1",*CHOICES) or layout not in ALL_LAYOUTS
            or ("c7" in label)!=(layout!="plane")
            or (direct and layout in ("plane","rotate"))):
        raise ValueError("Expected W13 m1/h7/h8 with @plane, or c7/h7c7/h8c7 with a rotated layout")
    if getattr(g,"bank17",None) is not None:
        raise ValueError("W13 packing already selected")
    g.bank17=Plan(recipe,label,layout,direct)
    # W13 is installed during construction. Keep the shape visible to
    # mul16's count checks, but skip all subsequent W13 repacking.
    return "0"+base[1:]


def add(owner,w,x,y):
    g=owner.g
    plan=g.bank17
    if owner.m!=8 or w[0].shape!=(N,K//8):
        raise ValueError("Expected M=8, K=2048, 15360 interleaved W13 outputs")
    raw=bits(fold_pack(*w,gated=True,planar=True)).reshape(-1)
    if getattr(g,"meta_pack","python")!="python" and plan.layout=="plane":
        from meta_neon import upload
        p,mode=upload(g,raw,g.meta_pack)
    else:
        payload,mode=pack(raw,plan.layout,audit=True)
        p=g.copy(payload)
        del payload
    plan.slots[p]=mode
    del raw
    add_burst(owner,w,x,y,True,variant=1,packed=p,envelope=True)
    i=len(g.launches)-1
    name,width,height,threads,args=g.launches[i]
    if name!="q_envelope_15360_2048_1_1" or len(args)!=5:
        raise ValueError("Expected the native envelope W13 kernel")
    new=f"{name}_mul1_{mode.tag}"
    if new not in g.sources:
        src=g.sources[name].replace("void "+name+"(","void "+new+"(")
        if src.count("){\nconstexpr")!=1:
            raise ValueError("Expected Graph.add kernel signature")
        src=src.replace("){\nconstexpr",", device const ushort* C [[buffer(5)]]){\nconstexpr",1)
        g.sources[new]=shader(src,mode,1,False,False)
    # For plane and rotate both P and C are views of the same read-only
    # buffer with two offsets. In an interleaved layout the final address
    # transform removes C entirely before the command list is compiled.
    g.launches[i]=(new,width,height,threads,[*args,(p,QWORDS*4)])
    if plan.label!="m1":
        specialize_one(g,i,mode,plan.label)
    if plan.layout not in ("plane","rotate"):
        attach(g,i,p,plan.layout,plan.direct)


class BankLinear(PackedLinear):
    """Preserve PackedLinear identity and model set_prefill switches."""
    def __init__(self,p,n,k,first,rows,gated,*,layout,mode):
        super().__init__(p,n,k,first,rows,gated)
        if (n,k,rows,gated)!=(N,K,N//2,True) or first not in (0,N//2):
            raise ValueError("Expected one original W13 projection")
        self._bank17=Bank(p,layout,mode)

    def expand(self):
        return self._bank17.expand(self.args[2],self.args[3])

    def __call__(self,x):
        # Leave existing one-token fallbacks intact. The optional M=2..3
        # wide path follows the exact MX affine QMV-wide operand order.
        if self._variant and x.size//K>=2:
            return self._bank17.project(x,self.args[2],self.args[3],self._variant)
        w,s,b=self.expand()
        return mx.quantized_matmul(x,w,scales=s,biases=b,transpose=True,
                                   group_size=64,bits=4,mode="affine")

    def bank_w13(self,x,variant):
        return self._bank17.w13(x,variant)


def factory(g,b):
    if b not in g.bank17.slots or g.sizes[b]!=TILES*4352*4:
        raise ValueError("Missing or incorrectly sized compact W13 matrix")
    return partial(BankLinear,layout=g.bank17.layout,mode=g.bank17.slots[b])
