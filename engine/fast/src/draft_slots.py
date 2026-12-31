"""DFlash2-only precomputation of relative-position masks and FIR taps.

No prompt state. The position is relative to the known anchor in an M8
verifier. It never references a previously generated response.
"""
import mlx.core as mx
import numpy as np

MASK="slot_mask"
def fields():
    yield MASK,(7,2048)
    for layer in range(5):
        for stem in ("attn","ffn"):
            yield f"slot_{layer}_{stem}_base",(2,8,2,2048)

def tables(d,delta,strength):
    slots={}
    for key,shape in fields():
        if key not in delta:raise ValueError("Incomplete set of positional coefficients")
        x=delta[key]
        if x.shape!=shape or x.dtype!=np.float32 or not np.isfinite(x).all():
            raise ValueError("Invalid positional coefficient "+key)
        if key==MASK:
            base=d.mask_embed
        else:
            layer,tag=key[5:].split("_",1)
            base=d.layers[int(layer)][tag][:,None]
        val=(base.astype(mx.float32)+mx.array(x)*float(strength)).astype(mx.float16)
        if key!=MASK:val=mx.contiguous(val.transpose(1,0,2,3))
        slots[key]=val
    mx.eval(slots)
    if not all(mx.all(mx.isfinite(v)).item() for v in slots.values()):
        raise ValueError("Nonfinite static position table")
    return slots

def wire(g,d):
    """Rewrite arguments before compiling the graph, without extra launches."""
    slots=d.position
    token=[i for i,l in enumerate(g.launches) if l[0]=="dtokens"]
    if len(token)!=1:raise RuntimeError("Expected a single DFlash2 embedding")
    t=token[0]
    name,w,h,threads,args=g.launches[t]
    src=g.sources[name]
    start="uint token=row?124893u:CTL[3];"
    if src.count(start)!=1 or src.count("){\n")<1:
        raise ValueError("Unexpected draft mask implementation")
    # Keep the anchor embedding unchanged. Only the seven masks are learned.
    sig=f", device const half* MASKS [[buffer({len(args)})]]){{\n"
    add="""if(row>0){
    *(device half4*)(H+4*t)=*(device const half4*)(MASKS+4*(t-512));
    return;
}
uint token=CTL[3];"""
    g.sources[name]=src.replace("){\n",sig,1).replace(start,add)
    g.launches[t]=(name,w,h,threads,[*args,g.copy(slots[MASK])])
    for name in ("dpre","dres"):
        old=g.sources[name]
        if old.count("(BASE+")!=2:
            raise ValueError("Unexpected position access "+name)
        g.sources[name]=old.replace("(BASE+","(BASE+row*8192+")
