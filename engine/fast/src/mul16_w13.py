"""W13-only specialization after mul16.specialize has attached m1 planes.

Call before Graph.compile(). Original P, Y and XP bindings are retained.
The c7 layout permutes only the existing 16-bit auxiliary metadata.
The h8 activation kernel is cloned so other 2048-wide layers are untouched.
"""
import numpy as np

CHOICES=("h7","h8","c7","h8c7","h7c7","m1r2","m1r3","h8r2","h8r3")


def rotate(code):
    """[tile, gate/up, iteration, warp, row] -> [tile, warp, row, iteration, gate/up]."""
    src=code.reshape(960,2,4,8,8)
    out=src.transpose(0,3,4,2,1).copy()
    if not np.array_equal(out.transpose(0,4,3,1,2),src):
        raise ArithmeticError("W13 metadata permutation is not reversible")
    return out.reshape(-1)


def rotor(src,mode):
    from mul16 import source_decode
    start=src.index("float2 totals[2][4]={};")
    load=src.index("    uint2 words[2];",start)
    end=src.index("    const uint mask=MASK[block];",load)
    setup="""const uint roster=(first/16u)*8u+sg;
uint4 rotor=((device const uint4*)C)[roster*8u+fr];
"""
    core="""
    uint2 words[2];
    const uint wtile=first/8*(K/64)+block;
    words[0]=*(device const uint2*)(P+wtile*64+2*l);
    words[1]=*(device const uint2*)(P+(wtile+K/64)*64+2*l);
const ushort2 code=as_type<ushort2>(rotor.x); rotor=rotor.yzwx;

    float2 scale[2],bias[2];
    #pragma clang loop unroll(full)
    for(int nt=0;nt<2;++nt){
"""
    core+=source_decode("code[nt]",mode,1,1)
    core+="scale[nt]=float2(sc);bias[nt]=float2(bs);\n}\n"
    return src[:start]+setup+src[start:load]+core+src[end:]


def specialize_one(g,i,mode,label):
    """Specialize one existing m1 launch. C is already in the selected order."""
    if label not in CHOICES:
        raise ValueError(f"Unknown W13 path {label}")
    name,width,height,threads,args=g.launches[i]
    if (not name.startswith("q_envelope_15360_2048_1_1_mul1_")
            or (width,height,threads,len(args))!=(960*256,1,256,6)):
        raise ValueError(f"Expected plain M8 W13 m1, got {name}")
    variant=int(label[1]) if label.startswith("h") else 0
    if variant:
        from w13_mixed import precompute,projection
        sigma,sw,sh,st,bindings=g.launches[i-1]
        if sigma!="sigma_envelope_2048_0" or args[1:4]!=bindings[1:4]:
            raise ValueError("h7/h8 needs the adjacent, unfused W13 preparation")
        tag=f"{sigma}_mixed_w13_{variant}"
        if tag not in g.sources:
            src=g.sources[sigma].replace("void "+sigma+"(","void "+tag+"(")
            g.sources[tag]=precompute(src,variant)
        g.launches[i-1]=(tag,sw,sh,st,bindings)
    tag=f"{name}_w13_{label}"
    red=label.endswith(("r2","r3"))
    if red:
        from w13_grove import SCHEDULE,shader
        groups,tiles,unroll=SCHEDULE[int(label[-1])]
        width=960*groups*32
        threads=groups*tiles*32
    if tag not in g.sources:
        src=g.sources[name].replace("void "+name+"(","void "+tag+"(")
        if "c7" in label:
            src=rotor(src,mode)
        if variant:
            src=projection(src,variant)
        if red:
            src=shader(src,groups,tiles,unroll)
        g.sources[tag]=src
    g.launches[i]=(tag,width,height,threads,args)


def specialize(g,recipe,base_specialize):
    """Route e.g. 142000+h8c7 into this wrapper from mul16.specialize."""
    from mul16 import Format
    base,_,key=recipe.partition("+")
    if key not in CHOICES or not base.startswith("1"):
        raise ValueError(f"Expected six digits starting with 1 and one of {CHOICES}")
    ledger=base_specialize(g,base)
    slots=set()
    layers=0
    for i,(name,_,_,_,args) in enumerate(g.launches):
        if not name.startswith("q_envelope_15360_2048_1_1_mul1_"):
            continue
        start,wide,zero=map(int,name.rsplit("_",3)[1:])
        mode=Format(start,bool(wide),bool(zero))
        slot=args[-1]
        if g.sizes[slot]!=15360*(2048//64)*2:
            raise ValueError("Unexpected W13 metadata size")
        if "c7" in key and slot not in slots:
            constant=slot in g.constants
            view=g.view(slot,np.uint16)
            view[:]=rotate(view)
            if constant:
                g.constants.add(slot)
        slots.add(slot)
        specialize_one(g,i,mode,key)
        layers+=1
    if layers!=24 or len(slots)!=24:
        raise ValueError(f"Expected 24 separate W13 compact planes, got {layers}, {len(slots)}")
    active={entry[0] for entry in g.launches}
    g.sources={name:src for name,src in g.sources.items() if name in active}
    ledger.update(recipe=recipe,w13_path=key,w13_count=layers)
    return ledger
