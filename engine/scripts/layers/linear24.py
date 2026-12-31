"""Specialise only a linear proposal chain. The DFlash tree and its KV writes
are left alone. None of these kernels decides whether a token is acceptable."""
from transforms import once
from types import MethodType
def linear_set(self,tokens,parents,pos,prev):
    m=self.m
    if (pos+m>self.cap or len(tokens)!=m or parents!=list(range(-1,m-1)) or
            list(prev)!=list(range(len(prev)))):
        raise ValueError("Expected a contiguous chain and a committed input prefix")
    self.prepare(tokens[0],pos,prev)
    self.inputs[:]=tokens
    self.positions[0]=pos
def specialize(v):
    g=v.g
    for i,(name,w,h,t,b) in enumerate(g.launches):
        if name=="commit_state":
            assert w==13*512+44*32
            g.launches[i]=(name,13*512,h,t,b)
            p=g.sources[name]
            g.sources[name]=p[:p.index("} else {\n    uint col=i-13*512")]+"}\n}\n"
    q=g.sources
    for group in ("sw","fa"):
        name="attention_"+group
        q[name]=once(q[name],"bool TREE=true;","bool TREE=false;")
        name="prepare_"+group
        q[name]=once(q[name],"bool OFFSETS=true;","bool OFFSETS=false;")
    q["tree7"]=once(q["tree7"],"min(uint(5 + M), PATH[row * 7 + j])","row + j")
    # No DFlash read follows a successful handoff. On a rejected proposal the
    # cold retry recomputes its own taps from scratch.
    q["residual_tap"]=once(q["residual_tap"],"*((device B4*)(TAPS+threadgroup_position_in_grid.x*10240+4*t))=a;","")
    v.set=MethodType(linear_set,v)
