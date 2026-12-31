"""Device-side stop after EOS, including preencoded M8 runs without a draft."""
import ctypes as C
from pathlib import Path
import os
from metal_graph import Graph
from functools import lru_cache

@lru_cache(maxsize=1)
def api():
    f=C.CDLL(str(Path(os.environ["FASTSRC"]).parent/"bin/conditional.dylib"))
    p=C.c_void_p;i=C.c_int
    for name,t,args in (("switch_open",p,[p,i,i,i]),("switch_close",None,[p]),
                        ("switch_prefill",i,[p,i]),("switch_run",C.c_double,[p,i,i,i,i,i])):
        r=getattr(f,name);r.restype=t;r.argtypes=args
    return f
def attach(g):
    g.indirect=True
    g.ri=g.bytes(24)
    g.reg=g.launches[g.names["advance"]][-1][5]
    g.ncmd=len(g.launches)
    g.add("accept_iteration","uint REG,uint* Dispatch,uint I", """
const bool run=REG[3]==0u && REG[0]<REG[1];
Dispatch[0]=I[0];
Dispatch[1]=run ? ((I[2]==I[3] ? I[1] : I[2])-I[0]) : 0;
Dispatch[2]=I[3];
Dispatch[3]=run ? I[1]-I[3] : 0;
Dispatch[4]=REG[0];
Dispatch[5]=REG[3];
""",[g.reg,g.ri,g.ri],32,32)
    g.__class__=Conditional
class Conditional(Graph):
    def compile(self):
        super().compile()
        self.cond=api()
        self.handle=self.cond.switch_open(self.g,self.ri,self.reg,self.ncmd)
        if not self.handle:raise RuntimeError("Cannot open conditional ICB")
    def __del__(self):
        if getattr(self,"handle",None):
            self.cond.switch_close(self.handle)
            self.handle=None
        super().__del__()
    def preencode(self,n):
        return self.check(self.cond.switch_prefill(self.handle,n))
    def submit(self,start,end,reps,a,b):
        ret=self.cond.switch_run(self.handle,start,end,reps,a,b)
        if ret<0:raise RuntimeError("Conditional dispatch failed "+str(ret))
        self.dispatched+=reps*(end-start-(b-a))
        return ret
    def run(self,first=0,end=None,reps=1):
        if type(first)==str:first=self.names[first]
        if type(end)==str:end=self.names[end]
        return self.submit(first,self.ncmd if end is None else end,reps,first,first)
    def without_drafter(self,reps=1,*,chain=False):
        assert chain or reps==1
        return self.submit(0,self.ncmd,reps,self.names["draft_block"],self.names["chain" if chain else "embed"])
