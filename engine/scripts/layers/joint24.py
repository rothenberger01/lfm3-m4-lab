"""Serial, causal tests against both quick M8 and the existing hybrid verifier.
Only live prompts and already confirmed output prefixes may select a wider plan.
"""
from wide24 import CURRENT, wider, memory, json
from pathlib import Path
from transfer import Hybrid,ConfirmedPrefix
from metal_chooser import Transfers
from planner24 import Optimal


from measure import row_hint
from engine24 import build,report

from types import SimpleNamespace
from collections import Counter
from time import perf_counter

class Joint:
    def __init__(self,plans,prepared=False):
        start=perf_counter()
        if any(v.get("slot_rule") for v in plans.values()):
            from periodic24 import Periodic as Carry
        else:
            from carry24 import Carry
        from resident24 import prepare,make
        light=all(v.get("shared") or v.get("only8") for v in plans.values())
        self.h=h=Carry(CURRENT,light)
        self.b=h.quick.v.g
        self.b.l24layers=h.quick.lm.model.layers
        self.pool=h.graphs
        self.orig=h.plan
        self.wides={};self.narrows={};self.choices={}
        self.info={"prior_setup":perf_counter()-start,"prior_memory":memory(),"prior_prices":h.prices,"models":{}}
        if any(v.get("shared") or "res_" in str(v.get("narrow",{})) for v in plans.values()):
            if prepared:
                from weights24 import try_prepare
                self.info["metadata_cache"]=try_prepare(h.quick)
            prepare(h.quick,False)
        for label,spec in plans.items():
            desc=dict(spec=spec)
            m8=spec.get("narrow",{})
            key=json.dumps(m8,sort_keys=True)
            if m8 and key not in self.narrows:self.narrows[key]=build(self.b,m8)
            g=self.narrows.get(key,self.b)
            desc["m8"]=report(self.b,g)
            widths={}
            if "layers" in spec:
                for k,shape in spec["layers"].items():
                    m=int(k)
                    if shape=="stock":
                        widths[m]=self.pool[m];continue
                    sp,bn,band,style=shape.split("-")
                    assert not set(style.split("_"))&{"half","bfh"}
                    cache=(m,shape,bool(spec.get("shared")))
                    if cache not in self.wides:
                        a=perf_counter()
                        if spec.get("shared"):
                            v=make(h.quick,m,int(sp),int(bn),int(band),style=style)
                        else:
                            v=wider(self.pool[16],m,int(sp),int(bn),int(band),style=style)
                        self.wides[cache]=v
                        print("wide build",m,shape,round(perf_counter()-a,3),flush=True)
                    widths[m]=self.wides[cache]
                costs={int(w):v for w,v in spec["prices"].items()}
                assert set(widths)==set(costs)
                planner=Optimal(costs,quick=spec.get("quick",14.2),move=spec.get("move",1),
                     switch=spec.get("switch",.55),probability=spec.get("p",1))
            else:widths=self.pool;planner=self.orig
            self.choices[label]=(g,widths,planner)
            self.info["models"][label]=desc
        self.plans=plans
        self.info.update(ready_memory=memory(),build_s=perf_counter()-start)
    def run(self,c,mode,rep=0,fault=None):
        h=self.h
        g,h.graphs,h.plan=self.choices[mode]
        spec=self.plans[mode]
        h.variant=spec.get("slot_rule")
        h.resume=bool(spec.get("resume",False))
        q=h.quick
        q.v.g=g
        q.a.preencode=spec.get("prepare",True)
        q.v.advance.cycles=spec.get("narrow",{}).get("cycles",3)
        q.v.advance.regs[3]=0
        begin=perf_counter()
        try:
            r=h.run(c,"quick" if spec.get("only8") else "hybrid",rep,fault=fault)
        finally:
            q.v.g=self.b;h.graphs=self.pool;h.plan=self.orig
        r.update(mode=mode,wall_external_ms=1000*(perf_counter()-begin))
        return r
