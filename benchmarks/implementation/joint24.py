"""Serial, causal tests against both quick M8 and the existing hybrid verifier.
Only live prompts and already confirmed output prefixes may select a wider plan.
"""
from wide24 import *
from pathlib import Path
from transfer import Hybrid,ConfirmedPrefix
from metal_chooser import Transfers
from planner24 import Optimal
from bench import interleaved
from inputs import cases
from measure import row_hint
from engine24 import build,report
from evaluate24 import simple
from types import SimpleNamespace
from collections import Counter
from time import perf_counter

def archive(tag):
    if tag=="transfer":
        root=CURRENT/"transfer"
        names=json.loads((root/"meta.json").read_text())["groups"]
        names={v:k for k,lst in names.items() for v in lst}
        qs=json.loads((root/"cases.json").read_text())
        for c in qs:
            c["input_hash"]=digest(str(c["tokens"]).encode())
            c["group"]=names[c["id"]]
    elif tag.startswith("held"):
        root=DATA/tag;qs=json.loads((root/"inputs.json").read_text())
    else:
        root=location(tag);qs=get_batch(tag)
    ref={x["id"]:x for x in read(root/"reference.jsonl")}
    for c in qs:
        c["batch"]=tag
        assert c["input_hash"]==ref[c["id"]]["input_hash"]==digest(str(c["tokens"]).encode())
    return qs,ref

def select(tags,only):
    prompts=[];refs={}
    for tag in tags:
        qs,ref=archive(tag)
        for c in qs:
            if only and c["id"]not in only:continue
            assert c["id"]not in refs
            prompts.append(c);refs[c["id"]]=ref[c["id"]]
    assert prompts and (not only or len(prompts)==len(only))
    return prompts,refs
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

def test(a):
    root=DATA/"runs"/a.name
    assert not root.exists()
    plans=json.loads(a.plans if not a.plans.startswith("@")else Path(a.plans[1:]).read_text())
    prompts,refs=select(a.sets,a.only)
    session=Joint(plans)
    warm=cases(True)[0]
    ww=archive("transfer")[0][0]
    for m in plans:
        for w in [warm,ww]:
            r=session.run(w,m,-1)
            if w==ww:print("warm",m,r["n"],round(r["tps"],1),Counter(r["path"]))
    root.mkdir(parents=True,exist_ok=False)
    detail=[dict(id=c["id"],input_hash=c["input_hash"],group=c["group"],cap=c["cap"],batch=c["batch"],nt=len(c["tokens"])) for c in prompts]
    dump(root/"metadata.json",dict(args=vars(a),info=session.info,inputs=detail))
    rs=[];start=time.perf_counter()
    with (root/"runs.jsonl").open("x")as f:
        for rep,c,i,m in interleaved(prompts,list(plans),a.reps,a.seed):
            r=session.run(c,m,rep)
            ids=r["ids"]
            gold=refs[c["id"]]["ids"]
            assert refs[c["id"]]["input_hash"]==r["input_hash"]
            ix=next((j for j,(x,y)in enumerate(zip(ids,gold))if x!=y),min(len(ids),len(gold))if len(ids)!=len(gold) else -1)
            r.update(group=c["group"],batch=c["batch"],order=i,prompt_tokens=len(c["tokens"]),thermal=r["thermal_state"],
                     first_diff=ix,fallback=r["transfer"].get("conservative",False))
            print(json.dumps(r,separators=(",",":")),file=f,flush=True)
            if ix>=0 or r["fallback"]:print("ERROR",c["id"],m,ix,r["fallback"])
            rs.append(r)
            if i==len(plans)-1:
                print(rep,c["id"],r["n"],simple(rs[-len(plans):],plans),
                     Counter(r["path"]),round(perf_counter()-start,1),state(),flush=True)
    print("all",simple(rs,plans),len(rs),sum(r["n"]for r in rs),"errors",sum(r["first_diff"]>=0 or r["fallback"] for r in rs))
    for group in sorted({r["group"]for r in rs}):
        print(group,simple([r for r in rs if r["group"]==group],plans))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name");p.add_argument("plans")
    p.add_argument("--sets",nargs="+",default=["transfer"])
    p.add_argument("--only",nargs="+");p.add_argument("--reps",type=int,default=2)
    p.add_argument("--seed",type=int,default=23173)
    test(p.parse_args())
