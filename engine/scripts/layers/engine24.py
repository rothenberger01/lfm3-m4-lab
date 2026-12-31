"""Build immutable variants from the pinned M8 verifier. Serial use only."""
from setup_model import np,quick,digest,DATA,LAB,WORK
from machinery import add,fork,KEYS
from transforms import emit,once
from collections import defaultdict
import re,copy,time

def key_of(name):
    n,k,gate=map(int,name.split("_")[2:5])
    if n==2048:return "w2" if k==7680 else "w1"
    return {3088:"att",6144:"conv",15360:"w13"}[n]

def checked_source(g):
    return digest((g.source or "").encode())

def assemble(b,plan):
    """Keep the launch index of each stage even when fusing adjacent stages."""
    g=fork(b)
    by={b.names[f"{i}_{stage}"]:(i,stage)for i in range(24) for stage in ("w0","w1","w13","w2")}
    all_marks=defaultdict(list)
    for mark,index in b.names.items():all_marks[index].append(mark)
    g.plan=copy.deepcopy(plan)
    g.ref_launches={}
    i=0
    while i<len(b.launches):
        g.ref_launches[i]=len(g.launches)
        if i in by:
            layer,stage=by[i]
            p=b.launches[i+1]
            key=key_of(p[0])
            label=plan.get(str(layer),{}).get(key,plan.get(key,"ref"))
            emit(g,b,i,label,b.launches[i][-1][0],p[-1][4])
            g.ref_launches[i+1]=g.ref_launches[i]+1
            i+=2;continue
        line=b.launches[i]
        add(g,line,b.sources[line[0]])
        i+=1
    g.ref_launches[i]=len(g.launches)
    g.names={name:g.ref_launches[at]for name,at in b.names.items()}
    if plan.get("join") or plan.get("tree") or plan.get("stop") or plan.get("sigma") or plan.get("earlypack"):
        from joining24 import adjust
        adjust(g,plan)
    if plan.get("extra"):raise ValueError("Unknown projection transform")
    g.hint=plan.get("hint",0)
    if plan.get("icb"):g.indirect=True
    if plan.get("conditional"):
        from conditional24 import attach
        attach(g)
    used={x[0]for x in g.launches}
    g.sources={k:v for k,v in g.sources.items()if k in used}
    assert set(g.sources)==used
    return g
def build(b,plan):
    g=assemble(b,plan)
    try:g.compile()
    except BaseException:
        (WORK/"failed-build.metal").write_text(g.source or "")
        raise
    assert g.names["embed"]+1==g.names["0_w0"]
    return g
def report(b,g):
    return dict(launches=len(g.launches),target=g.names["lm_head"]-g.names["0_w0"],
        unique=len(g.sources),source=checked_source(g),extra_bytes=sum(g.sizes.values())-sum(b.sizes.values()))
