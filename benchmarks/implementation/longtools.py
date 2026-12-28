"""Wide verification after a long document. No calls are executed.
The schema and identifiers come from the input. The reference is used only for scoring.
All short/long mirrors use the same target weights, full-attention KV, local rings.
"""
import json,time,argparse
from prompts import ROOT,read,digest
from setup_model import DATA
from longbench import files
from process_metrics import memory
def machine(capacity,span,tile,widths,options=None,shared=False):
    from ring import make,V2,one
    from periodic24 import Periodic
    from planner24 import Optimal
    from paired import graphs
    from resident24 import make as expand
    from machinery import fork,add
    from shared import add as attention
    from stream import Stream
    body=(V2/"attention_long.metal").read_text()
    # The linear verifier specializes TREE to false before compilation.
    tagged=one(body,"prefix+clamp(PATH[m*9u],1u,8u)","prefix+(TREE?clamp(PATH[m*9u],1u,8u):m+1u)")
    tagged=one(tagged,"a<prefix?a:prefix+min(7u,PATH[m*9u+1u+a-prefix])",
               "(!TREE||a<prefix)?a:prefix+min(7u,PATH[m*9u+1u+a-prefix])")
    q=make(capacity,attention="constexpr bool TREE=true;\n"+tagged,window=1024)
    narrow=graphs(q.v.g,q.v.cap,{"tile":(tile,0)})["tile"]
    q.v.g=q.base
    plan=json.loads((DATA/"v24.json").read_text())["v24"]
    h=Periodic.__new__(Periodic)
    h.quick=q;h.prices={};h.graphs={};h.resume=True
    h.choices={shape:{} for shape in [tile]+(options or [])}
    for width in widths:
        k=str(width)
        sp,bn,band,style=plan["layers"][k].split("-")
        v=expand(q,width,int(sp),int(bn),int(band),style=style)
        b=v.g
        for profile,versions in h.choices.items():
            g=fork(b)
            offsets={};hits=0
            for j,line in enumerate(b.launches):
                n=line[0]
                offsets[j]=len(g.launches)
                if n=="attention_fa":
                    attention(g,body,line[-1],v.cap,profile,chain=width)
                    hits+=1
                else:add(g,line,b.sources[n])
            offsets[len(b.launches)]=len(g.launches)
            g.names={k:offsets[j]for k,j in b.names.items()}
            assert hits==6
            g.compile()
            versions[width]=g
        v.g=h.choices[tile][width]
        h.graphs[width]=v
        h.prices[width]=plan["prices"][k]
        print("verified-chain graph",width,len(g.launches),flush=True)
    # Reuse frozen short-input prices. This is an ablation, not a claim that
    # these prices minimize runtime at long context.
    h.plan=Optimal(h.prices,quick=plan["quick"],move=plan["move"],switch=plan["switch"])
    q.v.g=narrow
    if shared:
        from arena import Arena
        assert span==32
        return h,Arena(q,grain=32,shared=True)
    return h,Stream(q,grain=span)
def request(h,s,c,rep,kind):
    from slot_match24 import parse
    from periodic24 import now
    if kind=="narrow":
        r=s.ask(c)
        return dict(r,variant=kind,rep=rep,path=[8]*len(r["accepted"]),transfer={})
    q=h.quick
    begin=now()
    slots=parse(c["tokens"],c["tools"])
    if not slots:raise ValueError("Test requires an extractable list")
    h.variant=kind
    assert not s.busy and s.current=="dual"
    h.prompt=c["tokens"];h.tools=c["tools"];h.held=None
    s.length=len(c["tokens"]);s.dual=True;s.drafted=False
    s.step=dict(reused=0,saved=0,draft_reused=0,draft_ms=0.,model_ms=None,reset_ms=None)
    def prefill(tokens):
        out=s.finish(tokens)
        h.held=out[2]
        return out
    q.finish_prompt=prefill;q.v.device.reset=s.draft
    q.v.advance.regs[3]=0
    s.busy=True
    try:
        r=h.walk(c,"hybrid",rep,slots,begin)
        if not s.drafted and s.step["saved"]!=s.step["reused"]:s.clear()
    except BaseException:
        s.clear()
        raise
    finally:
        q.on_tokens=None;del q.finish_prompt;del q.v.device.reset
        h.held=h.prompt=h.tools=None
        s.busy=False
    info=r["transfer"]
    assert not info["retry"] and not info.get("conservative",False)
    return dict(r,variant=kind,nt=len(c["tokens"]),after_tps=r["tps"],thermal=r["thermal_state"],fallback=False,**s.step)
def run(a):
    dest=ROOT/"longtools"/a.tag
    assert not dest.exists() and a.reps>0
    cs,refs=files(a.set)
    cases=[c for c in cs if not a.only or len(c["tokens"])in a.only]
    budget=max(len(c["tokens"])+c["cap"]for c in cases)
    capacity=next(size for size in (32768,65536,131072,262144)if budget<=size)
    t=time.perf_counter()
    h,s=machine(capacity,a.grain,a.tile,a.widths,a.duels,shared=capacity>65536)
    if a.duels:
        assert a.reps%2==0 and a.tile not in a.duels and len(set(a.duels))==len(a.duels)
        a.modes=["direct"]+a.duels
    meta=dict(args=vars(a),build_s=time.perf_counter()-t,capacity=capacity,prices=h.prices,
             metal={w:digest(v.g.source.encode())for w,v in h.graphs.items()},
             narrow=digest(h.quick.v.g.source.encode()),**memory())
    if a.duels:meta["variants"]={k:{w:digest(v.source.encode())for w,v in views.items()} for k,views in h.choices.items()}
    dest.mkdir(parents=True)
    (dest/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    with (dest/"runs.jsonl").open("x")as f:
        for c in cases:
            s.clear()
            warm=s.ask(dict(c,cap=2))
            assert warm["ids"]==refs[c["id"]]["ids"][:2]
            print("input",c["id"],round(warm["ttft_ms"],1),"ms",flush=True)
            for rep in range(a.reps):
                for variant in a.modes if rep%2==0 else reversed(a.modes):
                    if not a.duels:r=request(h,s,c,rep,variant)
                    else:
                        key=a.tile if variant=="direct" else variant
                        for w,v in h.graphs.items():v.g=h.choices[key][w]
                        r=request(h,s,c,rep,"direct")
                        r["variant"]=variant
                        assert r["path"]==r["accepted"]==[80,72]
                    r["warmup_ms"]=warm["ttft_ms"]
                    valid=r["ids"]==refs[c["id"]]["ids"]and not r["fallback"]
                    r["verified"]=valid
                    print(json.dumps(r,separators=(",",":")),file=f,flush=True)
                    print(c["id"],rep,variant,r["n"],r["reused"],round(r["ttft_ms"],1),round(r["after_tps"],1),
                          len(r["accepted"]),r["path"][:6],valid,flush=True)
                    if not valid:
                        ref=refs[c["id"]]["ids"]
                        i=next((i for i,(u,v)in enumerate(zip(ref,r["ids"]))if u!=v),min(len(ref),r["n"]))
                        print("diff",i,r["ids"][i:i+3],ref[i:i+3],flush=True)
                        raise SystemExit(2)
    check(a.tag)
def check(tag):
    d=ROOT/"longtools"/tag
    info=json.loads((d/"config.json").read_text())
    a=argparse.Namespace(**info["args"])
    cs,refs=files(getattr(a,"set","calls"))
    cases=[c for c in cs if not a.only or len(c["tokens"])in a.only]
    rows=read(d/"runs.jsonl")
    jobs=[(c,rep,k)for c in cases for rep in range(a.reps) for k in (a.modes if rep%2==0 else reversed(a.modes))]
    for r,(c,rep,k) in zip(rows,jobs,strict=True):
        assert (r["id"],r["input_hash"],r["rep"],r["variant"])==(c["id"],c["input_hash"],rep,k)
        assert r["verified"]and not r["fallback"]and r["ids"]==refs[c["id"]]["ids"]
        assert r["n"]==len(r["ids"])==1+sum(r["accepted"])
        assert r["nt"]==len(c["tokens"])and len(r["accepted"])==len(r["path"])
        assert all(0<x<=w for x,w in zip(r["accepted"],r["path"],strict=True))
        assert abs(r["after_tps"]-1000*(r["n"]-1)/(r["total_ms"]-r["ttft_ms"]))<1e-5
    print(tag,len(rows),sum(r["n"]for r in rows),"checked")
    return info,rows
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--widths",nargs="+",type=int,default=[8,16,32,48,64,72,80])
    p.add_argument("--only",nargs="+",type=int)
    p.add_argument("--modes",nargs="+",choices=["narrow","direct","bind"],default=["narrow","direct"])
    p.add_argument("--reps",type=int,default=2)
    p.add_argument("--grain",type=int,choices=[0,32,64],default=0)
    p.add_argument("--set",choices=["calls","callxl","callmax"],default="calls")
    p.add_argument("--tile",default="4x1x8",choices=["4x1x8","4x2x4","2x2x4_c2e1u1","2x2x4_c2e1u2","1x4x2_c2e1u1","1x4x4_c2e1u1"])
    p.add_argument("--duels",nargs="+",help="Change only wide attention. Alternate candidate order every repetition.")
    a=p.parse_args()
    assert a.tag.replace("_","").isalnum()
    run(a)
