"""Wide verification after a long document. No calls are executed.
The schema and identifiers come from the input. The reference is used only for scoring.
All short/long mirrors use the same target weights, full-attention KV, local rings.
"""
import json,time,argparse

from setup_model import DATA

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
    # CLI requests may be the first use of the stream. Enter dual mode
    # without a duplicate prefill or a warm request on the same prompt.
    if not s.busy and s.current is None:
        s.clear()
        s.current="dual"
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
