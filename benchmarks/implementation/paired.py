"""Counterbalance attention and proposer lookback with identical full storage.
Does not time initial reading. Use longbench.py to time the compact physical ring."""
from prompts import ROOT,read,digest
from longbench import files
import argparse,time,json,random
def graphs(b,cap,grid,cut=64):
    from machinery import fork,add
    from shared import add as split
    from ring import V2,one
    ori=(V2/"attention_long.metal").read_text()
    ans={}
    for tag,(tile,history) in grid.items():
        if not tile and not history:
            ans[tag]=b;continue
        g=fork(b)
        offsets={}
        hits=0
        for i,line in enumerate(b.launches):
            offsets[i]=len(g.launches)
            name=line[0]
            src=b.sources[name]
            if name=="attention_fa" and tile:
                split(g,ori,line[-1],cap,tile)
                hits+=1
                continue
            if name=="datt" and history:
                src=one(src,"for(uint src=sg;src<logical_len;src+=32){",f"""
const uint omit=prefix>{cut+history}u?prefix-{cut+history}u:0u;
for(uint a=sg;a<logical_len-omit;a+=32){{
    const uint src=a<{cut}u?a:a+omit;""")
            add(g,line,src)
        offsets[len(b.launches)]=len(g.launches)
        g.names={k:offsets[v]for k,v in b.names.items()}
        assert hits==(6 if tile else 0)
        assert not history or ("const uint omit=" in g.sources["datt"])
        g.compile()
        ans[tag]=g
    return ans

def design(which):
    tile="4x1x8"
    if which=="factor":
        return {"full":(None,0),"full_tile":(tile,0),"window":(None,1024),"window_tile":(tile,1024)}
    if which=="window":
        return {"w"+str(w):(tile,w) for w in (64,128,256,512,1024,2048,4096)}
    if which=="tiles":
        return {shape:(shape,0) for shape in
                ("4x1x8","4x2x4","1x4x4_c2e1u1","2x2x4_c2e1u1","2x2x4_c2e1u2")}
    raise ValueError(which)
def plan(cases,grid,rep):
    rng=random.Random(82773)
    for c in cases:
        for r in range(rep):
            if r%2==0:
                order=list(grid)
                rng.shuffle(order)
            for key in order if r%2==0 else reversed(order):
                yield c,r,key
def select(opt,items):
    targets=opt.only or [4352,8448,16640,32000]
    return [c for c in items if len(c["tokens"])in targets and c["group"]in ("prose","code")]
def reuse(n,kind):
    if kind=="tiles":
        from slices import cut
        return cut(n-1,32)[0]
    return 2048*(n//2048)
def run(opt,carried=None):
    from ring import make
    from stream import Stream
    out=ROOT/"paired"/opt.tag
    assert not out.exists()
    dataset=getattr(opt,"set","sweep")
    inputs,gold=files(dataset)
    inputs=select(opt,inputs)
    assert inputs and opt.reps%2==0 and opt.reps>0
    tile_study=opt.design=="tiles"
    if carried:
        worker,b=carried
        q=worker.q
        assert worker.snapshot and worker.grain==32 and tile_study
    else:
        q=make({"sweep":32768,"extended":65536,"xl":131072}[dataset],window=1024 if tile_study else 0)
        b=q.v.g
        worker=Stream(q,grain=32 if tile_study else 0)
    grid=design(opt.design)
    models=graphs(b,q.v.cap,grid)
    conf=dict(args=vars(opt),grid=grid,carried=bool(carried),metal={k:digest(g.source.encode())for k,g in models.items()})
    out.mkdir(parents=True)
    (out/"config.json").write_text(json.dumps(conf,indent=2)+"\n")
    warm=files("edge")[0][0]
    for key,g in (() if carried else models.items()):
        q.v.g=g
        assert worker.ask(warm,"cold")["ids"]==files("edge")[1][warm["id"]]["ids"]
    last=None
    with (out/"runs.jsonl").open("x") as f:
        for i,(c,r,key) in enumerate(plan(inputs,grid,opt.reps)):
            n=len(c["tokens"])
            if n!=last:
                q.v.g=b
                if not carried:worker.clear()
                z=worker.ask(dict(c,cap=2))
                assert z["ids"]==gold[c["id"]]["ids"][:2]
                if carried:assert z["reused"]==reuse(n,opt.design)
                if tile_study:
                    for test in models.values():
                        q.v.g=test
                        testrow=worker.ask(dict(c,cap=12))
                        assert testrow["ids"]==gold[c["id"]]["ids"][:12]
                        assert testrow["reused"]==reuse(n,opt.design)
                last=n
            q.v.g=models[key]
            row=worker.ask(c)
            row.update(variant=key,rep=r,group=c["group"])
            print(json.dumps(row,separators=(",",":")),file=f,flush=True)
            print(i,c["id"],key,r,len(row["accepted"]),round(row["after_tps"],2),row["thermal"],flush=True)
            assert not row["fallback"]and row["ids"]==gold[c["id"]]["ids"]
            assert row["reused"]==row["draft_reused"]==reuse(n,opt.design)
    check(opt.tag)
def check(tag):
    path=ROOT/"paired"/tag
    conf=json.loads((path/"config.json").read_text())
    opt=argparse.Namespace(**conf["args"])
    grid=design(opt.design)
    assert json.loads(json.dumps(grid))==conf["grid"]
    inputs,gold=files(getattr(opt,"set","sweep"))
    jobs=list(plan(select(opt,inputs),grid,opt.reps))
    rows=read(path/"runs.jsonl")
    for (c,r,key),row in zip(jobs,rows,strict=True):
        assert (row["variant"],row["id"],row["rep"])==(key,c["id"],r)
        assert row["input_hash"]==c["input_hash"] and row["nt"]==len(c["tokens"])
        assert row["reused"]==row["draft_reused"]==reuse(row["nt"],opt.design)
        assert row["ids"]==gold[c["id"]]["ids"]and not row["fallback"]
        assert row["n"]==1+sum(row["accepted"])==len(row["ids"])
        assert abs(row["after_tps"]-1000*(row["n"]-1)/(row["total_ms"]-row["ttft_ms"]))<1e-6
    assert rows
    print(tag,len(rows),"ok",sum(x["n"] for x in rows))
    return conf,rows
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--only",nargs="+",type=int)
    p.add_argument("--design",choices=["factor","window","tiles"],default="factor")
    p.add_argument("--set",choices=["sweep","extended","xl"],default="sweep")
    p.add_argument("--reps",type=int,default=2)
    a=p.parse_args()
    if a.set!="sweep" and a.design!="tiles":p.error("Use --design tiles for larger inputs")
    if not a.only and a.set!="sweep":a.only=[64768]if a.set=="extended"else[129280]
    assert a.tag.replace("_","").isalnum()
    run(a)
