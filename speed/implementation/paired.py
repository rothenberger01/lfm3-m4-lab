"""Paired serial tests of Metal command lists. Direction is randomized by case.
The fixed-state microbenchmark measures *time only*, never tokens/s.
Tag = d (direct) or i (ICB) : thread hint : weight placement : cycles [: kernel or k16/k32].
"""
import argparse,random,os,sys,json,statistics,gc
from time import perf_counter as clock
from pathlib import Path
import numpy as np
from cli import Settings
from native import make_native,prefill
from run import id_hash

def emit(**x):
    print(json.dumps(x,allow_nan=False),flush=True)

def shortlist(g,k,big):
    """Shrink buffers logically. No copies of target/draft weights or caches."""
    assert k in (4,8,16,32) and k<=big
    g.sources=g.sources.copy()
    g.launches=g.launches.copy()
    seen=set()
    for i,(name,w,h,t,b) in enumerate(g.launches):
        if name not in ("dtop","dmerge","dlattice","dexpand","prior_vote"):continue
        assert name not in seen
        seen.add(name)
        letter="K" if name=="prior_vote" else "Q"
        marker=f"constexpr int {letter}={big};"
        code=g.sources[name]
        assert code.count(marker)==1,(name,letter)
        g.sources[name]=code.replace(marker,f"constexpr int {letter}={k};")
        if name=="dlattice":w,t=32*k*k,32*k
        if name=="prior_vote":w=((7*k+127)//128)*128
        g.launches[i]=(name,w,h,t,b)
    assert len(seen-{"prior_vote"})==4

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tags",nargs="+",default=["d:0:0:3","i:0:0:3"])
    p.add_argument("--split",choices=("dev","extended","tuning","tool_dev","record_dev","shape_dev","bulk_dev"),default="dev")
    p.add_argument("--repeat",type=int,default=9)
    p.add_argument("--only",nargs="+")
    p.add_argument("--generation",action="store_true")
    p.add_argument("--mode",default="foldz1")
    p.add_argument("--seed",type=int,default=285393)
    p.add_argument("--guide",default="none")
    p.add_argument("--max",type=int,default=0)
    p.add_argument("--screen")
    p.add_argument("--slots",type=int,default=0)
    p.add_argument("--peer",type=float,default=0.)
    p.add_argument("--cache-mb",type=int)
    p.add_argument("--draft-calibration")
    p.add_argument("--k",type=int,default=16,choices=[4,8,16,32])
    p.add_argument("--fast-prompt",action="store_true")
    p.add_argument("--prompt-ops")
    p.add_argument("--metadata")
    p.add_argument("--tied",action="store_true")
    opt=p.parse_args()
    configs={}
    for tag in opt.tags:
        i,h,p,c,*modes=tag.split(":")
        assert len(modes)<=1
        assert i in ("i","d") and int(h) in (0,1,256,512,1024) and 1<=int(c)<=16 and int(p) in (0,1,2,4,5,6)
        configs[tag]=(i=="i",int(h),int(p),int(c),modes[0] if modes else opt.mode)
    if len(set(cfg[2] for cfg in configs.values())|{0})>2:
        raise ValueError("Limit to one alternate set of weights per test.")
    rng=random.Random(opt.seed)
    cases=json.loads(Path(f"tests/{opt.split}.json").read_text())
    selected=[c for c in cases if c["id"]!="warmup" and (not opt.only or c["id"] in opt.only)]
    assert selected and not set(opt.only or [])-{c["id"] for c in selected}
    cfg=Settings(os.environ["TARGET"],mode=opt.mode,cycles=max(x[3] for x in configs.values()),
                 k=opt.k,draft_calibration=None,native_tail=opt.fast_prompt,
                 shared_weights="all" if opt.fast_prompt else None,
                 prefill_packed="tile_m" if opt.fast_prompt else None,
                 prefill_fusion="auto" if opt.fast_prompt else None)
    cfg.guide=opt.guide
    cfg.metadata=opt.metadata
    cfg.tied=opt.tied
    cfg.prompt_ops=opt.prompt_ops
    cfg.screen=opt.screen
    cfg.slots=opt.slots
    cfg.peer=opt.peer
    cfg.draft_calibration=opt.draft_calibration
    if opt.cache_mb is not None:
        import mlx.core as mx
        mx.set_cache_limit(opt.cache_mb*1024**2)
    execute,tok,reset,peak=make_native(cfg)
    engine=execute.__self__
    v=engine.v
    base=v.g
    graphs={(False,0,0,opt.mode):base}
    storage={0:base}
    for indirect,hint,place,_,mode in configs.values():
        key=(indirect,hint,place,mode)
        if key not in graphs:
            source=storage.get(place,base)
            g=source.mirror(indirect,hint,placement=place if place not in storage else 0)
            if mode=="prime":
                if not opt.generation:raise ValueError("Prime requires a full request")
            elif mode.startswith("attn_"):
                from stripe_attn import replace
                g.sources=source.sources.copy()
                g.launches=list(source.launches)
                replace(g,mode[5:],v.m,v.cap,cfg)
            elif mode.startswith("bound_"):
                from bounds_head import install
                install(g,mode[6:])
            elif mode.startswith("m") and len(mode.split("+")[0])==7 and mode[1:7].isdigit():
                from mul16 import specialize
                specialize(g,mode[1:])
            elif mode in ("gschema","gchain","grecords","gseries"):
                if opt.guide not in ("chain","records","series") or not opt.generation:
                    raise ValueError("Guide ablations require a compatible graph and live generation")
            elif mode in ("k4","k8","k16","k32"):
                shortlist(g,int(mode[1:]),opt.k)
            elif mode in ("fuse1","fuse2","fuse3","fuse4","fuse5","fuse6"):
                from fuse_sandwich import fuse
                fuse(g,int(mode[-1]))
            elif mode!=opt.mode:
                from variants import switch_projection
                if place:raise ValueError("Do not vary the placement and projections at once")
                switch_projection(engine,g,mode)
            g.compile()
            if mode==opt.mode:storage[place]=g
            graphs[key]=g
    emit(settings=vars(opt),weights=sum(base.sizes[i] for i in base.constants),allocated=base.mb(True))
    def select(tag):
        i,h,p,c,mode=configs[tag]
        v.g=graphs[i,h,p,mode]
        v.device.g=v.g
        engine.alloc=v.g.mb()
        v.advance.cycles=c
        cfg.preencode=mode=="prime"
        cfg.guide=mode[1:] if mode in ("gschema","gchain","grecords","gseries") else opt.guide
        return v.g,c
    def real(tag,case,rep):
        g,count=select(tag)
        reset()
        cap=min(case["cap"],opt.max) if opt.max else case["cap"]
        ids,ttft,total,info=execute({k:case[k] for k in ("tokens","tools") if k in case},cap)
        if info.get("conservative_fallback"):
            raise RuntimeError("Unexpected fallback")
        if rep<0:return
        n=len(ids)-1
        passes=info["passes"]
        gpu=sum(info["gpu_ms"])
        wall=1e3*(total-ttft)
        emit(tag=tag,rep=rep,case=case["id"],ttft_ms=ttft*1e3,n=n+1,decode_ms=wall,
             gpu_ms=gpu,passes=passes,submitted=sum(info["cycles_submitted"]),tps=n*1000/wall,
             prompt_hash=id_hash(case["tokens"]),output_hash=id_hash(ids),
             native_dispatches=info["metal_dispatches"],peak=peak(),
             preencoded_hits=info.get("preencoded_hits",0))
        return n,wall,gpu,passes,id_hash(ids)
    if opt.generation:
        warm=next(c for c in cases if c["id"]=="warmup")
        for tag in configs:real(tag,warm,-1)
    else:
        # Leave the state at the end of a real prefill. Read-only prefix.
        # CTL[2]=0 and REG[3]=1 prevent advancing and changing this prefix.
        selected=selected[:1]
        prompt=selected[0]["tokens"]
        first,ctx,taps=prefill(engine.lm,prompt)
        v.reset(ctx,len(prompt))
        v.device.reset(engine.d,taps)
        if v.device.adaptive:v.device.adaptive.reset(prompt+[first])
        v.prepare(first,len(prompt),[])
        v.advance.regs[:]=[1,100,0,1,0,0]
        def fixed(tag,case,rep):
            g,count=select(tag)
            start=clock()
            gpu=g.run("draft_block",reps=count)
            wall=1e3*(clock()-start)
            digest=id_hash(v.answers.tolist())
            if rep<0:return
            emit(tag=tag,rep=rep,case=case["id"],ms=wall/count,gpu_ms=gpu/count,
                 host_ms=(wall-gpu)/count,passes=count,hash=digest)
            return 0,wall,gpu,count,digest
        for _ in range(2):
            for tag in configs:fixed(tag,selected[0],-1)
    run=real if opt.generation else fixed
    results={tag:[] for tag in configs}
    baseline=opt.tags[0]
    # The shortlist, guide and draft vocabulary ranking determine proposals.
    # A bounded head passes coarse scores to the topic selector, never to
    # the greedy verifier. Different proposal policies may use a different
    # number of verifications for the identical checked output.
    def proposal_key(mode):
        return (int(mode[1:]) if mode in ("k4","k8","k16","k32") else opt.k,
                mode[1:] if mode in ("gschema","gchain","grecords","gseries") else opt.guide,
                mode if mode.startswith("bound_") else "full")
    policy={tag:proposal_key(row[-1]) for tag,row in configs.items()}
    observed={}
    for r in range(opt.repeat):
        choices=list(selected)
        rng.shuffle(choices)
        if not r%2:orders={}
        for case in choices:
            key=case["id"]
            if not r%2:orders[key]=rng.sample(list(configs),len(configs))
            order=orders[key][::-1] if r%2 else orders[key]
            gc.collect()
            pair={}
            for tag in order:
                pair[tag]=run(tag,case,r)
            if len({stat[-1] for stat in pair.values()})!=1:
                raise RuntimeError(f"Output mismatch at {key} rep {r}")
            if opt.generation:
                for tag,stat in pair.items():
                    ident=(key,policy[tag])
                    if observed.setdefault(ident,stat[3])!=stat[3]:
                        raise RuntimeError(f"Different verification count at {key} rep {r} {tag}")
            for tag,(n,w,g,k,_) in pair.items():
                results[tag].append((n,w,g,k,w/k/(pair[baseline][1]/pair[baseline][3])))
    for tag,samples in results.items():
        stats=np.array(samples)
        n,w,g,k,_=stats.sum(axis=0)
        emit(summary=tag,num=len(samples),ms=w/k,ms_median=float(np.median(stats[:,1]/stats[:,3])),
             gpu_ms=g/k,host_ms=(w-g)/k,paired_median=float(np.median(stats[:,-1])),
             paired_quartiles=np.quantile(stats[:,-1],[.25,.75]).tolist(),
             **({"tps":1000*n/w,"tokens":int(n),"passes":int(k),
                 "accepted_mean":n/k} if opt.generation else {}))
    v.g=base
    v.device.g=base

if __name__=="__main__":main()
