"""Alternate serial decoder runs M,A,A,M on the same two loaded models.
One command queue is allowed to finish before timing the next model.
Keep the two input representations and caches entirely independent.
Comparisons here concern the phase after the first token, not reading.
"""
import json,argparse,time,statistics
from prompts import ROOT,read,digest,EOS
from control import sources,copy_prefix,jobs
from stats import rate
from setup_model import load
from longbench import files

def tasklist(tests,reps):
    for c,rep in jobs(tests,reps):
        order=("mlx","engine")if rep%2==0 else ("engine","mlx")
        for model in order:yield c,rep,model

def run(a):
    import mlx.core as mx
    from mlx_lm.generate import generate_step,generation_stream
    from process_metrics import memory,state
    from arena import Arena
    from ring import make
    directory=ROOT/"interleave"/a.tag
    resume=vars(a).pop("resume",False)
    skipped=0
    if resume:
        meta=json.loads((directory/"config.json").read_text())
        assert meta["args"]==vars(a)
        old=read(directory/"runs.jsonl")
        skipped,progress=divmod(len(old),a.reps*4)
        assert progress==0 and 0<skipped<len(a.only)
        check(a.tag,prefix=skipped)
    else:assert not directory.exists()
    q=make(a.capacity,window=1024,tile=a.tile)
    fast=Arena(q,shared=True,ladder=True)
    fast.ask(files("edge")[0][0],"cold")
    model,_=load()
    assert q.lm is not model and type(model.model.layers[0].feed_forward.w1).__module__.startswith("mlx.")
    conf=dict(args=vars(a),engine=digest(q.v.g.source.encode()),**memory())
    if resume:
        assert conf["engine"]==meta["engine"] and time.monotonic_ns()>old[-1]["ended"]
        print("resuming after",skipped,"complete lengths",a.only[:skipped],flush=True)
    else:
        directory.mkdir(parents=True)
        (directory/"config.json").write_text(json.dumps(conf,indent=2)+"\n")
    def stock(c,cache,mark,capture=False):
        start=time.perf_counter_ns()
        kv=copy_prefix(cache,mark)if cache else model.make_cache()
        snaps=[]
        def take(i,n):
            if mark and i==mark:snaps.append(copy_prefix(kv,mark))
        opt={"prompt_progress_callback":take}if capture else {}
        cap=2 if capture else c["cap"]
        gen=generate_step(mx.array(c["tokens"][0 if capture else mark:]),model,prompt_cache=kv,max_tokens=cap,prefill_step_size=2048,**opt)
        ids=[]
        for v,_ in gen:
            ids.append(int(v))
            if len(ids)==1:first=time.perf_counter_ns()
            if v==EOS or len(ids)==cap:break
        end=time.perf_counter_ns()
        gen.close();mx.synchronize(generation_stream);mx.synchronize()
        if capture:
            assert len(snaps)==int(mark>0)
            return (snaps[0]if mark else []),ids
        return dict(id=c["id"],input_hash=c["input_hash"],nt=len(c["tokens"]),n=len(ids),ids=ids,eos=ids[-1]==EOS,
              ttft_ms=(first-start)/1e6,total_ms=(end-start)/1e6,reused=mark,thermal=state(),**memory())
    with (directory/"runs.jsonl").open("a" if resume else "x")as log:
        for n in a.only[skipped:]:
            assert n in (512,4352,8448,16640,32000,49152,64768)
            tests,refs,mark=sources(a.set,n)
            fast.clear()
            prime=fast.ask(dict(tests[0],cap=2))
            held,ids=stock(tests[0],None,mark,True)
            assert ids==prime["ids"]==refs[tests[0]["id"]]["ids"][:2]
            print("warm",n,mark,prime["saved"],flush=True)
            for c,rep,m in tasklist(tests,a.reps):
                before=time.monotonic_ns()
                r=stock(c,held,mark)if m=="mlx" else fast.ask(c)
                mx.synchronize(generation_stream);mx.synchronize()
                r.update(rep=rep,variant=m,group=c["group"],started=before,ended=time.monotonic_ns())
                r["verified"]=r["ids"]==refs[c["id"]]["ids"] and not r.get("fallback",False)
                print(json.dumps(r,separators=(",",":")),file=log,flush=True)
                print(c["id"],rep,m,round(rate([r]),2),r["verified"],r["thermal"],flush=True)
                assert r["verified"]
            del held
    print(check(a.tag)[0])

def check(tag,prefix=None):
    from slices import cut
    p=ROOT/"interleave"/tag
    opt=argparse.Namespace(**json.loads((p/"config.json").read_text())["args"])
    if prefix is not None:opt.only=opt.only[:prefix]
    rows=read(p/"runs.jsonl")
    assert len(rows)==4*opt.reps*len(opt.only)
    assert all(r["ended"]<=t["started"]for r,t in zip(rows,rows[1:]))
    result={}
    for n in opt.only:
        tests,refs,mark=sources(opt.set,n)
        ordered=[r for r in rows if r["nt"]==n]
        for r,(c,rep,m)in zip(ordered,tasklist(tests,opt.reps),strict=True):
            assert (r["id"],r["input_hash"],r["rep"],r["variant"])==(c["id"],c["input_hash"],rep,m)
            assert r["ids"]==refs[c["id"]]["ids"]and r["verified"] and r["n"]==len(r["ids"])
            assert r["eos"]==(r["ids"][-1]==EOS) and 0<r["ttft_ms"]<r["total_ms"]
            assert r["total_ms"]<=(r["ended"]-r["started"])/1.e6+0.1
            assert r["reused"]==(mark if m=="mlx"else cut(n-1,32)[0])
        b=[r for r in ordered if r["variant"]=="mlx"]
        a=[r for r in ordered if r["variant"]=="engine"]
        gains=[]
        for x,y in zip(a,b,strict=True):
            assert x["id"]==y["id"] and x["ids"]==y["ids"] and x["rep"]==y["rep"]
            gains.append(rate([x])/rate([y]))
        result[str(n)]=dict(mlx=rate(b),engine=rate(a),factor=rate(a)/rate(b),wins=sum(t>1 for t in gains),
            median=statistics.median(gains),minimum=min(gains),maximum=max(gains),pairs=len(a),
            checks=sum(x["n"] for x in a),peak_gib=max(r["physical_peak_bytes"]for r in ordered)/2**30)
    return result,rows,opt.set
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--set",choices=["sweep","extended"],default="sweep")
    p.add_argument("--capacity",type=int,choices=[32768,65536],default=32768)
    p.add_argument("--tile",default="4x1x8")
    p.add_argument("--only",nargs="+",type=int,required=True)
    p.add_argument("--reps",type=int,default=4)
    p.add_argument("--resume",action="store_true",help="Resume only after complete length groups, with matching arguments and graph.")
    a=p.parse_args()
    assert a.reps>=2 and not a.reps%2 and a.tag.replace("_","").isalnum()
    run(a)
