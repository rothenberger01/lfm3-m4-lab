"""Run the standalone llama.cpp controls on the exact archived long inputs."""
import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from run import Local, PLAN, HERE, EOS

DATA = HERE.parent / "benchmarks" / "data"
BATCH = {512:"duelrep", 4352:"duel32", 32000:"duel32", 64768:"duel64"}
ORDER = {n:(("dflash","gguf") if i%2==0 else ("gguf","dflash")) for i,n in enumerate(BATCH)}


def inputs():
    wanted = {r["key"] for r in map(json.loads,(DATA/"alternating-mlx.jsonl").read_bytes().splitlines())}
    cases = {r["key"]:r for r in map(json.loads,(DATA/"inputs.jsonl").read_bytes().splitlines())
             if r["key"] in wanted}
    assert len(cases)==8
    for r in cases.values():
        assert sha256(str(r["tokens"]).encode()).hexdigest() == r["input_hash"]
        assert r["cap"] == {"prose":192,"code":224}[r["group"]]
    return cases


def jobs(n):
    for rep in range(4):
        for g in (("code","prose") if rep%2 else ("prose","code")):
            yield ("extended/" if n==64768 else "sweep/")+g+"_"+str(n), rep


def exchange(path, body=None):
    with closing(Local(path)) as conn:
        conn.timeout=600
        conn.request("GET" if body is None else "POST","/health" if body is None else "/completion",
                     None if body is None else json.dumps(body).encode(),{"Content-Type":"application/json"})
        r=conn.getresponse()
        obj=json.loads(r.read())
        if r.status==503:
            raise ConnectionError("loading")
        if r.status!=200:
            raise RuntimeError(str(obj)[:450])
        return obj


@contextmanager
def server(n,mode):
    with tempfile.TemporaryDirectory(dir="/tmp",prefix="lfm3-ctx-") as tmp, tempfile.TemporaryFile(dir=tmp) as log:
        sock=tmp+"/llama.sock"
        args=[os.environ["LLAMA_SERVER"], "-m", os.environ["GG_MODEL"], "-ngl","99",
              "-fa","on","--jinja","-c",str(n+512),"--parallel","1","-t","4",
              "--cache-ram","0","--cache-prompt","--offline","--host",sock,"--no-webui"]
        if mode=="dflash":
            args+=["-md",os.environ["DFLASH"],"--spec-type","draft-dflash2","--spec-draft-n-max",
                   str(PLAN["draft_limit"]),"--spec-draft-ngl","99"]
        proc=subprocess.Popen(args,cwd=tmp,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
            env={"HOME":os.environ["HOME"],"PATH":"/usr/bin:/bin","TMPDIR":tmp})
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError("server startup failed")
                try:
                    if exchange(sock)["status"]=="ok":
                        break
                except (http.client.HTTPException, OSError):
                    pass
                time.sleep(.15)
            else:
                raise TimeoutError("server startup")
            yield sock
        except Exception:
            log.seek(0)
            print(log.read()[-1300:].decode(errors="replace"),flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def complete(sock,c,m,rep):
    n=len(c["tokens"])
    cap=c["cap"] if rep>=0 else 24
    before=time.monotonic_ns()
    result=exchange(sock,dict(prompt=c["tokens"],temperature=0,seed=PLAN["seed"],repeat_penalty=1,
                                 n_predict=cap,cache_prompt=True,return_tokens=True,stream=False))
    after=time.monotonic_ns()
    t=result["timings"]
    ids=result["tokens"]
    cached=t.get("cache_n",n-t["prompt_n"])
    draft=t.get("draft_n",0)
    assert cached+t["prompt_n"]==n and not result.get("truncated",False),t
    assert t["predicted_n"]==len(ids) and 1<len(ids)<=cap,(t,len(ids))
    assert len(ids)==cap or ids[-1]==EOS,(c["key"],ids[-2:])
    assert (draft>0)==(m=="dflash"),t
    r=dict(key=c["key"],mode=m,rep=rep,nt=n,input_hash=c["input_hash"],n=len(ids),ids=ids,
           reused=cached,ttft_ms=t["prompt_ms"],decode_ms=t["predicted_ms"],
           drafted=draft,accepted=t.get("draft_n_accepted",0),started=before,ended=after)
    print(n,m,c["group"],rep,"cache",cached,"first",round(t["prompt_ms"]),"out",r["n"],
          "tps",round((r["n"]-1)*1000/r["decode_ms"],2),"draft",draft,"accepted",r["accepted"],flush=True)
    return r


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--lengths",nargs="+",choices=list(BATCH),type=int,default=list(BATCH))
    p.add_argument("--modes",nargs="+",choices=["gguf","dflash"],default=["gguf","dflash"])
    cases=inputs()
    args=p.parse_args()
    with args.output.open("x") as f:
        for n in args.lengths:
            for mode in ORDER[n]:
                if mode not in args.modes:
                    continue
                print("loading",n,mode,flush=True)
                with server(n,mode) as sock:
                    first=next(jobs(n))[0]
                    for key,rep in [(first,-1),*jobs(n)]:
                        r=complete(sock,cases[key],mode,rep)
                        print(json.dumps(r,separators=(",",":")),file=f,flush=True)


if __name__=="__main__":
    main()
