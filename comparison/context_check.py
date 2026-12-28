"""Compare the two archived MLX paths with the separate stock llama.cpp runs."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from context_run import BATCH, DATA, EOS, HERE, ORDER, inputs, jobs

MODES = ("mlx", "gguf", "dflash", "tasor")


def read(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def rates(rows):
    seconds = sum(r["decode_ms"] for r in rows)/1000
    return round(sum(r["n"]-1 for r in rows)/seconds, 4)


def baseline(rows, cases):
    schedule = []
    for n in BATCH:
        for mode in ORDER[n]:
            schedule.append((n, mode, next(jobs(n))[0], -1))
            schedule.extend((n, mode, k, i) for k,i in jobs(n))
    assert [(r["nt"],r["mode"],r["key"],r["rep"]) for r in rows] == schedule, "incomplete or reordered series"
    end = 0
    for r in rows:
        case = cases[r["key"]]
        cap = case["cap"] if r["rep"]>=0 else 24
        assert case["input_hash"] == r["input_hash"] and len(case["tokens"]) == r["nt"]
        assert 0 <= r["reused"] < r["nt"]
        assert 1 < r["n"] == len(r["ids"]) <= cap
        assert r["n"] == cap or r["ids"][-1] == EOS
        assert all(type(t) is int and t >= 0 for t in r["ids"])
        assert EOS not in r["ids"][:-1]
        assert all(isfinite(r[k]) and r[k]>0 for k in ("decode_ms","ttft_ms"))
        assert end <= r["started"] < r["ended"]
        assert r["ttft_ms"]+r["decode_ms"] <= (r["ended"]-r["started"])/1e6+.2
        end = r["ended"]
        assert (r["drafted"]>0)==(r["mode"]=="dflash") and 0<=r["accepted"]<=r["drafted"]
    return [r for r in rows if r["rep"]>=0]


def previous(cases,mode):
    path = DATA / ("alternating-mlx.jsonl" if mode=="mlx" else "engine.jsonl")
    rows = []
    for r in read(path):
        if r["nt"] not in BATCH or r["batch"] != "interleave/"+BATCH[r["nt"]]:
            continue
        assert r["input_hash"]==cases[r["key"]]["input_hash"] and r["n"]==len(r["ids"])
        assert r["verified"] and not r.get("fallback",False)
        assert r["nt"]==len(cases[r["key"]]["tokens"])
        rows.append(dict(r,mode=mode,decode_ms=r["total_ms"]-r["ttft_ms"]))
    assert len(rows)==32
    return rows


def summarize(log):
    cases=inputs()
    rows=baseline(read(log),cases)
    rows.extend(previous(cases,"mlx"))
    rows.extend(previous(cases,"tasor"))
    assert len(rows)==128
    report={}
    for n in BATCH:
        result=report[str(n)]={}
        blocks={}
        for mode in MODES:
            group=[r for r in rows if r["nt"]==n and r["mode"]==mode]
            index={(r["key"],r["rep"]):r for r in group}
            assert len(index)==len(group)==8 and set(index)==set(jobs(n))
            blocks[mode]=[index[j] for j in jobs(n)]
            out=result[mode]=dict(tps=rates(group),tokens=sum(r["n"] for r in group),
                distinct_outputs=len({(r["key"],tuple(r["ids"])) for r in group}),
                reused=sorted({r["reused"] for r in group}),
                round_tps=[rates([r for r in group if r["rep"]==i]) for i in range(4)],
                per_task={g:rates([r for r in group if cases[r["key"]]["group"]==g]) for g in ("prose","code")})
            if mode=="dflash":
                out.update(accepted=sum(r["accepted"] for r in group),drafted=sum(r["drafted"] for r in group))
        for a,b in (("mlx","tasor"),("gguf","dflash"),("mlx","gguf"),("dflash","tasor")):
            pairs=list(zip(blocks[a],blocks[b]))
            assert all(x["input_hash"]==y["input_hash"] for x,y in pairs)
            result[a+"_"+b]=dict(same=sum(x["ids"]==y["ids"] for x,y in pairs),
                right_over_left=round(result[b]["tps"]/result[a]["tps"],3))
        assert result["mlx_tasor"]["same"]==8
    return report


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log",type=Path,help="compare your fresh GGUF log to the archived MLX results")
    p.add_argument("--freeze",action="store_true",help="write a new summary and checksums once")
    args=p.parse_args()
    log=args.log or HERE/"context-gguf.jsonl"
    summary=HERE/"context-results.json"
    manifest=HERE/"context-checksums.json"
    result=summarize(log)
    if args.freeze:
        assert not args.log and not summary.exists() and not manifest.exists()
        summary.write_text(json.dumps(result,indent=2)+"\n")
        files=[log,summary,HERE/"context_run.py",HERE/"run.py",HERE/"plan.json",HERE/"platform.json"]
        manifest.write_text(json.dumps({f.name:sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+"\n")
    if not args.log:
        for filename,digest in json.loads(manifest.read_bytes()).items():
            assert sha256((HERE/filename).read_bytes()).hexdigest()==digest,filename
        assert result==json.loads(summary.read_bytes())
    print("input     MLX-LM   GGUF    DFlash2    TASOR   same GGUF IDs")
    for n,r in result.items():
        print(f"{int(n):5}",*[f"{r[m]['tps']:8.2f}" for m in MODES], f"    {r['gguf_dflash']['same']}/8")
    print("64 measured GGUF runs and 64 archived MLX-target runs. Excluded eight GGUF warm-ups.")


if __name__=="__main__":
    main()
