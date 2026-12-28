"""Independently recount order, outputs, timing, call grades and same-weight comparisons."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CASES, EOS, PLAN, order, validate_cases
sys.path.insert(0, str(HERE.parent / "benchmarks"))
from audit import grade

MODES = ("mlx", "gguf", "dflash", "tasor")
PAIRS = (("mlx", "tasor"), ("gguf", "dflash"), ("mlx", "gguf"), ("dflash", "tasor"))
DATA = HERE.parent / "benchmarks" / "data"
GROUPS = dict(PLAN["groups"], all=list(CASES))


def read(p):
    return json.loads(p.read_bytes())


def output_hash(ids):
    return sha256(str(ids).encode()).hexdigest()


def validate(rows):
    validate_cases()
    sequence = [(i, m, k) for i, modes in enumerate(PLAN["rounds"]) for m in modes for k in order(i)]
    assert [(r["rep"], r["mode"], r["id"]) for r in rows] == sequence, "missing, duplicate or reordered run"
    end = 0
    for r in rows:
        c = CASES[r["id"]]
        assert c["input_hash"] == r["input_hash"] and len(c["tokens"]) == r["prompt_n"]
        assert 1 < len(r["ids"]) == r["n"] <= c["cap"]
        assert r["n"] == c["cap"] or r["ids"][-1] == EOS
        assert EOS not in r["ids"][:-1] and all(type(t) is int and t >= 0 for t in r["ids"])
        assert 0 < r["ttft_ms"] < r["total_ms"]
        assert end <= r["start_ns"] < r["end_ns"]
        assert r["total_ms"] <= (r["end_ns"] - r["start_ns"]) / 1e6 + .2
        end = r["end_ns"]
        if r["mode"] == "dflash":
            assert 0 <= r["accepted"] <= r["drafted"] and r["drafted"] > 0
        if r["mode"] == "gguf":
            assert r["accepted"] == r["drafted"] == 0
        if r["mode"] == "tasor":
            assert r["path"] and all(w in range(8, 81, 8) for w in r["path"])


def transcripts(rows, tokenizer_path=None, create=False):
    unique = {output_hash(r["ids"]):r["ids"] for r in rows}
    path = HERE / "outputs.json"
    if tokenizer_path:
        from tokenizers import Tokenizer
        assert sha256(tokenizer_path.read_bytes()).hexdigest() == read(DATA/"hardware.json")["tokenizer"]["sha256"]
        tok = Tokenizer.from_file(str(tokenizer_path))
        for c in CASES.values():
            assert tok.encode(c["prompt"], add_special_tokens=False).ids == c["tokens"]
        decoded = {h:tok.decode(ids[:-1] if ids[-1] == EOS else ids, skip_special_tokens=False)
                   for h, ids in unique.items()}
        if create:
            with path.open("x") as f:
                json.dump(decoded, f, indent=2, ensure_ascii=False)
                f.write("\n")
        assert read(path) == decoded
    text = read(path)
    assert set(unique) == set(text)
    return text


def stats(rows):
    n = sum(r["n"] for r in rows)
    decode_ms = sum(r["total_ms"] - r["ttft_ms"] for r in rows)
    rate = (n-len(rows))*1000/decode_ms
    return dict(runs=len(rows), tokens=n, tps=round(rate, 3),
                full_ms=round(mean(r["total_ms"] for r in rows), 3),
                first_ms=round(median(r["ttft_ms"] for r in rows), 3),
                wall_ms=round(mean((r["end_ns"]-r["start_ns"])/1e6 for r in rows), 3))


def summarize(rows, text):
    ix = {(r["mode"], r["id"], r["rep"]):r for r in rows}
    expected = {**read(DATA/"short/dev/all-expected.json"), **read(DATA/"short/new/expected.json")}
    results = {}
    for group, keys in GROUPS.items():
        table = results[group] = {}
        for mode in MODES:
            a = [ix[mode, k, i] for k in keys for i in range(4)]
            b = table[mode] = stats(a)
            b["distinct"] = len({(r["id"],output_hash(r["ids"])) for r in a})
            b["round_tps"] = [stats([r for r in a if r["rep"] == i])["tps"] for i in range(4)]
            if mode == "tasor":
                b["fallbacks"] = sum(r["conservative"] for r in a)
            if mode == "dflash":
                b["drafted"] = sum(r["drafted"] for r in a)
                b["accepted"] = sum(r["accepted"] for r in a)
            grades = [grade(text[output_hash(r["ids"])], r["ids"][-1]==EOS, expected[r["id"]])
                      for r in a if r["id"] in expected]
            if grades:
                b.update(graded=len(grades), exact=sum(x for x,y in grades), suffix=sum(y for x,y in grades))
        for left, right in PAIRS:
            pairs = [(ix[left,k,i],ix[right,k,i]) for k in keys for i in range(4)]
            table[left+"_"+right] = dict(identical=sum(a["ids"] == b["ids"] for a,b in pairs),
                right_faster=sum(a["total_ms"] > b["total_ms"] for a,b in pairs))
        same = [k for k in keys if len({tuple(ix[m,k,i]["ids"]) for m in MODES for i in range(4)}) == 1]
        table["same"] = same
        if same:
            table["matched"] = {m: stats([ix[m,k,i] for k in same for i in range(4)]) for m in MODES}
    results["individual"] = {k:{m:stats([ix[m,k,i] for i in range(4)]) for m in MODES} for k in CASES}
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--freeze", action="store_true", help="create the two derived files once")
    args = p.parse_args()
    if not __debug__:
        sys.exit("Run without -O")
    if args.freeze and not args.tokenizer:
        p.error("--freeze needs --tokenizer")
    if not args.freeze:
        for f, digest in read(HERE / "checksums.json").items():
            assert sha256((HERE / f).read_bytes()).hexdigest() == digest, f
    rows = [json.loads(s) for s in (HERE / "m4.jsonl").read_bytes().splitlines()]
    validate(rows)
    data = summarize(rows, transcripts(rows, args.tokenizer, args.freeze))
    result = HERE / "results.json"
    if args.freeze:
        with result.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        files = ["plan.json","prompts.json","m4.jsonl","outputs.json","results.json","run.py","platform.json"]
        with (HERE / "checksums.json").open("x") as f:
            json.dump({k:sha256((HERE/k).read_bytes()).hexdigest() for k in files}, f, indent=2)
            f.write("\n")
    assert read(result) == data
    print("group      ", *[f"{m:>9}" for m in MODES], " (pooled tok/s)")
    for group in GROUPS:
        print(f"{group:<11}", *[f"{data[group][m]['tps']:9.2f}" for m in MODES])
    print(len(rows), "serial requests verified.", len(data["all"]["same"]), "prompts identical across all outputs.")


if __name__ == "__main__":
    main()
