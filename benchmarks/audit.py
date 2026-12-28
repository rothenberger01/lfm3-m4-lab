"""Audit the public M4 measurements, including failures, without running inference."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EOS = 124900


def require(ok, what):
    if not ok:
        raise ValueError(str(what))


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ids_hash(ids):
    return sha(str(ids).encode("ascii"))


def integrity():
    files = read(ROOT / "checksums.json")
    require({"data/inputs.jsonl", "data/engine.jsonl", "data/short/new/expected.json"} <= files.keys(), "manifest")
    for name, h in files.items():
        p = ROOT / name
        require(not p.is_symlink() and p.resolve().is_relative_to(ROOT), name)
        require(sha(p.read_bytes()) == h, "Checksum mismatch " + name)
    # macOS may place binary ._*.lean sidecars next to the sources on exFAT.
    proofs = {ROOT / name for name in files if name.startswith("proofs/") and name.endswith(".lean")}
    sources = {p for p in (ROOT / "proofs").glob("*.lean") if not p.name.startswith("._")}
    require(proofs == sources and len(proofs) == 6, "proof inventory")
    for path in sorted(proofs):
        log = (path.parent / (path.stem.lower() + "-check.txt")).read_text("utf-8")
        require(sha(path.read_bytes()) in log and "sorryAx" not in log and "error:" not in log, path)


def rate(group):
    return 1000 * sum(r["n"] - 1 for r in group) / sum(r["total_ms"] - r["ttft_ms"] for r in group)


def stats(group):
    return dict(tps=round(rate(group), 2), full_ms=round(mean(r["total_ms"] for r in group), 2),
                passes=sum(len(r["accepted"]) for r in group), ids=sum(r["n"] for r in group))


def reference(case, ref, key):
    tokens, ids = case["tokens"], ref["ids"]
    require(ids_hash(tokens) == ref["input_hash"], (key, "input hash"))
    require(0 < len(ids) <= case["cap"] and EOS not in ids[:-1], (key, "length"))
    require(ref["eos"] == (ids[-1] == EOS) and (ref["eos"] or len(ids) == case["cap"]), (key, "EOS"))


def check_row(r, ref, timing, *, engine=True):
    k = r["id"]
    require(r["input_hash"] == ref["input_hash"] and r["ids"] == ref["ids"], (k, "token mismatch"))
    require(r["n"] == len(r["ids"]) and r["eos"] == ref["eos"], (k, "length or EOS"))
    require(0 < r["ttft_ms"] < r["total_ms"] < math.inf, (k, "duration"))
    require(r.get("verified", True) and not r.get("fallback", False), (k, "unverified"))
    if engine:
        require(all(n > 0 for n in r["accepted"]) and sum(r["accepted"]) == r["n"] - 1, (k, "accepted"))
        require(math.isclose(rate([r]), r[timing], rel_tol=1e-8, abs_tol=1e-6), (k, "rate"))


def grade(text, eos, expected):
    """Match full, ordered tool blocks including arguments. Never execute them."""
    if not expected:
        clean = eos and "<tool_call>" not in text
        return clean, clean
    blocks = []
    for name, arguments in expected:
        fields = [f"<parameter={k}>\n{v}\n</parameter>" for k, v in arguments.items()]
        blocks.append("\n".join(["<tool_call>", f"<function={name}>", *fields, "</function>", "</tool_call>"]))
    target = "\n\n".join(blocks)
    exact = eos and text == target
    suffix = eos and text.endswith(target) and text.count("<tool_call>") == len(blocks)
    return exact, suffix


def decode_check(tokenizer, case, ref, record):
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)
    request = decode(case["tokens"]).rsplit("<|im_start|>user\n", 1)[-1].split("<|im_end|>")[0]
    response = decode(ref["ids"][:-1] if ref["eos"] else ref["ids"])
    require(record == {"question": request, "answer": response}, "decoded transcript")


def short(label, count, modes, repeats, tokenizer):
    folder = DATA / "short" / label
    cases, refs = read(folder / "inputs.json"), read(folder / "mlx.json")
    scores, text = read(folder / "checks.json"), read(folder / "transcripts.json")
    runs = rows(folder / "engine.jsonl")
    require(len(cases) == count and cases.keys() == refs.keys() == text.keys(), label)
    require(len({r["input_hash"] for r in refs.values()}) == count, "distinct " + label)
    if label == "new":
        lock = read(folder / "locked.json")
        require(set(lock["inputs"]) == {r["input_hash"] for r in refs.values()}, "held-out input hashes")
        require(lock["modes"] == list(modes) and lock["reps"] == repeats, "locked plan")
        for name, h in lock["sources"].items():
            require(sha((ROOT / "implementation" / name).read_bytes()) == h, name)
        expected = read(folder / "expected.json")
        require(sha(json.dumps(expected).encode()) == lock["expected"], "held-out answers")
    if label == "dev":
        expected = read(folder / "all-expected.json")
    if label != "final":
        require(cases.keys() == scores.keys(), "missing grades")
    for k, ref in refs.items():
        reference(cases[k], ref, k)
        if tokenizer:
            decode_check(tokenizer, cases[k], ref, text[k])
        if k in scores:
            s = scores[k]
            require(s["input_hash"] == ref["input_hash"] and s["output_sha256"] == ids_hash(ref["ids"]), k)
            if label != "final":
                result = grade(text[k]["answer"], ref["eos"], expected[k])
                require(len(expected[k]) == s["desired_calls"], k)
                require(result == (s["exact_only"], s["exact_with_possible_prefix"]), (k, "call grade"))
    missing = {(k, m, i) for k in cases for m in modes for i in range(repeats)}
    for r in runs:
        k = r["id"]
        missing.remove((k, r["mode"], r["rep"]))
        check_row(r, refs[k], "tps")
        require(len(r["path"]) == len(r["accepted"]) and
                all(a <= w for a, w in zip(r["accepted"], r["path"])), (k, "block width"))
    require(not missing, "missing trial " + label)
    summary = {mode: stats([r for r in runs if r["mode"] == mode]) for mode in modes}
    summary["runs"] = len(runs)
    summary["capped"] = sum(not ref["eos"] for ref in refs.values())
    if label == "dev":
        trace = [r for r in runs if r["id"] == "ru_03" and r["mode"] == "direct"]
        require(all(r["accepted"] == [80, 72] for r in trace) and scores["ru_03"]["exact_only"], "ru_03")
        summary["ru_03"] = dict(**stats(trace), samples=[round(r["tps"], 2) for r in trace],
                               with_input=round(1000 * sum(r["n"] for r in trace) / sum(r["total_ms"] for r in trace), 2))
        summary["over_800"] = sum(rate([r for r in runs if r["id"] == k and r["mode"] == "direct"]) > 800 for k in cases)
    if label == "new":
        summary["scores"] = {
            "exact_calls_only": sum(s["exact_only"] and s["desired_calls"] > 0 for s in scores.values()),
            "calls_with_optional_intro": sum(s["exact_with_possible_prefix"] and s["desired_calls"] > 0 for s in scores.values()),
            "no_call": sum(s["exact_with_possible_prefix"] and s["desired_calls"] == 0 for s in scores.values()),
            "failed": sorted(k for k, s in scores.items() if not s["exact_with_possible_prefix"])}
        summary["groups"] = {}
        for group in sorted({s["group"] for s in scores.values()}):
            subset = [r for r in runs if r["group"] == group]
            summary["groups"][group] = [round(rate([r for r in subset if r["mode"] == m]), 2) for m in modes]
    if label == "final":
        baseline = read(folder / "reference-times.json")
        require(baseline.keys() == refs.keys(), "MLX timing coverage")
        for k, b in baseline.items():
            require(b["input_hash"] == refs[k]["input_hash"] and b["n"] == len(refs[k]["ids"]), k)
            require(0 < b["ttft_ms"] < b["total_ms"], k)
        summary["subsets"] = {}
        for name, ids in [
            ("text", {r["id"] for r in runs if r["group"] == "text"}),
            ("code", {r["id"] for r in runs if r["group"] == "code"}),
            ("new66", {k for k in cases if cases[k]["source"] != "transfer"}),
            ("all99", set(cases))]:
            by_mode = {m: [r for r in runs if r["mode"] == m and r["id"] in ids] for m in modes}
            def faster(k):
                a, b = (rate([r for r in by_mode[m] if r["id"] == k]) for m in ("quick", "v24"))
                return b > a
            summary["subsets"][name] = dict(n=len(ids), faster=sum(map(faster, ids)),
                mlx=round(rate([baseline[k] for k in ids]), 2), **{m: stats(g) for m,g in by_mode.items()})
        require("Don't call a tool yet" in text["held_verify"]["question"] and
                text["held_verify"]["answer"].startswith("<tool_call>"), "counterexample")
        summary["held_verify_peak"] = round(max(r["tps"] for r in runs if r["id"] == "held_verify" and r["mode"] == "v24"), 2)
    return summary


def compare(rows_a, rows_b):
    """Require identical prompts and output IDs for every alternating pair."""
    def index(group):
        keyed = {(r["key"], r["rep"]): r for r in group}
        require(len(keyed) == len(group) == 8, "missing or repeated pair")
        require(set(i for _, i in keyed) == set(range(4)) and len({k for k, _ in keyed}) == 2, "pair design")
        return keyed
    mlx, engine = index(rows_a), index(rows_b)
    require(mlx.keys() == engine.keys(), "pair keys")
    combined = sorted(rows_a + rows_b, key=lambda r: r["started"])
    require(all(x["started"] < x["ended"] for x in combined), "invalid interval")
    require(all(x["ended"] <= y["started"] for x, y in zip(combined, combined[1:])), "overlap")
    wins = 0
    for pair, a in mlx.items():
        b = engine[pair]
        require((a["started"] < b["started"]) == (a["rep"] % 2 == 0), "order")
        require(a["input_hash"] == b["input_hash"] and a["ids"] == b["ids"], "mismatched pair")
        wins += rate([b]) > rate([a])
    return [round(rate(rows_a), 2), round(rate(rows_b), 2), round(rate(rows_b) / rate(rows_a), 2), wins]


def context():
    inputs = rows(DATA / "inputs.jsonl")
    refs = rows(DATA / "mlx.jsonl")
    cases = {c["key"]: c for c in inputs}
    gold = {r["key"]: r for r in refs}
    require(len(cases) == len(inputs) == len(refs) and cases.keys() == gold.keys(), "input index")
    for k, ref in gold.items():
        c = cases[k]
        reference(c, ref, k)
        require(c["input_hash"] == ref["input_hash"] and c["id"] == ref["id"], k)
    runs = rows(DATA / "engine.jsonl")
    control = rows(DATA / "alternating-mlx.jsonl")
    batches = defaultdict(list)
    for group, engine in [(runs, True), (control, False)]:
        for r in group:
            c = cases[r["key"]]
            require(c["id"] == r["id"] and len(c["tokens"]) == r["nt"] and 0 <= r["reused"] <= r["nt"], r["key"])
            check_row(r, gold[r["key"]], "after_tps", engine=engine)
            if engine:
                batches[r["batch"]].append(r)
    total = [len(runs), len(set(r["input_hash"] for r in runs)), sum(r["n"] for r in runs)]
    require(total == [896, 105, 119860] and len(control) == 40, "long context totals")
    rejected = rows(DATA / "rejected.jsonl")
    require(all(r["batch"] == "shortpilot" and r["input_hash"] == gold[r["key"]]["input_hash"]
                and r["verified"] == (r["ids"] == gold[r["key"]]["ids"]) for r in rejected), "pilot")
    failures = sum(not r["verified"] for r in rejected)
    require((failures, len(rejected)) == (6, 9), "rejected rows")
    report = dict(totals=total, rejected=[failures, len(rejected)], paired={}, calls={}, variants={}, memory={})
    for tag in ("interleave/duel32", "interleave/duelrep", "interleave/duel64"):
        for n in sorted({r["nt"] for r in batches[tag]}):
            a = [r for r in control if r["batch"] == tag and r["nt"] == n]
            b = [r for r in batches[tag] if r["nt"] == n]
            report["paired"][tag.split("/")[-1] + "-" + str(n)] = compare(a, b)
    calls, scores = batches["longtools/calls1"], read(DATA / "calls.json")
    require(len(calls) == 28 and len(set(tuple(r["ids"]) for r in calls)) == 1, "call sweep")
    dev = read(DATA / "short/dev/mlx.json")["ru_09"]
    require(dev["ids"] == calls[0]["ids"] and len(dev["ids"]) == 153, "matched calls")
    require(read(DATA / "short/dev/checks.json")["ru_09"]["exact_only"], "call arguments")
    require(all(r["input_hash"] == dev["input_hash"] for r in calls if r["nt"] == 174), "call input")
    for n in sorted({r["nt"] for r in calls}):
        sample = [r for r in calls if r["nt"] == n]
        require({(r["variant"], r["rep"]) for r in sample} == {(v,i) for v in ("narrow","direct") for i in range(2)}, n)
        require(len({r["reused"] for r in sample}) == 1, (n, "cache parity"))
        for r in sample:
            s = scores[r["id"]]
            require(s["exact_only"] and s["desired_calls"] == 5 and s["output_sha256"] == ids_hash(r["ids"])
                    and s["input_hash"] == r["input_hash"], r["id"])
            if r["variant"] == "direct":
                require(r["accepted"] == [80, 72], r["id"])
        report["calls"][str(n)] = {v: stats([r for r in sample if r["variant"] == v]) for v in ("narrow", "direct")}
    grid = batches["paired/pair1"]
    require(len(grid) == 64 and sum(r["n"] for r in grid) == 13312, "factorial set")
    for n in (4352, 8448, 16640, 32000):
        rates = []
        for v in ("full", "full_tile", "window", "window_tile"):
            sample = [r for r in grid if r["nt"] == n and r["variant"] == v]
            require(Counter((r["group"],r["rep"]) for r in sample) ==
                    Counter((g,i) for g in ("prose","code") for i in range(2)), (n, v))
            rates.append(round(rate(sample), 2))
        report["variants"][str(n)] = rates
    for key in ("flatxl", "flatrepeat", "sharexl"):
        group = batches["runs/" + key]
        require(len(group) == (6 if key == "flatxl" else 9) and {r["nt"] for r in group} == {129280}, key)
        main = [r for r in group if r["group"] in ("prose","code")]
        warm = [r["ttft_ms"] for r in group if r["reused"]]
        require(len(warm) == len(group) - 1 and not group[0]["reused"], key)
        report["memory"][key] = dict(tps=round(rate(main), 2),
            peak_GiB=round(max(r["physical_peak_bytes"] for r in group) / 2**30, 2),
            cold_s=round(group[0]["ttft_ms"] / 1000, 2), warm_ms=round(median(warm)))
    return report


def audit(tokenizer_path=None):
    integrity()
    tokenizer = None
    if tokenizer_path:
        from tokenizers import Tokenizer
        require(sha(tokenizer_path.read_bytes()) == read(DATA / "hardware.json")["tokenizer"]["sha256"], "tokenizer")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return dict(dev=short("dev",16,("v24","direct","bind"),4,tokenizer),
                new=short("new",44,("v24","direct","bind"),2,tokenizer),
                final=short("final",99,("quick","prior","v24"),4,tokenizer),
                context=context())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print all derived tables")
    parser.add_argument("--tokenizer", type=Path, help="Optional local tokenizer.json to check decoded text")
    args = parser.parse_args()
    result = audit(args.tokenizer)
    require(result == read(ROOT / "results.json"), "Published summary differs from the log audit")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for label, modes in [("dev",("v24","direct","bind")), ("new",("v24","direct","bind")), ("final",("quick","prior","v24"))]:
            section = result[label]
            print(label, section["runs"], "runs | pooled tok/s", {m:section[m]["tps"] for m in modes})
        print("New calls", result["new"]["scores"])
        print("Long context [runs, distinct inputs, IDs]", result["context"]["totals"])
        print("Rejected pilot [mismatches, runs]", result["context"]["rejected"])
        print("Alternating [MLX, engine, ratio, wins]", result["context"]["paired"])
        print("129,280 input tokens", result["context"]["memory"])
        if args.tokenizer:
            print("Checked all 159 question/answer transcripts against the local tokenizer.")
