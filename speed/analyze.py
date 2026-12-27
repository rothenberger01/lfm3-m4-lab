"""Recompute rates and token checks from frozen timing records. No runtime or weights."""
import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
ARM = {"extended": ("extended_reference", "extended_quick"),
       "tuning": ("tuning_mlx", "tuning_quick"),
       "record_dev": ("record_dev_mlx", "record_quick")}


def check(test, reason):
    if not test:
        raise ValueError(reason)


def digest(ids):
    """Token logs hash an array of little-endian unsigned 32-bit integers."""
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def rows(name):
    return [json.loads(line) for line in (DATA / (name + ".jsonl")).read_bytes().splitlines()]


def inputs(group):
    raw = json.loads((DATA / (group + ".json")).read_bytes())
    return {case["id"]: case for case in raw if case["id"] != "warmup"}


def timing(row):
    n, first = row["n"], row["ttft_ms"]
    decode = row["decode_ms"] if "decode_ms" in row else row["total_ms"] - first
    check(n > 1 and first > 0 and decode > 0, "Nonpositive timing")
    rate = 1000 * (n - 1) / decode
    check(math.isclose(row["tps"], rate, rel_tol=1e-7), "Inconsistent rate")
    return rate, decode


def aggregate(records):
    times = [timing(r) for r in records]
    rates, durations = zip(*times)
    total = sum(r["n"] for r in records)
    n = len(records)
    t = sum(durations)
    first = sum(r["ttft_ms"] for r in records)
    passes = sum(r.get("passes", 0) for r in records)
    return dict(runs=n, ids=total, decode_tps=1000*(total-n)/t,
                with_input_tps=1000*total/(t+first), mean_ttft_ms=first/n,
                mean_decode_ms=t/n, mean_total_ms=(first+t)/n,
                minimum=min(rates), maximum=max(rates), above_500=sum(x > 500 for x in rates),
                per_pass=(total-n)/passes if passes else None,
                mean_pass_ms=t/passes if passes else None)


def validate_original(r, task):
    check(len(r["ids"]) == r["n"] and r["prompt_n"] == len(task["tokens"]), "Token count")
    check(r["prompt_sha256"] == hashlib.sha256(task["prompt"].encode()).hexdigest(), "Rendered prompt")
    check((r["ids"][-1] == 124900) == r["eos"], "EOS marker")
    check(r["eos"] or r["n"] == task["cap"], "Unexpected stop")
    timing(r)


def check_pair(sample, task, reference):
    check(sample["prompt_hash"] == digest(task["tokens"]), "Input ID hash")
    check(sample["output_hash"] == digest(reference["ids"]), "Output ID hash")
    check(sample["n"] == reference["n"], "Output length")
    check(0 < sample["passes"] <= sample["n"] - 1 <= 8 * sample["passes"], "Pass count")
    timing(sample)


def repetitions():
    tasks = inputs("extended")
    history = rows("historical")
    current = rows("replications")
    check(history[-1]["event"] == current[-1]["event"] == "end", "Incomplete capture")
    earlier = [r for r in history if r["event"] == "data" and r["rep"] >= 0]
    reference = {r["id"]: r for r in earlier if r["tag"] == "extended_mlx"}
    check(reference.keys() == tasks.keys() and len(tasks) == 10, "Reference cases")
    for r in earlier:
        validate_original(r, tasks[r["id"]])
        check(r["ids"] == reference[r["id"]]["ids"], "Earlier output IDs")
    singles = [r for r in current if r["event"] == "single"]
    for r in singles:
        ref = reference[r["id"]]
        check(r["ids"] == ref["ids"] and r["prompt_sha256"] == ref["prompt_sha256"],
              "Single-run parity")
        check(sum(r["accepted"]) == r["n"] - 1 and len(r["accepted"]) == r["passes"],
              "Single-run acceptance")
        timing(r)
    check(len(earlier) == 30 and len(singles) == 20, "Auxiliary records")
    expected = set()
    for r in current:
        if r["event"] != "settings":
            continue
        s = r["settings"]
        check(s["split"] == "extended" and s["generation"] and s["repeat"] == 3
              and len(set(s["tags"])) == 3 and s["guide"] == "schema", "Trial settings")
        expected.update((r["label"], tag, i, k) for tag in s["tags"]
                        for i in range(s["repeat"]) for k in tasks)
    repeated = [r for r in current if r["event"] == "pair"]
    check(len(repeated) == len(expected) == 180, "Pair count")
    for r in repeated:
        k = r["case"]
        sig = r["label"], r["tag"], r["rep"], k
        check(sig in expected, f"Duplicate or unplanned: {sig}")
        expected.remove(sig)
        check_pair(r, tasks[k], reference[k])
    check(not expected, "Missing repetitions")
    by_case = {}
    for k in tasks:
        group = [r for r in repeated if r["case"] == k]
        stat = aggregate(group)
        stat["passes"] = sorted({r["passes"] for r in group})
        stat["baseline"] = aggregate([reference[k]])
        by_case[k] = stat
    tool, text = by_case["x_tool_ru"], by_case["x_ru"]
    check(tool["passes"] == [6] and text["passes"] == [131], "Unexpected pass counts")
    check(tool["above_500"] == 9 and round(tool["maximum"], 1) == 517.1, "Peak sample")
    check(round(tool["decode_tps"], 1) == 499.1 and round(text["decode_tps"], 1) == 185.1, "Rates")
    return dict(by_case=by_case, all_pairs=aggregate(repeated), reference=aggregate(list(reference.values())))


def quick():
    details, distinct = {}, set()
    total = ended = 0
    for group, files in ARM.items():
        tasks = inputs(group)
        a, b = [rows(name) for name in files]
        baseline = {r["id"]: r for r in a}
        check(len(tasks) == len(a) == len(b) and tasks.keys() == baseline.keys(), group)
        for r in b:
            k = r["id"]
            ref, task = baseline[k], tasks[k]
            check(ref["engine"] == "mlx" and r["engine"] == "native", "Engine order")
            check(not r["conservative_fallback"] and r["rep"] == ref["rep"] == 0, "Run metadata")
            for x in (ref, r):
                validate_original(x, task)
                check(x["input_ids_sha256"] == digest(task["tokens"]), "Quick input IDs")
                check(x["output_ids_sha256"] == digest(x["ids"]), "Quick output hash")
            check(r["ids"] == ref["ids"], f"Output mismatch: {k}")
            check(sum(r["accepted"]) == r["n"] - 1 and len(r["accepted"]) == r["passes"],
                  f"Accepted counts: {k}")
            check(r["input_ids_sha256"] not in distinct, "Repeated input in quick audit")
            distinct.add(r["input_ids_sha256"])
            total += r["n"]
            ended += int(r["eos"])
        left, right = (aggregate([r for r in run if r["n"] >= 256]) for run in (a, b))
        details[group] = dict(baseline=left, quick=right, ratio=right["decode_tps"]/left["decode_tps"])
    check((len(distinct), total, ended) == (32, 9730, 9), "Quick parity totals")
    return dict(prompts=len(distinct), equal_ids=total, eos=ended, capped=len(distinct)-ended,
                long_results=details)


def report():
    return dict(repetitions=repetitions(), quick=quick())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = report()
    if args.json:
        print(json.dumps(data, indent=2))
        return
    repeated = data["repetitions"]
    print("Repeated conditions | 10 prompts x 18 records | 180 input/output ID hash pairs matched")
    print("Case          n    decode    min    max   with input   TTFT ms   ms/run  IDs/pass")
    for name, s in repeated["by_case"].items():
        print(f"{name:<12} {s['runs']:2}    {s['decode_tps']:6.1f} {s['minimum']:6.1f}"
              f" {s['maximum']:6.1f} {s['with_input_tps']:12.1f} {s['mean_ttft_ms']:9.1f}"
              f" {s['mean_total_ms']:8.1f} {s['per_pass']:9.2f}")
    print(f"All 180, pooled decode: {repeated['all_pairs']['decode_tps']:.2f} tok/s")
    tool = repeated["by_case"]["x_tool_ru"]
    print(f"Room call: {tool['above_500']}/{tool['runs']} over 500 tok/s after the first token.")
    print(f"One earlier MLX run: {tool['baseline']['decode_tps']:.2f} tok/s,"
          f" {tool['baseline']['mean_total_ms']:.2f} ms total.")
    q = data["quick"]
    print(f"\nSeparate quick audit | {q['prompts']} pairs | {q['equal_ids']} matching IDs"
          f" | {q['eos']} EOS, {q['capped']} capped")
    print("Outputs >= 256 IDs only, one run per prompt per engine")
    for name, pair in q["long_results"].items():
        b, f = pair["baseline"], pair["quick"]
        print(f"{name:<12} {f['runs']:2} runs   MLX {b['decode_tps']:6.2f}"
              f"   quick {f['decode_tps']:6.2f}   ratio {pair['ratio']:.2f}x")


if __name__ == "__main__":
    main()
