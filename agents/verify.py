"""Audit the published experiment using Python's standard library. No inference or network."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from reservations import audit_reservations, print_case

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
DATA = EVIDENCE / "data" / "agentbench"
MAIN = ("scene", "python", "chat", "sql", "files", "agenda", "crm")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def verify_files():
    seen = set()
    for line in (EVIDENCE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = EVIDENCE / name
        require(path.resolve() == path and EVIDENCE in path.resolve().parents, name)
        require(name not in seen and sha(path.read_bytes()) == expected, f"Checksum: {name}")
        seen.add(name)
    require(len(seen) == 183, "Incomplete file inventory")
    return len(seen)


def read_logs():
    """Match each episode to a plan. No code, SQL, or shell text in the logs is run."""
    series = read_json(DATA / "inventory.json")["series"]
    logs, browser_specs = {}, {}
    require({s["label"] for s in series if s["main"]} == set(MAIN), "Main series")
    for s in series:
        name = s["label"]
        require(name not in logs and name.isidentifier(), f"Unexpected series: {name}")
        raw = (DATA / (name + ".jsonl")).read_bytes()
        plan = (DATA / (name + ".manifest.json")).read_bytes()
        require(sha(plan) == s["plan_sha256"] and sha(raw) == s["log_sha256"], name)
        spec = json.loads(plan)
        expected = {}
        for e in spec["episodes"]:
            m = e["manifest"]
            encoded = json.dumps(m, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            require(sha(encoded.encode()) == e["sha"], "Manifest mismatch: " + e["key"])
            for mode in e["modes"]:
                pair = (e["key"], mode)
                require(pair not in expected, f"Duplicate plan: {pair}")
                expected[pair] = e
            if name in ("browser", "webcheck") and e["kind"] == "reserve":
                require(m["budget"] == [8, 10, 320], "Reservation budget")
                app = EVIDENCE / "scripts" / "agentbench" / "miniapp.html"
                require(sha(app.read_bytes()) == m["page_sha"], "App changed")
                browser_specs.setdefault(e["key"], []).append(e["sha"])
        rows = logs[name] = []
        for line in raw.splitlines():
            r = json.loads(line)
            pair = (r["key"], r["mode"])
            require(pair in expected, f"Unplanned or duplicate result: {pair}")
            e = expected.pop(pair)
            require(e["sha"] == r["manifest_sha"], f"Manifest reference: {pair}")
            require(e["systems"][r["mode"]] == r["system"], f"System message: {pair}")
            for field in ("user", "initial", "kind", "family", "level"):
                require(e["manifest"][field] == r[field], f"Changed {field}: {pair}")
            require(type(r["score"]["ok"]) is bool, f"Score: {pair}")
            rows.append(r)
        require(not expected and len(rows) == spec["n"] == s["n"], f"Incomplete: {name}")
    require(len(browser_specs) == 8 and all(len(v) == 2 and v[0] == v[1]
            for v in browser_specs.values()), "Changed browser tasks or tools")
    return logs


def paired_counts(logs):
    """Recount recorded primary pass flags. This does not re-grade the seven domains."""
    pairs = defaultdict(dict)
    wording, kinds = set(), set()
    for name in MAIN:
        for row in logs[name]:
            key, mode = row["key"], row["mode"]
            require(mode not in pairs[key], f"Duplicate: {key}/{mode}")
            pairs[key][mode] = row["score"]["ok"]
            wording.add(row["user"])
            kinds.add((row["family"], row["kind"]))
    counts = defaultdict(Counter)
    for key, pair in pairs.items():
        require(set(pair) == {"bare", "guide"}, f"Unpaired: {key}")
        for group in (key.split(".")[0], "total"):
            counts[group][pair["bare"], pair["guide"]] += 1
    require((len(pairs), len(kinds), len(wording)) == (640, 40, 354), "Primary design")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(8), help="Print a reservation trace, 0–7")
    args = parser.parse_args()
    print(f"Evidence: {verify_files()} checksums OK")
    logs = read_logs()
    rows = [r for series in logs.values() for r in series]
    steps = [t for r in rows for t in r["trace"]]
    calls = [c for step in steps for c in step["calls"]]
    totals = len(logs), len(rows), len({r["key"] for r in rows}), len(steps), len(calls)
    require(totals == (21, 2640, 808, 8204, 6047), "Corpus totals")
    print("%d series | %d episodes | %d case IDs | %d generations | %d tool calls" % totals)
    counts = paired_counts(logs)
    print("\nPrimary comparison, using the original pass flags (40 tasks, 354 unique requests)")
    print("Domain       pairs   bare  guide  gained   lost   both  neither")
    for name in [key for key in counts if key != "total"] + ["total"]:
        c = counts[name]
        neither, gain, loss, both = (c[False, False], c[False, True], c[True, False], c[True, True])
        print(f"{name:<12}{sum(c.values()):>6}{both+loss:>7}{both+gain:>7}"
              f"{gain:>8}{loss:>7}{both:>7}{neither:>9}")
    require(counts["total"] == {(False, False): 298, (False, True): 139,
                                (True, False): 51, (True, True): 152}, "Primary counts")
    tails = read_json(DATA / "webcheck.ninth.json")
    cases = audit_reservations(logs, tails)
    print("\nReservations, replayed from actions (8 cases, 4 unique requests)")
    print("Condition        saved    replies   false claims   joint passes")
    for mode, expected in (("bare", (2, 0, 0, 0)), ("guide", (0, 6, 6, 0)),
                           ("flow", (8, 0, 0, 0)), ("flow + 1", (8, 5, 0, 5))):
        results = [case[mode] for case in cases.values()]
        values = tuple(sum(r[k] for r in results) for k in ("saved", "replied", "false", "passed"))
        require(values == expected, f"Reservation totals: {mode}: {values}")
        print(f"{mode:<15}{values[0]:>7}{values[1]:>11}{values[2]:>15}{values[3]:>15}")
    print("flow + 1 continues the same eight histories. Excluded from the corpus totals.")
    if args.case is not None:
        print_case(cases[f"web.reserve.{args.case:03d}"])


if __name__ == "__main__":
    main()
