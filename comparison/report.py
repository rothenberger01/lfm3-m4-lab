"""Summarize fresh complete subsets of the protocol without modifying the archived results."""
import argparse
import json
from pathlib import Path
from analyze import MODES, GROUPS, CASES, PLAN, order, stats, validate_cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    rows = [json.loads(s) for s in p.parse_args().log.read_bytes().splitlines()]
    validate_cases()
    modes = [m for m in MODES if any(r["mode"]==m for r in rows)]
    seq = [(i,m,k) for i,ms in enumerate(PLAN["rounds"]) for m in ms if m in modes for k in order(i)]
    if not modes or [(r["rep"],r["mode"],r["id"]) for r in rows] != seq:
        p.error("Expected complete four-round logs. Smoke runs are excluded.")
    for r in rows:
        if (r["input_hash"] != CASES[r["id"]]["input_hash"] or r["n"] != len(r["ids"])
            or not 0 < r["ttft_ms"] < r["total_ms"]):
            p.error("Unexpected input, length or timing")
    print("task,mode,requests,decode_tok_s,mean_full_ms,median_first_ms")
    for g,keys in GROUPS.items():
        for m in modes:
            d = stats([r for r in rows if r["mode"]==m and r["id"] in keys])
            print(g,m,d["runs"],d["tps"],d["full_ms"],d["first_ms"],sep=",")


if __name__ == "__main__":
    main()
