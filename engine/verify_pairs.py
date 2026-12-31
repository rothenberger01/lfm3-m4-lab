"""Check all greedy MLX-LM and TASOR output IDs in a new comparison log."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path

COMPARISON = Path(__file__).resolve().parent.parent / "comparison"


def check(rows, smoke=False):
    cases = json.loads((COMPARISON / "prompts.json").read_text(encoding="utf-8"))
    rounds = json.loads((COMPARISON / "plan.json").read_text())["rounds"]
    keys = ["flute", "ru_09"] if smoke else list(cases)
    expected = {(rep, k) for rep in range(1 if smoke else len(rounds)) for k in keys}
    seen = {"mlx": {}, "tasor": {}}
    for row in rows:
        mode = row["mode"]
        if mode in ("gguf", "dflash"):
            continue
        pair = row["rep"], row["id"]
        if mode not in seen or pair not in expected or pair in seen[mode]:
            raise ValueError(f"Unexpected or repeated row {mode} {pair}")
        case = cases[row["id"]]
        if row["input_hash"] != case["input_hash"] or row["prompt_n"] != len(case["tokens"]):
            raise ValueError(f"Input differs for {mode} {pair}")
        ids = row["ids"]
        if (not ids or len(ids) != row["n"] or len(ids) > case["cap"] or
                (ids[-1] != 124900 and len(ids) != case["cap"]) or 124900 in ids[:-1] or
                any(type(i) is not int or not 0 <= i < 128000 for i in ids)):
            raise ValueError(f"Invalid output for {mode} {pair}")
        if mode == "tasor" and row["conservative"] is not False:
            raise ValueError(f"Conservative fallback on {pair}")
        seen[mode][pair] = ids
    for mode, results in seen.items():
        missing = expected - results.keys()
        if missing:
            raise ValueError(f"Missing {mode} rows for {sorted(missing)}")
    total = 0
    for pair in sorted(expected):
        a, b = seen["mlx"][pair], seen["tasor"][pair]
        if a != b:
            at = next(i for i, (x, y) in enumerate(zip_longest(a, b)) if x != y)
            raise ValueError(f"First differing output ID for {pair} at zero-based position {at}")
        total += len(a)
    return len(expected), total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with args.log.open(encoding="utf-8") as stream:
        count, tokens = check((json.loads(line) for line in stream), args.smoke)
    print(f"MLX-LM and TASOR agree on {count} pairs, {tokens} output IDs per mode. No conservative fallback.")
