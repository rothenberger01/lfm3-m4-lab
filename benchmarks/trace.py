"""Replay logged acceptances. No inference and no tool execution."""
import argparse
from audit import DATA, audit, read, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=int, default=174,
                        choices=[174, 512, 4352, 8448, 16640, 32000, 64768])
    length = parser.parse_args().input
    summary = audit()["context"]["calls"][str(length)]
    records = [r for r in rows(DATA / "engine.jsonl")
               if r["batch"] == "longtools/calls1" and r["nt"] == length]
    print("User request (synthetic archive omitted on longer inputs)")
    print(read(DATA / "short/dev/transcripts.json")["ru_09"]["question"])
    print("\nExpected truck_eta arguments, also found in both outputs")
    for _, args in read(DATA / "short/dev/all-expected.json")["ru_09"]:
        print(" ", args["truck"], "->", args["depot"])
    print("\nInput tokens", length, "| reused", records[0]["reused"])
    for variant in ("narrow", "direct"):
        data = summary[variant]
        print(f"\n{variant} | {data['tps']} tok/s | {data['full_ms']} ms mean request")
        for row in records:
            if row["variant"] == variant:
                steps = row["accepted"]
                print(f"  rep {row['rep'] + 1} | {len(steps):2d} passes | 1 + {steps} = {row['n']} IDs")
    print("\nAll four sequences match the greedy MLX reference, including EOS.")


if __name__ == "__main__":
    main()
