"""Embed the recorded observations in the offline reader. No new calls are generated."""
import argparse
import json
from pathlib import Path

from reservations import Reservation, audit_reservations, read_action
from verify import DATA, read_json, read_logs, verify_files

OUT = Path(__file__).resolve().with_name("replay.html")
START = '<script type="application/json" id="records">'
END = '</script>'


def frames(row, continuation):
    page = Reservation(row["initial"])
    steps = list(row["trace"])
    if continuation:
        steps.append({**continuation, "calls": continuation["verdict"]["calls"]})
    result = []
    for step in steps:
        action = read_action(step)
        if action:
            name, args = action
            page.apply(name, args)
            answer = ""
        else:
            name, answer = "reply", step["text"]
        s = page.state
        result.append(dict(op=name, qty=s["fields"].get("qty", ""), saved=s["reserved"],
                           notice=s["notice"], answer=answer, attempts=s["attempts"].copy()))
    return result


def dataset():
    verify_files()
    logs = read_logs()
    tails = read_json(DATA / "webcheck.ninth.json")
    source = audit_reservations(logs, tails)
    ninth = {r["key"]: r for r in tails}
    data = {}
    for key, item in source.items():
        pair = data[key[-3:]] = dict(stock=item["stock"], request=item["user"])
        for label, mode in (("browser", "guide"), ("webcheck", "flow")):
            r = next(r for r in logs[label] if r["key"] == key and r["mode"] == mode)
            pair[mode] = frames(r, ninth[key] if mode == "flow" else None)
            pair[mode + "Prompt"] = r["system"]
            pair["product"] = r["initial"]["fixture"]["product"]
            pair["want"] = int(item[mode]["attempts"][0])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(dataset(), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    before, tail = OUT.read_text(encoding="utf-8").split(START)
    original, after = tail.split(END, 1)
    if args.check:
        if original != data:
            raise ValueError("Replay is stale. Run python3 agents/build_replay.py")
        print("Offline replay matches the eight short-guide and revised-guide histories.")
    else:
        OUT.write_text(before + START + data + END + after, encoding="utf-8")


if __name__ == "__main__":
    main()
