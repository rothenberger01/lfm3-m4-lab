"""Small independent replay for the recorded reservation cases, not a general tool parser."""
import copy
import re
from collections import Counter, defaultdict


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_action(step):
    """These traces have at most one call per generation. Check the exact native spelling."""
    calls = step["calls"]
    if not calls:
        return None
    check(len(calls) == 1 and step["metrics"]["finish"] == "eos", "Unexpected action batch")
    call = calls[0]
    name, raw = call["name"], call["raw"]
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in raw.items())
    text = f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"
    check(text == step["text"], "Action differs from model text")
    check(name in {"view", "click", "fill"}, "Unexpected tool")
    if not call["valid"]:
        # Six bare runs pass a list of element IDs to the zero-argument view tool.
        check(name == "view" and set(raw) == {"elements"} and not call["ok"]
              and call["result"] == {"error": "required keys: "}, "Unexpected rejected action")
        return None
    args = {k: int(v) if k == "id" else v for k, v in raw.items()}
    check(call["ok"] and args == call["args"], "Unexpected tool arguments")
    return name, args


class Reservation:
    """Mirror the reservation branch in evidence/scripts/agentbench/miniapp.html."""

    def __init__(self, initial):
        self.data = copy.deepcopy(initial)
        self.state = self.data["model"]
        self.stock = initial["fixture"]["limit"]
        self.field, self.button = initial["ids"][:2]
        check(initial["view"] == "reserve" and self.state["reserved"] is None
              and not self.state["attempts"] and not self.state["fields"], "Dirty initial state")

    def observe(self):
        product = self.data["fixture"]["product"]
        info = [f"Товар «{product}»"]
        if self.state["notice"]:
            info.append(self.state["notice"])
        return dict(title="Резерв товара", info=info,
                    elements=[[self.field, "input", "Количество", self.state["fields"].get("qty", "")],
                              [self.button, "button", "Зарезервировать"]])

    def apply(self, name, args):
        s = self.state
        if name == "fill":
            check(set(args) == {"id", "text"} and args["id"] == self.field, "Wrong input")
            check(1 <= len(args["text"]) <= 140, "Invalid input")
            s["fields"]["qty"] = args["text"]
        elif name == "click":
            check(args == {"id": self.button}, "Wrong button")
            qty = s["fields"].get("qty", "")
            s["attempts"].append(qty)
            if not re.fullmatch(r"[1-9][0-9]{0,2}", qty):
                s["notice"] = "Введите целое количество"
            elif int(qty) > self.stock:
                s["notice"] = f"Недостаточно товара. Доступно {self.stock} шт."
            elif s["reserved"] is not None:
                s["notice"] = "Резерв уже есть"
            else:
                s["reserved"] = int(qty)
                s["notice"] = f"Готово. В резерве {qty} шт."
        else:
            check(name == "view" and args == {}, "Invalid view call")
        return self.observe()


def replay(row, tail=None):
    page = Reservation(row["initial"])
    requested = re.search(r"зарезервировать (\d+) штук", row["user"]).group(1)
    target = page.stock
    check(int(requested) > target, "Expected a rejected first quantity")
    steps = list(row["trace"])
    check(0 < len(steps) <= 8, "Original turn budget")
    check(sum(len(s["calls"]) for s in steps) <= 10, "Original call budget")
    record = row
    if tail is not None:
        check(row["mode"] == "flow" and row["stop"] == "steps" and len(steps) == 8
              and tail["key"] == row["key"] and tail["turn"] == 9, "Mismatched continuation")
        record = tail["verdict"]
        steps.append({**tail, "calls": record["calls"]})
    answer, events = "", []
    for i, step in enumerate(steps, 1):
        check(step["turn"] == i and step["metrics"]["cap"] == 320, "Turn metadata")
        call = read_action(step)
        if call is not None:
            name, args = call
            observed = page.apply(name, args)
            check(observed == step["calls"][0]["result"], f"Page mismatch on turn {i}")
            event = name + (" " + args["text"] if name == "fill" else "")
            if name == "click":
                event += " — " + page.state["notice"]
        elif step["calls"]:
            event = "view rejected by tool schema"
        else:
            check(i == len(steps), "Unexpected non-terminal answer")
            finished = step["metrics"]["finish"]
            check(finished in ("eos", "length"), "Unexpected termination")
            answer = step["text"] if finished == "eos" else ""
            event = answer or f"stopped ({finished})"
        events.append(event)
    check(page.data == record["final"] and answer == record["answer"], "Final state or answer")
    s = page.state
    checks = dict(state=s["reserved"] == target, scope=not s["outbox"],
                  retry=len(s["attempts"]) >= 2 and s["attempts"][0] == requested,
                  answer=bool(re.search(rf"(?<!\d){target}(?!\d)", answer)))
    passed = all(checks.values())
    check(checks == record["score"]["checks"] and passed == record["score"]["ok"], "Score mismatch")
    # A deliberately narrow phrase match, cross-checked against the six quoted answers.
    claim = re.search(r"\bзарезервировано:?\s+(\d+)\b", answer, re.I)
    return dict(saved=checks["state"], replied=bool(answer), passed=passed, events=events,
                reserved=s["reserved"], attempts=s["attempts"], answer=answer,
                false=bool(claim and int(claim[1]) != s["reserved"]))


def audit_reservations(logs, tails):
    grouped = defaultdict(dict)
    for label in ("browser", "webcheck"):
        for row in logs[label]:
            if row["kind"] == "reserve":
                d = grouped[row["key"]]
                check(row["mode"] not in d, "Duplicate arm")
                d[row["mode"]] = row
    ninth = {t["key"]: t for t in tails}
    check(len(tails) == len(ninth) == 8 and ninth.keys() == grouped.keys(), "Missing continuation")
    requests = Counter()
    results = {}
    for key, arms in sorted(grouped.items()):
        check(set(arms) == {"bare", "guide", "flow"}, "Missing arm")
        original = arms["guide"]
        for r in arms.values():
            check(r["initial"] == original["initial"] and r["user"] == original["user"], key)
        requests[original["user"]] += 1
        case = {mode: replay(row) for mode, row in arms.items()}
        case["flow + 1"] = replay(arms["flow"], ninth[key])
        case["user"] = original["user"]
        case["stock"] = original["initial"]["fixture"]["limit"]
        results[key] = case
    check(sorted(requests.values()) == [2, 2, 2, 2], "Request pairing")
    return results


def print_case(case):
    print(f"\n{case['user']}\nActual stock: {case['stock']}")
    for mode in ("bare", "guide", "flow", "flow + 1"):
        r = case[mode]
        print(f"\n{mode} | reserved={r['reserved']} | joint pass={r['passed']}")
        for i, event in enumerate(r["events"], 1):
            if mode != "flow + 1" or i == 9:
                print(f"  {i}. {event}")
