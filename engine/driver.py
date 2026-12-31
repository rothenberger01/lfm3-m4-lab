"""Local CLI. The reference runs separately and never supplies tokens to TASOR."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
COMPARISON = HERE.parent / "comparison"
EOS = 124900


def calibration():
    name = os.environ.get("TASOR_CALIBRATION")
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute() or not path.is_file() or path.suffix != ".npz":
        raise SystemExit("TASOR_CALIBRATION must name a local .npz file by absolute path")
    return sha256(path.read_bytes()).hexdigest()


def get_tools(path):
    if not path:
        return None
    tools = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tools, list) or not tools:
        raise ValueError("Expected a nonempty array of function tools")
    for tool in tools:
        f = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(f, dict) or tool.get("type") != "function" or not isinstance(f.get("name"), str):
            raise ValueError("Each tool needs type=function and a function name")
        params = f.get("parameters")
        if not isinstance(params, dict) or not isinstance(params.get("properties"), dict):
            raise ValueError("Each function needs parameters.properties")
        required = params.get("required", [])
        if not isinstance(required, list) or any(not isinstance(k, str) or k not in params["properties"] for k in required):
            raise ValueError("Required fields must be declared in properties")
    return tools


def build_case(args, tokenizer):
    from cases24 import pack

    if args.example:
        if args.tools or args.limit is not None:
            raise ValueError("Examples use their archived schemas and output limits")
        examples = json.loads((COMPARISON / "prompts.json").read_text(encoding="utf-8"))
        if args.example not in examples:
            raise ValueError("Unknown example. Choose from " + ", ".join(examples))
        return examples[args.example]
    text = sys.stdin.read() if args.prompt == "-" else args.prompt
    tools = get_tools(args.tools)
    if not text.strip() or "<|" in text or (tools and "<|" in json.dumps(tools)):
        raise ValueError("Use nonempty plain text without chat control markers")
    limit = 128 if args.limit is None else args.limit
    if not 2 <= limit <= 4096:
        raise ValueError("The output limit must be between 2 and 4096")
    budget = 4095 if args.context == 4096 else args.context
    return pack(tokenizer, "local", "custom", text, limit, tools, budget)


def generate(case, capacity, rule):
    if capacity == 4096:
        from joint24 import Joint

        spec = json.loads((HERE / "data/layers/selected.json").read_text())
        session = Joint({rule: dict(spec, slot_rule=rule)}, prepared=True)
        return session.run(case, rule, 0)
    from ring import make
    from arena import Arena
    from slot_match24 import parse

    tile = "4x1x8"
    if parse(case["tokens"], case.get("tools")):
        from longtools import machine, request

        h, stream = machine(capacity, 32, tile, range(8, 81, 8), shared=True)
        return request(h, stream, case, 0, rule)
    q = make(capacity, window=1024, sink=64, tile=tile)
    return Arena(q, grain=32, ladder=True, anchor=None, shared=True, early=True).ask(case, "dual")


def ask(argv):
    parser = argparse.ArgumentParser(prog="tasor ask")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("prompt", nargs="?", help="plain text or - for stdin")
    source.add_argument("--example", help="a case ID from comparison/prompts.json")
    parser.add_argument("--tools", type=Path, help="JSON array of function schemas, never executed")
    parser.add_argument("--limit", type=int, help="maximum output tokens including EOS (default 128)")
    parser.add_argument("--context", type=int, choices=[4096, 8192, 16384, 32768, 65536], default=4096)
    parser.add_argument("--rule", choices=["direct", "bind"], default="bind")
    parser.add_argument("--verify", action="store_true", help="compare every output ID with plain greedy MLX-LM")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(os.environ["TARGET"]) / "tokenizer.json"))
    try:
        case = build_case(args, tok)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    profile = calibration()
    ref = None
    if args.verify:
        raw = subprocess.check_output([sys.executable, "-B", str(HERE / "reference.py")],
                                      input=json.dumps(case), text=True)
        ref = json.loads(raw)
    with redirect_stdout(sys.stderr):
        row = generate(case, args.context, args.rule)
    ids = [int(i) for i in row["ids"]]
    ended = ids[-1] == EOS
    text = tok.decode(ids[:-1] if ended else ids, skip_special_tokens=False)
    fallback = bool(row.get("fallback") or row.get("transfer", {}).get("conservative"))
    result = dict(text=text, ids=ids, input_tokens=len(case["tokens"]), input_hash=case["input_hash"],
                  output_tokens=len(ids), eos=ended, ttft_ms=row["ttft_ms"], total_ms=row["total_ms"],
                  path=row.get("path"), fallback=fallback, calibration_sha256=profile)
    if ref is not None:
        mismatch = next((i for i, (x, y) in enumerate(zip_longest(ids, ref["ids"])) if x != y), None)
        result.update(mlx=ref, match=mismatch is None, first_difference=mismatch)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        print(text)
        print(f"{len(ids)} tokens, first {row['ttft_ms']:.1f} ms, total {row['total_ms']:.1f} ms, "
              f"stop={'EOS' if ended else 'limit'}, fallback={fallback}", file=sys.stderr)
        if ref is not None:
            print("MLX-LM IDs match" if mismatch is None else f"First different ID at index {mismatch}", file=sys.stderr)
    return 1 if args.verify and (fallback or not result["match"]) else 0


def main(cmd, argv):
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    if cmd == "cache":
        if argv:
            raise SystemExit("Usage: sh engine/tasor cache")
        calibration()
        subprocess.run([sys.executable, "-B", str(HERE / "fast/scripts/cyrillic.py")], check=True)
        from weights24 import build

        build()
    elif cmd == "ask":
        return ask(argv)
    elif cmd == "compare":
        if not any(x == "--modes" or x.startswith("--modes=") for x in argv):
            argv += ["--modes", "mlx", "tasor"]
        if "tasor" in argv and not any(flag in argv for flag in ("-h", "--help")):
            if not all((Path(os.environ["MW"]) / f"weights-aux.{ext}").is_file() for ext in ("json", "bin")):
                raise SystemExit("Run sh engine/tasor cache before comparing TASOR")
            print("Draft calibration SHA-256:", calibration() or "none (stock Q4_0)", file=sys.stderr)
        return subprocess.call([sys.executable, "-B", str(COMPARISON / "run.py"), *argv])
    elif cmd == "calibrate":
        from calibrate import fit

        fit(argv)
    else:
        raise SystemExit("Unknown command. Run sh engine/tasor help")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
