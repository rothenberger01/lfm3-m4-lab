"""Collect one serial, counterbalanced LFM3 comparison. See README for dependencies."""
import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import http.client
from itertools import zip_longest
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text())
CASES = json.loads((HERE / "prompts.json").read_text())
MODES = PLAN["rounds"][0]
EOS = 124900
clock = time.perf_counter


def order(rep):
    seq = [key for row in zip_longest(*PLAN["groups"].values()) for key in row if key]
    if rep % 2:
        seq.reverse()
    k = len(seq) // 2 if rep >= 2 else 0
    return seq[k:] + seq[:k]


def validate_cases():
    assert set(CASES) == set(PLAN["inputs"]) == set(order(0))
    for key, case in CASES.items():
        assert case["id"] == key and key in PLAN["groups"][case["group"]]
        assert case["cap"] == PLAN["caps"][case["group"]]
        assert sha256(str(case["tokens"]).encode()).hexdigest() == case["input_hash"] == PLAN["inputs"][key]


class Local(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=120)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(path, route, body=None):
    with closing(Local(path)) as conn:
        conn.request("GET" if body is None else "POST", route,
                     None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status == 503:
            raise ConnectionError("server is loading")
        if response.status != 200:
            raise RuntimeError(str(data)[:500])
        return data


@contextmanager
def gguf(mode):
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="lfm3-") as tmp, tempfile.TemporaryFile(dir=tmp) as log:
        path = tmp + "/model.sock"
        args = [os.environ["LLAMA_SERVER"], "-m", os.environ["GG_MODEL"], "-ngl", "99",
                "-fa", "on", "--jinja", "-c", str(PLAN["context"]), "--parallel", "1", "-t", "4",
                "--cache-ram", "0", "--no-cache-prompt", "--offline", "--host", path, "--no-webui"]
        if mode == "dflash":
            args += ["-md", os.environ["DFLASH"], "--spec-type", "draft-dflash2",
                     "--spec-draft-n-max", str(PLAN["draft_limit"]), "--spec-draft-ngl", "99"]
        proc = subprocess.Popen(args, cwd=tmp, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                env={"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin", "TMPDIR": tmp})
        try:
            deadline = clock() + 90
            while clock() < deadline:
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-950:])
                try:
                    if request(path, "/health")["status"] == "ok":
                        break
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError("model load")
            for case in CASES.values():
                encoded = request(path, "/tokenize", dict(content=case["prompt"], add_special=False,
                                                         parse_special=True))["tokens"]
                assert encoded == case["tokens"], (case["id"], encoded[:8], len(encoded))

            def generate(case):
                result = request(path, "/completion", dict(prompt=case["tokens"], temperature=PLAN["temperature"],
                                 seed=PLAN["seed"], repeat_penalty=1, n_predict=case["cap"],
                                 cache_prompt=False, return_tokens=True, stream=False))
                t = result["timings"]
                ids = result["tokens"]
                assert t["prompt_n"] == len(case["tokens"]) and not t.get("cache_n", 0), t
                assert t["predicted_n"] == len(ids), (len(ids), ids[-4:], t, result.get("stop_type"))
                draft = t.get("draft_n", 0)
                assert (draft > 0) == (mode == "dflash"), t
                return dict(ids=ids, ttft_ms=t["prompt_ms"], total_ms=t["prompt_ms"] + t["predicted_ms"],
                            drafted=draft, accepted=t.get("draft_n_accepted", 0))
            yield generate
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


@contextmanager
def mlx():
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.generate import generate_step, generation_stream
    model, tokenizer = mlx_lm.load(os.environ["TARGET"])
    for case in CASES.values():
        assert tokenizer.encode(case["prompt"], add_special_tokens=False) == case["tokens"], case["id"]

    def generate(case):
        x = mx.array(case["tokens"])
        mx.eval(x)
        out = []
        start = clock()
        it = generate_step(x, model, max_tokens=case["cap"], prefill_step_size=2048)
        for token, _ in it:
            out.append(int(token))
            if len(out) == 1:
                first = clock()
            if token == EOS or len(out) == case["cap"]:
                break
        it.close()
        mx.synchronize(generation_stream)
        return dict(ids=out, ttft_ms=1000 * (first - start), total_ms=1000 * (clock() - start))
    yield generate


@contextmanager
def tasor(rep):
    # Optional local research engine. The public baseline runs do not import it.
    from joint24 import Joint
    spec = json.loads((Path(os.environ["ART"]) / "selected.json").read_bytes())
    engine = Joint({"bind": dict(spec, slot_rule="bind")}, prepared=True)
    assert engine.info["metadata_cache"] == "ready"

    def generate(case):
        r = engine.run(case, "bind", rep)
        return dict(ids=r["ids"], ttft_ms=r["ttft_ms"], total_ms=r["total_ms"],
                    path=r["path"], conservative=bool(r["transfer"].get("conservative", False)))
    yield generate


def worker(args):
    mode, rep = args.worker, args.rep
    backend = mlx() if mode == "mlx" else tasor(rep) if mode == "tasor" else gguf(mode)
    with backend as generate, args.output.open("a") as f:
        warm = generate(dict(CASES["flute"], cap=24))
        assert 1 < len(warm["ids"]) <= 24
        for key in (["flute", "ru_09"] if args.smoke else order(rep)):
            case = CASES[key]
            start = time.monotonic_ns()
            row = generate(case)
            end = time.monotonic_ns()
            ids = row["ids"]
            assert 1 < len(ids) <= case["cap"] and (ids[-1] == EOS or len(ids) == case["cap"]), (key, len(ids), ids[-3:])
            assert 0 < row["ttft_ms"] < row["total_ms"]
            row.update(id=key, mode=mode, rep=rep, n=len(ids), prompt_n=len(case["tokens"]),
                       input_hash=case["input_hash"], start_ns=start, end_ns=end)
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            print(rep, mode, key, len(ids), round(1000*(len(ids)-1)/(row["total_ms"]-row["ttft_ms"]), 1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--modes", nargs="+", choices=MODES, default=["mlx", "gguf", "dflash"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    p.add_argument("--rep", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    validate_cases()
    if args.worker:
        worker(args)
        return
    args.output.touch(exist_ok=False)
    for rep, modes in enumerate(PLAN["rounds"][:1] if args.smoke else PLAN["rounds"]):
        for mode in modes:
            if mode in args.modes:
                subprocess.run([sys.executable, "-B", str(HERE / "run.py"), str(args.output.absolute()),
                                "--worker", mode, "--rep", str(rep)] + (["--smoke"] if args.smoke else []), check=True)


if __name__ == "__main__":
    main()
