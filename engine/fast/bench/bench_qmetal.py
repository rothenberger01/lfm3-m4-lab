"""Single-request projection and short-convolution benchmark. JSONL on stdout.

A sample evaluates a list of distinct layers in one mx.eval. The measured interval
includes MLX graph evaluation, encoding, GPU work and a final sync, excluding
Python graph creation, weight packing, validation, reading the checkpoint and JIT.
"""
import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import struct
import time

import mlx.core as mx
import numpy as np
from qmetal import conv7, pack, pack_swiglu, qlinear, tree_paths, sandwich, attention, attention_paths, join


def emit(**data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


class Source:
    def __init__(self, folder):
        self.file = Path(folder) / "model.safetensors"
        with self.file.open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(length))
        self.base = 8 + length

    def tensor(self, name):
        item = self.header["language_model.model." + name]
        lo, hi = item["data_offsets"]
        dtype = {"BF16": "<u2", "U32": "<u4"}[item["dtype"]]
        with self.file.open("rb") as f:
            f.seek(self.base + lo)
            t = np.fromfile(f, dtype=dtype, count=(hi-lo)//np.dtype(dtype).itemsize)
        a = mx.array(t.reshape(item["shape"]))
        return a.view(mx.bfloat16) if item["dtype"] == "BF16" else a

    def proj(self, layer, kind):
        if kind == "ff":
            return self.proj(layer, "w1"), self.proj(layer, "w3")
        suffix = {"w1": "feed_forward.w1", "w2": "feed_forward.w2",
                  "w3": "feed_forward.w3", "in": "conv.in_proj",
                  "out": "conv.out_proj", "q": "self_attn.q_proj",
                  "k": "self_attn.k_proj"}
        name = ("embed_tokens" if kind == "head"
                else f"layers.{layer}.{suffix[kind]}")
        return tuple(self.tensor(name + "." + key) for key in ("weight", "scales", "biases"))


def reference(x, proj):
    w, s, b = proj
    return mx.quantized_matmul(x, w, scales=s, biases=b, transpose=True, group_size=64, bits=4)


def mlxff(x, pair):
    gate = reference(x, pair[0])
    return (gate * mx.sigmoid(gate)) * reference(x, pair[1])


def quality(got, ref):
    delta = got.astype(mx.float32) - ref.astype(mx.float32)
    stats = [mx.sum(got != ref), mx.max(mx.abs(delta)), mx.mean(delta * delta),
             mx.mean(mx.square(ref.astype(mx.float32))),
             mx.sum(mx.argmax(got, axis=-1) != mx.argmax(ref, axis=-1))]
    mx.eval(*stats)
    num, peak, square, refsq, top = (a.item() for a in stats)
    return dict(numel=ref.size, unequal=num, max_abs=peak,
                relative_l2=(square / max(refsq, 1e-20))**0.5, argmax_diff=top)


def measure(fn):
    arrays = fn()
    t = time.perf_counter_ns()
    mx.eval(*arrays)
    mx.synchronize()
    return (time.perf_counter_ns() - t) * 1e-6, arrays


def bench(kind, m, source, args):
    if kind in ("in", "out"):
        layers = [0, 1] + list(range(3, 24, 2))
    elif kind in ("q", "k"):
        layers = list(range(2, 24, 2))
    else:
        layers = [0] if kind == "head" else list(range(24))
    layers = layers[:args.layers]
    weights = [source.proj(i, kind) for i in layers]
    gated = kind == "ff"
    first = weights[0][0] if gated else weights[0]
    n, words = first[0].shape
    k = words * 8
    n_read = n * (2 if gated else 1)
    byte_count = len(layers) * n_read * k * 9 // 16
    xs = [mx.random.normal((1, m, k)).astype(mx.bfloat16) for _ in layers]
    mx.eval(xs, weights)
    need_pack = any(v.startswith(("mma", "magic")) for v in args.variants)
    if need_pack:
        pk = [pack_swiglu(*w) if gated else pack(*w) for w in weights]
        mx.eval(pk)
    if any(v.startswith(("pair", "quad")) for v in args.variants):
        joined = [join(*w) for w in weights] if gated else weights
        mx.eval(joined)
    ref_fn = mlxff if gated else reference
    batch_ref = ref_fn(xs[0], weights[0])
    seq_ref = mx.concatenate([ref_fn(xs[0][:, t:t+1], weights[0]) for t in range(m)], axis=1)
    mx.eval(batch_ref, seq_ref)
    variants = {}
    for name in args.variants:
        if name == "mlx":
            fn = lambda: [ref_fn(x, p) for x, p in zip(xs, weights)]
        elif name.startswith("stripe"):
            mode, bn = name.split("-")
            if gated or (m > 8 and int(bn) == 16):
                continue
            fn = lambda t=mode, b=int(bn): [qlinear(x, *p, mode=t, bn=b) for x, p in zip(xs, weights)]
        elif name in ("pair", "pair_sum", "quad", "quad_sum"):
            fn = lambda mode=name: [qlinear(x, *p, mode=mode, gated=gated) for x, p in zip(xs, joined)]
        elif name.startswith("qmv"):
            if gated:
                continue
            rows = int(name[3:])
            fn = lambda r=rows: [qlinear(x, *p, rows=r) for x, p in zip(xs, weights)]
        else:
            mode, bn, split = name.split("-")
            fn = lambda t=mode, b=int(bn), s=int(split): [
                qlinear(x, p, mode=t, split=s, bn=b, gated=gated)
                for x, p in zip(xs, pk)]
        variants[name] = fn
    run(variants, args, kind, m, n_read, k, byte_count, len(layers), batch_ref, seq_ref)


def run(variants, args, kind, m, n, k, byte_count, calls, batch_ref, seq_ref):
    times = {}
    checks = {}
    for name, fn in variants.items():
        try:
            _, warm = measure(fn)
            y = warm[0]
            checks[name] = {"batch": quality(y, batch_ref), "single": quality(y, seq_ref)}
            for _ in range(args.warmup - 1):
                measure(fn)
            if checks[name]["batch"]["relative_l2"] > 0.04:
                emit(event="bad_kernel", layer=kind, m=m, variant=name, **checks[name])
                continue
            times[name] = []
        except Exception as exc:
            emit(event="error", layer=kind, m=m, variant=name, error=str(exc))
            if args.fail_fast:
                raise
    rng = random.Random(args.seed + m)
    for _ in range(args.runs):
        order = list(times)
        rng.shuffle(order)
        for name in order:
            ms, _arr = measure(variants[name])
            times[name].append(ms)
    for name, values in times.items():
        med = statistics.median(values)
        emit(event="measurement", layer=kind, variant=name, m=m, n=n, k=k, calls=calls,
             streamed_weight_bytes=byte_count, samples_ms=values, median_ms=med,
             us_per_projection=med*1000/calls,
             effective_weight_GBs=byte_count/(med*1e6) if byte_count else None,
             effective_TFLOPs=(2*m*n*k*calls)/(med*1e9) if byte_count else None,
             peak_mlx_bytes=mx.get_peak_memory(), **checks[name])


def bench_conv(m, source, args):
    layers = ([0, 1] + list(range(3, 24, 2)))[:args.layers]
    weights = [source.tensor(f"layers.{i}.conv.conv.weight") for i in layers]
    x = [mx.random.normal((1, m, 6144)).astype(mx.bfloat16) for _ in layers]
    h = [mx.random.normal((1, 6, 2048)).astype(mx.bfloat16) for _ in layers]
    paths = tree_paths(list(range(-1, m-1)))
    mx.eval(weights, x, h, paths)

    def basic(a, b, p):
        l, c, r = mx.split(a, 3, axis=-1)
        seq = mx.concatenate((p, l*r), axis=1)
        return mx.conv1d(seq, b, groups=2048) * c, seq

    ref, states = basic(x[0], weights[0], h[0])
    arr, updated = conv7(x[0], weights[0], h[0])
    if not mx.array_equal(updated, states).item():
        raise RuntimeError("wrong convolution rollback history")
    if m > 1:
        parents = [-1] + [(i - 1)//2 for i in range(1, m)]
        pp = tree_paths(parents)
        branched, new_states = conv7(x[0], weights[0], h[0], pp)
        if not mx.array_equal(new_states, states).item():
            raise RuntimeError("wrong tree convolution history")
        gathered = states[0][pp]
        expected = mx.conv1d(gathered, weights[0], groups=2048)[:, 0][None, :, :]
        expected = expected * x[0][:, :, 2048:4096]
        emit(event="tree_check", m=m, **quality(branched, expected))

    def graph(f):
        return [v for a, b, p in zip(x, weights, h) for v in f(a, b, p)]
    variants = {"mlx": lambda: graph(basic), "conv7": lambda: graph(conv7),
                "tree7": lambda: graph(lambda a, b, p: conv7(a, b, p, paths))}
    run(variants, args, "conv", m, 2048, 7, 0, len(layers), ref, ref)


def bench_norm(m, source, args):
    layers = list(range(min(24, args.layers)))
    weights = [(source.tensor(f"layers.{i}.post_operator_norm.weight"),
                source.tensor(f"layers.{i}.ffn_norm.weight")) for i in layers]
    x = [mx.random.normal((1, m, 2048)).astype(mx.bfloat16) for _ in layers]
    h = [mx.random.normal((1, m, 2048)).astype(mx.bfloat16) for _ in layers]
    mx.eval(weights, x, h)

    def basic(a, b, w1, w2):
        residual = b + mx.fast.rms_norm(a, w1, 1e-5)
        return residual, mx.fast.rms_norm(residual, w2, 1e-5)

    refh, ref = basic(x[0], h[0], *weights[0])
    got, _ = sandwich(x[0], h[0], *weights[0])
    emit(event="residual_check", m=m, **quality(got, refh))

    def graph(f):
        return [v for a, b, p in zip(x, h, weights) for v in reversed(f(a, b, *p))]
    variants = {"mlx": lambda: graph(basic), "sandwich": lambda: graph(sandwich)}
    run(variants, args, "norm", m, 2048, 1, 0, len(layers), ref, ref)


def bench_attn(kind, m, args):
    window = 256 if kind in ("window", "ring") else 0
    ring = kind == "ring"
    ring_idx = args.prefix % 256 if ring else None
    ring_slot = mx.array([ring_idx], dtype=mx.uint32) if ring else None
    prefix = args.prefix
    length = m + prefix
    cap = length + 32  # exercise noncontiguous K/V head strides
    def rand(*shape):
        return mx.random.normal(shape).astype(mx.bfloat16)
    acts = [(rand(1, m, 16, 128), rand(1, 4, cap, 128)[:, :, :length],
             rand(1, 4, cap, 128)[:, :, :length], rand(1, m, 16))
            for _ in range(min(args.layers, 11))]
    mask = "causal"
    if window:
        pos = mx.arange(length)[None, :]
        stop = (prefix + mx.arange(m))[:, None]
        mask = (pos <= stop) & (pos > stop - window)
        mx.eval(mask)
    mx.eval(acts)

    def basic(a, b, c, d):
        y = mx.fast.scaled_dot_product_attention(
            a.transpose(0, 2, 1, 3), b, c, scale=128**-0.5, mask=mask)
        return (y.transpose(0, 2, 1, 3) * mx.sigmoid(d)[..., None]).reshape(1, m, 2048)

    def sequential(q, k, v, g, paths):
        results = []
        for i, p in enumerate(paths):
            lo = max(0, prefix + len(p) - window) if window else 0
            if p == list(range(i + 1)):
                ks, vs = k[:, :, lo:prefix+i+1], v[:, :, lo:prefix+i+1]
            else:
                idx = mx.array(list(range(lo, prefix)) + [prefix+j for j in p])
                ks, vs = mx.take(k, idx, axis=2), mx.take(v, idx, axis=2)
            if ring and ks.shape[2] == 256:
                shift = (ring_idx + len(p)) % 256
                ks, vs = mx.roll(ks, shift, axis=2), mx.roll(vs, shift, axis=2)
            val = mx.fast.scaled_dot_product_attention(
                q[:, i:i+1].transpose(0, 2, 1, 3), ks, vs, scale=128**-0.5)
            results.append(val.transpose(0, 2, 1, 3))
        return (mx.concatenate(results, axis=1) * mx.sigmoid(g)[..., None]).reshape(1, m, 2048)

    ref = basic(*acts[0])
    seq = sequential(*acts[0], [list(range(i+1)) for i in range(m)])
    if m > 1:
        parents = [-1] + [(i - 1)//2 for i in range(1, m)]
        pp = attention_paths(parents)
        got = attention(*acts[0], window=window, paths=pp, ring_idx=ring_slot)
        tree = [row[1:1+row[0]] for row in pp.tolist()]
        expected = sequential(*acts[0], tree)
        emit(event="tree_attention_check", layer=kind, m=m, **quality(got, expected))
        if args.dual:
            two = attention(*acts[0], window=window, paths=pp, ring_idx=ring_slot, dual=True)
            emit(event="tree_attention_pair_check", layer=kind, m=m, **quality(two, expected))
    variants = {"mlx": lambda: [basic(*p) for p in acts],
                "gqa128": lambda: [attention(*p, window=window, ring_idx=ring_slot) for p in acts]}
    if args.dual:
        variants["gqa2"] = lambda: [attention(*p, window=window, ring_idx=ring_slot, dual=True)
                                    for p in acts]
    run(variants, args, kind, m, 2048, length, 0, len(acts), ref, seq)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=os.environ.get("TARGET"))
    ap.add_argument("--kinds", nargs="+", default=["w1", "w2", "in", "out", "ff", "conv", "norm", "attention", "window"])
    ap.add_argument("--m", nargs="+", type=int, default=[2, 4, 8, 12, 16])
    ap.add_argument("--variants", nargs="+", default=["mlx", "qmv2", "mma-16-4", "magic-16-4"])
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--prefix", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--dual", action="store_true", help="Also benchmark dual-head GPU attention")
    args = ap.parse_args()
    if not args.model:
        ap.error("Set --model to the directory containing the MLX safetensors checkpoint")
    if min(args.layers, args.runs, args.warmup) < 1 or min(args.m) < 1 or max(args.m) > 16:
        ap.error("Expected positive counts and M between 1 and 16")
    source = Source(args.model)
    mx.random.seed(args.seed)
    emit(event="config", mlx=importlib.metadata.version("mlx"), **vars(args))
    for kind in args.kinds:
        for m in args.m:
            mx.reset_peak_memory()
            if kind in ("attention", "window", "ring"):
                bench_attn(kind, m, args)
            elif kind == "conv":
                bench_conv(m, source, args)
            elif kind == "norm":
                bench_norm(m, source, args)
            else:
                bench(kind, m, source, args)
            gc.collect()
            mx.clear_cache()


if __name__ == "__main__":
    main()
