"""Recount finite examples using exact integers. Independent from Lean and model timings."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(x, q, rule):
    j, odd = divmod(x, 2)
    return j + (odd and not (rule >> (j % q)) & 1)


def count_by_residues(q, depth):
    """Count distinct cut vectors by the residue set they currently visit.

    For a nondecreasing rounded output g, cut[y] is the last integer x for
    which g(x) <= y. Inserting a finer step sends each x to 2*x + bit[x % q].
    Floor division by 2 recovers the previous vector. Distinct vectors never
    merge. Only bits for visited residues matter, even when two different
    choices produce the same next set. Count their multiplicity.
    """
    states = Counter({tuple(range(q)): 1})
    yield 1
    for _ in range(depth):
        nxt = Counter()
        for active, count in states.items():
            for bits in product((0, 1), repeat=len(active)):
                new = {(2*x + bit) % q for x, bit in zip(active, bits)}
                nxt[tuple(sorted(new))] += count
        states = nxt
        yield sum(states.values())


def direct(q, depth):
    """Small independent check. Evaluate every rule sequence on a full input period."""
    outputs = set()
    for choices in product(range(1 << q), repeat=depth):
        values = list(range(q << depth))
        for rule in choices:
            values = [step(x, q, rule) for x in values]
        outputs.add(tuple(values))
    return len(outputs)


def verify():
    base = ROOT / "periodic"
    entries = (base / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in entries:
        digest, name = line.split("  ", 1)
        path = (base / name).resolve()
        if base not in path.parents or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Periodic proof bundle mismatch: {name}")
    grid = ROOT / "gridwords" / "GridWords.lean"
    expected = (grid.parent / "verification.txt").read_text(encoding="utf-8").split("  GridWords.lean")[0]
    if sha256(grid.read_bytes()).hexdigest() != expected.splitlines()[-1]:
        raise ValueError("GridWords proof file mismatch")
    counts = list(count_by_residues(4, 6))
    if counts != [1, 16, 144, 1016, 6240, 35072, 185408]:
        raise ValueError("Disagreement with Periodic.Four.init_values")
    for q in (2, 3, 4):
        for depth, n in enumerate(count_by_residues(q, 3)):
            if direct(q, depth) != n:
                raise ValueError(f"Exhaustive check failed at q={q}, depth={depth}")
    return counts


if __name__ == "__main__":
    print("period = 4")
    print("steps   programs   distinct functions")
    for k, n in enumerate(verify()):
        print(f"{k:>5} {2**(4*k):>10,} {n:>20,}")
    print("Proof file hashes and finite examples verified. Lean is a separate check.")
