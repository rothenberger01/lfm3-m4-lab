# When do two rounding programs agree on every integer?

[Project](../README.md) · [General theorem](periodic/GeneralLaw.lean#L32) · [Proof guide](periodic/README.md) · [Russian notes](periodic/README.ru.md)

While working on numerical agreement in a 4-bit inference engine, we asked a simpler mathematical question. Can a step in a sequence of roundings be removed without changing the answer **for any integer input**?

These two projects study exact integer rules. No benchmark speedup is attributed to either theorem. The proofs do not establish priority over other work or certify a floating-point implementation of LFM3.

## GridWords

Consider rounding to a multiple of 2, then 4, then 8. Break ties toward the even grid index. On every integer, this chain agrees with rounding to a multiple of 2 and then 8. The middle step is redundant. Omitting the first step as well can change the answer.

| Input | To 2, then 4, then 8 | To 2, then 8 | Directly to 8 |
|---:|---|---|---|
| 5 | 4 → 4 → **0** | 4 → **0** | **8** |
| 11 | 12 → 12 → **16** | 12 → **16** | **8** |

[GridWords.lean](gridwords/GridWords.lean) proves a classification for chains on integer grids, with signed results and a generalization to other bases. For binary grids, the classification uses a canonical set of levels that fills single-level gaps. The [independent integer checker](gridwords/independent_check.py) tests finite examples. It is distinct from the proof.

## Periodic

Now divide by two at every step. Even inputs have one answer. At an odd input `2j + 1`, a table indexed by `j mod q` decides whether to output `j` or `j + 1`. Each step may use its own table with q bits. A smaller fundamental period dividing q is allowed. No addition or multiplication intervenes between steps.

For `q = 4` each step has 16 tables. Six steps give `16⁶ = 16,777,216` programs. Many have the same output on every integer, including negative inputs. **185,408 distinct functions remain.**

![At period four, the function counts from depths one to six are 16, 144, 1,016, 6,240, 35,072 and 185,408.](counts.png)

**Counting idea.** Each monotone function is determined by the last input producing an output at most y, for each integer y. A finer step changes each boundary x into either 2x or 2x + 1. A table entry has no effect if none of the current boundaries visits that residue. Dropping that bit avoids counting a duplicate. The old boundary is recovered by floor division by two. This gives a small [integer counter](count.py) and the separate [Lean formalization](periodic/Periodic.lean).

**General law.** Let N(q,k) count distinct functions with k steps. For each fixed even q ≥ 4, set uₖ = N(q,k) / 2^(qk/2). There are rational A and D and real C, ρ and θ with A, C > 0 and 0 < θ < ρ < 1 such that

~~~text
uₖ = A k + D + C ρᵏ + O(θᵏ).
~~~

The gap above the line is positive and strictly decreasing. The proof also identifies the limiting ratio ρ through a pair of random walks. Read the [precise statement](periodic/GeneralLaw.lean) and [archived Lean verification log](periodic/verification.txt).

## Verification

These commands run without Lean. Do not use Python's `-O` flag for the original GridWords checker.

~~~sh
python3 rounding/count.py
python3 rounding/gridwords/independent_check.py
~~~

The counter compares small cases with exhaustive enumeration and checks the archived file hashes. With **Lean 4.22.0** on PATH, the following two files use only `Init`, with no Mathlib dependency.

~~~sh
lean -j2 --trust=0 -DwarningAsError=true rounding/gridwords/GridWords.lean
lean -j2 --trust=0 -DwarningAsError=true rounding/periodic/Periodic.lean
~~~

The unrestricted even-period theorem additionally requires Mathlib v4.22.0. The project pins its versions. Fetching the dependencies can require several GB. From the repository root, with Elan available, run

~~~sh
cd rounding/periodic
lake update
lake exe cache get
lake env bash verify.sh
~~~

The script checks all modules and [the combined source](periodic/single/PeriodicAll.lean). The [archived log](periodic/verification.txt) lists the standard axioms `propext`, `Classical.choice` and `Quot.sound` for `Periodic.general_law`. The top-level Python audit does not rebuild Mathlib or run Lean.
