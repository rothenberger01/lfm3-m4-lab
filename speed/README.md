# Measuring the M4 decode rate

[Overview](../README.md) · [Timing records](data/) · [Selected implementation](implementation/)

~~~sh
python3 speed/analyze.py
python3 speed/analyze.py --json
~~~

These commands recompute the measurements on any machine with Python 3.9+. The logs include captured timings from one Mac mini M4, 16 GB, one stream. The commands do not load a model.

## The 517.1 tok/s observation

The [fastest row](data/replications.jsonl#L193) is in `pair2_prune`, tag `d:0:0:3:bound_rm32x4`, repetition 2. The [input](data/extended.json) is `x_tool_ru`.

> Забронируй комнату Ландыш на 2027-04-17, начало 10:30, продолжительность 45 минут.

The target emitted a 49-ID tool call including EOS. The parsed arguments name room Ландыш, 2027-04-17, 10:30, 45 minutes. The first token took 184.56 ms. Six passes delivered the remaining 48 IDs in 92.83 ms. That segment ran at 517.05 tokens/s. Model time for this observation was 277.40 ms. The benchmark neither connected to a booking service nor timed execution of the tool.

![Mean IDs per target pass were 8.00 for a booking call and 2.92 for a writing prompt. Mean pass time was close to 16 ms in both cases.](passes.png)

Two completed series each ran three configuration tags three times per prompt. Every tag and repeat is included. These are observations across variants, not 18 independent prompts or 18 runs of a single binary configuration.

| Room call | Runs | Decode tok/s | Min–max | Above 500 | Including input tok/s |
|---|---:|---:|---:|---:|---:|
| `pair_h8` | 9 | 490.5 | 475.1–502.3 | 1/9 | 169.7 |
| `pair2_prune` | 9 | 508.0 | 494.5–517.1 | 8/9 | 175.6 |
| Pooled | 18 | **499.1** | 475.1–517.1 | **9/18** | **172.6** |

The earlier [sequential MLX measurement](data/historical.jsonl) on this prompt was 91.88 tok/s decode, 195.13 ms to the first token and 717.53 ms total. The later 18 runs averaged 283.91 ms total. The reference was measured once at a different time. These data cannot isolate the contribution of a single change or establish a controlled speedup ratio.

## All ten prompts

Per row, 18 measurements of the same request. TTFT is mean time to the first output ID. All rates in tokens/second. The pooled row weights by recorded time.

| Case | Request | Decode | With input | TTFT (ms) | IDs/pass |
|---|---|---:|---:|---:|---:|
| x_tool_ru | Reservation parameters | 499.1 | 172.6 | 187.7 | 8.00 |
| x_multi | Multiple inventory calls | 401.1 | 347.0 | 134.8 | 6.28 |
| x_tool_en | Forecast parameters | 396.2 | 150.3 | 134.6 | 6.20 |
| x_json | Pantry JSON | 356.9 | 332.6 | 81.2 | 5.55 |
| x_long | Long river measurements | 352.5 | 193.4 | 898.5 | 5.98 |
| x_math | Arithmetic | 337.9 | 316.4 | 80.4 | 5.25 |
| x_ru_think | Tournament problem | 259.7 | 238.1 | 137.9 | 4.09 |
| x_sql | Library SQL | 251.4 | 239.3 | 81.4 | 3.91 |
| x_en | Field guide | 222.3 | 212.7 | 82.1 | 3.48 |
| x_ru | Recording studio article | 185.1 | 176.3 | 109.0 | 2.92 |
| **All 180** | **55,962 output IDs** | **279.1** | **238.6** | **192.8** | **4.40** |

## Timing and verification

- Each measurement starts with an already loaded model and tokenized input. Decode throughput is `1000 × Σ(n − 1) / Σ(decode_ms)`. The input-inclusive rate is `1000 × Σn / Σ(ttft_ms + decode_ms)`. An EOS token counts if emitted. Neither rate includes model loading, tokenization, UI rendering or external side effects.
- The [historical export](data/historical.jsonl) holds full ID arrays for the original MLX run and two earlier layouts. The [later export](data/replications.jsonl) includes two single-run configurations with full IDs and 180 paired timing rows with hashes. The analyzer uses the 180 paired rows for the repeated rates. It excludes warm-ups and single-run measurements from these aggregates.
- The historical `prompt_sha256` hashes the rendered UTF-8 prompt. For each paired record, the verifier hashes little-endian uint32 arrays for the input and reference output IDs, then compares both hashes and the output length. All 180 input and output hash pairs matched. See [the measurement loop](implementation/paired.py#L136-L154).
- The reference is greedy decoding of the same 4-bit model. Matching tokens here says nothing about full-precision model quality, sampling, other inputs or correctness of the answer.

## Separate quick check

The later `quick` profile used a different guide and its own reference timings. The 32 input prompts were unique within this audit. The extended prompts overlap with the ten above. **Do not add the two sample sizes.** Direct ID comparison gave 9,730/9,730 matches. Nine outputs reached EOS and 23 reached the cap. No conservative fallback was recorded.

For timing only, the table retains outputs of at least 256 IDs. The three shorter samples still count in the parity audit. Each engine was measured once per prompt.

| Group | Retained | MLX tok/s | Quick tok/s | Ratio |
|---|---:|---:|---:|---:|
| Mixed | 8/10 | 74.24 | 284.79 | 3.84× |
| Writing | 16/16 | 80.25 | 180.77 | 2.25× |
| Tool sequences | 5/6 | 82.12 | 388.26 | 4.73× |

The six quick/reference JSONL files retain input and output hashes, raw output IDs, timings, stop markers and available acceptance metadata. The original source file hashes are [listed here](data/quick_sources.json). Unused fields such as local runtime settings and per-kernel diagnostics were omitted. Changing the timing baseline can materially change a ratio.

## What was implemented

1. **Candidates.** DFlash2 proposes continuations. The [request guide](implementation/lookup.py#L84) can also predict fragments of the function schema and unique literals from the current request. It does not receive the evaluation answer. [Ranking code](implementation/tree_loss.py) targets the seven available candidate slots.
2. **Verification.** The target evaluates a root and up to seven proposed nodes together. The continuation follows the target’s greedy choices until a mismatch or the end of the proposed path. One pass can therefore yield one to eight new IDs. The room call used all eight on every pass.
3. **Numerics.** In the selected [Metal code](implementation/triple_x.metal#L33-L41), overlapping partial sums are checked before choosing a faster calculation order. [The companion kernel](implementation/triple8.metal) has a repair path and fallback. This is distinct from the [abstract proofs about rounding chains](../rounding/).
4. **Provenance.** The repeated series used `triple28`, the `schema` guide and `teach128` draft calibration. [Quick settings](implementation/quick_profile.json) are included for the separate audit. [Model metadata](implementation/models.lock.json) lists revisions and file hashes. The relevant entries are `target` and `draft`.

The implementation directory contains selected source snapshots for reading. They depend on other local modules, compiled kernels and data. It is not an installable runtime or a complete build of each historical configuration. The repository supports auditing the measurements and checking the mathematics independently of that runtime. For the runnable TASOR configuration from the four-mode benchmark, see [engine](../engine/).
