# What changes when the input grows?

[Overview](../README.md) · [Tools](README.md) · [Method](method.md) · [Settings](data/configs.json)

At 64,768 input tokens, sequential MLX decoded at **48.97 tok/s** and our engine with DFlash2 at **79.20 tok/s**. This was one Russian writing prompt and one coding prompt, each repeated four times per engine. It measures the time from the first output token to the last.

![Alternating pairs on a base M4. The decode ratio over MLX fell from 2.59 at 512 tokens on the rerun to 1.62 at 64,768.](figures/context.png)

| Input tokens | MLX | Our engine | Ratio | Faster pairs |
|---:|---:|---:|---:|---:|
| 512, initial run with load spike | 77.41 | 199.14 | 2.57× | 8/8 |
| 512, rerun shown above | 85.76 | 222.29 | 2.59× | 8/8 |
| 4,352 | 76.61 | 184.79 | 2.41× | 8/8 |
| 32,000 | 62.83 | 114.85 | 1.83× | 8/8 |
| 64,768 | 48.97 | 79.20 | 1.62× | 8/8 |

The two engines were resident together and ran serially in alternating order. Both primed their own prefix. At 64,768 input tokens MLX reused 63,488 and the engine reused 64,704. Comparing decode excludes that difference in input work. Writing stopped at 192 output IDs and code at 224. The eight engine outputs at this length matched all 1,664 corresponding MLX IDs. This small sample gives no estimate of accuracy on unfamiliar documents.

[Alternating harness](implementation/interleave.py) · [MLX rows](data/alternating-mlx.jsonl) · [Engine rows](data/engine.jsonl) · [Computed results](results.json)

## Two changes inside our DFlash2 implementation

One change lets several candidate positions share reads of the same attention history. A second limits the draft model to the first 64 positions and a rolling window of 1,024 recent positions. LFM3 still checks candidates with the full history allowed by each target layer. The four modes in this experiment kept the same storage allocation.

| Input tokens | Earlier path | Shared reads | Short draft history | Both |
|---:|---:|---:|---:|---:|
| 4,352 | 160.30 | 172.51 | 175.04 | 193.28 |
| 8,448 | 106.00 | 122.77 | 129.94 | 156.47 |
| 16,640 | 84.77 | 104.33 | 122.00 | 165.99 |
| 32,000 | 43.21 | 54.79 | 74.59 | 114.85 |

Two tasks, two repeats each, four modes at each length. Across the 64 generations, 13,312 output IDs matched the reference. The **2.66×** gain at 32,000 compares the first and last modes **inside our engine**. The 1.83× figure in the previous experiment uses sequential MLX as its baseline. Each table was calculated from separate runs.

[Experiment design](implementation/paired.py) · [Metal template](implementation/shared_attention.metal) · [Draft cache](implementation/draftwindow.py)

## Peak memory

Sharing attention history between input processing and generation removed one copy of key/value data. On a 129,280-token input, peak process memory fell by **1.62 GiB**, about **29%**. This is the process peak recorded during separate runs of our engine. The machine has 16 GB of unified memory.

![An initial result of 13.76 tok/s rose to 45.66 on rerun with two copies. Sharing one copy reached 46.64 and cut peak memory to 3.94 GiB.](figures/memory.png)

The initial two-copy run gave 13.76 tok/s while other workloads were active. The identical variant reached 45.66 on rerun. The one-copy version reached 46.64 tok/s. The first run lacks detailed telemetry, so the size of any particular background effect is unknown. We retain that run and exclude it from the comparison. There were two repeats in the initial run and three in each later series. The decode rate uses writing and code. Each memory series also included a short recall question.

In the one-copy series, the first token took **282.96 s** on the initial read. Eight subsequent requests in the same process reused 129,216 positions each. Median time to first token was **334 ms** with that history already in memory. A different document can require another full read.

The repeated sequential MLX control at this length stopped under memory pressure before completing a response. We make no paired speed claim against MLX here.

## Which outputs matched?

The full accepted context collection covers 896 generations, 105 distinct tokenized inputs and 119,860 output IDs including repeats. The [audit](audit.py) checks each recorded sequence, including EOS when present, against its own reference. The paired and four-mode experiments above are subsets.

An earlier attempt to split the first input block changed **six of nine** outputs. Its [rejected rows](data/rejected.jsonl) are kept separately. A matched token sequence certifies agreement only up to the recorded endpoint.
