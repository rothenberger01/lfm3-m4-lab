# What changes when the input grows?

[Overview](../README.md) · [Tools](README.md) · [Method](method.md) · [Settings](data/configs.json)

## Long context with and without stock DFlash2

At 64,768 input tokens, standalone llama.cpp decoded at **35.51 tok/s** without a drafter and **26.23 tok/s** with stock DFlash2. On the same input IDs, MLX-LM reached **48.97** and TASOR with DFlash2 reached **79.20 tok/s** in an earlier experiment.

![Speed after the first token for four configurations at 512, 4,352, 32,000 and 64,768 input tokens. The table below includes the exact values.](figures/context-four.png)

| Input tokens | MLX-LM | llama.cpp | llama.cpp + stock DFlash2 | TASOR + DFlash2 |
|---:|---:|---:|---:|---:|
| 512 | 85.76 | 73.56 | 72.16 | 222.29 |
| 4,352 | 76.61 | 71.59 | 56.37 | 184.79 |
| 32,000 | 62.83 | 47.67 | 34.09 | 114.85 |
| 64,768 | 48.97 | 35.51 | 26.23 | 79.20 |

Each cell pools tokens and seconds after the first token for one prose prompt and one coding prompt, four runs each. All four configurations used the same input token IDs and caps. Prose reached 192 generated tokens and code reached 224. Prefix reuse differed, so this chart excludes prompt processing. It does not predict the time to read a new document.

For example, at 64,768 input tokens, stock DFlash2 spent **135.67 seconds** processing the first uncached prose request in the warm-up. The next request repeated that prompt, reused 64,764 tokens and spent **35 ms** on the prompt. These are two individual server timings. They measure different amounts of work.

**Two separate experiments on the same M4.** The MLX-LM and TASOR columns come from the original alternating runs on MLX 4-bit. The two middle columns are 64 additional runs on GGUF QAD-Q4_0 with the same unmodified llama.cpp server, in separate blocks with the order reversed at alternating lengths. Both speculative configurations used DFlash2 Q4_0. Only the middle pair isolates the effect of turning on stock DFlash2. The configurations were never timed as a single interleaved four-way experiment.

### Did the GGUF answers change?

| Input tokens | Draft tokens accepted | Acceptance | Exact matches vs plain llama.cpp |
|---|---:|---:|---:|
| 512 | 1,072 / 8,500 | 12.6% | 8/8 |
| 4,352 | 1,064 / 8,356 | 12.7% | 8/8 |
| 32,000 | 1,100 / 8,000 | 13.8% | 8/8 |
| 64,768 | 1,152 / 7,168 | 16.1% | 8/8 |

The two GGUF modes matched on **32/32** output sequences. The MLX pair matched on **32/32**. Comparing stock DFlash2 with TASOR across weight formats gave **0/32** exact matches. These counts include repetitions of eight distinct inputs. No writing or code quality score was assigned.

At 32,000 input tokens, stock DFlash2 proposed 8,000 tokens across eight requests. LFM3 accepted 1,100. Running the drafter reduced decode from 47.67 to 34.09 tok/s on these prompts. Contrast this with [structured function calls](../comparison/), where the same GGUF target accepted 84% of proposals.

[Standalone server runner](../comparison/context_run.py) · [Configuration and commands](../comparison/method.md#separate-long-context-controls) · [All GGUF records](../comparison/context-gguf.jsonl) · [Per-task results](../comparison/context-results.json) · [Offline check](../comparison/context_check.py)

<details>
<summary>Prose and code separately, in tokens per second</summary>

| Input tokens | Task | MLX-LM | llama.cpp | Stock DFlash2 | TASOR |
|---:|---|---:|---:|---:|---:|
| 512 | Prose | 86.07 | 73.08 | 59.04 | 173.24 |
| 512 | Code | 85.50 | 73.97 | 89.11 | 293.46 |
| 4,352 | Prose | 76.55 | 71.04 | 55.48 | 158.67 |
| 4,352 | Code | 76.66 | 72.07 | 57.16 | 215.11 |
| 32,000 | Prose | 62.86 | 48.51 | 32.27 | 105.66 |
| 32,000 | Code | 62.81 | 46.98 | 35.83 | 124.10 |
| 64,768 | Prose | 48.87 | 34.80 | 21.27 | 78.14 |
| 64,768 | Code | 49.06 | 36.14 | 32.79 | 80.12 |

At 64,768 tokens, the four rounds combining prose and code ranged from 32.85 to 39.39 tok/s without drafting and from 24.85 to 27.06 tok/s with stock DFlash2. The host was in normal desktop use. Memory pressure rose during both 64,768-token warm-ups. We sampled macOS pressure level 2 during each, compared with level 1 before the experiment. We lack continuous load and temperature readings. These are measurements of one machine on two tasks.

</details>

## Original alternating MLX comparison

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

The original accepted context collection covers 896 generations, 105 distinct tokenized inputs and 119,860 output IDs including repeats. The [audit](audit.py) checks each recorded sequence, including EOS when present, against its own reference. The original alternating runs and the internal optimization experiments above are subsets. The 64 additional GGUF measurements and their eight warm-ups are stored separately.

An earlier attempt to split the first input block changed **six of nine** outputs. Its [rejected rows](data/rejected.jsonl) are kept separately. A matched token sequence certifies agreement only up to the recorded endpoint.
