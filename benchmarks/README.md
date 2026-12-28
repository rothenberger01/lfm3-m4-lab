# Five truck lookups in two passes

[Overview](../README.md) · [Long context](context.md) · [Method and data](method.md) · [Computed tables](results.json)

The request names five trucks and five depots. The first two pairs are `C76 → ZS89` and `C80 → WU35`. The schema requires a `truck_eta` call with fields `truck` and `depot`. Names, values and delimiters make up most of the answer.

A local DFlash2 path proposes continuations in blocks of eight positions. On eligible requests the second path builds a longer candidate from the input and the schema. The target model still decides which tokens to accept. When a prediction fails, the implementation keeps the verified prefix and resumes generation. [Proposal code](implementation/slot_match24.py) · [Switching logic](implementation/periodic24.py) · [Timing harness](implementation/longtools.py)

## Trace one response

~~~sh
python3 benchmarks/trace.py
python3 benchmarks/trace.py --input 64768
~~~

At 174 input tokens, MLX and both paths emitted the same 153 IDs including the end marker. These are the numbers of accepted tokens per pass **after token one**. Both repetitions had the same pattern.

~~~text
Block 8    8 8 5 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 3   = 152
Schema    80 72                                       = 152
~~~

A wider pass takes longer. The change from 20 passes to two increased decode by 61% and cut mean request time by 23%. We varied the length of the synthetic archive ahead of this same question. Two runs per mode and length, with the same reused prefix within each pair.

| Input tokens | Block 8, tok/s | Schema, tok/s | Passes per answer | Mean request, ms |
|---:|---:|---:|---:|---:|
| 174 | 508.95 | 819.83 | 20 → 2 | 485 → 372 |
| 512 | 485.50 | 790.88 | 20 → 2 | 799 → 682 |
| 4,352 | 441.95 | 660.49 | 20 → 2 | 443 → 329 |
| 8,448 | 407.65 | 583.50 | 20 → 2 | 481 → 371 |
| 16,640 | 344.32 | 475.77 | 20 → 2 | 576 → 454 |
| 32,000 | 258.22 | 340.23 | 20 → 2 | 764 → 625 |
| 64,768 | 167.90 | 206.42 | 21 → 2 | 1,174 → 1,016 |

From 4,352 tokens up, both paths reuse a processed prefix. Request times across this boundary have different starting conditions. These are seven lengths of **one familiar task**. The run group is `longtools/calls1` in [engine.jsonl](data/engine.jsonl), with [call scores](data/calls.json). Input `eta_174` matches `ru_09` below. The timed runs are separate.

## What transferred

In the development set all 16 Russian requests used the same schema. A candidate could follow the order in which the values appeared. In the [44 new prompts](data/short/new/transcripts.json) we changed the values, schemas, languages and field order. We also asked for just a subset of calls or no calls at all. The [input hashes, code hashes and expected-output digest](data/short/new/locked.json) were fixed before reference generation.

The `direct` strategy assumes the first column always belongs to the first field. With `bind`, we consider the possible orders and wait for confirmed output to distinguish them. For example, the user supplied depot OZ52 before order S63. The model began with the order. This identified which values to put first in the remaining calls. See `slots_reversed_08`.

![The existing engine ran at 322.63 tok/s. Input order yielded 337.66, confirmed order 352.27. Mean request time fell from 1,300 to 1,214 ms.](figures/new-calls.png)

| New prompts | Count | Existing v24 | Input order | Confirmed order |
|---|---:|---:|---:|---:|
| Familiar schema, new values | 16 | 443.76 | 615.89 | 573.49 |
| New two-field schemas | 8 | 314.81 | 363.68 | 359.30 |
| Reversed fields | 8 | 327.30 | 309.83 | 358.80 |
| Three fields | 6 | 319.88 | 314.65 | 340.33 |
| Restrictions | 6 | 263.51 | 261.55 | 261.32 |
| **Pooled decode, tok/s** | **44** | **322.63** | **337.66** | **352.27** |

Two runs per prompt and mode, reversing the order on the second run. An interrupted 247-row attempt was discarded in full before restarting. All 264 runs of the completed series are included, even the four prompts that reached the output cap. The `bind` path needed 4,036 verification passes versus 5,246 for v24. This produced a **9.19%** decode gain. The gain disappeared on the six restricted tasks.

### How many calls were right?

The output matched the sequential greedy MLX reference in all 264 runs, covering 92,220 token IDs with repeats. We separately compared the decoded response to the [requested actions](data/short/new/expected.json), once per distinct prompt.

- 19 of 41 requests for calls produced only the expected call blocks, in order.
- 17 more produced the correct blocks after introductory text.
- Five failed even with introductory text allowed. The case IDs are `slots_same_order_03`, `slots_same_order_07`, `slots_reversed_09`, `slots_reversed_15` and `slots_triples_05`.
- Three requests forbade calls. All three outputs ended without a call. This check says nothing about the accuracy of the surrounding prose.

That gives **39/44** under the permissive rule. No function ran. See [how we checked real state changes in a simulated store](../agents/).

## Where 887.50 tok/s came from

On the [16 development prompts](data/short/dev/transcripts.json), direct proposals yielded 779.26 tok/s pooled versus 555.75 for v24. Fifteen prompts exceeded 800 tok/s when pooled individually across four repetitions. These examples informed the method.

One prompt, `ru_03`, yielded **887.50, 844.23, 826.76 and 839.51 tok/s** after the first token. Pooling by decode time gives **848.90 tok/s**. Including input processing gives **420.71 tok/s**. The fastest observation covers just 152 timed tokens in about 171 ms. This prompt differs from the one in the trace above.

## Mixed prompts

This separate study tested optimizations to 72 projections across 24 layers and a plan for wider blocks. The early `quick` path already contains our own DFlash2 optimizations. The `prior` path can switch among 4, 8, 12 and 16 positions. The `v24` path can use blocks up to 80 positions when the input supports a long proposal.

| Inputs | Sequential MLX¹ | Our block 8 | Prior hybrid | v24 | v24 faster than block 8 |
|---|---:|---:|---:|---:|---:|
| Writing (12) | 91.01 | 196.21 | 196.01 | 202.72 | 12/12 |
| Code (10) | 89.90 | 238.28 | 237.63 | 246.03 | 10/10 |
| New mixed set (66) | 90.06 | 318.25 | 313.07 | 334.86 | 63/66 |
| All prompts (99) | 90.36 | 331.96 | 330.21 | 355.28 | 96/99 |

¹ MLX timings come from [one separate reference run per input](data/short/final/reference-times.json). The three local variants ran four times each in varying order. The writing and code rows are subsets of the 66. Another 33 familiar prompts form the rest of the 99. The rows overlap.

On the 66 new prompts, v24 gained 5.22% in decode over block 8. Mean request time fell from 1,312 to 1,260 ms. Across the full 99, all 108,896 IDs from the 396 v24 runs matched MLX. There were 37 capped reference outputs. An instructive failure is [`held_verify`](data/short/final/transcripts.json). The user wrote “Don't call a tool yet.” Both versions began with a tool call. One v24 run hit 849.33 tok/s on that wrong answer.
