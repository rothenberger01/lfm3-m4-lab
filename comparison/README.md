# MLX-LM, stock DFlash2 and TASOR on a Mac mini M4

[Results in JSON](results.json) · [Protocol and fresh runs](method.md) · [Prompts](prompts.json) · [All 224 requests](m4.jsonl) · [Outputs](outputs.json) · [Back to the overview](../README.md)

For the separate writing and coding comparison from 512 to 64,768 input tokens, see [long context with and without stock DFlash2](../benchmarks/context.md).

**On four function-calling prompts, all four setups generated exactly the same 2,420 token IDs per setup across four rounds.** Each request asked for four to eight calls. Sequential MLX-LM averaged 1,945 ms to finish. Stock llama.cpp with DFlash2 took 663 ms. TASOR took 399 ms. Each generated call matched its expected arguments and order. We timed the model writing the calls. The functions never ran.

## One change you can isolate

Turning on stock DFlash2 in llama.cpp **slowed down prose and sped up tool calls**. The main model accepted 8% of the draft tokens on prose and 84% on varied calls. Both rows used exactly the same target file and server.

| Task | Draft tokens accepted | Without draft, tok/s | With DFlash2, tok/s | Requests with lower total time |
|---|---:|---:|---:|---:|
| Prose | 1,076 / 13,428 (8.0%) | 74.1 | 55.0 | 1/16 |
| Code | 1,496 / 7,488 (20.0%) | 72.7 | 98.2 | 14/16 |
| Varied calls | 2,228 / 2,640 (84.4%) | 73.3 | 333.4 | 16/16 |
| Familiar calls | 1,128 / 1,320 (85.5%) | 72.9 | 340.5 | 8/8 |

TASOR also uses DFlash2. When the task contains repeated identifiers, TASOR can draft several calls directly from the input and the function schema, then use LFM3 to verify them. [Follow one example step by step.](../benchmarks/)

## Decode after the first token

Rates pool tokens and elapsed time after the first token. Each group has four prompts except the last group, which has two familiar dispatch prompts. Four repeats per prompt per mode. All 14 prompts are synthetic and reused.

| Task | MLX-LM | llama.cpp | llama.cpp + DFlash2 | TASOR |
|---|---:|---:|---:|---:|
| Prose | 85.8 | 74.1 | 55.0 | 176.6 |
| Code | 85.5 | 72.7 | 98.2 | 233.0 |
| Varied calls | 85.8 | 73.3 | 333.4 | 719.3 |
| Familiar calls | 85.7 | 72.9 | 340.5 | 743.5 |

The two MLX runs use Liquid AI MLX 4-bit. The two llama.cpp runs use Liquid AI GGUF QAD-Q4_0. Both speculative runs load the same DFlash2 Q4_0 file. “Stock DFlash2” means the unmodified llama.cpp implementation in LM Studio's 2.90.0 backend, with a draft cap of 15. No UI or conversation history is involved. The ratio between TASOR and this implementation describes these configurations, including their different target weights.

## Time to the full output

![Function-calling times from a warm model with fresh prompts. MLX-LM 1,945 ms, llama.cpp 2,246 ms, stock DFlash2 663 ms, TASOR 399 ms.](../benchmarks/figures/latency.png)

Mean milliseconds per request from tokenized input, with loaded models and no prefix reuse. The four varied call prompts took **40% less time** on TASOR than on stock DFlash2, against a **2.16×** difference in decode rate. On average the first token alone took 190 ms of the 399 ms on TASOR.

| Task | MLX-LM | llama.cpp | llama.cpp + DFlash2 | TASOR |
|---|---:|---:|---:|---:|
| Prose | 1,557 | 1,791 | 2,392 | 791 |
| Code | 1,570 | 1,825 | 1,376 | 623 |
| Varied calls | 1,945 | 2,246 | 663 | 399 |
| Familiar calls | 1,977 | 2,293 | 667 | 403 |

| Median first token, ms | MLX-LM | llama.cpp | llama.cpp + DFlash2 | TASOR |
|---|---:|---:|---:|---:|
| Prose | 81.9 | 82.4 | 90.0 | 78.1 |
| Code | 85.1 | 84.3 | 88.6 | 78.1 |
| Varied calls | 200.3 | 202.9 | 218.5 | 193.5 |
| Familiar calls | 203.9 | 206.3 | 221.1 | 198.7 |

The llama.cpp first-token column uses the server's prompt timer. The [raw rows](m4.jsonl) also record caller-side elapsed time. [Measurement boundaries](method.md#protocol)

## Did speculation change the answer?

| Paired comparison | Exact token matches | What stays constant |
|---|---:|---|
| MLX-LM and TASOR | 56/56 | MLX target, 7,740 generated IDs per mode |
| llama.cpp with DFlash2 off and on | 56/56 | GGUF target, 7,740 generated IDs per mode |
| TASOR and llama.cpp with DFlash2 | 24/56 | All six call prompts agreed. The other eight prompts differed. |

The 56 pairs cover 14 distinct prompts. Each mode gave the same answer on all four repetitions of each prompt. All six call prompts passed a strict full-response check, including the end token. The prose and code prompts ran to a 128-token cap. We did not grade writing quality or run generated code. The cross-format rates for these tasks describe different continuations of equal length.

These call prompts are favorable to structured drafting. On a [separate set of 44 previously unseen prompts](../benchmarks/#what-transferred), TASOR's selected mode achieved 352.27 tok/s and passed the more permissive call check on 39 prompts. This comparison reused four prompts from that set after the experiment was complete. Its results are descriptive. Do not infer a general call success rate from the six examples.

## Results by prompt

Pooled decode, tokens/s. The [round-level data](results.json) retain the variation across runs. On the four varied call tasks, TASOR ranged from 693.6 to 733.0 tok/s by round, and stock DFlash2 ranged from 321.6 to 355.7.

| Prompt | MLX-LM | llama.cpp | llama.cpp + DFlash2 | TASOR |
|---|---:|---:|---:|---:|
| `flute` | 86.0 | 74.1 | 69.6 | 191.7 |
| `map` | 84.9 | 73.1 | 45.4 | 176.7 |
| `rain` | 86.7 | 74.1 | 58.2 | 181.9 |
| `valley` | 85.7 | 75.0 | 52.1 | 159.4 |
| `pack` | 85.6 | 72.3 | 89.1 | 240.8 |
| `trees` | 85.4 | 73.5 | 73.1 | 244.0 |
| `css` | 85.6 | 72.3 | 163.4 | 228.0 |
| `query` | 85.3 | 72.8 | 103.0 | 220.8 |
| `slots_new_ru_00` | 85.5 | 72.9 | 342.4 | 724.1 |
| `slots_same_order_00` | 85.6 | 72.7 | 319.3 | 715.8 |
| `slots_reversed_08` | 86.2 | 73.7 | 349.0 | 761.5 |
| `slots_triples_00` | 85.7 | 73.8 | 314.0 | 662.6 |
| `ru_03` | 85.7 | 72.6 | 338.0 | 746.1 |
| `ru_09` | 85.7 | 73.1 | 342.9 | 740.9 |

## Check the numbers

Run `python3 comparison/analyze.py` from the repository root. The [run guide](method.md#collect-fresh-public-baselines) explains how to collect new MLX-LM and llama.cpp data. The [TASOR source and build instructions](../engine/) include a launcher for this same protocol. For the recorded configuration, see [draft calibration](../engine/#rebuild-the-draft-calibration).
