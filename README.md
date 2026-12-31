# LFM3 on a 16 GB Mac mini M4

[Build TASOR](engine/) · [Four-mode benchmark](comparison/) · [Tool calls](benchmarks/) · [Long context](benchmarks/context.md) · [Agent evaluations](agents/) · [Lean proofs](rounding/) · [Russian version](README.ru.md)

**TASOR generated the same function calls in 399 ms per request on average, compared with 663 ms for stock DFlash2 and 1,945 ms for MLX-LM.** We gave LFM3-1.7B four prompts about shipments, orders and inventory. Across four rounds, all four setups produced identical output sequences totaling 2,420 token IDs per setup. Every call had the expected arguments.

![Decode in tokens/s on prose, code and calls. MLX-LM 85.8, 85.5, 85.8. Plain llama.cpp 74.1, 72.7, 73.3. With DFlash2 55.0, 98.2, 333.4. TASOR 176.6, 233.0, 719.3.](benchmarks/figures/comparison.png)

**Why did stock DFlash2 slow down prose?** On the same GGUF weights the main model accepted 8% of draft tokens on prose and 84% on tool calls. Drafting cost more than it saved on prose, dropping decode from 74.1 to 55.0 tokens/s. On calls it raised decode from 73.3 to 333.4.

We ran the unmodified llama.cpp server bundled with LM Studio directly. The two MLX modes share a 4-bit target. The two llama.cpp modes share a different GGUF QAD-Q4_0 target. Both speculative modes use DFlash2 Q4_0. TASOR also applies a learned correction to its draft in this benchmark. Within each pair all 56 outputs matched. Across pairs the six function-calling prompts matched and the eight prose and code prompts diverged.

One stream, four prompts per column plus two familiar dispatch prompts reported separately, four rounds, 224 timed runs. These are reused synthetic examples. [All results and tables](comparison/) · [Protocol and baseline runner](comparison/method.md) · [Decoded answers](comparison/outputs.json)

## Run TASOR on your Mac

The [engine source](engine/) includes the native Metal runtime, DFlash2 proposal path, schema matching, target verification, long-context attention and a recipe for fitting the draft. The tested setup is a base M4 with 16 GB of memory, Python 3.12, uv and the Xcode command line tools. From the repository root, run

~~~sh
sh engine/tasor setup
sh engine/tasor fetch
sh engine/tasor check
sh engine/tasor cache
sh engine/tasor ask --example slots_new_ru_00 --verify
sh engine/tasor ask "Explain how a flute makes a sound in two sentences." --verify
~~~

The quick start uses the public DFlash2 Q4_0 weights. The timed TASOR runs above also used a **draft-only calibration**. The [rebuild instructions](engine/#rebuild-the-draft-calibration) describe that step and its limits. No model weights or trained deltas are bundled. Use the [comparison commands](engine/#compare-with-mlx-lm) to measure your own machine.

## What happens with longer inputs?

On the same two prose and code tasks at 64,768 input tokens, standalone llama.cpp reached **35.51 tok/s** with drafting off and **26.23 tok/s** with stock DFlash2. MLX-LM reached **48.97** and TASOR reached **79.20 tok/s**. The GGUF pair and MLX pair were measured separately. The inputs matched across pairs, while the target weights and generated answers differed.

![Long-context decode after the first token on four configurations, using two prompts per length and four runs per prompt.](benchmarks/figures/context-four.png)

[Four lengths, stock DFlash2 acceptance and output checks](benchmarks/context.md) · [Run the two llama.cpp modes](comparison/method.md#separate-long-context-controls)

## Why structured calls are fast

In a separate experiment, we asked LFM3-1.7B to prepare five dispatch calls. The first token was already available. Our engine proposed the rest from the function schema and the five truck–depot pairs in the request. LFM3 accepted 80 tokens, then 72. The original path took 20 passes to produce the same 153 IDs.

![On a 174-token prompt the 8-position path took 20 passes at 508.95 tok/s. Schema proposals took two passes at 819.83 tok/s. Mean request time fell from 485 to 372 ms.](benchmarks/figures/passes.png)

Wider passes cost more. Cutting the pass count by 90% saved **113 ms** per request, averaged over two runs per mode. This timed generation of the calls. No dispatch service was contacted.

## What transferred to new requests?

We fixed 44 new prompts, including swapped field order, extra arguments and instructions to skip calls. Waiting for the first confirmed tokens to reveal the field order improved pooled decode from **322.63 to 352.27 tokens/s** over our existing engine. Mean request time fell from **1,300 to 1,214 ms**.

**All 264 generations matched greedy MLX. Five of the 44 prompts still failed the call check.** Both decoders can make the same mistake. [Read the rules, failures and transcripts.](benchmarks/#what-transferred)

| Separate experiments on the same M4 | Observation | Comparison |
|---|---|---|
| [Text and code](benchmarks/#mixed-prompts) | 202.72 and 246.03 tok/s | 12 writing and 10 coding prompts, four repeats each |
| [129,280 input tokens](benchmarks/context.md#peak-memory) | 5.56 to 3.94 GiB | Peak process memory with two copies of attention history versus one |
| [Synthetic store](agents/reports/reservations.md) | Two guides scored 0/8 | One saved zero reservations, the other saved eight and gave no final replies |
| [Integer rounding](rounding/) | 16,777,216 programs yield 185,408 functions | Six divisions by two with period-four tie rules. Separate proofs in Lean |

Rates measure one stream after the first token. The tasks are synthetic. The [method](benchmarks/method.md) separates development examples, new prompts, sequential MLX and versions of our DFlash2 implementation.

## Replay the evidence

From a downloaded copy, run these commands with Python 3.9 or newer.

~~~sh
python3 benchmarks/trace.py
python3 verify.py
~~~

The first command replays the two paths for the five calls. The second checks the timing records, output IDs, call arguments, rounding counts and agent traces. Both run offline with the Python standard library. For an interactive example, open [agents/replay.html](agents/replay.html) from your downloaded copy.

The [original measurement files](benchmarks/data/), [source snapshots](benchmarks/implementation/) and [earlier experiments](speed/) remain available for audit. Use the [engine launcher](engine/tasor) to run fresh comparisons with the same [measurement script](comparison/run.py).

## Credits

Independent work at TASOR Lab. I set the questions, constraints and evaluation goals. Codex helped implement the experiments, run them, write proof code and prepare the analysis. Liquid AI released [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) and [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF). This project has no affiliation with Liquid AI.
