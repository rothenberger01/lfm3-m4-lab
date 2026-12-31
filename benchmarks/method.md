# Recomputing the measurements

[Overview](../README.md) · [Function calls](README.md) · [Long context](context.md) · [Results in JSON](results.json)

One base Apple M4 Mac mini, 16 GB unified memory. One stream. Target LFM3-1.7B MLX 4-bit, greedy token selection. DFlash2 Q4_0 proposes candidates on the speculative path. The target validates proposed tokens, including continuations built from schema fields. [Hardware, software versions, model revisions and SHA-256 hashes](data/hardware.json) · [Selected runtime settings](data/configs.json)

## Offline audit

From the repository root on Python 3.9 or newer, run

~~~sh
python3 benchmarks/trace.py
python3 benchmarks/audit.py --json
python3 verify.py
python3 -B -m unittest discover -s tests
(cd agents && python3 -B -m unittest discover -s tests)
~~~

The audit checks the [manifest](checksums.json), tokenized input hashes, output IDs, end markers, block counts, durations, paired order and coverage. It grades the 16 development and 44 new call transcripts against their expected arguments. It compares derived results to [results.json](results.json). For negative controls see the [tests](../tests/test_benchmarks.py). Checksums help detect changed files. The logs and timing provenance come from the same lab.

The decoded question and answer text is included alongside the token IDs for 159 short inputs. The standard-library check trusts this recorded decoding. To re-decode it, supply a local copy of the matching [tokenizer](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit/tree/356383899812cb71b07f5a0620e0835d316aa3f4) with the Python package `tokenizers` available. We used 0.23.3.

~~~sh
python3 benchmarks/audit.py --tokenizer /path/to/tokenizer.json
~~~

## Metrics

- **Pooled decode** uses `1000 × sum(n − 1) / sum(total_ms − ttft_ms)`. Each run contributes all tokens after its first and their elapsed time. A final EOS counts when present. We compare capped sequences only through the observed endpoint.
- **Mean request time** averages `total_ms` across the chosen rows. Timing starts with tokenized input and loaded models, and ends at the last generated token. It includes remaining input processing and the first token. Process startup, tokenization and any external function execution are excluded.
- **Input-inclusive rate** uses `1000 × sum(n) / sum(total_ms)`. A warm prefix reduces the input work. We label prefix reuse separately.
- **Verification passes** count the recorded steps after the first token. `accepted` holds the number of output IDs each step added. In short runs, `path` holds the corresponding block widths.
- **Correctness** has separate tests for reference agreement, matching a requested call sequence, and actual changes in a simulated environment. The [agent study](../agents/) uses a separate harness.

## Evidence index

| Directory or file | Scope |
|---|---|
| [short/dev](data/short/dev/) | 16 selected Russian prompts, 3 modes × 4 runs each. The expected-call file covers the parent collection. Only the 16 indexed prompts contribute. |
| [short/new](data/short/new/) | 44 new synthetic prompts, 3 modes × 2 runs. The locked plan includes the source hashes of the proposal code. |
| [short/final](data/short/final/) | 99 mixed inputs, 3 modes × 4 runs. The 66 new ones come from the blind and heldcalls sets. |
| [inputs.jsonl](data/inputs.jsonl) and [mlx.jsonl](data/mlx.jsonl) | Long-context inputs and sequential references. Multiple case keys can refer to the same input IDs. |
| [engine.jsonl](data/engine.jsonl) | All 896 accepted context rows. Filter by `batch`, then join on `key`. The 40 [paired MLX runs](data/alternating-mlx.jsonl) additionally match `rep`. |
| [implementation](implementation/) | Source excerpts for the timing harness, schema matching, draft history and Metal kernel generation. The runnable versions live in [engine](../engine/). |
| [proofs](proofs/) | Six Lean source files with archived verification logs. They cover individual integer properties. For example, [Slots](proofs/Slots.lean) needs distinct values for a unique assignment. |

To check a proof with Lean 4.22.0, run `lean -j1 --trust=0 -DwarningAsError=true benchmarks/proofs/Slots.lean`. The Python audit only checks archived proof files and logs. The more extensive [integer rounding study](../rounding/) has separate build instructions.

## Scope

These experiments use one computer and hand-designed synthetic tasks. We kept the 16 development inputs separate from the 44 new ones. Repeat runs share prompts. Timings from the mixed set, tool-call tests and long-context experiments should stay separate.

The [separate four-mode test](../comparison/) feeds identical token IDs to MLX-LM, llama.cpp with and without DFlash2, and TASOR. Weight files match within each pair. MLX 4-bit and GGUF QAD-Q4_0 differ. The [engine guide](../engine/) shows how to build TASOR and collect fresh data with all four modes. All recorded results can be checked offline.
