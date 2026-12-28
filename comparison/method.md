# How the four modes were run

[Results](README.md) · [Inputs](prompts.json) · [Schedule](plan.json) · [Software and weights](platform.json) · [Runner](run.py)

## What changed

| Mode | Target | Candidate generator |
|---|---|---|
| MLX-LM | [MLX 4-bit](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | Greedy, one token at a time |
| llama.cpp | [GGUF QAD-Q4_0](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | Greedy, one token at a time |
| llama.cpp + DFlash2 | Same GGUF | Stock `draft-dflash2`, up to 15 draft tokens |
| TASOR | Same MLX 4-bit | Custom Metal verification, DFlash2, and proposals built from repeated fields when possible |

The two speculative modes load the same [DFlash2 Q4_0 file](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF). The target files differ across MLX and GGUF. Within the GGUF pair, the only change to the server command is enabling the draft model and setting the draft flags. The MLX pair measures all TASOR changes together. The cross-format comparison measures the two complete setups.

We invoked the unmodified llama.cpp server distributed with the LM Studio 2.90.0 **backend** (server 1.2.0-dev, 63cce87), directly over a private Unix socket. See the [server mode in Liquid AI's instructions](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF#how-to-run-llamacpp). We selected Q4_0 for the drafter in both modes. The version number identifies the backend package. These measurements exclude the desktop app, its chat template and its streaming interface.

TASOR reads the same token IDs. For function prompts it also receives the structured schema already present in the prompt. The [parser](../benchmarks/implementation/slot_match24.py) looks for recurring identifiers. The [verification path](../benchmarks/implementation/periodic24.py) uses confirmed tokens to assign fields and can propose longer spans. LFM3 decides which tokens to keep. No function is executed.

## Protocol

- One Mac mini M4, 16 GB, one stream. No concurrent benchmark arms. No isolated host or continuous temperature log. A spot check during round three showed no thermal or performance warning and load averages of 2.90, 3.57 and 3.69. We did not measure per-mode peak memory in this series.
- Four existing prose tasks, four code tasks, four tasks with varied call structures, and two familiar dispatch tasks. The latter two stay separate. These prompts were reused. The [44-prompt experiment](../benchmarks/#what-transferred) measures generalization separately.
- We fixed prompts, token IDs, caps and order before collecting the timed runs. Both tokenizers must reproduce the inputs. All modes receive IDs directly. No sampling, reused prompt cache or stop strings. The stop token is 124900. The caps are 128 generated tokens for text and code, 320 for calls. EOS counts when generated.
- One untimed pilot on two prompts per mode. Each of four measured rounds starts a fresh process per mode, loads the weights, runs a 24-token warm-up and measures all 14 prompts. Each mode occupies each position once. Interleaved task groups, reversed on odd rounds and rotated by seven in the last two rounds. The protocol includes the first measured use of the longer shapes. All 224 timed runs are retained.
- **Decode rate** equals the sum of output counts minus one per request, divided by total time after the first token. This pools tokens and seconds. **Full time** is the mean from pre-tokenized input through the final ID, including prompt processing. **First token** is the median. MLX-LM uses the first yielded token and synchronizes at the end. TASOR reports engine timers. In llama.cpp we use `prompt_ms` as a first-token proxy and `predicted_ms` for the remaining work. The server boundary differs slightly from the Python timers. Independent caller wall times include the local transport and return of the token list. Neither clock includes loading the model.
- Tool-call scoring checks the entire ordered sequence, parameters, absence of extra prose and EOS. The verifier uses the [four varied](../benchmarks/data/short/new/expected.json) and [two familiar](../benchmarks/data/short/dev/all-expected.json) answers. Equality means identical generated token IDs including the stop token when present. Prose and code were measured for speed and identity only.

## Check the evidence offline

From the repository root, Python 3.9+ suffices for the first command.

~~~sh
python3 comparison/analyze.py
# Optional, with tokenizers installed and the recorded tokenizer available
python3 comparison/analyze.py --tokenizer "$TARGET/tokenizer.json"
~~~

The first command checks the archived hashes, schedule, timing boundaries, ID sequences, draft counters, call transcripts and derived metrics. The second also retokenizes all inputs and independently decodes every distinct output. [Recorded requests](m4.jsonl) · [Decoded outputs keyed by SHA-256 of the Python ID list](outputs.json) · [Tables](results.json)

## Collect fresh public baselines

Use Apple Silicon and the versions and model revisions in [platform.json](platform.json). MLX-LM was loaded from the revision recorded by the lab, with MLX 0.33.0 and Python 3.12.12. Use the LFM3-compatible distribution of MLX-LM. The server executable needs its matching dynamic libraries. Set the paths below to local files.

~~~sh
export TARGET="/path/to/LFM3-1.7B-MLX-4bit"
export LLAMA_SERVER="/path/to/llama-server"
export GG_MODEL="/path/to/LFM3-1.7B-QAD-Q4_0.gguf"
export DFLASH="/path/to/LFM3-1.7B-DFlash2-Q4_0.gguf"
python3 comparison/run.py pilot.jsonl --smoke
python3 comparison/run.py baselines.jsonl
python3 comparison/report.py baselines.jsonl
~~~

The default command runs the three public modes, filtered from the same schedule. Select `--modes gguf dflash` for the same-checkpoint DFlash2 comparison alone or `--modes mlx` for MLX-LM. Each output path must be new. The optional `tasor` mode needs the private research runtime and prebuilt model metadata. This release includes its measured outputs and selected source files. It cannot rebuild the full engine. No model weights are bundled.
