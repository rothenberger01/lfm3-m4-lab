# TASOR for LFM3-1.7B

TASOR is a single-stream greedy decoder for the 4-bit MLX checkpoint of LFM3-1.7B. It uses DFlash2 to propose tokens. For some structured requests it also builds longer proposals from the function schema, identifiers in the current prompt and tokens the target has already accepted. The target checks the proposed continuation before the decoder commits it.

[Run a request](#run-a-request) · [Compare with MLX-LM](#compare-with-mlx-lm) · [Rebuild the draft calibration](#rebuild-the-draft-calibration) · [Code map](#code-map)

## Build on Apple Silicon

Run these commands from the **repository root**. The reference machine was a base M4 Mac mini with 16 GB unified memory, macOS 27.0.1 and Python 3.12.12. You need the Xcode command line tools, native arm64 Python 3.12 and [uv](https://github.com/astral-sh/uv) on PATH. The long-context graph checks for a base M4 and MLX 0.33.0. Other chips and OS versions need separate validation.

~~~sh
sh engine/tasor setup
sh engine/tasor fetch
sh engine/tasor check
sh engine/tasor cache
~~~

1. `setup` creates a private Python environment, installs the [package versions](fast/requirements.lock), verifies the pinned MLX-LM archive and builds five local libraries from C++ and Objective-C++. Metal shaders compile at runtime. Use `sh engine/tasor build` to rebuild just the native libraries offline.
2. `fetch` downloads about 1.23 GB of model files and vocabulary data. It checks sizes and SHA-256 digests and refuses to overwrite a different file. Review the upstream terms before downloading.
3. `check` verifies the local assets. The standard check requires the pinned template. The original machine had a second version of `chat_template.jinja`. Only if reusing that installation, `check --allow-tested-template` also accepts its [specific digest](fast/scripts/models.py). Input IDs in the benchmark are frozen. Custom prompts and teacher examples use explicit chat framing.
4. `cache` generates the Cyrillic token mask and checks metadata for 97 packed projections. It validates the cache against the actual packed weights. The original `weights-aux.bin` contained 3,257,112 bytes with SHA-256 `c718587020fa9a3af7b8e1ee058c9a05328e93f82d6cafa7bf3e83bd74b40e48`. It contains row norms and bitsets. It holds no prompts or answers.

The default data directory is `engine/.tasor`. Set `TASOR_HOME` to an absolute directory before setup to move the runtime, downloaded assets and cache. Use a macOS filesystem with working symbolic links for the Python environment. For an external model drive, you can keep the environment on APFS and point the following variables at existing files instead of running `fetch`. The two setup commands that access the network are `setup` and `fetch`. Generation uses local assets.

| Variable | Asset and pinned revision |
|---|---|
| `TARGET` | Directory for [LiquidAI/LFM3-1.7B-MLX-4bit at 35638389](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit/tree/356383899812cb71b07f5a0620e0835d316aa3f4), including the tokenizer |
| `DFLASH` | [LFM3-1.7B-DFlash2-Q4_0.gguf at d061c25f](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/tree/d061c25fbbc1c516a1e0ff077e0195bf860d2277) |
| `FREQ` | [token_freq_mix.npy at 18ba8fc8](https://github.com/Liquid4All/lfm3-metal/blob/18ba8fc8eec73050854254702af37084de235d28/token_freq_mix.npy) |

The [model lock](fast/models.lock.json) includes whole-file digests and optional experimental assets. The normal fetch selects only `target`, `draft` and `vocab`. The build uses [MLX 0.33.0](https://github.com/ml-explore/mlx/tree/e3bfb83227c593f289824ee011d1e13e1f44ceb7) and [MLX-LM at bd0c171d](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5).

## Run a request

~~~sh
sh engine/tasor ask "Explain why the sky turns red at sunset." --limit 128 --verify
sh engine/tasor ask --example slots_new_ru_00 --verify --json
sh engine/tasor ask --example ru_09 --rule direct --verify --json
~~~

`--verify` runs an independent greedy MLX-LM process on the same token IDs before starting TASOR. It compares every output ID, including EOS when present. A difference or conservative fallback returns a nonzero exit status. The JSON retains both sequences and timings, including the first differing index if one exists. Model loading, compilation and the separate reference run are outside the request timer. Matching greedy IDs on a test says nothing about whether the answer itself is correct.

The first tool example uses the same `bind` policy as the [four-mode comparison](../comparison/). The second requests the `direct` policy from the separate [two-pass experiment](../benchmarks/). The decoder can take more passes when a proposal fails. `path` lists verifier widths, which can exceed the number of accepted tokens.

To give the model a new schema, create a local file and pass it with `--tools`.

~~~sh
cat > tools.json <<'JSON'
[
  {
    "type": "function",
    "function": {
      "name": "parcel_status",
      "description": "Look up one parcel at one depot.",
      "parameters": {
        "type": "object",
        "properties": {
          "parcel": {"type": "string"},
          "depot": {"type": "string"}
        },
        "required": ["parcel", "depot"]
      }
    }
  }
]
JSON
sh engine/tasor ask "Check parcel K31 at depot A6, parcel B74 at depot C3 and parcel P18 at depot D9." \
  --tools tools.json --limit 256 --verify
~~~

The CLI **only generates text**. It never executes a tool or queries a service. The default short graph accepts up to 4,095 tokens including chat framing and the requested output budget. `--limit` counts generated IDs, including EOS, and defaults to 128 on custom prompts. The [sample cases](../comparison/prompts.json) have their own fixed limits.

For a document, supply the prompt through standard input. The following command reads a file you provide.

~~~sh
sh engine/tasor ask - --context 32768 --limit 128 --verify < question-and-document.txt
~~~

Long profiles support 8,192, 16,384, 32,768 and 65,536 total positions through this CLI. The proposer retains its first 64 and latest 1,024 positions once its history exceeds 1,088 tokens. The target processes every input token. Its full-attention layers retain the full history and its local layers keep their own architectural window. This setting applies to the long path. Each CLI invocation starts a new stream.

## Compare with MLX-LM

~~~sh
sh engine/tasor compare pilot.jsonl --smoke
python3 engine/verify_pairs.py pilot.jsonl --smoke
sh engine/tasor compare pair.jsonl
python3 engine/verify_pairs.py pair.jsonl
python3 comparison/report.py pair.jsonl
~~~

Choose a new output file for each run. The launcher sets local module paths and invokes the unchanged [comparison/run.py](../comparison/run.py). It selects `mlx tasor` by default. The pilot runs two prompts in each mode. A full pair run uses 14 prompts × 4 rounds × 2 modes. The pair checker rejects missing rows, duplicate rows, changed prompt hashes, conservative fallback and output differences. The report accepts only full runs.

For all four modes, install the separate compatible [llama.cpp server](../comparison/method.md#collect-fresh-public-baselines) and set `LLAMA_SERVER` to the executable. Its dynamic libraries must be available. Either set `GG_MODEL` to the [QAD-Q4_0 file at cd0c74c5](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) or run `sh engine/tasor fetch llama`. Then run

~~~sh
sh engine/tasor compare four.jsonl --modes mlx gguf dflash tasor
python3 engine/verify_pairs.py four.jsonl
python3 comparison/report.py four.jsonl
~~~

The plain GGUF and stock DFlash2 modes use the same GGUF target. The MLX-LM and TASOR modes share the MLX target. The two target formats use different weights. The pair checker compares the MLX pair only.

**Interpretation.** The archived 719.3 tokens/s was a pooled rate after the first token on four structured prompts, each repeated four times. Time through the final ID averaged 399 ms for TASOR on those prompts, including prompt processing. The test measured generation of calls. Tool execution, model loading and chat application overhead are outside those measurements. See the [protocol](../comparison/method.md) for other tasks and timing boundaries. New runs depend on the draft calibration, prompt, hardware and system load.

## Rebuild the draft calibration

The quick start runs with the public DFlash2 Q4_0 draft. The recorded TASOR configuration also applied a learned correction to the **draft only**. No target parameters are trained here. The historical delta file had SHA-256 `d8a144deedab620dd26d56b47fcd8a062f781f20868684523edbb8b51208b593`. Trained files are excluded from Git.

Use a new absolute directory under an existing parent. Allow at least 6 GiB free for a full run. Collection and training can take much longer than inference. Read the plan or exercise all three fit stages on a tiny corpus first.

~~~sh
sh engine/tasor calibrate "$HOME/tasor-fit" --plan
sh engine/tasor calibrate "$HOME/tasor-diagnostic" --smoke
~~~

The diagnostic fit only tests wiring. To collect the full synthetic corpus and fit the three successive corrections, run

~~~sh
sh engine/tasor calibrate "$HOME/tasor-fit"
export TASOR_CALIBRATION="$HOME/tasor-fit/fit/teach128.npz"
sh engine/tasor cache
sh engine/tasor ask --example slots_new_ru_00 --verify --json
sh engine/tasor compare fitted.jsonl
python3 engine/verify_pairs.py fitted.jsonl
python3 comparison/report.py fitted.jsonl
~~~

The [recipe](calibration.json) uses [original bilingual prompts](fast/bench/distill/distill_prompts.py), 128,000 training rows and 4,096 validation rows as collection targets. Each sequence finishes at EOS or 256 output IDs. The first two fits use the first 144 training sequences and 17 validation sequences. The final fit uses 506 and 17. Training logs include corpus hashes. A new fit may differ numerically or have a different file digest. Record the digest printed by `compare` alongside new measurements. Use `unset TASOR_CALIBRATION` to return to the stock draft.

## Code map

| Source | Role |
|---|---|
| [tasor](tasor), [driver.py](driver.py), [reference.py](reference.py) | Environment, request formatting, local entry points and independent MLX-LM reference |
| [fast/src](fast/src/), [native.mm](fast/src/native.mm), [build script](fast/scripts/build_metal.sh) | Native graph, Metal source, buffer management, packing, command submission and native build. `lfm4` is the historical library name. The model is LFM3. |
| [setup_model.py](scripts/tri/setup_model.py), [settings](data/ane/quick/meta.json), [weights24.py](scripts/layers/weights24.py) | Model and draft setup, cache generation and validation |
| [joint24.py](scripts/layers/joint24.py), [selected.json](data/layers/selected.json), [planner24.py](scripts/layers/planner24.py) | Graph selection, frozen M4 timing estimates and the verifier width plan |
| [slot_match24.py](scripts/layers/slot_match24.py), [periodic24.py](scripts/layers/periodic24.py), [carry24.py](scripts/layers/carry24.py) | Parse repeated fields, bind confirmed slots, verify spans and resume after a mismatch |
| [ring.py](scripts/context/ring.py), [draftwindow.py](scripts/context/draftwindow.py), [attention_long.metal](long/attention_long.metal) | Long-context storage and attention |
| [collect.py](fast/bench/distill/collect.py), [train.py](fast/bench/distill/train.py) | Optional synthetic teacher collection and draft fitting |

The [archived excerpts](../benchmarks/implementation/) preserve historical experiments. This directory supplies the source needed to run the comparison engine. The separate LiquidChat application, model weights, compiled binaries, development sweeps and private machine state are outside the source release. See [third-party notices](NOTICE.md).
