# LFM3 on a Mac mini M4

[По-русски](README.ru.md) · [Timing data](speed/) · [Selected engine code](speed/implementation/) · [Lean proofs](rounding/) · [Agent evaluations](agents/)

**517.1 tokens/s peak, 499.1 pooled, 172.6 including input processing.** Three measurements of the same short function call from a local, 4-bit LFM3-1.7B. On a Russian writing prompt, decode ran at **185.1 tokens/s**.

I wanted to know why the rates differed so much, whether the faster path preserved the target model’s output, and what happens when the generated call is actually used.

![All 18 measurements for one room-reservation call on a Mac mini M4. The fastest was 517.1 tokens per second after the first token.](assets/speed.png)

## Why one request reached 500

The user supplied a room name, date, start time and duration. The runtime used the tool schema, literals in the request and a DFlash2 draft model to propose continuations. The target model checked a tree of candidates in one pass. The benchmark timed generation of the function call. It never booked the room.

| Same machine, different prompts | Reservation call | Article about a recording studio |
|---|---:|---:|
| Input IDs | 181 | 77 |
| Output IDs | 49, including EOS | 384, capped |
| IDs after the first ÷ target passes | 48 ÷ 6 | 383 ÷ 131 |
| IDs per pass | **8.00** | **2.92** |
| Mean time per pass | 16.03 ms | 15.80 ms |
| Decode, pooled over 18 observations each | **499.1 tok/s** | **185.1 tok/s** |
| Mean time to first token | 187.7 ms | 109.0 ms |
| Rate including input processing | 172.6 tok/s | 176.3 tok/s |

Each pass cost about 16 ms. The tool call filled all eight output positions on every pass. The writing prompt yielded fewer than three tokens per pass on average. Input processing consumed two thirds of the time for the short call.

The peak covers **48 output IDs in 92.83 ms**. It is one observation across multiple configurations. All 180 observations on ten prompts together yielded **279.1 tok/s** after the first token. [See every workload and the extraction method.](speed/)

## Check the numbers locally

Download the repository, then run one command from the root with Python 3.9+.

~~~sh
python3 verify.py
~~~

The audit requires no network, model weights, GPU, or third-party Python packages. It reads frozen evidence. It does not benchmark your hardware.

| Question | Evidence |
|---|---|
| Did the IDs match MLX? | [32 prompt pairs](speed/#separate-quick-check), 9,730 equal output token IDs. 23 answers hit a length cap. |
| How did the engine propose and verify output? | [Request hints](speed/implementation/lookup.py#L84), [ranking](speed/implementation/tree_loss.py), [Metal guard](speed/implementation/triple_x.metal#L33-L41) and [fallback](speed/implementation/triple8.metal). |
| Can a rounding step be skipped? | [Two mathematical studies](rounding/) with Lean source and finite checks. They concern integer rounding. They do not prove the engine correct or establish scientific priority. |
| Did the agent really act? | [2,640 recorded attempts](agents/). In a simulated store, two variants scored 0/8 while saving zero and eight reservations respectively. |

## Scope and credit

This is an independent, AI-assisted TASOR Lab project on one Mac mini M4 with 16 GB of unified memory. I set the questions and evaluation goals. Codex implemented and ran the experiments, developed the proof code and helped with analysis and documentation.

Liquid AI released [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) and [DFlash2](https://www.liquid.ai/blog/lfm3-dflash2). The system under test is a local implementation on top of that work. The repository includes measurement records, auditing scripts, selected implementation files and proof sources. It omits weights, the complete inference runtime and local build products. No affiliation with or endorsement by Liquid AI.
