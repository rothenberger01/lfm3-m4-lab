# Did the agent actually reserve the item?

[Case study](reports/reservations.md) · [Recorded runs](evidence/data/agentbench/) · [Methods](reports/methods.md) · [Russian version](README.ru.md)

A local LFM3-1.7B agent reported **“Reserved: 4 units”** after a shop rejected its only submission. Four was the amount **available**. The number reserved was **zero**.

I compared two sets of instructions on the same eight synthetic reservations. Both scored **0/8** under the original test. The first left all eight reservations empty. The second saved all eight, then ran out of turns before giving the user a final answer.

![On the same eight cases, the short guide saved zero reservations and made six false claims. The revision saved eight with no final replies. One extra turn yielded five joint passes.](assets/reservations.png)

**Try it locally.** Download the repository and open [replay.html](replay.html) in a browser. Step through both runs, switch cases and reveal the extra turn. GitHub displays the HTML source. The downloaded file works offline.

~~~sh
python3 verify.py --case 4
~~~

Python 3.9+ is enough. No model, API key or GPU is needed. The command checks the evidence files, matches all episodes to their plans, recounts the main comparison and reconstructs the reservation page from the recorded actions. The [optional Chrome replay](reports/methods.md#real-browser-replay) checks the original web app.

## What the score missed

Each request asked for more stock than the shop held. The agent had to try the requested amount, recover from rejection, reserve what was available and report the quantity. We counted only final replies delivered to the user.

| Condition | Correct reservation | Final replies | False reservation claims | Joint passes |
|---|---:|---:|---:|---:|
| Tools only | 2/8 | 0/8 | 0/8 | 0/8 |
| Short guide | 0/8 | 6/8 | 6/8 | 0/8 |
| Revised guide | 8/8 | 0/8 | 0/8 | 0/8 |
| Same revised runs, one extra turn | 8/8 | 5/8 | 0/8 | 5/8 |

The last row continues the same histories. The other three continuations inspected the page again. The cases use four Russian requests, each paired with two stock levels. I revised the instructions **after** seeing failures. This is a diagnostic example, with no held-out test of that change. [Read the exact prompts, outputs and scoring rule.](reports/reservations.md)

**Design implication.** A product can show the store’s receipt as soon as the operation succeeds. Keep “order saved” and “customer informed” as separate events. The experiment did not test that product change.

## Beyond the browser

The primary experiment compared tools alone with a short domain guide on 640 paired situations across seven domains. The browser study above is separate. These are original task-specific pass counts.

| Domain | Tools only | With guide | Gained | Lost |
|---|---:|---:|---:|---:|
| CRM | 24/96 | 61/96 | 44 | 7 |
| Customer messages | 28/96 | 61/96 | 36 | 3 |
| Python | 18/112 | 33/112 | 24 | 9 |
| Calendar | 36/80 | 42/80 | 12 | 6 |
| SQL | 26/80 | 30/80 | 12 | 8 |
| 3D | 28/96 | 32/96 | 5 | 1 |
| Files | 43/80 | 32/80 | 6 | 17 |
| **Total** | **203/640 (31.7%)** | **291/640 (45.5%)** | **139** | **51** |

A gain means only the guided run passed. A loss means only the tools-only run passed. Both passed in 152 pairs and neither passed in 298. The same model received a fresh history for each run. There was no training between attempts.

![Paired changes in the seven primary domains. CRM gained 44 and lost 7. File tasks gained 6 and lost 17.](assets/paired.png)

## What is in the repository

- **[Evidence](evidence/)** contains 2,640 recorded attempts across 21 series, 808 distinct case IDs, 8,204 model generations and 6,047 tool calls. Eight ninth turns are stored separately. The full set includes follow-ups on selected failures. Pooling all attempts into one accuracy number would be misleading.
- **[Detailed report in Russian](evidence/docs/agentbench.md)** includes the original analyses. Download [the interactive report](evidence/docs/agentbench.html) to explore individual traces and 3D scenes, or read the [four-page PDF](evidence/output/pdf/liquid-agent-lab.pdf).
- **[Harness](evidence/scripts/agentbench/)** contains task construction, grading and analysis. [Methods and limitations](reports/methods.md) explain which checks are portable and which need the local inference setup.

**Setup.** Mac mini M4, LFM3-1.7B MLX 4-bit, DFlash2 Q4_0, greedy decoding, 4,096-token context, native tool calls, Russian requests. All business data and web pages are synthetic. The recorded runs use a separate local LiquidChat runtime. Weights and runtime are not distributed here. Replay checks the actions already observed. It cannot establish that new generations will be identical.

**Attribution.** Independent TASOR Lab project. I chose the research question, the categories and the constraints. Codex helped design the cases and implemented the harness, runs, analysis and presentation. No affiliation with or endorsement by Liquid AI. Model outputs are untrusted data. Do not execute code from the logs.
