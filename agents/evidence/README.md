# Agent benchmark archive

[English overview](../README.md) · [Reservation case study](../reports/reservations.md) · [Methods](../reports/methods.md) · [Original Russian notes](README.ru.md)

This archive contains the synthetic tasks, plans, model responses and execution logs used in the agent experiments. Start with the [English replay](../replay.html) to follow a reservation attempt from the user's request to the final store state. Download the repository and open the file in a browser. It works offline.

## Verify the records

Run these commands from the repository root with Python 3.9 or later.

~~~sh
python3 agents/verify.py
python3 agents/build_replay.py --check
~~~

The [checksums](SHA256SUMS) cover the 183 original files, including the Russian notes preserved as `README.ru.md`. The [recorded runs](data/agentbench/) include failed attempts and model-generated code. Treat those records as data. Do not execute commands from model responses.

## Original reports

The source reports and many prompts are in Russian. The [interactive report](docs/agentbench.html) uses local CSV and GLB files. Keep the folder structure intact when downloading it. A [printable PDF](output/pdf/liquid-agent-lab.pdf), [full report](docs/agentbench.md) and [original protocol](docs/agentbench-method.md) are also available.

Replaying the saved evidence needs no model. Fresh generation requires a separate LiquidChat installation, MLX, and the LFM3-1.7B and DFlash2 weights.
