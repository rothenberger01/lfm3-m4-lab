# Source and dependency notices

## MLX

The attention implementations, including [long/attention_long.metal](long/attention_long.metal), adapt the vector attention algorithm from [MLX 0.33.0](https://github.com/ml-explore/mlx/tree/e3bfb83227c593f289824ee011d1e13e1f44ceb7). The Apple copyright and permission notice is reproduced in [fast/src/MLX-LICENSE.txt](fast/src/MLX-LICENSE.txt). The native tensor bridge implements the [DLPack ABI](https://dmlc.github.io/dlpack/latest/c_api.html) with its own declarations.

## External components

- The installer retrieves [MLX-LM](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5) and the [Python dependencies](fast/requirements.lock) separately. Their respective licenses apply.
- Liquid AI provides the target, tokenizer and draft checkpoints. The vocabulary frequency table comes from [Liquid4All/lfm3-metal](https://github.com/Liquid4All/lfm3-metal/tree/18ba8fc8eec73050854254702af37084de235d28). The [asset manifest](fast/models.lock.json) records revisions and digests. Review the terms in each upstream repository before using or redistributing those files.
- The optional four-mode comparison runs a separately installed llama.cpp server. No LM Studio server, Apple SDK, Python environment, third-party model files or fitted deltas are distributed in this tree.

The Apple license notice covers the corresponding upstream material. This document does not grant a new license for the rest of the repository.
