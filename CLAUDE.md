# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

pMF (pixel Mean Flows) — official PyTorch re-implementation of "One-step Latent-free Image Generation with Pixel Mean Flows" (arXiv:2601.22158). Originally implemented in JAX+TPUs, this repo targets H100 GPUs and provides **inference-only** code with pre-trained checkpoints. No training code is included here (see the JAX repo for training).

## Setup

```bash
pip install -r requirements.txt  # torch, opencv-python, torch-fidelity>=0.3.0
```

Requires CUDA-capable GPUs. Checkpoints are available on HuggingFace (`Lyy0725/pMF`).

## Commands

### Sample a batch of images (single GPU, visualization)
```bash
python evaluate.py sample --ckpt-path <path> --workdir ./visualize --model pmfDiT_H_32
```

### Evaluate FID (multi-GPU with torchrun)
```bash
torchrun --nproc-per-node=8 evaluate.py evaluate --ckpt-path <path> --workdir ./output --model pmfDiT_B_16
```

Key flags: `--cfg-omega`, `--interval-min`, `--interval-max`, `--num-sampling-steps`, `--gen-bsz`, `--save-samples`. Each model variant has specific optimal CFG parameters (see README.md table).

## Architecture

### Core flow

`evaluate.py` (CLI entry) → `pmf.py` (`pixelMeanFlow` wrapper) → `models/pmfDiT.py` (transformer backbone)

### `pixelMeanFlow` (`pmf.py`)
Wrapper that instantiates a `pmfDiT` model by name string (e.g., `pmfDiT_B_16`), sets per-model noise scaling, and implements `generate()` which runs the one-step (or multi-step) sampling loop: linear time schedule from t=1→0, each step predicts velocity field `u` via the network and updates `z_t`.

### `pmfDiT` (`models/pmfDiT.py`)
DiT-style transformer with a shared backbone + dual heads (u-head and v-head). In eval mode, v-heads are omitted. Uses:
- **In-context conditioning**: class labels, timestep h, CFG omega, and interval bounds are embedded as learnable prefix tokens prepended to the patch sequence.
- **RoPE** (2D rotary position embeddings) applied only to image patch tokens, not prefix tokens.
- **BottleneckPatchEmbedder**: two-stage Conv2d (patch→bottleneck→hidden_size).
- **Vector-gated residuals**: zero-initialized `attn_scale`/`mlp_scale` parameters on each block.
- Output parameterization: `u = (x - raw_output) / clamp(t, 0.05)`.

Model configs are `functools.partial` callables at module level: `pmfDiT_{B,L,H}_{16,32}`. Naming: `{size}_{patch_size}`, where image resolution = 16 × patch_size.

### Utilities
- `utils/torch_dist_util.py`: Distributed training helpers (NCCL init, all-gather, barrier). Falls back to single-process gracefully.
- `utils/torch_util.py`: JAX→PyTorch interface shims. `BatchGenerator` provides per-sample seeded RNG for reproducible generation. `device_get`/`device_put` move tensors between CPU numpy and GPU.
- `utils/fidelity_wrapper.py`: Wraps `torch-fidelity` to support `.npz` reference statistics (auto-downloaded from URL). FID reference stats come from JiT project.
- `models/torch_models.py`: Custom `TorchLinear`/`TorchEmbedding` with JAX-compatible initialization (`scaled_variance` = normal with std `c/√fan_in`). `RMSNorm`, `SwiGLUMlp`.
