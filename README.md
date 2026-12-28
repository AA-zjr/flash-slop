# Flash Slop

[![CPU CI](https://github.com/AA-zjr/flash-slop/actions/workflows/ci.yml/badge.svg)](https://github.com/AA-zjr/flash-slop/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README.zh-CN.md)

Flash-fast, AI-forged, `sm_120a`-only hybrid LLM pretraining slop — built to squeeze 128K context and 300+ TFLOPS out of consumer RTX 5090s. Ugly code, hot silicon, zero warranties.

## Disclaimer

1. **Tuned strictly for `sm_120a`**: Core CUDA/Triton kernels and memory schedules are built around GeForce / Workstation Blackwell (`RTX 5090`, `RTX PRO 6000 Blackwell`). Other GPUs and platforms get no performance promises and no guarantee everything even runs.
2. **AI-forged, pragmatism over polish**: Much of this codebase was written and iterated with AI for real training runs. No guarantees on code cleanliness, API stability, or ongoing updates. If messy code bothers you, walk away.
3. **Limited personal bandwidth**: I only maintain the paths I actually use.
4. **Borrowed ideas everywhere**: Most architecture choices and optimization tricks come from open-source projects and public papers (see [NOTICE](NOTICE)). Keep feedback constructive.
5. **Corrections welcome**: Found a numerical bug, silent fallback, or faster kernel? Issues and PRs — human or AI-assisted — are welcome (read [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) first).

---

## Core Stack

| Component | Configuration |
|---|---|
| Attention / Mixer | `GDN-2 + MLA` (3:1 interleaved hybrid) |
| Loop Architecture | `U-MoLT-CT1` (arXiv:2611.34923) |
| Training Precision | `BF16 + FP8` |
| Optimizer | `Muon + Lion` (`bitsandbytes` Lion8bit) |
| Kernel Stack | `CUDA + Triton` hybrid |

---

## Benchmark Reference

Model: 2B looped model (`2.01B` parameters, 32 stored layers / 64 effective layers, `128K` logical context, `BF16 + FP8`). Recent measurements on 1x and 4x RTX 5090:

| Metric | 1 x RTX 5090 | 4 x RTX 5090 (DDP) |
|---|---:|---:|
| Batch config | `B=1, GA=1` (`128K tok/step`) | `B=1, GA=4/GPU` (`2M tok/step`) |
| Median step time | `13.20 s` | `61.26 s` |
| Real throughput (`real tok/s`) | `9,776` | `33,698` (`8,425` / GPU) |
| Useful TFLOPS | `286.4` | `987.1` (`246.8` / GPU) |
| Executed TFLOPS (incl. recompute) | `313.6` | `1,131.6` (`282.9` / GPU) |
| Driver peak VRAM / free VRAM | `27.51 GiB` / `3.85 GiB` | `29.66 GiB` / `1.70 GiB` |
| Grad AllReduce time / share | — | `446.9 ms` (`0.73%`) |
| Avg power / clock / temp | `564 W` / `2,416 MHz` / `68.9 C` | `571 W` / `2,158 MHz` / `86.9 C` |

> Power limits, boost clocks, and thermals heavily affect real throughput (for example, 4-GPU thermal throttling pulls clocks down noticeably). The 1x and 4x runs above also used different batch configurations and commits; treat these numbers as ballpark reference only.

### Training Convergence (807M-Token Validation Run)

![2B Training Loss and External Validation BPB on 4x RTX 5090](docs/assets/loss_curve_2b_4x5090.png)

Real end-to-end stability and convergence check of the 2B hybrid stack (`GDN-2 + MLA + U-MoLT-CT1`, `BF16 + TE FP8`, `Muon + Lion8bit`) on `4 x RTX 5090` DDP (`391` steps, `807M` tokens, `2.06M tok/step`):

- **Numerical stability**: `0` NaNs and `0` divergence across all 391 steps (`max grad_norm = 4.69`) under full FP8 training and Stage 1 -> Stage 2 transition.
- **Loss trajectory**: Main CE loss drops from `11.42` to `2.87` at Step 300 (Stage 1 linear P0–P3 curriculum), then transitions into Stage 2 `U-MoLT-CT1` 2-loop adaptation (Steps 301–391) and reaches `2.70` on the same P3 balanced mix (sharp step shifts mark scheduled curriculum mix boundaries).
- **External holdout (`EXTVAL1`)**: 4-axis Macro BPB drops `2.59 -> 1.00` by Step 300; after the brief Stage 2 adaptation bump at Step 320 (`1.24`), Macro BPB recovers to `1.03` by Step 360 with Math BPB reaching `0.67` (improving over Stage 1's `0.72`). Originally planned for 500 steps (~1B tokens), but stopped at Step 391 because 4x RTX 5090 nodes have been impossible to rent ever since — treat this as a pipeline/stability check rather than a fully trained model.

---

## Quick Start

### 1. Dependencies

Requires Linux + Python 3.10/3.12 + CUDA 12.8/12.9+ (`nvcc` available). Bundled CUDA kernels under `speed/src/` JIT-compile automatically on first run — no separate wheel packaging required.

```bash
git clone https://github.com/AA-zjr/flash-slop.git
cd flash-slop

# Install PyTorch matching your CUDA version, then the remaining Python packages
python3 -m pip install ninja packaging msgpack numpy pytest bitsandbytes transformers triton
```

Full FP8 training requires an `sm_120`-capable NVIDIA Transformer Engine build (reference version `v2.10`; see [scripts/build_te_v210_openbayes.sh](scripts/build_te_v210_openbayes.sh) for a source build script).

### 2. Fetch Sample Data

```bash
# Stream a small sample slice and matching 64K tokenizer from ModelScope into ./data/
python3 fetch_modelscope_sbstruct.py
```

### 3. Run End-to-End Benchmarks (`bench.py`)

```bash
# Single-GPU 2B 128K
UMOLT_ENABLED=1 python3 bench.py \
  --suite e2e --mixer gdn2 --precision fp8 \
  --e2e-layers 32 --d-model 2048 --heads 32 \
  --seq-len 16384 --logical-chunks 8 --batch-size 1 --grad-accum 1 \
  --checkpoint-mode auto --real-data --e2e-warmup 1 --e2e-steps 3

# Single-node 4-GPU DDP 2B 128K (2M tokens/step)
UMOLT_ENABLED=1 torchrun --standalone --nproc_per_node=4 bench.py \
  --suite e2e --mixer gdn2 --precision fp8 \
  --e2e-layers 32 --d-model 2048 --heads 32 \
  --seq-len 16384 --logical-chunks 8 --batch-size 1 --grad-accum 4 \
  --checkpoint-mode auto --real-data --e2e-warmup 1 --e2e-steps 3
```

Zero-GPU CPU self-checks:

```bash
python3 bench.py --dry-run-check
python3 -m pytest -m "cpu or contract" -q
```

### 4. Run Training (`train.py`)

```bash
# Short single-GPU smoke run
python3 train.py --steps 10 --log-interval 1

# Single-node 4-GPU long run using a built-in preset
torchrun --standalone --nproc_per_node=4 train.py \
  --preset 2b_s3_64k_umolt --long-train \
  --checkpoint checkpoints/run.pt --checkpoint-interval 100
```

Run `python3 train.py --help` and `python3 bench.py --help` for full CLI flags.

---

## Directory Layout

```text
├── train.py                      # Training entrypoint (single-GPU / torchrun DDP)
├── bench.py                      # E2E benchmark and hardware profiler entrypoint
├── fetch_modelscope_sbstruct.py  # Streams small sample data and 64K tokenizer
├── speed/                        # Model, optimizers, FP8 runtime, CUDA/Triton kernels
├── scripts/                      # Benchmark helpers, static CI hygiene, tooling
└── tests/                        # CPU unit/contract tests and GPU kernel parity tests
```

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution tiers (L1–L4) and PR workflow. If you are using an AI coding agent to contribute, point it to [AGENTS.md](AGENTS.md) first.

## Acknowledgements

- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
- [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) & [Megatron-Core](https://github.com/NVIDIA/Megatron-LM)
- DeepSeek MLA / MTP
- Landmark Attention
- U-MoLT (arXiv:2611.34923)
- Muon & Lion8bit (`bitsandbytes`)

## License

Released under the [Apache License 2.0](LICENSE). Vendored/adapted third-party components retain their original licenses; see [NOTICE](NOTICE).
