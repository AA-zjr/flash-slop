# Flash Slop

[![CPU CI](https://github.com/AA-zjr/flash-slop/actions/workflows/ci.yml/badge.svg)](https://github.com/AA-zjr/flash-slop/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README.zh-CN.md)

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
>
> **MFU denominator note**: In `bench.py` (`compute_mixed_precision_roofline`), MFU does **not** divide FP8 TFLOPS by the pure-BF16 peak. Instead, it uses a **time-weighted harmonic mixed-precision denominator** across the actual **FP8 (FP16-acc) / FP8 (FP32-acc) + BF16** FLOPs buckets (`P_mixed = sum(F_p) / sum(F_p / P_p)`, where RTX 5090 dense ceilings are `838.0` / `419.0` / `209.5` TFLOPS respectively). Pure-BF16 and pure-FP8 reference denominators are also reported separately in the benchmark output.

### Training Convergence (1.03B-Token 3-Stage `4K -> 128K` Validation Run)

![1B Hybrid Training Loss and Perplexity on 4x RTX 5090](docs/assets/loss_ppl_1b_128k_4x5090.png)

Real end-to-end 3-stage stability and convergence check of the 1B hybrid stack (`0.84B` params, `32L: 24 GDN-2 + 8 MLA`, `d=1280, H=20`, `BF16 + TE FP8`, `Muon + Lion8bit`, [1b_1bval_128k.json](configs/models/1b_1bval_128k.json) + [wsd_smooth.json](configs/curriculum/wsd_smooth.json)) on `4 x RTX 5090` DDP (`2,000` steps, `1.03B` tokens, `516K tok/step`, `3.14 h` total):

- **Numerical stability**: `0` NaNs and `0` divergence across all 2,000 steps, including Stage 1 -> Stage 2 (`U-MoLT-CT1` 2-loop) and Stage 2 -> Stage 3 (`4K -> 128K` context extension) transitions under full FP8 training.
- **Stage 1 (`Steps 1–1000`, `4K` linear 32L)**: Median `143.5K tok/s` (`3.60 s/step`, Peak `24.4 GiB`). Main CE loss drops from `11.36` to `2.47` (15-step MA); fixed 4K `EXTVAL1` drops from `Macro BPB 2.293 (PPL 339.5)` at Step 100 to `0.805 (PPL 8.73)` at Step 1000.
- **Stage 2 (`Steps 1001–1650`, `4K` `U-MoLT-CT1` 2-Loop / 64 eff. layers)**: Median `79.7K tok/s` (`6.47 s/step`, Peak `25.2 GiB`). The smooth cosine WSD curriculum ramp (`[1450–1550]`) is isolated from structural switches with zero mix-switch loss spikes; 4K `EXTVAL1` improves to `Macro Loss 2.04` / `BPB 0.757` / `PPL 7.72` (`Code CLM 5.34`, `Code FIM 4.33`, `Math 4.58`, `NL 33.6`).
- **Stage 3 (`Steps 1651–2000`, `128K` `16K x 8` HISA + Landmark + `U-MoLT-CT1` + WSD cosine decay `1800–2000`)**: Median `62.6K tok/s` (`8.24 s/step`, Peak `25.6 GiB`). Final 20-step mean Main loss reaches `1.71` (`PPL 5.53`; Step 2000 `1.56` / `PPL 4.74`); fixed 128K `EXTVAL1` (5 axes, switched at Step 1650) drops from `Macro Loss 2.02` / `BPB 0.676` / `PPL 7.52` (Step 1700) to `1.87` / `0.620` / `PPL 6.49` at Step 2000 (`Code CLM 1.80`, `Code FIM 2.06`, `Math 3.79`, `LongCtx 23.5`, `NL 34.9`). Treat this 1.03B-token run as a pipeline, multi-stage handoff, and numerical stability check rather than a fully converged model.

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
