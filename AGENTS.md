# AGENTS.md

Instructions for AI coding agents contributing to this repository (PRs, bug fixes, kernel optimizations, and tests). Keep changes focused, verified, and free of speculative abstractions or boilerplate.

## 1. Project Scope & Hardware Target

- **Model & Stack**: Hybrid `GDN-2 + MLA` (3:1 ratio), `U-MoLT-CT1` (arXiv:2611.34923) loop architecture, `BF16 + TE FP8` training, `Muon + Lion8bit` (`bitsandbytes`) composite optimizer, `CUDA + Triton` custom kernels, single-node multi-GPU DDP (`torchrun`).
- **Primary Hardware Target**: NVIDIA Blackwell GeForce / Workstation **`sm_120a`** (RTX 5090 32 GiB, RTX PRO 6000 Blackwell 96 GiB).
  - Do **not** conflate `sm_120` with `sm_90` (Hopper) or `sm_100` (Datacenter Blackwell): `sm_120` has a **`99 KiB` shared-memory ceiling**, uses `mma.sync` (no `wgmma`, no `tcgen05`/TMEM).
- **Archived Paths**: Legacy Sandwich Loop-2 (`LOOP_STEPS > 1`) is archived on git branch `archive` and intentionally fails closed on `main`. Do not re-enable it on `main`.
- **License**: Apache-2.0 (`LICENSE`).

## 2. Repository Map

| Path | Responsibility |
|---|---|
| `train.py` | Single-GPU / `torchrun` DDP training entrypoint (runs stdlib bootstrap before importing `torch`) |
| `bench.py`, `scripts/bench/` | E2E benchmark, hardware profiling, and `--dry-run-check` (CPU self-check) |
| `speed/runtime/` | Stdlib bootstrap & env registry (`bootstrap.py`), rank-0 logging (`logging.py`), hardware tiers (`gpu_tier.py`), validation (`validation.py`), DDP (`distributed.py`), FP32 grad accum (`grad_accum.py`), step ops (`step_ops.py`), activation offload (`act_offload.py`), long-train lifecycle (`longtrain.py`) |
| `speed/model/` | `GPT`, `Block`, `recompute_planner.py`, checkpoint metadata |
| `speed/gdn2/`, `speed/mla/`, `speed/fp8/`, `speed/loss/`, `speed/optim/`, `speed/rmsnorm/`, `speed/mtp/` | Operator wrappers, FP8 conversion/recovery, fused chunked CE, R17 host-offloaded Muon |
| `speed/src/` | JIT-compiled CUDA/C++ extensions (`gdn2_cuda`, `gdn2_intracard_cp`, `mla_landmark_sm120`, `fp8_sm120_gemm`) |
| `speed/overlays/fla/` | Local `flash-linear-attention` Triton kernel overlays |
| `speed/data/`, `speed/checkpoint/` | Online-FIM `SBSTRUCT1` data pipeline, tokenizer contract, atomic schema-v3 checkpoints |
| `tests/` | `unit/` (`cpu`), `contracts/` (`contract`), `kernels/` (`gpu`), `integration/` (`gpu`) |
| `.agents/skills/` | Detailed domain checklists (`fail-closed-contract`, `no-hardcode-kernel-discipline`, `gpu-opt-preflight`, `gpu-test-authoring`, `adversarial-gpu-audit`) |

## 3. Non-Negotiable Engineering Rules

### Runtime, Flags & Logging
1. **Single Env Flag Registry**: Every new or renamed runtime env var MUST be registered in **both** `fixed` and `caller_overrides` inside `speed/runtime/bootstrap.py:apply_production_defaults()`. Never scatter unregistered `os.environ.get(...)` feature switches.
2. **Stdlib-Only Pre-Torch Bootstrap**: `speed/runtime/__init__.py`, `speed/runtime/bootstrap.py`, `speed/runtime/env.py`, and `speed/runtime/logging.py` MUST remain Python-stdlib-only at import time (no top-level `torch`/`numpy` imports). Add any new module under `speed/runtime/` to `RUNTIME_SOURCE_FILES` in `speed/runtime/__init__.py`.
3. **Rank-0 Logging**: Use `log_rank0()` / `log_verbose()` from `speed.runtime.logging` instead of raw `print()` for informational logs so multi-GPU `torchrun` never duplicates lines across ranks. Keep `LOG_VERBOSE=0` console output concise and do not break `metrics.jsonl` fields.
4. **Fail-Closed Contracts**: Under `REQUIRE_*=1`, unmet preconditions MUST raise `RuntimeError` with observed values rather than silently falling back. Maintain accurate `fast_path_hits` / `fallback_hits` counters on custom fast-paths.
5. **DDP & Checkpoint Interchangeability**: Single-GPU and multi-GPU checkpoints must remain interchangeable. Tied parameters (`lm_head.weight is transformer.wte.weight`) must never be double-reduced or double-counted. Preserve `LONG_TRAIN=1` exact-resume invariants.

### GPU Kernels (`speed/src/`, `speed/overlays/`, `speed/{gdn2,mla,fp8,loss,optim,rmsnorm}/`)
Read `.agents/skills/no-hardcode-kernel-discipline/SKILL.md` and `.agents/skills/gpu-opt-preflight/SKILL.md` before editing kernels. CI strictly enforces:
1. **CUDA Static Safety (`scripts/ci_hygiene.py`)**:
   - Zero `cudaDeviceSynchronize()` calls in `speed/src/**`.
   - 16-byte+ alignment (`alignas(16*k)`, `__align__(16*k)`, or `extern __shared__ (uint4|float4|int4)`) on every `__shared__` declaration.
   - Explicit `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` in every `.cu` file declaring `extern __shared__`.
   - Explicit `__launch_bounds__` on `__global__` kernels in `gdn2_cuda`, `mla_landmark_sm120`, `fp8_sm120_gemm`, and fused `gdn2_intracard_cp`.
2. **No Hardcoded Magic Shapes or Dead State**: Use divisibility/capability checks (`V % 128 == 0`, compute capability guards), never exact shape tuples or hardcoded `output_final_state=True` in checkpoint-replay paths.
3. **No SIMT-for-TensorCore or Warp-Starving Loops**: Lower `>= 16x16` matmuls to Tensor Core MMA / `tl.dot`; avoid `if (tid == 0)` serial scans, excessive barriers, register spills, and split-clone-cat micro-copy storms.

### Code Quality & Hygiene
- Keep diffs minimal and surgical. Do not touch unrelated files.
- Keep comments brief and high-signal (explain *why*, not obvious *what*). Do not add redundant defensive checks or hardcode external package versions.
- Never commit binaries, checkpoints, profiler traces, keys/tokens, or >5 MiB files (`.pt`, `.safetensors`, `.so`, `.whl`, `.ncu-rep`, `.nsys-rep`, `.pem`, `.key`, private cloud hostnames/IDs).
- Python compatibility floor in CI is **Python 3.10** (tested on 3.10 and 3.12).

## 4. Required Verification Before Submitting a PR

Run all CPU CI gates locally before committing or opening a PR (mirrors `.github/workflows/ci.yml`):

```bash
# 1. License, binary/size guard, secret scan, all-CUDA static safety, full py_compile, git diff --check
python3 scripts/ci_hygiene.py

# 2. Zero-hardcode & kernel-discipline AST audit
python3 .agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py \
  speed/gdn2 speed/overlays speed/model speed/mla speed/fp8 speed/optim speed/loss speed/rmsnorm speed/runtime

# 3. Zero-GPU profiler dry-run check
PYTHONPATH=.:speed/overlays/fla python3 bench.py --dry-run-check

# 4. Full test collection (strict pytest markers) + CPU/contract test suite
PYTHONPATH=.:speed/overlays/fla python3 -m pytest --collect-only -q
PYTHONPATH=.:speed/overlays/fla python3 -m pytest -m "cpu or contract" -v
```

### Testing Rules
- Register any new test with an existing marker from `pyproject.toml` (`cpu`, `unit`, `contract`, `gpu`, `triton`, `te`, `fp8`, `integration`).
- **Anti-cheating**: Never loosen tolerances, mock away the code under test, or delete failing assertions to make CI pass. After adding a new test, run a quick **Mutation Self-Check** (temporarily revert or break the fix in 1 line, verify the test fails, then restore and confirm it passes).
- **GPU-hot changes** (`speed/src/`, `speed/fp8/`, `speed/gdn2/`, `speed/mla/`, `speed/optim/`, `speed/loss/`, `speed/rmsnorm/`, `speed/overlays/`, `speed/runtime/act_offload.py`):
  - If you have CUDA GPU access, run forward + backward parity tests in `tests/kernels/` or `tests/integration/` under realistic dirty production inputs (`lower_bound=-5.0`, `ignore_index`, `HAS_PREFIX=True`, `step >= 2`), and run `bench.py` before/after when claiming speedups (report GPU model, power, clock, and temp).
  - If you do **not** have an `sm_120` GPU, do **not** fabricate or imply GPU results — explicitly state in the PR that CPU CI passed and GPU regression needs maintainer verification.

## 5. PR Submission Checklist

1. Branch from up-to-date `main`; keep each PR scoped to a single bug fix, feature, or optimization.
2. Verify `git status` contains no stray data, logs, checkpoints, or local config files.
3. Follow `.github/PULL_REQUEST_TEMPLATE.md` (Chinese or English are both fine) and include:
   - **Root cause & change summary**: what changed, which modules were touched, and why.
   - **Verification output**: exact commands run and pass/fail counts (plus GPU parity/benchmark numbers if run, or an explicit note if GPU testing was not run).
   - **Contract impact**: any new env vars, CLI flags, checkpoint schema changes, or fallback behavior.
4. Ensure all GitHub Actions `CPU CI` checks are green before requesting review.
