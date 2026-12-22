---
name: colab-gpu-ops
description: >-
  Fast, hang-proof remote GPU operational runbook prioritizing OpenBayes RTX 5090
  (`sm_120a`, workspace `<OPENBAYES_WORKSPACE_ID>`) single-boot verification and E2E profiling,
  with Modal L40S (`sm_89`) and Google Colab (`colab_cli`) as explicit-request
  fallbacks only. Use whenever designing `sm_120a` CUDA kernels, running local
  preflight, uploading to, executing on, or tearing down a remote GPU session.
---

# Remote GPU Fast & Hang-Proof Operations (OpenBayes RTX 5090 Primary)

**Primary Mandatory Target**: All remote GPU builds, static `cuobjdump` gates, `compute-sanitizer` checks, targeted `pytest` runs, micro-benchmarks, and `--real-data` E2E benchmarks MUST run **exclusively on OpenBayes RTX 5090 (`sm_120a`, workspace `<OPENBAYES_WORKSPACE_ID>`, workdir `/output/train`)**. Do **not** launch Modal L40S (`sm_89`) or Google Colab (`colab_cli`) unless the user explicitly asks (Sections 6–7 are **Explicit-Request Fallback Only**).

## 0. Mandatory Operational Hard Rules & User Preferences

- **User Communication Preference（用户语言偏好）**: **“以后问问题用中文”** — all questions, options, confirmations, progress updates, and final reports/summaries directed to the user MUST be written in **Chinese（中文）**.
- **Hard Rule — 严禁在线修改 `.cu` 或循环重编调试**:
  **严禁在 OpenBayes RTX 5090 (`<OPENBAYES_WORKSPACE_ID>`) 开机状态下在线修改 `.cu`/`.cuh`/`.cpp` 或进行循环重编调试。**
  All `.cu`/`.cuh`/`.cpp` edits, static checks, CPU contract tests, and `local_preflight.py` (**7/7**) MUST complete locally before running `bayes gear restart <OPENBAYES_WORKSPACE_ID> -f`. If any remote build or test fails, immediately run `bayes gear stop <OPENBAYES_WORKSPACE_ID>` (verify `CANCELLED`) and fix locally.
- **5–8 分钟单次开机总时长上限 (`5–8 min Single-Boot Cap`)**:
  All remote GPU steps in a single boot MUST complete within **5–8 minutes** total, ending with artifact download and immediate `bayes gear stop <OPENBAYES_WORKSPACE_ID>`.
- **Persistent `/output/train` Caches Across Restarts**:
  Every OpenBayes remote command block MUST initialize and export:
  ```bash
  mkdir -p /output/train/.triton_cache /output/train/speed/build
  export TRITON_CACHE_DIR=/output/train/.triton_cache
  export GDN2_CUDA_BUILD_DIR=/output/train/speed/build
  export GDN2_INTRACARD_CP_BUILD_DIR=/output/train/speed/build
  export PYTHONPATH=/output/train:/output/train/speed/overlays/fla:/output/train/fla
  ```

## 1. Full Local Pre-Flight Before Starting Any Remote GPU Run

Run the unified 1-command pre-flight script locally before touching any remote GPU — every missed local check wastes a remote GPU round-trip:

```bash
python3 .agents/skills/colab-gpu-ops/scripts/local_preflight.py
```

(Pass `--drivers /path/to/remote_driver.py` when validating standalone remote driver scripts.) `local_preflight.py` must pass **7/7** in ~5 seconds with zero GPU cost:
1. **`git diff --check`** in repository root.
2. **`py_compile`** across modified tracked `.py` files plus all `--drivers` scripts.
3. **AST syntax + scope-aware undefined-name lint** on `--drivers` files and embedded Python worker string literals (`WORKER_SCRIPT`, `DIAG_WORKER`, `REMOTE_SCRIPT`, etc.).
4. **Overlay ↔ bundled `fla/` mirror check (`cmp -s`)** whenever files under `speed/overlays/fla/fla/...` or `fla/fla/...` are edited.
5. **`colab_profile_gdn2_landmark.py --dry-run-check`** (verifies pure-Python profiler imports, overlay precedence, and diagnosis rules).
6. **Unified local CPU + contract pytest suite (`pytest -m "cpu or contract" -q`)** using an auto-discovered local PyTorch Python binary.
7. **Zero-hardcode kernel discipline + CUDA static safety + OpenBayes R1 discipline audit**: runs `audit_hardcode_and_antipatterns.py --changed`, scans ALL `speed/src/gdn2_cuda/*.{cu,cuh,cpp}` and `speed/src/gdn2_intracard_cp/*.{cu,cuh,cpp}` (`alignas(16)`, `__launch_bounds__`, zero `cudaDeviceSynchronize()`, zero `&local_var`, static `__shared__ <= 48,128 B` / `extern __shared__` + `cudaFuncSetAttribute`), and verifies `colab-gpu-discipline.md` & `SKILL.md` R1 contracts.

In addition, before starting a remote run:
- **Env registry**: Verify every new env var is registered in **both** `fixed` and `caller_overrides` in `speed/runtime/bootstrap.py`.
- **CLI flag validation**: Verify every CLI flag against the actual `argparse` definition (`--suite e2e --json-out`, NOT `--mode e2e --out`).
- **Constructor & runtime-contract audit**: Read `__init__` and `step()` / `_ensure_storage()` completely on any modified wrapper/optimizer to confirm param-group keys and capability guards.
- Prepare the full batch of edits and independent tests locally first so the remote RTX 5090 session executes in a **single boot**.

## 2. `sm_120a` Hardware & CUDA 12.9 SROA Kernel Constraints

Design pure CUDA kernels directly for Blackwell (`sm_120a`, RTX 5090: `170` SMs, `48` warps/SM, `65,536` regs/SM, `101,376 B` max opt-in SMEM/CTA):
- **Reserve Blackwell's `+1,024 B` CTA SMEM overhead**: `cuobjdump -res-usage` adds **`+1,024 B`** to SMEM on `sm_120a`.
  - **48 KiB ceiling** (2 CTAs/SM): keep static `__shared__` bytes **`<= 48,128 B`** (`cuobjdump SHARED <= 49,152 B`).
  - **32 KiB ceiling** (3 CTAs/SM): keep static `__shared__` bytes **`<= 31,744 B`** (`cuobjdump SHARED <= 32,768 B`).
  - **Opt-in `> 48,128 B` ceiling** (1 CTA/SM): MUST use `extern __shared__ uint4 smem_raw_u4[];` (natively 16B-aligned and compatible with `nvcc`/CUDA 12.9, which rejects `alignas(16)` on incomplete `extern __shared__` arrays) + `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes)` before launch (dynamic SMEM `<= 98,816 B`, so `+1,024 B <= 101,376 B`). Never declare static `__shared__` arrays `> 48,128 B`.
- **Forbid `&local_var` in CUDA C++ (preserve CUDA 12.9 SROA)**: Never take the address of local structs, arrays, or variables (`reinterpret_cast<...>(&local_var)`). Use value-returning helpers (`make_uint2`, `make_uint4`, `bf16x2_u32_to_f32x2`, value-passing / `float (&arr)[N]`) so CUDA 12.9 SROA keeps all locals in registers with **`0 B` stack, `0` spills, `0` LOCAL**.
- **Contract invariants** (`speed/src/gdn2_cuda/*.{cu,cuh,cpp}` & `speed/src/gdn2_intracard_cp/*.{cu,cuh,cpp}`): Every static `__shared__` declaration carries `alignas(16)` (and `extern __shared__` uses `uint4`/`float4`/`int4` or `__align__(16)`), `__global__` kernels carry `__launch_bounds__(...)`, and zero `cudaDeviceSynchronize` calls exist in device/extension source.

## 3. Single-Boot 5–8 Min OpenBayes RTX 5090 End-to-End Checklist

Execute all remote RTX 5090 verification and benchmarking in a single boot (`<OPENBAYES_WORKSPACE_ID>`, remote workdir `/output/train`, **5–8 分钟单次开机总时长上限**) ONLY after `local_preflight.py` passes **7/7**:

- **Step 1 — Restart, Sync & One-Line Deps**:
  ```bash
  bayes gear restart <OPENBAYES_WORKSPACE_ID> -f
  bayes gear info <OPENBAYES_WORKSPACE_ID>
  ```
  - OpenBayes containers do **not** pre-install `rsync` server by default; prefer `COPYFILE_DISABLE=1 tar czf - <files...> | ssh ... 'tar xzf - -C /output/train'` (or `scp`) for clean synchronization into `/output/train` (and if `rsync` is ever used, always anchor `--exclude '/data/'`, never `--exclude 'data/'`, which would accidentally skip `speed/data/` or nested paths).
  - Run the one-line container package setup on the remote container (OpenBayes restarts preserve `/output/train` and `/output/train/data` while resetting rootfs Python packages):
    ```bash
    python3 -m pip install -q pytest bitsandbytes --upgrade pandas transformers
    ```

- **Step 2 — Persistent Cache Env + Build & Static `cuobjdump` Gate (~10s)**:
  ```bash
  mkdir -p /output/train/.triton_cache /output/train/speed/build
  export TRITON_CACHE_DIR=/output/train/.triton_cache
  export GDN2_CUDA_BUILD_DIR=/output/train/speed/build
  export GDN2_INTRACARD_CP_BUILD_DIR=/output/train/speed/build
  export PYTHONPATH=/output/train:/output/train/speed/overlays/fla:/output/train/fla
  # Keep GDN2_CUDA_PTXAS_VERBOSE consistent across Steps 2–5 (toggling 1 <-> 0 rewrites build.ninja and forces a full ~6 min nvcc rebuild).
  python3 scripts/audit_gdn2_cuobjdump.py --build-extensions --default-phase3-targets
  # Or shell loop (cuobjdump accepts ONLY ONE input .so per call; never pass multiple .so paths in one invocation):
  for so in /output/train/speed/build/*/*.so; do cuobjdump -res-usage "$so"; done
  ```
  - Assert **`max_STACK == 0`**, **`0` spills**, **`max_LOCAL == 0`**, and **`max_SHARED <= ceiling`** (`<= 49,152` for 48 KiB / `<= 32,768` for 32 KiB / `<= 99,840` for opt-in dynamic SMEM).
  - Always invoke `cuobjdump -res-usage` **once per `.so` file** (and print raw stdout/stderr on parse failure). Compiled `.so` binaries live in `/output/train/speed/build/*/*.so` (not `/output/train/speed/build/*.so`).
  - Optional single-boot preamble: run automated Python-only `sm120.csv` calibration (zero `.cu` edits / zero rebuild).
  - If build or `cuobjdump` fails, immediately run `bayes gear stop <OPENBAYES_WORKSPACE_ID>` and fix locally.

- **Step 3 — Targeted `pytest` + Direct `compute-sanitizer` (`memcheck` + `initcheck` + `racecheck`)**:
  ```bash
  export TRITON_CACHE_DIR=/output/train/.triton_cache
  export GDN2_CUDA_BUILD_DIR=/output/train/speed/build
  export GDN2_INTRACARD_CP_BUILD_DIR=/output/train/speed/build
  export PYTHONPATH=/output/train:/output/train/speed/overlays/fla:/output/train/fla
  python3 -m pytest tests/kernels/gdn2/ tests/integration/test_block_fwd_bwd.py -q
  compute-sanitizer --tool memcheck --error-exitcode 1 python3 <small_driver_or_targeted_pytest_cmd>
  compute-sanitizer --tool initcheck --error-exitcode 1 python3 <small_driver_or_targeted_pytest_cmd>
  compute-sanitizer --tool racecheck --error-exitcode 1 python3 <small_driver_or_targeted_pytest_cmd>
  ```
  - Note: GDN-2 Phase 2/3 block CUDA integration tests live in `tests/integration/test_block_fwd_bwd.py` (there is no `tests/integration/test_gdn2_block_cuda.py`).
  - Run `compute-sanitizer` on minimal **`B=1..2, T=64..65`** invocations directly against compiled CUDA kernel variants (~20s total). **Never wrap full `pytest` in `compute-sanitizer`.**

- **Step 4 — 1-Step Real-Model `runtime_counters` Smoke Check (Before E2E)**:
  - Run a 1-step real-model forward+backward smoke check (with `checkpoint_mode="block"` and fail-closed `GDN2_REQUIRE_CUDA_*=1` flags) verifying that new/modified CUDA kernels achieve **`hits > 0` and `fallback == 0`** — explicitly covering **`block`-checkpoint strided slicing** (e.g. `in_proj_out[:, :, :C]`) — **before** launching `--real-data` E2E.

- **Step 5 — Exact `--real-data` E2E, Download & Immediate Teardown (`CANCELLED`)**:
  ```bash
  export TRITON_CACHE_DIR=/output/train/.triton_cache
  export GDN2_CUDA_BUILD_DIR=/output/train/speed/build
  export GDN2_INTRACARD_CP_BUILD_DIR=/output/train/speed/build
  export PYTHONPATH=/output/train:/output/train/speed/overlays/fla:/output/train/fla
  python3 colab_profile_gdn2_landmark.py \
    --suite e2e --mixer gdn2 --e2e-layers 16 --loop-steps 2 \
    --logical-chunks 2 --seq-len 16384 --batch-size 1 --grad-accum 2 \
    --checkpoint-mode block --real-data --e2e-warmup 1 --e2e-steps 3 \
    --json-out runs/rtx5090_phase3_cuda_all.json
  ```
  - Download JSON/logs/`sm120.csv` into local `runs/`, then **immediately** stop the workspace and verify `CANCELLED`:
    ```bash
    bayes gear stop <OPENBAYES_WORKSPACE_ID>
    bayes gear info <OPENBAYES_WORKSPACE_ID>   # (or `bayes gear status` with NO positional job ID)
    ```

## 4. Fast Targeted Iteration, Print-Before-Assert & Cache Hygiene

- **Strict gate isolation**: When fixing a single failing gate, kernel spill, or unit test, stop OpenBayes first, fix locally, pass `local_preflight.py` (7/7), and run **only** that 20–60s target. Never re-run already-passing multi-minute suites while iterating; run the full targeted verification + E2E **once** after all isolated paths are green.
- **Print & save metrics BEFORE `assert`**: Inside every remote diagnostic or verification script, print the summary JSON line and write output artifacts **before** executing `assert` statements (collect all failures in one pass before raising) so a single assertion failure never forces an extra GPU run just to inspect the numbers.
- **Production-faithful FP8/BF16 parity harnesses**:
  - Replicate `train.py` scaling: `loss = F.cross_entropy(..., reduction="sum")`, divide every `p.grad` by total valid tokens before `clip_grad_norm_`, and wrap forward in `torch.amp.autocast("cuda", dtype=torch.bfloat16)` + `te_fp8_autocast_context()` — unscaled `mean / grad_accum` losses underflow Step-0 `DelayedScaling` E5M2 gradients (`~4.9e-6 < 2^-16`).
  - Compute parameter/gradient vector cosines in **`float64`** (`torch.dot(a.double(), b.double()) / (a.double().norm() * b.double().norm())`), avoiding PyTorch CPU `float32 F.cosine_similarity` accumulation drift (`> 1.0`).
  - Differential baselines must toggle **only** flags added by the current wave (never accidentally disable pre-existing wave features); run legacy controls in an isolated `TRITON_CACHE_DIR=/tmp/...` so legacy cubins never pollute `/output/train/.triton_cache`.
- **Targeted Triton cache pruning only**: Never wipe all of `/output/train/.triton_cache`, `~/.triton/cache`, or `/root/.triton/cache` during iteration (costs ~3.5–4 min of recompilation). Prune only cache subdirs whose `.json` matches modified Triton kernel symbols.

## 5. Eliminating Thermal / Power-Cap Noise in Micro-Benchmarks & E2E

GPUs exhibit thermal and power-cap clock drift between cold compilation pauses and steady-state load:
- **Micro-benchmarks**: Pre-compile **all** A/B candidate kernels in a warmup loop **before** timing starts, warm to steady-state clock, and run **>=5 bidirectional interleaved rounds** (`A, B, C` then `C, B, A`), recording `nvidia-smi --query-gpu=clocks.sm` per round.
- **E2E A/B runs**: Always report **both raw `tok/s`** and **SM-clock-normalized `tok/s = raw_tok_s * (ref_mhz / sm_clock_mean_mhz)`** alongside `sm_clock_mhz.mean`, `temp_c`, and `power_w`.

## 6. Modal L40S (`sm_89`) Runbook — Explicit-Request Fallback Only

> **Explicit-Request Fallback Only**: Do **not** run Modal unless the user explicitly asks. Default remote target is OpenBayes RTX 5090 (`<OPENBAYES_WORKSPACE_ID>`).

- **Proxy (optional local proxy environment)**: Prefix `modal` CLI commands with your proxy variables when needed:
  ```bash
  HTTPS_PROXY=<PROXY_URL> HTTP_PROXY=<PROXY_URL> modal ...
  ```
- **Cached image + persistent Triton Volume**: Keep OS/PyTorch/deps fixed at the top of `modal.Image` and mount `modal.Volume.from_name("train-fg-triton36-cache", create_if_missing=True)` at `/root/.triton/cache` (calling `triton_vol.commit()` before return). Put changing tarballs (`COPYFILE_DISABLE=1 git ls-files -z | xargs -0 tar -czf /tmp/train_fg.tar.gz`) and driver scripts at the end via `.add_local_file(...)`.
- **Auto-teardown verification**: Confirm zero active containers after exit:
  ```bash
  HTTPS_PROXY=<PROXY_URL> HTTP_PROXY=<PROXY_URL> modal app list
  ```

## 7. Google Colab (`colab_cli`) Runbook — Explicit-Request Fallback Only

> **Explicit-Request Fallback Only**: Do **not** use Colab unless the user explicitly asks. Default remote target is OpenBayes RTX 5090 (`<OPENBAYES_WORKSPACE_ID>`).

- **One-shot initial upload (include untracked `fla/fla`)**:
  ```bash
  git archive --format=tar.gz -o /tmp/train_head.tar.gz HEAD
  COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='*.pyc' -czf /tmp/fla_pkg.tar.gz fla/fla
  ```
  Extract into `/content/train` with `PYTHONPATH="/content/train:/content/train/speed/overlays/fla:/content/train/fla"`.
- **Never chain `colab upload && colab exec`**: Always invoke remote drivers through [colab_exec_safe.py](./scripts/colab_exec_safe.py) with `--restart-first`, a 20s heartbeat thread (`flush=True`), log teeing to `/content/<run>.log`, and fresh `subprocess.Popen([sys.executable, "-u", ...])` execution.
- **Immediate teardown**: Immediately after downloading outputs (`runs/*.json`, traces, logs), stop only the session you created (leave unrelated `[?]` user sessions untouched):
  ```bash
  colab stop -s <session> && colab sessions && colab usage
  ```
