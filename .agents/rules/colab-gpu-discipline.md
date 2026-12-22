---
description: Mandatory OpenBayes RTX 5090-first remote GPU discipline, persistent /output/train caches, zero online .cu edit ban, 5-8 min single-boot cap, sm_120a/CUDA 12.9 SROA constraints, pre-flight validation, Chinese communication preference, and explicit-request Colab/Modal fallback rules.
---

# Remote GPU Operational Discipline (OpenBayes RTX 5090 Primary)

Whenever running remote GPU builds, kernel checks, or benchmarks, read `.agents/skills/colab-gpu-ops/SKILL.md` and strictly obey these rules:

1. **Primary Remote Target — OpenBayes RTX 5090 Only (Modal & Colab: Explicit-Request Fallback Only)**:
   - All remote GPU builds, static `cuobjdump` checks, `compute-sanitizer` runs, targeted `pytest` runs, micro-benchmarks, and `--real-data` E2E benchmarks MUST run **exclusively** on **OpenBayes RTX 5090 (`sm_120a`, workspace `<OPENBAYES_WORKSPACE_ID>`, workdir `/output/train`)**.
   - **Do NOT launch Modal L40S (`sm_89`) or Google Colab (`colab_cli`) unless the user explicitly asks.** Modal and Colab workflows remain **Explicit-Request Fallback Only**.

2. **User Communication Preference（用户语言偏好）**:
   - **“以后问问题用中文”**：All questions, options, confirmations, progress updates, and final reports/summaries directed to the user MUST be written in **Chinese（中文）**.

3. **Hard Rule — 严禁在 OpenBayes 开机状态下在线修改 `.cu` 或循环重编**:
   - **严禁在 OpenBayes RTX 5090 (`<OPENBAYES_WORKSPACE_ID>`) 开机状态下在线修改 `.cu`/`.cuh`/`.cpp` 或进行循环重编调试。**
   - All `.cu`/`.cuh`/`.cpp` edits, static checks, CPU contract tests, and `local_preflight.py` (**7/7**) MUST complete locally before running `bayes gear restart <OPENBAYES_WORKSPACE_ID> -f`.
   - If a remote build, `cuobjdump` gate, `compute-sanitizer`, or test fails, **immediately** run `bayes gear stop <OPENBAYES_WORKSPACE_ID>` (verify `CANCELLED`) and fix locally — never iterate on `.cu`/`.cuh`/`.cpp` over SSH on a running instance.

4. **Persistent `/output/train` Triton & CUDA Build Cache Paths**:
   - Every OpenBayes remote run template MUST persist Triton and CUDA extension caches under `/output/train` so restarts never trigger cold recompilation:
     ```bash
     mkdir -p /output/train/.triton_cache /output/train/speed/build
     export TRITON_CACHE_DIR=/output/train/.triton_cache
     export GDN2_CUDA_BUILD_DIR=/output/train/speed/build
     export GDN2_INTRACARD_CP_BUILD_DIR=/output/train/speed/build
     export PYTHONPATH=/output/train:/output/train/speed/overlays/fla:/output/train/fla
     ```
   - Never wipe `/output/train/.triton_cache` or `/root/.triton/cache` during iteration; prune only cache subdirs matching modified Triton kernel symbols, and isolate legacy/control runs in `TRITON_CACHE_DIR=/tmp/...` so legacy cubins never pollute the active cache.

5. **`sm_120a` CTA SMEM Overhead, Dynamic SMEM & CUDA 12.9 SROA Rules**:
   - **Blackwell `+1,024 B` CTA SMEM overhead**: `cuobjdump -res-usage` adds `+1,024 B` to static SMEM on `sm_120a`. Keep static `__shared__` bytes **`<= 48,128 B`** for 48 KiB ceilings (`cuobjdump SHARED <= 49,152 B`, 2 CTAs/SM) and **`<= 31,744 B`** for 32 KiB ceilings (`cuobjdump SHARED <= 32,768 B`, 3 CTAs/SM).
   - **Opt-in `> 48,128 B` SMEM kernels (1 CTA/SM)**: Any kernel exceeding `48,128 B` SMEM MUST use `extern __shared__ uint4 smem_raw_u4[];` (natively 16B-aligned and compatible with `nvcc`/CUDA 12.9, which rejects `alignas(16)` on incomplete `extern __shared__` arrays) plus `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes)` before launch (keeping dynamic SMEM `<= 98,816 B` so `+1,024 B <= 101,376 B`). Never declare static `__shared__` arrays exceeding `48,128 B`.
   - **Static C++/CUDA invariants (`speed/src/gdn2_cuda/*.{cu,cuh,cpp}` & `speed/src/gdn2_intracard_cp/*.{cu,cuh,cpp}`)**: Every static `__shared__` declaration MUST carry `alignas(16)` (and `extern __shared__` MUST use `uint4`/`float4`/`int4` or `__align__(16)`), kernels MUST carry `__launch_bounds__(...)`, and zero `cudaDeviceSynchronize()` calls may exist.
   - **Preserve CUDA 12.9 SROA (`0 B` stack, `0` spills, `0` LOCAL)**: Never take the address of local structs/arrays/variables (`&local_var`) in CUDA C++ device code. Use value-returning helpers (`make_uint2`, `make_uint4`, `bf16x2_u32_to_f32x2`, value-passing / `float (&arr)[N]`) so all locals stay in registers.

6. **Mandatory 1-Command Local Pre-Flight (7/7 Green Before Any Remote Upload)**:
   ```bash
   python3 .agents/skills/colab-gpu-ops/scripts/local_preflight.py
   ```
   (Pass `--drivers <remote_driver.py ...>` when using standalone remote driver scripts.) This single gate enforces `git diff --check`, `py_compile`, driver + embedded worker AST/undefined-name lint, overlay/`fla` `cmp -s` mirror sync, `colab_profile_gdn2_landmark.py --dry-run-check`, unified local `pytest -m "cpu or contract" -q`, the `.agents/skills/no-hardcode-kernel-discipline/` audit, CUDA static safety checks (`alignas(16)`, `__launch_bounds__`, zero `cudaDeviceSynchronize()`, zero `&local_var`, static SMEM `<= 48,128 B`), and OpenBayes R1 discipline consistency. Also verify `speed/runtime/bootstrap.py` dual-registry entries (`fixed` and `caller_overrides`), CLI flags against `argparse`, and constructor/`step()` contracts locally before uploading.

7. **5–8 分钟单次开机总时长上限 & Single-Boot RTX 5090 Checklist** (only after `local_preflight.py` passes **7/7**):
   Keep the entire remote session within **5–8 分钟单次开机总时长上限** (`5–8 min single-boot cap`) in one uninterrupted run:
   - **Step 1 — Restart, Sync & One-Line Deps**: Run `bayes gear restart <OPENBAYES_WORKSPACE_ID> -f` and `bayes gear info <OPENBAYES_WORKSPACE_ID>`; note that OpenBayes containers do **not** pre-install `rsync` server by default, so prefer `COPYFILE_DISABLE=1 tar czf - ... | ssh ... 'tar xzf - -C /output/train'` (or `scp`) to cleanly sync files into `/output/train` (and if `rsync` is ever used, always anchor `--exclude '/data/'`); run `python3 -m pip install -q pytest bitsandbytes --upgrade pandas transformers` (restarts preserve `/output/train` and `/output/train/data` while resetting rootfs packages).
   - **Step 2 — Persistent Cache Env + Build & `cuobjdump` Gate**: Set `TRITON_CACHE_DIR=/output/train/.triton_cache`, `GDN2_CUDA_BUILD_DIR=/output/train/speed/build`, `GDN2_INTRACARD_CP_BUILD_DIR=/output/train/speed/build`, keep `GDN2_CUDA_PTXAS_VERBOSE` consistent across Steps 2–5 (toggling `1 <-> 0` invalidates `build.ninja` and triggers a full rebuild), and run `python3 scripts/audit_gdn2_cuobjdump.py --build-extensions --default-phase3-targets` (which invokes `cuobjdump -res-usage` **once per `.so` file** under `/output/train/speed/build/*/*.so`, prints raw output on parse failure, and verifies `0 B` stack, `0` spills, `0` LOCAL, and `sm_120a` SMEM ceilings). (Optional single-boot preamble: Python-only `sm120.csv` timing calibration — zero `.cu` edits/rebuilds.)
   - **Step 3 — Targeted `pytest` + Direct `compute-sanitizer`**: Run targeted `pytest tests/kernels/gdn2/ tests/integration/test_block_fwd_bwd.py -q` (per `.agents/rules/unified-independent-testing.md`; GDN-2 Phase 2/3 block CUDA tests live in `tests/integration/test_block_fwd_bwd.py`, not `test_gdn2_block_cuda.py`), and run `compute-sanitizer` (`--tool memcheck`, `--tool initcheck`, `--tool racecheck` with `--error-exitcode 1`) on minimal `B=1..2, T=64..65` invocations directly against compiled CUDA variants. **Never wrap full `pytest` in `compute-sanitizer`.**
   - **Step 4 — 1-Step Real-Model `runtime_counters` Smoke Check**: Before full `--real-data` E2E, run a 1-step real-model forward+backward smoke check (`checkpoint_mode="block"`, covering strided slicing, `GDN2_REQUIRE_CUDA_*=1`) proving modified/new kernels achieve `hits > 0, fallback == 0`.
   - **Step 5 — `--real-data` E2E, Download & Immediate Teardown (`CANCELLED`)**: Run `colab_profile_gdn2_landmark.py --suite e2e ... --real-data --json-out runs/...`, download JSON/logs/`sm120.csv` into local `runs/`, immediately run `bayes gear stop <OPENBAYES_WORKSPACE_ID>`, and verify `CANCELLED` via `bayes gear info <OPENBAYES_WORKSPACE_ID>` (or `bayes gear status` with no positional job ID).

8. **Strict Debug Isolation & Print-Before-Assert**:
   - When fixing a single failing gate or kernel, stop OpenBayes first, fix locally, pass `local_preflight.py` (7/7), and run **only** the targeted check before running the full targeted verification + E2E **once** after isolated paths are green.
   - Every remote verification, sweep, or diagnostic script must print and save all measured metrics / failing kernels / JSON artifacts **before** running `assert` statements (or collect all failures in one pass before raising).

9. **Clock-Normalized A/B Comparison & Production-Faithful Parity Harnesses**:
   - Always report **both raw `tok/s` and SM-clock-normalized `tok/s`** (`raw_tok_s * (ref_mhz / sm_clock_mean_mhz)`) alongside `sm_clock_mhz.mean`, `temp_c`, and `power_w`. Pre-compile candidates and use interleaved rounds for micro-benchmarks.
   - Multi-step FP8/BF16 parity tests must replicate `train.py`'s exact loss/grad scaling (`reduction="sum"`, divide every `p.grad` by total valid tokens before clipping, and wrap forward in `torch.amp.autocast("cuda", dtype=torch.bfloat16)`); compute large-vector cosine similarity in **`float64`**. Differential baselines must isolate **only** the new optimization wave's flags.

10. **Explicit-Request Fallback Only (Modal L40S `sm_89` & Google Colab `colab_cli`)**:
    - Use Modal or Colab **only** when explicitly requested by the user.
    - **Modal**: Prefix every `modal` command with `HTTPS_PROXY=<PROXY_URL> HTTP_PROXY=<PROXY_URL>` when a local proxy is required, mount a persistent Triton Volume, keep changing tarballs/drivers at the end, and verify `modal app list` shows `0` active tasks on exit.
    - **Colab**: Never chain `colab upload && colab exec`; invoke remote drivers via `.agents/skills/colab-gpu-ops/scripts/colab_exec_safe.py --restart-first` with a 20s heartbeat, upload untracked `fla/fla` up front, run in fresh `subprocess.Popen` processes, and run `colab stop -s <id> && colab sessions` on exit (leaving unrelated `[?]` sessions untouched).
