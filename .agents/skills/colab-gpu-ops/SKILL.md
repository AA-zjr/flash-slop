---
name: colab-gpu-ops
description: >-
  Fast, hang-proof, low-CU operational runbook for running GPU micro-benchmarks,
  Gate 1/3 kernel tests, mutation self-checks, and E2E profiling on Google Colab
  (`colab_cli`) and Modal (`modal`). Use whenever creating, uploading to,
  executing on, or stopping a remote GPU session so total GPU time stays
  ~15-20 minutes with zero wasted full-suite re-runs, zero CLI-typo rounds,
  zero WebSocket hangs, and zero unnecessary Triton cache recompilations.
---

# Remote GPU Fast & Hang-Proof Operations (Colab & Modal)

Follow these mandatory procedures whenever using `colab_cli` or `modal` for GPU verification or benchmarking. Target total GPU time: **15-20 minutes** per optimization wave (1-2 targeted debug probes + 1 clean final verification & E2E run).

## 1. Full Local Pre-Flight Before Starting Any Remote GPU Run

Run the unified 1-command pre-flight script locally before launching Colab or Modal — every missed local check costs a 2-6 minute remote GPU round-trip:

```bash
python3 .agents/skills/colab-gpu-ops/scripts/local_preflight.py \
    --drivers /path/to/remote_driver.py
```

`local_preflight.py` enforces **all** of the following in ~5 seconds with zero GPU cost:
- **`git diff --check`** and **`py_compile`** across modified tracked `.py` files plus all `--drivers` scripts.
- **AST syntax + scope-aware undefined-name lint** on both `--drivers` files and embedded Python worker string constants (`WORKER_SCRIPT`, `DIAG_WORKER`, `REMOTE_SCRIPT`, etc.) so missing imports (`NameError: name 'Path' is not defined`) or typos never fail after minutes of remote GPU work.
- **Overlay ↔ bundled `fla/` mirror check (`cmp -s`)** whenever files under `speed/overlays/fla/fla/...` (or matching overlaid files in `fla/fla/...`) are edited.
- **`colab_profile_gdn2_landmark.py --dry-run-check`** (verifies pure-Python profiler imports, overlay precedence, and diagnosis rules).
- **Local CPU `Gate 0` tests (`tests/test_spill_norm_muon_fixes.py --only gate0_`)** using an auto-discovered local PyTorch Python binary (e.g., `/usr/local/bin/python3`), immediately catching static Triton config regexes, `state_dict` drift, and CPU parity regressions before upload.

In addition, before starting a remote run:
- **Env registry**: Verify every new env var is registered in **both** `fixed` and `caller_overrides` in `speed/runtime/bootstrap.py`.
- **CLI flag validation on remote driver scripts**: Verify every CLI flag name against the actual `argparse` definition (`--suite e2e --json-out`, NOT `--mode e2e --out`).
- **Constructor & runtime-contract audit**: Read `__init__` and `step()` / `_ensure_storage()` completely on any modified wrapper/optimizer to confirm param-group keys (`role`, `base_lr`) and capability guards.
- Never keep a Colab GPU session sitting idle while designing or editing code for >3 minutes; prepare the full batch of candidate scripts or edits first, then burst-run on GPU.

## 2. One-Shot Complete Initial Upload (Include Untracked `fla/fla`)

- Always bundle both git `HEAD` and untracked `/fla/fla` up front so tests never fail mid-run on missing `/content/train/fla/fla/...`:
  ```bash
  git archive --format=tar.gz -o /tmp/train_head.tar.gz HEAD
  tar --exclude='__pycache__' --exclude='*.pyc' -czf /tmp/fla_pkg.tar.gz fla/fla
  ```
- Upload both archives first, extract into `/content/train`, and remember `PYTHONPATH="/content/train:/content/train/speed/overlays/fla:/content/train/fla"`.

## 3. Never Chain `upload && exec` — Always Use the Fail-Fast Watchdog

`colab_cli` frequently hits `RuntimeError: Connection was lost.` right after `colab upload` and then **hangs indefinitely** until the outer tool timeout fires.

- **Never** run `colab upload ... && colab exec ...` directly.
- Always invoke remote drivers through [colab_exec_safe.py](./scripts/colab_exec_safe.py):
  ```bash
  python3 -u .agents/skills/colab-gpu-ops/scripts/colab_exec_safe.py \
      -s <session> -f /path/to/remote_driver.py --restart-first
  ```
  - `--restart-first` runs `colab restart-kernel -s <session>` + `sleep 4` right after uploads.
  - The watchdog aborts within 1 second on `Connection was lost.` / `SSLEOFError` / `MaxRetryError` (or 35s with no initial output), restarts the kernel, and retries automatically.
- Inside every multi-minute remote driver script:
  - Spawn a **20-second heartbeat thread** printing `[heartbeat Ns]` with `flush=True` so the WebSocket never idles out.
  - Tee output to `/content/<run>.log` so logs survive any client disconnect.
  - Always launch target scripts in a **fresh `subprocess.Popen([sys.executable, "-u", ...])`** so stale modules cached in the persistent Jupyter kernel are never executed after re-uploads.

## 4. Fast Targeted Iteration First (20-60s/Round); Print-Before-Assert; Full Suite ONCE

Running the full 21-test suite (`tests/test_spill_norm_muon_fixes.py`) takes **5-6.5 minutes** (including ~60s of `torch.compile` recompilation), and wiping `~/.triton/cache` adds another **3.5-4.0 minutes**.

- **During debugging / iteration (MANDATORY)**:
  - **Strict gate isolation**: When fixing 1 failing gate (e.g., Check B `Gate 2`, 1 kernel spill, or 1 unit test), run **only** that 20-60s target (e.g., `--only turbo_muon` or `skip_0a=True` when repo code is unchanged). **Never** bundle already-passed `Check 0` / `Check A` (~4 min) or the full 21-test suite ahead of an unverified test edit.
  - Filter directly with `--only`:
    ```bash
    python3 -u tests/test_spill_norm_muon_fixes.py --only turbo_muon
    python3 -u tests/test_spill_norm_muon_fixes.py --only mla_fused,kernel_ledger
    ```
    (Or load a single function via `importlib.util.spec_from_file_location` on `/content/train/tests/test_spill_norm_muon_fixes.py` to avoid `/content/train/fla/tests` shadowing `/content/train/tests`.)
  - **Print & save metrics BEFORE `assert`**: Inside every remote diagnostic or verification script, print the summary JSON line and write output artifacts **before** executing `assert` statements so a single assertion failure never forces an extra GPU run just to inspect the measured values.
  - **Production-faithful FP8/BF16 parity harnesses**:
    - Replicate `train.py` scaling: `loss = F.cross_entropy(..., reduction="sum")`, divide every `p.grad` by total valid tokens before `clip_grad_norm_`, and wrap forward in `torch.amp.autocast("cuda", dtype=torch.bfloat16)` + `te_fp8_autocast_context()` — unscaled `mean / grad_accum` losses underflow Step-0 `DelayedScaling` E5M2 gradients (`~4.9e-6 < 2^-16`).
    - Compute parameter/gradient vector cosines in **`float64`** (`torch.dot(a.double(), b.double()) / (a.double().norm() * b.double().norm())`), avoiding PyTorch CPU `float32 F.cosine_similarity` accumulation drift (`> 1.0`).
    - Ensure optimization ON-vs-OFF controls only toggle flags added by the current wave (and run legacy controls in an isolated `TRITON_CACHE_DIR=/tmp/...` so legacy cubins never pollute `/root/.triton/cache`).
  - **Prune only modified kernels** from the Triton cache (delete only cache subdirs whose `.json` matches the modified kernel symbol) so unchanged cubins stay warm while modified kernels recompile cleanly for spill audits.
  - **Collect-all diagnostics**: Always print **all** failing/spilled kernels or sweep configs in a single pass before raising. Never fix 3 spilled kernels across 3 serial 6-minute runs when 1 pass lists all 3.
- **Final delivery run (ONCE, only after all targeted gates are 100% green)**:
  - Prune modified-kernel cubins (or clear cache once on version change), then run the **complete** Gate 0/1/2/3 suite + dual mutation self-checks + `--real-data` `colab_profile_gdn2_landmark.py` E2E capture cleanly to completion.

## 5. Eliminating Thermal / Power-Cap Noise in Micro-Benchmarks & E2E

Power-capped GPUs (such as NVIDIA L4 72W `SwPowerCap`) temporarily boost ~15-30% higher right after compilation pauses or when cool (`~1140 MHz` @ `50°C` vs `~993-1024 MHz` @ `76-79°C`), making earlier runs look falsely faster.

- **Micro-benchmarks**: Pre-compile **all** A/B candidate kernels in a warmup loop **before** timing starts, warm to steady-state TDP clock, and run **>=5 bidirectional interleaved rounds** (`A, B, C` then `C, B, A`), recording `nvidia-smi --query-gpu=clocks.sm` per round.
- **E2E A/B runs**: Always report **both raw `tok/s`** and **SM-clock-normalized `tok/s = raw_tok_s * (ref_mhz / sm_clock_mean_mhz)`** alongside `sm_clock_mhz.mean`, `temp_c`, and `power_w`.

## 6. Modal GPU Fast-Ops Runbook (Fallback / Primary When Colab 503s)

When Google Colab returns `503 Service Unavailable` or fast burst L4/H100 runs are needed:

- **Proxy (macOS local environment)**: Always prefix every `modal` CLI command with:
  ```bash
  HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 modal ...
  ```
- **Cached image + persistent Triton Volume**: Keep OS/PyTorch/deps (`nvidia/cuda:12.8.1-devel-ubuntu22.04`, `torch>=2.8.0`, `bitsandbytes`, `apple/ml-cross-entropy`, `msgpack`) fixed at the top of `modal.Image` and mount `modal.Volume.from_name("train-fg-triton36-cache", create_if_missing=True)` at `/root/.triton/cache` (calling `triton_vol.commit()` before return). Put changing `/tmp/train_fg.tar.gz`, `/tmp/fla_pkg.tar.gz`, `/tmp/data_pkg.tar.gz`, and driver scripts at the end via `.add_local_file(...)` so container boot takes ~4-10 seconds.
- **Repack cleanly on macOS**: Always prefix `tar` with `COPYFILE_DISABLE=1` (`COPYFILE_DISABLE=1 git ls-files -z | xargs -0 tar -czf /tmp/train_fg.tar.gz`).
- **Auto-teardown verification**: Modal containers terminate on function return, but always verify zero active containers at the end:
  ```bash
  HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 modal app list
  ```

## 7. Immediate Teardown & Usage Verification (Colab & Modal)

- **Colab**: Immediately after downloading outputs (`runs/*.json`, traces, logs):
  ```bash
  colab stop -s <session> && colab sessions && colab usage
  ```
  Only stop the session you created (leave any unrelated `[?]` user sessions untouched).
- **Modal**: Confirm `modal app list` shows `0` running tasks across all apps.
