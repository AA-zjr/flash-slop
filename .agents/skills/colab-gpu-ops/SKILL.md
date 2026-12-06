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

Complete **all** of these checks locally before launching Colab or Modal — every missed check costs a 2-6 minute remote round-trip:

- **Syntax, diff, mirror & registry**:
  ```bash
  python3 -m py_compile <modified_files>
  git diff --check
  cmp -s speed/overlays/fla/fla/ops/gdn2/chunk_intra.py fla/fla/ops/gdn2/chunk_intra.py
  ```
  Verify every new env var is registered in **both** `fixed` and `caller_overrides` in `speed/runtime/bootstrap.py`.
- **CLI flag validation on remote driver scripts**: Before launching any remote driver that invokes `colab_profile_gdn2_landmark.py` or `train.py`, verify every flag name against the actual `argparse` definition (e.g., `--suite e2e --json-out`, NOT `--mode e2e --out`). Run `python3 -c` or inspect `add_argument(...)` lines directly — takes 1 second and prevents an entire wasted container run.
- **Constructor & runtime-contract audit**: Before wiring any existing optimizer/wrapper into a benchmark or training path (e.g., `R17PinnedHostMuon`), read both `__init__` and `step()` / `_ensure_storage()` completely to check flat-vs-dict `params`, required `param_groups[0]` metadata (`role`, `base_lr`), and device-capability guards (`SM80+` vs `SM120`).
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

## 4. Fast Targeted Iteration First (20-30s/Round); Collect-All Audits; Full Suite ONCE

Running the full 21-test suite (`tests/test_spill_norm_muon_fixes.py`) takes **5-6.5 minutes** (including ~60s of `torch.compile` recompilation), and wiping `~/.triton/cache` adds another **3.5-4.0 minutes**.

- **During debugging / iteration (MANDATORY)**:
  - **Never** re-run the entire 21-test file just to check 1-2 changed functions or a kernel spill fix.
  - Filter directly with `--only`:
    ```bash
    python3 -u tests/test_spill_norm_muon_fixes.py --only turbo_muon
    python3 -u tests/test_spill_norm_muon_fixes.py --only mla_fused,kernel_ledger
    ```
    (Or load a single function via `importlib.util.spec_from_file_location` on `/content/train/tests/test_spill_norm_muon_fixes.py` to avoid `/content/train/fla/tests` shadowing `/content/train/tests`.)
  - **Prune only modified kernels** from the Triton cache (delete only cache subdirs whose `.json` matches the modified kernel symbol) so unchanged cubins stay warm while modified kernels recompile cleanly for spill audits.
  - **Collect-all diagnostics**: Always print **all** failing/spilled kernels or sweep configs in a single pass before raising. Never fix 3 spilled kernels across 3 serial 6-minute runs when 1 pass lists all 3.
- **Final delivery run (ONCE, only after targeted probes are 100% green)**:
  - Prune modified-kernel cubins (or clear cache once on version change), then run the **complete** Gate 0/1/3 suite + dual mutation self-checks + `--real-data` `colab_profile_gdn2_landmark.py` E2E capture in **one container run** (~15-18 min total).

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
