---
name: colab-gpu-ops
description: >-
  Fast, hang-proof, low-CU operational runbook for running GPU micro-benchmarks,
  Gate 1/3 kernel tests, mutation self-checks, and E2E profiling on Google Colab
  via `colab_cli`. Use whenever creating, uploading to, executing on, or stopping
  a Colab GPU session so total GPU hold time stays ~15-20 minutes with zero
  WebSocket hangs and zero wasted Triton cache recompilations.
---

# Colab GPU Fast & Hang-Proof Operations

Follow these 6 mandatory procedures whenever using `colab_cli` (`colab new/upload/exec/download/stop`) for GPU verification or benchmarking. Target total GPU hold time: **15-20 minutes** per optimization wave.

## 1. Author & Verify Locally Before Starting a GPU Session

- Complete code analysis, kernel/test drafting, `python3 -m py_compile`, `git diff --check`, and CPU Gate 0 locally **before** calling `colab new`.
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

## 4. Fast Targeted Iteration First; Single Cache-Clear Final Sweep

Clearing `~/.triton/cache` forces full recompilation of all GDN-2 + MLA + FLA kernels (~3.5-4.0 minutes every time).

- **During debugging / iteration**: Do **NOT** clear `~/.triton/cache` and do **NOT** re-run the entire test file. Run only the specific target function (e.g., `test_gate1_gpu_wave4_mla_fused_pipeline_parity`, ~25s) via `importlib.util.spec_from_file_location` on `/content/train/tests/test_spill_norm_muon_fixes.py` (which also avoids `/content/train/fla/tests` shadowing `/content/train/tests`).
- **Final delivery run (once everything passes)**: Clear `~/.triton/cache` **once** before the final full Gate 0/1/3 + mutation self-checks + `test_fused_chunked_ce.py`, and **once** before the final `--real-data` `colab_profile_gdn2_landmark.py` E2E capture so the cubin spill audit is 100% fresh (~14 min total).

## 5. Eliminating Thermal / Power-Cap Noise in Micro-Benchmarks

Power-capped GPUs (such as NVIDIA L4 72W `SwPowerCap`) temporarily boost ~30% higher right after Triton JIT compilation pauses, making newly compiled kernels look falsely faster.

- Pre-compile **all** A/B candidate kernels in a warmup loop **before** timing starts.
- Pre-warm the GPU to steady-state TDP clock, then run **>=5 bidirectional interleaved rounds** (`A, B, C` then `C, B, A`), recording `nvidia-smi --query-gpu=clocks.sm` per round and comparing median steady-state latency / `TF/GHz`.

## 6. Immediate Teardown & Usage Verification

Immediately after downloading outputs (`runs/*.json`, traces, logs):

```bash
colab stop -s <session> && colab sessions && colab usage
```

- Only stop the session you created (leave any unrelated `[?]` user sessions untouched).
- Confirm your session is terminated and report exact CU delta / hold time if asked.
