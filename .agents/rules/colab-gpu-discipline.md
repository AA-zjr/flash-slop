---
description: Mandatory Colab & Modal GPU time-saving, fast targeted iteration, pre-flight validation, and cache-hygiene discipline.
---

# Remote GPU Operational Discipline (Colab & Modal)

Whenever running GPU work on Google Colab (`colab_cli`) or Modal (`modal`), read `.agents/skills/colab-gpu-ops/SKILL.md` and strictly obey these 8 rules (target **<=15-20 min** total GPU hold time per wave):

1. **Mandatory 1-command local pre-flight before touching any remote GPU**: Always run:
   ```bash
   python3 .agents/skills/colab-gpu-ops/scripts/local_preflight.py --drivers <remote_driver.py ...>
   ```
   This single gate checks `git diff --check`, `py_compile`, **AST syntax + undefined-name checks on both driver scripts and embedded Python worker strings (`WORKER_SCRIPT` / `DIAG_WORKER`)**, overlay/`fla` `cmp -s` mirror sync, `colab_profile_gdn2_landmark.py --dry-run-check`, and **all CPU `Gate 0` tests (`tests/test_spill_norm_muon_fixes.py --only gate0_`, via auto-discovered local PyTorch `/usr/local/bin/python3`)**. Also audit CLI flags (`--help` / `argparse`), `bootstrap.py` dual-registry entries, and constructor/`step()` contracts before starting any GPU run. Never discover a `NameError`, static config violation, `state_dict` mismatch, or typoed CLI flag on a remote GPU container.
2. **Strict isolation during debugging — never re-run already-passed suites**: When fixing a single failing gate (e.g., Check B, a kernel sweep, or 1-2 unit tests), execute **only** that 20-60s target (`tests/test_spill_norm_muon_fixes.py --only <name>`, a focused micro-probe, or `skip_0a=True` in unified Modal scripts when repo code is unchanged). Never re-run already-passing multi-minute suites (`Check 0`, `Check A`, or the full 21-test file) while iterating; run the complete final verification + dual mutation self-checks + E2E **once** after all isolated paths are green.
3. **Collect-all diagnostics & print/save metrics BEFORE `assert`**: Every remote verification, sweep, or diagnostic script must print and write all measured metrics / failing kernels / JSON artifacts **before** running `assert` statements (or collect all failures in one pass before raising). Never fail-fast before printing telemetry and force another GPU container launch just to see the numbers.
4. **Targeted Triton cache pruning only**: Never wipe all of `~/.triton/cache` or `/root/.triton/cache` during iteration (costs ~3.5-4 min of recompilation every time). On Modal or Colab, prune **only** cache subdirs matching modified kernel names before auditing; isolate debug/control Triton caches in `/tmp/...` when comparing against baseline flags so legacy kernels never pollute the final E2E spill audit.
5. **Colab anti-hang & Modal proxy hygiene**:
   - **Colab**: Never chain `colab upload && colab exec`. Always run remote drivers through `.agents/skills/colab-gpu-ops/scripts/colab_exec_safe.py --restart-first` with a 20s heartbeat, uploading untracked `fla/fla` up front and running code in fresh `subprocess.Popen` processes.
   - **Modal**: Always prefix every `modal` command with `HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890` (macOS proxy), mount a persistent Triton Volume, and keep changing tarballs/drivers as final `add_local_file` layers so cached images boot in seconds.
6. **Clock-normalized A/B comparison on power-capped GPUs**: On TDP-throttled GPUs (e.g., L4 72W / L40S 350W `SwPowerCap`), pre-compile all candidates, run interleaved rounds for micro-benchmarks, and always report **both raw `tok/s` and SM-clock-normalized `tok/s`** alongside `sm_clock_mhz.mean` and `temp_c`.
7. **Immediate teardown & zero-leak verification**: Stop Colab sessions immediately (`colab stop -s <id> && colab sessions`, leaving unrelated `[?]` sessions untouched) and verify Modal with `HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 modal app list` showing `0` active tasks.
8. **Production-faithful parity harnesses & exact `float64` metrics**:
   - Multi-step FP8/BF16 parity tests must replicate `train.py`'s exact loss/grad scaling (`reduction="sum"`, divide every `p.grad` by total valid tokens before clipping, and wrap forward in `torch.amp.autocast("cuda", dtype=torch.bfloat16)`); never use unscaled `mean / grad_accum` loss that underflows Step-0 `DelayedScaling` E5M2 gradients.
   - Always compute large-vector cosine similarity in **`float64`** (`torch.dot(a.double(), b.double()) / (a.double().norm() * b.double().norm())`), never PyTorch CPU `float32 F.cosine_similarity` (which suffers accumulation drift > `1.0` on multi-million-element parameter/gradient vectors).
   - Differential baselines must isolate **only** the new optimization wave's flags (never accidentally disable pre-existing wave features such as Wave 9C `GDN2_FUSED_FWD_INTRA_WY=1`).
