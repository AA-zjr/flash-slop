---
description: Mandatory Colab & Modal GPU time-saving, fast targeted iteration, pre-flight validation, and cache-hygiene discipline.
---

# Remote GPU Operational Discipline (Colab & Modal)

Whenever running GPU work on Google Colab (`colab_cli`) or Modal (`modal`), read `.agents/skills/colab-gpu-ops/SKILL.md` and strictly obey these 7 rules (target **<=15-20 min** total GPU hold time per wave):

1. **Full local pre-flight before touching any remote GPU**: Finish code/test edits, `python3 -m py_compile`, `git diff --check`, overlay/`fla` `cmp -s` mirror sync, `bootstrap.py` dual-registry check, **CLI flag validation (`--help` / `argparse` check on every command in your remote driver)**, and **full constructor + `step()` invariant audit** (param-group keys like `role`/`base_lr`, device-capability guards like SM120 vs SM80+) before starting a GPU run. Never discover a typoed CLI flag or constructor mismatch after waiting on a remote container.
2. **Iterate narrowly (20-30s/round), run the full 21-test suite ONCE at the end**: Never re-run the full `tests/test_spill_norm_muon_fixes.py` (~5-6.5 min, incl. ~60s `torch.compile`) while debugging 1-2 functions or tuning a kernel config. Always use `python3 tests/test_spill_norm_muon_fixes.py --only <substr>` (or a 20s targeted probe) until every modified path passes, then run the full regression + dual mutation checks + E2E **once** in a single delivery run.
3. **Collect-all diagnostics (never fail-fast on the 1st kernel)**: Kernel spill/register/SMEM audits and config sweeps must collect and print **all** failing kernels or candidate configs in one pass so multiple issues are fixed together in 1 edit instead of N serial 6-minute rounds.
4. **Targeted Triton cache pruning only**: Never wipe all of `~/.triton/cache` or `/root/.triton/cache` during iteration (costs ~3.5-4 min of recompilation every time). On Modal (`train-fg-triton36-cache` Volume) or Colab, prune **only** cache subdirs matching modified kernel names before auditing; do a full wipe only if changing Triton/PyTorch versions.
5. **Colab anti-hang & Modal proxy hygiene**:
   - **Colab**: Never chain `colab upload && colab exec`. Always run remote drivers through `.agents/skills/colab-gpu-ops/scripts/colab_exec_safe.py --restart-first` with a 20s heartbeat, uploading untracked `fla/fla` up front and running code in fresh `subprocess.Popen` processes.
   - **Modal**: Always prefix every `modal` command with `HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890` (macOS proxy), mount the persistent `train-fg-triton36-cache` Volume, and reuse cached base images (keep changing tarballs/drivers as final `add_local_file` layers).
6. **Clock-normalized A/B comparison on power-capped GPUs**: On TDP-throttled GPUs (e.g., L4 72W `SwPowerCap`, drifting `990-1145 MHz`), pre-compile all candidates, run interleaved rounds for micro-benchmarks, and always report **both raw `tok/s` and SM-clock-normalized `tok/s`** alongside `sm_clock_mhz.mean` and `temp_c`.
7. **Immediate teardown & zero-leak verification**: Stop Colab sessions immediately (`colab stop -s <id> && colab sessions`, leaving unrelated `[?]` sessions untouched) and verify Modal with `HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 modal app list` showing `0` active tasks.
