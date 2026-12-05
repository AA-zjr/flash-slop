---
description: Mandatory Colab GPU time-saving, anti-hang, and cache-hygiene discipline.
---

# Colab GPU Operational Discipline

Whenever running GPU work on Colab via `colab_cli`, read `.agents/skills/colab-gpu-ops/SKILL.md` and strictly obey these 5 rules:

1. **Draft locally first (target <=15-20 min total GPU hold)**: Finish code/test edits, `py_compile`, and CPU Gate 0 before calling `colab new`. Never leave a GPU session idling while writing code for >3 min.
2. **Never hang on `colab exec` after `colab upload`**: Never chain `colab upload && colab exec`. Always run remote drivers through `.agents/skills/colab-gpu-ops/scripts/colab_exec_safe.py --restart-first` (auto-catches `Connection was lost.` in <2s, restarts kernel, and retries) with a 20s heartbeat inside long remote scripts.
3. **Upload `fla/fla` up front & run in fresh subprocesses**: Include untracked `fla/fla` in initial setup, and run updated repo code via `subprocess.Popen([sys.executable, ...])` (never rely on persistent Jupyter kernel module imports). Load test modules via `importlib.util.spec_from_file_location` to prevent `fla/tests` shadowing `tests/`.
4. **Iterate narrowly, clear `~/.triton/cache` only for the final sweep**: During debugging, run only the affected module/test (~25s) without wiping unrelated Triton cache. Clear `~/.triton/cache` only once before final Gate 0/1/3 and once before final `--real-data` E2E.
5. **Pre-compile + interleave A/B & stop immediately**: Pre-compile all benchmark candidates and run >=5 bidirectional interleaved steady-state rounds with SM clock logging. Immediately run `colab stop -s <session>` after downloading artifacts (without touching unrelated `[?]` sessions).
