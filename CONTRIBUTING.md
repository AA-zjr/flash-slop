# Contributing

[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING.zh-CN.md)

Thanks for your interest in contributing to **Flash Slop**. This repo focuses on hybrid LLM training for NVIDIA Blackwell (`sm_120a`, e.g., RTX 5090 / RTX PRO 6000 Blackwell). Maintainer time is limited, so every PR should be tightly scoped, honestly verified, and easy to review.

AI-assisted PRs (Codex, Claude Code, Cursor, Antigravity, Gemini CLI, etc.) are welcome — have your agent read [AGENTS.md](AGENTS.md) in full before touching code.

---

## Contribution Tiers

Changes are grouped into four tiers based on risk and verification scope. Please tag the matching tier in your PR:

| Tier | Scope | Issue First? | Minimum Verification |
|---|---|---|---|
| **L1 Docs & Tooling** | Docs, comment cleanup, tests, CI/profiling scripts, logging or CLI ergonomics | No | All local CPU CI checks pass |
| **L2 Runtime & Fixes** | Non-kernel fixes in `train.py`, `speed/runtime/`, `speed/data/`, `speed/checkpoint/`, `speed/model/`, memory planning, DDP, or resume | No | All CPU CI checks + regression unit test (with 1-line Mutation Self-Check proving the test fails if the fix is reverted) |
| **L3 Kernels & Precision** | CUDA (`speed/src/`), Triton (`speed/overlays/fla/`), and `speed/{gdn2,mla,fp8,loss,optim,rmsnorm}/` kernel fusions, FP8 recovery, or optimizer changes | Recommended (for large diffs) | All CPU CI checks (incl. CUDA static safety & zero-hardcode audit) + dirty-input fwd/bwd numerical parity vs native ref; speedup claims require before/after `bench.py` numbers (GPU model, power, clock, temp) |
| **L4 Architecture & Recipes** | New attention/loop architectures, checkpoint schema changes, or default training recipe changes | **Required** | Align scope and maintenance cost in an Issue before writing code |

> You do **not** need an `sm_120` GPU to submit an L2/L3 fix or optimization, but you **must explicitly state in the PR that only CPU CI ran and GPU verification is pending maintainer review**. Never fabricate or imply unrun GPU results.

---

## Submission Workflow

1. **Branch cleanly**
   - Branch from up-to-date `main`. Keep each PR focused on one issue or optimization — no drive-by reformatting or unrelated refactors.
   - For **L4** changes, open an Issue first using the L4 proposal template.

2. **Follow repo invariants**
   - Obey the rules in [AGENTS.md](AGENTS.md):
     - Register every new/renamed env flag in **both** `fixed` and `caller_overrides` in `speed/runtime/bootstrap.py`.
     - Use `log_rank0()` / `log_verbose()` from `speed.runtime.logging` instead of raw `print()` for informational logs.
     - Keep `REQUIRE_*=1` contracts fail-closed — no silent fallbacks.
     - Tag every new pytest test with an existing marker from `pyproject.toml` (`cpu`, `contract`, `gpu`, etc.).

3. **Run mandatory local checks**
   These four commands mirror [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and must pass before opening a PR:

   ```bash
   # 1. License, binary/size guard, secret scan, all-CUDA static safety, full py_compile, git diff --check
   python3 scripts/ci_hygiene.py

   # 2. Zero-hardcode & kernel-discipline AST audit
   python3 .agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py \
     speed/gdn2 speed/overlays speed/model speed/mla speed/fp8 speed/optim speed/loss speed/rmsnorm speed/runtime

   # 3. Zero-GPU profiler dry-run self-check
   PYTHONPATH=.:speed/overlays/fla python3 bench.py --dry-run-check

   # 4. Full test collection (strict markers) & CPU/contract suite
   PYTHONPATH=.:speed/overlays/fla python3 -m pytest --collect-only -q
   PYTHONPATH=.:speed/overlays/fla python3 -m pytest -m "cpu or contract" -v
   ```

4. **Open the PR**
   - Verify `git status` has no stray datasets, checkpoints, logs, local cloud configs, or secrets.
   - Fill out [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) (English or Chinese are both fine) with root cause, tier (L1–L4), exact verification results, and contract impacts.
   - Wait for GitHub Actions `CPU CI` to go green; GPU-hot PRs are merged after maintainer verification on real hardware.

---

## Automatic Rejection Criteria

- Loosening test tolerances, deleting failing assertions, or mocking away the code under test to pass CI.
- Fabricating unrun GPU numerical parity or benchmark numbers.
- Re-enabling legacy Sandwich Loop-2 (`LOOP_STEPS > 1`, archived on branch `archive`) on `main`.
- Committing `.pt`, `.safetensors`, `.so`, `.whl`, profiler traces, >5 MiB files, credentials, or private cloud endpoints.

---

## License

Contributions are licensed under the repository's [Apache License 2.0](LICENSE).
