## Summary
<!-- Briefly describe the root cause, what changed, and which modules were touched. English or Chinese are both fine. -->

## Contribution Tier (see `CONTRIBUTING.md`)
- [ ] **L1** Docs, tests, CI / tooling scripts, logging, or CLI ergonomics
- [ ] **L2** Training runtime, data pipeline, DDP / resume, or non-kernel bug fix
- [ ] **L3** CUDA / Triton / FP8 / optimizer kernel or precision change
- [ ] **L4** Architecture, checkpoint schema, or default recipe change (linked Issue: `#`)

## Contract & Compatibility Impact
<!-- Write "None" if unaffected -->
- New/changed env vars (registered in both `fixed` and `caller_overrides` in `speed/runtime/bootstrap.py`):
- CLI / checkpoint schema / `metrics.jsonl` impact:

## Local & Automated Verification
- [ ] `python3 scripts/ci_hygiene.py`
- [ ] `python3 .agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py speed/gdn2 speed/overlays speed/model speed/mla speed/fp8 speed/optim speed/loss speed/rmsnorm speed/runtime`
- [ ] `PYTHONPATH=.:speed/overlays/fla python3 bench.py --dry-run-check`
- [ ] `PYTHONPATH=.:speed/overlays/fla python3 -m pytest -m "cpu or contract" -v`
- [ ] For new tests: 1-line Mutation Self-Check confirmed the test catches the reverted fix

<!-- Paste pass/fail summary; for L2/L3, note the exact mutation tested -->

### GPU Verification Status (check one)
- [ ] Not a GPU-hot change (N/A)
- [ ] Verified on CUDA hardware (fwd/bwd parity + before/after `bench.py` with GPU model, power, clock, and temp):
- [ ] CPU CI only (no `sm_120` GPU available; needs maintainer hardware verification)

## Maintainer Merge Checklist
- [ ] GitHub Actions `CPU CI` is green with no silent fallbacks, loosened tolerances, or leaked binaries/secrets
- [ ] GPU-hot changes verified on real hardware with no numerical or performance regression
