---
name: fail-closed-contract
description: >-
  Enforce fail-closed activation contracts, hit/fallback counters, and
  single-registry environment flags whenever adding, wiring, or modifying
  optimization switches, fast-paths, kernel overlays, or fallback logic. Use to
  prevent silent dead fast-paths, typoed env vars, stale shape gates, and
  misleading startup logs.
---

# Fail-Closed Fast-Path Contract

A large share of performance regressions in this codebase come from
optimizations that were implemented and "enabled" in defaults, yet were
**100% bypassed at runtime** due to env-var typos, missing defaults, stale shape
gates, or incompatible parameter combinations (`lower_bound=-5.0`, `V=65536`,
`LOGICAL_CONTEXT_SIZE=65536`).

Apply all 5 rules whenever touching feature flags, dispatch logic, overlays, or
fallback branches.

## Rule 1: Single Registry for Environment Flags

- Never introduce a bare `os.environ.get("SOME_FLAG")` in an operator/overlay
  without verifying the exact producer key in `_integrated_apply_production_defaults()`
  (and any shared config module).
- When renaming a flag, either migrate all call sites in one commit or support
  the canonical name explicitly and emit a deprecation error on unknown aliases.
- Whenever a default pipeline switches modes (e.g. structured data packing),
  explicitly set every gating parent flag (such as `RAW_DATA_SOURCES="0"`), not
  just child flags (`DATALOADER_NUM_WORKERS="4"`).

## Rule 2: Capability Checks, Not Stale Exact-Shape Gates

- Reject hardcoded legacy shape checks such as `V != 128256` or exact tuple
  matches like `k.shape == (1, 20, 16384, 64)` unless the kernel truly relies on
  a compile-time constant geometry.
- Replace them with mathematical & hardware capability checks: divisibility
  (`V % 128 == 0`, `D % 32 == 0`), dtype, contiguity, explicit feature flags
  (`lower_bound is not None`), and **explicit compute capability guards**:
  - `sm_120` `(12, 0)` only: native NVFP4 (`e2m1x2` + block-16 `e4m3fn`),
    `99 KiB` SMEM ceiling (`num_stages <= 3`). Fail closed if invoked on `sm_90`.
  - `sm_90` `(9, 0)` only: `wgmma` / `setmaxnreg` / Cluster Multicast /
    `> 99 KiB` SMEM (`<= 227 KiB`) pipelines. Fail closed if invoked on `sm_120`.
  - Never conflate `sm_120` (GeForce Blackwell) with `sm_100` (Datacenter
    Blackwell `tcgen05` / TMEM) or `sm_90` (Hopper).
- Never silently guard a fused kernel with `if lower_bound is None:` when
  production sets `lower_bound = -5.0` — implement the bounded branch or fail
  loudly when `REQUIRE_*=1`.
- Never write bare callable truthiness checks (e.g. `elif check_shared_mem:`
  missing `()`) that silently evaluate to `True`.

## Rule 3: Mandatory Hit & Fallback Counters on Every Fast-Path

Every production fast-path (fused kernel, memo cache, replay reuse, CUDA Graph
island, NVFP4 GEMM, overlay dispatch) must maintain lightweight counters:
- `fast_path_hits`: incremented **only inside the actual fast-path execution**;
- `fallback_hits`: incremented whenever a fallback/legacy branch runs, recording
  the exact reason string.

## Rule 4: Fail-Closed Under `REQUIRE_*=1` and Test Modes

- Returning `None` or catching broad `Exception` to fall back to eager/legacy is
  acceptable **only** when the corresponding `REQUIRE_*` flag is `0`.
- When `REQUIRE_*=1` (production contract or CI gate), any unmet condition
  (wrong shape, missing overlay, unsupported `lower_bound`, incompatible TE
  storage view, `inference_only=True` during training) **must raise
  `RuntimeError` with the exact observed values**.
- Never let a default constructor argument (like `inference_only=True`) silently
  route training into a pure-Python fallback.

## Rule 5: Truthful Runtime Telemetry

- Never print static config claims at startup as if they were runtime facts
  (e.g. printing `KDA_memo_cache=24/24` when `scoped_route_calls == 0`).
- Report observed `fast_path_hits / (fast_path_hits + fallback_hits)` after the
  first real step so any 0% hit rate surfaces immediately.

## Verification Checklist

Before finishing any flag/dispatch edit:
1. Grep every new/touched env var name across the entire repo to confirm exact
   producer <-> consumer spelling match.
2. Confirm that running with `REQUIRE_*=1` raises if you deliberately break one
   precondition (e.g., pass wrong dtype or disable the overlay).
3. Confirm in Gate 1 / Gate 2 tests that `fast_path_hits > 0` and
   `fallback_hits == 0` under real production settings (`lower_bound=-5.0`,
   `V=65536`, `HAS_PREFIX=True`, `step >= 2`).
