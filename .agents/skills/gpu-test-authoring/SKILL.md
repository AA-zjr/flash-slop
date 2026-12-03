---
name: gpu-test-authoring
description: >-
  Standardized, low-cost, anti-cheating test authoring workflow for GPU kernels,
  custom autograd functions, NVFP4/BF16 modules, and multi-step training state
  machines. Use whenever writing or updating tests, verifying AI-authored
  optimizations, or preventing silent correctness/performance regressions without
  expensive long training runs.
---

# Anti-Cheating GPU Test Authoring

When AI writes both the optimized GPU code and its tests, five failure modes
dominate:
1. **Tautological tests** (copying the buggy formula from the optimized kernel
   into the test as the expected answer, or comparing a module to itself).
2. **Tolerance inflation** (loosening `atol/rtol` whenever a test fails).
3. **Silent fallback pass** (testing a broken env/flag that quietly fell back to
   eager PyTorch while reporting `PASSED`).
4. **Sterile inputs** (testing `eval()`, `no_grad()`, `Step 0`, `lower_bound=None`,
   no `ignore_index`, no `prefix`, clean zeroed memory).
5. **Performance-blind pass** (passing numerical checks while introducing
   zero-skip fake optimizations, extra recomputation, or 10x kernel launches).

Follow this 4-tier gate funnel and the anti-cheating rules below. Reusable
helpers are provided in [gate_templates.py](./resources/gate_templates.py).

## Anti-Cheating Rules (Non-Negotiable)

1. **Role Isolation**:
   - Derive expected outputs and gradients **only** from `native.py` (FP32 /
     eager PyTorch golden reference) or from **Optimization ON vs OFF**
     differential runs. Never copy math from the optimized kernel into tests.
   - A Coder fixing an implementation bug **must never loosen tolerances, mock
     out kernels, or delete assertions** in `tests/` without explicit user
     approval.
2. **Mandatory Mutation Self-Check (Proves the Test Can Actually Fail)**:
   - After a new test passes, temporarily inject **one deliberate 1-line bug**
     into the target optimization (e.g., set `lower_bound=None` in recompute,
     multiply a scale by `1.5`, or flip a fast-path switch off), re-run the test,
     and confirm it **FAILS**. Revert the injected bug and re-run to confirm
     `PASS`.
   - If the test still passes with the injected bug, the test is invalid and
     must be fixed before completion.
3. **Zero Silent Fallbacks**:
   - Enable strict `REQUIRE_*=1` env vars and assert `fast_path_hits > 0` and
     `fallback_hits == 0` inside every optimized test.
4. **Denoise Low-Precision Paths (SM120 NVFP4 & SM90 FP8)**:
   - On `sm_120a` (NVFP4): disable stochastic rounding and fix/seed `amax`
     history when running parity checks so real swizzle/packing bugs cannot hide
     behind quantization noise.
   - On `sm_90a` (Hopper FP8): test long-`K` (`K >= 2048`) reductions against
     FP32 reference to catch WGMMA reduced-precision accumulation drift, and
     verify TMA/cluster paths do not silently fall back to non-TMA paths.
5. **Architecture-Gated Matrix**:
   - Explicitly test capability gating: confirm `sm_120`-only NVFP4 kernels
     fail-closed on `sm_90`, and `sm_90`-only `wgmma`/`>99 KiB` SMEM kernels
     fail-closed on `sm_120`.
   - Set Gate 3 peak VRAM ceilings per target SKU (`32 GiB` on RTX 5090 vs
     `80 / 96 / 141 GiB` on H100/H20/H200).

## 4-Tier Low-Cost Gate Funnel

### Gate 0: Zero-GPU Static & CPU Contract (< 10 sec)
- Verify env-var spelling consistency and fail-closed `REQUIRE_*` behavior.
- Verify frontend fusion / unfused export round-trip (`state_dict` keys +
  bit-exact weights) on CPU with `tiny` geometry.

### Gate 1: Denoised Operator Fwd + Bwd Parity (~1 min, 1 GPU)
For every modified operator (`kda`, `gdn2`, `mla`, `nvfp4_gemm`, `cutce`,
`rmsnorm`, `rope`, `loop`, `optimizer`):
- Run **both** `optimized` and `native` reference in `.train()` mode with
  identical weights and inputs, followed by `.backward()`.
- Compare via `assert_fwd_bwd_parity()` in [gate_templates.py](./resources/gate_templates.py):
  - Forward output(s)
  - All input gradients (`dx`, `dh0`, etc.)
  - All parameter gradients (`dW`, `db`, `d_gamma`, `dA_log`, `dt_bias`)
  - Check **both** relative L2 / cosine similarity and max absolute error.
- **Production Dirty-Input Matrix** (include all applicable conditions):
  - `lower_bound = -5.0` (safe gate ON, not `None`)
  - `ignore_index` masked rows + Landmark positions (for CutCE / loss)
  - `HAS_PREFIX = True` and `NP > 0` (for logical-context KDA / MLA)
  - `step >= 2` (covers `delayed_initialized: False -> True` transition)
  - Allocator `NaN` poisoning via `poison_cuda_allocator()` before the run
    (catches unmasked `torch.empty` reads, dirty upper triangles, and missing
    first-microbatch `wgrad_overwrite`).

### Gate 2: Mini-Train State Machine Stress Test (~2-3 min, 1 GPU)
Instead of running 32 layers x 1000 steps, run **4 layers (3 KDA + 1 MLA) x
4 microbatches x 6 optimizer steps**:
1. **Optimization ON vs OFF Differential**: Same seed and data (SR off): compare
   full optimizations (shared scratchpad, parallel Wgrad, recompute, memo) vs
   conservative baseline (private buffers, single stream, no recompute). Assert
   per-step loss and parameter grad norms match tightly across all 6 steps.
2. **Allocator `NaN` Poisoning**: Run `poison_cuda_allocator()` before Step 0
   and between microbatches; assert zero `NaN`/`Inf` in outputs and gradients.
3. **Checkpoint Save -> Load -> Resume Equivalence**: Compare 6 continuous steps
   against `3 steps -> save -> fresh model load -> 3 steps` (catches lazy
   `slot_resume`, delayed `amax`, `sr_offset`, and optimizer state drift).
4. **Eager vs CUDA Graph Equivalence**: Compare graphed islands against eager
   across >= 3 replays (catches stale captured pointers and side-stream escapes).
5. **Invariant Counters**: Assert `quantize_count == commit_count`, memo
   `leaks == 0`, `fallback_hits == 0`.

### Gate 3: Structural Performance Assertions (No NCU Required, ~10-30 sec)
Catch "fake optimizations" and silent slowdowns directly in `pytest` using
[gate_templates.py](./resources/gate_templates.py):
- **Kernel Ledger (`capture_kernel_ledger`)**: Profile 1 step with
  `torch.profiler` and assert:
  - Total CUDA kernel launches stay within budget (catches Muon 11k micro-kernel
    storms, unfused fallbacks, and accidental 3x recompute).
  - Expected fused kernel name substrings actually appear in the trace.
- **True-Skip Timing Ratio**: For sparse/masked kernels (HISA, CutCE block-max,
  `dOut==0` early-exit), compare runtime on 100% active vs 50% masked / zero
  `dOut` inputs and assert meaningful speedup (catches zero-skip fake skips).
- **Peak Memory Ceiling & Zero-Leak**: Assert `max_memory_allocated` stays
  below budget and does not grow from Step 2 to Step 5.
- **On-Demand Sanitizer (only when editing `.cu` / Triton / multi-stream)**:
  Run 1 shrunk step under:
  - `compute-sanitizer --tool memcheck`
  - `compute-sanitizer --tool initcheck`
  - `compute-sanitizer --tool racecheck`

## Required Delivery Output

When completing any test task, report:
1. Which Gate tiers ran and exact commands used.
2. The exact mutation injected during the Mutation Self-Check and confirmation
   that the test caught it.
3. Fast-path hit counts, fallback counts (`0`), kernel launch count, and peak
   VRAM delta (Step 2 -> Step 5).
