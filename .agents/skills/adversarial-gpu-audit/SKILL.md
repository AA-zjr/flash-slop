---
name: adversarial-gpu-audit
description: >-
  Independent, evidence-backed adversarial review for GPU kernels, custom
  autograd, NVFP4 quantization, multi-stream scheduling, optimizer pipelines,
  and AI-generated diffs. Use in a fresh context to uncover silent bypassed
  fast-paths, zero-skip fake optimizations, forward/recompute asymmetry, and
  state-machine hazards without relying on NCU or trusting prior claims.
---

# Adversarial GPU Audit

Run this skill in a **fresh conversation or separate subagent** whenever
reviewing non-trivial GPU or training changes. Never trust comments, startup
logs, or claims from the implementation session.

## Anti-Hallucination Evidence Rule (Strict)

This codebase contains both a monolithic `train.py` and modularized packages
(`kda/`, `gdn2/`, `mla/`, `nvfp4_gemm/`, `optimizations/`, `speed/overlays/`),
which makes stale or cross-file misreads easy.

For **every** finding you report:
1. Read the exact target lines from the **current workspace on disk** right now.
2. Cite the exact file path, line range, and the verbatim condition/code that
   causes the bug.
3. Trace both the **producer** (where a flag/tensor/buffer is set) and the
   **consumer** (where it is actually read) before claiming a mismatch or dead
   path.
4. Distinguish **verified active production paths** from **unused / legacy /
   standalone module copies**.

## 5-Point Hunt Checklist

Hunt systematically for the five highest-frequency AI failure modes:

1. **Dead / Silently Bypassed Fast-Paths**:
   - Env-var name typos or missing parent flags in production defaults (e.g.
     `RAW_DATA_SOURCES`, `CUTCE_*`, `KDA_*`).
   - Hardcoded legacy shape/vocab gates (`V != 128256`, exact shape tuples) or
     missing `()` on callable guards (`elif check_shared_mem:`).
   - Conditions incompatible with production settings (e.g. `lower_bound is None`
     when `safe_gate=True` sets `lower_bound=-5.0`, or `inference_only=True`
     defaulting on during training).
   - Startup logs printing configured state instead of runtime hit counts.
2. **Zero-Skip & Hardware-Blind Kernels (SM90 & SM120)**:
   - Sparse/top-k/masked kernels that still load 100% of K/V or run full GEMMs
     before masking to `-inf` / multiplying by `dOut == 0`.
   - SIMT loops doing work that should be `torch.bmm` on Tensor Cores, or
     pooling after linear expansion instead of in compressed latent space.
   - **Architecture resource violations** (verify against `hardware_targets.md`):
     - `sm_120a` (RTX 5090): SMEM `> 99 KiB` (`num_stages` too high from Hopper
       port), register spill past `48` warps/SM, grid `< 170` CTAs, accidental
       `wgmma` / `tcgen05` / TMEM / cluster multicast assumptions, or `32 GiB`
       VRAM bloat.
     - `sm_90a` (Hopper): compiling as `sm_90` instead of `sm_90a`, unpromoted
       FP8 WGMMA accumulation on long `K`, TMA 16B misalignment, `setmaxnreg`
       sum `> 65,536` regs/SM, grid `< 132` (H100/H200/H800) or `< 78` (H20),
       or excessive FLOP recomputation on compute-starved H20 (`ridge ~37`).
   - Causal triangular tail-wave imbalance without reverse LPT order, `< 50%`
     active lanes per warp, non-16B aligned inner dimensions (`548`, `276`), or
     global spin-locks (`atomic_cas`) / L2 `atomic_add` contention.
3. **Forward / Recompute / Backward Asymmetry & Memory Bloat**:
   - Parameter drift between forward, checkpoint replay, and backward
     (`lower_bound`, `eps`, `scale`, `allow_neg_eigval`, BF16 rounding boundary).
   - Unnecessary 2x/3x recomputation (e.g. `KDA_REPLAY_REUSE=0`, missing
     `checkpoint_replay_contexts()`, recomputing uncheckpointed MTP blocks).
   - `ctx.save_for_backward` retaining expanded intermediates (`pk/pv`, `gated`,
     `fc1_out`) or final-chunk carry states (`max_history_tokens > 0` on final
     chunk) that blow the 32 GiB VRAM budget.
4. **Defensive Syncs, Copies & Half-Duplex Streams**:
   - Per-layer `main_stream.wait_stream(wgrad_stream)` blocking cross-layer
     overlap.
   - `.cpu()` or `torch.cuda.synchronize()` before `optimizer.step()` draining
     the GPU pipeline; synchronous `fsync` or `num_workers=0` / GIL contention
     in the data loader.
   - Single CUDA stream serializing H2D and D2H PCIe traffic instead of dual
     streams + `>= 3` slabs.
   - Redundant `.contiguous()`, `torch.zeros()` memsets, or FP32<->BF16
     round-trips (`NS5 .float()` immediately cast back to BF16).
5. **Multi-Stream, Aliasing, Graph & Resume State Hazards**:
   - Shared `rowwise`/`columnwise` scratchpads overwritten before side-stream
     Wgrad finishes, or missing `record_stream()`.
   - Host pointer swaps (`swap_sm120_nvfp4_delayed_amax`) reachable inside CUDA
     Graph capture.
   - `torch.empty` buffers with unmasked tails/upper triangles or missing
     first-microbatch `wgrad_overwrite`.
   - Incomplete lazy checkpoint resume (`slot_resume`: `amax`, `amax_next`,
     `delayed_initialized`, `sr_offset`).

## Mandatory Output Format

Group findings by severity (`P0` / `P1` / `P2`). Every finding must include:
1. **Verified Code Evidence**: exact clickable path + line range + verbatim code.
2. **Quantified Impact**: HBM bytes, FLOPs, CTA/SM utilization, or wall-clock
   mechanism at production geometry (`B=1, T=16384, 64 microbatches, Loop2`).
3. **Minimal Fix**: concrete change with lowest architectural risk.
4. **Gate Test Conversion**: the exact Gate 1/2/3 assertion (from
   `gpu-test-authoring`) that will catch this bug and prevent regression.
