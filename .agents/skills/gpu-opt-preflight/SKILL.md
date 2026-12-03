---
name: gpu-opt-preflight
description: >-
  Mandatory pre-implementation hardware and symmetry checklist before writing or
  modifying any Triton kernel, CUDA (.cu) kernel, TileLang kernel, custom
  torch.autograd.Function, NVFP4/FP8 quantization path, optimizer kernel, or
  data pipeline targeting Hopper (sm_90/sm_90a: H100/H200/H800/H20) or Blackwell
  GeForce (sm_120/sm_120a: RTX 5090). Use before touching performance-critical code.
---

# GPU Optimization Preflight (Hopper `sm_90a` & Blackwell GeForce `sm_120a`)

Before writing or editing any kernel, custom autograd, quantization path,
optimizer, or data pipeline, complete **Step 0** and the **6-Line Hardware
Preflight Sheet** below against [Hardware Targets & On-Chip Constraints](./references/hardware_targets.md).

Do not write code until all items are explicitly answered.

## Step 0: Declare Target Architecture & SKU

State explicitly: `target = sm_120a (RTX 5090)` | `sm_90a (H100/H200/H800/H20)` | `both`.
Confirm ISA compatibility before designing the kernel:
- **`sm_90a` (Hopper)**: `wgmma` (4-warp), TMA + Cluster Multicast, `setmaxnreg`,
  `227 KiB` usable SMEM/CTA, `64` warps/SM, native **FP8/BF16** (**NO native NVFP4**,
  **NO TMEM**; watch FP8 WGMMA 22-bit accumulation drift on long `K`).
- **`sm_120a` (RTX 5090)**: warp-level `mma.sync`, single-CTA TMA, `99 KiB`
  usable SMEM/CTA, `48` warps/SM, `96 MiB` L2, `32 GiB` VRAM, native
  **NVFP4/MXFP4/FP8/BF16** (**NO `wgmma`**, **NO `tcgen05`/TMEM**, **NO cluster multicast**).

## Mandatory 6-Line Hardware Preflight Sheet

1. **Alignment & Layout**:
   - State exact tensor shapes, strides, and innermost dimension bytes.
   - Verify `16B` vector/TMA alignment (`dim % 8 == 0` for BF16); on `sm_120a`
     NVFP4 also verify block-16 `K` scaling and `128`-row swizzle alignment.
     Never introduce unaligned packed outputs (`548` / `276`) that force
     downstream `.contiguous()` copies.
2. **On-Chip Resources (SMEM, Registers, Warps, CTAs vs SM Count)**:
   - Compute per-CTA **SMEM bytes** vs target ceiling (`<= 99 KiB` on `sm_120a`,
     `<= 227 KiB` on `sm_90a`) and target concurrent CTAs/SM (`<= 48 KiB` for 2
     CTAs/SM on `sm_120a`, `<= 112 KiB` on `sm_90a`).
   - Estimate **registers/thread** vs `65,536` regs/SM (`48` warps/SM on `sm_120a`,
     `64` warps/SM on `sm_90a`; on `sm_90a` warp-specialized kernels verify
     `setmaxnreg` producer + consumer sum `<= 65,536`).
   - Compare `total_ctas` vs SKU SM count (`170` on 5090, `132` on H100/H200/H800,
     `78` on H20) and active lane ratio per warp. Flag `< 1x SM` underfill,
     causal triangular tail waves without LPT reverse order, or `< 50%` active
     lanes (e.g. `D=16` on 4-warp CTAs).
3. **True-Skip, Roofline & Tensor Core Arithmetic Check**:
   - Compute arithmetic intensity vs target SKU ridge point (`~117` BF16 / `~468`
     FP4 on 5090; `~295` BF16 / `~590` FP8 on H100; `~206` BF16 on H200;
     **`~37` BF16 on H20 — avoid trading extra FLOPs for bytes on H20!**).
   - If adding sparsity, top-k filtering, or `ignore_index` / `dOut == 0`
     masking, prove skipped blocks/tokens **bypass HBM loads and `tl.dot`**
     (not load+dot followed by `-inf` or `* 0`).
   - Never replace a batched matmul (`torch.bmm`) with a 1-row SIMT dot loop;
     pool in compressed latent space before bias-free linear expansion.
4. **HBM, VRAM, Sync, Atomic & Stream Redlines**:
   - List every new allocation, `.contiguous()`, `torch.zeros()`, global
     `atomic_add` / spin-lock (`atomic_cas`), `.cpu()`, or `wait_stream()` /
     `torch.cuda.synchronize()`.
   - **Hard redlines** (require explicit justification and benchmark proof):
     - No global-memory spin-locks (`while atomic_cas`) across lockstep CTAs.
     - No per-layer `main_stream.wait_stream(wgrad_stream)` if Wgrad can join at
       a coarser boundary.
     - No `torch.zeros()` on large buffers when the kernel writes all active
       elements (zero only diagonals/masks in-kernel).
     - No `.cpu()` or `cuda.synchronize()` before `optimizer.step()`; use async
       `cuda.Event` timing instead.
     - On host-offloaded paths (`sm_120a` `32 GiB` VRAM), never put H2D and D2H
       on the same stream (use separate H2D/D2H streams + `>= 3` slabs).
     - Never materialize next-chunk carry state on the final chunk of a logical
       sequence (`max_history_tokens = 0` on final chunk).
5. **Forward / Recompute / Backward Parameter Symmetry**:
   - List every semantically active parameter (`lower_bound`, `safe_gate`,
     `eps`, `scale`, `allow_neg_eigval`, `HAS_PREFIX`, `out_dtype`, rounding
     boundary, FP8 WGMMA promotion cadence on `sm_90a`).
   - **Rule**: Pass them via a single shared config/helper across forward,
     checkpoint replay/recompute, and backward. Never hardcode defaults (such as
     `lower_bound=None`) in a recompute branch.
   - Check `ctx.save_for_backward` VRAM delta against target VRAM (`32 GiB` hard
     cap on RTX 5090 vs `80–141 GiB` on Hopper).
6. **Single Source of Truth Check**:
   - Check whether the target logic exists in both `train.py` and a modular
     package (`kda/`, `gdn2/`, `mla/`, `nvfp4_gemm/`, `optimizations/`,
     `optimizer/`, `speed/overlays/`).
   - Never edit only one copy and leave a drifting duplicate behind.

## Post-Edit Hand-Off

After implementing the change:
1. Apply `fail-closed-contract` if any env flag, arch dispatch, fallback, or
   routing condition was touched.
2. Hand off to `gpu-test-authoring` (numerical parity + mutation check +
   structural kernel/memory assertions).
