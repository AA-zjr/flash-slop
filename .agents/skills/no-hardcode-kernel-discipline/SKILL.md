---
name: no-hardcode-kernel-discipline
description: >-
  Enforce zero-hardcoding and zero low-efficiency GPU kernel/data-plumbing
  anti-patterns across Triton, TileLang, CUDA, FP8/NVFP4 epilogues, autograd
  functions, and logical-chunk state handoffs. Use before designing, editing, or
  reviewing any kernel, state cache, or COPY_MEM path to prevent SIMT-for-TC
  regressions, warp-starving serial loops, barrier/register-wall surrenders,
  hardcoded dead state materialization, and split-clone-cat micro-copy storms.
---

# Zero-Hardcode & Anti-Inefficiency Kernel Discipline

This skill codifies hard engineering prohibitions learned from real GPU profiler
post-mortems (`wy_intra_gate_tilelang.py`, `chunk_gdn2_fwd_kernel_intra_wy_persistent`,
and `COPY_MEM` 11,293-launch audits). Every rule below is mandatory and backed
by the automated AST checker
[audit_hardcode_and_antipatterns.py](./scripts/audit_hardcode_and_antipatterns.py).

## Part 1: Zero Hardcoding Rules

1. **Never Hardcode State Materialization Across Logical Chunks or Replays**:
   - Never hardcode `output_final_state=True` in `forward_logical_chunk` /
     `forward_pre_o_logical_chunk`. Plumb explicit `output_final_state: bool`
     from the outer sequence driver (`False` on the final chunk) and skip
     next-chunk carry copies inside `activation_checkpoint` replay scopes
     (`_in_checkpoint_replay_scope()`).
2. **Never Hardcode Exact Shapes or Legacy Constants in Dispatch**:
   - Derive dimensions from tensor metadata, module config, or `tl.constexpr` /
     TileLang specialization parameters (`K`, `V`, `BT`, `BV`, `H`).
   - Guard fast-paths with mathematical capability checks (alignment,
     divisibility, dtype, SMEM opt-in, compute capability), never exact tuple
     matches like `x.shape == (1, 16384, 5120)`.
3. **Never Hardcode Brittle Split-Dict Tensor Plumbing**:
   - Do not split a contiguous `[B, w, C]` state tensor into N per-branch dict
     entries (`{"q", "k", "v"}`) with per-entry `.clone().transpose()` only to
     `torch.cat().transpose().contiguous()` them back on the next step. Store
     the canonical contiguous packed tensor (`{"qkv": ...}`) and expose legacy
     views only at compatibility boundaries.
4. **Never Hardcode Unverified Launch Geometry or Keep Dead/Slower Kernels**:
   - Never commit a new Triton/TileLang kernel unless interleaved GPU
     micro-benchmarks prove a real speedup (`>= 1.10x` on target geometry) with
     full Gate 1 parity and zero spills (`LOCAL == 0`). Delete failed or slower
     experimental kernels immediately rather than leaving dead flags behind.
   - Register every new env flag in the canonical registry
     (`speed/runtime/bootstrap.py` `fixed` + `caller_overrides`).

## Part 2: Zero Low-Efficiency Kernel Anti-Patterns

1. **No Scalar SIMT Loops for Tensor-Core Matrix Multiplies (`E_TL_SIMT_MATMUL`)**:
   - Never write `for m in T.serial(16): for r, c in T.Parallel(16, K): acc += A[r, m] * B[m, c]`
     inside TileLang/CUDA kernels for matrix blocks `>= 16x16`. Lower them to
     Tensor Core `T.gemm` / `tl.dot` (BF16 for BF16-cast off-diagonals; TF32 or
     FP16/BF16-split TC for high-precision diagonals — verify Gate 1 parity).
2. **No Warp-Starving Serial Scans or Reductions (`E_TL_WARP_STARVE`)**:
   - Never run `for r in T.serial(16..64): for tid in T.Parallel(_threads): if tid < K:`
     or `if tid == 0:` inside an 8-warp / 16-warp CTA (starves 75%–99.8% of
     threads).
   - Use parallel hierarchical scans (e.g., 4 sub-chunks × `K` lanes in parallel
     + 4-step block offset add, or Hillis-Steele / warp-shuffle scan) and
     parallel tree reductions.
3. **No Barrier Storms or Single-Scratchpad Store Serialization (`E_TL_BARRIER_STORM`)**:
   - Keep CTA-wide `T.sync_threads()` / `tl.debug_barrier()` minimal (budget
     `<= 24` static barriers per kernel body).
   - Never bounce 3–4 outputs (`dq2`, `db2`, `dk2`, `dg_out`) sequentially
     through one tiny `s_out0` buffer with 2 barriers per store when direct
     coalesced global stores from registers (or parallel multi-buffer stores)
     eliminate 20–32 barriers.
   - Prefetch reused inputs (`g_org`, `bias`) once rather than issuing
     synchronous `async_copy + ptx_wait_group(0) + sync_threads()` inside every
     sub-chunk.
   - Compute expensive SFU ops (`exp2`, `sigmoid`, `rsqrt`) **once** per tile,
     never 2–3× on the same rows.
4. **No Register-Wall & Global-Scratchpad Surrender (`E_TRITON_GLOBAL_SCRATCH_BARRIER`)**:
   - Never accept a hot Triton kernel pinned at `n_regs=255` with `num_stages=1`,
     `<= 20%` occupancy, multi-pass strip reloads (reloading `k0` 4× / `q2,q3`
     2×), and global-memory scratchpad round-trips (`g_scratch_ptr`,
     `Akk_scratch_ptr`) stitched together by `tl.debug_barrier()`.
   - Keep chunk-local intermediates (`g_cumsum`, `Akk`, `q`, `k`, `bk`) in
     on-chip SMEM (`<= 48 KiB` for 2 CTAs/SM on `sm_89`/`sm_120a`, `<= 112 KiB`
     on `sm_90a`) so inputs load **once** from HBM and `T.gemm`/`tl.dot` stay
     fed.
5. **No `COPY_MEM` Micro-Copy Storms (`E_SPLIT_CLONE_PINGPONG`)**:
   - Audit every `COPY_MEM` kernel above `200` launches/step in `torch.profiler` /
     `l40s_wave*_e2e.json`.
   - Zero-copy views (`as_strided`, detached views during replay) and single
     packed tensors beat repeated `split -> clone -> transpose -> cat -> contiguous`.
   - Eliminate avoidable `Memcpy DtoD` in hot loops (e.g. `torch.addmm` /
     `torch.baddbmm` out-of-place `beta != 0` pre-copies when in-place or fused
     epilogues are valid).
6. **No Un-Fused Large BF16→FP8 `cast_transpose` Cliffs After Custom Kernels**:
   - Whenever a custom Triton/TileLang kernel writes a large BF16 tensor
     (`>= 8M` elements, e.g. GDN-2 `dqkv [16384, 5120]` or `o_proj` input
     `[16384, 2560]`) that immediately enters a Transformer Engine FP8 GEMM,
     fuse the FP8 quantization (`Float8Tensor` rowwise + `amax` atomicMax, and
     optional transposed colwise write from SMEM) directly into the producer
     epilogue instead of round-tripping 160–320 MiB through HBM.

## Mandatory Verification Procedure

Run the automated checker locally before every commit or remote GPU upload:

```bash
python3 .agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py --changed
```

To inspect specific files directly:

```bash
python3 .agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py \
    speed/gdn2/native.py speed/overlays/fla/fla/ops/gdn2/wy_intra_gate_tilelang.py
```

Any legitimate exception requires an explicit inline justification tag
`# kernel-discipline: allow(<RULE_ID>) <concrete reason>` reviewed in diff.
