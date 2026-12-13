---
description: Mandatory zero-hardcode and zero low-efficiency kernel/COPY_MEM anti-pattern discipline across Triton, TileLang, FP8 epilogues, and logical-chunk state plumbing.
---

# Zero-Hardcode & Anti-Inefficiency Kernel Discipline

Before modifying any GPU kernel (`speed/overlays/fla/`, `speed/gdn2/`, `speed/mla/`, `speed/fp8/`, `speed/optim/`) or logical-chunk state handoff (`speed/model/`), read `.agents/skills/no-hardcode-kernel-discipline/SKILL.md` and obey these non-negotiable constraints:

1. **No hardcoded dead state or magic shapes**: Never hardcode `output_final_state=True` in logical-chunk / checkpoint-replay paths, never split a contiguous state tensor into N dict `.clone().transpose()` pieces just to `torch.cat().transpose().contiguous()` it back, and never gate production fast-paths on hardcoded exact shape tuples.
2. **No SIMT loops for Tensor Core matmuls**: Never implement `>= 16x16` matrix multiplies via `for m in T.serial(...): for r, c in T.Parallel(...):` in TileLang/CUDA kernels — lower them to Tensor Core `T.gemm` / `tl.dot`.
3. **No warp-starving serial scans or barrier storms**: Never run `if tid < K:` or `if tid == 0:` inside `T.serial(16..64)` in an 8-warp/16-warp CTA, keep static `T.sync_threads()` within budget (`<= 24` per kernel body), compute `exp2`/`sigmoid` once per tile, and avoid single-buffer `s_out0` store serialization.
4. **No register-wall + global-scratchpad surrender**: Never leave hot Triton kernels pinned at `n_regs=255`, `num_stages=1`, `<=20%` occupancy, multi-pass strip reloads, and global scratchpad `tl.debug_barrier()` chains.
5. **No un-fused BF16→FP8 `cast_transpose` cliffs or micro-copy storms**: Fuse large (`>= 8M` elements) BF16→FP8 quantizations directly into custom Triton/TileLang producer epilogues where they feed FP8 GEMMs, and keep `COPY_MEM` micro-copies (`direct_copy`, `Memcpy DtoD`, `CatArrayBatchedCopy`) strictly budgeted.
6. **Automated pre-flight enforcement**: Always run `python3 .agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py --changed` (also executed automatically by `local_preflight.py`) and resolve all errors before uploading to Colab/Modal or committing.
