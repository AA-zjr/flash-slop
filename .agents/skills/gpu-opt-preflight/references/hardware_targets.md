# Target Hardware & On-Chip Resource Constraints: Hopper (`sm_90/sm_90a`) & Blackwell GeForce (`sm_120/sm_120a`)

Canonical reference for preflight budgets, kernel design, fail-closed capability
gates, and adversarial audits in this repository.

> **Critical Warning**: `sm_120` (GeForce Blackwell / RTX 5090) is **architecturally
> distinct** from both `sm_90` (Hopper) and `sm_100` (Datacenter Blackwell B200/GB200).
> Never assume Hopper's `228 KiB` SMEM / `wgmma` / Clusters exist on `sm_120`, and
> never assume Datacenter Blackwell's `tcgen05` / `256 KiB TMEM` exist on `sm_120`.

---

## 1. Side-by-Side Architecture & On-Chip Resource Matrix

| Resource / Feature | Hopper (`sm_90` / `sm_90a`) | Blackwell GeForce / RTX 5090 (`sm_120` / `sm_120a`) | Practical Engineering Implication |
| :--- | :--- | :--- | :--- |
| **Representative SKUs** | H100 SXM5, H200 SXM, H800 SXM, H100 PCIe, H20 | RTX 5090 (`GB202`) | Always parameterize by SKU SM count & roofline |
| **SM Count** | `132` (H100/H200/H800 SXM) / `114` (H100 PCIe) / `78` (H20) | **`170`** (GB202) | Keep `total_ctas >= SM_count` (prefer `>= 2x` or exact multiples) |
| **Warp Schedulers / SM** | `4` | `4` | Minimum `4` active warps/SM just to keep all schedulers fed |
| **Max Resident Warps / SM** | **`64`** (`2048` threads/SM) | **`48`** (`1536` threads/SM) | SM120 has 25% fewer warp slots/SM than Hopper; register & CTA sizing differ |
| **Max Resident CTAs / SM** | **`32`** | **`24`** | Tiny CTAs saturate block slots earlier on SM120 |
| **Max Threads / CTA** | `1024` (`32` warps) | `1024` (`32` warps) | Standard `4`–`8` warps/CTA (`128`–`256` threads) |
| **Register File (RF) / SM** | `65,536` x 32-bit (`256 KiB`) | `65,536` x 32-bit (`256 KiB`) | Max `255` regs/thread on both; `>128` regs caps SM120 to `16` or `8` warps/SM |
| **Dynamic Reg Reallocation** | **Yes** (`setmaxnreg.inc` / `.dec` per warpgroup) | **No** (no Hopper warpgroup MMA model) | Hopper warp-specialized Producer/Consumer kernels can trade regs (`24` vs `232`) |
| **Combined L1 + SMEM / SM** | **`256 KiB`** | **`128 KiB`** | SM120 has **half** the L1/SMEM budget of Hopper |
| **Max Configurable SMEM / CTA** | **`228 KiB`** (`227 KiB` usable, 1 KiB reserved) | **`100 KiB`** (`99 KiB` usable, 1 KiB reserved) | **#1 porting failure**: Hopper `num_stages=4..7` tiles overflow SM120 SMEM |
| **SMEM Banks & BW** | `32` banks x `4B` (`128B`/cycle) | `32` banks x `4B` (`128B`/cycle) | Use swizzled layouts (`32B/64B/128B`) to avoid bank conflicts |
| **Tensor Memory (TMEM)** | **None** | **None** (`sm_100` B200/GB200 only!) | Accumulators live in Register File on **both** SM90 and SM120 |
| **L2 Cache** | `50 MiB` (H100/H200/H800 SXM; ~`60 MiB` full die/H20) | **`96 MiB`** (nearly **2x** H100!) | SM120 L2 absorbs medium weights/scratchpads better, but `167.8 MB` vocab still thrashes |
| **Tensor Core ISA** | 4th-Gen **`WGMMA`** (4-warp async warpgroup, `sm_90a`) + `mma.sync` | 5th-Gen **warp-level `mma.sync`** (`block_scale` FP4/FP6/FP8, `sm_120a`) | **No `wgmma` on SM120; no `tcgen05` on SM120; no native NVFP4 on SM90** |
| **Native Low-Precision TC** | **FP8 (`E4M3`/`E5M2`)**, BF16, FP16, TF32 | **NVFP4 (`E2M1` + block-16 `E4M3`)**, MXFP4/6/8, FP8, BF16, FP16, TF32 | Dispatch FP8/BF16 on SM90; dispatch NVFP4/FP8/BF16 on SM120 |
| **TMA (`cp.async.bulk.tensor`)** | **Full** (1D–5D async copy, swizzle, OOB zero-fill, **Cluster Multicast**) | **Single-CTA TMA** (async copy + swizzle, **no** SM90/SM100 cluster multicast) | `FLA_USE_TMA=1` shines on Hopper; on SM120 watch the `99 KiB` SMEM ceiling |
| **Thread Block Clusters & DSMEM** | **Yes** (`2x1`, `2x2`, up to `8` portable / `16` HW; TMA multicast + cross-CTA SMEM) | **Restricted / Non-portable** (assume `1x1x1` cluster in SM120 kernels) | Do not rely on DSMEM or cluster multicast on SM120 |
| **Interconnect / Host Link** | NVLink 4.0 (`900 GB/s` H100/H200; `400 GB/s` H800; `900 GB/s` H20) + PCIe 5.0 | Single-GPU PCIe 5.0 x16 (`~50–55 GB/s` sustained per direction, full-duplex) | Host-offloaded Muon on SM120 needs dual H2D/D2H streams + `>= 3` slabs |

---

## 2. Per-SKU Compute, Bandwidth & Roofline Table

| SKU | Arch | SMs | VRAM | Memory BW | BF16 Dense TC | FP8 Dense TC | NVFP4 Dense TC | BF16 Ridge (`FLOPs/B`) | FP8 / FP4 Ridge |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H100 SXM5** | `sm_90a` | `132` | `80 GiB` HBM3 | `3.35 TB/s` | `989 TFLOPS` | `1,979 TFLOPS` | N/A | `~295` | `~590` (FP8) |
| **H200 SXM** | `sm_90a` | `132` | `141 GiB` HBM3e | `4.80 TB/s` | `989 TFLOPS` | `1,979 TFLOPS` | N/A | `~206` | `~412` (FP8) |
| **H800 SXM** | `sm_90a` | `132` | `80 GiB` HBM3 | `3.35 TB/s` | `989 TFLOPS` | `1,979 TFLOPS` | N/A | `~295` | `~590` (FP8) |
| **H100 PCIe** | `sm_90a` | `114` | `80 GiB` HBM2e | `2.00 TB/s` | `756 TFLOPS` | `1,513 TFLOPS` | N/A | `~378` | `~756` (FP8) |
| **H20** | `sm_90a` | `78` | `96 / 141 GiB` HBM3 | `4.00 TB/s` | **`148 TFLOPS`** | **`296 TFLOPS`** | N/A | **`~37`** | **`~74`** (FP8) |
| **RTX 5090** | `sm_120a` | `170` | **`32 GiB`** GDDR7 | `1.79 TB/s` | `209.5 TFLOPS` | `419 TFLOPS` | **`838+ TFLOPS`** | `~117` | `~234` (FP8) / `~468` (FP4) |

> **SKU-Specific Roofline Warnings**:
> - **H20 Trap**: Ridge point is only **`~37 FLOPs/Byte`** (4 TB/s HBM3 paired with cut Tensor Cores). Attention/GEMM kernels that are memory-bound on H100/5090 flip to **heavily compute-bound** on H20; trading extra FLOPs (recomputation) to save HBM bytes is often a **net slowdown** on H20!
> - **RTX 5090 Trap**: `838+ TFLOPS` NVFP4 vs `209.5 TFLOPS` BF16 (`4x` gap) means even `8%` residual BF16 FLOPs consume `~26%` of linear Tensor Core time. Meanwhile `32 GiB` VRAM leaves almost zero headroom for over-saved activations (`ctx.save_for_backward`).
> - **H100/H200 Trap**: Ridge point is `206–590 FLOPs/Byte`; small tiles (`QT=16` -> `16 FLOPs/Byte`), unfused elementwise passes, and random vocab gathers leave >90% of Tensor Cores idle.

---

## 3. Detailed On-Chip Resource Constraints & Occupancy Math

### 3.1 Hopper (`sm_90` / `sm_90a`) Deep Dive

1. **Register Occupancy (`65,536` regs / SM, max `64` warps/SM)**:
   - `<= 32` regs/thread -> `64` warps/SM (100%)
   - `<= 64` regs/thread -> `32` warps/SM (50%)
   - `<= 128` regs/thread -> `16` warps/SM (25%)
   - `<= 255` regs/thread -> `8` warps/SM (12.5%)
   - **Warp-Specialized Pattern** (TileLang / FlashAttention-3 / CUTLASS 3.x):
     - Typical CTA = `3` warpgroups (`384` threads = `12` warps): `1` Producer WG (`setmaxnreg.dec` to `24`–`40` regs/thread) + `2` Consumer MMA WGs (`setmaxnreg.inc` to `232`–`240` regs/thread).
     - Register sum check: `128 * 40 + 256 * 232 = 64,512 <= 65,536` regs/SM (1 persistent CTA/SM, zero register spill!).
2. **SMEM Pipeline Budget (`227 KiB` usable / CTA, `256 KiB` L1+SMEM / SM)**:
   - For `1` persistent CTA/SM: can allocate up to `227 KiB` (e.g. `4–7` TMA ring-buffer stages of `[128, 64]` BF16 = `16 KiB/stage` or `[128, 128]` FP8 = `16 KiB/stage`, plus `mbarrier` state).
   - For `2` concurrent CTAs/SM: keep per-CTA SMEM `<= 112 KiB` (leaving `~32 KiB` L1 or `<= 128 KiB` with minimal L1).
   - **TMA Alignment**: Global base address and strides must be **`16-byte` aligned**; inner box size must match chosen swizzle (`32B / 64B / 128B`). Misalignment silently breaks TMA or forces non-TMA fallback.
3. **Hopper-Specific Numerical & ISA Hazards**:
   - **FP8 WGMMA Reduced-Precision Accumulation**: Hopper FP8 `wgmma.mma_async` accumulates internally in reduced-precision FP32 (~22-bit mantissa / 14-bit product truncation). For long `K` reductions (`K >= 1024`), promote accumulators to full FP32 registers periodically (e.g., every 1–4 `wgmma` groups, as in DeepGEMM) or precision silently drifts vs FP32 reference!
   - **`sm_90a` vs `sm_90`**: `wgmma`, TMA, and `setmaxnreg` require arch-specific **`sm_90a`** compilation; compiling for generic `sm_90` either fails or drops down to slow paths.
   - **WGMMA Async Ordering**: Always pair `wgmma.fence.sync.aligned` -> `wgmma.mma_async` -> `wgmma.commit_group` -> `wgmma.wait_group` before reading accumulator registers or overwriting SMEM operands.
   - **No Native NVFP4**: Any NVFP4 (`e2m1x2` + block-16 `e4m3fn`) path must fail-closed or cleanly route to FP8/BF16 on `sm_90`.

### 3.2 Blackwell GeForce / RTX 5090 (`sm_120` / `sm_120a`) Deep Dive

1. **Register Occupancy (`65,536` regs / SM, max `48` warps/SM)**:
   - `<= 42` regs/thread -> `48` warps/SM (100%)
   - `<= 64` regs/thread -> `32` warps/SM (66.7%, e.g. 4 CTAs x 8 warps or 8 CTAs x 4 warps)
   - `<= 96` regs/thread -> `20`–`24` warps/SM (41%–50%, depending on CTA warp multiple)
   - `<= 128` regs/thread -> `16` warps/SM (33.3%)
   - `> 128` regs/thread -> `8` warps/SM (16.7%) — high risk of **register spilling to Local Memory**, which hits L1/L2 and masquerades as "high Memory Throughput %" in NCU!
2. **SMEM Ceiling (`99 KiB` usable / CTA, `128 KiB` L1+SMEM / SM)**:
   - `1` CTA/SM: hard cap **`99 KiB`**.
   - `2` CTAs/SM: keep per-CTA SMEM **`<= 48 KiB`** (or `<= 50 KiB` with `100 KiB` carveout).
   - `3` CTAs/SM: keep per-CTA SMEM **`<= 32 KiB`** (note: `33.5 KiB` SMEM with `2` warps/CTA in `sm120_kda_split_conv_bwd.cu` caps occupancy to `3` CTAs x `2` warps = `6/48 = 12.5%`!).
   - **Triton `num_stages` Rule**: Default to `num_stages=2` or `3` on SM120. Hopper-tuned `num_stages=4..6` often overflows `99 KiB` SMEM or drops active blocks/SM to 1.
3. **SM120 NVFP4 (`e2m1` + Block-16 `e4m3fn`) Hardware Constraints**:
   - **Vector & Tile Alignment**:
     - `16`-element block scaling along `K` (`cols % 16 == 0`; TE padded scale stride `((cols // 16 + 3) // 4) * 4`).
     - Row/tile divisibility: `rows % 128 == 0` for `128x128` swizzled scale blocks (minimum `32`-row alignment for TE NVFP4 GEMM).
     - `16B` vectorized loads (`dim % 8 == 0` for BF16; avoid `548` / `276` unaligned projections).
   - **Swizzle & Pack Bit-Order**:
     - Swizzled E4M3 scale layout: `[4, 32, 4, 4] -> trans(2, 1, 0, 3) -> [128, 16]` for a `[128, 256]` tile.
     - Inline PTX `cvt.rn.satfinite.e2m1x2.f32 r, hi, lo` packs `lo` into bits `[3:0]` and `hi` into bits `[7:4]` — operand order `$1 = hi, $2 = lo` is easy to invert silently!
   - **Delayed Scaling & CUDA Graph Interaction**:
     - Step 0 has `delayed_initialized = False` (legacy quantizer path); Step 1+ activates fused R29 producer.
     - `swap_sm120_nvfp4_delayed_amax` swaps Python tensor pointers (eager-only); **forbidden** inside CUDA Graph capture.
   - **No `wgmma`, No `tcgen05` / TMEM, No Cluster Multicast**:
     - Never port `sm_90a` WGMMA/cluster kernels or `sm_100` TMEM kernels directly to `sm_120` without checking ISA support.

---

## 4. Production Model Geometry (Reference Workload)

- **Physical chunk**: `B=1`, `T=16,384` (`16,128` real tokens + `256` Landmark tokens, `LANDMARK_BLOCK_SIZE=64`).
- **Logical context**: `65,536` = 4 physical chunks; remote prefix lengths `NP = (0, 16384, 32768, 49152)`.
- **Microbatches / step**: `GRAD_ACCUM_STEPS = 64` (`16` logical 64K sequences).
- **Trunk**: `N_LAYER = 32` (`24 KDA + 8 MLA`, 3:1 pattern) x `LOOP_STEPS = 2` -> `48 KDA + 16 MLA` trunk passes/chunk, plus `MTP_DEPTH = 1` (`1 KDA`, padded to `16,384`).
- **Per-step operator counts**: `3,136` KDA fwd+bwd (`3,072` trunk + `64` MTP), `1,024` MLA fwd+bwd (`256` local + `768` remote HISA).
- **Vocab & Hidden**: `VOCAB_SIZE = 65,536`, `D = 1,280`, `H = 20`, `KDA head_dim = 128`, `MLA QK_DIM = 64`.
- **Gate semantics**: `KDA_SAFE_GATE = 1` -> `lower_bound = -5.0` (bounded sigmoid gate, NOT `None`).

---

## 5. Cross-Architecture Porting Trap Checklist (SM90 <-> SM120)

| Trap | Hopper (`sm_90a`) | RTX 5090 (`sm_120a`) |
| :--- | :--- | :--- |
| **SMEM overflow** | `227 KiB` usable -> `num_stages=4..6` OK | `99 KiB` usable -> must cap SMEM `<= 99 KiB` (`num_stages=2..3`) |
| **Warp occupancy** | `64` warps/SM, `32` CTAs/SM | `48` warps/SM, `24` CTAs/SM |
| **MMA ISA** | `wgmma` (4-warp) + `setmaxnreg`, **no NVFP4** | Warp `mma.sync` + native **NVFP4**, **no `wgmma` / no TMEM** |
| **Grid wave fill** | `132` SM (H100/H200/H800) / `78` SM (H20) | `170` SM (e.g. `160` CTAs leaves `10` SMs idle!) |
| **VRAM / Recompute trade-off** | `80–141 GiB` VRAM (less recompute needed; avoid extra FLOPs on H20!) | `32 GiB` VRAM (aggressive recompute/ephemeral scratchpad mandatory) |
| **Precision drift** | FP8 WGMMA needs periodic FP32 accum promotion on long `K` | NVFP4 needs block-16 swizzle + delayed amax + SR denoising in tests |
| **Host offload** | Rarely needed (`80–141 GiB` HBM); NVLink multi-GPU | Single-GPU `32 GiB` -> host-pinned Muon needs dual H2D/D2H streams |
