#include "gdn2_cuda_common.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace gdn2_cuda {

namespace {

constexpr int kRmsBm = 32;
constexpr int kPersBm = 16;
constexpr int kRmsThreads = 256;   // 8 warps: 2x4 warp grid in TC phases, 8x32 in norm phase
constexpr int kPersThreads = 256;  // 8 warps for persistent split-M zero-atomic fast path

constexpr uint32_t kRmsFlagNormWFp32    = 1u << 0;
constexpr uint32_t kRmsFlagDgwFp32      = 1u << 1;
constexpr uint32_t kRmsFlagDgbFp32      = 1u << 2;
constexpr uint32_t kRmsFlagAccumDgw     = 1u << 3;
constexpr uint32_t kRmsFlagAccumDgb     = 1u << 4;
constexpr uint32_t kRmsFlagHasGb        = 1u << 5;
constexpr uint32_t kRmsFlagNeedDg0      = 1u << 6;
constexpr uint32_t kRmsFlagNeedNw       = 1u << 7;
constexpr uint32_t kRmsFlagNeedDgw      = 1u << 8;
constexpr uint32_t kRmsFlagNeedDgb      = 1u << 9;
constexpr uint32_t kRmsFlagG0Align16    = 1u << 10;
constexpr uint32_t kRmsFlagGwAlign16    = 1u << 11;
constexpr uint32_t kRmsFlagDoAlign16    = 1u << 12;
constexpr uint32_t kRmsFlagOpAlign16    = 1u << 13;
constexpr uint32_t kRmsFlagDocAlign8    = 1u << 14;
constexpr uint32_t kRmsFlagDocAlign4    = 1u << 15;
constexpr uint32_t kRmsFlagDg0Align16   = 1u << 16;
constexpr uint32_t kRmsFlagDg0Align8    = 1u << 17;
constexpr uint32_t kRmsFlagDg0Align4    = 1u << 18;
constexpr uint32_t kRmsFlagGbAlign4     = 1u << 19;
constexpr uint32_t kRmsFlagDoAlign8     = 1u << 20;
constexpr uint32_t kRmsFlagDoAlign4     = 1u << 21;
constexpr uint32_t kRmsFlagOpAlign8     = 1u << 22;
constexpr uint32_t kRmsFlagOpAlign4     = 1u << 23;

constexpr uint32_t kRedFlagNormWFp32     = 1u << 0;
constexpr uint32_t kRedFlagDgwFp32       = 1u << 1;
constexpr uint32_t kRedFlagDgbFp32       = 1u << 2;
constexpr uint32_t kRedFlagAccumDgw      = 1u << 3;
constexpr uint32_t kRedFlagAccumDgb      = 1u << 4;
constexpr uint32_t kRedFlagNwAlign16     = 1u << 5;
constexpr uint32_t kRedFlagPdgwAlign16   = 1u << 6;
constexpr uint32_t kRedFlagDgwAlign16    = 1u << 7;
constexpr uint32_t kRedFlagDgwAlign8     = 1u << 8;
constexpr uint32_t kRedFlagDg0SrcAlign16 = 1u << 9;
constexpr uint32_t kRedFlagDg0Align16    = 1u << 10;
constexpr uint32_t kRedFlagDg0Align8     = 1u << 11;
constexpr uint32_t kRedFlagDg0Align4     = 1u << 12;

__device__ __forceinline__ void red_add_f32x2_global(
    float* ptr,
    float v0,
    float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
    asm volatile(
        "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
        :
        : "l"(ptr), "f"(v0), "f"(v1)
        : "memory");
    return;
  }
#endif
  atomicAdd(ptr + 0, v0);
  atomicAdd(ptr + 1, v1);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_b2(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1,
    const float (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ float load_norm_w_f32(
    const void* ptr,
    int idx,
    bool is_fp32) {
  if (is_fp32) {
    return static_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ float2 load_bf16x2_f32_safe(
    const __nv_bfloat16* ptr,
    bool align4) {
  if (align4) {
    return bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(ptr));
  }
  return make_float2(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]));
}

// Store 8 BF16 elements from registers/scalars to SMEM (16B aligned).
__device__ __forceinline__ void fallback_load_8_bf16_to_smem(
    __nv_bfloat16* smem_dst,
    const __nv_bfloat16* gmem_src,
    bool pred) {
  if (!pred) {
    *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const uint32_t u0 = pack_bf16x2(gmem_src[0], gmem_src[1]);
  const uint32_t u1 = pack_bf16x2(gmem_src[2], gmem_src[3]);
  const uint32_t u2 = pack_bf16x2(gmem_src[4], gmem_src[5]);
  const uint32_t u3 = pack_bf16x2(gmem_src[6], gmem_src[7]);
  *reinterpret_cast<uint4*>(smem_dst) = make_uint4(u0, u1, u2, u3);
}

// Load [32, COLS] (where COLS <= 64) BF16 tile into swz_bf16_64 SMEM buffer.
__device__ __forceinline__ void load_32x64_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    int col_offset,
    bool align16,
    int tid) {
  const int r = tid >> 3;           // 0..31
  const int c_loc = (tid & 7) << 3; // 0, 8, ..., 56
  const int c_abs = col_offset + c_loc;
  const bool pred = (r < valid_rows) && (c_abs < valid_cols);
  __nv_bfloat16* dst = s_dst + swz_bf16_64(r, c_loc);
  const __nv_bfloat16* src = pred
      ? (g_src + static_cast<int64_t>(r) * row_stride + c_abs)
      : g_src;
  if (align16) {
    cp_async_cg_16_pred(dst, src, pred);
  } else {
    fallback_load_8_bf16_to_smem(dst, src, pred);
  }
}

// Load [V_PAD, 64] BF16 tile of gw_h[:, rb*64 : rb*64+64] into swz_bf16_64 SMEM buffer.
template <int V_PAD>
__device__ __forceinline__ void load_vx64_gw_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_v,
    int valid_r,
    int r_offset,
    bool align16,
    int tid) {
  constexpr int kPasses = (V_PAD * 8) / kRmsThreads;  // 2 for V_PAD=64, 4 for V_PAD=128
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int idx = p * kRmsThreads + tid;
    const int v = idx >> 3;
    const int c_loc = (idx & 7) << 3;
    const int r_abs = r_offset + c_loc;
    const bool pred = (v < valid_v) && (r_abs < valid_r);
    __nv_bfloat16* dst = s_dst + swz_bf16_64(v, c_loc);
    const __nv_bfloat16* src = pred
        ? (g_src + static_cast<int64_t>(v) * row_stride + r_abs)
        : g_src;
    if (align16) {
      cp_async_cg_16_pred(dst, src, pred);
    } else {
      fallback_load_8_bf16_to_smem(dst, src, pred);
    }
  }
}

// Store a warp's [16, 16] MMA accumulator tile into [32, 64] swz_bf16_64 SMEM.
__device__ __forceinline__ void store_mma_16x16_to_swz64(
    __nv_bfloat16* __restrict__ s_dst,
    const float (&acc0)[4],
    const float (&acc1)[4],
    int row_base,
    int col_base,
    int lane,
    int valid_rows,
    int valid_cols_local,
    const __nv_bfloat16* __restrict__ gb_h,
    bool has_gb,
    bool gb_align4) {
  const int r0 = row_base + (lane >> 2);
  const int r1 = r0 + 8;
  const int c_off = (lane & 3) << 1;
  const bool vr0 = (r0 < valid_rows);
  const bool vr1 = (r1 < valid_rows);

  const int c0 = col_base + c_off;
  if (c0 < valid_cols_local) {
    const float2 gb0 = has_gb ? load_bf16x2_f32_safe(gb_h + c0, gb_align4) : make_float2(0.0f, 0.0f);
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r0, c0)) =
        vr0 ? f32x2_to_bf16x2_u32(acc0[0] + gb0.x, acc0[1] + gb0.y) : 0u;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r1, c0)) =
        vr1 ? f32x2_to_bf16x2_u32(acc0[2] + gb0.x, acc0[3] + gb0.y) : 0u;
  } else {
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r0, c0)) = 0u;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r1, c0)) = 0u;
  }

  const int c1 = col_base + 8 + c_off;
  if (c1 < valid_cols_local) {
    const float2 gb1 = has_gb ? load_bf16x2_f32_safe(gb_h + c1, gb_align4) : make_float2(0.0f, 0.0f);
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r0, c1)) =
        vr0 ? f32x2_to_bf16x2_u32(acc1[0] + gb1.x, acc1[1] + gb1.y) : 0u;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r1, c1)) =
        vr1 ? f32x2_to_bf16x2_u32(acc1[2] + gb1.x, acc1[3] + gb1.y) : 0u;
  } else {
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r0, c1)) = 0u;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r1, c1)) = 0u;
  }
}

// Store a warp's [16, 8] MMA accumulator tile into [16, 64] swz_bf16_64 SMEM.
__device__ __forceinline__ void store_mma_16x8_to_swz64(
    __nv_bfloat16* __restrict__ s_dst,
    const float (&acc0)[4],
    int row_base,
    int col_base,
    int lane,
    int valid_rows,
    int valid_cols_local,
    const __nv_bfloat16* __restrict__ gb_h,
    bool has_gb,
    bool gb_align4) {
  const int r0 = row_base + (lane >> 2);
  const int r1 = r0 + 8;
  const int c0 = col_base + ((lane & 3) << 1);
  const bool vr0 = (r0 < valid_rows);
  const bool vr1 = (r1 < valid_rows);
  if (c0 < valid_cols_local) {
    const float2 gb0 = has_gb ? load_bf16x2_f32_safe(gb_h + c0, gb_align4) : make_float2(0.0f, 0.0f);
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r0, c0)) =
        vr0 ? f32x2_to_bf16x2_u32(acc0[0] + gb0.x, acc0[1] + gb0.y) : 0u;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r1, c0)) =
        vr1 ? f32x2_to_bf16x2_u32(acc0[2] + gb0.x, acc0[3] + gb0.y) : 0u;
  } else {
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r0, c0)) = 0u;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r1, c0)) = 0u;
  }
}

// Load [16, R_BLOCKS*64] BF16 tile of g0 into swz_bf16_64 SMEM buffers (1 cp.async/thread for R_BLOCKS==2).
template <int R_BLOCKS>
__device__ __forceinline__ void load_16x64_g0_swz(
    __nv_bfloat16 (&s_g0)[R_BLOCKS][kPersBm * 64],
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    bool align16,
    int tid) {
  if constexpr (R_BLOCKS == 2) {
    const int rb = tid >> 7;           // 0 or 1
    const int idx = tid & 127;         // 0..127
    const int r = idx >> 3;            // 0..15
    const int c_loc = (idx & 7) << 3;  // 0, 8, ..., 56
    const int c_abs = rb * 64 + c_loc;
    const bool pred = (r < valid_rows) && (c_abs < valid_cols);
    __nv_bfloat16* const dst = s_g0[rb] + swz_bf16_64(r, c_loc);
    const __nv_bfloat16* const src = pred
        ? (g_src + static_cast<int64_t>(r) * row_stride + c_abs)
        : g_src;
    if (align16) {
      cp_async_cg_16_pred(dst, src, pred);
    } else {
      fallback_load_8_bf16_to_smem(dst, src, pred);
    }
  } else {
    if (tid < 128) {
      const int r = tid >> 3;            // 0..15
      const int c_loc = (tid & 7) << 3;  // 0, 8, ..., 56
      const bool pred = (r < valid_rows) && (c_loc < valid_cols);
      __nv_bfloat16* const dst = s_g0[0] + swz_bf16_64(r, c_loc);
      const __nv_bfloat16* const src = pred
          ? (g_src + static_cast<int64_t>(r) * row_stride + c_loc)
          : g_src;
      if (align16) {
        cp_async_cg_16_pred(dst, src, pred);
      } else {
        fallback_load_8_bf16_to_smem(dst, src, pred);
      }
    }
  }
}

// ============================================================================
// Kernel 1a: Persistent Split-M Zero-Atomic Fast Path (R <= 128, V <= 128)
//
// Grid: (G_M = min(eff_g_split, ceil(M/16)), HV), Block: 256 threads (8 warps).
// Resources (__launch_bounds__(256, 2)):
//   Static SMEM (alignas(16)):
//     - V<=128, R<=128: 40,960 B (40.0 KiB <= 48,128 B -> 2 CTAs/SM on sm_120a)
//     - gw_h loaded ONCE per CTA and 100% resident across all M-tiles.
//     - r_dgw accumulated purely in registers across all M-tiles -> 0 atomics,
//       0 partial_dgw/partial_dgb memsets.
//     - Direct-HBM RMSNorm + sigmoid gate bwd (0 SMEM staging for do/o_pre).
//     - dg0_f32 [M, R] L2-hot accumulation via red.relaxed.gpu.global.add.v2.f32.
//   Zero &local_var, zero cudaDeviceSynchronize(), LOCAL=0, STACK=0.
// ============================================================================
template <int V_PAD, int R_BLOCKS>
__global__ __launch_bounds__(kPersThreads, 2) void gdn2_rmsnorm_gate_bwd_pers_kernel(
    const __nv_bfloat16* __restrict__ do_ptr,
    const __nv_bfloat16* __restrict__ o_pre,
    const __nv_bfloat16* __restrict__ g0,
    const __nv_bfloat16* __restrict__ gw,
    const __nv_bfloat16* __restrict__ gb,
    const void* __restrict__ norm_weight,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ do_core,
    float* __restrict__ dg0_f32,
    float* __restrict__ partial_nw_f32,
    float* __restrict__ partial_dgw_f32,
    float* __restrict__ partial_dgb_f32,
    int64_t sdo_m,
    int64_t sdo_h,
    int64_t so_m,
    int64_t so_h,
    int64_t sg0_m,
    int64_t sgw_row,
    int64_t srstd_m,
    int64_t sdoc_m,
    int64_t sdoc_h,
    int M,
    int NT_m16,
    int G_M,
    int HV,
    int V,
    int R,
    uint32_t flags) {
  static_assert(V_PAD == 64 || V_PAD == 128, "V_PAD must be 64 or 128");
  static_assert(R_BLOCKS == 1 || R_BLOCKS == 2, "Persistent fast path supports R_BLOCKS in {1, 2}");

  constexpr int kVHalves = V_PAD / 64;          // 1 or 2
  constexpr int kVPerLane = V_PAD / 32;         // 2 or 4
  constexpr int kVSub = (V_PAD / 2) / 16;       // 2 (V_PAD=64) or 4 (V_PAD=128)
  constexpr int kRSub = R_BLOCKS * 2;           // 2 (R_BLOCKS=1) or 4 (R_BLOCKS=2)
  constexpr int kZN = (V_PAD / 8) / 8;          // 1 (V_PAD=64) or 2 (V_PAD=128)
  constexpr int kDg0N = (R_BLOCKS * 64 / 8) / 8;  // 1 (R_BLOCKS=1) or 2 (R_BLOCKS=2)

  struct alignas(16) PersSmem {
    alignas(16) __nv_bfloat16 s_gw[R_BLOCKS][V_PAD * 64];
    union alignas(16) WorkOrRed {
      struct alignas(16) Work {
        alignas(16) __nv_bfloat16 s_g0[R_BLOCKS][kPersBm * 64];
        alignas(16) __nv_bfloat16 s_dz[kVHalves][kPersBm * 64];
      } work;
      alignas(16) float s_red_f32[8][V_PAD];
    } u;
  };
  static_assert(
      sizeof(PersSmem) <= 48128,
      "Persistent static SMEM must stay <= 48,128 B for 2 CTAs/SM on sm_120a");
  alignas(16) __shared__ PersSmem smem;

  const bool norm_w_is_fp32 = (flags & kRmsFlagNormWFp32) != 0u;
  const bool has_gb         = (flags & kRmsFlagHasGb) != 0u;
  const bool need_dg0       = (flags & kRmsFlagNeedDg0) != 0u;
  const bool need_nw        = (flags & kRmsFlagNeedNw) != 0u;
  const bool need_dgw       = (flags & kRmsFlagNeedDgw) != 0u;
  const bool need_dgb       = (flags & kRmsFlagNeedDgb) != 0u;
  const bool g0_align16     = (flags & kRmsFlagG0Align16) != 0u;
  const bool gw_align16     = (flags & kRmsFlagGwAlign16) != 0u;
  const bool do_align8      = (flags & kRmsFlagDoAlign8) != 0u;
  const bool do_align4      = (flags & kRmsFlagDoAlign4) != 0u;
  const bool op_align8      = (flags & kRmsFlagOpAlign8) != 0u;
  const bool op_align4      = (flags & kRmsFlagOpAlign4) != 0u;
  const bool doc_align8     = (flags & kRmsFlagDocAlign8) != 0u;
  const bool doc_align4     = (flags & kRmsFlagDocAlign4) != 0u;
  const bool gb_align4      = (flags & kRmsFlagGbAlign4) != 0u;

  const int g_m = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tile_begin = static_cast<int>((static_cast<int64_t>(NT_m16) * g_m) / G_M);
  const int tile_end = static_cast<int>((static_cast<int64_t>(NT_m16) * (g_m + 1)) / G_M);
  if (tile_begin >= tile_end) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;     // 0..31
  const float inv_V = 1.0f / static_cast<float>(V);

  const __nv_bfloat16* const gw_h = gw + static_cast<int64_t>(h) * V * sgw_row;
  const __nv_bfloat16* const gb_h = has_gb ? (gb + static_cast<int64_t>(h) * V) : nullptr;
  const __nv_bfloat16* const do_h = do_ptr + static_cast<int64_t>(h) * sdo_h;
  const __nv_bfloat16* const op_h = o_pre + static_cast<int64_t>(h) * so_h;
  __nv_bfloat16* const doc_h = do_core + static_cast<int64_t>(h) * sdoc_h;

  // 1. Load gw_h[V, R] into smem.s_gw ONCE (100% resident across all M-tiles).
  bool issued_gw_cp = false;
#pragma unroll
  for (int rb = 0; rb < R_BLOCKS; ++rb) {
    if (rb * 64 < R) {
      load_vx64_gw_swz<V_PAD>(smem.s_gw[rb], gw_h, sgw_row, V, R, rb * 64, gw_align16, tid);
      if (gw_align16) {
        issued_gw_cp = true;
      }
    }
  }

  // 2. Keep norm_weight, nw_acc, dgb_acc, and r_dgw in FP32 registers across all M-tiles.
  const int norm_c_abs = (V_PAD == 128) ? (lane * 4) : (lane * 2);
  float nw_reg[kVPerLane];
  float nw_acc[kVPerLane];
  float dgb_acc[kVPerLane];
#pragma unroll
  for (int j = 0; j < kVPerLane; ++j) {
    const int v_idx = norm_c_abs + j;
    nw_reg[j] = (v_idx < V) ? load_norm_w_f32(norm_weight, v_idx, norm_w_is_fp32) : 0.0f;
    nw_acc[j] = 0.0f;
    dgb_acc[j] = 0.0f;
  }

  float r_dgw[kVSub][kRSub][4];
#pragma unroll
  for (int m_sub = 0; m_sub < kVSub; ++m_sub) {
#pragma unroll
    for (int n_sub = 0; n_sub < kRSub; ++n_sub) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        r_dgw[m_sub][n_sub][e] = 0.0f;
      }
    }
  }

  if (issued_gw_cp) {
    cp_async_commit();
    cp_async_wait_all();
  }
  __syncthreads();

  // 3. Persistent loop over assigned BM=16 token tiles.
  for (int tile = tile_begin; tile < tile_end; ++tile) {
    if (tile > tile_begin) {
      __syncthreads();
    }

    const int m_start = tile * kPersBm;
    const int valid_m = min(kPersBm, M - m_start);
    const __nv_bfloat16* const g0_tile = g0 + static_cast<int64_t>(m_start) * sg0_m;

    // Load g0[valid_m, R] -> smem.u.work.s_g0.
    load_16x64_g0_swz<R_BLOCKS>(
        smem.u.work.s_g0, g0_tile, sg0_m, valid_m, R, g0_align16, tid);
    if (g0_align16) {
      cp_async_commit();
      cp_async_wait_all();
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Stage 1: z[16, V] = g0 @ gw_h^T + gb_h -> smem.u.work.s_dz
    // ------------------------------------------------------------------------
    {
      float r_z[kZN][4];
#pragma unroll
      for (int n = 0; n < kZN; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          r_z[n][e] = 0.0f;
        }
      }

      const int a_r16 = lane & 15;
      const int a_c_off = (lane >> 4) << 3;

#pragma unroll
      for (int rb = 0; rb < R_BLOCKS; ++rb) {
        if (rb * 64 >= R) {
          break;
        }
#pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
          if (rb * 64 + kk >= R) {
            break;
          }
          uint32_t a[4];
          ldmatrix_x4(
              a, smem_u32addr(smem.u.work.s_g0[rb] + swz_bf16_64(a_r16, kk + a_c_off)));

          if constexpr (V_PAD == 128) {
            const int v_row = warp_id * 16 + (lane & 7) + ((lane & 16) >> 1);
            const int k_col = kk + (lane & 8);
            uint32_t b[4];
            ldmatrix_x4(b, smem_u32addr(smem.s_gw[rb] + swz_bf16_64(v_row, k_col)));
            mma_m16n8k16_bf16_b2(r_z[0], a, b[0], b[1], r_z[0]);
            mma_m16n8k16_bf16_b2(r_z[1], a, b[2], b[3], r_z[1]);
          } else {
            const int v_row = warp_id * 8 + (lane & 7);
            const int k_col = kk + (lane & 8);
            uint32_t b2[2];
            ldmatrix_x2(b2, smem_u32addr(smem.s_gw[rb] + swz_bf16_64(v_row, k_col)));
            mma_m16n8k16_bf16_b2(r_z[0], a, b2[0], b2[1], r_z[0]);
          }
        }
      }

      if constexpr (V_PAD == 128) {
        const int z_vh = warp_id >> 2;
        const int z_col_base = (warp_id & 3) * 16;
        const int valid_v_local = max(0, min(64, V - z_vh * 64));
        const __nv_bfloat16* const gb_half = has_gb ? (gb_h + z_vh * 64) : nullptr;
        store_mma_16x16_to_swz64(
            smem.u.work.s_dz[z_vh],
            r_z[0],
            r_z[1],
            0,
            z_col_base,
            lane,
            valid_m,
            valid_v_local,
            gb_half,
            has_gb,
            gb_align4);
      } else {
        const int z_col_base = warp_id * 8;
        store_mma_16x8_to_swz64(
            smem.u.work.s_dz[0],
            r_z[0],
            0,
            z_col_base,
            lane,
            valid_m,
            V,
            gb_h,
            has_gb,
            gb_align4);
      }
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Stage 2: Direct-HBM RMSNorm + Sigmoid Gate Bwd (0 SMEM staging for do/op)
    // ------------------------------------------------------------------------
    {
      const int norm_vh = (V_PAD == 128) ? (lane >> 4) : 0;
      const int norm_c_loc = (V_PAD == 128) ? ((lane & 15) * 4) : (lane * 2);
      const int norm_r_base = warp_id * 2;
      const bool col_in_range = (norm_c_abs < V);

#pragma unroll
      for (int dr = 0; dr < 2; ++dr) {
        const int r = norm_r_base + dr;
        const int m_abs = m_start + r;
        const bool row_valid = (r < valid_m);
        const float rstd_val = row_valid
            ? rstd[static_cast<int64_t>(m_abs) * srstd_m + h]
            : 0.0f;

        const int s_off = swz_bf16_64(r, norm_c_loc);
        float z_f[kVPerLane];
        float do_f[kVPerLane];
        float op_f[kVPerLane];

        if constexpr (kVPerLane == 4) {
          const uint2 z_u = *reinterpret_cast<const uint2*>(smem.u.work.s_dz[norm_vh] + s_off);
          const float2 z0 = bf16x2_u32_to_f32x2(z_u.x);
          const float2 z1 = bf16x2_u32_to_f32x2(z_u.y);
          z_f[0] = z0.x; z_f[1] = z0.y; z_f[2] = z1.x; z_f[3] = z1.y;

          if (row_valid && col_in_range) {
            const __nv_bfloat16* const do_row =
                do_h + static_cast<int64_t>(m_abs) * sdo_m + norm_c_abs;
            const __nv_bfloat16* const op_row =
                op_h + static_cast<int64_t>(m_abs) * so_m + norm_c_abs;
            if (do_align8 && (norm_c_abs + 3 < V)) {
              const uint2 d_u = *reinterpret_cast<const uint2*>(do_row);
              const float2 d0 = bf16x2_u32_to_f32x2(d_u.x);
              const float2 d1 = bf16x2_u32_to_f32x2(d_u.y);
              do_f[0] = d0.x; do_f[1] = d0.y; do_f[2] = d1.x; do_f[3] = d1.y;
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                do_f[j] = (norm_c_abs + j < V) ? __bfloat162float(do_row[j]) : 0.0f;
              }
            }
            if (op_align8 && (norm_c_abs + 3 < V)) {
              const uint2 o_u = *reinterpret_cast<const uint2*>(op_row);
              const float2 o0 = bf16x2_u32_to_f32x2(o_u.x);
              const float2 o1 = bf16x2_u32_to_f32x2(o_u.y);
              op_f[0] = o0.x; op_f[1] = o0.y; op_f[2] = o1.x; op_f[3] = o1.y;
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                op_f[j] = (norm_c_abs + j < V) ? __bfloat162float(op_row[j]) : 0.0f;
              }
            }
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              do_f[j] = 0.0f;
              op_f[j] = 0.0f;
            }
          }
        } else {
          const uint32_t z_u = *reinterpret_cast<const uint32_t*>(smem.u.work.s_dz[0] + s_off);
          const float2 z0 = bf16x2_u32_to_f32x2(z_u);
          z_f[0] = z0.x; z_f[1] = z0.y;

          if (row_valid && col_in_range) {
            const __nv_bfloat16* const do_row =
                do_h + static_cast<int64_t>(m_abs) * sdo_m + norm_c_abs;
            const __nv_bfloat16* const op_row =
                op_h + static_cast<int64_t>(m_abs) * so_m + norm_c_abs;
            if (do_align4 && (norm_c_abs + 1 < V)) {
              const uint32_t d_u = *reinterpret_cast<const uint32_t*>(do_row);
              const float2 d0 = bf16x2_u32_to_f32x2(d_u);
              do_f[0] = d0.x; do_f[1] = d0.y;
            } else {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                do_f[j] = (norm_c_abs + j < V) ? __bfloat162float(do_row[j]) : 0.0f;
              }
            }
            if (op_align4 && (norm_c_abs + 1 < V)) {
              const uint32_t o_u = *reinterpret_cast<const uint32_t*>(op_row);
              const float2 o0 = bf16x2_u32_to_f32x2(o_u);
              op_f[0] = o0.x; op_f[1] = o0.y;
            } else {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                op_f[j] = (norm_c_abs + j < V) ? __bfloat162float(op_row[j]) : 0.0f;
              }
            }
          } else {
            do_f[0] = 0.0f; do_f[1] = 0.0f;
            op_f[0] = 0.0f; op_f[1] = 0.0f;
          }
        }

        float xn[kVPerLane];
        float grad_norm[kVPerLane];
        __nv_bfloat16 dz_bf[kVPerLane];
        float local_dot = 0.0f;

#pragma unroll
        for (int j = 0; j < kVPerLane; ++j) {
          const bool active = row_valid && ((norm_c_abs + j) < V);
          const float sig_j = fast_sigmoid(z_f[j]);
          const float xn_j = active ? (op_f[j] * rstd_val) : 0.0f;
          const float go_sig_j = active ? (do_f[j] * sig_j) : 0.0f;
          const float gn_j = go_sig_j * nw_reg[j];
          xn[j] = xn_j;
          grad_norm[j] = gn_j;
          local_dot = fmaf(gn_j, xn_j, local_dot);

          const float go_xn_sig = go_sig_j * xn_j;
          if (need_nw && active) {
            nw_acc[j] += go_xn_sig;
          }
          const float dz_f = active ? (go_xn_sig * nw_reg[j] * (1.0f - sig_j)) : 0.0f;
          dz_bf[j] = active ? __float2bfloat16(dz_f) : __float2bfloat16(0.0f);
          if (need_dgb && active) {
            dgb_acc[j] += __bfloat162float(dz_bf[j]);
          }
        }

        // Write dz_bf to smem.u.work.s_dz before warp shuffle (frees dz_bf regs).
        if constexpr (kVPerLane == 4) {
          *reinterpret_cast<uint2*>(smem.u.work.s_dz[norm_vh] + s_off) = make_uint2(
              pack_bf16x2(dz_bf[0], dz_bf[1]),
              pack_bf16x2(dz_bf[2], dz_bf[3]));
        } else {
          *reinterpret_cast<uint32_t*>(smem.u.work.s_dz[0] + s_off) =
              pack_bf16x2(dz_bf[0], dz_bf[1]);
        }

#pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
          local_dot += __shfl_xor_sync(0xffffffffu, local_dot, delta);
        }
        const float dot_mean = local_dot * inv_V;

        if (row_valid && col_in_range) {
          float doc_f[kVPerLane];
#pragma unroll
          for (int j = 0; j < kVPerLane; ++j) {
            doc_f[j] = rstd_val * (grad_norm[j] - xn[j] * dot_mean);
          }
          __nv_bfloat16* const doc_row =
              doc_h + static_cast<int64_t>(m_abs) * sdoc_m + norm_c_abs;
          if constexpr (kVPerLane == 4) {
            if (doc_align8 && (norm_c_abs + 3 < V)) {
              *reinterpret_cast<uint2*>(doc_row) = make_uint2(
                  f32x2_to_bf16x2_u32(doc_f[0], doc_f[1]),
                  f32x2_to_bf16x2_u32(doc_f[2], doc_f[3]));
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                if (norm_c_abs + j < V) {
                  doc_row[j] = __float2bfloat16(doc_f[j]);
                }
              }
            }
          } else {
            if (doc_align4 && (norm_c_abs + 1 < V)) {
              *reinterpret_cast<uint32_t*>(doc_row) = f32x2_to_bf16x2_u32(doc_f[0], doc_f[1]);
            } else {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                if (norm_c_abs + j < V) {
                  doc_row[j] = __float2bfloat16(doc_f[j]);
                }
              }
            }
          }
        }
      }
    }

    if (need_dgw || need_dg0) {
      __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Stage 3: r_dgw += dz^T @ g0 (single K=16 TC step, pure register accum)
    // ------------------------------------------------------------------------
    if (need_dgw) {
      const int wm = warp_id >> 2;
      const int wn = warp_id & 3;
      const int dgw_vh = (V_PAD == 128) ? wm : 0;
      const int dgw_v_loc_base = (V_PAD == 128) ? 0 : (wm * 32);
      const int dgw_rb = (R_BLOCKS == 2) ? (wn >> 1) : 0;
      const int dgw_r_loc_base = (R_BLOCKS == 2) ? ((wn & 1) * 32) : (wn * 16);
      const int dgw_v_abs_base = dgw_vh * 64 + dgw_v_loc_base;
      const int dgw_r_abs_base = dgw_rb * 64 + dgw_r_loc_base;

      if (dgw_v_abs_base < V && dgw_r_abs_base < R) {
        const int dz_k_off = (lane & 7) + ((lane & 16) >> 1);
        const int dz_v_off = dgw_v_loc_base + (lane & 8);
        const int g0_r_off = lane & 15;
        const int g0_c_off = dgw_r_loc_base + ((lane >> 4) << 3);

#pragma unroll
        for (int n_pair = 0; n_pair < R_BLOCKS; ++n_pair) {
          if (dgw_r_abs_base + n_pair * 16 < R) {
            uint32_t b[4];
            ldmatrix_x4_trans(
                b,
                smem_u32addr(smem.u.work.s_g0[dgw_rb] +
                             swz_bf16_64(g0_r_off, g0_c_off + n_pair * 16)));
#pragma unroll
            for (int m_sub = 0; m_sub < kVSub; ++m_sub) {
              if (dgw_v_abs_base + m_sub * 16 < V) {
                uint32_t a[4];
                ldmatrix_x4_trans(
                    a,
                    smem_u32addr(smem.u.work.s_dz[dgw_vh] +
                                 swz_bf16_64(dz_k_off, dz_v_off + m_sub * 16)));
                mma_m16n8k16_bf16_b2(
                    r_dgw[m_sub][n_pair * 2 + 0], a, b[0], b[1], r_dgw[m_sub][n_pair * 2 + 0]);
                mma_m16n8k16_bf16_b2(
                    r_dgw[m_sub][n_pair * 2 + 1], a, b[2], b[3], r_dgw[m_sub][n_pair * 2 + 1]);
              }
            }
          }
        }
      }
    }

    // ------------------------------------------------------------------------
    // Stage 4: dg0_f32[m_start:m_start+valid_m, :] += dz @ gw_h (L2-hot v2 red)
    // ------------------------------------------------------------------------
    if (need_dg0) {
      const int dg0_rb = (R_BLOCKS == 2) ? (warp_id >> 2) : 0;
      const int dg0_c_base = (R_BLOCKS == 2) ? ((warp_id & 3) * 16) : (warp_id * 8);
      const int dg0_c_abs_base = dg0_rb * 64 + dg0_c_base;

      if (dg0_c_abs_base < R) {
        float r_dg0[kDg0N][4];
#pragma unroll
        for (int n = 0; n < kDg0N; ++n) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            r_dg0[n][e] = 0.0f;
          }
        }

        const int a_r16 = lane & 15;
        const int a_c_off = (lane >> 4) << 3;
        const int b_r_off = lane & 15;
        const int b_c_off = (lane >> 4) << 3;

#pragma unroll
        for (int vh = 0; vh < kVHalves; ++vh) {
          const int v_base = vh * 64;
          if (v_base >= V) {
            break;
          }
#pragma unroll
          for (int kk = 0; kk < 64; kk += 16) {
            if (v_base + kk >= V) {
              break;
            }
            uint32_t a[4];
            ldmatrix_x4(
                a, smem_u32addr(smem.u.work.s_dz[vh] + swz_bf16_64(a_r16, kk + a_c_off)));
            if constexpr (R_BLOCKS == 2) {
              uint32_t b[4];
              ldmatrix_x4_trans(
                  b,
                  smem_u32addr(smem.s_gw[dg0_rb] +
                               swz_bf16_64(v_base + kk + b_r_off, dg0_c_base + b_c_off)));
              mma_m16n8k16_bf16_b2(r_dg0[0], a, b[0], b[1], r_dg0[0]);
              mma_m16n8k16_bf16_b2(r_dg0[1], a, b[2], b[3], r_dg0[1]);
            } else {
              uint32_t b2[2];
              ldmatrix_x2_trans(
                  b2,
                  smem_u32addr(smem.s_gw[0] +
                               swz_bf16_64(v_base + kk + b_r_off, dg0_c_base)));
              mma_m16n8k16_bf16_b2(r_dg0[0], a, b2[0], b2[1], r_dg0[0]);
            }
          }
        }

        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int c_off = (lane & 3) << 1;
#pragma unroll
        for (int n = 0; n < kDg0N; ++n) {
          const int col = dg0_c_abs_base + n * 8 + c_off;
          if (col < R) {
            if (r0 < valid_m) {
              float* const p0 = dg0_f32 + static_cast<int64_t>(m_start + r0) * R + col;
              if (col + 1 < R) {
                red_add_f32x2_global(p0, r_dg0[n][0], r_dg0[n][1]);
              } else {
                atomicAdd(p0, r_dg0[n][0]);
              }
            }
            if (r1 < valid_m) {
              float* const p1 = dg0_f32 + static_cast<int64_t>(m_start + r1) * R + col;
              if (col + 1 < R) {
                red_add_f32x2_global(p1, r_dg0[n][2], r_dg0[n][3]);
              } else {
                atomicAdd(p1, r_dg0[n][2]);
              }
            }
          }
        }
      }
    }
  }  // end for tile

  // 4. CTA Exit (ONCE per CTA — ZERO ATOMICS!).
  if (need_dgw) {
    float* const dgw_bh = partial_dgw_f32 +
        (static_cast<int64_t>(g_m) * HV + h) * static_cast<int64_t>(V) * R;
    const int wm = warp_id >> 2;
    const int wn = warp_id & 3;
    const int dgw_v_abs_base = (V_PAD == 128) ? (wm * 64) : (wm * 32);
    const int dgw_r_abs_base = (R_BLOCKS == 2) ? (wn * 32) : (wn * 16);
    const int r_c_off = (lane & 3) << 1;
    const int lane_r0 = lane >> 2;
    const bool dgw_ptr_align8 =
        ((reinterpret_cast<uintptr_t>(dgw_bh) & 7u) == 0u) && ((R & 1) == 0);

    if (dgw_v_abs_base < V && dgw_r_abs_base < R) {
#pragma unroll
      for (int m_sub = 0; m_sub < kVSub; ++m_sub) {
        const int v0 = dgw_v_abs_base + m_sub * 16 + lane_r0;
        const int v1 = v0 + 8;
#pragma unroll
        for (int n_sub = 0; n_sub < kRSub; ++n_sub) {
          const int col = dgw_r_abs_base + n_sub * 8 + r_c_off;
          if (col < R) {
            if (v0 < V) {
              float* const p0 = dgw_bh + static_cast<int64_t>(v0) * R + col;
              if (dgw_ptr_align8 && (col + 1 < R)) {
                *reinterpret_cast<float2*>(p0) =
                    make_float2(r_dgw[m_sub][n_sub][0], r_dgw[m_sub][n_sub][1]);
              } else {
                p0[0] = r_dgw[m_sub][n_sub][0];
                if (col + 1 < R) {
                  p0[1] = r_dgw[m_sub][n_sub][1];
                }
              }
            }
            if (v1 < V) {
              float* const p1 = dgw_bh + static_cast<int64_t>(v1) * R + col;
              if (dgw_ptr_align8 && (col + 1 < R)) {
                *reinterpret_cast<float2*>(p1) =
                    make_float2(r_dgw[m_sub][n_sub][2], r_dgw[m_sub][n_sub][3]);
              } else {
                p1[0] = r_dgw[m_sub][n_sub][2];
                if (col + 1 < R) {
                  p1[1] = r_dgw[m_sub][n_sub][3];
                }
              }
            }
          }
        }
      }
    }
  }

  if (need_dgb || need_nw) {
    // Wait until all warps finish Stage 2/3/4 reads from smem.u.work before reusing s_red_f32.
    __syncthreads();
  }

  if (need_dgb) {
#pragma unroll
    for (int j = 0; j < kVPerLane; ++j) {
      smem.u.s_red_f32[warp_id][norm_c_abs + j] = dgb_acc[j];
    }
    __syncthreads();
    if (tid < V) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += smem.u.s_red_f32[w][tid];
      }
      partial_dgb_f32[(static_cast<int64_t>(g_m) * HV + h) * V + tid] = sum;
    }
  }

  if (need_nw) {
    if (need_dgb) {
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < kVPerLane; ++j) {
      smem.u.s_red_f32[warp_id][norm_c_abs + j] = nw_acc[j];
    }
    __syncthreads();
    if (tid < V) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += smem.u.s_red_f32[w][tid];
      }
      partial_nw_f32[(static_cast<int64_t>(g_m) * HV + h) * V + tid] = sum;
    }
  }
}

// ============================================================================
// Kernel 1: Pure CUDA 5-in-1 HeadwiseRMSNormGated + Low-Rank Gate Backward
//
// Resources (BM = 32, 256 threads / 8 warps, __launch_bounds__(256, 2)):
//   Static SMEM (alignas(16)):
//     - V<=128, R<=128: 36,864 B (36.0 KiB <= 48,128 B -> 2 CTAs/SM on sm_120a)
//     - V<=128, R<=256: 45,056 B (44.0 KiB <= 48,128 B -> 2 CTAs/SM on sm_120a)
//   Zero &local_var, zero cudaDeviceSynchronize(), zero dead HBM gate_4d/d_gate_4d.
// ============================================================================
template <int V_PAD, int R_BLOCKS>
__global__ __launch_bounds__(kRmsThreads, 2) void gdn2_rmsnorm_gate_bwd_main_kernel(
    const __nv_bfloat16* __restrict__ do_ptr,
    const __nv_bfloat16* __restrict__ o_pre,
    const __nv_bfloat16* __restrict__ g0,
    const __nv_bfloat16* __restrict__ gw,
    const __nv_bfloat16* __restrict__ gb,
    const void* __restrict__ norm_weight,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ do_core,
    __nv_bfloat16* __restrict__ dg0_out,
    float* __restrict__ partial_nw_f32,
    float* __restrict__ partial_dgw_f32,
    float* __restrict__ partial_dgb_f32,
    int64_t sdo_m,
    int64_t sdo_h,
    int64_t so_m,
    int64_t so_h,
    int64_t sg0_m,
    int64_t sgw_row,
    int64_t srstd_m,
    int64_t sdoc_m,
    int64_t sdoc_h,
    int64_t sdg0_m,
    int M,
    int HV,
    int V,
    int R,
    int g_split,
    uint32_t flags) {
  static_assert(V_PAD == 64 || V_PAD == 128, "V_PAD must be 64 or 128");
  static_assert(R_BLOCKS == 1 || R_BLOCKS == 2 || R_BLOCKS == 4, "R_BLOCKS must be 1, 2, or 4");

  constexpr int kVHalves = V_PAD / 64;     // 1 or 2
  constexpr int kVWarp = V_PAD / 4;        // 16 or 32
  constexpr int kWnZ = kVWarp / 8;         // 2 or 4
  constexpr int kVPerLane = V_PAD / 32;    // 2 or 4

  struct alignas(16) SmemStorage {
    alignas(16) __nv_bfloat16 s_g0[R_BLOCKS][kRmsBm * 64];
    alignas(16) __nv_bfloat16 s_dz[kVHalves][kRmsBm * 64];
    union alignas(16) GwOrDoOp {
      alignas(16) __nv_bfloat16 s_gw[V_PAD * 64];
      struct alignas(16) DoOp {
        alignas(16) __nv_bfloat16 s_do[kVHalves][kRmsBm * 64];
        alignas(16) __nv_bfloat16 s_op[kVHalves][kRmsBm * 64];
      } do_op;
    } u;
    alignas(16) float s_red_f32[8][V_PAD];
  };
  static_assert(sizeof(SmemStorage) <= 48128, "Static SMEM must stay <= 48,128 B for 2 CTAs/SM on sm_120a");
  alignas(16) __shared__ SmemStorage smem;

  const bool norm_w_is_fp32 = (flags & kRmsFlagNormWFp32) != 0u;
  const bool has_gb         = (flags & kRmsFlagHasGb) != 0u;
  const bool need_dg0       = (flags & kRmsFlagNeedDg0) != 0u;
  const bool need_nw        = (flags & kRmsFlagNeedNw) != 0u;
  const bool need_dgw       = (flags & kRmsFlagNeedDgw) != 0u;
  const bool need_dgb       = (flags & kRmsFlagNeedDgb) != 0u;
  const bool g0_align16     = (flags & kRmsFlagG0Align16) != 0u;
  const bool gw_align16     = (flags & kRmsFlagGwAlign16) != 0u;
  const bool do_align16     = (flags & kRmsFlagDoAlign16) != 0u;
  const bool op_align16     = (flags & kRmsFlagOpAlign16) != 0u;
  const bool doc_align8     = (flags & kRmsFlagDocAlign8) != 0u;
  const bool doc_align4     = (flags & kRmsFlagDocAlign4) != 0u;
  const bool dg0_align16    = (flags & kRmsFlagDg0Align16) != 0u;
  const bool dg0_align8     = (flags & kRmsFlagDg0Align8) != 0u;
  const bool dg0_align4     = (flags & kRmsFlagDg0Align4) != 0u;
  const bool gb_align4      = (flags & kRmsFlagGbAlign4) != 0u;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;   // 0..7
  const int lane = tid & 31;      // 0..31
  const int wm = warp_id >> 2;    // 0..1 (16-row half)
  const int wn = warp_id & 3;     // 0..3 (col block)

  const int m_start = static_cast<int>(blockIdx.x) * kRmsBm;
  if (m_start >= M) {
    return;
  }
  const int valid_m = min(kRmsBm, M - m_start);
  const int bucket = static_cast<int>(blockIdx.x) % g_split;
  const float inv_V = 1.0f / static_cast<float>(V);

  const __nv_bfloat16* const do_cta = do_ptr + static_cast<int64_t>(m_start) * sdo_m;
  const __nv_bfloat16* const op_cta = o_pre + static_cast<int64_t>(m_start) * so_m;
  const __nv_bfloat16* const g0_cta = g0 + static_cast<int64_t>(m_start) * sg0_m;
  __nv_bfloat16* const doc_cta = do_core + static_cast<int64_t>(m_start) * sdoc_m;

  // 1. Load g0[valid_m, R] into smem.s_g0 ONCE (resident across all HV heads).
  bool issued_cp = false;
#pragma unroll
  for (int rb = 0; rb < R_BLOCKS; ++rb) {
    if (rb * 64 < R) {
      load_32x64_swz(smem.s_g0[rb], g0_cta, sg0_m, valid_m, R, rb * 64, g0_align16, tid);
      if (g0_align16) {
        issued_cp = true;
      }
    }
  }

  // 2. Keep norm_weight and nw_acc in FP32 registers across all HV heads.
  const int norm_vh = (V_PAD == 128) ? (lane >> 4) : 0;
  const int norm_c_loc = (V_PAD == 128) ? ((lane & 15) * 4) : (lane * 2);
  const int norm_c_abs = norm_vh * 64 + norm_c_loc;
  const int norm_r_base = warp_id * 4;

  float nw_reg[kVPerLane];
  float nw_acc[kVPerLane];
#pragma unroll
  for (int j = 0; j < kVPerLane; ++j) {
    const int v_idx = norm_c_abs + j;
    nw_reg[j] = (v_idx < V) ? load_norm_w_f32(norm_weight, v_idx, norm_w_is_fp32) : 0.0f;
    nw_acc[j] = 0.0f;
  }

  // 3. Resident r_dg0 accumulators across all HV heads (0 cross-head HBM partials).
  float r_dg0[R_BLOCKS][2][4];
#pragma unroll
  for (int rb = 0; rb < R_BLOCKS; ++rb) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        r_dg0[rb][n][e] = 0.0f;
      }
    }
  }

  if (issued_cp) {
    cp_async_commit();
    cp_async_wait_all();
  }
  __syncthreads();

  // Precompute warp MMA coordinates.
  const int a_r = wm * 16 + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_n_off_x4 = (lane & 7) + ((lane & 16) >> 1);
  const int b_k_off_x4 = lane & 8;
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

  // 4. Loop over heads h = 0 .. HV - 1.
  for (int h = 0; h < HV; ++h) {
    const __nv_bfloat16* const gw_h = gw + static_cast<int64_t>(h) * V * sgw_row;
    const __nv_bfloat16* const gb_h = has_gb ? (gb + static_cast<int64_t>(h) * V) : nullptr;

    // ------------------------------------------------------------------------
    // Stage 1: z = g0 @ gw_h^T + gb_h (TC m16n8k16, tile R in 64-col slices)
    // ------------------------------------------------------------------------
    float r_z[kWnZ][4];
#pragma unroll
    for (int n = 0; n < kWnZ; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        r_z[n][e] = 0.0f;
      }
    }

#pragma unroll
    for (int rb = 0; rb < R_BLOCKS; ++rb) {
      if (rb * 64 >= R) {
        break;
      }
      if (rb > 0) {
        __syncthreads();
      }
      load_vx64_gw_swz<V_PAD>(smem.u.s_gw, gw_h, sgw_row, V, R, rb * 64, gw_align16, tid);
      if (gw_align16) {
        cp_async_commit();
        cp_async_wait_all();
      }
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < 64; kk += 16) {
        if (rb * 64 + kk >= R) {
          break;
        }
        uint32_t a[4];
        ldmatrix_x4(a, smem_u32addr(smem.s_g0[rb] + swz_bf16_64(a_r, kk + a_c_off)));

#pragma unroll
        for (int n2 = 0; n2 < kWnZ; n2 += 2) {
          uint32_t b[4];
          const int v_row = wn * kVWarp + n2 * 8 + b_n_off_x4;
          ldmatrix_x4(b, smem_u32addr(smem.u.s_gw + swz_bf16_64(v_row, kk + b_k_off_x4)));
          mma_m16n8k16_bf16_b2(r_z[n2 + 0], a, b[0], b[1], r_z[n2 + 0]);
          mma_m16n8k16_bf16_b2(r_z[n2 + 1], a, b[2], b[3], r_z[n2 + 1]);
        }
      }
    }

    // Store bf16(z + gb) -> smem.s_dz
    {
      const int z_vh = (V_PAD == 128) ? (wn >> 1) : 0;
      const int z_col_base = (V_PAD == 128) ? ((wn & 1) * 32) : (wn * 16);
      const int valid_v_local = max(0, min(64, V - z_vh * 64));
      const __nv_bfloat16* const gb_half = has_gb ? (gb_h + z_vh * 64) : nullptr;
#pragma unroll
      for (int n2 = 0; n2 < kWnZ; n2 += 2) {
        store_mma_16x16_to_swz64(
            smem.s_dz[z_vh],
            r_z[n2 + 0],
            r_z[n2 + 1],
            wm * 16,
            z_col_base + n2 * 8,
            lane,
            valid_m,
            valid_v_local,
            gb_half,
            has_gb,
            gb_align4);
      }
    }
    // Wait until all warps finish reading smem.u.s_gw and writing smem.s_dz.
    __syncthreads();

    // ------------------------------------------------------------------------
    // Stage 2: Load do_h & o_pre_h into smem.u.do_op (reuses s_gw), compute
    //          RMSNorm + sigmoid gate bwd -> write do_core, s_dz, nw_acc, dgb.
    // ------------------------------------------------------------------------
    {
      const __nv_bfloat16* const do_h = do_cta + static_cast<int64_t>(h) * sdo_h;
      const __nv_bfloat16* const op_h = op_cta + static_cast<int64_t>(h) * so_h;
      bool do_op_cp = false;
#pragma unroll
      for (int vh = 0; vh < kVHalves; ++vh) {
        if (vh * 64 < V) {
          load_32x64_swz(smem.u.do_op.s_do[vh], do_h, sdo_m, valid_m, V, vh * 64, do_align16, tid);
          load_32x64_swz(smem.u.do_op.s_op[vh], op_h, so_m, valid_m, V, vh * 64, op_align16, tid);
          if (do_align16 || op_align16) {
            do_op_cp = true;
          }
        }
      }
      if (do_op_cp) {
        cp_async_commit();
        cp_async_wait_all();
      }
      __syncthreads();
    }

    float dz_sum[kVPerLane];
#pragma unroll
    for (int j = 0; j < kVPerLane; ++j) {
      dz_sum[j] = 0.0f;
    }

#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int r = norm_r_base + dr;
      const int m_abs = m_start + r;
      const bool row_valid = (r < valid_m);
      const float rstd_val = row_valid
          ? rstd[static_cast<int64_t>(m_abs) * srstd_m + h]
          : 0.0f;

      const int s_off = swz_bf16_64(r, norm_c_loc);
      float z_f[kVPerLane];
      float do_f[kVPerLane];
      float op_f[kVPerLane];

      if constexpr (kVPerLane == 4) {
        const uint2 z_u = *reinterpret_cast<const uint2*>(smem.s_dz[norm_vh] + s_off);
        const uint2 d_u = *reinterpret_cast<const uint2*>(smem.u.do_op.s_do[norm_vh] + s_off);
        const uint2 o_u = *reinterpret_cast<const uint2*>(smem.u.do_op.s_op[norm_vh] + s_off);
        const float2 z0 = bf16x2_u32_to_f32x2(z_u.x);
        const float2 z1 = bf16x2_u32_to_f32x2(z_u.y);
        const float2 d0 = bf16x2_u32_to_f32x2(d_u.x);
        const float2 d1 = bf16x2_u32_to_f32x2(d_u.y);
        const float2 o0 = bf16x2_u32_to_f32x2(o_u.x);
        const float2 o1 = bf16x2_u32_to_f32x2(o_u.y);
        z_f[0] = z0.x; z_f[1] = z0.y; z_f[2] = z1.x; z_f[3] = z1.y;
        do_f[0] = d0.x; do_f[1] = d0.y; do_f[2] = d1.x; do_f[3] = d1.y;
        op_f[0] = o0.x; op_f[1] = o0.y; op_f[2] = o1.x; op_f[3] = o1.y;
      } else {
        const uint32_t z_u = *reinterpret_cast<const uint32_t*>(smem.s_dz[0] + s_off);
        const uint32_t d_u = *reinterpret_cast<const uint32_t*>(smem.u.do_op.s_do[0] + s_off);
        const uint32_t o_u = *reinterpret_cast<const uint32_t*>(smem.u.do_op.s_op[0] + s_off);
        const float2 z0 = bf16x2_u32_to_f32x2(z_u);
        const float2 d0 = bf16x2_u32_to_f32x2(d_u);
        const float2 o0 = bf16x2_u32_to_f32x2(o_u);
        z_f[0] = z0.x; z_f[1] = z0.y;
        do_f[0] = d0.x; do_f[1] = d0.y;
        op_f[0] = o0.x; op_f[1] = o0.y;
      }

      float sig[kVPerLane];
      float xn[kVPerLane];
      float go_sig[kVPerLane];
      float grad_norm[kVPerLane];
      float local_dot = 0.0f;

#pragma unroll
      for (int j = 0; j < kVPerLane; ++j) {
        const bool active = row_valid && ((norm_c_abs + j) < V);
        sig[j] = fast_sigmoid(z_f[j]);
        xn[j] = active ? (op_f[j] * rstd_val) : 0.0f;
        go_sig[j] = active ? (do_f[j] * sig[j]) : 0.0f;
        grad_norm[j] = go_sig[j] * nw_reg[j];
        local_dot = fmaf(grad_norm[j], xn[j], local_dot);
      }

#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        local_dot += __shfl_xor_sync(0xffffffffu, local_dot, delta);
      }
      const float dot_mean = local_dot * inv_V;

      float doc_f[kVPerLane];
      __nv_bfloat16 dz_bf[kVPerLane];
#pragma unroll
      for (int j = 0; j < kVPerLane; ++j) {
        const bool active = row_valid && ((norm_c_abs + j) < V);
        doc_f[j] = rstd_val * (grad_norm[j] - xn[j] * dot_mean);
        const float go_xn_sig = go_sig[j] * xn[j];
        if (need_nw && active) {
          nw_acc[j] += go_xn_sig;
        }
        const float dz_f = active ? (go_xn_sig * nw_reg[j] * (1.0f - sig[j])) : 0.0f;
        dz_bf[j] = active ? __float2bfloat16(dz_f) : __float2bfloat16(0.0f);
        if (need_dgb && active) {
          dz_sum[j] += __bfloat162float(dz_bf[j]);
        }
      }

      if constexpr (kVPerLane == 4) {
        *reinterpret_cast<uint2*>(smem.s_dz[norm_vh] + s_off) = make_uint2(
            pack_bf16x2(dz_bf[0], dz_bf[1]),
            pack_bf16x2(dz_bf[2], dz_bf[3]));
      } else {
        *reinterpret_cast<uint32_t*>(smem.s_dz[0] + s_off) = pack_bf16x2(dz_bf[0], dz_bf[1]);
      }

      if (row_valid && norm_c_abs < V) {
        __nv_bfloat16* const doc_row =
            doc_cta + static_cast<int64_t>(r) * sdoc_m + static_cast<int64_t>(h) * sdoc_h + norm_c_abs;
        if constexpr (kVPerLane == 4) {
          if (doc_align8 && (norm_c_abs + 3 < V)) {
            *reinterpret_cast<uint2*>(doc_row) = make_uint2(
                f32x2_to_bf16x2_u32(doc_f[0], doc_f[1]),
                f32x2_to_bf16x2_u32(doc_f[2], doc_f[3]));
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (norm_c_abs + j < V) {
                doc_row[j] = __float2bfloat16(doc_f[j]);
              }
            }
          }
        } else {
          if (doc_align4 && (norm_c_abs + 1 < V)) {
            *reinterpret_cast<uint32_t*>(doc_row) = f32x2_to_bf16x2_u32(doc_f[0], doc_f[1]);
          } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              if (norm_c_abs + j < V) {
                doc_row[j] = __float2bfloat16(doc_f[j]);
              }
            }
          }
        }
      }
    }

    if (need_dgb) {
#pragma unroll
      for (int j = 0; j < kVPerLane; ++j) {
        smem.s_red_f32[warp_id][norm_c_abs + j] = dz_sum[j];
      }
    }
    __syncthreads();

    if (need_dgb && tid < V) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += smem.s_red_f32[w][tid];
      }
      atomicAdd(
          partial_dgb_f32 + static_cast<int64_t>(bucket) * HV * V + static_cast<int64_t>(h) * V + tid,
          sum);
    }

    // Prefetch gw_h (rb = 0) into smem.u.s_gw concurrently with wgrad (wgrad does not touch s_gw).
    if (need_dg0) {
      load_vx64_gw_swz<V_PAD>(smem.u.s_gw, gw_h, sgw_row, V, R, 0, gw_align16, tid);
      if (gw_align16) {
        cp_async_commit();
      }
    }

    // ------------------------------------------------------------------------
    // Stage 3: wgrad: partial_dgw[bucket, h] += d_z^T @ g0 (TC m16n8k16)
    // ------------------------------------------------------------------------
    if (need_dgw) {
      float* const dgw_bh = partial_dgw_f32 +
          (static_cast<int64_t>(bucket) * HV + h) * static_cast<int64_t>(V) * R;
      const int dz_k_off = (lane & 7) + ((lane & 16) >> 1);
      const int dz_v_off = wm * 32 + (lane & 8);
      const int g0_r_off = lane & 15;
      const int g0_c_off = wn * 16 + ((lane >> 4) << 3);

#pragma unroll
      for (int vh = 0; vh < kVHalves; ++vh) {
        const int v_base = vh * 64;
        if (v_base >= V) {
          break;
        }
#pragma unroll
        for (int rb = 0; rb < R_BLOCKS; ++rb) {
          const int r_base = rb * 64;
          if (r_base >= R) {
            break;
          }
          float acc[2][2][4];
#pragma unroll
          for (int m_sub = 0; m_sub < 2; ++m_sub) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                acc[m_sub][n][e] = 0.0f;
              }
            }
          }

#pragma unroll
          for (int kk = 0; kk < kRmsBm; kk += 16) {
            uint32_t b[4];
            ldmatrix_x4_trans(
                b, smem_u32addr(smem.s_g0[rb] + swz_bf16_64(kk + g0_r_off, g0_c_off)));
#pragma unroll
            for (int m_sub = 0; m_sub < 2; ++m_sub) {
              uint32_t a[4];
              ldmatrix_x4_trans(
                  a, smem_u32addr(smem.s_dz[vh] + swz_bf16_64(kk + dz_k_off, dz_v_off + m_sub * 16)));
              mma_m16n8k16_bf16_b2(acc[m_sub][0], a, b[0], b[1], acc[m_sub][0]);
              mma_m16n8k16_bf16_b2(acc[m_sub][1], a, b[2], b[3], acc[m_sub][1]);
            }
          }

          const int r_c_off = (lane & 3) << 1;
#pragma unroll
          for (int m_sub = 0; m_sub < 2; ++m_sub) {
            const int v0 = v_base + wm * 32 + m_sub * 16 + (lane >> 2);
            const int v1 = v0 + 8;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
              const int col = r_base + wn * 16 + n * 8 + r_c_off;
              if (col < R) {
                if (v0 < V) {
                  atomicAdd(dgw_bh + static_cast<int64_t>(v0) * R + col + 0, acc[m_sub][n][0]);
                  atomicAdd(dgw_bh + static_cast<int64_t>(v0) * R + col + 1, acc[m_sub][n][1]);
                }
                if (v1 < V) {
                  atomicAdd(dgw_bh + static_cast<int64_t>(v1) * R + col + 0, acc[m_sub][n][2]);
                  atomicAdd(dgw_bh + static_cast<int64_t>(v1) * R + col + 1, acc[m_sub][n][3]);
                }
              }
            }
          }
        }
      }
    }

    // ------------------------------------------------------------------------
    // Stage 4: dgrad: r_dg0 += d_z @ gw_h (TC m16n8k16, across R_BLOCKS)
    // ------------------------------------------------------------------------
    if (need_dg0) {
#pragma unroll
      for (int rb = 0; rb < R_BLOCKS; ++rb) {
        if (rb * 64 >= R) {
          break;
        }
        if (rb > 0) {
          __syncthreads();
          load_vx64_gw_swz<V_PAD>(smem.u.s_gw, gw_h, sgw_row, V, R, rb * 64, gw_align16, tid);
          if (gw_align16) {
            cp_async_commit();
          }
        }
        if (gw_align16) {
          cp_async_wait_all();
        }
        __syncthreads();

#pragma unroll
        for (int vh = 0; vh < kVHalves; ++vh) {
          const int v_base = vh * 64;
          if (v_base >= V) {
            break;
          }
#pragma unroll
          for (int kk = 0; kk < 64; kk += 16) {
            if (v_base + kk >= V) {
              break;
            }
            uint32_t a[4];
            uint32_t b[4];
            ldmatrix_x4(a, smem_u32addr(smem.s_dz[vh] + swz_bf16_64(a_r, kk + a_c_off)));
            ldmatrix_x4_trans(
                b, smem_u32addr(smem.u.s_gw + swz_bf16_64(v_base + kk + b_r_off, wn * 16 + b_c_off)));
            mma_m16n8k16_bf16_b2(r_dg0[rb][0], a, b[0], b[1], r_dg0[rb][0]);
            mma_m16n8k16_bf16_b2(r_dg0[rb][1], a, b[2], b[3], r_dg0[rb][1]);
          }
        }
      }
    }

    if ((h + 1 < HV) && (need_dg0 || need_dgw)) {
      __syncthreads();
    }
  }  // end for h

  // 5. Emit partial_nw_f32[blockIdx.x, V] (1 write per CTA, zero atomics).
  if (need_nw) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kVPerLane; ++j) {
      smem.s_red_f32[warp_id][norm_c_abs + j] = nw_acc[j];
    }
    __syncthreads();
    if (tid < V) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += smem.s_red_f32[w][tid];
      }
      partial_nw_f32[static_cast<int64_t>(blockIdx.x) * V + tid] = sum;
    }
  }

  // 6. Emit dg0_out[valid_m, R] using explicit output stride sdg0_m >= R.
  if (need_dg0) {
    __nv_bfloat16* const dg0_cta = dg0_out + static_cast<int64_t>(m_start) * sdg0_m;
#pragma unroll
    for (int rb = 0; rb < R_BLOCKS; ++rb) {
      const int r_base = rb * 64;
      if (r_base >= R) {
        break;
      }
      __syncthreads();
      const int valid_r_local = min(64, R - r_base);
      store_mma_16x16_to_swz64(
          smem.s_dz[0],
          r_dg0[rb][0],
          r_dg0[rb][1],
          wm * 16,
          wn * 16,
          lane,
          valid_m,
          valid_r_local,
          nullptr,
          false,
          false);
      __syncthreads();

      const int row = tid >> 3;           // 0..31
      const int c_loc = (tid & 7) << 3;   // 0, 8, ..., 56
      const int c_abs = r_base + c_loc;
      if (row < valid_m && c_abs < R) {
        const __nv_bfloat16* const s_ptr = smem.s_dz[0] + swz_bf16_64(row, c_loc);
        __nv_bfloat16* const g_ptr = dg0_cta + static_cast<int64_t>(row) * sdg0_m + c_abs;
        if (dg0_align16) {
          *reinterpret_cast<uint4*>(g_ptr) = *reinterpret_cast<const uint4*>(s_ptr);
        } else {
          const uint4 val = *reinterpret_cast<const uint4*>(s_ptr);
          if (dg0_align8) {
            uint2* const g2 = reinterpret_cast<uint2*>(g_ptr);
            g2[0] = make_uint2(val.x, val.y);
            g2[1] = make_uint2(val.z, val.w);
          } else if (dg0_align4) {
            uint32_t* const g1 = reinterpret_cast<uint32_t*>(g_ptr);
            g1[0] = val.x;
            g1[1] = val.y;
            g1[2] = val.z;
            g1[3] = val.w;
          } else {
            const float2 f0 = bf16x2_u32_to_f32x2(val.x);
            const float2 f1 = bf16x2_u32_to_f32x2(val.y);
            const float2 f2 = bf16x2_u32_to_f32x2(val.z);
            const float2 f3 = bf16x2_u32_to_f32x2(val.w);
            g_ptr[0] = __float2bfloat16(f0.x);
            g_ptr[1] = __float2bfloat16(f0.y);
            g_ptr[2] = __float2bfloat16(f1.x);
            g_ptr[3] = __float2bfloat16(f1.y);
            g_ptr[4] = __float2bfloat16(f2.x);
            g_ptr[5] = __float2bfloat16(f2.y);
            g_ptr[6] = __float2bfloat16(f3.x);
            g_ptr[7] = __float2bfloat16(f3.y);
          }
        }
      }
    }
  }
}

// ============================================================================
// Kernel 2: Deterministic Final Reduction (d_norm_weight, dg_w, dg_b) +
//           Optional dg0_f32 -> dg0_out BF16 Cast (single launch)
// Supports inplace += accumulation on dg_w and dg_b without PyTorch fallback.
// ============================================================================
__global__ __launch_bounds__(kRmsThreads, 2) void gdn2_rmsnorm_gate_bwd_reduce_kernel(
    const float* __restrict__ partial_nw_f32,
    const float* __restrict__ partial_dgw_f32,
    const float* __restrict__ partial_dgb_f32,
    const float* __restrict__ dg0_f32,
    void* __restrict__ d_norm_weight,
    void* __restrict__ dg_w,
    void* __restrict__ dg_b,
    __nv_bfloat16* __restrict__ dg0_out,
    int nw_rows,
    int g_split,
    int M,
    int HV,
    int V,
    int R,
    int64_t sdgw_row,
    int64_t sdg0_m,
    int nw_ctas,
    int dgb_ctas,
    int dgw_ctas,
    uint32_t flags) {
  alignas(16) __shared__ float s_nw[8][128];

  const bool norm_w_is_fp32 = (flags & kRedFlagNormWFp32) != 0u;
  const bool dgw_is_fp32    = (flags & kRedFlagDgwFp32) != 0u;
  const bool dgb_is_fp32    = (flags & kRedFlagDgbFp32) != 0u;
  const bool accum_dgw      = (flags & kRedFlagAccumDgw) != 0u;
  const bool accum_dgb      = (flags & kRedFlagAccumDgb) != 0u;
  const bool nw_align16     = (flags & kRedFlagNwAlign16) != 0u;
  const bool pdgw_align16   = (flags & kRedFlagPdgwAlign16) != 0u;
  const bool dgw_align16    = (flags & kRedFlagDgwAlign16) != 0u;
  const bool dgw_align8     = (flags & kRedFlagDgwAlign8) != 0u;
  const bool dg0_src_align16 = (flags & kRedFlagDg0SrcAlign16) != 0u;
  const bool dg0_align16    = (flags & kRedFlagDg0Align16) != 0u;
  const bool dg0_align8     = (flags & kRedFlagDg0Align8) != 0u;
  const bool dg0_align4     = (flags & kRedFlagDg0Align4) != 0u;

  const int tid = threadIdx.x;
  const int bid = static_cast<int>(blockIdx.x);

  if (bid < nw_ctas) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * 4;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int m = warp_id; m < nw_rows; m += 8) {
      if (c0 < V) {
        const float* const row = partial_nw_f32 + static_cast<int64_t>(m) * V + c0;
        if (nw_align16) {
          const float4 v = *reinterpret_cast<const float4*>(row);
          acc0 += v.x;
          acc1 += v.y;
          acc2 += v.z;
          acc3 += v.w;
        } else {
          acc0 += row[0];
          acc1 += row[1];
          acc2 += row[2];
          acc3 += row[3];
        }
      }
    }

    if (c0 < 128) {
      s_nw[warp_id][c0 + 0] = acc0;
      s_nw[warp_id][c0 + 1] = acc1;
      s_nw[warp_id][c0 + 2] = acc2;
      s_nw[warp_id][c0 + 3] = acc3;
    }
    __syncthreads();

    if (tid < V) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += s_nw[w][tid];
      }
      if (norm_w_is_fp32) {
        static_cast<float*>(d_norm_weight)[tid] = sum;
      } else {
        static_cast<__nv_bfloat16*>(d_norm_weight)[tid] = __float2bfloat16(sum);
      }
    }
    return;
  }

  if (bid < nw_ctas + dgb_ctas) {
    const int hv_v = HV * V;
    const int idx = (bid - nw_ctas) * kRmsThreads + tid;
    if (idx < hv_v) {
      float sum = 0.0f;
      for (int b = 0; b < g_split; ++b) {
        sum += partial_dgb_f32[static_cast<int64_t>(b) * hv_v + idx];
      }
      if (dgb_is_fp32) {
        float* const out_f = static_cast<float*>(dg_b);
        out_f[idx] = accum_dgb ? (out_f[idx] + sum) : sum;
      } else {
        __nv_bfloat16* const out_b = static_cast<__nv_bfloat16*>(dg_b);
        const float prev = accum_dgb ? __bfloat162float(out_b[idx]) : 0.0f;
        out_b[idx] = __float2bfloat16(prev + sum);
      }
    }
    return;
  }

  if (bid < nw_ctas + dgb_ctas + dgw_ctas) {
    // Reduce partial_dgw_f32[g_split, HV*V, R] -> dg_w[HV*V, R].
    const int r_vec = R >> 2;
    const int64_t hv_v = static_cast<int64_t>(HV) * V;
    const int64_t total_vec = hv_v * r_vec;
    const int64_t vec_idx = static_cast<int64_t>(bid - nw_ctas - dgb_ctas) * kRmsThreads + tid;
    if (vec_idx >= total_vec) {
      return;
    }

    const int64_t row = vec_idx / r_vec;
    const int col4 = static_cast<int>(vec_idx % r_vec) * 4;
    const int64_t plane_stride = hv_v * R;
    const int64_t src_off = row * R + col4;

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    for (int b = 0; b < g_split; ++b) {
      const float* const p = partial_dgw_f32 + static_cast<int64_t>(b) * plane_stride + src_off;
      if (pdgw_align16) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        s0 += v.x;
        s1 += v.y;
        s2 += v.z;
        s3 += v.w;
      } else {
        s0 += p[0];
        s1 += p[1];
        s2 += p[2];
        s3 += p[3];
      }
    }

    const int64_t dst_off = row * sdgw_row + col4;
    if (dgw_is_fp32) {
      float* const dst = static_cast<float*>(dg_w) + dst_off;
      if (accum_dgw) {
        if (dgw_align16) {
          const float4 prev = *reinterpret_cast<const float4*>(dst);
          *reinterpret_cast<float4*>(dst) = make_float4(prev.x + s0, prev.y + s1, prev.z + s2, prev.w + s3);
        } else {
          dst[0] += s0;
          dst[1] += s1;
          dst[2] += s2;
          dst[3] += s3;
        }
      } else {
        if (dgw_align16) {
          *reinterpret_cast<float4*>(dst) = make_float4(s0, s1, s2, s3);
        } else {
          dst[0] = s0;
          dst[1] = s1;
          dst[2] = s2;
          dst[3] = s3;
        }
      }
    } else {
      __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(dg_w) + dst_off;
      if (accum_dgw) {
        if (dgw_align8) {
          const uint2 prev_u = *reinterpret_cast<const uint2*>(dst);
          const float2 p01 = bf16x2_u32_to_f32x2(prev_u.x);
          const float2 p23 = bf16x2_u32_to_f32x2(prev_u.y);
          *reinterpret_cast<uint2*>(dst) = make_uint2(
              f32x2_to_bf16x2_u32(p01.x + s0, p01.y + s1),
              f32x2_to_bf16x2_u32(p23.x + s2, p23.y + s3));
        } else {
          dst[0] = __float2bfloat16(__bfloat162float(dst[0]) + s0);
          dst[1] = __float2bfloat16(__bfloat162float(dst[1]) + s1);
          dst[2] = __float2bfloat16(__bfloat162float(dst[2]) + s2);
          dst[3] = __float2bfloat16(__bfloat162float(dst[3]) + s3);
        }
      } else {
        if (dgw_align8) {
          *reinterpret_cast<uint2*>(dst) = make_uint2(
              f32x2_to_bf16x2_u32(s0, s1),
              f32x2_to_bf16x2_u32(s2, s3));
        } else {
          dst[0] = __float2bfloat16(s0);
          dst[1] = __float2bfloat16(s1);
          dst[2] = __float2bfloat16(s2);
          dst[3] = __float2bfloat16(s3);
        }
      }
    }
    return;
  }

  // Remaining CTAs cast dg0_f32[M, R] -> dg0_out[M, R] honoring sdg0_m and alignment.
  const int r_vec8 = R >> 3;
  const int64_t total_vec8 = static_cast<int64_t>(M) * r_vec8;
  const int64_t vec_idx =
      static_cast<int64_t>(bid - nw_ctas - dgb_ctas - dgw_ctas) * kRmsThreads + tid;
  if (vec_idx >= total_vec8) {
    return;
  }

  const int64_t row = vec_idx / r_vec8;
  const int col8 = static_cast<int>(vec_idx % r_vec8) * 8;
  const float* const src = dg0_f32 + row * R + col8;
  float4 v0;
  float4 v1;
  if (dg0_src_align16) {
    v0 = *reinterpret_cast<const float4*>(src + 0);
    v1 = *reinterpret_cast<const float4*>(src + 4);
  } else {
    v0 = make_float4(src[0], src[1], src[2], src[3]);
    v1 = make_float4(src[4], src[5], src[6], src[7]);
  }

  __nv_bfloat16* const dst = dg0_out + row * sdg0_m + col8;
  const uint32_t u0 = f32x2_to_bf16x2_u32(v0.x, v0.y);
  const uint32_t u1 = f32x2_to_bf16x2_u32(v0.z, v0.w);
  const uint32_t u2 = f32x2_to_bf16x2_u32(v1.x, v1.y);
  const uint32_t u3 = f32x2_to_bf16x2_u32(v1.z, v1.w);
  if (dg0_align16) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(u0, u1, u2, u3);
  } else if (dg0_align8) {
    uint2* const g2 = reinterpret_cast<uint2*>(dst);
    g2[0] = make_uint2(u0, u1);
    g2[1] = make_uint2(u2, u3);
  } else if (dg0_align4) {
    uint32_t* const g1 = reinterpret_cast<uint32_t*>(dst);
    g1[0] = u0;
    g1[1] = u1;
    g1[2] = u2;
    g1[3] = u3;
  } else {
    dst[0] = __float2bfloat16(v0.x);
    dst[1] = __float2bfloat16(v0.y);
    dst[2] = __float2bfloat16(v0.z);
    dst[3] = __float2bfloat16(v0.w);
    dst[4] = __float2bfloat16(v1.x);
    dst[5] = __float2bfloat16(v1.y);
    dst[6] = __float2bfloat16(v1.z);
    dst[7] = __float2bfloat16(v1.w);
  }
}

template <int V_PAD, int R_BLOCKS>
void launch_pers_template(
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* o_pre,
    const __nv_bfloat16* g0,
    const __nv_bfloat16* gw,
    const __nv_bfloat16* gb,
    const void* norm_weight,
    const float* rstd,
    __nv_bfloat16* do_core,
    float* dg0_f32,
    float* partial_nw_f32,
    float* partial_dgw_f32,
    float* partial_dgb_f32,
    int64_t sdo_m,
    int64_t sdo_h,
    int64_t so_m,
    int64_t so_h,
    int64_t sg0_m,
    int64_t sgw_row,
    int64_t srstd_m,
    int64_t sdoc_m,
    int64_t sdoc_h,
    int M,
    int NT_m16,
    int G_M,
    int HV,
    int V,
    int R,
    uint32_t flags,
    cudaStream_t stream) {
  static bool carveout_set = false;
  if (!carveout_set) {
    const cudaError_t err = cudaFuncSetAttribute(
        gdn2_rmsnorm_gate_bwd_pers_kernel<V_PAD, R_BLOCKS>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
    }
    carveout_set = true;
  }

  const dim3 grid(G_M, HV);
  const dim3 block(kPersThreads);
  gdn2_rmsnorm_gate_bwd_pers_kernel<V_PAD, R_BLOCKS><<<grid, block, 0, stream>>>(
      do_ptr,
      o_pre,
      g0,
      gw,
      gb,
      norm_weight,
      rstd,
      do_core,
      dg0_f32,
      partial_nw_f32,
      partial_dgw_f32,
      partial_dgb_f32,
      sdo_m,
      sdo_h,
      so_m,
      so_h,
      sg0_m,
      sgw_row,
      srstd_m,
      sdoc_m,
      sdoc_h,
      M,
      NT_m16,
      G_M,
      HV,
      V,
      R,
      flags);
}

template <int V_PAD, int R_BLOCKS>
void launch_main_template(
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* o_pre,
    const __nv_bfloat16* g0,
    const __nv_bfloat16* gw,
    const __nv_bfloat16* gb,
    const void* norm_weight,
    const float* rstd,
    __nv_bfloat16* do_core,
    __nv_bfloat16* dg0_out,
    float* partial_nw_f32,
    float* partial_dgw_f32,
    float* partial_dgb_f32,
    int64_t sdo_m,
    int64_t sdo_h,
    int64_t so_m,
    int64_t so_h,
    int64_t sg0_m,
    int64_t sgw_row,
    int64_t srstd_m,
    int64_t sdoc_m,
    int64_t sdoc_h,
    int64_t sdg0_m,
    int M,
    int NT_m,
    int HV,
    int V,
    int R,
    int g_split,
    uint32_t flags,
    cudaStream_t stream) {
  static bool carveout_set = false;
  if (!carveout_set) {
    const cudaError_t err = cudaFuncSetAttribute(
        gdn2_rmsnorm_gate_bwd_main_kernel<V_PAD, R_BLOCKS>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
    }
    carveout_set = true;
  }

  const dim3 grid(NT_m);
  const dim3 block(kRmsThreads);
  gdn2_rmsnorm_gate_bwd_main_kernel<V_PAD, R_BLOCKS><<<grid, block, 0, stream>>>(
      do_ptr,
      o_pre,
      g0,
      gw,
      gb,
      norm_weight,
      rstd,
      do_core,
      dg0_out,
      partial_nw_f32,
      partial_dgw_f32,
      partial_dgb_f32,
      sdo_m,
      sdo_h,
      so_m,
      so_h,
      sg0_m,
      sgw_row,
      srstd_m,
      sdoc_m,
      sdoc_h,
      sdg0_m,
      M,
      HV,
      V,
      R,
      g_split,
      flags);
}

}  // namespace

void launch_rmsnorm_gate_lowrank_bwd(
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* o_pre,
    const __nv_bfloat16* g0,
    const __nv_bfloat16* gw,
    const __nv_bfloat16* gb,
    const void* norm_weight,
    bool norm_w_is_fp32,
    const float* rstd,
    __nv_bfloat16* do_core,
    __nv_bfloat16* dg0_out,
    void* d_norm_weight,
    void* dg_w,
    bool dgw_is_fp32,
    void* dg_b,
    bool dgb_is_fp32,
    bool accum_wgrad_inplace,
    bool accum_bgrad_inplace,
    float* partial_nw_f32,
    float* partial_dgw_f32,
    float* partial_dgb_f32,
    int64_t sdo_m,
    int64_t sdo_h,
    int64_t so_m,
    int64_t so_h,
    int64_t sg0_m,
    int64_t sgw_row,
    int64_t srstd_m,
    int64_t sdoc_m,
    int64_t sdoc_h,
    int64_t sdg0_m,
    int64_t sdgw_row,
    int M,
    int HV,
    int V,
    int R,
    int g_split,
    cudaStream_t stream) {
  if (M <= 0 || HV <= 0 || V <= 0 || R <= 0) {
    return;
  }

  const int NT_m = (M + kRmsBm - 1) / kRmsBm;
  const int eff_g_split = std::max(1, std::min(16, (g_split > 0) ? g_split : 16));
  const bool use_persistent = (R <= 128);

  const bool has_gb   = (gb != nullptr);
  const bool need_dg0 = (dg0_out != nullptr);
  const bool need_nw  = (d_norm_weight != nullptr && partial_nw_f32 != nullptr);
  const bool need_dgw = (dg_w != nullptr && partial_dgw_f32 != nullptr);
  const bool need_dgb = (dg_b != nullptr && partial_dgb_f32 != nullptr);

  at::Tensor dg0_f32_tensor;
  float* dg0_f32_ptr = nullptr;
  int nw_rows = NT_m;
  int red_g_split = eff_g_split;

  if (use_persistent) {
    // Persistent zero-atomic path: every CTA overwrites its own partial_dgw/dgb/nw slice,
    // so zero cudaMemsetAsync is needed on partial_dgw_f32 or partial_dgb_f32.
    if (need_dg0) {
      int dev = 0;
      if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        dev = 0;
      }
      dg0_f32_tensor = at::empty(
          {static_cast<int64_t>(M), static_cast<int64_t>(R)},
          at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, static_cast<at::DeviceIndex>(dev)));
      dg0_f32_ptr = dg0_f32_tensor.data_ptr<float>();
      const size_t dg0_bytes =
          static_cast<size_t>(M) * static_cast<size_t>(R) * sizeof(float);
      cudaMemsetAsync(dg0_f32_ptr, 0, dg0_bytes, stream);
    }
  } else {
    if (need_dgw) {
      const size_t bytes =
          static_cast<size_t>(eff_g_split) * static_cast<size_t>(HV) * V * R * sizeof(float);
      cudaMemsetAsync(partial_dgw_f32, 0, bytes, stream);
    }
    if (need_dgb) {
      const size_t bytes =
          static_cast<size_t>(eff_g_split) * static_cast<size_t>(HV) * V * sizeof(float);
      cudaMemsetAsync(partial_dgb_f32, 0, bytes, stream);
    }
  }

  const bool g0_align16 =
      ((reinterpret_cast<uintptr_t>(g0) & 15u) == 0u) && ((sg0_m & 7) == 0);
  const bool gw_align16 =
      ((reinterpret_cast<uintptr_t>(gw) & 15u) == 0u) && ((sgw_row & 7) == 0);
  const bool do_align16 =
      ((reinterpret_cast<uintptr_t>(do_ptr) & 15u) == 0u) &&
      ((sdo_m & 7) == 0) &&
      ((sdo_h & 7) == 0);
  const bool do_align8 =
      ((reinterpret_cast<uintptr_t>(do_ptr) & 7u) == 0u) &&
      ((sdo_m & 3) == 0) &&
      ((sdo_h & 3) == 0);
  const bool do_align4 =
      ((reinterpret_cast<uintptr_t>(do_ptr) & 3u) == 0u) &&
      ((sdo_m & 1) == 0) &&
      ((sdo_h & 1) == 0);
  const bool op_align16 =
      ((reinterpret_cast<uintptr_t>(o_pre) & 15u) == 0u) &&
      ((so_m & 7) == 0) &&
      ((so_h & 7) == 0);
  const bool op_align8 =
      ((reinterpret_cast<uintptr_t>(o_pre) & 7u) == 0u) &&
      ((so_m & 3) == 0) &&
      ((so_h & 3) == 0);
  const bool op_align4 =
      ((reinterpret_cast<uintptr_t>(o_pre) & 3u) == 0u) &&
      ((so_m & 1) == 0) &&
      ((so_h & 1) == 0);
  const bool doc_align8 =
      ((reinterpret_cast<uintptr_t>(do_core) & 7u) == 0u) &&
      ((sdoc_m & 3) == 0) &&
      ((sdoc_h & 3) == 0);
  const bool doc_align4 =
      ((reinterpret_cast<uintptr_t>(do_core) & 3u) == 0u) &&
      ((sdoc_m & 1) == 0) &&
      ((sdoc_h & 1) == 0);
  const bool dg0_align16 = need_dg0 &&
      ((reinterpret_cast<uintptr_t>(dg0_out) & 15u) == 0u) && ((sdg0_m & 7) == 0);
  const bool dg0_align8 = need_dg0 &&
      ((reinterpret_cast<uintptr_t>(dg0_out) & 7u) == 0u) && ((sdg0_m & 3) == 0);
  const bool dg0_align4 = need_dg0 &&
      ((reinterpret_cast<uintptr_t>(dg0_out) & 3u) == 0u) && ((sdg0_m & 1) == 0);
  const bool gb_align4 = has_gb && ((reinterpret_cast<uintptr_t>(gb) & 3u) == 0u);

  uint32_t main_flags = 0u;
  if (norm_w_is_fp32) main_flags |= kRmsFlagNormWFp32;
  if (dgw_is_fp32)    main_flags |= kRmsFlagDgwFp32;
  if (dgb_is_fp32)    main_flags |= kRmsFlagDgbFp32;
  if (accum_wgrad_inplace) main_flags |= kRmsFlagAccumDgw;
  if (accum_bgrad_inplace) main_flags |= kRmsFlagAccumDgb;
  if (has_gb)         main_flags |= kRmsFlagHasGb;
  if (need_dg0)       main_flags |= kRmsFlagNeedDg0;
  if (need_nw)        main_flags |= kRmsFlagNeedNw;
  if (need_dgw)       main_flags |= kRmsFlagNeedDgw;
  if (need_dgb)       main_flags |= kRmsFlagNeedDgb;
  if (g0_align16)     main_flags |= kRmsFlagG0Align16;
  if (gw_align16)     main_flags |= kRmsFlagGwAlign16;
  if (do_align16)     main_flags |= kRmsFlagDoAlign16;
  if (do_align8)      main_flags |= kRmsFlagDoAlign8;
  if (do_align4)      main_flags |= kRmsFlagDoAlign4;
  if (op_align16)     main_flags |= kRmsFlagOpAlign16;
  if (op_align8)      main_flags |= kRmsFlagOpAlign8;
  if (op_align4)      main_flags |= kRmsFlagOpAlign4;
  if (doc_align8)     main_flags |= kRmsFlagDocAlign8;
  if (doc_align4)     main_flags |= kRmsFlagDocAlign4;
  if (dg0_align16)    main_flags |= kRmsFlagDg0Align16;
  if (dg0_align8)     main_flags |= kRmsFlagDg0Align8;
  if (dg0_align4)     main_flags |= kRmsFlagDg0Align4;
  if (gb_align4)      main_flags |= kRmsFlagGbAlign4;

  const int v_pad = (V <= 64) ? 64 : 128;
  const int r_blocks = (R <= 64) ? 1 : ((R <= 128) ? 2 : 4);

  if (use_persistent) {
    const int NT_m16 = (M + kPersBm - 1) / kPersBm;
    const int G_M = std::min(eff_g_split, NT_m16);
    nw_rows = G_M * HV;
    red_g_split = G_M;

    if (v_pad == 64) {
      if (r_blocks == 1) {
        launch_pers_template<64, 1>(
            do_ptr, o_pre, g0, gw, gb, norm_weight, rstd, do_core, dg0_f32_ptr,
            partial_nw_f32, partial_dgw_f32, partial_dgb_f32,
            sdo_m, sdo_h, so_m, so_h, sg0_m, sgw_row, srstd_m, sdoc_m, sdoc_h,
            M, NT_m16, G_M, HV, V, R, main_flags, stream);
      } else {
        launch_pers_template<64, 2>(
            do_ptr, o_pre, g0, gw, gb, norm_weight, rstd, do_core, dg0_f32_ptr,
            partial_nw_f32, partial_dgw_f32, partial_dgb_f32,
            sdo_m, sdo_h, so_m, so_h, sg0_m, sgw_row, srstd_m, sdoc_m, sdoc_h,
            M, NT_m16, G_M, HV, V, R, main_flags, stream);
      }
    } else {
      if (r_blocks == 1) {
        launch_pers_template<128, 1>(
            do_ptr, o_pre, g0, gw, gb, norm_weight, rstd, do_core, dg0_f32_ptr,
            partial_nw_f32, partial_dgw_f32, partial_dgb_f32,
            sdo_m, sdo_h, so_m, so_h, sg0_m, sgw_row, srstd_m, sdoc_m, sdoc_h,
            M, NT_m16, G_M, HV, V, R, main_flags, stream);
      } else {
        launch_pers_template<128, 2>(
            do_ptr, o_pre, g0, gw, gb, norm_weight, rstd, do_core, dg0_f32_ptr,
            partial_nw_f32, partial_dgw_f32, partial_dgb_f32,
            sdo_m, sdo_h, so_m, so_h, sg0_m, sgw_row, srstd_m, sdoc_m, sdoc_h,
            M, NT_m16, G_M, HV, V, R, main_flags, stream);
      }
    }
  } else {
    // Legacy R > 128 (R_BLOCKS == 4) path preserves full R <= 256 support.
    if (v_pad == 64) {
      launch_main_template<64, 4>(
          do_ptr, o_pre, g0, gw, gb, norm_weight, rstd, do_core, dg0_out,
          partial_nw_f32, partial_dgw_f32, partial_dgb_f32,
          sdo_m, sdo_h, so_m, so_h, sg0_m, sgw_row, srstd_m, sdoc_m, sdoc_h, sdg0_m,
          M, NT_m, HV, V, R, eff_g_split, main_flags, stream);
    } else {
      launch_main_template<128, 4>(
          do_ptr, o_pre, g0, gw, gb, norm_weight, rstd, do_core, dg0_out,
          partial_nw_f32, partial_dgw_f32, partial_dgb_f32,
          sdo_m, sdo_h, so_m, so_h, sg0_m, sgw_row, srstd_m, sdoc_m, sdoc_h, sdg0_m,
          M, NT_m, HV, V, R, eff_g_split, main_flags, stream);
    }
  }

  // Deterministic Final Reduction Kernel (single launch for d_norm_weight, dg_b, dg_w, + dg0 cast).
  const int nw_ctas = need_nw ? 1 : 0;
  const int dgb_ctas = need_dgb ? ((HV * V + kRmsThreads - 1) / kRmsThreads) : 0;
  const int64_t total_dgw_vec = static_cast<int64_t>(HV) * V * (R >> 2);
  const int dgw_ctas = need_dgw
      ? static_cast<int>((total_dgw_vec + kRmsThreads - 1) / kRmsThreads)
      : 0;
  const int64_t total_dg0_vec8 = static_cast<int64_t>(M) * (R >> 3);
  const int dg0_ctas = (use_persistent && need_dg0)
      ? static_cast<int>((total_dg0_vec8 + kRmsThreads - 1) / kRmsThreads)
      : 0;
  const int total_red_ctas = nw_ctas + dgb_ctas + dgw_ctas + dg0_ctas;
  if (total_red_ctas <= 0) {
    return;
  }

  const bool nw_align16 = need_nw &&
      ((reinterpret_cast<uintptr_t>(partial_nw_f32) & 15u) == 0u) && ((V & 3) == 0);
  const bool pdgw_align16 = need_dgw &&
      ((reinterpret_cast<uintptr_t>(partial_dgw_f32) & 15u) == 0u) && ((R & 3) == 0);
  const bool dgw_align16 = need_dgw && dgw_is_fp32 &&
      ((reinterpret_cast<uintptr_t>(dg_w) & 15u) == 0u) && ((sdgw_row & 3) == 0);
  const bool dgw_align8 = need_dgw && (!dgw_is_fp32) &&
      ((reinterpret_cast<uintptr_t>(dg_w) & 7u) == 0u) && ((sdgw_row & 3) == 0);
  const bool dg0_src_align16 = (dg0_ctas > 0) &&
      ((reinterpret_cast<uintptr_t>(dg0_f32_ptr) & 15u) == 0u) && ((R & 7) == 0);

  uint32_t red_flags = 0u;
  if (norm_w_is_fp32)      red_flags |= kRedFlagNormWFp32;
  if (dgw_is_fp32)         red_flags |= kRedFlagDgwFp32;
  if (dgb_is_fp32)         red_flags |= kRedFlagDgbFp32;
  if (accum_wgrad_inplace) red_flags |= kRedFlagAccumDgw;
  if (accum_bgrad_inplace) red_flags |= kRedFlagAccumDgb;
  if (nw_align16)          red_flags |= kRedFlagNwAlign16;
  if (pdgw_align16)        red_flags |= kRedFlagPdgwAlign16;
  if (dgw_align16)         red_flags |= kRedFlagDgwAlign16;
  if (dgw_align8)          red_flags |= kRedFlagDgwAlign8;
  if (dg0_src_align16)     red_flags |= kRedFlagDg0SrcAlign16;
  if (dg0_align16)         red_flags |= kRedFlagDg0Align16;
  if (dg0_align8)          red_flags |= kRedFlagDg0Align8;
  if (dg0_align4)          red_flags |= kRedFlagDg0Align4;

  gdn2_rmsnorm_gate_bwd_reduce_kernel<<<dim3(total_red_ctas), dim3(kRmsThreads), 0, stream>>>(
      partial_nw_f32,
      partial_dgw_f32,
      partial_dgb_f32,
      dg0_f32_ptr,
      d_norm_weight,
      dg_w,
      dg_b,
      dg0_out,
      nw_rows,
      red_g_split,
      M,
      HV,
      V,
      R,
      sdgw_row,
      sdg0_m,
      nw_ctas,
      dgb_ctas,
      dgw_ctas,
      red_flags);
}

}  // namespace gdn2_cuda
