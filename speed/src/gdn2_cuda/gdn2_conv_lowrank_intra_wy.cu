#include "gdn2_cuda_common.cuh"

#include <cuda_bf16.h>
#include <math.h>

namespace gdn2_cuda {

namespace {

constexpr int kM3aBT = 64;
constexpr int kM3aBC = 16;
constexpr int kM3aThreads = 256;
constexpr float kRcpLn2 = 1.442695040888963403296f;

constexpr uint32_t kM3aFlagWeightFp32    = 1u << 0;
constexpr uint32_t kM3aFlagBiasFp32      = 1u << 1;
constexpr uint32_t kM3aFlagALogFp32      = 1u << 2;
constexpr uint32_t kM3aFlagDtBiasFp32    = 1u << 3;
constexpr uint32_t kM3aFlagHasPrefix     = 1u << 4;
constexpr uint32_t kM3aFlagHasConvBias   = 1u << 5;
constexpr uint32_t kM3aFlagHasDtBias     = 1u << 6;
constexpr uint32_t kM3aFlagUseLowerBound = 1u << 7;
constexpr uint32_t kM3aFlagUseBwSigmoid  = 1u << 8;
constexpr uint32_t kM3aFlagUseWSigmoid   = 1u << 9;
constexpr uint32_t kM3aFlagBetaGuard     = 1u << 10;
constexpr uint32_t kM3aFlagBetaBLogits   = 1u << 11;

// Alignment tiers (bitmask per strided input)
constexpr uint32_t kAlignQkv16 = 1u << 0;
constexpr uint32_t kAlignQkv8  = 1u << 1;
constexpr uint32_t kAlignPre16 = 1u << 2;
constexpr uint32_t kAlignPre8  = 1u << 3;
constexpr uint32_t kAlignF016  = 1u << 4;
constexpr uint32_t kAlignF08   = 1u << 5;
constexpr uint32_t kAlignFw16  = 1u << 6;
constexpr uint32_t kAlignFw8   = 1u << 7;
constexpr uint32_t kAlignB016  = 1u << 8;
constexpr uint32_t kAlignB08   = 1u << 9;
constexpr uint32_t kAlignBw16  = 1u << 10;
constexpr uint32_t kAlignBw8   = 1u << 11;
constexpr uint32_t kAlignW016  = 1u << 12;
constexpr uint32_t kAlignW08   = 1u << 13;
constexpr uint32_t kAlignWw16  = 1u << 14;
constexpr uint32_t kAlignWw8   = 1u << 15;

__device__ __forceinline__ float load_scalar_f32(const void* ptr, int idx, bool is_fp32) {
  if (is_fp32) {
    return static_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ int swz_g_idx_64(int row, int col) {
  return ((row >> 5) << 11) + swz_f32_32x64(row & 31, col);
}

__device__ __forceinline__ uint4 load_bf16x8_aligned(
    const __nv_bfloat16* ptr,
    bool align16,
    bool align8) {
  if (align16) {
    return *reinterpret_cast<const uint4*>(ptr);
  }
  if (align8) {
    const uint2 a = *reinterpret_cast<const uint2*>(ptr);
    const uint2 b = *reinterpret_cast<const uint2*>(ptr + 4);
    return make_uint4(a.x, a.y, b.x, b.y);
  }
  return make_uint4(
      pack_bf16x2(ptr[0], ptr[1]),
      pack_bf16x2(ptr[2], ptr[3]),
      pack_bf16x2(ptr[4], ptr[5]),
      pack_bf16x2(ptr[6], ptr[7]));
}

// Load a [ROWS, COLS] (COLS in {64, 32}) BF16 tile into swizzled SMEM with arbitrary stride & alignment.
template <int SMEM_COLS, int ROWS>
__device__ __forceinline__ void load_2d_bf16_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    bool align16,
    bool align8,
    int tid) {
  constexpr int kChunksPerRow = SMEM_COLS / 8;
  constexpr int kTotalChunks = ROWS * kChunksPerRow;
  constexpr int kPasses = (kTotalChunks + kM3aThreads - 1) / kM3aThreads;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int idx = p * kM3aThreads + tid;
    if (idx < kTotalChunks) {
      const int r = idx / kChunksPerRow;
      const int c = (idx % kChunksPerRow) * 8;
      const int s_off = (SMEM_COLS == 64) ? swz_bf16_64(r, c) : swz_bf16_32(r, c);
      const bool pred = (r < valid_rows) && (c < valid_cols);
      if (align16) {
        const __nv_bfloat16* src_ptr =
            pred ? (g_src + static_cast<int64_t>(r) * row_stride + c) : g_src;
        cp_async_cg_16_pred(s_dst + s_off, src_ptr, pred);
      } else if (pred) {
        const __nv_bfloat16* src_ptr = g_src + static_cast<int64_t>(r) * row_stride + c;
        if (c + 8 <= valid_cols) {
          *reinterpret_cast<uint4*>(s_dst + s_off) = load_bf16x8_aligned(src_ptr, false, align8);
        } else {
          // Safe partial-tail fallback when valid_cols is not a multiple of 8
          uint32_t words[4] = {0u, 0u, 0u, 0u};
          const int rem = valid_cols - c;
          __nv_bfloat16 tmp0 = (rem > 0) ? src_ptr[0] : __float2bfloat16(0.0f);
          __nv_bfloat16 tmp1 = (rem > 1) ? src_ptr[1] : __float2bfloat16(0.0f);
          words[0] = pack_bf16x2(tmp0, tmp1);
          tmp0 = (rem > 2) ? src_ptr[2] : __float2bfloat16(0.0f);
          tmp1 = (rem > 3) ? src_ptr[3] : __float2bfloat16(0.0f);
          words[1] = pack_bf16x2(tmp0, tmp1);
          tmp0 = (rem > 4) ? src_ptr[4] : __float2bfloat16(0.0f);
          tmp1 = (rem > 5) ? src_ptr[5] : __float2bfloat16(0.0f);
          words[2] = pack_bf16x2(tmp0, tmp1);
          tmp0 = (rem > 6) ? src_ptr[6] : __float2bfloat16(0.0f);
          tmp1 = (rem > 7) ? src_ptr[7] : __float2bfloat16(0.0f);
          words[3] = pack_bf16x2(tmp0, tmp1);
          *reinterpret_cast<uint4*>(s_dst + s_off) = make_uint4(words[0], words[1], words[2], words[3]);
        }
      } else {
        *reinterpret_cast<uint4*>(s_dst + s_off) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
}

// Load 64 main rows + 3 halo rows for W=4 causal conv into s_x[67][64] (swz_bf16_64).
__device__ __forceinline__ void load_conv_67x64_swz(
    __nv_bfloat16* __restrict__ s_x,
    const __nv_bfloat16* __restrict__ x_batch_ch,
    const __nv_bfloat16* __restrict__ pre_batch_ch,
    int64_t x_stride_t,
    int64_t pre_stride_t,
    int t_cta,
    int T,
    int valid_cols,
    bool has_prefix,
    bool x_align16,
    bool x_align8,
    bool pre_align16,
    bool pre_align8,
    int tid) {
  // Main 64 rows -> s_x[3..66] using absolute row (3 + r) swizzle!
  {
    const __nv_bfloat16* g_src = x_batch_ch + static_cast<int64_t>(t_cta) * x_stride_t;
    const int valid_rows = max(0, min(64, T - t_cta));
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * kM3aThreads + tid;  // 0..511
      const int r = idx >> 3;                 // 0..63
      const int c = (idx & 7) << 3;           // 0, 8, ..., 56
      const int s_off = swz_bf16_64(3 + r, c);
      const bool pred = (r < valid_rows) && (c < valid_cols);
      if (x_align16) {
        const __nv_bfloat16* src_ptr =
            pred ? (g_src + static_cast<int64_t>(r) * x_stride_t + c) : g_src;
        cp_async_cg_16_pred(s_x + s_off, src_ptr, pred);
      } else if (pred) {
        const __nv_bfloat16* src_ptr = g_src + static_cast<int64_t>(r) * x_stride_t + c;
        if (c + 8 <= valid_cols) {
          *reinterpret_cast<uint4*>(s_x + s_off) = load_bf16x8_aligned(src_ptr, false, x_align8);
        } else {
          uint32_t words[4] = {0u, 0u, 0u, 0u};
          const int rem = valid_cols - c;
          __nv_bfloat16 tmp0 = (rem > 0) ? src_ptr[0] : __float2bfloat16(0.0f);
          __nv_bfloat16 tmp1 = (rem > 1) ? src_ptr[1] : __float2bfloat16(0.0f);
          words[0] = pack_bf16x2(tmp0, tmp1);
          tmp0 = (rem > 2) ? src_ptr[2] : __float2bfloat16(0.0f);
          tmp1 = (rem > 3) ? src_ptr[3] : __float2bfloat16(0.0f);
          words[1] = pack_bf16x2(tmp0, tmp1);
          tmp0 = (rem > 4) ? src_ptr[4] : __float2bfloat16(0.0f);
          tmp1 = (rem > 5) ? src_ptr[5] : __float2bfloat16(0.0f);
          words[2] = pack_bf16x2(tmp0, tmp1);
          tmp0 = (rem > 6) ? src_ptr[6] : __float2bfloat16(0.0f);
          tmp1 = (rem > 7) ? src_ptr[7] : __float2bfloat16(0.0f);
          words[3] = pack_bf16x2(tmp0, tmp1);
          *reinterpret_cast<uint4*>(s_x + s_off) = make_uint4(words[0], words[1], words[2], words[3]);
        }
      } else {
        *reinterpret_cast<uint4*>(s_x + s_off) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  // 3 halo rows -> s_x[0..2] (24 chunks total)
  if (tid < 24) {
    const int r = tid >> 3;         // 0..2
    const int c = (tid & 7) << 3;   // 0, 8, ..., 56
    const int src_t = t_cta + r - 3;
    const int s_off = swz_bf16_64(r, c);
    if (c < valid_cols) {
      if (src_t >= 0) {
        if (src_t < T) {
          const __nv_bfloat16* src = x_batch_ch + static_cast<int64_t>(src_t) * x_stride_t + c;
          if (x_align16) {
            cp_async_cg_16_pred(s_x + s_off, src, true);
          } else {
            *reinterpret_cast<uint4*>(s_x + s_off) = load_bf16x8_aligned(src, false, x_align8);
          }
        } else {
          *reinterpret_cast<uint4*>(s_x + s_off) = make_uint4(0u, 0u, 0u, 0u);
        }
      } else if (has_prefix) {
        const __nv_bfloat16* psrc = pre_batch_ch + static_cast<int64_t>(src_t + 3) * pre_stride_t + c;
        if (pre_align16) {
          cp_async_cg_16_pred(s_x + s_off, psrc, true);
        } else {
          *reinterpret_cast<uint4*>(s_x + s_off) = load_bf16x8_aligned(psrc, false, pre_align8);
        }
      } else {
        *reinterpret_cast<uint4*>(s_x + s_off) = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      *reinterpret_cast<uint4*>(s_x + s_off) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void m3a_warp_mma_nn(
    float (&acc)[WN][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int a_row_base,
    int b_col_base,
    int lane,
    int a_col_base = 0) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

#pragma unroll
  for (int kk = 0; kk < K_RED; kk += 16) {
    uint32_t a[4];
    const int a_c = a_col_base + kk + a_c_off;
    const int a_idx = (A_COLS == 64)
        ? swz_bf16_64(a_r, a_c)
        : ((A_COLS == 32) ? swz_bf16_32(a_r, a_c) : swz_bf16_16(a_r, a_c));
    ldmatrix_x4(a, smem_u32addr(s_A + a_idx));

#pragma unroll
    for (int n2 = 0; n2 < WN; n2 += 2) {
      uint32_t b[4];
      const int bc = b_col_base + n2 * 8 + b_c_off;
      const int b_idx = (B_COLS == 64)
          ? swz_bf16_64(kk + b_r_off, bc)
          : ((B_COLS == 32) ? swz_bf16_32(kk + b_r_off, bc) : swz_bf16_16(kk + b_r_off, bc));
      ldmatrix_x4_trans(b, smem_u32addr(s_B + b_idx));
      uint32_t b0[2] = {b[0], b[1]};
      uint32_t b1[2] = {b[2], b[3]};
      mma_m16n8k16_bf16(acc[n2 + 0], a, b0, acc[n2 + 0]);
      mma_m16n8k16_bf16(acc[n2 + 1], a, b1, acc[n2 + 1]);
    }
  }
}

template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void m3a_warp_mma_nt(
    float (&acc)[WN][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int a_row_base,
    int b_row_base,
    int lane) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_n_off_x4 = (lane & 7) + ((lane & 16) >> 1);
  const int b_k_off_x4 = lane & 8;

#pragma unroll
  for (int kk = 0; kk < K_RED; kk += 16) {
    uint32_t a[4];
    const int a_idx = (A_COLS == 64) ? swz_bf16_64(a_r, kk + a_c_off) : swz_bf16_32(a_r, kk + a_c_off);
    ldmatrix_x4(a, smem_u32addr(s_A + a_idx));

#pragma unroll
    for (int n2 = 0; n2 < WN; n2 += 2) {
      uint32_t b[4];
      const int br = b_row_base + n2 * 8 + b_n_off_x4;
      const int bk = kk + b_k_off_x4;
      const int b_idx = (B_COLS == 64) ? swz_bf16_64(br, bk) : swz_bf16_32(br, bk);
      ldmatrix_x4(b, smem_u32addr(s_B + b_idx));
      uint32_t b0[2] = {b[0], b[1]};
      uint32_t b1[2] = {b[2], b[3]};
      mma_m16n8k16_bf16(acc[n2 + 0], a, b0, acc[n2 + 0]);
      mma_m16n8k16_bf16(acc[n2 + 1], a, b1, acc[n2 + 1]);
    }
  }
}

template <int DST_COLS, int WN>
__device__ __forceinline__ void m3a_store_mma_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const float (&acc)[WN][4],
    int row_base,
    int col_base,
    int lane,
    float scale_f = 1.0f,
    bool mask_valid_rows = false,
    int valid_rows = 64) {
  const int r0 = row_base + (lane >> 2);
  const int r1 = r0 + 8;
  const int c_off = (lane & 3) << 1;
  const bool v0 = !mask_valid_rows || (r0 < valid_rows);
  const bool v1 = !mask_valid_rows || (r1 < valid_rows);
#pragma unroll
  for (int n = 0; n < WN; ++n) {
    const int c = col_base + n * 8 + c_off;
    const int idx0 = (DST_COLS == 64)
        ? swz_bf16_64(r0, c)
        : ((DST_COLS == 32) ? swz_bf16_32(r0, c) : swz_bf16_16(r0, c));
    const int idx1 = (DST_COLS == 64)
        ? swz_bf16_64(r1, c)
        : ((DST_COLS == 32) ? swz_bf16_32(r1, c) : swz_bf16_16(r1, c));
    const uint32_t p0 = v0 ? f32x2_to_bf16x2_u32(acc[n][0] * scale_f, acc[n][1] * scale_f) : 0u;
    const uint32_t p1 = v1 ? f32x2_to_bf16x2_u32(acc[n][2] * scale_f, acc[n][3] * scale_f) : 0u;
    *reinterpret_cast<uint32_t*>(s_dst + idx0) = p0;
    *reinterpret_cast<uint32_t*>(s_dst + idx1) = p1;
  }
}

// Store a 16x16 MMA register tile (WN=2) to Aqk_out [64, 64] (with optional tril masking for diagonal).
__device__ __forceinline__ void store_16x16_Aqk_gmem(
    __nv_bfloat16* __restrict__ Aqk_chunk_base,
    const float (&acc)[2][4],
    int row_off,
    int col_off,
    int h_stride,
    int valid_rows,
    float scale,
    bool is_diag,
    int lane) {
  const int r0_loc = lane >> 2;
  const int r1_loc = r0_loc + 8;
  const int c_loc_off = (lane & 3) << 1;
  const int r0_abs = row_off + r0_loc;
  const int r1_abs = row_off + r1_loc;
  const bool v0 = (r0_abs < valid_rows);
  const bool v1 = (r1_abs < valid_rows);
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int c0_loc = n * 8 + c_loc_off;
    const int c1_loc = c0_loc + 1;
    const int c0_abs = col_off + c0_loc;
    if (v0) {
      const float f0 = (!is_diag || (r0_loc >= c0_loc)) ? (acc[n][0] * scale) : 0.0f;
      const float f1 = (!is_diag || (r0_loc >= c1_loc)) ? (acc[n][1] * scale) : 0.0f;
      *reinterpret_cast<uint32_t*>(
          Aqk_chunk_base + static_cast<int64_t>(r0_abs) * h_stride + c0_abs) =
          f32x2_to_bf16x2_u32(f0, f1);
    }
    if (v1) {
      const float f0 = (!is_diag || (r1_loc >= c0_loc)) ? (acc[n][2] * scale) : 0.0f;
      const float f1 = (!is_diag || (r1_loc >= c1_loc)) ? (acc[n][3] * scale) : 0.0f;
      *reinterpret_cast<uint32_t*>(
          Aqk_chunk_base + static_cast<int64_t>(r1_abs) * h_stride + c0_abs) =
          f32x2_to_bf16x2_u32(f0, f1);
    }
  }
}

// Coalesced 128-bit store from swz_bf16_64 SMEM [64, 64] to global [64, valid_cols] (valid_cols % 8 == 0).
__device__ __forceinline__ void store_swz_64xC_to_gmem(
    __nv_bfloat16* __restrict__ g_dst,
    const __nv_bfloat16* __restrict__ s_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    int tid) {
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = pass * kM3aThreads + tid;  // 0..511
    const int r = idx >> 3;                    // 0..63
    const int c = (idx & 7) << 3;              // 0, 8, ..., 56
    if ((r < valid_rows) && (c < valid_cols)) {
      const uint4 val = *reinterpret_cast<const uint4*>(s_src + swz_bf16_64(r, c));
      *reinterpret_cast<uint4*>(g_dst + static_cast<int64_t>(r) * row_stride + c) = val;
    }
  }
}

template <int K_PAD, bool SAVE_QKV, bool STORE_AKK, bool SAVE_B_GUARDED>
__global__ __launch_bounds__(kM3aThreads, 2) void gdn2_conv_lowrank_intra_wy_fwd_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    const __nv_bfloat16* __restrict__ conv_prefix,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    const __nv_bfloat16* __restrict__ f0,
    const __nv_bfloat16* __restrict__ fw,
    const __nv_bfloat16* __restrict__ b0,
    const __nv_bfloat16* __restrict__ bw,
    const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ ww,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ Aqk_out,
    __nv_bfloat16* __restrict__ Akk_out,
    __nv_bfloat16* __restrict__ w_wy_out,
    __nv_bfloat16* __restrict__ u_wy_out,
    __nv_bfloat16* __restrict__ qg_out,
    __nv_bfloat16* __restrict__ kg_out,
    float* __restrict__ g_last_out,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ b_guarded_out,
    int64_t sq_b,
    int64_t sq_t,
    int64_t sp_b,
    int64_t sp_t,
    int64_t sf_b,
    int64_t sf_t,
    int64_t sb_b,
    int64_t sb_t,
    int64_t sw_b,
    int64_t sw_t,
    int64_t fw_stride,
    int64_t bw_stride,
    int64_t ww_stride,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int R_f,
    int R_b,
    int R_w,
    float eps,
    float scale,
    float lower_bound,
    float b_scale,
    float beta_guard_margin,
    uint32_t flags,
    uint32_t align_flags) {
  static_assert(K_PAD == 32 || K_PAD == 64, "K_PAD must be 32 or 64");

  const bool weight_is_fp32    = (flags & kM3aFlagWeightFp32) != 0u;
  const bool bias_is_fp32      = (flags & kM3aFlagBiasFp32) != 0u;
  const bool a_log_is_fp32     = (flags & kM3aFlagALogFp32) != 0u;
  const bool dt_bias_is_fp32   = (flags & kM3aFlagDtBiasFp32) != 0u;
  const bool has_prefix        = (flags & kM3aFlagHasPrefix) != 0u;
  const bool has_conv_bias     = (flags & kM3aFlagHasConvBias) != 0u;
  const bool has_dt_bias       = (flags & kM3aFlagHasDtBias) != 0u;
  const bool use_lower_bound   = (flags & kM3aFlagUseLowerBound) != 0u;
  const bool use_bw_sigmoid    = (flags & kM3aFlagUseBwSigmoid) != 0u;
  const bool use_w_sigmoid     = (flags & kM3aFlagUseWSigmoid) != 0u;
  const bool beta_guard        = (flags & kM3aFlagBetaGuard) != 0u;
  const bool beta_b_is_logits  = (flags & kM3aFlagBetaBLogits) != 0u;

  const bool qkv_align16 = (align_flags & kAlignQkv16) != 0u;
  const bool qkv_align8  = (align_flags & kAlignQkv8) != 0u;
  const bool pre_align16 = (align_flags & kAlignPre16) != 0u;
  const bool pre_align8  = (align_flags & kAlignPre8) != 0u;
  const bool f0_align16  = (align_flags & kAlignF016) != 0u;
  const bool f0_align8   = (align_flags & kAlignF08) != 0u;
  const bool fw_align16  = (align_flags & kAlignFw16) != 0u;
  const bool fw_align8   = (align_flags & kAlignFw8) != 0u;
  const bool b0_align16  = (align_flags & kAlignB016) != 0u;
  const bool b0_align8   = (align_flags & kAlignB08) != 0u;
  const bool bw_align16  = (align_flags & kAlignBw16) != 0u;
  const bool bw_align8   = (align_flags & kAlignBw8) != 0u;
  const bool w0_align16  = (align_flags & kAlignW016) != 0u;
  const bool w0_align8   = (align_flags & kAlignW08) != 0u;
  const bool ww_align16  = (align_flags & kAlignWw16) != 0u;
  const bool ww_align8   = (align_flags & kAlignWw8) != 0u;

  // Total Static SMEM = 8,192 + 36,864 = 45,056 B (44.0 KiB <= 48,128 B -> 2 CTAs/SM on sm_120a)
  alignas(16) __shared__ __nv_bfloat16 s_q[kM3aBT * 64];  // 8,192 B (q -> strip-by-strip Akk_inv)

  union M3aSharedRest {
    struct Stage0 {
      alignas(16) __nv_bfloat16 s_xq[67 * 64];      //  8,576 B (offsets 0..8575)
      alignas(16) __nv_bfloat16 _pad0[3904];        //  7,808 B (offsets 8576..16383)
      alignas(16) __nv_bfloat16 s_k[kM3aBT * 64];   //  8,192 B (offsets 16384..24575)
      alignas(16) __nv_bfloat16 s_xk[67 * 64];      //  8,576 B (offsets 24576..33151)
    } s0;
    struct Stage123 {
      union GOrF {
        alignas(16) float s_g[kM3aBT * 64];         // 16,384 B (offsets 0..16383)
        struct {
          alignas(16) __nv_bfloat16 s_f0[kM3aBT * 64];
          alignas(16) __nv_bfloat16 s_fw[64 * 64];
        } f;
      } gf;
      alignas(16) __nv_bfloat16 s_k[kM3aBT * 64];   //  8,192 B (offsets 16384..24575)
      union BOrTmp {
        alignas(16) __nv_bfloat16 s_b[kM3aBT * 64]; //  8,192 B (offsets 24576..32767)
        struct {
          alignas(16) __nv_bfloat16 s_b0[kM3aBT * 32];
          alignas(16) __nv_bfloat16 s_bw[64 * 32];
        } bt;
      } bu;
      union Scr {
        struct {
          alignas(16) __nv_bfloat16 t0[16 * 64];    //  2,048 B
          alignas(16) __nv_bfloat16 t1[16 * 64];    //  2,048 B
        } tile;
        struct {
          alignas(16) float s_N[16 * 16];           //  1,024 B
          alignas(16) float s_P[16 * 16];           //  1,024 B
        } inv;
        struct {
          alignas(16) __nv_bfloat16 akk[3 * 16 * 16];  // 1,536 B
          alignas(16) __nv_bfloat16 m[3 * 16 * 16];    // 1,536 B
        } schur;
        alignas(16) float s_gmax[64];               //    256 B (Stage 1->2 beta_guard only)
      } scr;                                        //  4,096 B (offsets 32768..36863)
    } s13;
    struct Stage4 {
      alignas(16) __nv_bfloat16 s_w0[kM3aBT * 64];  //  8,192 B
      alignas(16) __nv_bfloat16 s_ww[64 * 64];      //  8,192 B
      alignas(16) __nv_bfloat16 s_v[kM3aBT * 64];   //  8,192 B
      alignas(16) __nv_bfloat16 s_xv[67 * 64];      //  8,576 B
    } s4;
  };
  alignas(16) __shared__ M3aSharedRest rest;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;   // 0..7
  const int lane = tid & 31;      // 0..31
  const int wm4 = warp_id >> 1;   // 0..3 (4x2 warp grid: 16 rows/warp)
  const int wn2 = warp_id & 1;    // 0..1 (4x2 warp grid: 32 cols/warp)

  const int i_t = blockIdx.x;
  const int i_bhv = blockIdx.y;
  const int i_b = i_bhv / HV;
  const int i_hv = i_bhv % HV;
  const int groups = HV / H;
  const int i_hk = i_hv / groups;
  const bool is_leader = ((i_hv % groups) == 0);

  const int t_cta = i_t * kM3aBT;
  const int valid_rows = max(0, min(kM3aBT, T - t_cta));
  if (valid_rows <= 0) {
    return;
  }
  const int last_loc = valid_rows - 1;

  // ==========================================================================
  // STAGE 0: Q & K ShortConv1d(W=4) + SiLU + L2Norm -> s_q, rest.s0.s_k (+ optional q_out/k_out)
  // ==========================================================================
  {
    const int q_ch_off = i_hk * K;
    const int k_ch_off = H * K + i_hk * K;
    const __nv_bfloat16* x_q_base = qkv_raw + static_cast<int64_t>(i_b) * sq_b + q_ch_off;
    const __nv_bfloat16* x_k_base = qkv_raw + static_cast<int64_t>(i_b) * sq_b + k_ch_off;
    const __nv_bfloat16* p_q_base = has_prefix ? (conv_prefix + static_cast<int64_t>(i_b) * sp_b + q_ch_off) : nullptr;
    const __nv_bfloat16* p_k_base = has_prefix ? (conv_prefix + static_cast<int64_t>(i_b) * sp_b + k_ch_off) : nullptr;

    load_conv_67x64_swz(
        rest.s0.s_xq, x_q_base, p_q_base, sq_t, sp_t, t_cta, T, K,
        has_prefix, qkv_align16, qkv_align8, pre_align16, pre_align8, tid);
    load_conv_67x64_swz(
        rest.s0.s_xk, x_k_base, p_k_base, sq_t, sp_t, t_cta, T, K,
        has_prefix, qkv_align16, qkv_align8, pre_align16, pre_align8, tid);
    cp_async_commit();

    const bool is_k_lane = (lane >= 16);
    const int lane16 = lane & 15;
    const int c0 = lane16 * 4;
    const int ch_off = is_k_lane ? k_ch_off : q_ch_off;

    float cw0[4], cw1[4], cw2[4], cw3[4], cb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + j;
      if (c < K) {
        const int ch = ch_off + c;
        cw0[j] = load_scalar_f32(conv_weight, ch * 4 + 0, weight_is_fp32);
        cw1[j] = load_scalar_f32(conv_weight, ch * 4 + 1, weight_is_fp32);
        cw2[j] = load_scalar_f32(conv_weight, ch * 4 + 2, weight_is_fp32);
        cw3[j] = load_scalar_f32(conv_weight, ch * 4 + 3, weight_is_fp32);
        cb[j] = has_conv_bias ? load_scalar_f32(conv_bias, ch, bias_is_fp32) : 0.0f;
      } else {
        cw0[j] = cw1[j] = cw2[j] = cw3[j] = cb[j] = 0.0f;
      }
    }

    cp_async_wait_all();
    __syncthreads();

    const __nv_bfloat16* s_x_src = is_k_lane ? rest.s0.s_xk : rest.s0.s_xq;
    __nv_bfloat16* s_qk_dst = is_k_lane ? rest.s0.s_k : s_q;
    __nv_bfloat16* g_qk_out = nullptr;
    const int64_t hk_stride = static_cast<int64_t>(H) * K;
    if constexpr (SAVE_QKV) {
      if (is_leader) {
        __nv_bfloat16* base_qk = is_k_lane ? k_out : q_out;
        g_qk_out = base_qk + static_cast<int64_t>(i_b) * T * hk_stride + static_cast<int64_t>(i_hk) * K;
      }
    }

    const int r_base = warp_id * 8;
    float x0_0, x0_1, x0_2, x0_3;
    float x1_0, x1_1, x1_2, x1_3;
    float x2_0, x2_1, x2_2, x2_3;
    {
      const uint2 r0 = *reinterpret_cast<const uint2*>(s_x_src + swz_bf16_64(r_base + 0, c0));
      const float2 a0 = bf16x2_u32_to_f32x2(r0.x);
      const float2 b0_v = bf16x2_u32_to_f32x2(r0.y);
      x0_0 = a0.x; x0_1 = a0.y; x0_2 = b0_v.x; x0_3 = b0_v.y;

      const uint2 r1 = *reinterpret_cast<const uint2*>(s_x_src + swz_bf16_64(r_base + 1, c0));
      const float2 a1 = bf16x2_u32_to_f32x2(r1.x);
      const float2 b1_v = bf16x2_u32_to_f32x2(r1.y);
      x1_0 = a1.x; x1_1 = a1.y; x1_2 = b1_v.x; x1_3 = b1_v.y;

      const uint2 r2 = *reinterpret_cast<const uint2*>(s_x_src + swz_bf16_64(r_base + 2, c0));
      const float2 a2 = bf16x2_u32_to_f32x2(r2.x);
      const float2 b2_v = bf16x2_u32_to_f32x2(r2.y);
      x2_0 = a2.x; x2_1 = a2.y; x2_2 = b2_v.x; x2_3 = b2_v.y;
    }

#pragma unroll
    for (int dr = 0; dr < 8; ++dr) {
      const int r = r_base + dr;
      const uint2 r3 = *reinterpret_cast<const uint2*>(s_x_src + swz_bf16_64(r + 3, c0));
      const float2 a3 = bf16x2_u32_to_f32x2(r3.x);
      const float2 b3_v = bf16x2_u32_to_f32x2(r3.y);
      const float x3_0 = a3.x;
      const float x3_1 = a3.y;
      const float x3_2 = b3_v.x;
      const float x3_3 = b3_v.y;

      if (r < valid_rows) {
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        if (c0 < K) {
          const float z0 = fmaf(cw3[0], x3_0, fmaf(cw2[0], x2_0, fmaf(cw1[0], x1_0, fmaf(cw0[0], x0_0, cb[0]))));
          const float z1 = fmaf(cw3[1], x3_1, fmaf(cw2[1], x2_1, fmaf(cw1[1], x1_1, fmaf(cw0[1], x0_1, cb[1]))));
          const float z2 = fmaf(cw3[2], x3_2, fmaf(cw2[2], x2_2, fmaf(cw1[2], x1_2, fmaf(cw0[2], x0_2, cb[2]))));
          const float z3 = fmaf(cw3[3], x3_3, fmaf(cw2[3], x2_3, fmaf(cw1[3], x1_3, fmaf(cw0[3], x0_3, cb[3]))));
          u0 = z0 * fast_sigmoid(z0);
          u1 = z1 * fast_sigmoid(z1);
          u2 = z2 * fast_sigmoid(z2);
          u3 = z3 * fast_sigmoid(z3);
        }
        float ss = fmaf(u3, u3, fmaf(u2, u2, fmaf(u1, u1, u0 * u0)));
#pragma unroll
        for (int delta = 8; delta >= 1; delta >>= 1) {
          ss += __shfl_xor_sync(0xffffffffu, ss, delta);
        }
        const float rstd = rsqrtf(ss + eps);
        u0 *= rstd; u1 *= rstd; u2 *= rstd; u3 *= rstd;

        const uint2 packed = (c0 < K)
            ? make_uint2(f32x2_to_bf16x2_u32(u0, u1), f32x2_to_bf16x2_u32(u2, u3))
            : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(s_qk_dst + swz_bf16_64(r, c0)) = packed;
        if constexpr (SAVE_QKV) {
          if (is_leader && (c0 < K)) {
            const int t_out = t_cta + r;
            *reinterpret_cast<uint2*>(g_qk_out + static_cast<int64_t>(t_out) * hk_stride + c0) = packed;
          }
        }
      } else {
        *reinterpret_cast<uint2*>(s_qk_dst + swz_bf16_64(r, c0)) = make_uint2(0u, 0u);
      }

      x0_0 = x1_0; x0_1 = x1_1; x0_2 = x1_2; x0_3 = x1_3;
      x1_0 = x2_0; x1_1 = x2_1; x1_2 = x2_2; x1_3 = x2_3;
      x2_0 = x3_0; x2_1 = x3_1; x2_2 = x3_2; x2_3 = x3_3;
    }
  }
  __syncthreads();

  // ==========================================================================
  // STAGE 1: f_up (f0 @ fw^T) -> gate activation -> cumsum -> s_g + g_last (+ s_gmax)
  // ==========================================================================
  {
    constexpr int kWnF = K_PAD / 16;  // 2 for K_PAD=32, 4 for K_PAD=64
    float acc_f[kWnF][4] = {};
    const int f_col_base = wn2 * (K_PAD / 2);
    const __nv_bfloat16* f0_chunk = f0 + static_cast<int64_t>(i_b) * sf_b + static_cast<int64_t>(t_cta) * sf_t;
    const __nv_bfloat16* fw_head = fw + static_cast<int64_t>(i_hk) * K * fw_stride;

    for (int r_blk = 0; r_blk < R_f; r_blk += 64) {
      const int rem_r = min(64, R_f - r_blk);
      load_2d_bf16_swz<64, 64>(
          rest.s13.gf.f.s_f0, f0_chunk + r_blk, sf_t, valid_rows, rem_r, f0_align16, f0_align8, tid);
      load_2d_bf16_swz<64, 64>(
          rest.s13.gf.f.s_fw, fw_head + r_blk, fw_stride, K, rem_r, fw_align16, fw_align8, tid);
      cp_async_commit();
      cp_async_wait_all();
      __syncthreads();
      m3a_warp_mma_nt<64, 64, 64, kWnF>(
          acc_f, rest.s13.gf.f.s_f0, rest.s13.gf.f.s_fw, wm4 * 16, f_col_base, lane);
      __syncthreads();
    }

    // Store raw_g (rounded to BF16 to match lowrank_up_dual) into rest.s13.bu.s_b
    m3a_store_mma_swz<64, kWnF>(rest.s13.bu.s_b, acc_f, wm4 * 16, f_col_base, lane);
    __syncthreads();

    const float A_exp = __expf(load_scalar_f32(A_log, i_hk, a_log_is_fp32));
    constexpr int kColsPerWarp = K_PAD / 8;  // 8 for K_PAD=64, 4 for K_PAD=32
    const int64_t g_last_base = (static_cast<int64_t>(i_b) * NT + i_t) * HV * K + static_cast<int64_t>(i_hv) * K;

    if (beta_guard) {
      // Write un-cumsummed natural-log gate step into s_g, reduce row-wise max -> s_gmax, then cumsum in place.
      for (int ci = 0; ci < kColsPerWarp; ++ci) {
        const int k_i = warp_id * kColsPerWarp + ci;
        if (k_i < K) {
          const float bias_k = has_dt_bias ? load_scalar_f32(dt_bias, i_hk * K + k_i, dt_bias_is_fp32) : 0.0f;
          float g0_step = 0.0f;
          if (lane < valid_rows) {
            const float gs0 = __bfloat162float(rest.s13.bu.s_b[swz_bf16_64(lane, k_i)]) + bias_k;
            if (use_lower_bound) {
              g0_step = lower_bound * fast_sigmoid(A_exp * gs0);
            } else {
              const float sp = (gs0 > 20.0f) ? gs0 : __logf(1.0f + __expf(gs0));
              g0_step = -A_exp * sp;
            }
          }
          rest.s13.gf.s_g[swz_g_idx_64(lane, k_i)] = g0_step;
          const int r1 = 32 + lane;
          float g1_step = 0.0f;
          if (r1 < valid_rows) {
            const float gs1 = __bfloat162float(rest.s13.bu.s_b[swz_bf16_64(r1, k_i)]) + bias_k;
            if (use_lower_bound) {
              g1_step = lower_bound * fast_sigmoid(A_exp * gs1);
            } else {
              const float sp = (gs1 > 20.0f) ? gs1 : __logf(1.0f + __expf(gs1));
              g1_step = -A_exp * sp;
            }
          }
          rest.s13.gf.s_g[swz_g_idx_64(r1, k_i)] = g1_step;
        }
      }
      __syncthreads();

      // Reduce row-wise max over k in [0, K): 4 threads per row
      {
        const int r = tid >> 2;
        const int g4 = tid & 3;
        float row_max = -1.0e9f;
        if (r < valid_rows) {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const int kk = g4 * 16 + j;
            if (kk < K) {
              row_max = fmaxf(row_max, rest.s13.gf.s_g[swz_g_idx_64(r, kk)]);
            }
          }
        }
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
        if (g4 == 0) {
          rest.s13.scr.s_gmax[r] = row_max;
        }
      }
      __syncthreads();

      for (int ci = 0; ci < kColsPerWarp; ++ci) {
        const int k_i = warp_id * kColsPerWarp + ci;
        if (k_i < K) {
          float cs0 = rest.s13.gf.s_g[swz_g_idx_64(lane, k_i)];
#pragma unroll
          for (int delta = 1; delta < 32; delta <<= 1) {
            const float other = __shfl_up_sync(0xffffffffu, cs0, delta);
            if (lane >= delta) cs0 += other;
          }
          const float carry0 = __shfl_sync(0xffffffffu, cs0, 31);
          const float cs0_l2 = cs0 * kRcpLn2;
          rest.s13.gf.s_g[swz_g_idx_64(lane, k_i)] = cs0_l2;

          const int r1 = 32 + lane;
          float cs1 = rest.s13.gf.s_g[swz_g_idx_64(r1, k_i)];
#pragma unroll
          for (int delta = 1; delta < 32; delta <<= 1) {
            const float other = __shfl_up_sync(0xffffffffu, cs1, delta);
            if (lane >= delta) cs1 += other;
          }
          const float cs1_l2 = (cs1 + carry0) * kRcpLn2;
          rest.s13.gf.s_g[swz_g_idx_64(r1, k_i)] = cs1_l2;

          const float g_last_v = (last_loc < 32)
              ? __shfl_sync(0xffffffffu, cs0_l2, last_loc)
              : __shfl_sync(0xffffffffu, cs1_l2, last_loc - 32);
          if (lane == 0) {
            g_last_out[g_last_base + k_i] = g_last_v;
          }
        }
      }
    } else {
      // Single-pass warp-shuffle cumsum directly from SMEM raw_g
      for (int ci = 0; ci < kColsPerWarp; ++ci) {
        const int k_i = warp_id * kColsPerWarp + ci;
        if (k_i < K) {
          const float bias_k = has_dt_bias ? load_scalar_f32(dt_bias, i_hk * K + k_i, dt_bias_is_fp32) : 0.0f;
          float g0_step = 0.0f;
          if (lane < valid_rows) {
            const float gs0 = __bfloat162float(rest.s13.bu.s_b[swz_bf16_64(lane, k_i)]) + bias_k;
            if (use_lower_bound) {
              g0_step = lower_bound * fast_sigmoid(A_exp * gs0);
            } else {
              const float sp = (gs0 > 20.0f) ? gs0 : __logf(1.0f + __expf(gs0));
              g0_step = -A_exp * sp;
            }
          }
          float cs0 = g0_step;
#pragma unroll
          for (int delta = 1; delta < 32; delta <<= 1) {
            const float other = __shfl_up_sync(0xffffffffu, cs0, delta);
            if (lane >= delta) cs0 += other;
          }
          const float carry0 = __shfl_sync(0xffffffffu, cs0, 31);
          const float cs0_l2 = cs0 * kRcpLn2;
          rest.s13.gf.s_g[swz_g_idx_64(lane, k_i)] = cs0_l2;

          const int r1 = 32 + lane;
          float g1_step = 0.0f;
          if (r1 < valid_rows) {
            const float gs1 = __bfloat162float(rest.s13.bu.s_b[swz_bf16_64(r1, k_i)]) + bias_k;
            if (use_lower_bound) {
              g1_step = lower_bound * fast_sigmoid(A_exp * gs1);
            } else {
              const float sp = (gs1 > 20.0f) ? gs1 : __logf(1.0f + __expf(gs1));
              g1_step = -A_exp * sp;
            }
          }
          float cs1 = g1_step;
#pragma unroll
          for (int delta = 1; delta < 32; delta <<= 1) {
            const float other = __shfl_up_sync(0xffffffffu, cs1, delta);
            if (lane >= delta) cs1 += other;
          }
          const float cs1_l2 = (cs1 + carry0) * kRcpLn2;
          rest.s13.gf.s_g[swz_g_idx_64(r1, k_i)] = cs1_l2;

          const float g_last_v = (last_loc < 32)
              ? __shfl_sync(0xffffffffu, cs0_l2, last_loc)
              : __shfl_sync(0xffffffffu, cs1_l2, last_loc - 32);
          if (lane == 0) {
            g_last_out[g_last_base + k_i] = g_last_v;
          }
        }
      }
    }
  }
  __syncthreads();

  // ==========================================================================
  // STAGE 2: b_up (b0 @ bw^T) + sigmoid / beta_guard -> rest.s13.bu.s_b
  // ==========================================================================
  {
    constexpr int kWnB = K_PAD / 16;
    float acc_b[kWnB][4] = {};
    const int b_col_base = wn2 * (K_PAD / 2);
    const __nv_bfloat16* b0_chunk = b0 + static_cast<int64_t>(i_b) * sb_b + static_cast<int64_t>(t_cta) * sb_t;
    const __nv_bfloat16* bw_head = bw + static_cast<int64_t>(i_hk) * K * bw_stride;

    for (int r_blk = 0; r_blk < R_b; r_blk += 32) {
      const int rem_r = min(32, R_b - r_blk);
      load_2d_bf16_swz<32, 64>(
          rest.s13.bu.bt.s_b0, b0_chunk + r_blk, sb_t, valid_rows, rem_r, b0_align16, b0_align8, tid);
      load_2d_bf16_swz<32, 64>(
          rest.s13.bu.bt.s_bw, bw_head + r_blk, bw_stride, K, rem_r, bw_align16, bw_align8, tid);
      cp_async_commit();
      cp_async_wait_all();
      __syncthreads();
      m3a_warp_mma_nt<32, 32, 32, kWnB>(
          acc_b, rest.s13.bu.bt.s_b0, rest.s13.bu.bt.s_bw, wm4 * 16, b_col_base, lane);
      __syncthreads();
    }

    if (beta_guard) {
      m3a_store_mma_swz<64, kWnB>(
          rest.s13.bu.s_b, acc_b, wm4 * 16, b_col_base, lane, 1.0f, true, valid_rows);
      __syncthreads();

      // Exact beta_guard matching speed/gdn2/triton/beta_guard.py:116-150
      const int r = tid >> 2;
      const int g4 = tid & 3;
      const int c0 = g4 * 16;
      float b_arr[16];
      float k2_arr[16];
      float mu_part = 0.0f;

      if (r < valid_rows) {
#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
          const int c = c0 + p2 * 2;
          if (c < K) {
            const uint32_t b_u = *reinterpret_cast<const uint32_t*>(rest.s13.bu.s_b + swz_bf16_64(r, c));
            const uint32_t k_u = *reinterpret_cast<const uint32_t*>(rest.s13.s_k + swz_bf16_64(r, c));
            const float2 b_f2 = bf16x2_u32_to_f32x2(b_u);
            const float2 k_f2 = bf16x2_u32_to_f32x2(k_u);
            float b0_v = b_f2.x;
            float b1_v = b_f2.y;
            if (beta_b_is_logits) {
              b0_v = fast_sigmoid(b0_v);
              b1_v = fast_sigmoid(b1_v);
            }
            const float k0_sq = k_f2.x * k_f2.x;
            const float k1_sq = k_f2.y * k_f2.y;
            b_arr[p2 * 2 + 0] = b0_v;
            b_arr[p2 * 2 + 1] = b1_v;
            k2_arr[p2 * 2 + 0] = k0_sq;
            k2_arr[p2 * 2 + 1] = k1_sq;
            mu_part = fmaf(b0_v, k0_sq, mu_part);
            mu_part = fmaf(b1_v, k1_sq, mu_part);
          } else {
            b_arr[p2 * 2 + 0] = 0.0f;
            b_arr[p2 * 2 + 1] = 0.0f;
            k2_arr[p2 * 2 + 0] = 0.0f;
            k2_arr[p2 * 2 + 1] = 0.0f;
          }
        }
      }
      float mu = mu_part + __shfl_xor_sync(0xffffffffu, mu_part, 1);
      mu += __shfl_xor_sync(0xffffffffu, mu, 2);

      float gamma_sq_part = 0.0f;
      if (r < valid_rows) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (c0 + j < K) {
            const float d = b_arr[j] - mu;
            gamma_sq_part = fmaf(d * d, k2_arr[j], gamma_sq_part);
          }
        }
      }
      float gamma_sq = gamma_sq_part + __shfl_xor_sync(0xffffffffu, gamma_sq_part, 1);
      gamma_sq += __shfl_xor_sync(0xffffffffu, gamma_sq, 2);

      if (r < valid_rows) {
        const float gamma = sqrtf(gamma_sq + 1.0e-12f);
        const float g_max_raw = rest.s13.scr.s_gmax[r];
        const float g_max = fminf(fmaxf(g_max_raw, -20.0f), 0.0f);
        const float one_minus_d2 = -expm1f(2.0f * g_max);
        const float r2_minus_1 = expm1f(-2.0f * g_max);
        const float gamma_max_sq = one_minus_d2 * (r2_minus_1 + mu * (2.0f - mu));
        const float gamma_max = (gamma_max_sq > 0.0f) ? sqrtf(gamma_max_sq) : 0.0f;
        const float alpha = fminf((beta_guard_margin * gamma_max) / gamma, 1.0f);

        const int64_t hk_stride = static_cast<int64_t>(H) * K;
        __nv_bfloat16* bg_row = nullptr;
        if constexpr (SAVE_B_GUARDED) {
          if (is_leader) {
            bg_row = b_guarded_out
                + (static_cast<int64_t>(i_b) * T + (t_cta + r)) * hk_stride
                + static_cast<int64_t>(i_hk) * K;
          }
        }
#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
          const int c = c0 + p2 * 2;
          if (c < K) {
            const float out0 = mu + alpha * (b_arr[p2 * 2 + 0] - mu);
            const float out1 = mu + alpha * (b_arr[p2 * 2 + 1] - mu);
            const uint32_t packed = f32x2_to_bf16x2_u32(out0, out1);
            *reinterpret_cast<uint32_t*>(rest.s13.bu.s_b + swz_bf16_64(r, c)) = packed;
            if constexpr (SAVE_B_GUARDED) {
              if (is_leader) {
                *reinterpret_cast<uint32_t*>(bg_row + c) = packed;
              }
            }
          } else {
            *reinterpret_cast<uint32_t*>(rest.s13.bu.s_b + swz_bf16_64(r, c)) = 0u;
          }
        }
      }
    } else {
      // Optionally apply b_scale * sigmoid(bf16(acc_b)) in-register before writing s_b
      const int r0 = wm4 * 16 + (lane >> 2);
      const int r1 = r0 + 8;
      const int c_off = (lane & 3) << 1;
      const bool v0 = (r0 < valid_rows);
      const bool v1 = (r1 < valid_rows);
#pragma unroll
      for (int n = 0; n < kWnB; ++n) {
        const int c = b_col_base + n * 8 + c_off;
        const bool vc = (c < K);
        uint32_t p0 = 0u, p1 = 0u;
        if (v0 && vc) {
          float x0 = __bfloat162float(__float2bfloat16(acc_b[n][0]));
          float x1 = __bfloat162float(__float2bfloat16(acc_b[n][1]));
          if (use_bw_sigmoid) {
            x0 = b_scale * fast_sigmoid(x0);
            x1 = b_scale * fast_sigmoid(x1);
          }
          p0 = f32x2_to_bf16x2_u32(x0, x1);
        }
        if (v1 && vc) {
          float x0 = __bfloat162float(__float2bfloat16(acc_b[n][2]));
          float x1 = __bfloat162float(__float2bfloat16(acc_b[n][3]));
          if (use_bw_sigmoid) {
            x0 = b_scale * fast_sigmoid(x0);
            x1 = b_scale * fast_sigmoid(x1);
          }
          p1 = f32x2_to_bf16x2_u32(x0, x1);
        }
        *reinterpret_cast<uint32_t*>(rest.s13.bu.s_b + swz_bf16_64(r0, c)) = p0;
        *reinterpret_cast<uint32_t*>(rest.s13.bu.s_b + swz_bf16_64(r1, c)) = p1;
      }
    }
  }
  __syncthreads();

  // ==========================================================================
  // STAGE 3: Safe-Gate 4x16x16 Intra-Chunk Solve (Aqk, Akk_inv in s_q, qg)
  // ==========================================================================
  {
    const float gate_shift = (use_lower_bound ? (-lower_bound) : 2.0f) * kRcpLn2;
    const float diag_shift = 0.5f * (kM3aBC - 1) * gate_shift;
    const float scale_pos = fast_exp2(diag_shift);
    const float scale_neg = fast_exp2(-diag_shift);

    const int64_t hv_k_stride = static_cast<int64_t>(HV) * K;
    const int64_t hv_a_stride = static_cast<int64_t>(HV) * kM3aBT;
    __nv_bfloat16* Aqk_chunk = Aqk_out + (static_cast<int64_t>(i_b) * T + t_cta) * hv_a_stride + static_cast<int64_t>(i_hv) * kM3aBT;
    __nv_bfloat16* qg_chunk  = qg_out  + (static_cast<int64_t>(i_b) * T + t_cta) * hv_k_stride + static_cast<int64_t>(i_hv) * K;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int i_tc_s = s * kM3aBC;
      if (i_tc_s >= valid_rows) {
        // Zero remaining dead rows in s_q (Akk_inv)
        if (tid < 128) {
          const int r_loc = tid >> 3;         // 0..15
          const int c = (tid & 7) << 3;       // 0..56
          *reinterpret_cast<uint4*>(s_q + swz_bf16_64(i_tc_s + r_loc, c)) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        continue;
      }

      // Per-warp off-diagonal Akk_{s, j} held in warp j's registers across Step 1->4!
      float acc_Akk_off[2][4] = {};

      // ---- Step 3.1 (s > 0): Off-diagonal Aqk_{s, j} and Akk_{s, j} ----
      if (s > 0) {
        // Each of 256 threads holds 4 channels of row (tid >> 4) in strip s:
        // (16 rows x 16 groups of 4 cols = 256 threads; for K_PAD=32 threads with c >= 32 do nothing)
        const int r_loc = tid >> 4;
        const int c4 = (tid & 15) * 4;
        const int r_abs = i_tc_s + r_loc;
        const bool row_valid = (r_abs < valid_rows) && (c4 < K);

        uint32_t qg_reg[2] = {0u, 0u};
        uint32_t bkg_reg[2] = {0u, 0u};
        float gn_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (c4 < K) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            gn_s[i] = rest.s13.gf.s_g[swz_g_idx_64(i_tc_s, c4 + i)];
          }
        }
        if (row_valid) {
          const uint2 q_u2 = *reinterpret_cast<const uint2*>(s_q + swz_bf16_64(r_abs, c4));
          const uint2 k_u2 = *reinterpret_cast<const uint2*>(rest.s13.s_k + swz_bf16_64(r_abs, c4));
          const uint2 b_u2 = *reinterpret_cast<const uint2*>(rest.s13.bu.s_b + swz_bf16_64(r_abs, c4));
          const float2 q_f0 = bf16x2_u32_to_f32x2(q_u2.x);
          const float2 q_f1 = bf16x2_u32_to_f32x2(q_u2.y);
          const float2 k_f0 = bf16x2_u32_to_f32x2(k_u2.x);
          const float2 k_f1 = bf16x2_u32_to_f32x2(k_u2.y);
          const float2 b_f0 = bf16x2_u32_to_f32x2(b_u2.x);
          const float2 b_f1 = bf16x2_u32_to_f32x2(b_u2.y);
          const float e0 = fast_exp2(rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + 0)] - gn_s[0]);
          const float e1 = fast_exp2(rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + 1)] - gn_s[1]);
          const float e2 = fast_exp2(rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + 2)] - gn_s[2]);
          const float e3 = fast_exp2(rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + 3)] - gn_s[3]);
          qg_reg[0] = f32x2_to_bf16x2_u32(q_f0.x * e0, q_f0.y * e1);
          qg_reg[1] = f32x2_to_bf16x2_u32(q_f1.x * e2, q_f1.y * e3);
          bkg_reg[0] = f32x2_to_bf16x2_u32((b_f0.x * k_f0.x) * e0, (b_f0.y * k_f0.y) * e1);
          bkg_reg[1] = f32x2_to_bf16x2_u32((b_f1.x * k_f1.x) * e2, (b_f1.y * k_f1.y) * e3);
        }

        for (int j = 0; j < s; ++j) {
          const int i_tc_j = j * kM3aBC;
          const int r_j_abs = i_tc_j + r_loc;
          uint32_t kg_reg[2] = {0u, 0u};
          if ((r_j_abs < valid_rows) && (c4 < K)) {
            const uint2 kj_u2 = *reinterpret_cast<const uint2*>(rest.s13.s_k + swz_bf16_64(r_j_abs, c4));
            const float2 kj_f0 = bf16x2_u32_to_f32x2(kj_u2.x);
            const float2 kj_f1 = bf16x2_u32_to_f32x2(kj_u2.y);
            const float e0 = fast_exp2(gn_s[0] - rest.s13.gf.s_g[swz_g_idx_64(r_j_abs, c4 + 0)]);
            const float e1 = fast_exp2(gn_s[1] - rest.s13.gf.s_g[swz_g_idx_64(r_j_abs, c4 + 1)]);
            const float e2 = fast_exp2(gn_s[2] - rest.s13.gf.s_g[swz_g_idx_64(r_j_abs, c4 + 2)]);
            const float e3 = fast_exp2(gn_s[3] - rest.s13.gf.s_g[swz_g_idx_64(r_j_abs, c4 + 3)]);
            kg_reg[0] = f32x2_to_bf16x2_u32(kj_f0.x * e0, kj_f0.y * e1);
            kg_reg[1] = f32x2_to_bf16x2_u32(kj_f1.x * e2, kj_f1.y * e3);
          }
          *reinterpret_cast<uint2*>(rest.s13.scr.tile.t0 + swz_bf16_64(r_loc, c4)) = make_uint2(qg_reg[0], qg_reg[1]);
          *reinterpret_cast<uint2*>(rest.s13.scr.tile.t1 + swz_bf16_64(r_loc, c4)) = make_uint2(kg_reg[0], kg_reg[1]);
          __syncthreads();

          if (warp_id == 0) {
            float acc_Aqk_sj[2][4] = {};
            m3a_warp_mma_nt<64, 64, K_PAD, 2>(
                acc_Aqk_sj, rest.s13.scr.tile.t0, rest.s13.scr.tile.t1, 0, 0, lane);
            store_16x16_Aqk_gmem(
                Aqk_chunk, acc_Aqk_sj, i_tc_s, i_tc_j, HV * kM3aBT, valid_rows, scale, false, lane);
          }
          __syncthreads();

          *reinterpret_cast<uint2*>(rest.s13.scr.tile.t0 + swz_bf16_64(r_loc, c4)) = make_uint2(bkg_reg[0], bkg_reg[1]);
          __syncthreads();

          if (warp_id == j) {
            m3a_warp_mma_nt<64, 64, K_PAD, 2>(
                acc_Akk_off, rest.s13.scr.tile.t0, rest.s13.scr.tile.t1, 0, 0, lane);
          }
          __syncthreads();
        }
      }

      // ---- Step 3.2: Diagonal Aqk_{s, s} & Akk_{s, s} with bf16x3 Ozaki precision ----
      float acc_Akk_diag[2][4] = {};
      {
        const int r_loc = tid >> 4;
        const int c4 = (tid & 15) * 4;
        const int r_abs = i_tc_s + r_loc;
        const bool row_valid = (r_abs < valid_rows) && (c4 < K);

        // Compute k_g (hi -> t0, lo -> t1)
        uint32_t kg_hi_u[2] = {0u, 0u}, kg_lo_u[2] = {0u, 0u};
        uint32_t qg_hi_u[2] = {0u, 0u}, qg_lo_u[2] = {0u, 0u};
        uint32_t bkg_hi_u[2] = {0u, 0u}, bkg_lo_u[2] = {0u, 0u};
        if (row_valid) {
          const uint2 q_u2 = *reinterpret_cast<const uint2*>(s_q + swz_bf16_64(r_abs, c4));
          const uint2 k_u2 = *reinterpret_cast<const uint2*>(rest.s13.s_k + swz_bf16_64(r_abs, c4));
          const uint2 b_u2 = *reinterpret_cast<const uint2*>(rest.s13.bu.s_b + swz_bf16_64(r_abs, c4));
          const float2 q_f[2] = {bf16x2_u32_to_f32x2(q_u2.x), bf16x2_u32_to_f32x2(q_u2.y)};
          const float2 k_f[2] = {bf16x2_u32_to_f32x2(k_u2.x), bf16x2_u32_to_f32x2(k_u2.y)};
          const float2 b_f[2] = {bf16x2_u32_to_f32x2(b_u2.x), bf16x2_u32_to_f32x2(b_u2.y)};
          const float q_a[4] = {q_f[0].x, q_f[0].y, q_f[1].x, q_f[1].y};
          const float k_a[4] = {k_f[0].x, k_f[0].y, k_f[1].x, k_f[1].y};
          const float b_a[4] = {b_f[0].x, b_f[0].y, b_f[1].x, b_f[1].y};

          __nv_bfloat16 khi[4], klo[4], qhi[4], qlo[4], bhi[4], blo[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float dm = rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + i)] - rest.s13.gf.s_g[swz_g_idx_64(i_tc_s, c4 + i)];
            const float gq = fast_exp2(dm) * scale_pos;
            const float gk = fast_exp2(-dm) * scale_neg;

            const float kf = k_a[i] * gk;
            khi[i] = __float2bfloat16(kf);
            klo[i] = __float2bfloat16(kf - __bfloat162float(khi[i]));

            const float qf = q_a[i] * gq;
            qhi[i] = __float2bfloat16(qf);
            qlo[i] = __float2bfloat16(qf - __bfloat162float(qhi[i]));

            const float bkf = (b_a[i] * k_a[i]) * gq;
            bhi[i] = __float2bfloat16(bkf);
            blo[i] = __float2bfloat16(bkf - __bfloat162float(bhi[i]));
          }
          kg_hi_u[0]  = pack_bf16x2(khi[0], khi[1]); kg_hi_u[1]  = pack_bf16x2(khi[2], khi[3]);
          kg_lo_u[0]  = pack_bf16x2(klo[0], klo[1]); kg_lo_u[1]  = pack_bf16x2(klo[2], klo[3]);
          qg_hi_u[0]  = pack_bf16x2(qhi[0], qhi[1]); qg_hi_u[1]  = pack_bf16x2(qhi[2], qhi[3]);
          qg_lo_u[0]  = pack_bf16x2(qlo[0], qlo[1]); qg_lo_u[1]  = pack_bf16x2(qlo[2], qlo[3]);
          bkg_hi_u[0] = pack_bf16x2(bhi[0], bhi[1]); bkg_hi_u[1] = pack_bf16x2(bhi[2], bhi[3]);
          bkg_lo_u[0] = pack_bf16x2(blo[0], blo[1]); bkg_lo_u[1] = pack_bf16x2(blo[2], blo[3]);
        }

        const int t_off = swz_bf16_64(r_loc, c4);
        *reinterpret_cast<uint2*>(rest.s13.scr.tile.t0 + t_off) = make_uint2(kg_hi_u[0], kg_hi_u[1]);
        *reinterpret_cast<uint2*>(rest.s13.scr.tile.t1 + t_off) = make_uint2(kg_lo_u[0], kg_lo_u[1]);
        __syncthreads();

        // Warp 0 caches B_hi and B_lo in registers across the 2 bf16x3 diagonal products
        constexpr int kKSteps = K_PAD / 16;
        uint32_t b_hi_reg[4][4];
        uint32_t b_lo_reg[4][4];
        if (warp_id == 0) {
          const int b_n_off_x4 = (lane & 7) + ((lane & 16) >> 1);
          const int b_k_off_x4 = lane & 8;
#pragma unroll
          for (int k_step = 0; k_step < kKSteps; ++k_step) {
            const int bk = k_step * 16 + b_k_off_x4;
            const int idx_b = swz_bf16_64(b_n_off_x4, bk);
            ldmatrix_x4(b_hi_reg[k_step], smem_u32addr(rest.s13.scr.tile.t0 + idx_b));
            ldmatrix_x4(b_lo_reg[k_step], smem_u32addr(rest.s13.scr.tile.t1 + idx_b));
          }
        }
        __syncthreads();

        // Aqk_{s, s}
        *reinterpret_cast<uint2*>(rest.s13.scr.tile.t0 + t_off) = make_uint2(qg_hi_u[0], qg_hi_u[1]);
        *reinterpret_cast<uint2*>(rest.s13.scr.tile.t1 + t_off) = make_uint2(qg_lo_u[0], qg_lo_u[1]);
        __syncthreads();
        if (warp_id == 0) {
          float acc_Aqk_diag[2][4] = {};
          const int a_r = lane & 15;
          const int a_c_off = (lane >> 4) << 3;
#pragma unroll
          for (int k_step = 0; k_step < kKSteps; ++k_step) {
            uint32_t a_hi[4], a_lo[4];
            const int a_idx = swz_bf16_64(a_r, k_step * 16 + a_c_off);
            ldmatrix_x4(a_hi, smem_u32addr(rest.s13.scr.tile.t0 + a_idx));
            ldmatrix_x4(a_lo, smem_u32addr(rest.s13.scr.tile.t1 + a_idx));
            uint32_t bh0[2] = {b_hi_reg[k_step][0], b_hi_reg[k_step][1]};
            uint32_t bh1[2] = {b_hi_reg[k_step][2], b_hi_reg[k_step][3]};
            uint32_t bl0[2] = {b_lo_reg[k_step][0], b_lo_reg[k_step][1]};
            uint32_t bl1[2] = {b_lo_reg[k_step][2], b_lo_reg[k_step][3]};
            mma_m16n8k16_bf16(acc_Aqk_diag[0], a_hi, bh0, acc_Aqk_diag[0]);
            mma_m16n8k16_bf16(acc_Aqk_diag[0], a_hi, bl0, acc_Aqk_diag[0]);
            mma_m16n8k16_bf16(acc_Aqk_diag[0], a_lo, bh0, acc_Aqk_diag[0]);
            mma_m16n8k16_bf16(acc_Aqk_diag[1], a_hi, bh1, acc_Aqk_diag[1]);
            mma_m16n8k16_bf16(acc_Aqk_diag[1], a_hi, bl1, acc_Aqk_diag[1]);
            mma_m16n8k16_bf16(acc_Aqk_diag[1], a_lo, bh1, acc_Aqk_diag[1]);
          }
          store_16x16_Aqk_gmem(
              Aqk_chunk, acc_Aqk_diag, i_tc_s, i_tc_s, HV * kM3aBT, valid_rows, scale, true, lane);
        }
        __syncthreads();

        // Akk_{s, s}
        *reinterpret_cast<uint2*>(rest.s13.scr.tile.t0 + t_off) = make_uint2(bkg_hi_u[0], bkg_hi_u[1]);
        *reinterpret_cast<uint2*>(rest.s13.scr.tile.t1 + t_off) = make_uint2(bkg_lo_u[0], bkg_lo_u[1]);
        __syncthreads();
        if (warp_id == 0) {
          const int a_r = lane & 15;
          const int a_c_off = (lane >> 4) << 3;
#pragma unroll
          for (int k_step = 0; k_step < kKSteps; ++k_step) {
            uint32_t a_hi[4], a_lo[4];
            const int a_idx = swz_bf16_64(a_r, k_step * 16 + a_c_off);
            ldmatrix_x4(a_hi, smem_u32addr(rest.s13.scr.tile.t0 + a_idx));
            ldmatrix_x4(a_lo, smem_u32addr(rest.s13.scr.tile.t1 + a_idx));
            uint32_t bh0[2] = {b_hi_reg[k_step][0], b_hi_reg[k_step][1]};
            uint32_t bh1[2] = {b_hi_reg[k_step][2], b_hi_reg[k_step][3]};
            uint32_t bl0[2] = {b_lo_reg[k_step][0], b_lo_reg[k_step][1]};
            uint32_t bl1[2] = {b_lo_reg[k_step][2], b_lo_reg[k_step][3]};
            mma_m16n8k16_bf16(acc_Akk_diag[0], a_hi, bh0, acc_Akk_diag[0]);
            mma_m16n8k16_bf16(acc_Akk_diag[0], a_hi, bl0, acc_Akk_diag[0]);
            mma_m16n8k16_bf16(acc_Akk_diag[0], a_lo, bh0, acc_Akk_diag[0]);
            mma_m16n8k16_bf16(acc_Akk_diag[1], a_hi, bh1, acc_Akk_diag[1]);
            mma_m16n8k16_bf16(acc_Akk_diag[1], a_hi, bl1, acc_Akk_diag[1]);
            mma_m16n8k16_bf16(acc_Akk_diag[1], a_lo, bh1, acc_Akk_diag[1]);
          }
        }
      }

      // ---- Step 3.2b: Emit qg[i_tc_s .. i_tc_s+15] before s_q rows die ----
      {
        const int r_loc = tid >> 4;
        const int c4 = (tid & 15) * 4;
        const int r_abs = i_tc_s + r_loc;
        if ((r_abs < valid_rows) && (c4 < K)) {
          const uint2 q_u2 = *reinterpret_cast<const uint2*>(s_q + swz_bf16_64(r_abs, c4));
          const float2 q_f0 = bf16x2_u32_to_f32x2(q_u2.x);
          const float2 q_f1 = bf16x2_u32_to_f32x2(q_u2.y);
          const float e0 = fast_exp2(rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + 0)]);
          const float e1 = fast_exp2(rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + 1)]);
          const float e2 = fast_exp2(rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + 2)]);
          const float e3 = fast_exp2(rest.s13.gf.s_g[swz_g_idx_64(r_abs, c4 + 3)]);
          *reinterpret_cast<uint2*>(qg_chunk + static_cast<int64_t>(r_abs) * hv_k_stride + c4) =
              make_uint2(f32x2_to_bf16x2_u32(q_f0.x * e0, q_f0.y * e1),
                         f32x2_to_bf16x2_u32(q_f1.x * e2, q_f1.y * e3));
        }
      }
      __syncthreads();

      // ---- Step 3.3: Invert 16x16 Akk_{s, s} via 3-step exact FP32 Neumann product -> s_q ----
      if (warp_id == 0) {
        const int r0_loc = lane >> 2;
        const int r1_loc = r0_loc + 8;
        const int c_off = (lane & 3) << 1;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const int c0_loc = n * 8 + c_off;
          const int c1_loc = c0_loc + 1;
          const bool v0 = (i_tc_s + r0_loc < valid_rows);
          const bool v1 = (i_tc_s + r1_loc < valid_rows);
          const float n00 = (v0 && (r0_loc > c0_loc)) ? (-acc_Akk_diag[n][0]) : 0.0f;
          const float n01 = (v0 && (r0_loc > c1_loc)) ? (-acc_Akk_diag[n][1]) : 0.0f;
          const float n10 = (v1 && (r1_loc > c0_loc)) ? (-acc_Akk_diag[n][2]) : 0.0f;
          const float n11 = (v1 && (r1_loc > c1_loc)) ? (-acc_Akk_diag[n][3]) : 0.0f;
          rest.s13.scr.inv.s_N[r0_loc * 16 + c0_loc] = n00;
          rest.s13.scr.inv.s_N[r0_loc * 16 + c1_loc] = n01;
          rest.s13.scr.inv.s_N[r1_loc * 16 + c0_loc] = n10;
          rest.s13.scr.inv.s_N[r1_loc * 16 + c1_loc] = n11;

          rest.s13.scr.inv.s_P[r0_loc * 16 + c0_loc] = ((r0_loc == c0_loc) ? 1.0f : n00);
          rest.s13.scr.inv.s_P[r0_loc * 16 + c1_loc] = ((r0_loc == c1_loc) ? 1.0f : n01);
          rest.s13.scr.inv.s_P[r1_loc * 16 + c0_loc] = ((r1_loc == c0_loc) ? 1.0f : n10);
          rest.s13.scr.inv.s_P[r1_loc * 16 + c1_loc] = ((r1_loc == c1_loc) ? 1.0f : n11);
        }
      }
      __syncthreads();

      {
        const int r = tid >> 4;   // 0..15
        const int c = tid & 15;   // 0..15
        float p_val = rest.s13.scr.inv.s_P[r * 16 + c];
#pragma unroll
        for (int step = 0; step < 3; ++step) {
          const int min_d = 2 << step;     // 2, 4, 8
          const int half_d = 1 << step;    // 1, 2, 4
          float n_new = 0.0f;
          if (r >= c + min_d) {
            for (int kk = c + half_d; kk <= r - half_d; ++kk) {
              n_new = fmaf(rest.s13.scr.inv.s_N[r * 16 + kk], rest.s13.scr.inv.s_N[kk * 16 + c], n_new);
            }
          }
          __syncthreads();
          rest.s13.scr.inv.s_N[r * 16 + c] = n_new;
          __syncthreads();
          float p_new = p_val;
          if (r >= c + min_d) {
            for (int kk = c + min_d; kk <= r; ++kk) {
              p_new = fmaf(rest.s13.scr.inv.s_P[r * 16 + kk], rest.s13.scr.inv.s_N[kk * 16 + c], p_new);
            }
          }
          p_val = p_new;
          if (step < 2) {
            __syncthreads();
            rest.s13.scr.inv.s_P[r * 16 + c] = p_val;
            __syncthreads();
          }
        }
        // Write Ai_{ss} (BF16, masked for invalid rows and strict upper triangle) into s_q
        const bool vr = (i_tc_s + r < valid_rows);
        const float out_v = (vr && (r >= c)) ? p_val : 0.0f;
        s_q[swz_bf16_64(i_tc_s + r, i_tc_s + c)] = __float2bfloat16(out_v);
      }
      // Zero non-diagonal columns in rows i_tc_s .. +15 of s_q (off-diag lower blocks will be filled in Step 3.4)
      if (tid < 128) {
        const int r_loc = tid >> 3;       // 0..15
        const int c = (tid & 7) << 3;     // 0, 8, ..., 56
        if ((c < i_tc_s) || (c >= i_tc_s + 16)) {
          *reinterpret_cast<uint4*>(s_q + swz_bf16_64(i_tc_s + r_loc, c)) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      // ---- Step 3.4 (s > 0): Schur update for off-diagonal Ai_{s, 0..s-1} -> s_q ----
      if (s > 0) {
        if (warp_id < s) {
          m3a_store_mma_swz<16, 2>(
              rest.s13.scr.schur.akk + warp_id * 256, acc_Akk_off, 0, 0, lane);
        }
        __syncthreads();

        if (warp_id < s) {
          float acc_m[2][4] = {};
          m3a_warp_mma_nn<64, 16, 16, 2>(
              acc_m, s_q, rest.s13.scr.schur.akk + warp_id * 256, i_tc_s, 0, lane, i_tc_s);
          m3a_store_mma_swz<16, 2>(
              rest.s13.scr.schur.m + warp_id * 256, acc_m, 0, 0, lane);
        }
        __syncthreads();

        if (warp_id < s) {
          const int j = warp_id;
          float acc_ai[2][4] = {};
#pragma unroll
          for (int m = 0; m < 3; ++m) {
            if ((m >= j) && (m < s)) {
              m3a_warp_mma_nn<16, 64, 16, 2>(
                  acc_ai, rest.s13.scr.schur.m + m * 256, s_q + (m * 16) * 64, 0, j * 16, lane);
            }
          }
          // Notice acc_ai = sum M @ Ai; we need -acc_ai!
          // Store negated result into s_q[i_tc_s .. +15, j*16 .. +15] masked by valid_rows
          m3a_store_mma_swz<64, 2>(
              s_q, acc_ai, i_tc_s, j * 16, lane, -1.0f, true, valid_rows);
        }
        __syncthreads();
      }
    }

    // Zero strict upper-triangular 16x16 blocks of Aqk_out (s < j) on valid rows (r_abs < valid_rows).
    // Rows r_abs >= valid_rows correspond to t >= T (outside [B, T, HV, 64]) and must not be written.
    // Diagonal upper-triangle (col > row inside s == j) is already zeroed by store_16x16_Aqk_gmem.
    // 6 upper blocks x 16 rows x 16 cols = 192 BF16x8 (uint4) stores:
    //   tid in [  0,  96): s=0 (rows  0..15), cols 16..63
    //   tid in [ 96, 160): s=1 (rows 16..31), cols 32..63
    //   tid in [160, 192): s=2 (rows 32..47), cols 48..63
    if (tid < 192) {
      int r_abs, c_u;
      if (tid < 96) {
        r_abs = tid / 6;
        c_u = 16 + (tid % 6) * 8;
      } else if (tid < 160) {
        const int u = tid - 96;
        r_abs = 16 + (u >> 2);
        c_u = 32 + (u & 3) * 8;
      } else {
        const int u = tid - 160;
        r_abs = 32 + (u >> 1);
        c_u = 48 + (u & 1) * 8;
      }
      if (r_abs < valid_rows) {
        *reinterpret_cast<uint4*>(Aqk_chunk + static_cast<int64_t>(r_abs) * hv_a_stride + c_u) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }

    // Optionally emit Akk_inv [B, T, HV, 64]
    if constexpr (STORE_AKK) {
      __nv_bfloat16* Akk_chunk =
          Akk_out + (static_cast<int64_t>(i_b) * T + t_cta) * hv_a_stride + static_cast<int64_t>(i_hv) * kM3aBT;
      store_swz_64xC_to_gmem(Akk_chunk, s_q, hv_a_stride, valid_rows, kM3aBT, tid);
    }
  }

  // ==========================================================================
  // STAGE 4A: Emit kg -> HBM and compute w_wy = Akk_inv @ (k * b * exp2(g))
  // ==========================================================================
  {
    const int64_t hv_k_stride = static_cast<int64_t>(HV) * K;
    __nv_bfloat16* kg_chunk = kg_out + (static_cast<int64_t>(i_b) * T + t_cta) * hv_k_stride + static_cast<int64_t>(i_hv) * K;
    __nv_bfloat16* w_chunk  = w_wy_out + (static_cast<int64_t>(i_b) * T + t_cta) * hv_k_stride + static_cast<int64_t>(i_hv) * K;

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * kM3aThreads + tid;
      const int r = idx >> 3;
      const int c = (idx & 7) << 3;
      const int s_off = swz_bf16_64(r, c);
      if ((r < valid_rows) && (c < K)) {
        const uint4 k_u4 = *reinterpret_cast<const uint4*>(rest.s13.s_k + s_off);
        const uint4 b_u4 = *reinterpret_cast<const uint4*>(rest.s13.bu.s_b + s_off);
        const uint32_t k_w[4] = {k_u4.x, k_u4.y, k_u4.z, k_u4.w};
        const uint32_t b_w[4] = {b_u4.x, b_u4.y, b_u4.z, b_u4.w};
        uint32_t kg_w[4];
        uint32_t kbg_w[4];
#pragma unroll
        for (int p2 = 0; p2 < 4; ++p2) {
          const int c_i = c + p2 * 2;
          const float2 kf = bf16x2_u32_to_f32x2(k_w[p2]);
          const float2 bf = bf16x2_u32_to_f32x2(b_w[p2]);
          const float g0 = rest.s13.gf.s_g[swz_g_idx_64(r, c_i + 0)];
          const float g1 = rest.s13.gf.s_g[swz_g_idx_64(r, c_i + 1)];
          const float gn0 = rest.s13.gf.s_g[swz_g_idx_64(last_loc, c_i + 0)];
          const float gn1 = rest.s13.gf.s_g[swz_g_idx_64(last_loc, c_i + 1)];
          kg_w[p2] = f32x2_to_bf16x2_u32(kf.x * fast_exp2(gn0 - g0), kf.y * fast_exp2(gn1 - g1));
          kbg_w[p2] = f32x2_to_bf16x2_u32(
              kf.x * bf.x * fast_exp2(g0),
              kf.y * bf.y * fast_exp2(g1));
        }
        *reinterpret_cast<uint4*>(kg_chunk + static_cast<int64_t>(r) * hv_k_stride + c) =
            make_uint4(kg_w[0], kg_w[1], kg_w[2], kg_w[3]);
        *reinterpret_cast<uint4*>(rest.s13.s_k + s_off) =
            make_uint4(kbg_w[0], kbg_w[1], kbg_w[2], kbg_w[3]);
      } else {
        *reinterpret_cast<uint4*>(rest.s13.s_k + s_off) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    constexpr int kWnW = K_PAD / 16;
    float acc_wy[kWnW][4] = {};
    const int w_col_base = wn2 * (K_PAD / 2);
    m3a_warp_mma_nn<64, 64, 64, kWnW>(acc_wy, s_q, rest.s13.s_k, wm4 * 16, w_col_base, lane);
    m3a_store_mma_swz<64, kWnW>(rest.s13.bu.s_b, acc_wy, wm4 * 16, w_col_base, lane);
    __syncthreads();
    store_swz_64xC_to_gmem(w_chunk, rest.s13.bu.s_b, hv_k_stride, valid_rows, K, tid);
  }
  __syncthreads();

  // ==========================================================================
  // STAGE 4B: V ShortConv1d(W=4) + SiLU + w_up (w0 @ ww^T) + u_wy = Akk_inv @ (v * w_gate)
  // ==========================================================================
  {
    const int v_head_ch_base = 2 * H * K + i_hv * V;
    const int64_t hv_v_stride = static_cast<int64_t>(HV) * V;
    __nv_bfloat16* u_chunk = u_wy_out + (static_cast<int64_t>(i_b) * T + t_cta) * hv_v_stride + static_cast<int64_t>(i_hv) * V;
    __nv_bfloat16* v_save_chunk = SAVE_QKV
        ? (v_out + (static_cast<int64_t>(i_b) * T + t_cta) * hv_v_stride + static_cast<int64_t>(i_hv) * V)
        : nullptr;
    const __nv_bfloat16* w0_chunk = w0 + static_cast<int64_t>(i_b) * sw_b + static_cast<int64_t>(t_cta) * sw_t;

    for (int v_off = 0; v_off < V; v_off += 64) {
      const int v_cols = min(64, V - v_off);
      const int v_ch_off = v_head_ch_base + v_off;
      const __nv_bfloat16* x_v_base = qkv_raw + static_cast<int64_t>(i_b) * sq_b + v_ch_off;
      const __nv_bfloat16* p_v_base = has_prefix ? (conv_prefix + static_cast<int64_t>(i_b) * sp_b + v_ch_off) : nullptr;

      load_conv_67x64_swz(
          rest.s4.s_xv, x_v_base, p_v_base, sq_t, sp_t, t_cta, T, v_cols,
          has_prefix, qkv_align16, qkv_align8, pre_align16, pre_align8, tid);
      cp_async_commit();

      // 32 lanes x 2 channels/lane = 64 channels per warp (0..63)
      const int c0 = lane * 2;
      float vw0[2], vw1[2], vw2[2], vw3[2], vb[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = c0 + j;
        if (c < v_cols) {
          const int ch = v_ch_off + c;
          vw0[j] = load_scalar_f32(conv_weight, ch * 4 + 0, weight_is_fp32);
          vw1[j] = load_scalar_f32(conv_weight, ch * 4 + 1, weight_is_fp32);
          vw2[j] = load_scalar_f32(conv_weight, ch * 4 + 2, weight_is_fp32);
          vw3[j] = load_scalar_f32(conv_weight, ch * 4 + 3, weight_is_fp32);
          vb[j] = has_conv_bias ? load_scalar_f32(conv_bias, ch, bias_is_fp32) : 0.0f;
        } else {
          vw0[j] = vw1[j] = vw2[j] = vw3[j] = vb[j] = 0.0f;
        }
      }

      cp_async_wait_all();
      __syncthreads();

      const int r_base = warp_id * 8;
      float x0_0, x0_1, x1_0, x1_1, x2_0, x2_1;
      {
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(rest.s4.s_xv + swz_bf16_64(r_base + 0, c0));
        const float2 f0_v = bf16x2_u32_to_f32x2(u0);
        x0_0 = f0_v.x; x0_1 = f0_v.y;

        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(rest.s4.s_xv + swz_bf16_64(r_base + 1, c0));
        const float2 f1_v = bf16x2_u32_to_f32x2(u1);
        x1_0 = f1_v.x; x1_1 = f1_v.y;

        const uint32_t u2 = *reinterpret_cast<const uint32_t*>(rest.s4.s_xv + swz_bf16_64(r_base + 2, c0));
        const float2 f2_v = bf16x2_u32_to_f32x2(u2);
        x2_0 = f2_v.x; x2_1 = f2_v.y;
      }

#pragma unroll
      for (int dr = 0; dr < 8; ++dr) {
        const int r = r_base + dr;
        const uint32_t u3 = *reinterpret_cast<const uint32_t*>(rest.s4.s_xv + swz_bf16_64(r + 3, c0));
        const float2 f3_v = bf16x2_u32_to_f32x2(u3);
        const float x3_0 = f3_v.x;
        const float x3_1 = f3_v.y;

        uint32_t v_pack = 0u;
        if ((r < valid_rows) && (c0 < v_cols)) {
          const float z0 = fmaf(vw3[0], x3_0, fmaf(vw2[0], x2_0, fmaf(vw1[0], x1_0, fmaf(vw0[0], x0_0, vb[0]))));
          const float z1 = fmaf(vw3[1], x3_1, fmaf(vw2[1], x2_1, fmaf(vw1[1], x1_1, fmaf(vw0[1], x0_1, vb[1]))));
          v_pack = f32x2_to_bf16x2_u32(z0 * fast_sigmoid(z0), z1 * fast_sigmoid(z1));
          if constexpr (SAVE_QKV) {
            *reinterpret_cast<uint32_t*>(
                v_save_chunk + static_cast<int64_t>(r) * hv_v_stride + v_off + c0) = v_pack;
          }
        }
        *reinterpret_cast<uint32_t*>(rest.s4.s_v + swz_bf16_64(r, c0)) = v_pack;
        x0_0 = x1_0; x0_1 = x1_1;
        x1_0 = x2_0; x1_1 = x2_1;
        x2_0 = x3_0; x2_1 = x3_1;
      }
      __syncthreads();

      // Compute w_gate = w0 @ ww^T in registers across R_w
      float acc_wg[4][4] = {};
      const int w_col_base = wn2 * 32;
      const __nv_bfloat16* ww_slice = ww + static_cast<int64_t>(i_hv * V + v_off) * ww_stride;
      for (int r_blk = 0; r_blk < R_w; r_blk += 64) {
        const int rem_r = min(64, R_w - r_blk);
        load_2d_bf16_swz<64, 64>(
            rest.s4.s_w0, w0_chunk + r_blk, sw_t, valid_rows, rem_r, w0_align16, w0_align8, tid);
        load_2d_bf16_swz<64, 64>(
            rest.s4.s_ww, ww_slice + r_blk, ww_stride, v_cols, rem_r, ww_align16, ww_align8, tid);
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();
        m3a_warp_mma_nt<64, 64, 64, 4>(acc_wg, rest.s4.s_w0, rest.s4.s_ww, wm4 * 16, w_col_base, lane);
        __syncthreads();
      }

      // Multiply s_v in-place by activated w_gate (each thread owns 8 disjoint BF16 pairs in MMA layout)
      {
        const int r0 = wm4 * 16 + (lane >> 2);
        const int r1 = r0 + 8;
        const int c_off = (lane & 3) << 1;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int c = w_col_base + n * 8 + c_off;
          if (c < v_cols) {
            if (r0 < valid_rows) {
              const int idx0 = swz_bf16_64(r0, c);
              const float2 vf0 = bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(rest.s4.s_v + idx0));
              float wg0 = __bfloat162float(__float2bfloat16(acc_wg[n][0]));
              float wg1 = __bfloat162float(__float2bfloat16(acc_wg[n][1]));
              if (use_w_sigmoid) {
                wg0 = fast_sigmoid(wg0);
                wg1 = fast_sigmoid(wg1);
              }
              *reinterpret_cast<uint32_t*>(rest.s4.s_v + idx0) = f32x2_to_bf16x2_u32(vf0.x * wg0, vf0.y * wg1);
            }
            if (r1 < valid_rows) {
              const int idx1 = swz_bf16_64(r1, c);
              const float2 vf1 = bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(rest.s4.s_v + idx1));
              float wg2 = __bfloat162float(__float2bfloat16(acc_wg[n][2]));
              float wg3 = __bfloat162float(__float2bfloat16(acc_wg[n][3]));
              if (use_w_sigmoid) {
                wg2 = fast_sigmoid(wg2);
                wg3 = fast_sigmoid(wg3);
              }
              *reinterpret_cast<uint32_t*>(rest.s4.s_v + idx1) = f32x2_to_bf16x2_u32(vf1.x * wg2, vf1.y * wg3);
            }
          }
        }
      }
      __syncthreads();

      // u_wy = Akk_inv (s_q) @ (v * w_gate) (rest.s4.s_v) -> stage in rest.s4.s_w0 -> store coalesced
      float acc_u[4][4] = {};
      m3a_warp_mma_nn<64, 64, 64, 4>(acc_u, s_q, rest.s4.s_v, wm4 * 16, w_col_base, lane);
      m3a_store_mma_swz<64, 4>(rest.s4.s_w0, acc_u, wm4 * 16, w_col_base, lane);
      __syncthreads();
      store_swz_64xC_to_gmem(u_chunk + v_off, rest.s4.s_w0, hv_v_stride, valid_rows, v_cols, tid);
      __syncthreads();
    }
  }
}

template <int K_PAD, bool SAVE_QKV, bool STORE_AKK, bool SAVE_B_GUARDED>
void dispatch_m3a_kernel(
    const __nv_bfloat16* qkv_raw,
    const __nv_bfloat16* conv_prefix,
    const void* conv_weight,
    const void* conv_bias,
    const __nv_bfloat16* f0,
    const __nv_bfloat16* fw,
    const __nv_bfloat16* b0,
    const __nv_bfloat16* bw,
    const __nv_bfloat16* w0,
    const __nv_bfloat16* ww,
    const void* A_log,
    const void* dt_bias,
    __nv_bfloat16* Aqk_out,
    __nv_bfloat16* Akk_out,
    __nv_bfloat16* w_wy_out,
    __nv_bfloat16* u_wy_out,
    __nv_bfloat16* qg_out,
    __nv_bfloat16* kg_out,
    float* g_last_out,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* b_guarded_out,
    int64_t sq_b,
    int64_t sq_t,
    int64_t sp_b,
    int64_t sp_t,
    int64_t sf_b,
    int64_t sf_t,
    int64_t sb_b,
    int64_t sb_t,
    int64_t sw_b,
    int64_t sw_t,
    int64_t fw_stride,
    int64_t bw_stride,
    int64_t ww_stride,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int R_f,
    int R_b,
    int R_w,
    float eps,
    float scale,
    float lower_bound,
    float b_scale,
    float beta_guard_margin,
    uint32_t flags,
    uint32_t align_flags,
    cudaStream_t stream) {
  static bool carveout_set = false;
  if (!carveout_set) {
    const cudaError_t err = cudaFuncSetAttribute(
        gdn2_conv_lowrank_intra_wy_fwd_kernel<K_PAD, SAVE_QKV, STORE_AKK, SAVE_B_GUARDED>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
    }
    carveout_set = true;
  }

  const dim3 grid(NT, B * HV);
  const dim3 block(kM3aThreads);
  gdn2_conv_lowrank_intra_wy_fwd_kernel<K_PAD, SAVE_QKV, STORE_AKK, SAVE_B_GUARDED><<<grid, block, 0, stream>>>(
      qkv_raw, conv_prefix, conv_weight, conv_bias,
      f0, fw, b0, bw, w0, ww, A_log, dt_bias,
      Aqk_out, Akk_out, w_wy_out, u_wy_out, qg_out, kg_out, g_last_out,
      q_out, k_out, v_out, b_guarded_out,
      sq_b, sq_t, sp_b, sp_t, sf_b, sf_t, sb_b, sb_t, sw_b, sw_t,
      fw_stride, bw_stride, ww_stride,
      B, T, NT, H, HV, K, V, R_f, R_b, R_w,
      eps, scale, lower_bound, b_scale, beta_guard_margin, flags, align_flags);
}

template <int K_PAD>
void dispatch_m3a_modes(
    const __nv_bfloat16* qkv_raw,
    const __nv_bfloat16* conv_prefix,
    const void* conv_weight,
    const void* conv_bias,
    const __nv_bfloat16* f0,
    const __nv_bfloat16* fw,
    const __nv_bfloat16* b0,
    const __nv_bfloat16* bw,
    const __nv_bfloat16* w0,
    const __nv_bfloat16* ww,
    const void* A_log,
    const void* dt_bias,
    __nv_bfloat16* Aqk_out,
    __nv_bfloat16* Akk_out,
    __nv_bfloat16* w_wy_out,
    __nv_bfloat16* u_wy_out,
    __nv_bfloat16* qg_out,
    __nv_bfloat16* kg_out,
    float* g_last_out,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* b_guarded_out,
    int64_t sq_b,
    int64_t sq_t,
    int64_t sp_b,
    int64_t sp_t,
    int64_t sf_b,
    int64_t sf_t,
    int64_t sb_b,
    int64_t sb_t,
    int64_t sw_b,
    int64_t sw_t,
    int64_t fw_stride,
    int64_t bw_stride,
    int64_t ww_stride,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int R_f,
    int R_b,
    int R_w,
    float eps,
    float scale,
    float lower_bound,
    float b_scale,
    float beta_guard_margin,
    uint32_t flags,
    uint32_t align_flags,
    bool save_qkv,
    bool store_akk,
    bool save_b_guarded,
    cudaStream_t stream) {
#define CALL_M3A_DISPATCH(SQKV, SAKK, SBG)                                                      \
  dispatch_m3a_kernel<K_PAD, SQKV, SAKK, SBG>(                                                  \
      qkv_raw, conv_prefix, conv_weight, conv_bias,                                             \
      f0, fw, b0, bw, w0, ww, A_log, dt_bias,                                                   \
      Aqk_out, Akk_out, w_wy_out, u_wy_out, qg_out, kg_out, g_last_out,                         \
      q_out, k_out, v_out, b_guarded_out,                                                       \
      sq_b, sq_t, sp_b, sp_t, sf_b, sf_t, sb_b, sb_t, sw_b, sw_t,                               \
      fw_stride, bw_stride, ww_stride,                                                          \
      B, T, NT, H, HV, K, V, R_f, R_b, R_w,                                                     \
      eps, scale, lower_bound, b_scale, beta_guard_margin, flags, align_flags, stream)

  if (!save_qkv && !store_akk && !save_b_guarded) {
    CALL_M3A_DISPATCH(false, false, false);
  } else if (save_qkv && store_akk && !save_b_guarded) {
    CALL_M3A_DISPATCH(true, true, false);
  } else if (save_qkv && store_akk && save_b_guarded) {
    CALL_M3A_DISPATCH(true, true, true);
  } else if (!save_qkv && !store_akk && save_b_guarded) {
    CALL_M3A_DISPATCH(false, false, true);
  } else if (save_qkv && !store_akk && !save_b_guarded) {
    CALL_M3A_DISPATCH(true, false, false);
  } else if (save_qkv && !store_akk && save_b_guarded) {
    CALL_M3A_DISPATCH(true, false, true);
  } else if (!save_qkv && store_akk && !save_b_guarded) {
    CALL_M3A_DISPATCH(false, true, false);
  } else {
    CALL_M3A_DISPATCH(false, true, true);
  }
#undef CALL_M3A_DISPATCH
}

inline bool check_ptr_align16(const void* ptr, int B, int64_t sb, int64_t st, int dim_mult) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return ((addr & 15u) == 0u) && (B == 1 || (sb & 7) == 0) && ((st & 7) == 0) && ((dim_mult & 7) == 0);
}

inline bool check_ptr_align8(const void* ptr, int B, int64_t sb, int64_t st, int dim_mult) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return ((addr & 7u) == 0u) && (B == 1 || (sb & 3) == 0) && ((st & 3) == 0) && ((dim_mult & 3) == 0);
}

}  // namespace

void launch_conv_lowrank_intra_wy_fwd(
    const __nv_bfloat16* qkv_raw,
    const __nv_bfloat16* conv_prefix,
    const void* conv_weight,
    bool conv_weight_is_fp32,
    const void* conv_bias,
    bool conv_bias_is_fp32,
    const __nv_bfloat16* f0,
    const __nv_bfloat16* fw,
    const __nv_bfloat16* b0,
    const __nv_bfloat16* bw,
    const __nv_bfloat16* w0,
    const __nv_bfloat16* ww,
    const void* A_log,
    bool a_log_is_fp32,
    const void* dt_bias,
    bool dt_bias_is_fp32,
    __nv_bfloat16* Aqk_out,
    __nv_bfloat16* Akk_out,
    __nv_bfloat16* w_wy_out,
    __nv_bfloat16* u_wy_out,
    __nv_bfloat16* qg_out,
    __nv_bfloat16* kg_out,
    float* g_last_out,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* b_guarded_out,
    int64_t sq_b,
    int64_t sq_t,
    int64_t sp_b,
    int64_t sp_t,
    int64_t sf_b,
    int64_t sf_t,
    int64_t sb_b,
    int64_t sb_t,
    int64_t sw_b,
    int64_t sw_t,
    int64_t fw_stride,
    int64_t bw_stride,
    int64_t ww_stride,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int R_f,
    int R_b,
    int R_w,
    float eps,
    float scale,
    bool use_lower_bound,
    float lower_bound,
    float b_scale,
    bool use_bw_sigmoid,
    bool use_w_sigmoid,
    bool beta_guard,
    float beta_guard_margin,
    bool beta_guard_b_is_logits,
    bool save_qkv,
    bool store_akk,
    bool save_b_guarded,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || NT <= 0 || H <= 0 || HV <= 0) {
    return;
  }

  uint32_t flags = 0u;
  if (conv_weight_is_fp32)      flags |= kM3aFlagWeightFp32;
  if (conv_bias_is_fp32)        flags |= kM3aFlagBiasFp32;
  if (a_log_is_fp32)            flags |= kM3aFlagALogFp32;
  if (dt_bias_is_fp32)          flags |= kM3aFlagDtBiasFp32;
  if (conv_prefix != nullptr)   flags |= kM3aFlagHasPrefix;
  if (conv_bias != nullptr)     flags |= kM3aFlagHasConvBias;
  if (dt_bias != nullptr)       flags |= kM3aFlagHasDtBias;
  if (use_lower_bound)          flags |= kM3aFlagUseLowerBound;
  if (use_bw_sigmoid)           flags |= kM3aFlagUseBwSigmoid;
  if (use_w_sigmoid)            flags |= kM3aFlagUseWSigmoid;
  if (beta_guard)               flags |= kM3aFlagBetaGuard;
  if (beta_guard_b_is_logits)   flags |= kM3aFlagBetaBLogits;

  uint32_t align_flags = 0u;
  if (check_ptr_align16(qkv_raw, B, sq_b, sq_t, (K & 7) | (V & 7))) align_flags |= kAlignQkv16;
  if (check_ptr_align8(qkv_raw, B, sq_b, sq_t, (K & 3) | (V & 3)))  align_flags |= kAlignQkv8;
  if (conv_prefix != nullptr) {
    if (check_ptr_align16(conv_prefix, B, sp_b, sp_t, (K & 7) | (V & 7))) align_flags |= kAlignPre16;
    if (check_ptr_align8(conv_prefix, B, sp_b, sp_t, (K & 3) | (V & 3)))  align_flags |= kAlignPre8;
  }
  if (check_ptr_align16(f0, B, sf_b, sf_t, R_f)) align_flags |= kAlignF016;
  if (check_ptr_align8(f0, B, sf_b, sf_t, R_f))  align_flags |= kAlignF08;
  if (check_ptr_align16(fw, 1, 0, fw_stride, K * static_cast<int>(fw_stride))) align_flags |= kAlignFw16;
  if (check_ptr_align8(fw, 1, 0, fw_stride, K * static_cast<int>(fw_stride)))  align_flags |= kAlignFw8;

  if (check_ptr_align16(b0, B, sb_b, sb_t, R_b)) align_flags |= kAlignB016;
  if (check_ptr_align8(b0, B, sb_b, sb_t, R_b))  align_flags |= kAlignB08;
  if (check_ptr_align16(bw, 1, 0, bw_stride, K * static_cast<int>(bw_stride))) align_flags |= kAlignBw16;
  if (check_ptr_align8(bw, 1, 0, bw_stride, K * static_cast<int>(bw_stride)))  align_flags |= kAlignBw8;

  if (check_ptr_align16(w0, B, sw_b, sw_t, R_w)) align_flags |= kAlignW016;
  if (check_ptr_align8(w0, B, sw_b, sw_t, R_w))  align_flags |= kAlignW08;
  if (check_ptr_align16(ww, 1, 0, ww_stride, V * static_cast<int>(ww_stride))) align_flags |= kAlignWw16;
  if (check_ptr_align8(ww, 1, 0, ww_stride, V * static_cast<int>(ww_stride)))  align_flags |= kAlignWw8;

  const bool eff_save_bg = beta_guard && save_b_guarded && (b_guarded_out != nullptr);
  const bool eff_store_akk = store_akk && (Akk_out != nullptr);
  const bool eff_save_qkv = save_qkv && (q_out != nullptr) && (k_out != nullptr) && (v_out != nullptr);

  if (K <= 32) {
    dispatch_m3a_modes<32>(
        qkv_raw, conv_prefix, conv_weight, conv_bias,
        f0, fw, b0, bw, w0, ww, A_log, dt_bias,
        Aqk_out, Akk_out, w_wy_out, u_wy_out, qg_out, kg_out, g_last_out,
        q_out, k_out, v_out, b_guarded_out,
        sq_b, sq_t, sp_b, sp_t, sf_b, sf_t, sb_b, sb_t, sw_b, sw_t,
        fw_stride, bw_stride, ww_stride,
        B, T, NT, H, HV, K, V, R_f, R_b, R_w,
        eps, scale, lower_bound, b_scale, beta_guard_margin,
        flags, align_flags, eff_save_qkv, eff_store_akk, eff_save_bg, stream);
  } else {
    dispatch_m3a_modes<64>(
        qkv_raw, conv_prefix, conv_weight, conv_bias,
        f0, fw, b0, bw, w0, ww, A_log, dt_bias,
        Aqk_out, Akk_out, w_wy_out, u_wy_out, qg_out, kg_out, g_last_out,
        q_out, k_out, v_out, b_guarded_out,
        sq_b, sq_t, sp_b, sp_t, sf_b, sf_t, sb_b, sb_t, sw_b, sw_t,
        fw_stride, bw_stride, ww_stride,
        B, T, NT, H, HV, K, V, R_f, R_b, R_w,
        eps, scale, lower_bound, b_scale, beta_guard_margin,
        flags, align_flags, eff_save_qkv, eff_store_akk, eff_save_bg, stream);
  }
}

}  // namespace gdn2_cuda
