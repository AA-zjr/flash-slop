#include "gdn2_cuda_common.cuh"

#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cstdint>

namespace gdn2_cuda {

namespace {

constexpr int kFwdBT = 64;
constexpr int kFwdThreads = 256;  // 8 warps: Warps 0..3 core recurrence, Warps 4..7 epilogue + gate

// Feature / layout bitflags
constexpr uint32_t kFwdFlagUseCP        = 1u << 0;
constexpr uint32_t kFwdFlagUseInitState = 1u << 1;
constexpr uint32_t kFwdFlagH0Fp32       = 1u << 2;
constexpr uint32_t kFwdFlagGkLastOnly   = 1u << 3;
constexpr uint32_t kFwdFlagGkFp32       = 1u << 4;
constexpr uint32_t kFwdFlagNwFp32       = 1u << 5;
constexpr uint32_t kFwdFlagGbFp32       = 1u << 6;
constexpr uint32_t kFwdFlagHasGb        = 1u << 7;
constexpr uint32_t kFwdFlagLowrankGate  = 1u << 8;
constexpr uint32_t kFwdFlagSaveH        = 1u << 9;
constexpr uint32_t kFwdFlagSaveVNew     = 1u << 10;
constexpr uint32_t kFwdFlagStoreHt      = 1u << 11;
constexpr uint32_t kFwdFlagHtFp32       = 1u << 12;
constexpr uint32_t kFwdFlagSaveOPre     = 1u << 13;
constexpr uint32_t kFwdFlagStoreRstd    = 1u << 14;
constexpr uint32_t kFwdFlagStoreBf16Y   = 1u << 15;
constexpr uint32_t kFwdFlagHasFp8Col    = 1u << 16;
constexpr uint32_t kFwdFlagG0Align16    = 1u << 17;
constexpr uint32_t kFwdFlagGwAlign16    = 1u << 18;
constexpr uint32_t kFwdFlagOgAlign16    = 1u << 19;

// Dynamic SMEM byte layout (<= 98,816 B, 1 CTA/SM on sm_120a):
//   s_h       [2][64][64] bf16 swz : 16,384 B  (offset     0)
//   s_u_vn    [2][64][64] bf16 swz : 16,384 B  (offset 16,384)
//   s_o_pre   [2][64][64] bf16 swz : 16,384 B  (offset 32,768)
//   s_q       [64][64]    bf16 swz :  8,192 B  (offset 49,152)
//   s_kw      [64][64]    bf16 swz :  8,192 B  (offset 57,344)
//   s_Aqk     [64][64]    bf16 swz :  8,192 B  (offset 65,536)
//   s_g0      [64][64]    bf16 swz :  8,192 B  (offset 73,728) -- aliased as s_fp8_col [128][64] u8 in Phase B
//   s_gw      [64][64]    bf16 swz :  8,192 B  (offset 81,920) -- aliased as s_fp8_row [64][128] u8 in Phase B
//   s_gk      [64]        f32      :    256 B  (offset 90,112)
//   s_nw      [128]       f32      :    512 B  (offset 90,368)
//   s_gb      [128]       f32      :    512 B  (offset 90,880)
//   s_amax    [8]         f32(pad) :    128 B  (offset 91,392)
//   Total                          : 91,520 B  (89.375 KiB <= 98,816 B)
constexpr size_t kOffSH     = 0;
constexpr size_t kOffSUVn   = 16384;
constexpr size_t kOffSOPre  = 32768;
constexpr size_t kOffSQ     = 49152;
constexpr size_t kOffSKW    = 57344;
constexpr size_t kOffSAqk   = 65536;
constexpr size_t kOffSG0    = 73728;
constexpr size_t kOffSGw    = 81920;
constexpr size_t kOffSGk    = 90112;
constexpr size_t kOffSNw    = 90368;
constexpr size_t kOffSGb    = 90880;
constexpr size_t kOffSAmax  = 91392;
constexpr size_t kSmemBytes = 91520;

static_assert(kSmemBytes <= 98816, "Dynamic SMEM must stay <= 98,816 B for sm_120a (+1,024 B overhead <= 101,376 B)");

template <int BAR_ID>
__device__ __forceinline__ void bar_sync_128() {
  static_assert(BAR_ID >= 1 && BAR_ID <= 15, "BAR_ID must be in [1, 15]");
  asm volatile("bar.sync %0, 128;\n" : : "n"(BAR_ID) : "memory");
}

__device__ __forceinline__ float load_scalar_f32(const void* ptr, int64_t idx, bool is_fp32) {
  if (is_fp32) {
    return static_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ bool fwd_flag(uint32_t flags, uint32_t bit) {
  return (flags & bit) != 0u;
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

// Swizzled index for [128_v][64_t] uint8_t colwise FP8 staging buffer (0 bank conflicts on read).
__device__ __forceinline__ int swz_fp8_col_idx(int v, int t) {
  const int t_swz = (t & 3) | (((t >> 2) ^ (v & 15)) << 2);
  return (v << 6) + t_swz;
}

// Swizzled index for [64_t][128_v] uint8_t rowwise FP8 staging buffer.
__device__ __forceinline__ int swz_fp8_row_idx(int r, int c) {
  return (r << 7) + (c ^ ((r & 7) << 4));
}

// Cooperative 256-thread 128-bit cp.async load of a [64, <=64] BF16 tile into [64, 64] swz SMEM.
__device__ __forceinline__ void load_bf16_64x64_swz_256t(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    int tid) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = p * kFwdThreads + tid;
    const int r = idx >> 3;
    const int c = (idx & 7) << 3;
    const bool pred = (r < valid_rows) && (c < valid_cols);
    const void* src_ptr = pred
        ? static_cast<const void*>(g_src + static_cast<int64_t>(r) * row_stride + c)
        : static_cast<const void*>(g_src);
    cp_async_cg_16_pred(s_dst + swz_bf16_64(r, c), src_ptr, pred);
  }
}

// Cooperative 128-thread 128-bit cp.async load of a [64, <=64] BF16 tile into [64, 64] swz SMEM.
__device__ __forceinline__ void load_bf16_64x64_swz_128t(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    int local_tid) {
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int idx = p * 128 + local_tid;
    const int r = idx >> 3;
    const int c = (idx & 7) << 3;
    const bool pred = (r < valid_rows) && (c < valid_cols);
    const void* src_ptr = pred
        ? static_cast<const void*>(g_src + static_cast<int64_t>(r) * row_stride + c)
        : static_cast<const void*>(g_src);
    cp_async_cg_16_pred(s_dst + swz_bf16_64(r, c), src_ptr, pred);
  }
}

// General fallback loader for strided BF16 views whose pointer or row_stride is not 16B-aligned.
__device__ __forceinline__ void load_bf16_64x64_swz_unaligned_128t(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    int local_tid) {
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int idx = p * 128 + local_tid;
    const int r = idx >> 3;
    const int c = (idx & 7) << 3;
    uint4 pack = make_uint4(0u, 0u, 0u, 0u);
    if (r < valid_rows && c < valid_cols) {
      const __nv_bfloat16* row_ptr = g_src + static_cast<int64_t>(r) * row_stride + c;
      const int rem = valid_cols - c;
      if (rem >= 8) {
        pack.x = pack_bf16x2(row_ptr[0], row_ptr[1]);
        pack.y = pack_bf16x2(row_ptr[2], row_ptr[3]);
        pack.z = pack_bf16x2(row_ptr[4], row_ptr[5]);
        pack.w = pack_bf16x2(row_ptr[6], row_ptr[7]);
      } else {
        const __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);
        const __nv_bfloat16 a0 = (0 < rem) ? row_ptr[0] : zero_bf;
        const __nv_bfloat16 a1 = (1 < rem) ? row_ptr[1] : zero_bf;
        const __nv_bfloat16 a2 = (2 < rem) ? row_ptr[2] : zero_bf;
        const __nv_bfloat16 a3 = (3 < rem) ? row_ptr[3] : zero_bf;
        const __nv_bfloat16 a4 = (4 < rem) ? row_ptr[4] : zero_bf;
        const __nv_bfloat16 a5 = (5 < rem) ? row_ptr[5] : zero_bf;
        const __nv_bfloat16 a6 = (6 < rem) ? row_ptr[6] : zero_bf;
        const __nv_bfloat16 a7 = (7 < rem) ? row_ptr[7] : zero_bf;
        pack.x = pack_bf16x2(a0, a1);
        pack.y = pack_bf16x2(a2, a3);
        pack.z = pack_bf16x2(a4, a5);
        pack.w = pack_bf16x2(a6, a7);
      }
    }
    *reinterpret_cast<uint4*>(s_dst + swz_bf16_64(r, c)) = pack;
  }
}

// Coalesced 128-bit store from [64, 64] swizzled SMEM -> global BF16 [valid_rows, <=64].
__device__ __forceinline__ void store_swz_64x64_to_gmem_128t(
    __nv_bfloat16* __restrict__ g_dst,
    const __nv_bfloat16* __restrict__ s_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    int local_tid) {
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int idx = p * 128 + local_tid;
    const int r = idx >> 3;
    const int c = (idx & 7) << 3;
    if (r < valid_rows && c < valid_cols) {
      const uint4 val = *reinterpret_cast<const uint4*>(s_src + swz_bf16_64(r, c));
      *reinterpret_cast<uint4*>(g_dst + static_cast<int64_t>(r) * row_stride + c) = val;
    }
  }
}

// Pack a warp's [16, 64] FP32 accumulator (8 n8 tiles) into [64, 64] swizzled BF16 SMEM.
template <int N, int ACC_BASE = 0>
__device__ __forceinline__ void store_mma_16x64_to_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const float (&acc)[N][4],
    int row_base,
    int lane,
    bool mask_valid_rows,
    int valid_rows) {
  const int r0 = row_base + (lane >> 2);
  const int r1 = r0 + 8;
  const int c_off = (lane & 3) << 1;
  const bool v0 = !mask_valid_rows || (r0 < valid_rows);
  const bool v1 = !mask_valid_rows || (r1 < valid_rows);
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int c = n * 8 + c_off;
    const uint32_t p0 = v0 ? f32x2_to_bf16x2_u32(acc[ACC_BASE + n][0], acc[ACC_BASE + n][1]) : 0u;
    const uint32_t p1 = v1 ? f32x2_to_bf16x2_u32(acc[ACC_BASE + n][2], acc[ACC_BASE + n][3]) : 0u;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r0, c)) = p0;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16_64(r1, c)) = p1;
  }
}

// C[16, 64] += A[16, K_RED] @ B[K_RED, 64] (both [64, 64] swizzled BF16 row-major).
__device__ __forceinline__ void warp_mma_nn_16x64(
    float (&acc)[8][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int a_row_base,
    int k_red,
    int lane) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

#pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    if (kk >= k_red) {
      break;
    }
    uint32_t a[4];
    ldmatrix_x4(a, smem_u32addr(s_A + swz_bf16_64(a_r, kk + a_c_off)));
#pragma unroll
    for (int n2 = 0; n2 < 8; n2 += 2) {
      uint32_t b[4];
      ldmatrix_x4_trans(
          b, smem_u32addr(s_B + swz_bf16_64(kk + b_r_off, n2 * 8 + b_c_off)));
      mma_m16n8k16_bf16_b2(acc[n2 + 0], a, b[0], b[1], acc[n2 + 0]);
      mma_m16n8k16_bf16_b2(acc[n2 + 1], a, b[2], b[3], acc[n2 + 1]);
    }
  }
}

// C[16, 64] += A[16, K_RED] @ B_rhs^T[K_RED, 64] (B_rhs stored as [64_N, 64_K] swizzled).
__device__ __forceinline__ void warp_mma_nt_16x64(
    float (&acc)[8][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B_rhs,
    int a_row_base,
    int k_red,
    int lane) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_n_off_x4 = (lane & 7) + ((lane & 16) >> 1);
  const int b_k_off_x4 = lane & 8;

#pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    if (kk >= k_red) {
      break;
    }
    uint32_t a[4];
    ldmatrix_x4(a, smem_u32addr(s_A + swz_bf16_64(a_r, kk + a_c_off)));
#pragma unroll
    for (int n2 = 0; n2 < 8; n2 += 2) {
      uint32_t b[4];
      ldmatrix_x4(
          b, smem_u32addr(s_B_rhs + swz_bf16_64(n2 * 8 + b_n_off_x4, kk + b_k_off_x4)));
      mma_m16n8k16_bf16_b2(acc[n2 + 0], a, b[0], b[1], acc[n2 + 0]);
      mma_m16n8k16_bf16_b2(acc[n2 + 1], a, b[2], b[3], acc[n2 + 1]);
    }
  }
}

// C[16, 64] += tril(A)[16, 64] @ B[64, 64] (lower-triangular row >= col, both [64, 64] swizzled).
__device__ __forceinline__ void warp_mma_tril_nn_16x64(
    float (&acc)[8][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int a_row_base,
    int lane) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const uint32_t m_lo = (group >= (t4 * 2)) ? 0x0000ffffu : 0u;
  const uint32_t m_hi = (group >= (t4 * 2 + 1)) ? 0xffff0000u : 0u;
  const uint32_t diag_mask03 = m_lo | m_hi;

#pragma unroll
  for (int kk = 0; kk < kFwdBT; kk += 16) {
    if (kk > a_row_base) {
      break;
    }
    uint32_t a[4];
    ldmatrix_x4(a, smem_u32addr(s_A + swz_bf16_64(a_r, kk + a_c_off)));
    if (kk == a_row_base) {
      a[0] &= diag_mask03;
      a[2] = 0u;
      a[3] &= diag_mask03;
    }
#pragma unroll
    for (int n2 = 0; n2 < 8; n2 += 2) {
      uint32_t b[4];
      ldmatrix_x4_trans(
          b, smem_u32addr(s_B + swz_bf16_64(kk + b_r_off, n2 * 8 + b_c_off)));
      mma_m16n8k16_bf16_b2(acc[n2 + 0], a, b[0], b[1], acc[n2 + 0]);
      mma_m16n8k16_bf16_b2(acc[n2 + 1], a, b[2], b[3], acc[n2 + 1]);
    }
  }
}

// C[16, 64] += A_orig^T[16, L] @ B[L, 64] (A_orig is [64_t, 64_k] swizzled, B is [64_t, 64_v] swizzled).
template <int N, int ACC_BASE = 0>
__device__ __forceinline__ void warp_mma_tn_16x64(
    float (&acc)[N][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B,
    int a_col_base,
    int valid_t_rows,
    int lane) {
  const int a_t_off = (lane & 7) + ((lane & 16) >> 1);
  const int a_k_off = a_col_base + (lane & 8);
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

#pragma unroll
  for (int kk = 0; kk < kFwdBT; kk += 16) {
    if (kk >= valid_t_rows) {
      break;
    }
    uint32_t a[4];
    ldmatrix_x4_trans(a, smem_u32addr(s_A_orig + swz_bf16_64(kk + a_t_off, a_k_off)));
#pragma unroll
    for (int n2 = 0; n2 < 8; n2 += 2) {
      uint32_t b[4];
      ldmatrix_x4_trans(
          b, smem_u32addr(s_B + swz_bf16_64(kk + b_r_off, n2 * 8 + b_c_off)));
      mma_m16n8k16_bf16_b2(acc[ACC_BASE + n2 + 0], a, b[0], b[1], acc[ACC_BASE + n2 + 0]);
      mma_m16n8k16_bf16_b2(acc[ACC_BASE + n2 + 1], a, b[2], b[3], acc[ACC_BASE + n2 + 1]);
    }
  }
}

template <bool V_GT_64, bool FP8_OUT>
__global__ __launch_bounds__(kFwdThreads, 1) void gdn2_fwd_h_o_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const void* __restrict__ gk,
    const __nv_bfloat16* __restrict__ A,
    const void* __restrict__ h0,
    const float* __restrict__ h_init_cp,
    const int16_t* __restrict__ fwd_win_len,
    const uint8_t* __restrict__ head_has_weak_fwd,
    const void* __restrict__ norm_weight,
    float norm_eps,
    const __nv_bfloat16* __restrict__ out_gate_full,
    int64_t sog_b,
    int64_t sog_t,
    int64_t sog_h,
    const __nv_bfloat16* __restrict__ g0,
    int64_t sg0_m,
    const __nv_bfloat16* __restrict__ gw,
    int64_t sgw_row,
    const void* __restrict__ gb,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ v_new_out,
    void* __restrict__ ht_out,
    __nv_bfloat16* __restrict__ o_pre_out,
    float* __restrict__ rstd_out,
    __nv_bfloat16* __restrict__ bf16_y_out,
    uint8_t* __restrict__ fp8_out_row,
    uint8_t* __restrict__ fp8_out_col,
    const float* __restrict__ fp8_scale,
    float* __restrict__ fp8_amax,
    int B,
    int T,
    int NT,
    int P,
    int H,
    int HV,
    int K,
    int V,
    int R,
    float scale,
    uint32_t flags) {
  struct alignas(16) FwdSmemWord { uint4 v; }; extern __shared__ uint4 smem_raw_u4[];
  static_assert(sizeof(FwdSmemWord) == 16 && alignof(uint4) >= 16, "16B alignment required");
  uint8_t* const smem_raw = reinterpret_cast<uint8_t*>(smem_raw_u4);

  __nv_bfloat16* const s_h = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffSH);
  __nv_bfloat16* const s_u_vn = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffSUVn);
  __nv_bfloat16* const s_o_pre = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffSOPre);
  __nv_bfloat16* const s_q = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffSQ);
  __nv_bfloat16* const s_kw = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffSKW);
  __nv_bfloat16* const s_Aqk = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffSAqk);
  __nv_bfloat16* const s_g0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffSG0);
  __nv_bfloat16* const s_gw = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffSGw);
  float* const s_gk = reinterpret_cast<float*>(smem_raw + kOffSGk);
  float* const s_nw = reinterpret_cast<float*>(smem_raw + kOffSNw);
  float* const s_gb = reinterpret_cast<float*>(smem_raw + kOffSGb);
  float* const s_amax = reinterpret_cast<float*>(smem_raw + kOffSAmax);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const bool is_core = (warp_id < 4);
  const int local_tid = tid & 127;
  const int w_local = warp_id & 3;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const int row_base = w_local * 16;
  const int r0 = row_base + group;
  const int r1 = r0 + 8;
  const int c_off = t4 << 1;

  const int i_p = static_cast<int>(blockIdx.x);
  const int i_bh = static_cast<int>(blockIdx.y);
  const int i_b = i_bh / HV;
  const int i_hv = i_bh % HV;
  const int i_h_qk = i_hv / (HV / H);

  const int64_t bos = static_cast<int64_t>(i_b) * T;
  const int64_t boh = static_cast<int64_t>(i_b) * NT;
  const int64_t hk_stride = static_cast<int64_t>(H) * K;
  const int64_t hvk_stride = static_cast<int64_t>(HV) * K;
  const int64_t hvv_stride = static_cast<int64_t>(HV) * V;
  const int64_t ha_stride = static_cast<int64_t>(HV) * kFwdBT;
  const int64_t state_kv_stride = static_cast<int64_t>(K) * V;
  const int64_t state_hv_stride = static_cast<int64_t>(HV) * state_kv_stride;

  const __nv_bfloat16* const q_base = q + (bos * H + i_h_qk) * K;
  const __nv_bfloat16* const k_base = k + (bos * H + i_h_qk) * K;
  const __nv_bfloat16* const w_base = w + (bos * HV + i_hv) * K;
  const __nv_bfloat16* const u_base = u + (bos * HV + i_hv) * V;
  const __nv_bfloat16* const A_base = A + (bos * HV + i_hv) * kFwdBT;
  const int64_t gk_head_off = fwd_flag(flags, kFwdFlagGkLastOnly)
      ? ((boh * HV + i_hv) * K)
      : ((bos * HV + i_hv) * K);

  const int c_start = fwd_flag(flags, kFwdFlagUseCP) ? ((i_p * NT) / P) : 0;
  const int c_end = fwd_flag(flags, kFwdFlagUseCP) ? (((i_p + 1) * NT) / P) : NT;

  int loop_start = c_start;
  bool do_inline_warmup = false;
  if (fwd_flag(flags, kFwdFlagUseCP)) {
    const int win_len = static_cast<int>(fwd_win_len[static_cast<int64_t>(i_bh) * P + i_p]);
    const uint8_t has_weak = head_has_weak_fwd[i_bh];
    do_inline_warmup = (i_p > 0) && (win_len > 0) && (has_weak == 0);
    if (do_inline_warmup) {
      loop_start = c_start - win_len;
      if (loop_start < 0) {
        loop_start = 0;
      }
    }
  }

  // Load norm_weight [V] (only when store_y && norm_weight != nullptr) and optional gb into SMEM.
  if (tid < 128) {
    const bool store_y_f = fwd_flag(flags, kFwdFlagStoreBf16Y) || FP8_OUT;
    s_nw[tid] = (store_y_f && norm_weight != nullptr && tid < V)
        ? load_scalar_f32(norm_weight, tid, fwd_flag(flags, kFwdFlagNwFp32))
        : 0.0f;
    s_gb[tid] = (store_y_f && fwd_flag(flags, kFwdFlagHasGb) && tid < V)
        ? load_scalar_f32(gb, static_cast<int64_t>(i_hv) * V + tid, fwd_flag(flags, kFwdFlagGbFp32))
        : 0.0f;
  }

  constexpr int kNV = V_GT_64 ? 16 : 8;
  constexpr int kVHCount = V_GT_64 ? 2 : 1;

  // Warps 0..3 hold h[64, 128] FP32 in registers across chunks (64 regs/thread at V=128).
  // Warps 4..7 reuse the same register array for g_acc[kNV][4] within each chunk so NVCC
  // never keeps both live simultaneously (eliminates register bloat / local spills).
  float state_or_gate[kNV][4];
  if (is_core) {
#pragma unroll
    for (int n = 0; n < kNV; ++n) {
      state_or_gate[n][0] = 0.0f;
      state_or_gate[n][1] = 0.0f;
      state_or_gate[n][2] = 0.0f;
      state_or_gate[n][3] = 0.0f;
    }
    if (fwd_flag(flags, kFwdFlagUseCP) && !do_inline_warmup) {
      const float* const h_init_ptr =
          h_init_cp + ((static_cast<int64_t>(i_b) * P + i_p) * HV + i_hv) * state_kv_stride;
#pragma unroll
      for (int n = 0; n < kNV; ++n) {
        const int cv = n * 8 + c_off;
        if (cv < V) {
          if (r0 < K) {
            const float2 d0 = *reinterpret_cast<const float2*>(
                h_init_ptr + static_cast<int64_t>(r0) * V + cv);
            state_or_gate[n][0] = d0.x;
            state_or_gate[n][1] = d0.y;
          }
          if (r1 < K) {
            const float2 d1 = *reinterpret_cast<const float2*>(
                h_init_ptr + static_cast<int64_t>(r1) * V + cv);
            state_or_gate[n][2] = d1.x;
            state_or_gate[n][3] = d1.y;
          }
        }
      }
    } else if (!fwd_flag(flags, kFwdFlagUseCP) && fwd_flag(flags, kFwdFlagUseInitState)) {
      const int64_t h0_off = static_cast<int64_t>(i_bh) * state_kv_stride;
      if (fwd_flag(flags, kFwdFlagH0Fp32)) {
        const float* const h0_f = static_cast<const float*>(h0) + h0_off;
#pragma unroll
        for (int n = 0; n < kNV; ++n) {
          const int cv = n * 8 + c_off;
          if (cv < V) {
            if (r0 < K) {
              const float2 d0 = *reinterpret_cast<const float2*>(
                  h0_f + static_cast<int64_t>(r0) * V + cv);
              state_or_gate[n][0] = d0.x;
              state_or_gate[n][1] = d0.y;
            }
            if (r1 < K) {
              const float2 d1 = *reinterpret_cast<const float2*>(
                  h0_f + static_cast<int64_t>(r1) * V + cv);
              state_or_gate[n][2] = d1.x;
              state_or_gate[n][3] = d1.y;
            }
          }
        }
      } else {
        const __nv_bfloat16* const h0_b = static_cast<const __nv_bfloat16*>(h0) + h0_off;
#pragma unroll
        for (int n = 0; n < kNV; ++n) {
          const int cv = n * 8 + c_off;
          if (cv < V) {
            if (r0 < K) {
              const float2 d0 = bf16x2_u32_to_f32x2(
                  *reinterpret_cast<const uint32_t*>(h0_b + static_cast<int64_t>(r0) * V + cv));
              state_or_gate[n][0] = d0.x;
              state_or_gate[n][1] = d0.y;
            }
            if (r1 < K) {
              const float2 d1 = bf16x2_u32_to_f32x2(
                  *reinterpret_cast<const uint32_t*>(h0_b + static_cast<int64_t>(r1) * V + cv));
              state_or_gate[n][2] = d1.x;
              state_or_gate[n][3] = d1.y;
            }
          }
        }
      }
    }
  }

  float local_amax = 0.0f;

  // Prologue: prefetch first chunk inputs if loop is non-empty.
  if (loop_start < c_end) {
    const int64_t t0_first = static_cast<int64_t>(loop_start) * kFwdBT;
    const int L_first = min(kFwdBT, T - static_cast<int>(t0_first));
    const bool first_in_main = (loop_start >= c_start);

    load_bf16_64x64_swz_256t(
        s_kw, w_base + t0_first * hvk_stride, hvk_stride, L_first, K, tid);
    load_bf16_64x64_swz_256t(
        s_u_vn, u_base + t0_first * hvv_stride, hvv_stride, L_first, min(64, V), tid);
    if constexpr (V_GT_64) {
      load_bf16_64x64_swz_256t(
          s_u_vn + 4096,
          u_base + t0_first * hvv_stride + 64,
          hvv_stride,
          L_first,
          max(0, V - 64),
          tid);
    }
    if (first_in_main) {
      load_bf16_64x64_swz_256t(
          s_q, q_base + t0_first * hk_stride, hk_stride, L_first, K, tid);
      load_bf16_64x64_swz_256t(
          s_Aqk, A_base + t0_first * ha_stride, ha_stride, L_first, kFwdBT, tid);
    }
    if (tid < 64) {
      float g_val = 0.0f;
      if (tid < K) {
        const int64_t gk_idx = gk_head_off +
            (fwd_flag(flags, kFwdFlagGkLastOnly) ? static_cast<int64_t>(loop_start) : (t0_first + L_first - 1)) * hvk_stride +
            tid;
        g_val = fwd_flag(flags, kFwdFlagGkFp32)
            ? static_cast<const float*>(gk)[gk_idx]
            : __bfloat162float(static_cast<const __nv_bfloat16*>(gk)[gk_idx]);
      }
      s_gk[tid] = g_val;
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
  }

#pragma unroll 1
  for (int c = loop_start; c < c_end; ++c) {
    const int64_t t0 = static_cast<int64_t>(c) * kFwdBT;
    const int L = min(kFwdBT, T - static_cast<int>(t0));
    const bool in_main = (c >= c_start);
    const bool has_next = (c + 1 < c_end);

    // =========================================================================
    // Phase A (Concurrent):
    //   Warps 0..3: stage h -> s_h (+ save_h), v_new = u - w @ h (+ save_v_new),
    //               prefetch k[c] -> s_kw, compute o_pre -> s_o_pre.
    //   Warps 4..7: compute g_full = g0 @ gw^T + gb OR load out_gate_full -> state_or_gate.
    // =========================================================================
    if (is_core) {
      // 1. Pack bf16(r_h) -> s_h and optionally save h_out[c].
      store_mma_16x64_to_swz<kNV, 0>(s_h, state_or_gate, row_base, lane, false, kFwdBT);
      if constexpr (V_GT_64) {
        store_mma_16x64_to_swz<kNV, 8>(s_h + 4096, state_or_gate, row_base, lane, false, kFwdBT);
      }
      bar_sync_128<1>();

      if (fwd_flag(flags, kFwdFlagSaveH) && in_main) {
        __nv_bfloat16* const h_dst =
            h_out + ((boh + c) * HV + i_hv) * state_kv_stride;
#pragma unroll 1
        for (int vh = 0; vh < kVHCount; ++vh) {
          const int v_cols = (vh == 0) ? min(64, V) : max(0, V - 64);
          store_swz_64x64_to_gmem_128t(
              h_dst + vh * 64, s_h + vh * 4096, V, K, v_cols, local_tid);
        }
      }

      // 2. Compute v_new = u - w @ bf16(h) in-place into s_u_vn.
#pragma unroll
      for (int vh = 0; vh < kVHCount; ++vh) {
        float v_sub[8][4] = {};
        warp_mma_nn_16x64(v_sub, s_kw, s_h + vh * 4096, row_base, K, lane);
        __nv_bfloat16* const s_uv_h = s_u_vn + vh * 4096;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int col = n * 8 + c_off;
          const uint32_t u0_u = *reinterpret_cast<const uint32_t*>(s_uv_h + swz_bf16_64(r0, col));
          const uint32_t u1_u = *reinterpret_cast<const uint32_t*>(s_uv_h + swz_bf16_64(r1, col));
          const float2 u0_f = bf16x2_u32_to_f32x2(u0_u);
          const float2 u1_f = bf16x2_u32_to_f32x2(u1_u);
          const uint32_t vn0 = (r0 < L)
              ? f32x2_to_bf16x2_u32(u0_f.x - v_sub[n][0], u0_f.y - v_sub[n][1])
              : 0u;
          const uint32_t vn1 = (r1 < L)
              ? f32x2_to_bf16x2_u32(u1_f.x - v_sub[n][2], u1_f.y - v_sub[n][3])
              : 0u;
          *reinterpret_cast<uint32_t*>(s_uv_h + swz_bf16_64(r0, col)) = vn0;
          *reinterpret_cast<uint32_t*>(s_uv_h + swz_bf16_64(r1, col)) = vn1;
        }
      }
      bar_sync_128<1>();

      // 3. Issue async prefetch for k[c] -> s_kw (hidden behind o_pre MMAs) + optional save_v_new.
      load_bf16_64x64_swz_128t(
          s_kw, k_base + t0 * hk_stride, hk_stride, L, K, local_tid);
      cp_async_commit();

      if (fwd_flag(flags, kFwdFlagSaveVNew) && in_main) {
        __nv_bfloat16* const vn_dst =
            v_new_out + ((bos + t0) * HV + i_hv) * V;
#pragma unroll 1
        for (int vh = 0; vh < kVHCount; ++vh) {
          const int v_cols = (vh == 0) ? min(64, V) : max(0, V - 64);
          store_swz_64x64_to_gmem_128t(
              vn_dst + vh * 64, s_u_vn + vh * 4096, hvv_stride, L, v_cols, local_tid);
        }
      }

      // 4. Compute o_pre = scale * (q @ bf16(h)) + tril(Aqk) @ v_new -> s_o_pre.
      if (in_main) {
#pragma unroll
        for (int vh = 0; vh < kVHCount; ++vh) {
          float o_acc[8][4] = {};
          warp_mma_nn_16x64(o_acc, s_q, s_h + vh * 4096, row_base, K, lane);
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            o_acc[n][0] *= scale;
            o_acc[n][1] *= scale;
            o_acc[n][2] *= scale;
            o_acc[n][3] *= scale;
          }
          warp_mma_tril_nn_16x64(o_acc, s_Aqk, s_u_vn + vh * 4096, row_base, lane);
          store_mma_16x64_to_swz(
              s_o_pre + vh * 4096, o_acc, row_base, lane, true, L);
        }
      }

      cp_async_wait_all();
    } else {
      if (in_main && (fwd_flag(flags, kFwdFlagStoreBf16Y) || FP8_OUT)) {
        if (fwd_flag(flags, kFwdFlagLowrankGate)) {
          const __nv_bfloat16* const g0_chunk = g0 + (bos + t0) * sg0_m;
          const __nv_bfloat16* const gw_head = gw + static_cast<int64_t>(i_hv) * V * sgw_row;
          const bool has_gb_f = fwd_flag(flags, kFwdFlagHasGb);

#pragma unroll
          for (int vh = 0; vh < kVHCount; ++vh) {
            float g_tmp[8][4] = {};
            const int v_off = vh * 64;
            const int v_len = min(64, max(0, V - v_off));
#pragma unroll 1
            for (int r_off = 0; r_off < R; r_off += 64) {
              const int r_len = min(64, R - r_off);
              if (fwd_flag(flags, kFwdFlagG0Align16)) {
                load_bf16_64x64_swz_128t(
                    s_g0, g0_chunk + r_off, sg0_m, L, r_len, local_tid);
              } else {
                load_bf16_64x64_swz_unaligned_128t(
                    s_g0, g0_chunk + r_off, sg0_m, L, r_len, local_tid);
              }
              if (fwd_flag(flags, kFwdFlagGwAlign16)) {
                load_bf16_64x64_swz_128t(
                    s_gw, gw_head + v_off * sgw_row + r_off, sgw_row, v_len, r_len, local_tid);
                cp_async_commit();
                cp_async_wait_all();
              } else {
                cp_async_commit();
                cp_async_wait_all();
                load_bf16_64x64_swz_unaligned_128t(
                    s_gw, gw_head + v_off * sgw_row + r_off, sgw_row, v_len, r_len, local_tid);
              }
              bar_sync_128<2>();
              warp_mma_nt_16x64(g_tmp, s_g0, s_gw, row_base, r_len, lane);
              bar_sync_128<2>();
            }
            // Add optional bias, round to BF16, and pack 2x BF16 into state_or_gate[0..7][0..3] (-32 regs).
#pragma unroll
            for (int n_loc = 0; n_loc < 8; ++n_loc) {
              const int n = vh * 8 + n_loc;
              const int cv = n * 8 + c_off;
              const float b0 = (has_gb_f && cv < V) ? s_gb[cv + 0] : 0.0f;
              const float b1 = (has_gb_f && cv + 1 < V) ? s_gb[cv + 1] : 0.0f;
              const uint32_t u0 = f32x2_to_bf16x2_u32(g_tmp[n_loc][0] + b0, g_tmp[n_loc][1] + b1);
              const uint32_t u1 = f32x2_to_bf16x2_u32(g_tmp[n_loc][2] + b0, g_tmp[n_loc][3] + b1);
              state_or_gate[n >> 1][(n & 1) * 2 + 0] = __uint_as_float(u0);
              state_or_gate[n >> 1][(n & 1) * 2 + 1] = __uint_as_float(u1);
            }
          }
        } else {
          const __nv_bfloat16* const og_chunk =
              out_gate_full + static_cast<int64_t>(i_b) * sog_b + t0 * sog_t + static_cast<int64_t>(i_hv) * sog_h;
          if (fwd_flag(flags, kFwdFlagOgAlign16)) {
            load_bf16_64x64_swz_128t(s_g0, og_chunk, sog_t, L, min(64, V), local_tid);
            if constexpr (V_GT_64) {
              load_bf16_64x64_swz_128t(
                  s_gw, og_chunk + 64, sog_t, L, max(0, V - 64), local_tid);
            }
            cp_async_commit();
            cp_async_wait_all();
          } else {
            load_bf16_64x64_swz_unaligned_128t(s_g0, og_chunk, sog_t, L, min(64, V), local_tid);
            if constexpr (V_GT_64) {
              load_bf16_64x64_swz_unaligned_128t(
                  s_gw, og_chunk + 64, sog_t, L, max(0, V - 64), local_tid);
            }
          }
          bar_sync_128<2>();

#pragma unroll
          for (int n = 0; n < kNV; ++n) {
            const int vh = n >> 3;
            const int col = (n & 7) * 8 + c_off;
            const __nv_bfloat16* const src_g = (vh == 0) ? s_g0 : s_gw;
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(src_g + swz_bf16_64(r0, col));
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(src_g + swz_bf16_64(r1, col));
            state_or_gate[n >> 1][(n & 1) * 2 + 0] = __uint_as_float(u0);
            state_or_gate[n >> 1][(n & 1) * 2 + 1] = __uint_as_float(u1);
          }
        }
      }
    }

    __syncthreads();  // Barrier 1: s_o_pre, s_kw (k[c]), s_u_vn (v_new[c]), s_gk ready.

    // =========================================================================
    // Phase B (Concurrent):
    //   Warps 0..3: prefetch q/Aqk[c+1], decay r_h by exp2(gk), r_h += k^T @ v_new
    //               with overlapped u[c+1] (vh=0 then vh=1), w[c+1], and gk[c+1].
    //   Warps 4..7: optional save_o_pre, exact warp-shuffle rstd (+ optional rstd_out),
    //               sigmoid-gated RMSNorm -> BF16 / FP8 E4M3 (row + col + amax).
    // =========================================================================
    if (is_core) {
      const int c_next = c + 1;
      const int64_t t0_next = static_cast<int64_t>(c_next) * kFwdBT;
      const int L_next = has_next ? min(kFwdBT, T - static_cast<int>(t0_next)) : 0;

      // s_q and s_Aqk are dead after Barrier 1; start next-chunk prefetch before MMAs.
      if (has_next && (c_next >= c_start)) {
        load_bf16_64x64_swz_128t(
            s_q, q_base + t0_next * hk_stride, hk_stride, L_next, K, local_tid);
        load_bf16_64x64_swz_128t(
            s_Aqk, A_base + t0_next * ha_stride, ha_stride, L_next, kFwdBT, local_tid);
        cp_async_commit();
      }

      const float e0 = fast_exp2(s_gk[r0]);
      const float e1 = fast_exp2(s_gk[r1]);
#pragma unroll
      for (int n = 0; n < kNV; ++n) {
        state_or_gate[n][0] *= e0;
        state_or_gate[n][1] *= e0;
        state_or_gate[n][2] *= e1;
        state_or_gate[n][3] *= e1;
      }

      // vh = 0: accumulate k^T @ v_new[0..63], then immediately prefetch u[c+1] half 0
      // (plus w[c+1] when V <= 64) after bar_sync_128<1>() prevents WAR on s_u_vn[0..4095] / s_gk.
      warp_mma_tn_16x64<kNV, 0>(state_or_gate, s_kw, s_u_vn, row_base, L, lane);
      if (has_next) {
        bar_sync_128<1>();
        load_bf16_64x64_swz_128t(
            s_u_vn, u_base + t0_next * hvv_stride, hvv_stride, L_next, min(64, V), local_tid);
        if constexpr (!V_GT_64) {
          load_bf16_64x64_swz_128t(
              s_kw, w_base + t0_next * hvk_stride, hvk_stride, L_next, K, local_tid);
        }
        cp_async_commit();
      }

      if constexpr (V_GT_64) {
        // vh = 1: overlapped with q/Aqk/u_half0[c+1] cp.async, then prefetch u[c+1] half 1 + w[c+1].
        warp_mma_tn_16x64<kNV, 8>(state_or_gate, s_kw, s_u_vn + 4096, row_base, L, lane);
        if (has_next) {
          bar_sync_128<1>();
          load_bf16_64x64_swz_128t(
              s_u_vn + 4096,
              u_base + t0_next * hvv_stride + 64,
              hvv_stride,
              L_next,
              max(0, V - 64),
              local_tid);
          load_bf16_64x64_swz_128t(
              s_kw, w_base + t0_next * hvk_stride, hvk_stride, L_next, K, local_tid);
          cp_async_commit();
        }
      }

      if (has_next) {
        if (local_tid < 64) {
          float g_val = 0.0f;
          if (local_tid < K) {
            const int64_t gk_idx = gk_head_off +
                (fwd_flag(flags, kFwdFlagGkLastOnly) ? static_cast<int64_t>(c_next) : (t0_next + L_next - 1)) * hvk_stride +
                local_tid;
            g_val = fwd_flag(flags, kFwdFlagGkFp32)
                ? static_cast<const float*>(gk)[gk_idx]
                : __bfloat162float(static_cast<const __nv_bfloat16*>(gk)[gk_idx]);
          }
          s_gk[local_tid] = g_val;
        }
        // Complete all next-chunk cp.async transfers on Warps 0..3 concurrently with Warps 4..7 epilogue.
        cp_async_wait_all();
      }
    } else {
      if (in_main) {
        if (fwd_flag(flags, kFwdFlagSaveOPre)) {
          __nv_bfloat16* const op_dst =
              o_pre_out + ((bos + t0) * HV + i_hv) * V;
#pragma unroll
          for (int vh = 0; vh < kVHCount; ++vh) {
            const int v_cols = (vh == 0) ? min(64, V) : max(0, V - 64);
            store_swz_64x64_to_gmem_128t(
                op_dst + vh * 64, s_o_pre + vh * 4096, hvv_stride, L, v_cols, local_tid);
          }
        }

        if (fwd_flag(flags, kFwdFlagStoreRstd) || fwd_flag(flags, kFwdFlagStoreBf16Y) || FP8_OUT) {
          float sum_sq0 = 0.0f;
          float sum_sq1 = 0.0f;

#pragma unroll 1
          for (int n = 0; n < kNV; ++n) {
            const int vh = n >> 3;
            const int col = (n & 7) * 8 + c_off;
            const __nv_bfloat16* const src_op = s_o_pre + vh * 4096;
            const float2 f0 = bf16x2_u32_to_f32x2(
                *reinterpret_cast<const uint32_t*>(src_op + swz_bf16_64(r0, col)));
            const float2 f1 = bf16x2_u32_to_f32x2(
                *reinterpret_cast<const uint32_t*>(src_op + swz_bf16_64(r1, col)));
            const int cv = n * 8 + c_off;
            if (cv < V) {
              sum_sq0 = fmaf(f0.x, f0.x, sum_sq0);
              sum_sq0 = fmaf(f0.y, f0.y, sum_sq0);
              sum_sq1 = fmaf(f1.x, f1.x, sum_sq1);
              sum_sq1 = fmaf(f1.y, f1.y, sum_sq1);
            }
          }

          // Reduce across the 4 threads (t4 = 0..3) owning V columns of row r0 / r1.
          sum_sq0 += __shfl_xor_sync(0xffffffffu, sum_sq0, 1);
          sum_sq0 += __shfl_xor_sync(0xffffffffu, sum_sq0, 2);
          sum_sq1 += __shfl_xor_sync(0xffffffffu, sum_sq1, 1);
          sum_sq1 += __shfl_xor_sync(0xffffffffu, sum_sq1, 2);

          const float inv_v = 1.0f / static_cast<float>(V);
          const float rstd0 = rsqrtf(sum_sq0 * inv_v + norm_eps);
          const float rstd1 = rsqrtf(sum_sq1 * inv_v + norm_eps);

          if (fwd_flag(flags, kFwdFlagStoreRstd) && t4 == 0) {
            if (r0 < L) {
              rstd_out[(bos + t0 + r0) * HV + i_hv] = rstd0;
            }
            if (r1 < L) {
              rstd_out[(bos + t0 + r1) * HV + i_hv] = rstd1;
            }
          }

          if (fwd_flag(flags, kFwdFlagStoreBf16Y) || FP8_OUT) {
            bar_sync_128<2>();
            if constexpr (FP8_OUT) {
              uint8_t* const s_fp8_col = smem_raw + kOffSG0;
              uint8_t* const s_fp8_row = smem_raw + kOffSGw;
              const float fp8_scale_val = *fp8_scale;
              const bool v0_ok = (r0 < L);
              const bool v1_ok = (r1 < L);
              const bool has_fp8_col_f = fwd_flag(flags, kFwdFlagHasFp8Col);
              const bool store_bf16_y_f = fwd_flag(flags, kFwdFlagStoreBf16Y);
              __nv_bfloat16* const bf16_y_base = store_bf16_y_f
                  ? (bf16_y_out + ((bos + t0) * HV + i_hv) * V)
                  : nullptr;
#pragma unroll
              for (int n_loc = 0; n_loc < 8; ++n_loc) {
                const int n = n_loc;
                const int cv = n * 8 + c_off;
                const int col = n_loc * 8 + c_off;
                const __nv_bfloat16* const src_op = s_o_pre;
                const float nw0 = s_nw[cv + 0];
                const float nw1 = s_nw[cv + 1];
                {
                  const float2 x0_f = bf16x2_u32_to_f32x2(
                      *reinterpret_cast<const uint32_t*>(src_op + swz_bf16_64(r0, col)));
                  const float2 g0_f = bf16x2_u32_to_f32x2(
                      __float_as_uint(state_or_gate[n >> 1][(n & 1) * 2 + 0]));
                  const __nv_bfloat16 y0_b0 = __float2bfloat16(
                      x0_f.x * rstd0 * nw0 * fast_sigmoid(g0_f.x));
                  const __nv_bfloat16 y0_b1 = __float2bfloat16(
                      x0_f.y * rstd0 * nw1 * fast_sigmoid(g0_f.y));
                  const float2 y0_f = make_float2(__bfloat162float(y0_b0), __bfloat162float(y0_b1));
                  if (store_bf16_y_f && cv < V && v0_ok) {
                    *reinterpret_cast<uint32_t*>(
                        bf16_y_base + static_cast<int64_t>(r0) * hvv_stride + cv) =
                        pack_bf16x2(y0_b0, y0_b1);
                  }
                  if (cv < V && v0_ok) {
                    local_amax = fmaxf(local_amax, fmaxf(fabsf(y0_f.x), fabsf(y0_f.y)));
                  }
                  const uint16_t uq0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                      make_float2(y0_f.x * fp8_scale_val, y0_f.y * fp8_scale_val),
                      __NV_SATFINITE,
                      __NV_E4M3));
                  *reinterpret_cast<uint16_t*>(s_fp8_row + swz_fp8_row_idx(r0, cv)) = uq0;
                  if (has_fp8_col_f) {
                    s_fp8_col[swz_fp8_col_idx(cv + 0, r0)] = static_cast<uint8_t>(uq0 & 0xffu);
                    s_fp8_col[swz_fp8_col_idx(cv + 1, r0)] = static_cast<uint8_t>(uq0 >> 8);
                  }
                }
                {
                  const float2 x1_f = bf16x2_u32_to_f32x2(
                      *reinterpret_cast<const uint32_t*>(src_op + swz_bf16_64(r1, col)));
                  const float2 g1_f = bf16x2_u32_to_f32x2(
                      __float_as_uint(state_or_gate[n >> 1][(n & 1) * 2 + 1]));
                  const __nv_bfloat16 y1_b0 = __float2bfloat16(
                      x1_f.x * rstd1 * nw0 * fast_sigmoid(g1_f.x));
                  const __nv_bfloat16 y1_b1 = __float2bfloat16(
                      x1_f.y * rstd1 * nw1 * fast_sigmoid(g1_f.y));
                  const float2 y1_f = make_float2(__bfloat162float(y1_b0), __bfloat162float(y1_b1));
                  if (store_bf16_y_f && cv < V && v1_ok) {
                    *reinterpret_cast<uint32_t*>(
                        bf16_y_base + static_cast<int64_t>(r1) * hvv_stride + cv) =
                        pack_bf16x2(y1_b0, y1_b1);
                  }
                  if (cv < V && v1_ok) {
                    local_amax = fmaxf(local_amax, fmaxf(fabsf(y1_f.x), fabsf(y1_f.y)));
                  }
                  const uint16_t uq1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                      make_float2(y1_f.x * fp8_scale_val, y1_f.y * fp8_scale_val),
                      __NV_SATFINITE,
                      __NV_E4M3));
                  *reinterpret_cast<uint16_t*>(s_fp8_row + swz_fp8_row_idx(r1, cv)) = uq1;
                  if (has_fp8_col_f) {
                    s_fp8_col[swz_fp8_col_idx(cv + 0, r1)] = static_cast<uint8_t>(uq1 & 0xffu);
                    s_fp8_col[swz_fp8_col_idx(cv + 1, r1)] = static_cast<uint8_t>(uq1 >> 8);
                  }
                }
              }
              if constexpr (V_GT_64) {
                bar_sync_128<2>();
#pragma unroll
                for (int n_loc = 0; n_loc < 8; ++n_loc) {
                  const int n = 8 + n_loc;
                  const int cv = n * 8 + c_off;
                  const int col = n_loc * 8 + c_off;
                  const __nv_bfloat16* const src_op = s_o_pre + 4096;
                  const float nw0 = s_nw[cv + 0];
                  const float nw1 = s_nw[cv + 1];
                  {
                    const float2 x0_f = bf16x2_u32_to_f32x2(
                        *reinterpret_cast<const uint32_t*>(src_op + swz_bf16_64(r0, col)));
                    const float2 g0_f = bf16x2_u32_to_f32x2(
                        __float_as_uint(state_or_gate[n >> 1][(n & 1) * 2 + 0]));
                    const __nv_bfloat16 y0_b0 = __float2bfloat16(
                        x0_f.x * rstd0 * nw0 * fast_sigmoid(g0_f.x));
                    const __nv_bfloat16 y0_b1 = __float2bfloat16(
                        x0_f.y * rstd0 * nw1 * fast_sigmoid(g0_f.y));
                    const float2 y0_f = make_float2(__bfloat162float(y0_b0), __bfloat162float(y0_b1));
                    if (store_bf16_y_f && cv < V && v0_ok) {
                      *reinterpret_cast<uint32_t*>(
                          bf16_y_base + static_cast<int64_t>(r0) * hvv_stride + cv) =
                          pack_bf16x2(y0_b0, y0_b1);
                    }
                    if (cv < V && v0_ok) {
                      local_amax = fmaxf(local_amax, fmaxf(fabsf(y0_f.x), fabsf(y0_f.y)));
                    }
                    const uint16_t uq0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                        make_float2(y0_f.x * fp8_scale_val, y0_f.y * fp8_scale_val),
                        __NV_SATFINITE,
                        __NV_E4M3));
                    *reinterpret_cast<uint16_t*>(s_fp8_row + swz_fp8_row_idx(r0, cv)) = uq0;
                    if (has_fp8_col_f) {
                      s_fp8_col[swz_fp8_col_idx(cv + 0, r0)] = static_cast<uint8_t>(uq0 & 0xffu);
                      s_fp8_col[swz_fp8_col_idx(cv + 1, r0)] = static_cast<uint8_t>(uq0 >> 8);
                    }
                  }
                  {
                    const float2 x1_f = bf16x2_u32_to_f32x2(
                        *reinterpret_cast<const uint32_t*>(src_op + swz_bf16_64(r1, col)));
                    const float2 g1_f = bf16x2_u32_to_f32x2(
                        __float_as_uint(state_or_gate[n >> 1][(n & 1) * 2 + 1]));
                    const __nv_bfloat16 y1_b0 = __float2bfloat16(
                        x1_f.x * rstd1 * nw0 * fast_sigmoid(g1_f.x));
                    const __nv_bfloat16 y1_b1 = __float2bfloat16(
                        x1_f.y * rstd1 * nw1 * fast_sigmoid(g1_f.y));
                    const float2 y1_f = make_float2(__bfloat162float(y1_b0), __bfloat162float(y1_b1));
                    if (store_bf16_y_f && cv < V && v1_ok) {
                      *reinterpret_cast<uint32_t*>(
                          bf16_y_base + static_cast<int64_t>(r1) * hvv_stride + cv) =
                          pack_bf16x2(y1_b0, y1_b1);
                    }
                    if (cv < V && v1_ok) {
                      local_amax = fmaxf(local_amax, fmaxf(fabsf(y1_f.x), fabsf(y1_f.y)));
                    }
                    const uint16_t uq1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                        make_float2(y1_f.x * fp8_scale_val, y1_f.y * fp8_scale_val),
                        __NV_SATFINITE,
                        __NV_E4M3));
                    *reinterpret_cast<uint16_t*>(s_fp8_row + swz_fp8_row_idx(r1, cv)) = uq1;
                    if (has_fp8_col_f) {
                      s_fp8_col[swz_fp8_col_idx(cv + 0, r1)] = static_cast<uint8_t>(uq1 & 0xffu);
                      s_fp8_col[swz_fp8_col_idx(cv + 1, r1)] = static_cast<uint8_t>(uq1 >> 8);
                    }
                  }
                }
              }

              bar_sync_128<2>();

              // Coalesced rowwise E4M3 stores: fp8_out_row [M, HV * V]
              uint8_t* const fp8_row_base =
                  fp8_out_row + (bos + t0) * hvv_stride + static_cast<int64_t>(i_hv) * V;
              if ((V & 15) == 0) {
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                  const int idx = p * 128 + local_tid;
                  const int r = idx >> 3;
                  const int col = (idx & 7) << 4;
                  if (r < L && col < V) {
                    const uint4 val = *reinterpret_cast<const uint4*>(
                        s_fp8_row + swz_fp8_row_idx(r, col));
                    *reinterpret_cast<uint4*>(
                        fp8_row_base + static_cast<int64_t>(r) * hvv_stride + col) = val;
                  }
                }
              } else {
#pragma unroll 1
                for (int p = 0; p < 8; ++p) {
                  const int idx = p * 128 + local_tid;
                  const int r = idx >> 4;
                  const int col = (idx & 15) << 3;
                  if (r < L && col < V) {
                    const uint2 val = *reinterpret_cast<const uint2*>(
                        s_fp8_row + swz_fp8_row_idx(r, col));
                    *reinterpret_cast<uint2*>(
                        fp8_row_base + static_cast<int64_t>(r) * hvv_stride + col) = val;
                  }
                }
              }

              // Coalesced colwise E4M3 stores: fp8_out_col [HV * V, M]
              if (fwd_flag(flags, kFwdFlagHasFp8Col)) {
                const int64_t M_total = static_cast<int64_t>(B) * T;
                const int t_grp = lane & 15;
                const int v_pair = lane >> 4;
                const int t_loc = t_grp * 4;
                const int64_t m_col = bos + t0 + t_loc;
                if (t_loc < L) {
                  constexpr int kColPasses = V_GT_64 ? 16 : 8;
#pragma unroll 1
                  for (int it = 0; it < kColPasses; ++it) {
                    const int v_loc = (it * 4 + w_local) * 2 + v_pair;
                    if (v_loc < V) {
                      const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                          s_fp8_col + swz_fp8_col_idx(v_loc, t_loc));
                      uint8_t* const dst_col =
                          fp8_out_col + static_cast<int64_t>(i_hv * V + v_loc) * M_total + m_col;
                      if ((t_loc + 4 <= L) &&
                          ((reinterpret_cast<uintptr_t>(dst_col) & 3u) == 0u)) {
                        *reinterpret_cast<uint32_t*>(dst_col) = packed;
                      } else {
                        const int rem = min(4, L - t_loc);
                        if (rem >= 1) dst_col[0] = static_cast<uint8_t>(packed & 0xffu);
                        if (rem >= 2) dst_col[1] = static_cast<uint8_t>((packed >> 8) & 0xffu);
                        if (rem >= 3) dst_col[2] = static_cast<uint8_t>((packed >> 16) & 0xffu);
                        if (rem >= 4) dst_col[3] = static_cast<uint8_t>((packed >> 24) & 0xffu);
                      }
                    }
                  }
                }
              }
            } else {
              if (fwd_flag(flags, kFwdFlagStoreBf16Y)) {
                __nv_bfloat16* const bf16_y_base =
                    bf16_y_out + ((bos + t0) * HV + i_hv) * V;
                // Stage y_norm BF16 per V-half through idle s_gw (8,192 B), keeping s_o_pre intact
                // and eliminating x0_u/x1_u register arrays (-32 regs/thread).
#pragma unroll
                for (int vh = 0; vh < kVHCount; ++vh) {
                  const __nv_bfloat16* const src_op = s_o_pre + vh * 4096;
#pragma unroll
                  for (int n_loc = 0; n_loc < 8; ++n_loc) {
                    const int n = vh * 8 + n_loc;
                    const int cv = n * 8 + c_off;
                    const int col = n_loc * 8 + c_off;
                    const float2 x0_f = bf16x2_u32_to_f32x2(
                        *reinterpret_cast<const uint32_t*>(src_op + swz_bf16_64(r0, col)));
                    const float2 x1_f = bf16x2_u32_to_f32x2(
                        *reinterpret_cast<const uint32_t*>(src_op + swz_bf16_64(r1, col)));
                    const float nw0 = s_nw[cv + 0];
                    const float nw1 = s_nw[cv + 1];
                    const float2 g0_f = bf16x2_u32_to_f32x2(
                        __float_as_uint(state_or_gate[n >> 1][(n & 1) * 2 + 0]));
                    const float2 g1_f = bf16x2_u32_to_f32x2(
                        __float_as_uint(state_or_gate[n >> 1][(n & 1) * 2 + 1]));
                    const float s0_0 = fast_sigmoid(g0_f.x);
                    const float s0_1 = fast_sigmoid(g0_f.y);
                    const float s1_0 = fast_sigmoid(g1_f.x);
                    const float s1_1 = fast_sigmoid(g1_f.y);
                    const uint32_t y0_u = f32x2_to_bf16x2_u32(
                        x0_f.x * rstd0 * nw0 * s0_0,
                        x0_f.y * rstd0 * nw1 * s0_1);
                    const uint32_t y1_u = f32x2_to_bf16x2_u32(
                        x1_f.x * rstd1 * nw0 * s1_0,
                        x1_f.y * rstd1 * nw1 * s1_1);
                    *reinterpret_cast<uint32_t*>(s_gw + swz_bf16_64(r0, col)) = y0_u;
                    *reinterpret_cast<uint32_t*>(s_gw + swz_bf16_64(r1, col)) = y1_u;
                  }
                  bar_sync_128<2>();
                  const int v_cols = (vh == 0) ? min(64, V) : max(0, V - 64);
                  store_swz_64x64_to_gmem_128t(
                      bf16_y_base + vh * 64, s_gw, hvv_stride, L, v_cols, local_tid);
                  bar_sync_128<2>();
                }
              }
            }
          }
        }
      }
    }

    __syncthreads();  // Barrier 2: Warps 0..3 next-chunk prefetches landed; Warps 4..7 done reading s_o_pre & writing epilogue.
  }

  // Epilogue: optional final state ht [B, HV, K, V] (written by last partition i_p == P - 1)
  if (is_core) {
    if (fwd_flag(flags, kFwdFlagStoreHt) && (!fwd_flag(flags, kFwdFlagUseCP) || (i_p == P - 1))) {
      const int64_t ht_off = static_cast<int64_t>(i_bh) * state_kv_stride;
      if (fwd_flag(flags, kFwdFlagHtFp32)) {
        float* const ht_f = static_cast<float*>(ht_out) + ht_off;
#pragma unroll
        for (int n = 0; n < kNV; ++n) {
          const int cv = n * 8 + c_off;
          if (cv < V) {
            if (r0 < K) {
              *reinterpret_cast<float2*>(ht_f + static_cast<int64_t>(r0) * V + cv) =
                  make_float2(state_or_gate[n][0], state_or_gate[n][1]);
            }
            if (r1 < K) {
              *reinterpret_cast<float2*>(ht_f + static_cast<int64_t>(r1) * V + cv) =
                  make_float2(state_or_gate[n][2], state_or_gate[n][3]);
            }
          }
        }
      } else {
        __nv_bfloat16* const ht_b = static_cast<__nv_bfloat16*>(ht_out) + ht_off;
#pragma unroll
        for (int n = 0; n < kNV; ++n) {
          const int cv = n * 8 + c_off;
          if (cv < V) {
            if (r0 < K) {
              *reinterpret_cast<uint32_t*>(ht_b + static_cast<int64_t>(r0) * V + cv) =
                  f32x2_to_bf16x2_u32(state_or_gate[n][0], state_or_gate[n][1]);
            }
            if (r1 < K) {
              *reinterpret_cast<uint32_t*>(ht_b + static_cast<int64_t>(r1) * V + cv) =
                  f32x2_to_bf16x2_u32(state_or_gate[n][2], state_or_gate[n][3]);
            }
          }
        }
      }
    }
  } else if constexpr (FP8_OUT) {
    if (fwd_flag(flags, kFwdFlagStoreBf16Y) || FP8_OUT) {
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, delta));
      }
      if (lane == 0) {
        s_amax[w_local] = local_amax;
      }
      bar_sync_128<2>();
      if (w_local == 0 && lane == 0) {
        const float cta_max = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
        atomic_max_nonneg_f32(fp8_amax, cta_max);
      }
    }
  }
}

template <bool V_GT_64, bool FP8_OUT>
void dispatch_fwd_h_o_rmsnorm(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const __nv_bfloat16* u,
    const void* gk,
    const __nv_bfloat16* A,
    const void* h0,
    const float* h_init_cp,
    const int16_t* fwd_win_len,
    const uint8_t* head_has_weak_fwd,
    const void* norm_weight,
    float norm_eps,
    const __nv_bfloat16* out_gate_full,
    int64_t sog_b,
    int64_t sog_t,
    int64_t sog_h,
    const __nv_bfloat16* g0,
    int64_t sg0_m,
    const __nv_bfloat16* gw,
    int64_t sgw_row,
    const void* gb,
    __nv_bfloat16* h_out,
    __nv_bfloat16* v_new_out,
    void* ht_out,
    __nv_bfloat16* o_pre_out,
    float* rstd_out,
    __nv_bfloat16* bf16_y_out,
    uint8_t* fp8_out_row,
    uint8_t* fp8_out_col,
    const float* fp8_scale,
    float* fp8_amax,
    int B,
    int T,
    int NT,
    int P,
    int H,
    int HV,
    int K,
    int V,
    int R,
    float scale,
    uint32_t flags,
    cudaStream_t stream) {
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  static std::atomic<uint32_t> attr_set_mask{0u};
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit == 0u || (attr_set_mask.load(std::memory_order_relaxed) & bit) == 0u) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        gdn2_fwd_h_o_rmsnorm_kernel<V_GT_64, FP8_OUT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes)));
    if (bit != 0u) {
      attr_set_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }

  const dim3 grid(P, B * HV, 1);
  const dim3 block(kFwdThreads, 1, 1);
  gdn2_fwd_h_o_rmsnorm_kernel<V_GT_64, FP8_OUT><<<grid, block, kSmemBytes, stream>>>(
      q,
      k,
      w,
      u,
      gk,
      A,
      h0,
      h_init_cp,
      fwd_win_len,
      head_has_weak_fwd,
      norm_weight,
      norm_eps,
      out_gate_full,
      sog_b,
      sog_t,
      sog_h,
      g0,
      sg0_m,
      gw,
      sgw_row,
      gb,
      h_out,
      v_new_out,
      ht_out,
      o_pre_out,
      rstd_out,
      bf16_y_out,
      fp8_out_row,
      fp8_out_col,
      fp8_scale,
      fp8_amax,
      B,
      T,
      NT,
      P,
      H,
      HV,
      K,
      V,
      R,
      scale,
      flags);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void launch_fwd_h_o_rmsnorm(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const __nv_bfloat16* u,
    const void* gk,
    bool gk_is_fp32,
    bool gk_is_last_only,
    const __nv_bfloat16* A,
    const void* h0,
    bool h0_is_fp32,
    const float* h_init_cp,
    const int16_t* fwd_win_len,
    const uint8_t* head_has_weak_fwd,
    const void* norm_weight,
    bool norm_weight_is_fp32,
    float norm_eps,
    const __nv_bfloat16* out_gate_full,
    int64_t sog_b,
    int64_t sog_t,
    int64_t sog_h,
    const __nv_bfloat16* g0,
    int64_t sg0_m,
    const __nv_bfloat16* gw,
    int64_t sgw_row,
    const void* gb,
    bool gb_is_fp32,
    __nv_bfloat16* h_out,
    __nv_bfloat16* v_new_out,
    void* ht_out,
    bool ht_is_fp32,
    __nv_bfloat16* o_pre_out,
    float* rstd_out,
    __nv_bfloat16* bf16_y_out,
    uint8_t* fp8_out_row,
    uint8_t* fp8_out_col,
    const float* fp8_scale,
    float* fp8_amax,
    int B,
    int T,
    int NT,
    int P,
    int H,
    int HV,
    int K,
    int V,
    int R,
    float scale,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0) {
    return;
  }
  TORCH_CHECK(NT == (T + kFwdBT - 1) / kFwdBT, "NT must equal ceil(T / 64)");
  TORCH_CHECK(P >= 1 && P <= NT, "P must be in [1, NT]");
  TORCH_CHECK(H > 0 && HV >= H && (HV % H) == 0, "HV must be a positive multiple of H");
  TORCH_CHECK(K > 0 && K <= 64 && (K % 8) == 0, "K must be in (0, 64] and divisible by 8");
  TORCH_CHECK(V > 0 && V <= 128 && (V % 8) == 0, "V must be in (0, 128] and divisible by 8");

  const bool use_cp = (P >= 2);
  if (use_cp) {
    TORCH_CHECK(
        h_init_cp != nullptr && fwd_win_len != nullptr && head_has_weak_fwd != nullptr,
        "CP mode (P >= 2) requires h_init_cp, fwd_win_len, and head_has_weak_fwd");
  }

  const bool store_bf16_y = (bf16_y_out != nullptr);
  const bool fp8_out = (fp8_out_row != nullptr);
  const bool store_y = store_bf16_y || fp8_out;
  const bool lowrank_gate = (gw != nullptr);

  if (store_y) {
    TORCH_CHECK(norm_weight != nullptr, "store_y requires norm_weight");
    if (lowrank_gate) {
      TORCH_CHECK(g0 != nullptr && R > 0 && (R % 16) == 0, "lowrank_gate requires g0 and R % 16 == 0");
      TORCH_CHECK(sg0_m >= R && sgw_row >= R, "g0/gw strides must be >= R");
    } else {
      TORCH_CHECK(out_gate_full != nullptr, "store_y without gw requires out_gate_full");
    }
    if (fp8_out) {
      TORCH_CHECK(fp8_scale != nullptr && fp8_amax != nullptr, "fp8_out requires fp8_scale and fp8_amax");
    }
  } else if (rstd_out != nullptr) {
    TORCH_CHECK(norm_weight != nullptr || norm_eps > 0.0f, "valid norm_eps required");
  }

  const bool g0_align16 = (g0 != nullptr) &&
      ((reinterpret_cast<uintptr_t>(g0) & 15u) == 0u) && ((sg0_m & 7) == 0);
  const bool gw_align16 = (gw != nullptr) &&
      ((reinterpret_cast<uintptr_t>(gw) & 15u) == 0u) && ((sgw_row & 7) == 0);
  const bool og_align16 = (out_gate_full != nullptr) &&
      ((reinterpret_cast<uintptr_t>(out_gate_full) & 15u) == 0u) &&
      ((sog_b & 7) == 0) && ((sog_t & 7) == 0) && ((sog_h & 7) == 0);

  const uint32_t flags =
      (use_cp ? kFwdFlagUseCP : 0u) |
      ((!use_cp && h0 != nullptr) ? kFwdFlagUseInitState : 0u) |
      (h0_is_fp32 ? kFwdFlagH0Fp32 : 0u) |
      (gk_is_last_only ? kFwdFlagGkLastOnly : 0u) |
      (gk_is_fp32 ? kFwdFlagGkFp32 : 0u) |
      (norm_weight_is_fp32 ? kFwdFlagNwFp32 : 0u) |
      (gb_is_fp32 ? kFwdFlagGbFp32 : 0u) |
      ((gb != nullptr) ? kFwdFlagHasGb : 0u) |
      (lowrank_gate ? kFwdFlagLowrankGate : 0u) |
      ((h_out != nullptr) ? kFwdFlagSaveH : 0u) |
      ((v_new_out != nullptr) ? kFwdFlagSaveVNew : 0u) |
      ((ht_out != nullptr) ? kFwdFlagStoreHt : 0u) |
      (ht_is_fp32 ? kFwdFlagHtFp32 : 0u) |
      ((o_pre_out != nullptr) ? kFwdFlagSaveOPre : 0u) |
      ((rstd_out != nullptr) ? kFwdFlagStoreRstd : 0u) |
      (store_bf16_y ? kFwdFlagStoreBf16Y : 0u) |
      ((fp8_out && fp8_out_col != nullptr) ? kFwdFlagHasFp8Col : 0u) |
      (g0_align16 ? kFwdFlagG0Align16 : 0u) |
      (gw_align16 ? kFwdFlagGwAlign16 : 0u) |
      (og_align16 ? kFwdFlagOgAlign16 : 0u);

  const bool v_gt_64 = (V > 64);
  if (v_gt_64) {
    if (fp8_out) {
      dispatch_fwd_h_o_rmsnorm<true, true>(
          q, k, w, u, gk, A, h0, h_init_cp, fwd_win_len, head_has_weak_fwd,
          norm_weight, norm_eps, out_gate_full, sog_b, sog_t, sog_h,
          g0, sg0_m, gw, sgw_row, gb, h_out, v_new_out, ht_out, o_pre_out,
          rstd_out, bf16_y_out, fp8_out_row, fp8_out_col, fp8_scale, fp8_amax,
          B, T, NT, P, H, HV, K, V, R, scale, flags, stream);
    } else {
      dispatch_fwd_h_o_rmsnorm<true, false>(
          q, k, w, u, gk, A, h0, h_init_cp, fwd_win_len, head_has_weak_fwd,
          norm_weight, norm_eps, out_gate_full, sog_b, sog_t, sog_h,
          g0, sg0_m, gw, sgw_row, gb, h_out, v_new_out, ht_out, o_pre_out,
          rstd_out, bf16_y_out, fp8_out_row, fp8_out_col, fp8_scale, fp8_amax,
          B, T, NT, P, H, HV, K, V, R, scale, flags, stream);
    }
  } else {
    if (fp8_out) {
      dispatch_fwd_h_o_rmsnorm<false, true>(
          q, k, w, u, gk, A, h0, h_init_cp, fwd_win_len, head_has_weak_fwd,
          norm_weight, norm_eps, out_gate_full, sog_b, sog_t, sog_h,
          g0, sg0_m, gw, sgw_row, gb, h_out, v_new_out, ht_out, o_pre_out,
          rstd_out, bf16_y_out, fp8_out_row, fp8_out_col, fp8_scale, fp8_amax,
          B, T, NT, P, H, HV, K, V, R, scale, flags, stream);
    } else {
      dispatch_fwd_h_o_rmsnorm<false, false>(
          q, k, w, u, gk, A, h0, h_init_cp, fwd_win_len, head_has_weak_fwd,
          norm_weight, norm_eps, out_gate_full, sog_b, sog_t, sog_h,
          g0, sg0_m, gw, sgw_row, gb, h_out, v_new_out, ht_out, o_pre_out,
          rstd_out, bf16_y_out, fp8_out_row, fp8_out_col, fp8_scale, fp8_amax,
          B, T, NT, P, H, HV, K, V, R, scale, flags, stream);
    }
  }
}

}  // namespace gdn2_cuda
