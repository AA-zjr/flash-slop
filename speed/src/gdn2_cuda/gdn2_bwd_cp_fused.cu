#include "gdn2_cuda_common.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

#include <atomic>
#include <cstdint>

namespace gdn2_cuda {

namespace {

constexpr int kCpBwdBT = 64;
constexpr int kCpBwdBV = 32;
constexpr int kCpBwdThreads = 256;  // 8 warps: 2x4 warp grid (wm in 0..1, wn in 0..3)
constexpr int kCpBwdStashDAkk0Slots = 6;
constexpr int kCpBwdStashDk0Slots = 2;
constexpr float kCpBwdRcpLn2 = 1.442695040888963403296f;

constexpr uint32_t kCpBwdFlagGkLastOnly    = 1u << 0;
constexpr uint32_t kCpBwdFlagGkFp32        = 1u << 1;
constexpr uint32_t kCpBwdFlagGkHasHv       = 1u << 2;
constexpr uint32_t kCpBwdFlagAqkHasHv      = 1u << 3;
constexpr uint32_t kCpBwdFlagAkkHasHv      = 1u << 4;
constexpr uint32_t kCpBwdFlagALogFp32      = 1u << 5;
constexpr uint32_t kCpBwdFlagBiasFp32      = 1u << 6;
constexpr uint32_t kCpBwdFlagHasBias       = 1u << 7;
constexpr uint32_t kCpBwdFlagLowerBound    = 1u << 8;
constexpr uint32_t kCpBwdFlagFuseBSig      = 1u << 9;
constexpr uint32_t kCpBwdFlagFuseWSig      = 1u << 10;
constexpr uint32_t kCpBwdFlagHasDhInit     = 1u << 11;
constexpr uint32_t kCpBwdFlagDhInitFp32    = 1u << 12;
constexpr uint32_t kCpBwdFlagHasWinLen     = 1u << 13;
constexpr uint32_t kCpBwdFlagHasDh0        = 1u << 14;
constexpr uint32_t kCpBwdFlagBAligned16    = 1u << 15;
constexpr uint32_t kCpBwdFlagWAligned16    = 1u << 16;

__device__ __forceinline__ int cp_partition_start(int p, int NT, int P) {
  return (p * NT) / P;
}

__device__ __forceinline__ int cp_partition_end(int p, int NT, int P) {
  return ((p + 1) * NT) / P;
}

__device__ __forceinline__ float load_scalar_f32(const void* ptr, int64_t idx, bool is_fp32) {
  if (is_fp32) {
    return static_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

template <int K_DIM>
__device__ __forceinline__ int swz_g_idx(int row, int col) {
  if constexpr (K_DIM == 64) {
    return ((row >> 5) << 11) + swz_f32_32x64(row & 31, col);
  } else {
    return ((row >> 5) << 10) + swz_f32_32x32(row & 31, col);
  }
}

template <int K_DIM>
__device__ __forceinline__ int swz_k_idx(int row, int col) {
  if constexpr (K_DIM == 64) {
    return swz_bf16_64(row, col);
  } else {
    return swz_bf16_32(row, col);
  }
}

// Coalesced 128-bit cp.async load of a [64, COLS] BF16 tile (COLS in {64, 32}).
template <int COLS>
__device__ __forceinline__ void load_bf16_64xC_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int tid) {
  constexpr int kChunksPerRow = COLS / 8;          // 8 for 64, 4 for 32
  constexpr int kTotalChunks = 64 * kChunksPerRow; // 512 or 256
  constexpr int kPasses = kTotalChunks / kCpBwdThreads;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int idx = p * kCpBwdThreads + tid;
    const int r = idx / kChunksPerRow;
    const int c = (idx % kChunksPerRow) * 8;
    const int s_off = (COLS == 64) ? swz_bf16_64(r, c) : swz_bf16_32(r, c);
    const bool pred = (r < valid_rows);
    const void* src_ptr = pred
        ? static_cast<const void*>(g_src + static_cast<int64_t>(r) * row_stride + c)
        : static_cast<const void*>(g_src);
    cp_async_cg_16_pred(s_dst + s_off, src_ptr, pred);
  }
}

// Coalesced 128-bit cp.async load of a [64, NV*32] BF16 tile into [NV][64][32] swz_bf16_32.
template <int NV>
__device__ __forceinline__ void load_bf16_64xV_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int tid) {
  constexpr int kChunksPerRow = NV * 4;            // 4 * 8 = 32 per V-tile
  constexpr int kTotalChunks = 64 * kChunksPerRow; // up to 1024 (4 passes of 256)
  constexpr int kPasses = kTotalChunks / kCpBwdThreads;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int idx = p * kCpBwdThreads + tid;
    const int r = idx / kChunksPerRow;
    const int c = (idx % kChunksPerRow) * 8;
    const int i_v = c >> 5;
    const int c_loc = c & 31;
    const bool pred = (r < valid_rows);
    const void* src_ptr = pred
        ? static_cast<const void*>(g_src + static_cast<int64_t>(r) * row_stride + c)
        : static_cast<const void*>(g_src);
    cp_async_cg_16_pred(
        s_dst + i_v * (64 * kCpBwdBV) + swz_bf16_32(r, c_loc),
        src_ptr,
        pred);
  }
}

// Coalesced 128-bit cp.async load of a [32, K_DIM] BF16 tile into swz_k_idx<K_DIM>.
template <int K_DIM>
__device__ __forceinline__ void load_bf16_32xK_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int tid) {
  constexpr int kChunksPerRow = K_DIM / 8;
  constexpr int kTotalChunks = 32 * kChunksPerRow;
  if (tid < kTotalChunks) {
    const int r = tid / kChunksPerRow;
    const int c = (tid % kChunksPerRow) * 8;
    const bool pred = (r < valid_rows);
    const void* src_ptr = pred
        ? static_cast<const void*>(g_src + static_cast<int64_t>(r) * row_stride + c)
        : static_cast<const void*>(g_src);
    cp_async_cg_16_pred(s_dst + swz_k_idx<K_DIM>(r, c), src_ptr, pred);
  }
}

// Coalesced 128-bit cp.async load of a [K_DIM, 32] BF16 state tile into swz_bf16_32.
template <int K_DIM>
__device__ __forceinline__ void load_bf16_Kx32_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int tid) {
  constexpr int kTotalChunks = K_DIM * 4;
  if (tid < kTotalChunks) {
    const int r = tid >> 2;
    const int c = (tid & 3) << 3;
    cp_async_cg_16_pred(
        s_dst + swz_bf16_32(r, c),
        g_src + static_cast<int64_t>(r) * row_stride + c,
        true);
  }
}

// Strided fallback load of a [64, 32] BF16 tile when gmem is not 16B aligned.
__device__ __forceinline__ void load_bf16_64x32_unaligned(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int tid) {
  // 256 threads load 256 chunks of 8 bf16 = 64 rows * 32 cols.
  const int r = tid >> 2;
  const int c = (tid & 3) << 3;
  const int s_off = swz_bf16_32(r, c);
  if (r < valid_rows) {
    const __nv_bfloat16* row_ptr = g_src + static_cast<int64_t>(r) * row_stride + c;
    const uint32_t p0 = pack_bf16x2(row_ptr[0], row_ptr[1]);
    const uint32_t p1 = pack_bf16x2(row_ptr[2], row_ptr[3]);
    const uint32_t p2 = pack_bf16x2(row_ptr[4], row_ptr[5]);
    const uint32_t p3 = pack_bf16x2(row_ptr[6], row_ptr[7]);
    *reinterpret_cast<uint4*>(s_dst + s_off) = make_uint4(p0, p1, p2, p3);
  } else {
    *reinterpret_cast<uint4*>(s_dst + s_off) = make_uint4(0u, 0u, 0u, 0u);
  }
}

// ============================================================================
// Warp-level Swizzled MMA Helpers (m16n8k16.row.col.f32.bf16.bf16.f32)
// ============================================================================

template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void warp_mma_nn(
    float acc[WN][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int a_row_base,
    int b_col_base,
    int lane) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

#pragma unroll
  for (int kk = 0; kk < K_RED; kk += 16) {
    uint32_t a[4];
    const int a_idx =
        (A_COLS == 64) ? swz_bf16_64(a_r, kk + a_c_off) : swz_bf16_32(a_r, kk + a_c_off);
    ldmatrix_x4(a, smem_u32addr(s_A + a_idx));

    if constexpr (WN == 1) {
      uint32_t b[2];
      const int b_idx =
          (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, b_col_base) : swz_bf16_32(kk + b_r_off, b_col_base);
      ldmatrix_x2_trans(b, smem_u32addr(s_B + b_idx));
      mma_m16n8k16_bf16(acc[0], a, b, acc[0]);
    } else {
#pragma unroll
      for (int n2 = 0; n2 < WN; n2 += 2) {
        uint32_t b[4];
        const int bc = b_col_base + n2 * 8 + b_c_off;
        const int b_idx =
            (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, bc) : swz_bf16_32(kk + b_r_off, bc);
        ldmatrix_x4_trans(b, smem_u32addr(s_B + b_idx));
        mma_m16n8k16_bf16(acc[n2 + 0], a, &b[0], acc[n2 + 0]);
        mma_m16n8k16_bf16(acc[n2 + 1], a, &b[2], acc[n2 + 1]);
      }
    }
  }
}

template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void warp_mma_nt(
    float acc[WN][4],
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
    const int a_idx =
        (A_COLS == 64) ? swz_bf16_64(a_r, kk + a_c_off) : swz_bf16_32(a_r, kk + a_c_off);
    ldmatrix_x4(a, smem_u32addr(s_A + a_idx));

    if constexpr (WN == 1) {
      uint32_t b[2];
      const int br = b_row_base + (lane & 7);
      const int bk = kk + (lane & 8);
      const int b_idx = (B_COLS == 64) ? swz_bf16_64(br, bk) : swz_bf16_32(br, bk);
      ldmatrix_x2(b, smem_u32addr(s_B + b_idx));
      mma_m16n8k16_bf16(acc[0], a, b, acc[0]);
    } else {
#pragma unroll
      for (int n2 = 0; n2 < WN; n2 += 2) {
        uint32_t b[4];
        const int br = b_row_base + n2 * 8 + b_n_off_x4;
        const int bk = kk + b_k_off_x4;
        const int b_idx = (B_COLS == 64) ? swz_bf16_64(br, bk) : swz_bf16_32(br, bk);
        ldmatrix_x4(b, smem_u32addr(s_B + b_idx));
        mma_m16n8k16_bf16(acc[n2 + 0], a, &b[0], acc[n2 + 0]);
        mma_m16n8k16_bf16(acc[n2 + 1], a, &b[2], acc[n2 + 1]);
      }
    }
  }
}

template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void warp_mma_tn(
    float acc[WN][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B,
    int a_col_base,
    int b_col_base,
    int lane) {
  const int a_k_off = (lane & 7) + ((lane & 16) >> 1);
  const int a_m_off = a_col_base + (lane & 8);
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

#pragma unroll
  for (int kk = 0; kk < K_RED; kk += 16) {
    uint32_t a[4];
    const int a_idx =
        (A_COLS == 64) ? swz_bf16_64(kk + a_k_off, a_m_off) : swz_bf16_32(kk + a_k_off, a_m_off);
    ldmatrix_x4_trans(a, smem_u32addr(s_A_orig + a_idx));

    if constexpr (WN == 1) {
      uint32_t b[2];
      const int b_idx =
          (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, b_col_base) : swz_bf16_32(kk + b_r_off, b_col_base);
      ldmatrix_x2_trans(b, smem_u32addr(s_B + b_idx));
      mma_m16n8k16_bf16(acc[0], a, b, acc[0]);
    } else {
#pragma unroll
      for (int n2 = 0; n2 < WN; n2 += 2) {
        uint32_t b[4];
        const int bc = b_col_base + n2 * 8 + b_c_off;
        const int b_idx =
            (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, bc) : swz_bf16_32(kk + b_r_off, bc);
        ldmatrix_x4_trans(b, smem_u32addr(s_B + b_idx));
        mma_m16n8k16_bf16(acc[n2 + 0], a, &b[0], acc[n2 + 0]);
        mma_m16n8k16_bf16(acc[n2 + 1], a, &b[2], acc[n2 + 1]);
      }
    }
  }
}

// Lower-triangular A (A[r, c] == 0 for r < c): C = A @ B, skipping kk > a_row_base.
template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void warp_mma_nn_tril(
    float acc[WN][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int a_row_base,
    int b_col_base,
    int lane) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

#pragma unroll
  for (int kk = 0; kk < K_RED; kk += 16) {
    if (kk > a_row_base) {
      continue;
    }
    uint32_t a[4];
    const int a_idx =
        (A_COLS == 64) ? swz_bf16_64(a_r, kk + a_c_off) : swz_bf16_32(a_r, kk + a_c_off);
    ldmatrix_x4(a, smem_u32addr(s_A + a_idx));

    if constexpr (WN == 1) {
      uint32_t b[2];
      const int b_idx =
          (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, b_col_base) : swz_bf16_32(kk + b_r_off, b_col_base);
      ldmatrix_x2_trans(b, smem_u32addr(s_B + b_idx));
      mma_m16n8k16_bf16(acc[0], a, b, acc[0]);
    } else {
#pragma unroll
      for (int n2 = 0; n2 < WN; n2 += 2) {
        uint32_t b[4];
        const int bc = b_col_base + n2 * 8 + b_c_off;
        const int b_idx =
            (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, bc) : swz_bf16_32(kk + b_r_off, bc);
        ldmatrix_x4_trans(b, smem_u32addr(s_B + b_idx));
        mma_m16n8k16_bf16(acc[n2 + 0], a, &b[0], acc[n2 + 0]);
        mma_m16n8k16_bf16(acc[n2 + 1], a, &b[2], acc[n2 + 1]);
      }
    }
  }
}

// Lower-triangular A_orig (A_orig[r, c] == 0 for r < c): C = A_orig^T @ B, skipping kk < a_col_base.
template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void warp_mma_tn_tril(
    float acc[WN][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B,
    int a_col_base,
    int b_col_base,
    int lane) {
  const int a_k_off = (lane & 7) + ((lane & 16) >> 1);
  const int a_m_off = a_col_base + (lane & 8);
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

#pragma unroll
  for (int kk = 0; kk < K_RED; kk += 16) {
    if (kk < a_col_base) {
      continue;
    }
    uint32_t a[4];
    const int a_idx =
        (A_COLS == 64) ? swz_bf16_64(kk + a_k_off, a_m_off) : swz_bf16_32(kk + a_k_off, a_m_off);
    ldmatrix_x4_trans(a, smem_u32addr(s_A_orig + a_idx));

    if constexpr (WN == 1) {
      uint32_t b[2];
      const int b_idx =
          (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, b_col_base) : swz_bf16_32(kk + b_r_off, b_col_base);
      ldmatrix_x2_trans(b, smem_u32addr(s_B + b_idx));
      mma_m16n8k16_bf16(acc[0], a, b, acc[0]);
    } else {
#pragma unroll
      for (int n2 = 0; n2 < WN; n2 += 2) {
        uint32_t b[4];
        const int bc = b_col_base + n2 * 8 + b_c_off;
        const int b_idx =
            (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, bc) : swz_bf16_32(kk + b_r_off, bc);
        ldmatrix_x4_trans(b, smem_u32addr(s_B + b_idx));
        mma_m16n8k16_bf16(acc[n2 + 0], a, &b[0], acc[n2 + 0]);
        mma_m16n8k16_bf16(acc[n2 + 1], a, &b[2], acc[n2 + 1]);
      }
    }
  }
}

// Step 1: C[16, WN_V*8] += s_A[16, K_DIM] @ s_B_v[NV][K_DIM][32]
template <int K_DIM, int WN_V>
__device__ __forceinline__ void warp_mma_nn_v(
    float acc[WN_V][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B_v,
    int a_row_base,
    int v_col_base,
    int lane) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_r_off = lane & 15;

#pragma unroll
  for (int kk = 0; kk < K_DIM; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4(a, smem_u32addr(s_A + swz_k_idx<K_DIM>(a_r, kk + a_c_off)));
#pragma unroll
    for (int n = 0; n < WN_V; ++n) {
      const int col = v_col_base + n * 8;
      const int i_v = col >> 5;
      const int c_loc = col & 31;
      uint32_t b[2];
      ldmatrix_x2_trans(
          b, smem_u32addr(s_B_v + i_v * (K_DIM * kCpBwdBV) + swz_bf16_32(kk + b_r_off, c_loc)));
      mma_m16n8k16_bf16(acc[n], a, b, acc[n]);
    }
  }
}

// Step 1: C[16, WN_V*8] += (tril(s_A))^T[16, 64] @ s_do_v[NV][64][32]
template <int WN_V>
__device__ __forceinline__ void warp_mma_tril_at_do_v(
    float acc[WN_V][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_do_v,
    int a_col_base,
    int v_col_base,
    int lane) {
  const int a_k_off = (lane & 7) + ((lane & 16) >> 1);
  const int a_m_off = a_col_base + (lane & 8);
  const int b_r_off = lane & 15;
  const uint32_t m_lo = ((lane >> 2) <= ((lane & 3) * 2)) ? 0x0000ffffu : 0u;
  const uint32_t m_hi = ((lane >> 2) <= ((lane & 3) * 2 + 1)) ? 0xffff0000u : 0u;
  const uint32_t diag_mask03 = m_lo | m_hi;

#pragma unroll
  for (int kk = 0; kk < kCpBwdBT; kk += 16) {
    if (kk < a_col_base) {
      continue;
    }
    uint32_t a[4];
    ldmatrix_x4_trans(a, smem_u32addr(s_A + swz_bf16_64(kk + a_k_off, a_m_off)));
    if (kk == a_col_base) {
      a[0] &= diag_mask03;
      a[1] = 0u;
      a[3] &= diag_mask03;
    }
#pragma unroll
    for (int n = 0; n < WN_V; ++n) {
      const int col = v_col_base + n * 8;
      const int i_v = col >> 5;
      const int c_loc = col & 31;
      uint32_t b[2];
      ldmatrix_x2_trans(
          b, smem_u32addr(s_do_v + i_v * (64 * kCpBwdBV) + swz_bf16_32(kk + b_r_off, c_loc)));
      mma_m16n8k16_bf16(acc[n], a, b, acc[n]);
    }
  }
}

// Step 1: C[16, WN_V*8] += s_A_orig[64, K_DIM]^T @ s_B_v[NV][64][32]
template <int K_DIM, int WN_V>
__device__ __forceinline__ void warp_mma_tn_v(
    float acc[WN_V][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B_v,
    int a_col_base,
    int v_col_base,
    int lane) {
  const int a_k_off = (lane & 7) + ((lane & 16) >> 1);
  const int a_m_off = a_col_base + (lane & 8);
  const int b_r_off = lane & 15;

#pragma unroll
  for (int kk = 0; kk < kCpBwdBT; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4_trans(a, smem_u32addr(s_A_orig + swz_k_idx<K_DIM>(kk + a_k_off, a_m_off)));
#pragma unroll
    for (int n = 0; n < WN_V; ++n) {
      const int col = v_col_base + n * 8;
      const int i_v = col >> 5;
      const int c_loc = col & 31;
      uint32_t b[2];
      ldmatrix_x2_trans(
          b, smem_u32addr(s_B_v + i_v * (64 * kCpBwdBV) + swz_bf16_32(kk + b_r_off, c_loc)));
      mma_m16n8k16_bf16(acc[n], a, b, acc[n]);
    }
  }
}

template <int DST_COLS, int WN>
__device__ __forceinline__ void store_mma_tile_to_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const float acc[WN][4],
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
    const int idx0 = (DST_COLS == 64) ? swz_bf16_64(r0, c) : swz_bf16_32(r0, c);
    const int idx1 = (DST_COLS == 64) ? swz_bf16_64(r1, c) : swz_bf16_32(r1, c);
    const uint32_t p0 = v0 ? f32x2_to_bf16x2_u32(acc[n][0] * scale_f, acc[n][1] * scale_f) : 0u;
    const uint32_t p1 = v1 ? f32x2_to_bf16x2_u32(acc[n][2] * scale_f, acc[n][3] * scale_f) : 0u;
    *reinterpret_cast<uint32_t*>(s_dst + idx0) = p0;
    *reinterpret_cast<uint32_t*>(s_dst + idx1) = p1;
  }
}

template <int DST_ROWS, int WN_V>
__device__ __forceinline__ void store_mma_tile_to_swz_v(
    __nv_bfloat16* __restrict__ s_dst_v,
    const float acc[WN_V][4],
    int row_base,
    int v_col_base,
    int lane,
    bool mask_valid_rows,
    int valid_rows) {
  const int r0 = row_base + (lane >> 2);
  const int r1 = r0 + 8;
  const int c_off = (lane & 3) << 1;
  const bool v0 = !mask_valid_rows || (r0 < valid_rows);
  const bool v1 = !mask_valid_rows || (r1 < valid_rows);
#pragma unroll
  for (int n = 0; n < WN_V; ++n) {
    const int col = v_col_base + n * 8 + c_off;
    const int i_v = col >> 5;
    const int c_loc = col & 31;
    __nv_bfloat16* const tile_ptr = s_dst_v + i_v * (DST_ROWS * kCpBwdBV);
    const uint32_t p0 = v0 ? f32x2_to_bf16x2_u32(acc[n][0], acc[n][1]) : 0u;
    const uint32_t p1 = v1 ? f32x2_to_bf16x2_u32(acc[n][2], acc[n][3]) : 0u;
    *reinterpret_cast<uint32_t*>(tile_ptr + swz_bf16_32(r0, c_loc)) = p0;
    *reinterpret_cast<uint32_t*>(tile_ptr + swz_bf16_32(r1, c_loc)) = p1;
  }
}

template <int K_DIM>
__device__ __forceinline__ void store_swz_32xK_to_gmem(
    __nv_bfloat16* __restrict__ g_dst,
    const __nv_bfloat16* __restrict__ s_src,
    int64_t row_stride,
    int valid_rows,
    int tid) {
  constexpr int kChunksPerRow = K_DIM / 8;
  constexpr int kTotalChunks = 32 * kChunksPerRow;
  if (tid < kTotalChunks) {
    const int r = tid / kChunksPerRow;
    const int c = (tid % kChunksPerRow) * 8;
    if (r < valid_rows) {
      const uint4 val = *reinterpret_cast<const uint4*>(s_src + swz_k_idx<K_DIM>(r, c));
      *reinterpret_cast<uint4*>(g_dst + static_cast<int64_t>(r) * row_stride + c) = val;
    }
  }
}

// Compute exact dynamic SMEM byte requirement for (K_DIM, NV).
// Total for K_DIM=64, NV=4 (V=128): 97,568 B <= 98,816 B (fits 1 CTA/SM on sm_120a).
constexpr int compute_bwd_cp_fused_smem_bytes(int k_dim, int nv) {
  const int reg_a_bytes = (k_dim + 64) * nv * kCpBwdBV * 2;
  const int reg_b_bytes = 64 * nv * kCpBwdBV * 2;
  const int reg_c_bytes = 64 * k_dim * 4;
  const int reg_d_phase1 = 16384 + 192 * k_dim + 3072;
  const int reg_d_phase2 = 12288 + 256 * k_dim + 8 * k_dim + ((k_dim == 64) ? 2048 : 0);
  const int reg_d_bytes = (reg_d_phase1 > reg_d_phase2) ? reg_d_phase1 : reg_d_phase2;
  const int reg_e_bytes = k_dim * 4 + 16;
  const int total = reg_a_bytes + reg_b_bytes + reg_c_bytes + reg_d_bytes + reg_e_bytes;
  return (total + 15) & ~15;
}

// ============================================================================
// Wave-Aligned CP-Fused Backward Kernel (M1b: bwd_dhu + wy_intra_gate_bwd)
//
// Grid: (P_bwd, B * HV), Block: 256 threads (8 warps, 2x4 warp grid)
// Dynamic SMEM <= 98,816 B (97,568 B for K=64, V=128), 1 CTA/SM on sm_120a.
// ============================================================================
template <int K_DIM, int NV>
__global__ __launch_bounds__(kCpBwdThreads, 1)
void gdn2_bwd_cp_fused_kernel(
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ w_wy,
    const void* __restrict__ g_last,
    const __nv_bfloat16* __restrict__ Aqk,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ b,
    int64_t b_stride_b,
    int64_t b_stride_t,
    const __nv_bfloat16* __restrict__ w_gate,
    int64_t w_stride_b,
    int64_t w_stride_t,
    const __nv_bfloat16* __restrict__ g_org,
    const __nv_bfloat16* __restrict__ Akk,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ do_ptr,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const void* __restrict__ dh_init_cp,
    const int16_t* __restrict__ bwd_win_len,
    const uint8_t* __restrict__ head_has_weak_bwd,
    __nv_bfloat16* __restrict__ dq,
    __nv_bfloat16* __restrict__ dk,
    __nv_bfloat16* __restrict__ dv_out,
    __nv_bfloat16* __restrict__ db,
    __nv_bfloat16* __restrict__ dw_gate,
    __nv_bfloat16* __restrict__ dg_org,
    float* __restrict__ dh0,
    float* __restrict__ dA_partial,
    float* __restrict__ dbias_partial,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int P_bwd,
    float scale,
    float lower_bound,
    float b_scale,
    float inv_b_scale,
    uint32_t flags) {
  static_assert(K_DIM == 64 || K_DIM == 32, "K_DIM must be 64 or 32");
  static_assert(NV >= 1 && NV <= 4, "NV must be in 1..4");

  extern __shared__ uint4 smem_raw_u4[]; static_assert(alignof(uint4) == 16, "alignas(16)");
  uint8_t* const smem_raw = reinterpret_cast<uint8_t*>(smem_raw_u4);

  constexpr int V = NV * kCpBwdBV;
  constexpr int KM = K_DIM / 32;            // 2 for K=64, 1 for K=32
  constexpr int WN_V = NV;                  // V_PER_WN = NV * 8 (8, 16, 24, 32)
  constexpr int V_PER_WN = WN_V * 8;
  constexpr int WN_K = (K_DIM / 4) / 8;     // 2 for K=64, 1 for K=32
  constexpr int WARP_K_COLS = K_DIM / 4;    // 16 for K=64, 8 for K=32
  constexpr int COLS_PER_WARP = K_DIM / 8;  // 8 for K=64, 4 for K=32

  // Explicit 16-byte-aligned dynamic SMEM partitions:
  constexpr int kOffDh = 0;
  constexpr int kOffDv = NV * K_DIM * kCpBwdBV * 2;
  constexpr int kOffDo = kOffDv + 64 * NV * kCpBwdBV * 2;
  constexpr int kOffRegC = kOffDo + 64 * NV * kCpBwdBV * 2;
  constexpr int kOffRegD = kOffRegC + 64 * K_DIM * 4;
  constexpr int kRegDPhase1 = 16384 + 192 * K_DIM + 3072;
  constexpr int kRegDPhase2 = 12288 + 256 * K_DIM + 8 * K_DIM + ((K_DIM == 64) ? 2048 : 0);
  constexpr int kRegDBytes = (kRegDPhase1 > kRegDPhase2) ? kRegDPhase1 : kRegDPhase2;
  constexpr int kOffRegE = kOffRegD + kRegDBytes;

  // Region A + B pointers
  __nv_bfloat16* const s_dh = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffDh);
  __nv_bfloat16* const s_dv = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffDv);
  float* const s_dh_f32_stash = reinterpret_cast<float*>(smem_raw + kOffDh);
  __nv_bfloat16* const s_do = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffDo);

  // s_do is 100% disjoint from s_dh_f32_stash and dead throughout Phase 2:
  // reuse s_do (+0 B extra SMEM!) to cache full chunk k[64, K_DIM] and q[64, K_DIM]
  // via coalesced cp.async once per chunk, eliminating 13 redundant HBM tile reads.
  static_assert(
      KM * WN_V * 4 * kCpBwdThreads * static_cast<int>(sizeof(float)) <= kOffDo,
      "s_dh_f32_stash must remain disjoint from s_do");
  constexpr int kDoBytes = 64 * NV * kCpBwdBV * 2;
  constexpr int kTile64KBytes = 64 * K_DIM * 2;
  constexpr bool kCacheKInDo = (kDoBytes >= kTile64KBytes);
  constexpr bool kCacheQInDo = (kDoBytes >= 2 * kTile64KBytes);
  __nv_bfloat16* const s_p2_k_all = s_do;
  __nv_bfloat16* const s_p2_q_all = s_do + 64 * K_DIM;

  // Region C pointers (s_gk in Step 1, s_g in Step 2)
  float* const s_gk = reinterpret_cast<float*>(smem_raw + kOffRegC);
  float* const s_g = reinterpret_cast<float*>(smem_raw + kOffRegC);

  // Region D pointers: Step 1
  __nv_bfloat16* const s_dhu_A = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD);
  __nv_bfloat16* const s_dhu_qk0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 8192);
  __nv_bfloat16* const s_dhu_qk1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 8192 + 64 * K_DIM * 2);

  // Region D pointers: Step 2 Phase 0+1
  __nv_bfloat16* const s_wy_A = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD);
  __nv_bfloat16* const s_wy_w = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 8192);
  __nv_bfloat16* const s_wy_v0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 8192 + 64 * K_DIM * 2);
  __nv_bfloat16* const s_wy_v1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 8192 + 64 * K_DIM * 2 + 4096);
  __nv_bfloat16* const s_wy_ep = s_wy_v0;  // overlays s_wy_v0 + s_wy_v1 (8192 B)
  __nv_bfloat16* const s_wy_h = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 16384 + 64 * K_DIM * 2);
  float* const s_st_dAkk0 = reinterpret_cast<float*>(smem_raw + kOffRegD + 16384 + 64 * K_DIM * 2 + K_DIM * 64);

  // Region D pointers: Step 2 Phase 2 (blk[0..2], sk, sub, stash)
  __nv_bfloat16* const s_p2_blk0_dAkk = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 0);
  __nv_bfloat16* const s_p2_blk0_dAqk = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 2048);
  __nv_bfloat16* const s_p2_blk1_dAkk = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 4096);
  __nv_bfloat16* const s_p2_blk1_dAqk = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 6144);
  __nv_bfloat16* const s_p2_blk2_dAkk = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 8192);
  __nv_bfloat16* const s_p2_blk2_dAqk = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 10240);
  __nv_bfloat16* const s_p2_blk0_tile = s_p2_blk0_dAkk;
  __nv_bfloat16* const s_p2_blk2_tile = s_p2_blk2_dAkk;

  __nv_bfloat16* const s_p2_k64 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 12288);
  __nv_bfloat16* const s_p2_udq0 = s_p2_k64;
  __nv_bfloat16* const s_p2_udw0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 12288 + 32 * K_DIM * 2);

  __nv_bfloat16* const s_p2_sub0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 12288 + 64 * K_DIM * 2);
  __nv_bfloat16* const s_p2_sub1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffRegD + 12288 + 96 * K_DIM * 2);
  float* const s_p2_dg_buf = reinterpret_cast<float*>(s_p2_sub0);

  constexpr int kOffP2Stash = kOffRegD + 12288 + 128 * K_DIM * 2;
  float* const s_p2_carry = reinterpret_cast<float*>(smem_raw + kOffP2Stash);
  float* const s_p2_aux = reinterpret_cast<float*>(smem_raw + kOffP2Stash + K_DIM * 4);
  uint32_t* const s_p2_dk0 = reinterpret_cast<uint32_t*>(smem_raw + kOffP2Stash + K_DIM * 8);

  // Region E pointers (persistent across chunks)
  float* const s_dbias_cta = reinterpret_cast<float*>(smem_raw + kOffRegE);
  float* const s_da_cta = reinterpret_cast<float*>(smem_raw + kOffRegE + K_DIM * 4);

  const bool gk_is_last_only = (flags & kCpBwdFlagGkLastOnly) != 0u;
  const bool gk_is_fp32      = (flags & kCpBwdFlagGkFp32) != 0u;
  const bool gk_has_hv       = (flags & kCpBwdFlagGkHasHv) != 0u;
  const bool aqk_has_hv      = (flags & kCpBwdFlagAqkHasHv) != 0u;
  const bool akk_has_hv      = (flags & kCpBwdFlagAkkHasHv) != 0u;
  const bool a_log_is_fp32   = (flags & kCpBwdFlagALogFp32) != 0u;
  const bool dt_bias_is_fp32 = (flags & kCpBwdFlagBiasFp32) != 0u;
  const bool has_bias        = (flags & kCpBwdFlagHasBias) != 0u;
  const bool use_lower_bound = (flags & kCpBwdFlagLowerBound) != 0u;
  const bool fuse_b_sig      = (flags & kCpBwdFlagFuseBSig) != 0u;
  const bool fuse_w_sig      = (flags & kCpBwdFlagFuseWSig) != 0u;
  const bool has_dh_init     = (flags & kCpBwdFlagHasDhInit) != 0u;
  const bool dh_init_is_fp32 = (flags & kCpBwdFlagDhInitFp32) != 0u;
  const bool has_win_len     = (flags & kCpBwdFlagHasWinLen) != 0u;
  const bool has_dh0         = (flags & kCpBwdFlagHasDh0) != 0u;
  const bool b_aligned16     = (flags & kCpBwdFlagBAligned16) != 0u;
  const bool w_aligned16     = (flags & kCpBwdFlagWAligned16) != 0u;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;     // 0..31
  const int wm = warp_id >> 2;   // 0..1
  const int wn = warp_id & 3;    // 0..3

  const int i_p = static_cast<int>(blockIdx.x);   // 0 .. P_bwd - 1
  const int i_bh = static_cast<int>(blockIdx.y);  // 0 .. B * HV - 1
  const int i_b = i_bh / HV;
  const int i_hv = i_bh % HV;
  const int gqa_ratio = HV / H;
  const int i_h_qk = i_hv / gqa_ratio;
  const int out_k_heads = (HV > H) ? HV : H;
  const int out_k_head_idx = (HV > H) ? i_hv : i_h_qk;

  const int64_t hk_stride = static_cast<int64_t>(H) * K_DIM;
  const int64_t hvk_stride = static_cast<int64_t>(HV) * K_DIM;
  const int64_t outk_stride = static_cast<int64_t>(out_k_heads) * K_DIM;
  const int64_t hvv_stride = static_cast<int64_t>(HV) * V;
  const int64_t haqk_stride = static_cast<int64_t>(aqk_has_hv ? HV : H) * kCpBwdBT;
  const int64_t hakk_stride = static_cast<int64_t>(akk_has_hv ? HV : H) * kCpBwdBT;
  const int64_t gk_stride = static_cast<int64_t>(gk_has_hv ? HV : H) * K_DIM;
  const int64_t state_kv_stride = static_cast<int64_t>(K_DIM) * V;

  const int64_t bos = static_cast<int64_t>(i_b) * T;
  const int64_t boh = static_cast<int64_t>(i_b) * NT;

  const __nv_bfloat16* const qg_base = qg + (bos * H + i_h_qk) * K_DIM;
  const __nv_bfloat16* const kg_base = kg + (bos * H + i_h_qk) * K_DIM;
  const __nv_bfloat16* const w_wy_base = w_wy + (bos * HV + i_hv) * K_DIM;
  const __nv_bfloat16* const Aqk_base =
      Aqk + (bos * (aqk_has_hv ? HV : H) + (aqk_has_hv ? i_hv : i_h_qk)) * kCpBwdBT;
  const __nv_bfloat16* const Akk_base =
      Akk + (bos * (akk_has_hv ? HV : H) + (akk_has_hv ? i_hv : i_h_qk)) * kCpBwdBT;
  const int64_t gk_head_off = gk_is_last_only
      ? ((boh * (gk_has_hv ? HV : H) + (gk_has_hv ? i_hv : i_h_qk)) * K_DIM)
      : ((bos * (gk_has_hv ? HV : H) + (gk_has_hv ? i_hv : i_h_qk)) * K_DIM);

  const __nv_bfloat16* const q_base = q + (bos * H + i_h_qk) * K_DIM;
  const __nv_bfloat16* const k_base = k + (bos * H + i_h_qk) * K_DIM;
  const __nv_bfloat16* const g_org_base = g_org + (bos * H + i_h_qk) * K_DIM;
  const __nv_bfloat16* const b_head_base =
      b + static_cast<int64_t>(i_b) * b_stride_b + static_cast<int64_t>(i_h_qk) * K_DIM;
  const __nv_bfloat16* const v_base = v + (bos * HV + i_hv) * V;
  const __nv_bfloat16* const wg_head_base =
      w_gate + static_cast<int64_t>(i_b) * w_stride_b + static_cast<int64_t>(i_hv) * V;
  const __nv_bfloat16* const do_base = do_ptr + (bos * HV + i_hv) * V;
  const __nv_bfloat16* const h_head_base = h + (boh * HV + i_hv) * state_kv_stride;

  __nv_bfloat16* const dq_base = dq + (bos * out_k_heads + out_k_head_idx) * K_DIM;
  __nv_bfloat16* const dk_base = dk + (bos * out_k_heads + out_k_head_idx) * K_DIM;
  __nv_bfloat16* const db_base = db + (bos * out_k_heads + out_k_head_idx) * K_DIM;
  __nv_bfloat16* const dg_base = dg_org + (bos * out_k_heads + out_k_head_idx) * K_DIM;
  __nv_bfloat16* const dv_out_base = dv_out + (bos * HV + i_hv) * V;
  __nv_bfloat16* const dw_gate_base = dw_gate + (bos * HV + i_hv) * V;

  const float A_exp = __expf(load_scalar_f32(A_log, i_h_qk, a_log_is_fp32));

  if (tid < K_DIM) {
    s_dbias_cta[tid] = 0.0f;
  }
  if (tid == 0) {
    s_da_cta[0] = 0.0f;
  }

  const int c_start = cp_partition_start(i_p, NT, P_bwd);
  const int c_end = cp_partition_end(i_p, NT, P_bwd);

  int win_len = 0;
  bool do_inline_warmup = false;
  if (has_win_len && (c_end > c_start)) {
    win_len = static_cast<int>(bwd_win_len[static_cast<int64_t>(i_bh) * P_bwd + i_p]);
    const uint8_t has_weak = head_has_weak_bwd[i_bh];
    do_inline_warmup = (i_p < P_bwd - 1) && (win_len > 0) && (has_weak == 0);
  }
  const int loop_end = do_inline_warmup ? min(NT, c_end + win_len) : c_end;

  // Initialize r_dh [KM][WN_V][4] in FP32 registers.
  float r_dh[KM][WN_V][4] = {};
  if (!do_inline_warmup && has_dh_init) {
    const int64_t dh_init_off =
        ((static_cast<int64_t>(i_b) * P_bwd + i_p) * HV + i_hv) * state_kv_stride;
    const int c_off = (lane & 3) << 1;
    const int v_col_base = wn * V_PER_WN;
    if (dh_init_is_fp32) {
      const float* const init_f = static_cast<const float*>(dh_init_cp) + dh_init_off;
#pragma unroll
      for (int m_k = 0; m_k < KM; ++m_k) {
        const int r0 = m_k * 32 + wm * 16 + (lane >> 2);
        const int r1 = r0 + 8;
#pragma unroll
        for (int n = 0; n < WN_V; ++n) {
          const int c = v_col_base + n * 8 + c_off;
          const float2 d0 = *reinterpret_cast<const float2*>(init_f + static_cast<int64_t>(r0) * V + c);
          const float2 d1 = *reinterpret_cast<const float2*>(init_f + static_cast<int64_t>(r1) * V + c);
          r_dh[m_k][n][0] = d0.x;
          r_dh[m_k][n][1] = d0.y;
          r_dh[m_k][n][2] = d1.x;
          r_dh[m_k][n][3] = d1.y;
        }
      }
    } else {
      const __nv_bfloat16* const init_b = static_cast<const __nv_bfloat16*>(dh_init_cp) + dh_init_off;
#pragma unroll
      for (int m_k = 0; m_k < KM; ++m_k) {
        const int r0 = m_k * 32 + wm * 16 + (lane >> 2);
        const int r1 = r0 + 8;
#pragma unroll
        for (int n = 0; n < WN_V; ++n) {
          const int c = v_col_base + n * 8 + c_off;
          const float2 d0 = bf16x2_u32_to_f32x2(
              *reinterpret_cast<const uint32_t*>(init_b + static_cast<int64_t>(r0) * V + c));
          const float2 d1 = bf16x2_u32_to_f32x2(
              *reinterpret_cast<const uint32_t*>(init_b + static_cast<int64_t>(r1) * V + c));
          r_dh[m_k][n][0] = d0.x;
          r_dh[m_k][n][1] = d0.y;
          r_dh[m_k][n][2] = d1.x;
          r_dh[m_k][n][3] = d1.y;
        }
      }
    }
  }
  __syncthreads();

  // Reverse chunk loop inside partition p: c = loop_end - 1 down to c_start.
  for (int c = loop_end - 1; c >= c_start; --c) {
    const bool in_main = (c < c_end);
    const int64_t t0 = static_cast<int64_t>(c) * kCpBwdBT;
    const int valid_rows = max(0, min(kCpBwdBT, T - static_cast<int>(t0)));
    const int v_col_base = wn * V_PER_WN;

    // ========================================================================
    // STEP 1: bwd_dhu on chunk c (ZERO HBM writes of dh or dv!)
    // ========================================================================
    {
      // Pack current r_dh -> s_dh[NV][K_DIM][32] BF16 while async-loading kg, Aqk, do, qg.
#pragma unroll
      for (int m_k = 0; m_k < KM; ++m_k) {
        store_mma_tile_to_swz_v<K_DIM, WN_V>(
            s_dh, r_dh[m_k], m_k * 32 + wm * 16, v_col_base, lane, false, K_DIM);
      }

      load_bf16_64xC_swz<K_DIM>(s_dhu_qk0, kg_base + t0 * hk_stride, hk_stride, valid_rows, tid);
      load_bf16_64xC_swz<kCpBwdBT>(s_dhu_A, Aqk_base + t0 * haqk_stride, haqk_stride, valid_rows, tid);
      load_bf16_64xV_swz<NV>(s_do, do_base + t0 * hvv_stride, hvv_stride, valid_rows, tid);
      load_bf16_64xC_swz<K_DIM>(s_dhu_qk1, qg_base + t0 * hk_stride, hk_stride, valid_rows, tid);
      cp_async_commit();
      cp_async_wait_all();
      __syncthreads();

      // Compute dv_chunk = kg @ s_dh + tril(Aqk)^T @ do -> s_dv[NV][64][32]
      {
        float r_dv0[WN_V][4] = {};
        float r_dv1[WN_V][4] = {};
        warp_mma_nn_v<K_DIM, WN_V>(r_dv0, s_dhu_qk0, s_dh, wm * 16, v_col_base, lane);
        warp_mma_nn_v<K_DIM, WN_V>(r_dv1, s_dhu_qk0, s_dh, 32 + wm * 16, v_col_base, lane);
        warp_mma_tril_at_do_v<WN_V>(r_dv0, s_dhu_A, s_do, wm * 16, v_col_base, lane);
        warp_mma_tril_at_do_v<WN_V>(r_dv1, s_dhu_A, s_do, 32 + wm * 16, v_col_base, lane);
        store_mma_tile_to_swz_v<64, WN_V>(s_dv, r_dv0, wm * 16, v_col_base, lane, true, valid_rows);
        store_mma_tile_to_swz_v<64, WN_V>(s_dv, r_dv1, 32 + wm * 16, v_col_base, lane, true, valid_rows);
      }
      if (tid < K_DIM) {
        const int64_t gk_idx = gk_head_off +
            (gk_is_last_only ? static_cast<int64_t>(c) : (t0 + max(0, valid_rows - 1))) * gk_stride + tid;
        s_gk[tid] = fast_exp2(load_scalar_f32(g_last, gk_idx, gk_is_fp32));
      }
      __syncthreads();

      // Async-load w_wy (into s_dhu_qk0, dead!) overlapped with r_dh = r_dh * exp2(g_last) + scale * (qg^T @ do)
      load_bf16_64xC_swz<K_DIM>(s_dhu_qk0, w_wy_base + t0 * hvk_stride, hvk_stride, valid_rows, tid);
      cp_async_commit();

      const int c_off_m = (lane >> 2);
#pragma unroll
      for (int m_k = 0; m_k < KM; ++m_k) {
        float r_qdo[WN_V][4] = {};
        const int k_row0 = m_k * 32 + wm * 16 + c_off_m;
        const int k_row1 = k_row0 + 8;
        warp_mma_tn_v<K_DIM, WN_V>(r_qdo, s_dhu_qk1, s_do, m_k * 32 + wm * 16, v_col_base, lane);
        const float e0 = s_gk[k_row0];
        const float e1 = s_gk[k_row1];
#pragma unroll
        for (int n = 0; n < WN_V; ++n) {
          r_dh[m_k][n][0] = fmaf(r_qdo[n][0], scale, r_dh[m_k][n][0] * e0);
          r_dh[m_k][n][1] = fmaf(r_qdo[n][1], scale, r_dh[m_k][n][1] * e0);
          r_dh[m_k][n][2] = fmaf(r_qdo[n][2], scale, r_dh[m_k][n][2] * e1);
          r_dh[m_k][n][3] = fmaf(r_qdo[n][3], scale, r_dh[m_k][n][3] * e1);
        }
      }
      cp_async_wait_all();
      __syncthreads();

      // Overlap Akk -> s_wy_A and g_org -> s_wy_ep (both dead after line 840!) with w_wy^T @ dv_chunk MMA.
      if (in_main) {
        load_bf16_64xC_swz<kCpBwdBT>(s_wy_A, Akk_base + t0 * hakk_stride, hakk_stride, valid_rows, tid);
        load_bf16_64xC_swz<K_DIM>(s_wy_ep, g_org_base + t0 * hk_stride, hk_stride, valid_rows, tid);
        cp_async_commit();
      }

      // Subtract w_wy^T @ dv_chunk from r_dh
#pragma unroll
      for (int m_k = 0; m_k < KM; ++m_k) {
        float r_wdv[WN_V][4] = {};
        warp_mma_tn_v<K_DIM, WN_V>(r_wdv, s_dhu_qk0, s_dv, m_k * 32 + wm * 16, v_col_base, lane);
#pragma unroll
        for (int n = 0; n < WN_V; ++n) {
          r_dh[m_k][n][0] -= r_wdv[n][0];
          r_dh[m_k][n][1] -= r_wdv[n][1];
          r_dh[m_k][n][2] -= r_wdv[n][2];
          r_dh[m_k][n][3] -= r_wdv[n][3];
        }
      }
      if (in_main) {
        cp_async_wait_all();
      }
      __syncthreads();
    }

    if (!in_main) {
      continue;
    }

    // ========================================================================
    // STEP 2: wy_intra_gate_bwd on chunk c (consumes s_dh, s_dv, s_do in-place!)
    // ========================================================================
    const int k_col_base = wn * WARP_K_COLS;
    const int dA_col_base = wn * 16;
    const bool skip_upper_right = (wn >= 2);
    const int t128 = (wm * 2 + wn) * 32 + lane;

    // ---- Phase 0: Warp-shuffle forward cumsum on preloaded g_org (s_wy_ep) -> s_g;
    //               negate Step-1 w_wy in-place inside s_wy_w (== s_dhu_qk0) -> -w_wy! ----
    {
      for (int ci = 0; ci < COLS_PER_WARP; ++ci) {
        const int k_i = warp_id * COLS_PER_WARP + ci;
        const float bias_k = has_bias
            ? load_scalar_f32(dt_bias, static_cast<int64_t>(i_h_qk) * K_DIM + k_i, dt_bias_is_fp32)
            : 0.0f;

        float g0_step = 0.0f;
        if (lane < valid_rows) {
          const float g_raw = __bfloat162float(s_wy_ep[swz_k_idx<K_DIM>(lane, k_i)]);
          const float gs = g_raw + bias_k;
          if (use_lower_bound) {
            g0_step = lower_bound * fast_sigmoid(A_exp * gs);
          } else {
            const float sp = (gs > 20.0f) ? gs : __logf(1.0f + __expf(gs));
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
        s_g[swz_g_idx<K_DIM>(lane, k_i)] = cs0 * kCpBwdRcpLn2;

        const int r1 = 32 + lane;
        float g1_step = 0.0f;
        if (r1 < valid_rows) {
          const float g_raw = __bfloat162float(s_wy_ep[swz_k_idx<K_DIM>(r1, k_i)]);
          const float gs = g_raw + bias_k;
          if (use_lower_bound) {
            g1_step = lower_bound * fast_sigmoid(A_exp * gs);
          } else {
            const float sp = (gs > 20.0f) ? gs : __logf(1.0f + __expf(gs));
            g1_step = -A_exp * sp;
          }
        }
        float cs1 = g1_step;
#pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
          const float other = __shfl_up_sync(0xffffffffu, cs1, delta);
          if (lane >= delta) cs1 += other;
        }
        s_g[swz_g_idx<K_DIM>(r1, k_i)] = (cs1 + carry0) * kCpBwdRcpLn2;
      }

      // s_wy_w (== s_dhu_qk0) already holds w_wy[64, K_DIM] with rows >= valid_rows zeroed
      // by Step 1's cp.async. Negate valid rows in-place via vectorized 128-bit BF16 sign-bit XOR.
      // XOR-swizzling is a per-row bijection on 16B chunks, so linear uint4 indexing preserves rows.
      constexpr int kChunksPerRow = K_DIM / 8;
      constexpr int kTotalChunks = kCpBwdBT * kChunksPerRow;
      constexpr int kPasses = kTotalChunks / kCpBwdThreads;
      const int valid_chunks = valid_rows * kChunksPerRow;
      uint4* const s_w_u4 = reinterpret_cast<uint4*>(s_wy_w);
#pragma unroll
      for (int p = 0; p < kPasses; ++p) {
        const int idx = p * kCpBwdThreads + tid;
        if (idx < valid_chunks) {
          uint4 w_v = s_w_u4[idx];
          w_v.x ^= 0x80008000u;
          w_v.y ^= 0x80008000u;
          w_v.z ^= 0x80008000u;
          w_v.w ^= 0x80008000u;
          s_w_u4[idx] = w_v;
        }
      }
    }
    __syncthreads();

    // ---- Phase 1: Single-pass V-sweep (NV = V/32, consuming s_dv, s_dh, s_do in-place!) ----
    uint32_t u_dq[2][WN_K][2] = {};
    uint32_t u_dk[2][WN_K][2] = {};
    uint32_t u_dw[2][WN_K][2] = {};
    float r_dAkk0_hi[2] = {};
    float r_dAkk1[2][4] = {};
    float r_dAqk[2][2][4] = {};
    float r_dgk_acc = 0.0f;

    if (!skip_upper_right) {
#pragma unroll
      for (int s = 0; s < kCpBwdStashDAkk0Slots; ++s) {
        s_st_dAkk0[s * 128 + t128] = 0.0f;
      }
    }

    auto unpack_accum_bf16x2 = [](uint32_t (&dst)[WN_K][2], const float src[WN_K][4], bool first) {
#pragma unroll
      for (int n = 0; n < WN_K; ++n) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          float p0 = 0.0f, p1 = 0.0f;
          if (!first) {
            const float2 pv = bf16x2_u32_to_f32x2(dst[n][rh]);
            p0 = pv.x;
            p1 = pv.y;
          }
          dst[n][rh] = f32x2_to_bf16x2_u32(p0 + src[n][rh * 2 + 0], p1 + src[n][rh * 2 + 1]);
        }
      }
    };

    {
      const int64_t state_c_off = static_cast<int64_t>(c) * HV * state_kv_stride;

      for (int i_v = 0; i_v < NV; ++i_v) {
        const int v_off = i_v * kCpBwdBV;
        const bool first_v = (i_v == 0);

        __nv_bfloat16* const s_dv_tile = s_dv + i_v * (64 * kCpBwdBV);
        __nv_bfloat16* const s_do_tile = s_do + i_v * (64 * kCpBwdBV);
        __nv_bfloat16* const s_dh_tile = s_dh + i_v * (K_DIM * kCpBwdBV);

        // 1-2. Async-load w_gate -> s_wy_v0, v -> s_wy_v1, h -> s_wy_h overlapped with
        //      dvb = Akk^T @ s_dv_tile (s_wy_A and s_dv_tile are already resident in SMEM!),
        //      then apply w_gate, emit dv_out/dw_gate, recompute u_wy, r_dAkk, and v_new.
        {
          if (w_aligned16) {
            load_bf16_64xC_swz<kCpBwdBV>(
                s_wy_v0, wg_head_base + t0 * w_stride_t + v_off, w_stride_t, valid_rows, tid);
          }
          load_bf16_64xC_swz<kCpBwdBV>(s_wy_v1, v_base + t0 * hvv_stride + v_off, hvv_stride, valid_rows, tid);
          load_bf16_Kx32_swz<K_DIM>(s_wy_h, h_head_base + state_c_off + v_off, V, tid);
          cp_async_commit();
          if (!w_aligned16) {
            load_bf16_64x32_unaligned(
                s_wy_v0, wg_head_base + t0 * w_stride_t + v_off, w_stride_t, valid_rows, tid);
          }

          float r_work[2][1][4] = {};
          warp_mma_tn_tril<kCpBwdBT, kCpBwdBV, kCpBwdBT, 1>(r_work[0], s_wy_A, s_dv_tile, wm * 16, wn * 8, lane);
          warp_mma_tn_tril<kCpBwdBT, kCpBwdBV, kCpBwdBT, 1>(r_work[1], s_wy_A, s_dv_tile, 32 + wm * 16, wn * 8, lane);
          cp_async_wait_all();
          __syncthreads();

          {
            const int c_w = wn * 8 + ((lane & 3) << 1);
            const int r_base = wm * 16 + (lane >> 2);
            uint32_t v_u32[4];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
              const int r = r_base + ((q4 & 2) ? 32 : 0) + ((q4 & 1) ? 8 : 0);
              const bool vr = (r < valid_rows);
              const int idx = swz_bf16_32(r, c_w);
              const float2 wg_f2 = bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(s_wy_v0 + idx));
              const float2 v_f2 = bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(s_wy_v1 + idx));
              const float dvb0 = r_work[q4 >> 1][0][(q4 & 1) * 2 + 0];
              const float dvb1 = r_work[q4 >> 1][0][(q4 & 1) * 2 + 1];
              float wg0 = wg_f2.x;
              float wg1 = wg_f2.y;
              if (fuse_w_sig) {
                wg0 = fast_sigmoid(wg0);
                wg1 = fast_sigmoid(wg1);
              }
              const float v0_val = v_f2.x;
              const float v1_val = v_f2.y;
              float dw0 = dvb0 * v0_val;
              float dw1 = dvb1 * v1_val;
              if (fuse_w_sig) {
                dw0 = dw0 * wg0 * (1.0f - wg0);
                dw1 = dw1 * wg1 * (1.0f - wg1);
              }
              *reinterpret_cast<uint32_t*>(s_wy_v0 + idx) = f32x2_to_bf16x2_u32(dvb0 * wg0, dvb1 * wg1);
              *reinterpret_cast<uint32_t*>(s_wy_v1 + idx) = f32x2_to_bf16x2_u32(dw0, dw1);
              v_u32[q4] = vr ? f32x2_to_bf16x2_u32(v0_val * wg0, v1_val * wg1) : 0u;
            }
            __syncthreads();

            // Coalesced 128-bit stores of dv_out and dw_gate
            {
              const int r = tid >> 2;
              const int col_v = (tid & 3) << 3;
              if (r < valid_rows) {
                const int s_off = swz_bf16_32(r, col_v);
                const int64_t loc_off = (t0 + r) * hvv_stride + v_off + col_v;
                *reinterpret_cast<uint4*>(dv_out_base + loc_off) =
                    *reinterpret_cast<const uint4*>(s_wy_v0 + s_off);
                *reinterpret_cast<uint4*>(dw_gate_base + loc_off) =
                    *reinterpret_cast<const uint4*>(s_wy_v1 + s_off);
              }
            }
            __syncthreads();

            // Stage dvb -> s_wy_v0 and v*wg -> s_wy_v1
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
              const int r = r_base + ((q4 & 2) ? 32 : 0) + ((q4 & 1) ? 8 : 0);
              const bool vr = (r < valid_rows);
              const int idx = swz_bf16_32(r, c_w);
              const float dvb0 = r_work[q4 >> 1][0][(q4 & 1) * 2 + 0];
              const float dvb1 = r_work[q4 >> 1][0][(q4 & 1) * 2 + 1];
              *reinterpret_cast<uint32_t*>(s_wy_v0 + idx) = vr ? f32x2_to_bf16x2_u32(dvb0, dvb1) : 0u;
              *reinterpret_cast<uint32_t*>(s_wy_v1 + idx) = v_u32[q4];
            }
          }
          __syncthreads();

          // Recompute u_wy = Akk @ (v*wg) -> s_wy_v1, accumulate r_dAkk += dvb @ u_wy^T, recompute v_new
          r_work[0][0][0] = r_work[0][0][1] = r_work[0][0][2] = r_work[0][0][3] = 0.0f;
          r_work[1][0][0] = r_work[1][0][1] = r_work[1][0][2] = r_work[1][0][3] = 0.0f;
          warp_mma_nn_tril<kCpBwdBT, kCpBwdBV, kCpBwdBT, 1>(r_work[0], s_wy_A, s_wy_v1, wm * 16, wn * 8, lane);
          warp_mma_nn_tril<kCpBwdBT, kCpBwdBV, kCpBwdBT, 1>(r_work[1], s_wy_A, s_wy_v1, 32 + wm * 16, wn * 8, lane);
          __syncthreads();
          store_mma_tile_to_swz<kCpBwdBV, 1>(s_wy_v1, r_work[0], wm * 16, wn * 8, lane);
          store_mma_tile_to_swz<kCpBwdBV, 1>(s_wy_v1, r_work[1], 32 + wm * 16, wn * 8, lane);
          __syncthreads();

          if (!skip_upper_right) {
            float r0[2][4];
#pragma unroll
            for (int s = 0; s < kCpBwdStashDAkk0Slots; ++s) {
              r0[s >> 2][s & 3] = s_st_dAkk0[s * 128 + t128];
            }
            r0[1][2] = r_dAkk0_hi[0];
            r0[1][3] = r_dAkk0_hi[1];
            warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, 2>(r0, s_wy_v0, s_wy_v1, wm * 16, dA_col_base, lane);
#pragma unroll
            for (int s = 0; s < kCpBwdStashDAkk0Slots; ++s) {
              s_st_dAkk0[s * 128 + t128] = r0[s >> 2][s & 3];
            }
            r_dAkk0_hi[0] = r0[1][2];
            r_dAkk0_hi[1] = r0[1][3];
          }
          warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, 2>(
              r_dAkk1, s_wy_v0, s_wy_v1, 32 + wm * 16, dA_col_base, lane);

          // v_new = u_wy + (-w_wy) @ h -> s_wy_v1
          warp_mma_nn<K_DIM, kCpBwdBV, K_DIM, 1>(r_work[0], s_wy_w, s_wy_h, wm * 16, wn * 8, lane);
          warp_mma_nn<K_DIM, kCpBwdBV, K_DIM, 1>(r_work[1], s_wy_w, s_wy_h, 32 + wm * 16, wn * 8, lane);
          __syncthreads();
          store_mma_tile_to_swz<kCpBwdBV, 1>(s_wy_v1, r_work[0], wm * 16, wn * 8, lane, 1.0f, true, valid_rows);
          store_mma_tile_to_swz<kCpBwdBV, 1>(s_wy_v1, r_work[1], 32 + wm * 16, wn * 8, lane, 1.0f, true, valid_rows);
          __syncthreads();
        }

        // 3. Consume in-place SMEM s_dv_tile, s_do_tile, s_dh_tile! (ZERO HBM reads of dv, do, or dh!)
        if (!skip_upper_right) {
          warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, 2>(r_dAqk[0], s_do_tile, s_wy_v1, wm * 16, dA_col_base, lane);
        }
        warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, 2>(r_dAqk[1], s_do_tile, s_wy_v1, 32 + wm * 16, dA_col_base, lane);

        {
          float tmp[WN_K][4] = {};
          warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, WN_K>(tmp, s_dv_tile, s_wy_h, wm * 16, k_col_base, lane);
          unpack_accum_bf16x2(u_dw[0], tmp, first_v);
        }
        {
          float tmp[WN_K][4] = {};
          warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, WN_K>(tmp, s_dv_tile, s_wy_h, 32 + wm * 16, k_col_base, lane);
          unpack_accum_bf16x2(u_dw[1], tmp, first_v);
        }

        {
          float tmp[WN_K][4] = {};
          warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, WN_K>(tmp, s_do_tile, s_wy_h, wm * 16, k_col_base, lane);
          unpack_accum_bf16x2(u_dq[0], tmp, first_v);
        }
        {
          float tmp[WN_K][4] = {};
          warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, WN_K>(tmp, s_do_tile, s_wy_h, 32 + wm * 16, k_col_base, lane);
          unpack_accum_bf16x2(u_dq[1], tmp, first_v);
        }

        {
          float tmp[WN_K][4] = {};
          warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, WN_K>(tmp, s_wy_v1, s_dh_tile, wm * 16, k_col_base, lane);
          unpack_accum_bf16x2(u_dk[0], tmp, first_v);
        }
        {
          float tmp[WN_K][4] = {};
          warp_mma_nt<kCpBwdBV, kCpBwdBV, kCpBwdBV, WN_K>(tmp, s_wy_v1, s_dh_tile, 32 + wm * 16, k_col_base, lane);
          unpack_accum_bf16x2(u_dk[1], tmp, first_v);
        }

        // r_dgk_acc += sum_v (h * s_dh_tile)
        {
          const int k_i = tid / (kCpBwdThreads / K_DIM);
          const int vg = tid % (kCpBwdThreads / K_DIM);
          if constexpr (K_DIM == 64) {
            const int v_c = vg * 8;
            const int s_off = swz_bf16_32(k_i, v_c);
            const uint4 h_raw = *reinterpret_cast<const uint4*>(s_wy_h + s_off);
            const uint4 dh_raw = *reinterpret_cast<const uint4*>(s_dh_tile + s_off);
            const uint32_t hw[4] = {h_raw.x, h_raw.y, h_raw.z, h_raw.w};
            const uint32_t dhw[4] = {dh_raw.x, dh_raw.y, dh_raw.z, dh_raw.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 hf = bf16x2_u32_to_f32x2(hw[j]);
              const float2 dhf = bf16x2_u32_to_f32x2(dhw[j]);
              r_dgk_acc = fmaf(hf.x, dhf.x, r_dgk_acc);
              r_dgk_acc = fmaf(hf.y, dhf.y, r_dgk_acc);
            }
          } else {
            const int v_c = vg * 4;
            const int s_off = swz_bf16_32(k_i, v_c);
            const uint2 h_raw = *reinterpret_cast<const uint2*>(s_wy_h + s_off);
            const uint2 dh_raw = *reinterpret_cast<const uint2*>(s_dh_tile + s_off);
            const uint32_t hw[2] = {h_raw.x, h_raw.y};
            const uint32_t dhw[2] = {dh_raw.x, dh_raw.y};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float2 hf = bf16x2_u32_to_f32x2(hw[j]);
              const float2 dhf = bf16x2_u32_to_f32x2(dhw[j]);
              r_dgk_acc = fmaf(hf.x, dhf.x, r_dgk_acc);
              r_dgk_acc = fmaf(hf.y, dhf.y, r_dgk_acc);
            }
          }
        }
        __syncthreads();
      }
    }

    // ---- Phase 1 Epilogue: dkgb = Akk^T @ (-u_dw); r_dAkk += (-dkgb) @ (-w_wy)^T ----
    {
      const int r0_0 = wm * 16 + (lane >> 2);
      const int r1_0 = r0_0 + 8;
      const int c_off = (lane & 3) << 1;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int rr[2] = {sub * 32 + r0_0, sub * 32 + r1_0};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
          const int c_k = k_col_base + n * 8 + c_off;
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const uint32_t neg_u = (r < valid_rows) ? (u_dw[sub][n][rh] ^ 0x80008000u) : 0u;
            *reinterpret_cast<uint32_t*>(s_wy_ep + swz_k_idx<K_DIM>(r, c_k)) = neg_u;
          }
        }
      }
    }
    __syncthreads();

    {
      float tmp[WN_K][4] = {};
      warp_mma_tn_tril<kCpBwdBT, K_DIM, kCpBwdBT, WN_K>(tmp, s_wy_A, s_wy_ep, wm * 16, k_col_base, lane);
      unpack_accum_bf16x2(u_dw[0], tmp, true);
    }
    {
      float tmp[WN_K][4] = {};
      warp_mma_tn_tril<kCpBwdBT, K_DIM, kCpBwdBT, WN_K>(tmp, s_wy_A, s_wy_ep, 32 + wm * 16, k_col_base, lane);
      unpack_accum_bf16x2(u_dw[1], tmp, true);
    }
    __syncthreads();
    {
      const int r0_0 = wm * 16 + (lane >> 2);
      const int r1_0 = r0_0 + 8;
      const int c_off = (lane & 3) << 1;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int rr[2] = {sub * 32 + r0_0, sub * 32 + r1_0};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
          const int c_k = k_col_base + n * 8 + c_off;
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const uint32_t neg_u = (r < valid_rows) ? (u_dw[sub][n][rh] ^ 0x80008000u) : 0u;
            *reinterpret_cast<uint32_t*>(s_wy_ep + swz_k_idx<K_DIM>(r, c_k)) = neg_u;
          }
        }
      }
    }
    __syncthreads();

    float r_dAkk0[2][4] = {};
    if (!skip_upper_right) {
#pragma unroll
      for (int s = 0; s < kCpBwdStashDAkk0Slots; ++s) {
        r_dAkk0[s >> 2][s & 3] = s_st_dAkk0[s * 128 + t128];
      }
      r_dAkk0[1][2] = r_dAkk0_hi[0];
      r_dAkk0[1][3] = r_dAkk0_hi[1];
      warp_mma_nt<K_DIM, K_DIM, K_DIM, 2>(r_dAkk0, s_wy_ep, s_wy_w, wm * 16, dA_col_base, lane);
    }
    warp_mma_nt<K_DIM, K_DIM, K_DIM, 2>(r_dAkk1, s_wy_ep, s_wy_w, 32 + wm * 16, dA_col_base, lane);
    __syncthreads();

    // ---- Transition Phase 1 -> Phase 2 ----
    // Stash r_dh into dead s_dh+s_dv (s_dh_f32_stash) so Phase 2 runs with ZERO r_dh reg pressure!
    {
      int slot = 0;
#pragma unroll
      for (int m_k = 0; m_k < KM; ++m_k) {
#pragma unroll
        for (int n = 0; n < WN_V; ++n) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            s_dh_f32_stash[slot * kCpBwdThreads + tid] = r_dh[m_k][n][e];
            ++slot;
          }
        }
      }
    }

    {
      constexpr int kTpk = kCpBwdThreads / K_DIM;
#pragma unroll
      for (int delta = kTpk / 2; delta >= 1; delta >>= 1) {
        r_dgk_acc += __shfl_xor_sync(0xffffffffu, r_dgk_acc, delta);
      }
      if ((tid % kTpk) == 0) {
        s_p2_aux[tid / kTpk] = r_dgk_acc;
      }
    }

    if constexpr (kCacheKInDo) {
      load_bf16_64xC_swz<K_DIM>(s_p2_k_all, k_base + t0 * hk_stride, hk_stride, valid_rows, tid ^ 64);
    } else {
      load_bf16_64xC_swz<K_DIM>(s_p2_k64, k_base + t0 * hk_stride, hk_stride, valid_rows, tid ^ 64);
    }
    if constexpr (kCacheQInDo) {
      load_bf16_64xC_swz<K_DIM>(s_p2_q_all, q_base + t0 * hk_stride, hk_stride, valid_rows, tid);
    }
    cp_async_commit();

    {
      const int r_loc0 = wm * 16 + (lane >> 2);
      const int r_loc1 = r_loc0 + 8;
      const int c_off = (lane & 3) << 1;

      if (wn < 2) {
        const int c_base32 = wn * 16;
        const int rr[2] = {r_loc0, r_loc1};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const int c0 = c_base32 + n * 8 + c_off;
          const int c1 = c0 + 1;
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const bool vr = (r < valid_rows);
            const float a0 = (vr && (r > c0)) ? (-r_dAkk0[n][rh * 2 + 0]) : 0.0f;
            const float a1 = (vr && (r > c1)) ? (-r_dAkk0[n][rh * 2 + 1]) : 0.0f;
            const float q0 = (vr && (r >= c0)) ? (r_dAqk[0][n][rh * 2 + 0] * scale) : 0.0f;
            const float q1 = (vr && (r >= c1)) ? (r_dAqk[0][n][rh * 2 + 1] * scale) : 0.0f;
            const int s_off = swz_bf16_32(r, c0);
            *reinterpret_cast<uint32_t*>(s_p2_blk0_dAkk + s_off) = f32x2_to_bf16x2_u32(a0, a1);
            *reinterpret_cast<uint32_t*>(s_p2_blk0_dAqk + s_off) = f32x2_to_bf16x2_u32(q0, q1);
          }
        }
      }

      {
        const int blk = (wn < 2) ? 1 : 2;
        __nv_bfloat16* const dAkk_dst = (blk == 1) ? s_p2_blk1_dAkk : s_p2_blk2_dAkk;
        __nv_bfloat16* const dAqk_dst = (blk == 1) ? s_p2_blk1_dAqk : s_p2_blk2_dAqk;
        const int c_base32 = (wn & 1) * 16;
        const int rr[2] = {r_loc0, r_loc1};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const int c0 = c_base32 + n * 8 + c_off;
          const int c1 = c0 + 1;
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const int r_abs = 32 + r;
            const bool vr = (r_abs < valid_rows);
            const bool s0 = (blk == 1) ? vr : (vr && (r > c0));
            const bool s1 = (blk == 1) ? vr : (vr && (r > c1));
            const bool qmask0 = (blk == 1) ? vr : (vr && (r >= c0));
            const bool qmask1 = (blk == 1) ? vr : (vr && (r >= c1));
            const float a0 = s0 ? (-r_dAkk1[n][rh * 2 + 0]) : 0.0f;
            const float a1 = s1 ? (-r_dAkk1[n][rh * 2 + 1]) : 0.0f;
            const float q0 = qmask0 ? (r_dAqk[1][n][rh * 2 + 0] * scale) : 0.0f;
            const float q1 = qmask1 ? (r_dAqk[1][n][rh * 2 + 1] * scale) : 0.0f;
            const int s_off = swz_bf16_32(r, c0);
            *reinterpret_cast<uint32_t*>(dAkk_dst + s_off) = f32x2_to_bf16x2_u32(a0, a1);
            *reinterpret_cast<uint32_t*>(dAqk_dst + s_off) = f32x2_to_bf16x2_u32(q0, q1);
          }
        }
      }
    }
    cp_async_wait_all();
    __syncthreads();

    // Stage u_dk -> s_p2_sub0/s_p2_sub1, compute s_p2_carry
    {
      const int r0_0 = wm * 16 + (lane >> 2);
      const int r1_0 = r0_0 + 8;
      const int c_off = (lane & 3) << 1;
      const int rr[2] = {r0_0, r1_0};
#pragma unroll
      for (int n = 0; n < WN_K; ++n) {
        const int c_k = k_col_base + n * 8 + c_off;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int idx = swz_k_idx<K_DIM>(rr[rh], c_k);
          *reinterpret_cast<uint32_t*>(s_p2_sub0 + idx) = u_dk[0][n][rh];
          *reinterpret_cast<uint32_t*>(s_p2_sub1 + idx) = u_dk[1][n][rh];
        }
      }
    }
    __syncthreads();

    {
      const __nv_bfloat16* const s_k_carry = kCacheKInDo ? s_p2_k_all : s_p2_k64;
      const int last_loc_c = max(0, valid_rows - 1);
      for (int ci = 0; ci < COLS_PER_WARP; ++ci) {
        const int k_i = warp_id * COLS_PER_WARP + ci;
        const float g_last_c = s_g[swz_g_idx<K_DIM>(last_loc_c, k_i)];
        float sum = 0.0f;
        if (lane < valid_rows) {
          const float k0 = __bfloat162float(s_k_carry[swz_k_idx<K_DIM>(lane, k_i)]);
          const float dk0 = __bfloat162float(s_p2_sub0[swz_k_idx<K_DIM>(lane, k_i)]);
          const float kg0 = k0 * fast_exp2(g_last_c - s_g[swz_g_idx<K_DIM>(lane, k_i)]);
          sum = fmaf(kg0, dk0, sum);
        }
        const int r1 = 32 + lane;
        if (r1 < valid_rows) {
          const float k1 = __bfloat162float(s_k_carry[swz_k_idx<K_DIM>(r1, k_i)]);
          const float dk1 = __bfloat162float(s_p2_sub1[swz_k_idx<K_DIM>(lane, k_i)]);
          const float kg1 = k1 * fast_exp2(g_last_c - s_g[swz_g_idx<K_DIM>(r1, k_i)]);
          sum = fmaf(kg1, dk1, sum);
        }
#pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
          sum += __shfl_xor_sync(0xffffffffu, sum, delta);
        }
        if (lane == 0) {
          s_p2_carry[k_i] = s_p2_aux[k_i] * fast_exp2(g_last_c) + sum;
        }
      }
    }
    __syncthreads();

    // Stash u_dq[0], u_dw[0], and 2/4 of u_dk[0]
    {
      const int r0_0 = wm * 16 + (lane >> 2);
      const int r1_0 = r0_0 + 8;
      const int c_off = (lane & 3) << 1;
      const int rr[2] = {r0_0, r1_0};
#pragma unroll
      for (int n = 0; n < WN_K; ++n) {
        const int c_k = k_col_base + n * 8 + c_off;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int idx = swz_k_idx<K_DIM>(rr[rh], c_k);
          *reinterpret_cast<uint32_t*>(s_p2_udq0 + idx) = u_dq[0][n][rh];
          *reinterpret_cast<uint32_t*>(s_p2_udw0 + idx) = u_dw[0][n][rh];
        }
      }
    }
    if constexpr (WN_K == 2) {
      s_p2_dk0[0 * kCpBwdThreads + tid] = u_dk[0][0][0];
      s_p2_dk0[1 * kCpBwdThreads + tid] = u_dk[0][0][1];
    }
    __syncthreads();

    // ---- Phase 2: Macro-GEMM BC=32 (i_i = 1 [32..63], then i_i = 0 [0..31]) ----
    float r_da_acc = 0.0f;
    const int mma_r0 = wm * 16 + (lane >> 2);
    const int mma_r1 = mma_r0 + 8;
    const int mma_c_off = (lane & 3) << 1;

#pragma unroll
    for (int rev_i = 0; rev_i < 2; ++rev_i) {
      const int i_i = 1 - rev_i;
      const int r0 = i_i * 32;
      const int end_ri = (i_i == 1)
                             ? max(32, min(63, valid_rows - 1))
                             : max(0, min(31, valid_rows - 1));

      float f_dq2[WN_K][4] = {};
      float f_dk2[WN_K][4] = {};
      float f_dkt[WN_K][4] = {};

      if (i_i == 1) {
        // Lower off-diag (block 1)
        {
          constexpr int kChunksPerRow = K_DIM / 8;
          constexpr int kTotalChunks = 32 * kChunksPerRow;
          if (tid < kTotalChunks) {
            const int m = tid / kChunksPerRow;
            const int c_k = (tid % kChunksPerRow) * 8;
            const bool vj = (32 < valid_rows) && (m < valid_rows);
            const int s_off = swz_k_idx<K_DIM>(m, c_k);
            if (vj) {
              const uint4 k_raw = kCacheKInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_k_all + s_off))
                  : (*reinterpret_cast<const uint4*>(k_base + (t0 + m) * hk_stride + c_k));
              const uint32_t k_w[4] = {k_raw.x, k_raw.y, k_raw.z, k_raw.w};
#pragma unroll
              for (int j2 = 0; j2 < 4; ++j2) {
                const float2 kf = bf16x2_u32_to_f32x2(k_w[j2]);
                const int j0 = j2 * 2, j1 = j0 + 1;
                const float v0 = kf.x *
                                 fast_exp2(s_g[swz_g_idx<K_DIM>(32, c_k + j0)] - s_g[swz_g_idx<K_DIM>(m, c_k + j0)]);
                const float v1 = kf.y *
                                 fast_exp2(s_g[swz_g_idx<K_DIM>(32, c_k + j1)] - s_g[swz_g_idx<K_DIM>(m, c_k + j1)]);
                *reinterpret_cast<uint32_t*>(s_p2_sub0 + s_off + j0) = f32x2_to_bf16x2_u32(v0, v1);
              }
            } else {
              *reinterpret_cast<uint4*>(s_p2_sub0 + s_off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncthreads();

        warp_mma_nn<32, K_DIM, 32, WN_K>(f_dq2, s_p2_blk1_dAqk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_nn<32, K_DIM, 32, WN_K>(f_dk2, s_p2_blk1_dAkk, s_p2_sub0, wm * 16, k_col_base, lane);
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r_abs = 32 + rr[rh];
              const bool vr = (r_abs < valid_rows);
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int k_i = k_col_base + n * 8 + mma_c_off + j;
                const float gqn = vr
                    ? fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, k_i)] - s_g[swz_g_idx<K_DIM>(32, k_i)])
                    : 0.0f;
                f_dq2[n][rh * 2 + j] *= gqn;
                f_dk2[n][rh * 2 + j] *= gqn;
              }
            }
          }
        }
        __syncthreads();

        // Diagonal dq2/dk2 (block 2) with hi/lo BF16x2 precision
        {
          constexpr int kChunksPerRow = K_DIM / 8;
          constexpr int kTotalChunks = 32 * kChunksPerRow;
          if (tid < kTotalChunks) {
            const int r = tid / kChunksPerRow;
            const int c_k = (tid % kChunksPerRow) * 8;
            const int r_abs = 32 + r;
            const bool vr = (r_abs < valid_rows);
            const int dst_off = swz_k_idx<K_DIM>(r, c_k);
            if (vr) {
              const uint4 k_raw = kCacheKInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_k_all + swz_k_idx<K_DIM>(r_abs, c_k)))
                  : (*reinterpret_cast<const uint4*>(k_base + (t0 + r_abs) * hk_stride + c_k));
              const uint32_t k_w[4] = {k_raw.x, k_raw.y, k_raw.z, k_raw.w};
#pragma unroll
              for (int j2 = 0; j2 < 4; ++j2) {
                const float2 kf = bf16x2_u32_to_f32x2(k_w[j2]);
                const int j0 = j2 * 2, j1 = j0 + 1;
                const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c_k + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j0)]);
                const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c_k + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j1)]);
                const float f0 = kf.x * fast_exp2(gn0 - s_g[swz_g_idx<K_DIM>(r_abs, c_k + j0)]);
                const float f1 = kf.y * fast_exp2(gn1 - s_g[swz_g_idx<K_DIM>(r_abs, c_k + j1)]);
                const __nv_bfloat16 h0 = __float2bfloat16(f0);
                const __nv_bfloat16 h1 = __float2bfloat16(f1);
                *reinterpret_cast<uint32_t*>(s_p2_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
                *reinterpret_cast<uint32_t*>(s_p2_sub1 + dst_off + j0) =
                    f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
              }
            } else {
              *reinterpret_cast<uint4*>(s_p2_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(s_p2_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncthreads();

        warp_mma_nn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_dAqk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_nn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_dAqk, s_p2_sub1, wm * 16, k_col_base, lane);
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r_abs = 32 + rr[rh];
              const bool vr = (r_abs < valid_rows);
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int e = rh * 2 + j;
                const int k_i = k_col_base + n * 8 + mma_c_off + j;
                const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(32, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
                const float eg = vr ? fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, k_i)] - gn_d) : 0.0f;
                f_dq2[n][e] = fmaf(f_dkt[n][e], eg, f_dq2[n][e]);
                f_dkt[n][e] = 0.0f;
              }
            }
          }
        }
        warp_mma_nn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_dAkk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_nn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_dAkk, s_p2_sub1, wm * 16, k_col_base, lane);
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r_abs = 32 + rr[rh];
              const bool vr = (r_abs < valid_rows);
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int e = rh * 2 + j;
                const int k_i = k_col_base + n * 8 + mma_c_off + j;
                const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(32, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
                const float eg = vr ? fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, k_i)] - gn_d) : 0.0f;
                f_dk2[n][e] = fmaf(f_dkt[n][e], eg, f_dk2[n][e]);
                f_dkt[n][e] = 0.0f;
              }
            }
          }
        }
        __syncthreads();

        // Early-emit dq and db for rows 32..63
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r = rr[rh];
              const int r_abs = 32 + r;
              const bool vr = (r_abs < valid_rows);
              const int k_c = k_col_base + n * 8 + mma_c_off;
              const int idx = swz_k_idx<K_DIM>(r, k_c);
              uint32_t q_u32 = 0u, k_u32 = 0u, b_u32 = 0u;
              if (vr) {
                const int64_t off_k = (t0 + r_abs) * hk_stride + k_c;
                const int s_abs_idx = swz_k_idx<K_DIM>(r_abs, k_c);
                q_u32 = kCacheQInDo
                    ? (*reinterpret_cast<const uint32_t*>(s_p2_q_all + s_abs_idx))
                    : (*reinterpret_cast<const uint32_t*>(q_base + off_k));
                k_u32 = kCacheKInDo
                    ? (*reinterpret_cast<const uint32_t*>(s_p2_k_all + s_abs_idx))
                    : (*reinterpret_cast<const uint32_t*>(k_base + off_k));
                const __nv_bfloat16* const b_ptr = b_head_base + (t0 + r_abs) * b_stride_t + k_c;
                b_u32 = b_aligned16 ? (*reinterpret_cast<const uint32_t*>(b_ptr)) : pack_bf16x2(b_ptr[0], b_ptr[1]);
              }
              const float2 q_f2 = bf16x2_u32_to_f32x2(q_u32);
              const float2 k_f2 = bf16x2_u32_to_f32x2(k_u32);
              const float2 b_f2 = bf16x2_u32_to_f32x2(b_u32);
              const float2 r_dq_f2 = bf16x2_u32_to_f32x2(u_dq[1][n][rh]);
              const float2 r_dw_f2 = bf16x2_u32_to_f32x2(u_dw[1][n][rh]);
              const float q_arr[2] = {q_f2.x, q_f2.y};
              const float k_arr[2] = {k_f2.x, k_f2.y};
              const float b_arr[2] = {b_f2.x, b_f2.y};
              const float r_dq_arr[2] = {r_dq_f2.x, r_dq_f2.y};
              const float r_dw_arr[2] = {r_dw_f2.x, r_dw_f2.y};
              float dq_pair[2], db_pair[2];
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int e = rh * 2 + j;
                const int k_i = k_c + j;
                const float gk_exp = fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, k_i)]);
                const float q_f = q_arr[j];
                const float k_f = k_arr[j];
                float b_f = b_arr[j];
                if (fuse_b_sig) {
                  b_f = b_scale * fast_sigmoid(b_f);
                }
                const float dq_final = fmaf(r_dq_arr[j], gk_exp * scale, f_dq2[n][e]);
                const float dk_comb = fmaf(r_dw_arr[j], gk_exp, f_dk2[n][e]);
                float db_o = dk_comb * k_f;
                if (fuse_b_sig) {
                  db_o = db_o * b_f * (1.0f - b_f * inv_b_scale);
                }
                const float dk_l = dk_comb * b_f;
                dq_pair[j] = dq_final;
                db_pair[j] = db_o;
                f_dk2[n][e] = dk_l;
                f_dq2[n][e] = vr ? (q_f * dq_final + dk_l * k_f) : 0.0f;
              }
              *reinterpret_cast<uint32_t*>(s_p2_sub0 + idx) = f32x2_to_bf16x2_u32(dq_pair[0], dq_pair[1]);
              *reinterpret_cast<uint32_t*>(s_p2_sub1 + idx) = f32x2_to_bf16x2_u32(db_pair[0], db_pair[1]);
            }
          }
        }
        __syncthreads();
        {
          const int sub_valid_1 = max(0, min(32, valid_rows - 32));
          const int64_t sub_off_1 = (t0 + 32) * outk_stride;
          store_swz_32xK_to_gmem<K_DIM>(dq_base + sub_off_1, s_p2_sub0, outk_stride, sub_valid_1, tid);
          store_swz_32xK_to_gmem<K_DIM>(db_base + sub_off_1, s_p2_sub1, outk_stride, sub_valid_1, tid);
        }
        __syncthreads();

        // Diagonal dkt (block 2)
        int c_step_c_k = k_col_base;
        int c_step_c_r0 = mma_r0;
        asm volatile("" : "+r"(c_step_c_k), "+r"(c_step_c_r0));
        {
          constexpr int kChunksPerRow = K_DIM / 8;
          constexpr int kTotalChunks = 32 * kChunksPerRow;
          if (tid < kTotalChunks) {
            const int r = tid / kChunksPerRow;
            const int c_k = (tid % kChunksPerRow) * 8;
            const int r_abs = 32 + r;
            const bool vr = (r_abs < valid_rows);
            const int dst_off = swz_k_idx<K_DIM>(r, c_k);
            if (vr) {
              const uint4 q_raw = kCacheQInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_q_all + swz_k_idx<K_DIM>(r_abs, c_k)))
                  : (*reinterpret_cast<const uint4*>(q_base + (t0 + r_abs) * hk_stride + c_k));
              const uint32_t q_w[4] = {q_raw.x, q_raw.y, q_raw.z, q_raw.w};
#pragma unroll
              for (int j2 = 0; j2 < 4; ++j2) {
                const float2 qf = bf16x2_u32_to_f32x2(q_w[j2]);
                const int j0 = j2 * 2, j1 = j0 + 1;
                const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c_k + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j0)]);
                const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c_k + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j1)]);
                const float f0 = qf.x * fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c_k + j0)] - gn0);
                const float f1 = qf.y * fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c_k + j1)] - gn1);
                const __nv_bfloat16 h0 = __float2bfloat16(f0);
                const __nv_bfloat16 h1 = __float2bfloat16(f1);
                *reinterpret_cast<uint32_t*>(s_p2_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
                *reinterpret_cast<uint32_t*>(s_p2_sub1 + dst_off + j0) =
                    f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
              }
            } else {
              *reinterpret_cast<uint4*>(s_p2_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(s_p2_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncthreads();
        warp_mma_tn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_dAqk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_tn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_dAqk, s_p2_sub1, wm * 16, k_col_base, lane);
        __syncthreads();

        {
          constexpr int kChunksPerRow = K_DIM / 8;
          constexpr int kTotalChunks = 32 * kChunksPerRow;
          if (tid < kTotalChunks) {
            const int r = tid / kChunksPerRow;
            const int c_k = (tid % kChunksPerRow) * 8;
            const int r_abs = 32 + r;
            const bool vr = (r_abs < valid_rows);
            const int dst_off = swz_k_idx<K_DIM>(r, c_k);
            if (vr) {
              const uint4 k_raw = kCacheKInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_k_all + swz_k_idx<K_DIM>(r_abs, c_k)))
                  : (*reinterpret_cast<const uint4*>(k_base + (t0 + r_abs) * hk_stride + c_k));
              const uint32_t k_w[4] = {k_raw.x, k_raw.y, k_raw.z, k_raw.w};
              const __nv_bfloat16* const b_ptr = b_head_base + (t0 + r_abs) * b_stride_t + c_k;
              uint32_t b_w[4];
              if (b_aligned16) {
                const uint4 b_raw = *reinterpret_cast<const uint4*>(b_ptr);
                b_w[0] = b_raw.x;
                b_w[1] = b_raw.y;
                b_w[2] = b_raw.z;
                b_w[3] = b_raw.w;
              } else {
                b_w[0] = pack_bf16x2(b_ptr[0], b_ptr[1]);
                b_w[1] = pack_bf16x2(b_ptr[2], b_ptr[3]);
                b_w[2] = pack_bf16x2(b_ptr[4], b_ptr[5]);
                b_w[3] = pack_bf16x2(b_ptr[6], b_ptr[7]);
              }
#pragma unroll
              for (int j2 = 0; j2 < 4; ++j2) {
                const float2 kf = bf16x2_u32_to_f32x2(k_w[j2]);
                const float2 bf = bf16x2_u32_to_f32x2(b_w[j2]);
                const int j0 = j2 * 2, j1 = j0 + 1;
                float b0 = bf.x;
                float b1 = bf.y;
                if (fuse_b_sig) {
                  b0 = b_scale * fast_sigmoid(b0);
                  b1 = b_scale * fast_sigmoid(b1);
                }
                const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c_k + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j0)]);
                const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c_k + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j1)]);
                const float f0 = (kf.x * b0) * fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c_k + j0)] - gn0);
                const float f1 = (kf.y * b1) * fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c_k + j1)] - gn1);
                const __nv_bfloat16 h0 = __float2bfloat16(f0);
                const __nv_bfloat16 h1 = __float2bfloat16(f1);
                *reinterpret_cast<uint32_t*>(s_p2_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
                *reinterpret_cast<uint32_t*>(s_p2_sub1 + dst_off + j0) =
                    f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
              }
            } else {
              *reinterpret_cast<uint4*>(s_p2_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(s_p2_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncthreads();
        warp_mma_tn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_dAkk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_tn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_dAkk, s_p2_sub1, wm * 16, k_col_base, lane);
        {
          const int rr[2] = {c_step_c_r0, c_step_c_r0 + 8};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r_abs = 32 + rr[rh];
              const bool vr = (r_abs < valid_rows);
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int k_i = c_step_c_k + n * 8 + mma_c_off + j;
                const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(32, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
                f_dkt[n][rh * 2 + j] *= vr ? fast_exp2(gn_d - s_g[swz_g_idx<K_DIM>(r_abs, k_i)]) : 0.0f;
              }
            }
          }
        }
      } else {
        // i_i == 0 (rows 0..31)
        __syncthreads();
        int tid_i0 = tid;
        asm volatile("" : "+r"(tid_i0));
        {
          constexpr int kChunksPerRow = K_DIM / 8;
          constexpr int kTotalChunks = 32 * kChunksPerRow;
          if (tid_i0 < kTotalChunks) {
            const int r = tid_i0 / kChunksPerRow;
            const int c_k = (tid_i0 % kChunksPerRow) * 8;
            const bool vr = (r < valid_rows);
            const int dst_off = swz_k_idx<K_DIM>(r, c_k);
            if (vr) {
              const uint4 q_raw = kCacheQInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_q_all + dst_off))
                  : (*reinterpret_cast<const uint4*>(q_base + (t0 + r) * hk_stride + c_k));
              const uint32_t q_w[4] = {q_raw.x, q_raw.y, q_raw.z, q_raw.w};
#pragma unroll
              for (int j2 = 0; j2 < 4; ++j2) {
                const float2 qf = bf16x2_u32_to_f32x2(q_w[j2]);
                const int j0 = j2 * 2, j1 = j0 + 1;
                const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c_k + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j0)]);
                const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c_k + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j1)]);
                const float f0 = qf.x * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c_k + j0)] - gn0);
                const float f1 = qf.y * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c_k + j1)] - gn1);
                const __nv_bfloat16 h0 = __float2bfloat16(f0);
                const __nv_bfloat16 h1 = __float2bfloat16(f1);
                *reinterpret_cast<uint32_t*>(s_p2_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
                *reinterpret_cast<uint32_t*>(s_p2_sub1 + dst_off + j0) =
                    f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
              }
            } else {
              *reinterpret_cast<uint4*>(s_p2_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(s_p2_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncthreads();
        warp_mma_tn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk0_dAqk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_tn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk0_dAqk, s_p2_sub1, wm * 16, k_col_base, lane);
        __syncthreads();

        {
          constexpr int kChunksPerRow = K_DIM / 8;
          constexpr int kTotalChunks = 32 * kChunksPerRow;
          if (tid < kTotalChunks) {
            const int r = tid / kChunksPerRow;
            const int c_k = (tid % kChunksPerRow) * 8;
            const bool vr = (r < valid_rows);
            const int dst_off = swz_k_idx<K_DIM>(r, c_k);
            if (vr) {
              const uint4 k_raw = kCacheKInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_k_all + dst_off))
                  : (*reinterpret_cast<const uint4*>(k_base + (t0 + r) * hk_stride + c_k));
              const uint32_t k_w[4] = {k_raw.x, k_raw.y, k_raw.z, k_raw.w};
              const __nv_bfloat16* const b_ptr = b_head_base + (t0 + r) * b_stride_t + c_k;
              uint32_t b_w[4];
              if (b_aligned16) {
                const uint4 b_raw = *reinterpret_cast<const uint4*>(b_ptr);
                b_w[0] = b_raw.x;
                b_w[1] = b_raw.y;
                b_w[2] = b_raw.z;
                b_w[3] = b_raw.w;
              } else {
                b_w[0] = pack_bf16x2(b_ptr[0], b_ptr[1]);
                b_w[1] = pack_bf16x2(b_ptr[2], b_ptr[3]);
                b_w[2] = pack_bf16x2(b_ptr[4], b_ptr[5]);
                b_w[3] = pack_bf16x2(b_ptr[6], b_ptr[7]);
              }
#pragma unroll
              for (int j2 = 0; j2 < 4; ++j2) {
                const float2 kf = bf16x2_u32_to_f32x2(k_w[j2]);
                const float2 bf = bf16x2_u32_to_f32x2(b_w[j2]);
                const int j0 = j2 * 2, j1 = j0 + 1;
                float b0 = bf.x;
                float b1 = bf.y;
                if (fuse_b_sig) {
                  b0 = b_scale * fast_sigmoid(b0);
                  b1 = b_scale * fast_sigmoid(b1);
                }
                const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c_k + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j0)]);
                const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c_k + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j1)]);
                const float f0 = (kf.x * b0) * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c_k + j0)] - gn0);
                const float f1 = (kf.y * b1) * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c_k + j1)] - gn1);
                const __nv_bfloat16 h0 = __float2bfloat16(f0);
                const __nv_bfloat16 h1 = __float2bfloat16(f1);
                *reinterpret_cast<uint32_t*>(s_p2_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
                *reinterpret_cast<uint32_t*>(s_p2_sub1 + dst_off + j0) =
                    f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
              }
            } else {
              *reinterpret_cast<uint4*>(s_p2_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(s_p2_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncthreads();
        warp_mma_tn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk0_dAkk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_tn_tril<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk0_dAkk, s_p2_sub1, wm * 16, k_col_base, lane);
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r = rr[rh];
              const bool vr = (r < valid_rows);
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int k_i = k_col_base + n * 8 + mma_c_off + j;
                const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(0, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
                f_dkt[n][rh * 2 + j] *= vr ? fast_exp2(gn_d - s_g[swz_g_idx<K_DIM>(r, k_i)]) : 0.0f;
              }
            }
          }
        }
        __syncthreads();

        // Upper off-diag (block 1 transposed)
        {
          constexpr int kChunksPerRow = K_DIM / 8;
          constexpr int kTotalChunks = 32 * kChunksPerRow;
          if (tid < kTotalChunks) {
            const int m = tid / kChunksPerRow;
            const int c_k = (tid % kChunksPerRow) * 8;
            const int r_abs = 32 + m;
            const bool vj = (r_abs < valid_rows);
            const int dst_off = swz_k_idx<K_DIM>(m, c_k);
            if (vj) {
              const int64_t loc_off = (t0 + r_abs) * hk_stride + c_k;
              const int s_abs_off = swz_k_idx<K_DIM>(r_abs, c_k);
              const uint4 q_raw = kCacheQInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_q_all + s_abs_off))
                  : (*reinterpret_cast<const uint4*>(q_base + loc_off));
              const uint4 k_raw = kCacheKInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_k_all + s_abs_off))
                  : (*reinterpret_cast<const uint4*>(k_base + loc_off));
              const uint32_t q_w[4] = {q_raw.x, q_raw.y, q_raw.z, q_raw.w};
              const uint32_t k_w[4] = {k_raw.x, k_raw.y, k_raw.z, k_raw.w};
              const __nv_bfloat16* const b_ptr = b_head_base + (t0 + r_abs) * b_stride_t + c_k;
              uint32_t b_w[4];
              if (b_aligned16) {
                const uint4 b_raw = *reinterpret_cast<const uint4*>(b_ptr);
                b_w[0] = b_raw.x;
                b_w[1] = b_raw.y;
                b_w[2] = b_raw.z;
                b_w[3] = b_raw.w;
              } else {
                b_w[0] = pack_bf16x2(b_ptr[0], b_ptr[1]);
                b_w[1] = pack_bf16x2(b_ptr[2], b_ptr[3]);
                b_w[2] = pack_bf16x2(b_ptr[4], b_ptr[5]);
                b_w[3] = pack_bf16x2(b_ptr[6], b_ptr[7]);
              }
#pragma unroll
              for (int j2 = 0; j2 < 4; ++j2) {
                const float2 qf = bf16x2_u32_to_f32x2(q_w[j2]);
                const float2 kf = bf16x2_u32_to_f32x2(k_w[j2]);
                const float2 bf = bf16x2_u32_to_f32x2(b_w[j2]);
                const int j0 = j2 * 2, j1 = j0 + 1;
                const float gkn0 = fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c_k + j0)] - s_g[swz_g_idx<K_DIM>(end_ri, c_k + j0)]);
                const float gkn1 = fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c_k + j1)] - s_g[swz_g_idx<K_DIM>(end_ri, c_k + j1)]);
                float b0 = bf.x;
                float b1 = bf.y;
                if (fuse_b_sig) {
                  b0 = b_scale * fast_sigmoid(b0);
                  b1 = b_scale * fast_sigmoid(b1);
                }
                *reinterpret_cast<uint32_t*>(s_p2_sub0 + dst_off + j0) =
                    f32x2_to_bf16x2_u32(qf.x * gkn0, qf.y * gkn1);
                *reinterpret_cast<uint32_t*>(s_p2_sub1 + dst_off + j0) =
                    f32x2_to_bf16x2_u32((kf.x * b0) * gkn0, (kf.y * b1) * gkn1);
              }
            } else {
              *reinterpret_cast<uint4*>(s_p2_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(s_p2_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncthreads();
        warp_mma_tn<32, K_DIM, 32, WN_K>(f_dq2, s_p2_blk1_dAqk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_tn<32, K_DIM, 32, WN_K>(f_dq2, s_p2_blk1_dAkk, s_p2_sub1, wm * 16, k_col_base, lane);
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r = rr[rh];
              const bool vr = (r < valid_rows);
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int k_i = k_col_base + n * 8 + mma_c_off + j;
                if (vr) {
                  f_dkt[n][rh * 2 + j] = fmaf(
                      f_dq2[n][rh * 2 + j],
                      fast_exp2(s_g[swz_g_idx<K_DIM>(end_ri, k_i)] - s_g[swz_g_idx<K_DIM>(r, k_i)]),
                      f_dkt[n][rh * 2 + j]);
                }
                f_dq2[n][rh * 2 + j] = 0.0f;
              }
            }
          }
        }
        __syncthreads();

        // Diagonal dq2 & dk2 (block 0)
        {
          constexpr int kChunksPerRow = K_DIM / 8;
          constexpr int kTotalChunks = 32 * kChunksPerRow;
          if (tid < kTotalChunks) {
            const int r = tid / kChunksPerRow;
            const int c_k = (tid % kChunksPerRow) * 8;
            const bool vr = (r < valid_rows);
            const int dst_off = swz_k_idx<K_DIM>(r, c_k);
            if (vr) {
              const uint4 k_raw = kCacheKInDo
                  ? (*reinterpret_cast<const uint4*>(s_p2_k_all + dst_off))
                  : (*reinterpret_cast<const uint4*>(k_base + (t0 + r) * hk_stride + c_k));
              const uint32_t k_w[4] = {k_raw.x, k_raw.y, k_raw.z, k_raw.w};
#pragma unroll
              for (int j2 = 0; j2 < 4; ++j2) {
                const float2 kf = bf16x2_u32_to_f32x2(k_w[j2]);
                const int j0 = j2 * 2, j1 = j0 + 1;
                const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c_k + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j0)]);
                const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c_k + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c_k + j1)]);
                const float f0 = kf.x * fast_exp2(gn0 - s_g[swz_g_idx<K_DIM>(r, c_k + j0)]);
                const float f1 = kf.y * fast_exp2(gn1 - s_g[swz_g_idx<K_DIM>(r, c_k + j1)]);
                const __nv_bfloat16 h0 = __float2bfloat16(f0);
                const __nv_bfloat16 h1 = __float2bfloat16(f1);
                *reinterpret_cast<uint32_t*>(s_p2_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
                *reinterpret_cast<uint32_t*>(s_p2_sub1 + dst_off + j0) =
                    f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
              }
            } else {
              *reinterpret_cast<uint4*>(s_p2_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(s_p2_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        __syncthreads();
        warp_mma_nn_tril<32, K_DIM, 32, WN_K>(f_dq2, s_p2_blk0_dAqk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_nn_tril<32, K_DIM, 32, WN_K>(f_dq2, s_p2_blk0_dAqk, s_p2_sub1, wm * 16, k_col_base, lane);
        warp_mma_nn_tril<32, K_DIM, 32, WN_K>(f_dk2, s_p2_blk0_dAkk, s_p2_sub0, wm * 16, k_col_base, lane);
        warp_mma_nn_tril<32, K_DIM, 32, WN_K>(f_dk2, s_p2_blk0_dAkk, s_p2_sub1, wm * 16, k_col_base, lane);
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r = rr[rh];
              const bool vr = (r < valid_rows);
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int e = rh * 2 + j;
                const int k_i = k_col_base + n * 8 + mma_c_off + j;
                const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(0, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
                const float eg = vr ? fast_exp2(s_g[swz_g_idx<K_DIM>(r, k_i)] - gn_d) : 0.0f;
                f_dq2[n][e] *= eg;
                f_dk2[n][e] *= eg;
              }
            }
          }
        }
      }

      // Finalize outputs & overlap g_org cp.async into dead blk tile
      __syncthreads();
      __nv_bfloat16* const s_dead_tile = (i_i == 1) ? s_p2_blk2_tile : s_p2_blk0_tile;
      const int sub_valid = max(0, min(32, valid_rows - r0));
      const int64_t sub_hk_off = (t0 + r0) * hk_stride;
      const int64_t sub_out_off = (t0 + r0) * outk_stride;
      const int last_loc_4 = max(0, valid_rows - 1);

      if (i_i == 1) {
        load_bf16_32xK_swz<K_DIM>(s_dead_tile, g_org_base + sub_hk_off, hk_stride, sub_valid, tid);
        cp_async_commit();
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r = rr[rh];
              const int r_abs = 32 + r;
              const bool vr = (r_abs < valid_rows);
              const int k_c = k_col_base + n * 8 + mma_c_off;
              const int idx = swz_k_idx<K_DIM>(r, k_c);
              uint32_t k_u32 = 0u;
              if (vr) {
                k_u32 = kCacheKInDo
                    ? (*reinterpret_cast<const uint32_t*>(s_p2_k_all + swz_k_idx<K_DIM>(r_abs, k_c)))
                    : (*reinterpret_cast<const uint32_t*>(k_base + (t0 + r_abs) * hk_stride + k_c));
              }
              const float2 k_f2 = bf16x2_u32_to_f32x2(k_u32);
              const float2 r_dk_f2 = bf16x2_u32_to_f32x2(u_dk[1][n][rh]);
              const float k_arr[2] = {k_f2.x, k_f2.y};
              const float r_dk_arr[2] = {r_dk_f2.x, r_dk_f2.y};
              float dk_pair[2];
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int e = rh * 2 + j;
                const int k_i = k_c + j;
                const float k_f = k_arr[j];
                const float dk_inter = vr
                    ? (r_dk_arr[j] * fast_exp2(s_g[swz_g_idx<K_DIM>(last_loc_4, k_i)] - s_g[swz_g_idx<K_DIM>(r_abs, k_i)]))
                    : 0.0f;
                const float dkt_v = f_dkt[n][e];
                dk_pair[j] = f_dk2[n][e] + dk_inter + dkt_v;
                f_dq2[n][e] = vr ? (f_dq2[n][e] - (dkt_v + dk_inter) * k_f) : 0.0f;
              }
              *reinterpret_cast<uint32_t*>(s_p2_sub0 + idx) = f32x2_to_bf16x2_u32(dk_pair[0], dk_pair[1]);
            }
          }
        }
        __syncthreads();
        store_swz_32xK_to_gmem<K_DIM>(dk_base + sub_out_off, s_p2_sub0, outk_stride, sub_valid, tid);
        __syncthreads();
      } else {
        {
          const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
          for (int n = 0; n < WN_K; ++n) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int r = rr[rh];
              const bool vr = (r < valid_rows);
              const int k_c = k_col_base + n * 8 + mma_c_off;
              const int idx = swz_k_idx<K_DIM>(r, k_c);
              uint32_t q_u32 = 0u, k_u32 = 0u, b_u32 = 0u;
              if (vr) {
                const int64_t off_k = (t0 + r) * hk_stride + k_c;
                q_u32 = kCacheQInDo
                    ? (*reinterpret_cast<const uint32_t*>(s_p2_q_all + idx))
                    : (*reinterpret_cast<const uint32_t*>(q_base + off_k));
                k_u32 = kCacheKInDo
                    ? (*reinterpret_cast<const uint32_t*>(s_p2_k_all + idx))
                    : (*reinterpret_cast<const uint32_t*>(k_base + off_k));
                const __nv_bfloat16* const b_ptr = b_head_base + (t0 + r) * b_stride_t + k_c;
                b_u32 = b_aligned16 ? (*reinterpret_cast<const uint32_t*>(b_ptr)) : pack_bf16x2(b_ptr[0], b_ptr[1]);
              }
              const float2 q_f2 = bf16x2_u32_to_f32x2(q_u32);
              const float2 k_f2 = bf16x2_u32_to_f32x2(k_u32);
              const float2 b_f2 = bf16x2_u32_to_f32x2(b_u32);
              const uint32_t r_dq_raw = *reinterpret_cast<const uint32_t*>(s_p2_udq0 + idx);
              const uint32_t r_dw_raw = *reinterpret_cast<const uint32_t*>(s_p2_udw0 + idx);
              uint32_t r_dk_raw;
              if constexpr (WN_K == 2) {
                const int slot = n * 2 + rh;
                r_dk_raw = (slot < kCpBwdStashDk0Slots) ? s_p2_dk0[slot * kCpBwdThreads + tid] : u_dk[0][n][rh];
              } else {
                r_dk_raw = u_dk[0][n][rh];
              }
              const float2 r_dq_f2 = bf16x2_u32_to_f32x2(r_dq_raw);
              const float2 r_dw_f2 = bf16x2_u32_to_f32x2(r_dw_raw);
              const float2 r_dk_f2 = bf16x2_u32_to_f32x2(r_dk_raw);
              const float q_arr[2] = {q_f2.x, q_f2.y};
              const float k_arr[2] = {k_f2.x, k_f2.y};
              const float b_arr[2] = {b_f2.x, b_f2.y};
              const float r_dq_arr[2] = {r_dq_f2.x, r_dq_f2.y};
              const float r_dw_arr[2] = {r_dw_f2.x, r_dw_f2.y};
              const float r_dk_arr[2] = {r_dk_f2.x, r_dk_f2.y};
              float dq_pair[2], dk_pair[2], db_pair[2];
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int e = rh * 2 + j;
                const int k_i = k_c + j;
                const float g_val = s_g[swz_g_idx<K_DIM>(r, k_i)];
                const float gk_exp = fast_exp2(g_val);
                const float q_f = q_arr[j];
                const float k_f = k_arr[j];
                float b_f = b_arr[j];
                if (fuse_b_sig) {
                  b_f = b_scale * fast_sigmoid(b_f);
                }
                const float dq_final = fmaf(r_dq_arr[j], gk_exp * scale, f_dq2[n][e]);
                const float dk_comb = fmaf(r_dw_arr[j], gk_exp, f_dk2[n][e]);
                float db_o = dk_comb * k_f;
                if (fuse_b_sig) {
                  db_o = db_o * b_f * (1.0f - b_f * inv_b_scale);
                }
                const float dk_l = dk_comb * b_f;
                const float dk_inter =
                    vr ? (r_dk_arr[j] * fast_exp2(s_g[swz_g_idx<K_DIM>(last_loc_4, k_i)] - g_val)) : 0.0f;
                const float dkt_v = f_dkt[n][e];
                dq_pair[j] = dq_final;
                dk_pair[j] = dk_l + dk_inter + dkt_v;
                db_pair[j] = db_o;
                f_dq2[n][e] = vr ? (q_f * dq_final + (dk_l - dkt_v - dk_inter) * k_f) : 0.0f;
              }
              *reinterpret_cast<uint32_t*>(s_p2_sub0 + idx) = f32x2_to_bf16x2_u32(dq_pair[0], dq_pair[1]);
              *reinterpret_cast<uint32_t*>(s_p2_sub1 + idx) = f32x2_to_bf16x2_u32(dk_pair[0], dk_pair[1]);
              *reinterpret_cast<uint32_t*>(s_dead_tile + idx) = f32x2_to_bf16x2_u32(db_pair[0], db_pair[1]);
            }
          }
        }
        __syncthreads();
        store_swz_32xK_to_gmem<K_DIM>(dq_base + sub_out_off, s_p2_sub0, outk_stride, sub_valid, tid);
        store_swz_32xK_to_gmem<K_DIM>(dk_base + sub_out_off, s_p2_sub1, outk_stride, sub_valid, tid);
        store_swz_32xK_to_gmem<K_DIM>(db_base + sub_out_off, s_dead_tile, outk_stride, sub_valid, tid);
        __syncthreads();
        load_bf16_32xK_swz<K_DIM>(s_dead_tile, g_org_base + sub_hk_off, hk_stride, sub_valid, tid);
        cp_async_commit();
      }

      // Stage f_dq2 -> s_p2_dg_buf while g_org cp.async completes, then reverse cumsum!
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int k_i = k_col_base + n * 8 + mma_c_off + j;
              const int idx = (K_DIM == 64) ? swz_f32_32x64(r, k_i) : swz_f32_32x32(r, k_i);
              s_p2_dg_buf[idx] = f_dq2[n][rh * 2 + j];
            }
          }
        }
      }
      cp_async_wait_all();
      __syncthreads();

      for (int ci = 0; ci < COLS_PER_WARP; ++ci) {
        const int k_i = warp_id * COLS_PER_WARP + ci;
        const int idx = (K_DIM == 64) ? swz_f32_32x64(lane, k_i) : swz_f32_32x32(lane, k_i);
        float suf = s_p2_dg_buf[idx];
#pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
          const float other = __shfl_down_sync(0xffffffffu, suf, delta);
          if (lane + delta < 32) suf += other;
        }
        const float sub_total = __shfl_sync(0xffffffffu, suf, 0);
        const float carry_in = __shfl_sync(0xffffffffu, (lane == 0) ? s_p2_carry[k_i] : 0.0f, 0);
        if (lane == 0) {
          s_p2_carry[k_i] = carry_in + sub_total;
        }

        const int r_abs = r0 + lane;
        const bool vr = (r_abs < valid_rows);
        float dg_o = 0.0f;
        if (vr) {
          const float dyg = suf + carry_in;
          const float gorg_raw = __bfloat162float(s_dead_tile[swz_k_idx<K_DIM>(lane, k_i)]);
          const float bias_k = has_bias
              ? load_scalar_f32(dt_bias, static_cast<int64_t>(i_h_qk) * K_DIM + k_i, dt_bias_is_fp32)
              : 0.0f;
          const float gorg = gorg_raw + bias_k;
          float da_term = 0.0f;
          if (use_lower_bound) {
            const float sig = fast_sigmoid(A_exp * gorg);
            dg_o = (dyg * (lower_bound * sig * (1.0f - sig))) * A_exp;
            da_term = dg_o * gorg;
          } else {
            const float neg_A = -A_exp;
            const float sp_v = (gorg > 20.0f) ? gorg : __logf(1.0f + __expf(gorg));
            const float yg_v = neg_A * sp_v;
            dg_o = neg_A * (dyg * fast_sigmoid(gorg));
            da_term = dyg * yg_v;
          }
          r_da_acc += da_term;
        }
        s_p2_dg_buf[idx] = dg_o;

        if (has_bias) {
          float db_sum = dg_o;
#pragma unroll
          for (int delta = 16; delta >= 1; delta >>= 1) {
            db_sum += __shfl_xor_sync(0xffffffffu, db_sum, delta);
          }
          if (lane == 0) {
            s_dbias_cta[k_i] += db_sum;
          }
        }
      }
      __syncthreads();

      // Coalesced 128-bit store of dg_org[32, K_DIM]
      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        const int tid_dg = (i_i == 1) ? tid : ((K_DIM == 64) ? (tid ^ 128) : tid);
        if (tid_dg < kTotalChunks) {
          const int r = tid_dg / kChunksPerRow;
          const int c_k = (tid_dg % kChunksPerRow) * 8;
          if (r < sub_valid) {
            auto pack_dg = [&](int j0) -> uint32_t {
              const int i0 = (K_DIM == 64) ? swz_f32_32x64(r, j0) : swz_f32_32x32(r, j0);
              const int i1 = (K_DIM == 64) ? swz_f32_32x64(r, j0 + 1) : swz_f32_32x32(r, j0 + 1);
              return f32x2_to_bf16x2_u32(s_p2_dg_buf[i0], s_p2_dg_buf[i1]);
            };
            const uint4 dg_pack = make_uint4(
                pack_dg(c_k + 0), pack_dg(c_k + 2), pack_dg(c_k + 4), pack_dg(c_k + 6));
            *reinterpret_cast<uint4*>(dg_base + sub_out_off + r * outk_stride + c_k) = dg_pack;
          }
        }
      }
    }

    // Accumulate chunk r_da_acc into CTA-level s_da_cta[0]
#pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
      r_da_acc += __shfl_xor_sync(0xffffffffu, r_da_acc, delta);
    }
    if (lane == 0) {
      s_p2_aux[warp_id] = r_da_acc;
    }
    __syncthreads();
    if (tid == 0) {
      float chunk_da = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        chunk_da += s_p2_aux[w];
      }
      s_da_cta[0] += chunk_da;
    }

    // Reload r_dh from s_dh_f32_stash for chunk c - 1 (or dh0 epilogue at c == 0)
    if (c > c_start || (has_dh0 && i_p == 0)) {
      int slot = 0;
#pragma unroll
      for (int m_k = 0; m_k < KM; ++m_k) {
#pragma unroll
        for (int n = 0; n < WN_V; ++n) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            r_dh[m_k][n][e] = s_dh_f32_stash[slot * kCpBwdThreads + tid];
            ++slot;
          }
        }
      }
    }
    __syncthreads();
  }

  // Write per-CTA dA_partial & dbias_partial once per CTA
  const int64_t cta_flat = static_cast<int64_t>(i_bh) * P_bwd + i_p;
  if (dA_partial != nullptr && tid == 0) {
    dA_partial[cta_flat] = s_da_cta[0];
  }
  if (has_bias && dbias_partial != nullptr && tid < K_DIM) {
    dbias_partial[cta_flat * K_DIM + tid] = s_dbias_cta[tid];
  }

  // Write dh0 [B, HV, K, V] ONLY when p == 0 at the end of c == 0
  if (has_dh0 && i_p == 0) {
    float* const dh0_f = dh0 + static_cast<int64_t>(i_bh) * state_kv_stride;
    const int c_off = (lane & 3) << 1;
    const int v_col_base = wn * V_PER_WN;
#pragma unroll
    for (int m_k = 0; m_k < KM; ++m_k) {
      const int r0 = m_k * 32 + wm * 16 + (lane >> 2);
      const int r1 = r0 + 8;
#pragma unroll
      for (int n = 0; n < WN_V; ++n) {
        const int col = v_col_base + n * 8 + c_off;
        *reinterpret_cast<float2*>(dh0_f + static_cast<int64_t>(r0) * V + col) =
            make_float2(r_dh[m_k][n][0], r_dh[m_k][n][1]);
        *reinterpret_cast<float2*>(dh0_f + static_cast<int64_t>(r1) * V + col) =
            make_float2(r_dh[m_k][n][2], r_dh[m_k][n][3]);
      }
    }
  }
}

// ============================================================================
// Deterministic Tail Reduction Kernel: (dA_partial, dbias_partial) -> (dA_log_f32, dt_bias_f32)
// Handles GQA (HV >= H) cleanly with zero atomicAdd non-determinism.
// Grid: H + (has_bias ? H : 0), Block: 128 threads
// ============================================================================
__global__ __launch_bounds__(128, 2)
void gdn2_bwd_cp_reduce_da_dbias_kernel(
    const float* __restrict__ dA_partial,
    const float* __restrict__ dbias_partial,
    float* __restrict__ dA_log_f32,
    float* __restrict__ dt_bias_f32,
    int B,
    int H,
    int HV,
    int K,
    int P_bwd,
    bool has_da,
    bool has_bias) {
  alignas(16) __shared__ float s_warp_red[4];
  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int gqa_ratio = HV / H;

  if (bid < H) {
    if (!has_da) {
      return;
    }
    const int h = bid;
    const int64_t total_items = static_cast<int64_t>(B) * gqa_ratio * P_bwd;
    float sum = 0.0f;
    for (int64_t idx = tid; idx < total_items; idx += blockDim.x) {
      const int64_t p = idx % P_bwd;
      const int64_t tmp = idx / P_bwd;
      const int64_t g = tmp % gqa_ratio;
      const int64_t b_idx = tmp / gqa_ratio;
      const int64_t hv = static_cast<int64_t>(h) * gqa_ratio + g;
      const int64_t bh = b_idx * HV + hv;
      sum += dA_partial[bh * P_bwd + p];
    }
#pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, delta);
    }
    if ((tid & 31) == 0) {
      s_warp_red[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid == 0) {
      const float total = s_warp_red[0] + s_warp_red[1] + s_warp_red[2] + s_warp_red[3];
      dA_log_f32[h] = total;
    }
  } else if (has_bias) {
    const int h = bid - H;
    if (tid < K) {
      float sum = 0.0f;
      for (int b_idx = 0; b_idx < B; ++b_idx) {
        for (int g = 0; g < gqa_ratio; ++g) {
          const int64_t hv = static_cast<int64_t>(h) * gqa_ratio + g;
          const int64_t bh = static_cast<int64_t>(b_idx) * HV + hv;
          for (int p = 0; p < P_bwd; ++p) {
            sum += dbias_partial[(bh * P_bwd + p) * K + tid];
          }
        }
      }
      dt_bias_f32[static_cast<int64_t>(h) * K + tid] = sum;
    }
  }
}

template <int K_DIM, int NV>
void dispatch_bwd_cp_fused_kernel(
    const __nv_bfloat16* qg,
    const __nv_bfloat16* kg,
    const __nv_bfloat16* w_wy,
    const void* g_last,
    const __nv_bfloat16* Aqk,
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* b,
    int64_t b_stride_b,
    int64_t b_stride_t,
    const __nv_bfloat16* w_gate,
    int64_t w_stride_b,
    int64_t w_stride_t,
    const __nv_bfloat16* g_org,
    const __nv_bfloat16* Akk,
    const __nv_bfloat16* h,
    const __nv_bfloat16* do_ptr,
    const void* A_log,
    const void* dt_bias,
    const void* dh_init_cp,
    const int16_t* bwd_win_len,
    const uint8_t* head_has_weak_bwd,
    __nv_bfloat16* dq,
    __nv_bfloat16* dk,
    __nv_bfloat16* dv_out,
    __nv_bfloat16* db,
    __nv_bfloat16* dw_gate,
    __nv_bfloat16* dg_org,
    float* dh0,
    float* dA_partial,
    float* dbias_partial,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int P_bwd,
    float scale,
    float lower_bound,
    float b_scale,
    float inv_b_scale,
    uint32_t flags,
    cudaStream_t stream) {
  constexpr int smem_bytes = compute_bwd_cp_fused_smem_bytes(K_DIM, NV);
  static_assert(smem_bytes <= 98816, "Dynamic SMEM exceeds sm_120a 98,816 B limit");

  static std::atomic<uint64_t> configured_dev_mask{0};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    dev = 0;
  }
  const uint64_t bit = (dev < 64) ? (1ULL << dev) : 0ULL;
  if (bit == 0ULL || (configured_dev_mask.load(std::memory_order_relaxed) & bit) == 0ULL) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        gdn2_bwd_cp_fused_kernel<K_DIM, NV>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes));
    if (bit != 0ULL) {
      configured_dev_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }

  const dim3 grid(static_cast<unsigned int>(P_bwd), static_cast<unsigned int>(B * HV));
  const dim3 block(kCpBwdThreads);
  gdn2_bwd_cp_fused_kernel<K_DIM, NV><<<grid, block, smem_bytes, stream>>>(
      qg, kg, w_wy, g_last, Aqk,
      q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
      g_org, Akk, h, do_ptr, A_log, dt_bias,
      dh_init_cp, bwd_win_len, head_has_weak_bwd,
      dq, dk, dv_out, db, dw_gate, dg_org, dh0,
      dA_partial, dbias_partial,
      B, T, NT, H, HV, P_bwd,
      scale, lower_bound, b_scale, inv_b_scale, flags);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void launch_bwd_cp_fused(
    const __nv_bfloat16* qg,
    const __nv_bfloat16* kg,
    const __nv_bfloat16* w_wy,
    const void* g_last,
    bool g_last_is_fp32,
    bool gk_is_last_only,
    bool g_last_has_hv,
    const __nv_bfloat16* Aqk,
    bool aqk_has_hv,
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* b,
    int64_t b_stride_b,
    int64_t b_stride_t,
    const __nv_bfloat16* w_gate,
    int64_t w_stride_b,
    int64_t w_stride_t,
    const __nv_bfloat16* g_org,
    const __nv_bfloat16* Akk,
    bool akk_has_hv,
    const __nv_bfloat16* h,
    const __nv_bfloat16* do_ptr,
    const void* A_log,
    bool a_log_is_fp32,
    const void* dt_bias,
    bool dt_bias_is_fp32,
    const void* dh_init_cp,
    bool dh_init_is_fp32,
    const int16_t* bwd_win_len,
    const uint8_t* head_has_weak_bwd,
    __nv_bfloat16* dq,
    __nv_bfloat16* dk,
    __nv_bfloat16* dv_out,
    __nv_bfloat16* db,
    __nv_bfloat16* dw_gate,
    __nv_bfloat16* dg_org,
    float* dh0,
    float* dA_partial,
    float* dbias_partial,
    float* dA_log_f32,
    float* dt_bias_f32,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P_bwd,
    float scale,
    bool use_lower_bound,
    float lower_bound,
    float b_scale,
    bool fuse_bw_sigmoid,
    bool fuse_w_sigmoid,
    cudaStream_t stream) {
  TORCH_CHECK(K == 32 || K == 64, "gdn2_bwd_cp_fused requires K in {32, 64}, got ", K);
  TORCH_CHECK(V >= 32 && V <= 128 && (V % 32) == 0, "gdn2_bwd_cp_fused requires V in {32, 64, 96, 128}, got ", V);
  TORCH_CHECK(B > 0 && T > 0 && NT > 0 && H > 0 && HV >= H && (HV % H) == 0 && P_bwd > 0,
              "Invalid dimensions for gdn2_bwd_cp_fused");

  const bool b_aligned16 =
      ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) &&
      ((b_stride_b & 7) == 0) &&
      ((b_stride_t & 7) == 0);
  const bool w_aligned16 =
      ((reinterpret_cast<uintptr_t>(w_gate) & 15u) == 0u) &&
      ((w_stride_b & 7) == 0) &&
      ((w_stride_t & 7) == 0);

  const uint32_t flags =
      (gk_is_last_only ? kCpBwdFlagGkLastOnly : 0u) |
      (g_last_is_fp32 ? kCpBwdFlagGkFp32 : 0u) |
      (g_last_has_hv ? kCpBwdFlagGkHasHv : 0u) |
      (aqk_has_hv ? kCpBwdFlagAqkHasHv : 0u) |
      (akk_has_hv ? kCpBwdFlagAkkHasHv : 0u) |
      (a_log_is_fp32 ? kCpBwdFlagALogFp32 : 0u) |
      (dt_bias_is_fp32 ? kCpBwdFlagBiasFp32 : 0u) |
      ((dt_bias != nullptr) ? kCpBwdFlagHasBias : 0u) |
      (use_lower_bound ? kCpBwdFlagLowerBound : 0u) |
      (fuse_bw_sigmoid ? kCpBwdFlagFuseBSig : 0u) |
      (fuse_w_sigmoid ? kCpBwdFlagFuseWSig : 0u) |
      ((dh_init_cp != nullptr) ? kCpBwdFlagHasDhInit : 0u) |
      (dh_init_is_fp32 ? kCpBwdFlagDhInitFp32 : 0u) |
      ((bwd_win_len != nullptr && head_has_weak_bwd != nullptr) ? kCpBwdFlagHasWinLen : 0u) |
      ((dh0 != nullptr) ? kCpBwdFlagHasDh0 : 0u) |
      (b_aligned16 ? kCpBwdFlagBAligned16 : 0u) |
      (w_aligned16 ? kCpBwdFlagWAligned16 : 0u);

  const float inv_b_scale = (b_scale == 0.0f) ? 0.0f : (1.0f / b_scale);

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    dev = 0;
  }
  const int64_t num_ctas = static_cast<int64_t>(P_bwd) * B * HV;
  at::Tensor da_tmp_tensor;
  at::Tensor dbias_tmp_tensor;
  float* eff_dA_partial = dA_partial;
  float* eff_dbias_partial = dbias_partial;
  if (eff_dA_partial == nullptr && dA_log_f32 != nullptr) {
    da_tmp_tensor = at::empty(
        {num_ctas},
        at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, static_cast<at::DeviceIndex>(dev)));
    eff_dA_partial = da_tmp_tensor.data_ptr<float>();
  }
  if (eff_dbias_partial == nullptr && dt_bias != nullptr && dt_bias_f32 != nullptr) {
    dbias_tmp_tensor = at::empty(
        {num_ctas, K},
        at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, static_cast<at::DeviceIndex>(dev)));
    eff_dbias_partial = dbias_tmp_tensor.data_ptr<float>();
  }

  const int nv = V / kCpBwdBV;
  if (K == 64) {
    if (nv == 4) {
      dispatch_bwd_cp_fused_kernel<64, 4>(
          qg, kg, w_wy, g_last, Aqk,
          q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
          g_org, Akk, h, do_ptr, A_log, dt_bias,
          dh_init_cp, bwd_win_len, head_has_weak_bwd,
          dq, dk, dv_out, db, dw_gate, dg_org, dh0,
          eff_dA_partial, eff_dbias_partial,
          B, T, NT, H, HV, P_bwd,
          scale, lower_bound, b_scale, inv_b_scale, flags, stream);
    } else if (nv == 2) {
      dispatch_bwd_cp_fused_kernel<64, 2>(
          qg, kg, w_wy, g_last, Aqk,
          q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
          g_org, Akk, h, do_ptr, A_log, dt_bias,
          dh_init_cp, bwd_win_len, head_has_weak_bwd,
          dq, dk, dv_out, db, dw_gate, dg_org, dh0,
          eff_dA_partial, eff_dbias_partial,
          B, T, NT, H, HV, P_bwd,
          scale, lower_bound, b_scale, inv_b_scale, flags, stream);
    } else if (nv == 3) {
      dispatch_bwd_cp_fused_kernel<64, 3>(
          qg, kg, w_wy, g_last, Aqk,
          q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
          g_org, Akk, h, do_ptr, A_log, dt_bias,
          dh_init_cp, bwd_win_len, head_has_weak_bwd,
          dq, dk, dv_out, db, dw_gate, dg_org, dh0,
          eff_dA_partial, eff_dbias_partial,
          B, T, NT, H, HV, P_bwd,
          scale, lower_bound, b_scale, inv_b_scale, flags, stream);
    } else {
      dispatch_bwd_cp_fused_kernel<64, 1>(
          qg, kg, w_wy, g_last, Aqk,
          q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
          g_org, Akk, h, do_ptr, A_log, dt_bias,
          dh_init_cp, bwd_win_len, head_has_weak_bwd,
          dq, dk, dv_out, db, dw_gate, dg_org, dh0,
          eff_dA_partial, eff_dbias_partial,
          B, T, NT, H, HV, P_bwd,
          scale, lower_bound, b_scale, inv_b_scale, flags, stream);
    }
  } else {
    if (nv == 4) {
      dispatch_bwd_cp_fused_kernel<32, 4>(
          qg, kg, w_wy, g_last, Aqk,
          q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
          g_org, Akk, h, do_ptr, A_log, dt_bias,
          dh_init_cp, bwd_win_len, head_has_weak_bwd,
          dq, dk, dv_out, db, dw_gate, dg_org, dh0,
          eff_dA_partial, eff_dbias_partial,
          B, T, NT, H, HV, P_bwd,
          scale, lower_bound, b_scale, inv_b_scale, flags, stream);
    } else if (nv == 2) {
      dispatch_bwd_cp_fused_kernel<32, 2>(
          qg, kg, w_wy, g_last, Aqk,
          q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
          g_org, Akk, h, do_ptr, A_log, dt_bias,
          dh_init_cp, bwd_win_len, head_has_weak_bwd,
          dq, dk, dv_out, db, dw_gate, dg_org, dh0,
          eff_dA_partial, eff_dbias_partial,
          B, T, NT, H, HV, P_bwd,
          scale, lower_bound, b_scale, inv_b_scale, flags, stream);
    } else if (nv == 3) {
      dispatch_bwd_cp_fused_kernel<32, 3>(
          qg, kg, w_wy, g_last, Aqk,
          q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
          g_org, Akk, h, do_ptr, A_log, dt_bias,
          dh_init_cp, bwd_win_len, head_has_weak_bwd,
          dq, dk, dv_out, db, dw_gate, dg_org, dh0,
          eff_dA_partial, eff_dbias_partial,
          B, T, NT, H, HV, P_bwd,
          scale, lower_bound, b_scale, inv_b_scale, flags, stream);
    } else {
      dispatch_bwd_cp_fused_kernel<32, 1>(
          qg, kg, w_wy, g_last, Aqk,
          q, k, v, b, b_stride_b, b_stride_t, w_gate, w_stride_b, w_stride_t,
          g_org, Akk, h, do_ptr, A_log, dt_bias,
          dh_init_cp, bwd_win_len, head_has_weak_bwd,
          dq, dk, dv_out, db, dw_gate, dg_org, dh0,
          eff_dA_partial, eff_dbias_partial,
          B, T, NT, H, HV, P_bwd,
          scale, lower_bound, b_scale, inv_b_scale, flags, stream);
    }
  }

  const bool has_da = (dA_log_f32 != nullptr && eff_dA_partial != nullptr);
  const bool has_bias = (dt_bias != nullptr && dt_bias_f32 != nullptr && eff_dbias_partial != nullptr);
  if (has_da || has_bias) {
    const dim3 red_grid(static_cast<unsigned int>(has_bias ? (2 * H) : H));
    const dim3 red_block(128);
    gdn2_bwd_cp_reduce_da_dbias_kernel<<<red_grid, red_block, 0, stream>>>(
        eff_dA_partial,
        eff_dbias_partial,
        dA_log_f32,
        dt_bias_f32,
        B,
        H,
        HV,
        K,
        P_bwd,
        has_da,
        has_bias);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

}  // namespace gdn2_cuda
