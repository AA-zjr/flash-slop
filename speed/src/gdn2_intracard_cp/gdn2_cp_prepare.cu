#include "gdn2_intracard_cp.h"

#include <c10/cuda/CUDAException.h>
#include <cmath>

namespace gdn2_cp {
namespace {

__device__ __forceinline__ float load_gk_elem(
    const float* __restrict__ gk,
    int b,
    int c,
    int hv,
    int k_idx,
    int T,
    int NT,
    int HV,
    int K,
    bool gk_is_last_only) {
  if (gk_is_last_only) {
    return gk[((static_cast<int64_t>(b) * NT + c) * HV + hv) * K + k_idx];
  }
  const int last_t = min((c + 1) * kChunkSize, T) - 1;
  return gk[((static_cast<int64_t>(b) * T + last_t) * HV + hv) * K + k_idx];
}

__device__ __forceinline__ void mma_m16n8k16_bf16_pair(
    float d0[4],
    float d1[4],
    const uint32_t a[4],
    const uint32_t b[4],
    const float c0[4],
    const float c1[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d0[0]), "=f"(d0[1]), "=f"(d0[2]), "=f"(d0[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c0[0]), "f"(c0[1]), "f"(c0[2]), "f"(c0[3]));
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d1[0]), "=f"(d1[1]), "=f"(d1[2]), "=f"(d1[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[2]), "r"(b[3]),
        "f"(c1[0]), "f"(c1[1]), "f"(c1[2]), "f"(c1[3]));
}

// Swizzled asynchronous 128-bit (8xBF16) loaders for zero-bank-conflict SMEM layouts.
__device__ __forceinline__ void cp_async_load_64x64_128t_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_base,
    int64_t t_stride_bf16,
    int t0,
    int T,
    int K,
    int local_tid) {
  const int k_vecs = K >> 3;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = local_tid + it * kThreadsPerBlock;
    const int rt = idx >> 3;
    const int vk = idx & 7;
    const int t_abs = t0 + rt;
    const bool valid = (t_abs < T) && (vk < k_vecs);
    const __nv_bfloat16* src = valid ? (g_base + static_cast<int64_t>(t_abs) * t_stride_bf16 + (vk << 3)) : g_base;
    cp_async_cg_16_pred(&s_dst[swz_bf16_64(rt, vk << 3)], src, valid);
  }
}

__device__ __forceinline__ void cp_async_load_64x64_256t_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_base,
    int64_t t_stride_bf16,
    int t0,
    int T,
    int K,
    int tid) {
  const int k_vecs = K >> 3;
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * kFusedThreadsPerBlock;
    const int rt = idx >> 3;
    const int vk = idx & 7;
    const int t_abs = t0 + rt;
    const bool valid = (t_abs < T) && (vk < k_vecs);
    const __nv_bfloat16* src = valid ? (g_base + static_cast<int64_t>(t_abs) * t_stride_bf16 + (vk << 3)) : g_base;
    cp_async_cg_16_pred(&s_dst[swz_bf16_64(rt, vk << 3)], src, valid);
  }
}

__device__ __forceinline__ void cp_async_load_64x32_128t_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_base,
    int64_t t_stride_bf16,
    int t0,
    int T,
    int v_base,
    int V,
    int local_tid) {
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = local_tid + it * kThreadsPerBlock;
    const int rt = idx >> 2;
    const int vv = idx & 3;
    const int t_abs = t0 + rt;
    const int v_abs = v_base + (vv << 3);
    const bool valid = (t_abs < T) && (v_abs < V);
    const __nv_bfloat16* src = valid ? (g_base + static_cast<int64_t>(t_abs) * t_stride_bf16 + v_abs) : g_base;
    cp_async_cg_16_pred(&s_dst[swz_bf16_32(rt, vv << 3)], src, valid);
  }
}

__device__ __forceinline__ void cp_async_load_64x32_256t_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_base,
    int64_t t_stride_bf16,
    int t0,
    int T,
    int v_base,
    int V,
    int tid) {
  const int rt = tid >> 2;
  const int vv = tid & 3;
  const int t_abs = t0 + rt;
  const int v_abs = v_base + (vv << 3);
  const bool valid = (t_abs < T) && (v_abs < V);
  const __nv_bfloat16* src = valid ? (g_base + static_cast<int64_t>(t_abs) * t_stride_bf16 + v_abs) : g_base;
  cp_async_cg_16_pred(&s_dst[swz_bf16_32(rt, vv << 3)], src, valid);
}

__device__ __forceinline__ void cp_async_load_gk_16t(
    float* __restrict__ s_gk_dst,
    const float* __restrict__ gk,
    int b,
    int c,
    int hv,
    int T,
    int NT,
    int HV,
    int K,
    bool gk_is_last_only,
    int local_tid) {
  if (local_tid < 16) {
    const int k_idx = local_tid << 2;
    const bool valid = (k_idx < K);
    const float* gk_row = gk_is_last_only
        ? (gk + ((static_cast<int64_t>(b) * NT + c) * HV + hv) * K)
        : (gk + ((static_cast<int64_t>(b) * T + (min((c + 1) * kChunkSize, T) - 1)) * HV + hv) * K);
    const float* src = valid ? (gk_row + k_idx) : gk_row;
    cp_async_cg_16_pred(&s_gk_dst[k_idx], src, valid);
  }
}

// Swizzled Tensor Core GEMMs (zero bank conflicts via XOR swizzle).
// C[16x16] += A[16x64] @ B[64x16] where A uses swz_bf16_64 and B uses swz_bf16_32 at b_col_base.
__device__ __forceinline__ void warp_gemm_nn_16x16x64_swz_64x32(
    float acc[2][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int row_base,
    int b_col_base,
    int lane) {
  const int a_row = row_base + (lane & 15);
  const int a_col_off = (lane >> 4) << 3;
  const int b_row_off = lane & 15;
  const int b_col_off = b_col_base + ((lane >> 4) << 3);

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4(a, smem_u32addr(&s_A[swz_bf16_64(a_row, kk + a_col_off)]));

    uint32_t b[4];
    ldmatrix_x4_trans(b, smem_u32addr(&s_B[swz_bf16_32(kk + b_row_off, b_col_off)]));

    mma_m16n8k16_bf16_pair(acc[0], acc[1], a, b, acc[0], acc[1]);
  }
}

// C[16x16] += A_orig^T[16x64] @ B[64x16] where A_orig uses swz_bf16_64 and B uses swz_bf16_32.
__device__ __forceinline__ void warp_gemm_tn_16x16x64_swz_64x32(
    float acc[2][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B,
    int row_base,
    int b_col_base,
    int lane) {
  const int t_off = ((lane & 16) >> 1) + (lane & 7);
  const int k_col = row_base + (lane & 8);
  const int b_row_off = lane & 15;
  const int b_col_off = b_col_base + ((lane >> 4) << 3);

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4_trans(a, smem_u32addr(&s_A_orig[swz_bf16_64(kk + t_off, k_col)]));

    uint32_t b[4];
    ldmatrix_x4_trans(b, smem_u32addr(&s_B[swz_bf16_32(kk + b_row_off, b_col_off)]));

    mma_m16n8k16_bf16_pair(acc[0], acc[1], a, b, acc[0], acc[1]);
  }
}

// C[16x16] += A[16x64] @ B[64x16] where A uses swz_bf16_64 and B uses swz_bf16_16.
__device__ __forceinline__ void warp_gemm_nn_16x16x64_swz_64x16(
    float acc[2][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int row_base,
    int lane) {
  const int a_row = row_base + (lane & 15);
  const int a_col_off = (lane >> 4) << 3;
  const int b_row_off = lane & 15;
  const int b_col_off = (lane >> 4) << 3;

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4(a, smem_u32addr(&s_A[swz_bf16_64(a_row, kk + a_col_off)]));

    uint32_t b[4];
    ldmatrix_x4_trans(b, smem_u32addr(&s_B[swz_bf16_16(kk + b_row_off, b_col_off)]));

    mma_m16n8k16_bf16_pair(acc[0], acc[1], a, b, acc[0], acc[1]);
  }
}

// C[16x16] += A_orig^T[16x64] @ B[64x16] where A_orig uses swz_bf16_64 and B uses swz_bf16_16.
__device__ __forceinline__ void warp_gemm_tn_16x16x64_swz_64x16(
    float acc[2][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B,
    int row_base,
    int lane) {
  const int t_off = ((lane & 16) >> 1) + (lane & 7);
  const int k_col = row_base + (lane & 8);
  const int b_row_off = lane & 15;
  const int b_col_off = (lane >> 4) << 3;

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4_trans(a, smem_u32addr(&s_A_orig[swz_bf16_64(kk + t_off, k_col)]));

    uint32_t b[4];
    ldmatrix_x4_trans(b, smem_u32addr(&s_B[swz_bf16_16(kk + b_row_off, b_col_off)]));

    mma_m16n8k16_bf16_pair(acc[0], acc[1], a, b, acc[0], acc[1]);
  }
}

// C[16x32] += A_orig^T[16x64] @ B[64x32] operating directly on 4 row-vectors (zero temp copy).
__device__ __forceinline__ void warp_gemm_tn_16x32x64_swz_4x4(
    float acc0[4],
    float acc1[4],
    float acc2[4],
    float acc3[4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B,
    int row_base,
    int lane) {
  const int t_off = ((lane & 16) >> 1) + (lane & 7);
  const int k_col = row_base + (lane & 8);
  const int b_row_off = lane & 15;
  const int b_col_off = (lane >> 4) << 3;

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4_trans(a, smem_u32addr(&s_A_orig[swz_bf16_64(kk + t_off, k_col)]));

    uint32_t b[4];
    ldmatrix_x4_trans(b, smem_u32addr(&s_B[swz_bf16_32(kk + b_row_off, 0 + b_col_off)]));
    mma_m16n8k16_bf16_pair(acc0, acc1, a, b, acc0, acc1);

    ldmatrix_x4_trans(b, smem_u32addr(&s_B[swz_bf16_32(kk + b_row_off, 16 + b_col_off)]));
    mma_m16n8k16_bf16_pair(acc2, acc3, a, b, acc2, acc3);
  }
}

__device__ __forceinline__ void store_warp_16x16_to_smem_bf16_swz_32(
    __nv_bfloat16* __restrict__ s_out,
    const float acc[2][4],
    int row_base,
    int col_base,
    int group,
    int t4) {
  const int r0 = row_base + group;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int nj = 0; nj < 2; ++nj) {
    const int c0 = col_base + nj * 8 + 2 * t4;
    *reinterpret_cast<__nv_bfloat162*>(&s_out[swz_bf16_32(r0, c0)]) =
        __floats2bfloat162_rn(acc[nj][0], acc[nj][1]);
    *reinterpret_cast<__nv_bfloat162*>(&s_out[swz_bf16_32(r1, c0)]) =
        __floats2bfloat162_rn(acc[nj][2], acc[nj][3]);
  }
}

__device__ __forceinline__ void store_warp_16x16_to_gmem_f32(
    float* __restrict__ dst_base,
    const float acc[2][4],
    int row_base,
    int col_base,
    int group,
    int t4,
    int v_base,
    int K,
    int V) {
  const int r0 = row_base + group;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int nj = 0; nj < 2; ++nj) {
    const int c0 = col_base + nj * 8 + 2 * t4;
    const int v0 = v_base + c0;
    if (r0 < K && v0 + 1 < V) {
      *reinterpret_cast<float2*>(&dst_base[static_cast<int64_t>(r0) * V + v0]) =
          make_float2(acc[nj][0], acc[nj][1]);
    }
    if (r1 < K && v0 + 1 < V) {
      *reinterpret_cast<float2*>(&dst_base[static_cast<int64_t>(r1) * V + v0]) =
          make_float2(acc[nj][2], acc[nj][3]);
    }
  }
}

// Asynchronous 128-bit (8xBF16) loader for [64, 64] tiles from [B, T, H_dim, K] (128 threads).
// K must be a multiple of 8 (enforced at C++ entry), guaranteeing 16-byte alignment.
__device__ __forceinline__ void cp_async_load_64x64(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_base,
    int64_t t_stride_bf16,
    int t0,
    int T,
    int K,
    int tid) {
  const int k_vecs = K >> 3;
  // 64 rows * 8 vecs = 512 16-byte transfers -> 4 iterations per thread (128 threads).
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * kThreadsPerBlock;
    const int rt = idx >> 3;      // 0..63
    const int vk = idx & 7;       // 0..7
    const int t_abs = t0 + rt;
    const bool valid = (t_abs < T) && (vk < k_vecs);
    const __nv_bfloat16* src = valid ? (g_base + static_cast<int64_t>(t_abs) * t_stride_bf16 + (vk << 3)) : g_base;
    cp_async_cg_16_pred(&s_dst[rt * kSmemStrideBF16_64 + (vk << 3)], src, valid);
  }
}

// Asynchronous 128-bit (8xBF16) loader for [64, 64] tiles cooperating across 256 threads.
__device__ __forceinline__ void cp_async_load_64x64_256t(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_base,
    int64_t t_stride_bf16,
    int t0,
    int T,
    int K,
    int tid) {
  const int k_vecs = K >> 3;
  // 64 rows * 8 vecs = 512 16-byte transfers -> 2 iterations per thread (256 threads).
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * kFusedThreadsPerBlock;
    const int rt = idx >> 3;      // 0..63
    const int vk = idx & 7;       // 0..7
    const int t_abs = t0 + rt;
    const bool valid = (t_abs < T) && (vk < k_vecs);
    const __nv_bfloat16* src = valid ? (g_base + static_cast<int64_t>(t_abs) * t_stride_bf16 + (vk << 3)) : g_base;
    cp_async_cg_16_pred(&s_dst[rt * kSmemStrideBF16_64 + (vk << 3)], src, valid);
  }
}

// Asynchronous 128-bit (8xBF16) loader for [64, 32] tiles from [B, T, HV, V] (128 threads, tid in 0..127).
// V must be a multiple of 8 (enforced at C++ entry), guaranteeing 16-byte alignment.
__device__ __forceinline__ void cp_async_load_64x32(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_base,
    int64_t t_stride_bf16,
    int t0,
    int T,
    int v_base,
    int V,
    int tid) {
  // 64 rows * 4 vecs = 256 16-byte transfers -> 2 iterations per thread (128 threads).
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * kThreadsPerBlock;
    const int rt = idx >> 2;      // 0..63
    const int vv = idx & 3;       // 0..3
    const int t_abs = t0 + rt;
    const int v_abs = v_base + (vv << 3);
    const bool valid = (t_abs < T) && (v_abs < V);
    const __nv_bfloat16* src = valid ? (g_base + static_cast<int64_t>(t_abs) * t_stride_bf16 + v_abs) : g_base;
    cp_async_cg_16_pred(&s_dst[rt * kSmemStrideBF16_32 + (vv << 3)], src, valid);
  }
}

// C[16x16] += A[16x64] @ B[64x16] (sub-tile at b_col_base in {0, 16}) using ldmatrix.x4 + mma.m16n8k16.bf16.
// Halving accumulator width from 16 to 8 FP32 registers keeps fused NV_TILES=4 at <= 128 regs with 0 spills.
__device__ __forceinline__ void warp_gemm_nn_16x16x64(
    float acc[2][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int row_base,
    int b_col_base,
    int lane) {
  const int a_row = row_base + (lane & 15);
  const int a_col_off = (lane >> 4) << 3;
  const int b_row_off = lane & 15;
  const int b_col_off = b_col_base + ((lane >> 4) << 3);

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4(a, smem_u32addr(&s_A[a_row * kSmemStrideBF16_64 + kk + a_col_off]));

    uint32_t b[4];
    ldmatrix_x4_trans(b, smem_u32addr(&s_B[(kk + b_row_off) * kSmemStrideBF16_32 + b_col_off]));

    mma_m16n8k16_bf16(acc[0], a, &b[0], acc[0]);
    mma_m16n8k16_bf16(acc[1], a, &b[2], acc[1]);
  }
}

// C[16x32] += A[16x64] @ B[64x32] using ldmatrix.x4 + ldmatrix.x4.trans + mma.m16n8k16.bf16
__device__ __forceinline__ void warp_gemm_nn_16x32x64(
    float acc[4][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int row_base,
    int lane) {
  const int a_row = row_base + (lane & 15);
  const int a_col_off = (lane >> 4) << 3;
  const int b_row_off = lane & 15;
  const int b_col_off = (lane >> 4) << 3;

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4(a, smem_u32addr(&s_A[a_row * kSmemStrideBF16_64 + kk + a_col_off]));

    uint32_t b[4];
    ldmatrix_x4_trans(b, smem_u32addr(&s_B[(kk + b_row_off) * kSmemStrideBF16_32 + 0 + b_col_off]));
    mma_m16n8k16_bf16(acc[0], a, &b[0], acc[0]);
    mma_m16n8k16_bf16(acc[1], a, &b[2], acc[1]);

    ldmatrix_x4_trans(b, smem_u32addr(&s_B[(kk + b_row_off) * kSmemStrideBF16_32 + 16 + b_col_off]));
    mma_m16n8k16_bf16(acc[2], a, &b[0], acc[2]);
    mma_m16n8k16_bf16(acc[3], a, &b[2], acc[3]);
  }
}

// C[16x32] += A_orig^T[16x64] @ B[64x32] with hardware transpose ldmatrix.x4.trans on A_orig[64_t, 64_k]
__device__ __forceinline__ void warp_gemm_tn_16x32x64(
    float acc[4][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B,
    int row_base,
    int lane) {
  const int t_off = ((lane & 16) >> 1) + (lane & 7);
  const int k_col = row_base + (lane & 8);
  const int b_row_off = lane & 15;
  const int b_col_off = (lane >> 4) << 3;

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4_trans(a, smem_u32addr(&s_A_orig[(kk + t_off) * kSmemStrideBF16_64 + k_col]));

    uint32_t b[4];
    ldmatrix_x4_trans(b, smem_u32addr(&s_B[(kk + b_row_off) * kSmemStrideBF16_32 + 0 + b_col_off]));
    mma_m16n8k16_bf16(acc[0], a, &b[0], acc[0]);
    mma_m16n8k16_bf16(acc[1], a, &b[2], acc[1]);

    ldmatrix_x4_trans(b, smem_u32addr(&s_B[(kk + b_row_off) * kSmemStrideBF16_32 + 16 + b_col_off]));
    mma_m16n8k16_bf16(acc[2], a, &b[0], acc[2]);
    mma_m16n8k16_bf16(acc[3], a, &b[2], acc[3]);
  }
}

// C[16x64] += A_bf16[16x64] @ B_f32[64x64] using 1-pass TF32 Tensor Core MMA.
// BF16 has 7-bit mantissa (exact in TF32's 10-bit mantissa), so A needs no cvt.rna.
// s_B uses kSmemStrideF32_64_B (72 == 8 mod 32) for zero bank conflicts across all 32 lanes.
__device__ __forceinline__ void warp_gemm_bf16_f32_tf32_nn_16x64x64(
    float acc[8][4],
    const __nv_bfloat16* __restrict__ s_A,
    const float* __restrict__ s_B,
    int row_base,
    int group,
    int t4) {
  const int r0 = row_base + group;
  const int r1 = r0 + 8;

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 8) {
    const int k0 = kk + t4;
    const int k4 = k0 + 4;
    uint32_t a[4];
    a[0] = __float_as_uint(__bfloat162float(s_A[r0 * kSmemStrideBF16_64 + k0]));
    a[1] = __float_as_uint(__bfloat162float(s_A[r1 * kSmemStrideBF16_64 + k0]));
    a[2] = __float_as_uint(__bfloat162float(s_A[r0 * kSmemStrideBF16_64 + k4]));
    a[3] = __float_as_uint(__bfloat162float(s_A[r1 * kSmemStrideBF16_64 + k4]));

    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      const int col = nj * 8 + group;
      uint32_t b[2];
      b[0] = f32_to_tf32_rna(s_B[k0 * kSmemStrideF32_64_B + col]);
      b[1] = f32_to_tf32_rna(s_B[k4 * kSmemStrideF32_64_B + col]);
      mma_m16n8k8_tf32(acc[nj], a, b, acc[nj]);
    }
  }
}

// C[16x64] += A_orig_bf16^T[16x64] @ B_f32[64x64] using 1-pass TF32 Tensor Core MMA.
__device__ __forceinline__ void warp_gemm_bf16_f32_tf32_tn_16x64x64(
    float acc[8][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const float* __restrict__ s_B,
    int row_base,
    int group,
    int t4) {
  const int r0 = row_base + group;
  const int r1 = r0 + 8;

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 8) {
    const int k0 = kk + t4;
    const int k4 = k0 + 4;
    uint32_t a[4];
    a[0] = __float_as_uint(__bfloat162float(s_A_orig[k0 * kSmemStrideBF16_64 + r0]));
    a[1] = __float_as_uint(__bfloat162float(s_A_orig[k0 * kSmemStrideBF16_64 + r1]));
    a[2] = __float_as_uint(__bfloat162float(s_A_orig[k4 * kSmemStrideBF16_64 + r0]));
    a[3] = __float_as_uint(__bfloat162float(s_A_orig[k4 * kSmemStrideBF16_64 + r1]));

    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      const int col = nj * 8 + group;
      uint32_t b[2];
      b[0] = f32_to_tf32_rna(s_B[k0 * kSmemStrideF32_64_B + col]);
      b[1] = f32_to_tf32_rna(s_B[k4 * kSmemStrideF32_64_B + col]);
      mma_m16n8k8_tf32(acc[nj], a, b, acc[nj]);
    }
  }
}

__device__ __forceinline__ void store_warp_16x32_to_smem_bf16(
    __nv_bfloat16* __restrict__ s_out,
    const float acc[4][4],
    int row_base,
    int group,
    int t4) {
  const int r0 = row_base + group;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int nj = 0; nj < 4; ++nj) {
    const int c0 = nj * 8 + 2 * t4;
    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * kSmemStrideBF16_32 + c0]) =
        __floats2bfloat162_rn(acc[nj][0], acc[nj][1]);
    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * kSmemStrideBF16_32 + c0]) =
        __floats2bfloat162_rn(acc[nj][2], acc[nj][3]);
  }
}

__device__ __forceinline__ void store_warp_16x64_to_smem_f32(
    float* __restrict__ s_out,
    const float acc[8][4],
    int row_base,
    int group,
    int t4) {
  const int r0 = row_base + group;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int nj = 0; nj < 8; ++nj) {
    const int c0 = nj * 8 + 2 * t4;
    *reinterpret_cast<float2*>(&s_out[r0 * kSmemStrideF32_64_B + c0]) =
        make_float2(acc[nj][0], acc[nj][1]);
    *reinterpret_cast<float2*>(&s_out[r1 * kSmemStrideF32_64_B + c0]) =
        make_float2(acc[nj][2], acc[nj][3]);
  }
}

__device__ __forceinline__ void store_warp_16x32_to_gmem_f32(
    float* __restrict__ dst_base,
    const float acc[4][4],
    int row_base,
    int group,
    int t4,
    int v_base,
    int K,
    int V) {
  const int r0 = row_base + group;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int nj = 0; nj < 4; ++nj) {
    const int c0 = nj * 8 + 2 * t4;
    const int v0 = v_base + c0;
    if (r0 < K && v0 + 1 < V) {
      *reinterpret_cast<float2*>(&dst_base[static_cast<int64_t>(r0) * V + v0]) =
          make_float2(acc[nj][0], acc[nj][1]);
    }
    if (r1 < K && v0 + 1 < V) {
      *reinterpret_cast<float2*>(&dst_base[static_cast<int64_t>(r1) * V + v0]) =
          make_float2(acc[nj][2], acc[nj][3]);
    }
  }
}

// ============================================================================
// Stage 1A-Fused v2: 2-Stage Cross-Chunk Pipelined, XOR-Swizzled, 2-Pass Ozaki
//   - 2-stage cross-chunk cp.async prefetching chunk c+1's (K, W, U, gk)
//   - XOR-swizzled double-buffered s_U + s_S + s_W + s_K + ldmatrix.x4 / .trans
//     eliminating all SMEM bank conflicts and scalar SMEM reads on U
//   - 2-pass Ozaki BF16_hi + BF16_lo mma.sync.m16n8k16 for M_fwd (16-bit
//     mantissa precision; W/K are exact BF16 so W_lo==0, K_lo==0), streaming
//     16-col slabs through s_M[64x16] / s_S[64x16] to keep static SMEM at
//     45,568 B (44.50 KiB; +1,024 B CUDA overhead = 46,592 B <= 48,128 B).
//   - Exact p = P-1 boundary condition: skip S[P-1] always, skip M_fwd[P-1]
//     only when bwd_win_len == nullptr || bwd_win_len[bh, P - 2] > 0.
// ============================================================================
template <int NV_TILES>
__global__ void __launch_bounds__(kFusedThreadsPerBlock, 1) gdn2_cp_prepare_sm_fwd_v2_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const float* __restrict__ gk,
    const int16_t* __restrict__ fwd_win_len,
    const int16_t* __restrict__ bwd_win_len,
    const uint8_t* __restrict__ head_has_weak_fwd,
    float* __restrict__ s_tilde,
    float* __restrict__ h_init,
    float* __restrict__ m_fwd,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    bool gk_is_last_only,
    bool skip_strong_in_prepare) {
  static_assert(NV_TILES >= 1 && NV_TILES <= kMaxFusedVTiles, "NV_TILES must be in [1, 4]");

  const int p = static_cast<int>(blockIdx.x);   // 0..P-2 (no bwd cache) or 0..P-1 (with bwd cache)
  const int bh = static_cast<int>(blockIdx.y);
  const bool has_fwd_target = (p < P - 1);
  const int target_fwd_p = p + 1;
  const int fwd_win = has_fwd_target
                          ? static_cast<int>(fwd_win_len[static_cast<int64_t>(bh) * P + target_fwd_p])
                          : 0;
  const bool need_s = has_fwd_target &&
                      !(skip_strong_in_prepare && fwd_win > 0 && head_has_weak_fwd[bh] == 0);
  const bool need_m_fwd = has_fwd_target && (fwd_win == 0);
  const bool need_m_bwd = (bwd_win_len != nullptr) && (p >= 1) &&
                          (bwd_win_len[static_cast<int64_t>(bh) * P + (p - 1)] == 0);
  const bool need_m = need_m_fwd || need_m_bwd;

  // CTA-uniform true-skip: zero HBM reads and zero Tensor Core work when neither S nor M is needed.
  if (!need_s && !need_m) {
    return;
  }

  const int b = bh / HV;
  const int hv = bh % HV;
  const int h_k = hv / (HV / H);

  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int warp = tid >> 5;                      // 0..7
  const int local_warp = warp & 3;                // 0..3 within warp-group
  const int local_tid = tid & 127;                // 0..127 within warp-group
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const int row_base = local_warp * 16;
  const int r0 = row_base + group;
  const int r1 = r0 + 8;
  const bool is_s_warp = (warp < 4);

  const int p_start = partition_chunk_start(p, NT, P);
  const int p_end = partition_chunk_end(p, NT, P);
  const int c_s_start = (fwd_win > 0) ? max(p_start, p_end - fwd_win) : p_start;
  const int c_loop_start = need_m ? p_start : c_s_start;

  // Total Static SMEM = 16,384 + 16,384 + 8,192 + 2,048 + 2,048 + 512 = 45,568 B (+1024 = 46,592 B <= 48,128 B).
  alignas(16) __shared__ __nv_bfloat16 s_W[2 * kChunkSize * kMaxK];  // 16,384 B
  alignas(16) __shared__ __nv_bfloat16 s_K[2 * kChunkSize * kMaxK];  // 16,384 B
  alignas(16) __shared__ __nv_bfloat16 s_U[2 * kChunkSize * kTileV]; //  8,192 B
  alignas(16) __shared__ __nv_bfloat16 s_S[kMaxK * kTileVSmall];     //  2,048 B
  alignas(16) __shared__ __nv_bfloat16 s_M[kMaxK * kTileVSmall];     //  2,048 B
  alignas(16) __shared__ float s_gk[2 * kMaxK];                      //    512 B

  constexpr int kStateRows = (NV_TILES * 4 > 8) ? (NV_TILES * 4) : 8;
  float state_regs[kStateRows][4];

  if (is_s_warp) {
    #pragma unroll
    for (int i = 0; i < NV_TILES * 4; ++i) {
      state_regs[i][0] = 0.0f;
      state_regs[i][1] = 0.0f;
      state_regs[i][2] = 0.0f;
      state_regs[i][3] = 0.0f;
    }
  } else {
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      const int c0 = nj * 8 + 2 * t4;
      state_regs[nj][0] = (r0 == c0 && r0 < K) ? 1.0f : 0.0f;
      state_regs[nj][1] = (r0 == c0 + 1 && r0 < K) ? 1.0f : 0.0f;
      state_regs[nj][2] = (r1 == c0 && r1 < K) ? 1.0f : 0.0f;
      state_regs[nj][3] = (r1 == c0 + 1 && r1 < K) ? 1.0f : 0.0f;
    }
  }

  const __nv_bfloat16* k_base = k + (static_cast<int64_t>(b) * T * H + h_k) * K;
  const __nv_bfloat16* w_base = w + (static_cast<int64_t>(b) * T * HV + hv) * K;
  const __nv_bfloat16* u_base = u + (static_cast<int64_t>(b) * T * HV + hv) * V;
  const int64_t k_stride = static_cast<int64_t>(H) * K;
  const int64_t w_stride = static_cast<int64_t>(HV) * K;
  const int64_t u_stride = static_cast<int64_t>(HV) * V;

  // Prologue: prefetch first chunk into stage 0 (M-warps load W/K/gk; S-warps load U if active).
  if (c_loop_start < p_end) {
    const int t0_init = c_loop_start * kChunkSize;
    if (!is_s_warp) {
      cp_async_load_64x64_128t_swz(&s_W[0], w_base, w_stride, t0_init, T, K, local_tid);
      cp_async_load_64x64_128t_swz(&s_K[0], k_base, k_stride, t0_init, T, K, local_tid);
      cp_async_load_gk_16t(&s_gk[0], gk, b, c_loop_start, hv, T, NT, HV, K, gk_is_last_only, local_tid);
      cp_async_commit();
      cp_async_wait_group<0>();
    } else if (need_s && (c_loop_start == c_s_start)) {
      cp_async_load_64x32_128t_swz(&s_U[0], u_base, u_stride, t0_init, T, 0, V, local_tid);
      cp_async_commit();
      cp_async_wait_group<0>();
    }
    __syncthreads();
  }

  #pragma unroll 1
  for (int c = c_loop_start; c < p_end; ++c) {
    const int t0 = c * kChunkSize;
    const int cur = (c - c_loop_start) & 1;
    const int nxt = cur ^ 1;
    const int wk_cur_off = cur * (kChunkSize * kMaxK);
    const int wk_nxt_off = nxt * (kChunkSize * kMaxK);
    const int gk_cur_off = cur * kMaxK;
    const int gk_nxt_off = nxt * kMaxK;
    const bool do_s_cur = need_s && (c >= c_s_start);
    const bool has_next_chunk = (c + 1 < p_end);

    if (is_s_warp) {
      if (do_s_cur) {
        const float g0 = exp2f(s_gk[gk_cur_off + r0]);
        const float g1 = exp2f(s_gk[gk_cur_off + r1]);
        const int t_r0 = t0 + r0;
        const int t_r1 = t0 + r1;

        #pragma unroll
        for (int t = 0; t < NV_TILES; ++t) {
          const int v_base = t * kTileV;
          const int u_cur = ((c - c_s_start) * NV_TILES + t) & 1;
          const int u_nxt = u_cur ^ 1;
          __nv_bfloat16* s_U_cur = &s_U[u_cur * (kChunkSize * kTileV)];
          __nv_bfloat16* s_U_nxt = &s_U[u_nxt * (kChunkSize * kTileV)];

          // Overlap next U tile (or chunk c+1's tile 0) with tile t's compute.
          if (t + 1 < NV_TILES) {
            cp_async_load_64x32_128t_swz(s_U_nxt, u_base, u_stride, t0, T, (t + 1) * kTileV, V, local_tid);
            cp_async_commit();
          } else if (has_next_chunk) {
            cp_async_load_64x32_128t_swz(s_U_nxt, u_base, u_stride, (c + 1) * kChunkSize, T, 0, V, local_tid);
            cp_async_commit();
          }

          // v_new = u - W @ S: stream 16-col slabs of S via s_S[64x16] (swz_bf16_16)
          // and load u via ldmatrix.x4 from XOR-swizzled s_U_cur (zero bank conflicts).
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col_base = h * 16;
            const int c0_0 = 2 * t4;
            const int c0_1 = 8 + 2 * t4;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[swz_bf16_16(r0, c0_0)]) =
                __floats2bfloat162_rn(state_regs[t * 4 + h * 2 + 0][0], state_regs[t * 4 + h * 2 + 0][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[swz_bf16_16(r1, c0_0)]) =
                __floats2bfloat162_rn(state_regs[t * 4 + h * 2 + 0][2], state_regs[t * 4 + h * 2 + 0][3]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[swz_bf16_16(r0, c0_1)]) =
                __floats2bfloat162_rn(state_regs[t * 4 + h * 2 + 1][0], state_regs[t * 4 + h * 2 + 1][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[swz_bf16_16(r1, c0_1)]) =
                __floats2bfloat162_rn(state_regs[t * 4 + h * 2 + 1][2], state_regs[t * 4 + h * 2 + 1][3]);
            bar_sync_128<1>();

            float v_acc[2][4] = {{0.0f}};
            warp_gemm_nn_16x16x64_swz_64x16(v_acc, &s_W[wk_cur_off], s_S, row_base, lane);

            const int u_row = row_base + (lane & 15);
            const int u_col = col_base + ((lane >> 4) << 3);
            uint32_t u_reg[4];
            ldmatrix_x4(u_reg, smem_u32addr(&s_U_cur[swz_bf16_32(u_row, u_col)]));

            const float2 u00 = bf16x2_u32_to_f32x2(u_reg[0]);
            const float2 u01 = bf16x2_u32_to_f32x2(u_reg[1]);
            const float2 u10 = bf16x2_u32_to_f32x2(u_reg[2]);
            const float2 u11 = bf16x2_u32_to_f32x2(u_reg[3]);

            const int c_lo = col_base + 2 * t4;
            const int c_hi = col_base + 8 + 2 * t4;
            const int v_lo = v_base + c_lo;
            const int v_hi = v_base + c_hi;

            const float vn00_x = (t_r0 < T && v_lo < V) ? (u00.x - v_acc[0][0]) : 0.0f;
            const float vn00_y = (t_r0 < T && v_lo + 1 < V) ? (u00.y - v_acc[0][1]) : 0.0f;
            const float vn01_x = (t_r1 < T && v_lo < V) ? (u01.x - v_acc[0][2]) : 0.0f;
            const float vn01_y = (t_r1 < T && v_lo + 1 < V) ? (u01.y - v_acc[0][3]) : 0.0f;
            const float vn10_x = (t_r0 < T && v_hi < V) ? (u10.x - v_acc[1][0]) : 0.0f;
            const float vn10_y = (t_r0 < T && v_hi + 1 < V) ? (u10.y - v_acc[1][1]) : 0.0f;
            const float vn11_x = (t_r1 < T && v_hi < V) ? (u11.x - v_acc[1][2]) : 0.0f;
            const float vn11_y = (t_r1 < T && v_hi + 1 < V) ? (u11.y - v_acc[1][3]) : 0.0f;

            *reinterpret_cast<__nv_bfloat162*>(&s_U_cur[swz_bf16_32(r0, c_lo)]) =
                __floats2bfloat162_rn(vn00_x, vn00_y);
            *reinterpret_cast<__nv_bfloat162*>(&s_U_cur[swz_bf16_32(r1, c_lo)]) =
                __floats2bfloat162_rn(vn01_x, vn01_y);
            *reinterpret_cast<__nv_bfloat162*>(&s_U_cur[swz_bf16_32(r0, c_hi)]) =
                __floats2bfloat162_rn(vn10_x, vn10_y);
            *reinterpret_cast<__nv_bfloat162*>(&s_U_cur[swz_bf16_32(r1, c_hi)]) =
                __floats2bfloat162_rn(vn11_x, vn11_y);
            bar_sync_128<1>();
          }

          #pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            state_regs[t * 4 + nj][0] *= g0;
            state_regs[t * 4 + nj][1] *= g0;
            state_regs[t * 4 + nj][2] *= g1;
            state_regs[t * 4 + nj][3] *= g1;
          }
          warp_gemm_tn_16x32x64_swz_4x4(
              state_regs[t * 4 + 0],
              state_regs[t * 4 + 1],
              state_regs[t * 4 + 2],
              state_regs[t * 4 + 3],
              &s_K[wk_cur_off],
              s_U_cur,
              row_base,
              lane);

          if ((t + 1 < NV_TILES) || has_next_chunk) {
            cp_async_wait_group<0>();
            if (t + 1 < NV_TILES) {
              bar_sync_128<1>();
            }
          }
        }
      } else if (need_s && has_next_chunk && (c + 1 == c_s_start)) {
        cp_async_load_64x32_128t_swz(&s_U[0], u_base, u_stride, (c + 1) * kChunkSize, T, 0, V, local_tid);
        cp_async_commit();
        cp_async_wait_group<0>();
      }
    } else {
      // M-warps: overlap cross-chunk prefetch of W[c+1], K[c+1], gk[c+1] with Ozaki BF16_hi+lo MMAs.
      if (has_next_chunk) {
        cp_async_load_64x64_128t_swz(&s_W[wk_nxt_off], w_base, w_stride, (c + 1) * kChunkSize, T, K, local_tid);
        cp_async_load_64x64_128t_swz(&s_K[wk_nxt_off], k_base, k_stride, (c + 1) * kChunkSize, T, K, local_tid);
        cp_async_load_gk_16t(&s_gk[gk_nxt_off], gk, b, c + 1, hv, T, NT, HV, K, gk_is_last_only, local_tid);
        cp_async_commit();
      }

      if (need_m) {
        const float g0 = exp2f(s_gk[gk_cur_off + r0]);
        const float g1 = exp2f(s_gk[gk_cur_off + r1]);

        #pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          float t_col[2][4] = {{0.0f}};

          // Pass 1: W @ M_hi
          #pragma unroll
          for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int c0 = k_sub * 8 + 2 * t4;
            *reinterpret_cast<__nv_bfloat162*>(&s_M[swz_bf16_16(r0, c0)]) =
                __floats2bfloat162_rn(state_regs[cb * 2 + k_sub][0], state_regs[cb * 2 + k_sub][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_M[swz_bf16_16(r1, c0)]) =
                __floats2bfloat162_rn(state_regs[cb * 2 + k_sub][2], state_regs[cb * 2 + k_sub][3]);
          }
          bar_sync_128<2>();
          warp_gemm_nn_16x16x64_swz_64x16(t_col, &s_W[wk_cur_off], s_M, row_base, lane);
          bar_sync_128<2>();

          // Pass 2: W @ M_lo
          #pragma unroll
          for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int c0 = k_sub * 8 + 2 * t4;
            const float x00 = state_regs[cb * 2 + k_sub][0];
            const float x01 = state_regs[cb * 2 + k_sub][1];
            const float x10 = state_regs[cb * 2 + k_sub][2];
            const float x11 = state_regs[cb * 2 + k_sub][3];
            const __nv_bfloat16 h00 = __float2bfloat16_rn(x00);
            const __nv_bfloat16 h01 = __float2bfloat16_rn(x01);
            const __nv_bfloat16 h10 = __float2bfloat16_rn(x10);
            const __nv_bfloat16 h11 = __float2bfloat16_rn(x11);
            const __nv_bfloat16 l00 = __float2bfloat16_rn(x00 - __bfloat162float(h00));
            const __nv_bfloat16 l01 = __float2bfloat16_rn(x01 - __bfloat162float(h01));
            const __nv_bfloat16 l10 = __float2bfloat16_rn(x10 - __bfloat162float(h10));
            const __nv_bfloat16 l11 = __float2bfloat16_rn(x11 - __bfloat162float(h11));
            *reinterpret_cast<uint32_t*>(&s_M[swz_bf16_16(r0, c0)]) = pack_bf16x2(l00, l01);
            *reinterpret_cast<uint32_t*>(&s_M[swz_bf16_16(r1, c0)]) = pack_bf16x2(l10, l11);
          }
          bar_sync_128<2>();
          warp_gemm_nn_16x16x64_swz_64x16(t_col, &s_W[wk_cur_off], s_M, row_base, lane);
          bar_sync_128<2>();

          // Pass 3 & 4: dm_col = K^T @ (T_hi + T_lo)
          float dm_col[2][4] = {{0.0f}};
          #pragma unroll
          for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int c0 = k_sub * 8 + 2 * t4;
            *reinterpret_cast<__nv_bfloat162*>(&s_M[swz_bf16_16(r0, c0)]) =
                __floats2bfloat162_rn(t_col[k_sub][0], t_col[k_sub][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_M[swz_bf16_16(r1, c0)]) =
                __floats2bfloat162_rn(t_col[k_sub][2], t_col[k_sub][3]);
          }
          bar_sync_128<2>();
          warp_gemm_tn_16x16x64_swz_64x16(dm_col, &s_K[wk_cur_off], s_M, row_base, lane);
          bar_sync_128<2>();

          #pragma unroll
          for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int c0 = k_sub * 8 + 2 * t4;
            const float x00 = t_col[k_sub][0];
            const float x01 = t_col[k_sub][1];
            const float x10 = t_col[k_sub][2];
            const float x11 = t_col[k_sub][3];
            const __nv_bfloat16 h00 = __float2bfloat16_rn(x00);
            const __nv_bfloat16 h01 = __float2bfloat16_rn(x01);
            const __nv_bfloat16 h10 = __float2bfloat16_rn(x10);
            const __nv_bfloat16 h11 = __float2bfloat16_rn(x11);
            const __nv_bfloat16 l00 = __float2bfloat16_rn(x00 - __bfloat162float(h00));
            const __nv_bfloat16 l01 = __float2bfloat16_rn(x01 - __bfloat162float(h01));
            const __nv_bfloat16 l10 = __float2bfloat16_rn(x10 - __bfloat162float(h10));
            const __nv_bfloat16 l11 = __float2bfloat16_rn(x11 - __bfloat162float(h11));
            *reinterpret_cast<uint32_t*>(&s_M[swz_bf16_16(r0, c0)]) = pack_bf16x2(l00, l01);
            *reinterpret_cast<uint32_t*>(&s_M[swz_bf16_16(r1, c0)]) = pack_bf16x2(l10, l11);
          }
          bar_sync_128<2>();
          warp_gemm_tn_16x16x64_swz_64x16(dm_col, &s_K[wk_cur_off], s_M, row_base, lane);
          bar_sync_128<2>();

          #pragma unroll
          for (int k_sub = 0; k_sub < 2; ++k_sub) {
            state_regs[cb * 2 + k_sub][0] = g0 * state_regs[cb * 2 + k_sub][0] - dm_col[k_sub][0];
            state_regs[cb * 2 + k_sub][1] = g0 * state_regs[cb * 2 + k_sub][1] - dm_col[k_sub][1];
            state_regs[cb * 2 + k_sub][2] = g1 * state_regs[cb * 2 + k_sub][2] - dm_col[k_sub][2];
            state_regs[cb * 2 + k_sub][3] = g1 * state_regs[cb * 2 + k_sub][3] - dm_col[k_sub][3];
          }
        }
      }

      if (has_next_chunk) {
        cp_async_wait_group<0>();
      }
    }

    __syncthreads();  // Barrier B: all 8 warps done with stage cur and next stage cp.async ready
  }

  // Epilogue: store S_tilde / h_init (warps 0..3) and M_fwd (warps 4..7) independently.
  if (is_s_warp) {
    if (need_s) {
      float* dst = (fwd_win > 0)
                       ? (h_init + ((static_cast<int64_t>(b) * P + target_fwd_p) * HV + hv) * K * V)
                       : (s_tilde + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * V);
      #pragma unroll
      for (int t = 0; t < NV_TILES; ++t) {
        const int v_base = t * kTileV;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          const int c0 = nj * 8 + 2 * t4;
          const int v0 = v_base + c0;
          if (r0 < K && v0 + 1 < V) {
            *reinterpret_cast<float2*>(&dst[static_cast<int64_t>(r0) * V + v0]) =
                make_float2(state_regs[t * 4 + nj][0], state_regs[t * 4 + nj][1]);
          }
          if (r1 < K && v0 + 1 < V) {
            *reinterpret_cast<float2*>(&dst[static_cast<int64_t>(r1) * V + v0]) =
                make_float2(state_regs[t * 4 + nj][2], state_regs[t * 4 + nj][3]);
          }
        }
      }
    }
  } else {
    if (need_m) {
      float* dst = m_fwd + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * K;
      #pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        const int c0 = nj * 8 + 2 * t4;
        if (r0 < K && c0 + 1 < K) {
          *reinterpret_cast<float2*>(&dst[static_cast<int64_t>(r0) * K + c0]) =
              make_float2(state_regs[nj][0], state_regs[nj][1]);
        }
        if (r1 < K && c0 + 1 < K) {
          *reinterpret_cast<float2*>(&dst[static_cast<int64_t>(r1) * K + c0]) =
              make_float2(state_regs[nj][2], state_regs[nj][3]);
        }
      }
    }
  }
}

// ============================================================================
// Stage 1A-Fused v1: Forward S_tilde (or truncated rollout) + M_fwd in ONE kernel!
// Optimizations:
//   - 256 threads (8 warps): warps 0..3 compute S_tilde across up to 4 V-tiles
//     (128 cols, BF16 Tensor Core) concurrently with warps 4..7 computing
//     M_fwd[64x64] (1-pass TF32 Tensor Core) — balanced 128 vs 128 MMAs/chunk!
//   - All 8 warps share s_W (9.2 KiB), s_K (9.2 KiB), s_gk (256 B) loaded ONCE
//     from HBM per chunk via 256-thread cooperative 128-bit cp.async (5x lower
//     K/W HBM traffic than unfused prepare_s + prepare_m).
//   - Warp-group private barriers (bar.sync 1,128 and bar.sync 2,128) decouple
//     S-warps and M-warps inside each chunk while keeping CTA __syncthreads()
//     strictly uniform (zero deadlock on p == P-1 or strong/mixed boundaries).
//   - Shared register array state_regs prevents NVCC from holding both s_acc
//     and m_acc live simultaneously; template <int NV_TILES> keeps all indices
//     compile-time constant (zero local memory spills).
//   - SMEM: 9216 + 9216 + 5120 + 5120 + 18432 + 256 = 47,360 B (46.25 KiB <= 48 KiB
//     -> >=2 CTAs/SM on L40S sm_89 and RTX 5090 sm_120a, >=4 CTAs/SM on sm_90a).
// ============================================================================
template <int NV_TILES>
__global__ void __launch_bounds__(kFusedThreadsPerBlock, 1) gdn2_cp_prepare_sm_fwd_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const float* __restrict__ gk,
    const int16_t* __restrict__ fwd_win_len,
    const int16_t* __restrict__ bwd_win_len,
    const uint8_t* __restrict__ head_has_weak_fwd,
    float* __restrict__ s_tilde,
    float* __restrict__ h_init,
    float* __restrict__ m_fwd,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    bool gk_is_last_only,
    bool skip_strong_in_prepare) {
  static_assert(NV_TILES >= 1 && NV_TILES <= kMaxFusedVTiles, "NV_TILES must be in [1, 4]");

  const int p = static_cast<int>(blockIdx.x);   // 0..P-2 (no bwd cache) or 0..P-1 (with bwd cache)
  const int bh = static_cast<int>(blockIdx.y);
  const bool has_fwd_target = (p < P - 1);
  const int target_fwd_p = p + 1;
  const int fwd_win = has_fwd_target
                          ? static_cast<int>(fwd_win_len[static_cast<int64_t>(bh) * P + target_fwd_p])
                          : 0;
  const bool need_s = has_fwd_target &&
                      !(skip_strong_in_prepare && fwd_win > 0 && head_has_weak_fwd[bh] == 0);
  const bool need_m_fwd = has_fwd_target && (fwd_win == 0);
  const bool need_m_bwd = (bwd_win_len != nullptr) && (p >= 1) &&
                          (bwd_win_len[static_cast<int64_t>(bh) * P + (p - 1)] == 0);
  const bool need_m = need_m_fwd || need_m_bwd;

  // CTA-uniform true-skip: zero HBM reads and zero Tensor Core work when neither S nor M is needed.
  if (!need_s && !need_m) {
    return;
  }

  const int b = bh / HV;
  const int hv = bh % HV;
  const int h_k = hv / (HV / H);

  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int warp = tid >> 5;                      // 0..7
  const int local_warp = warp & 3;                // 0..3 within warp-group
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const int row_base = local_warp * 16;
  const int r0 = row_base + group;
  const int r1 = r0 + 8;
  const bool is_s_warp = (warp < 4);

  const int p_start = partition_chunk_start(p, NT, P);
  const int p_end = partition_chunk_end(p, NT, P);
  const int c_s_start = (fwd_win > 0) ? max(p_start, p_end - fwd_win) : p_start;
  const int c_loop_start = need_m ? p_start : c_s_start;

  alignas(16) __shared__ __nv_bfloat16 s_W[kChunkSize * kSmemStrideBF16_64];  //  9,216 B
  alignas(16) __shared__ __nv_bfloat16 s_K[kChunkSize * kSmemStrideBF16_64];  //  9,216 B
  alignas(16) __shared__ __nv_bfloat16 s_S[kMaxK * kSmemStrideBF16_32];       //  5,120 B
  alignas(16) __shared__ __nv_bfloat16 s_U[kChunkSize * kSmemStrideBF16_32];  //  5,120 B
  alignas(16) __shared__ float s_MT[kMaxK * kSmemStrideF32_64_B];             // 18,432 B
  alignas(16) __shared__ float s_gk[kMaxK];                                   //    256 B

  // Share register backing between warps 0..3 (NV_TILES x [4][4]) and warps 4..7 ([8][4])
  // without redundant per-tile copy arrays so peak register usage stays <= 128 regs/thread.
  constexpr int kStateRows = (NV_TILES * 4 > 8) ? (NV_TILES * 4) : 8;
  float state_regs[kStateRows][4];

  if (is_s_warp) {
    #pragma unroll
    for (int i = 0; i < NV_TILES * 4; ++i) {
      state_regs[i][0] = 0.0f;
      state_regs[i][1] = 0.0f;
      state_regs[i][2] = 0.0f;
      state_regs[i][3] = 0.0f;
    }
  } else {
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      const int c0 = nj * 8 + 2 * t4;
      state_regs[nj][0] = (r0 == c0 && r0 < K) ? 1.0f : 0.0f;
      state_regs[nj][1] = (r0 == c0 + 1 && r0 < K) ? 1.0f : 0.0f;
      state_regs[nj][2] = (r1 == c0 && r1 < K) ? 1.0f : 0.0f;
      state_regs[nj][3] = (r1 == c0 + 1 && r1 < K) ? 1.0f : 0.0f;
    }
  }

  const __nv_bfloat16* k_base = k + (static_cast<int64_t>(b) * T * H + h_k) * K;
  const __nv_bfloat16* w_base = w + (static_cast<int64_t>(b) * T * HV + hv) * K;
  const __nv_bfloat16* u_base = u + (static_cast<int64_t>(b) * T * HV + hv) * V;
  const int k_stride = H * K;
  const int w_stride = HV * K;
  const int u_stride = HV * V;

  #pragma unroll 1
  for (int c = c_loop_start; c < p_end; ++c) {
    const int t0 = c * kChunkSize;
    const bool do_s_this_chunk = need_s && (c >= c_s_start);

    // 1) Cooperative 256-thread 128-bit cp.async for W_c and K_c (loaded ONCE from HBM).
    cp_async_load_64x64_256t(s_W, w_base, w_stride, t0, T, K, tid);
    cp_async_load_64x64_256t(s_K, k_base, k_stride, t0, T, K, tid);

    if (is_s_warp) {
      if (do_s_this_chunk) {
        cp_async_load_64x32(s_U, u_base, u_stride, t0, T, /*v_base=*/0, V, tid);
        store_warp_16x32_to_smem_bf16(s_S, &state_regs[0], row_base, group, t4);
      }
    } else {
      if (need_m) {
        store_warp_16x64_to_smem_f32(s_MT, &state_regs[0], row_base, group, t4);
      }
    }

    if (tid < kMaxK) {
      s_gk[tid] = (tid < K)
                      ? load_gk_elem(gk, b, c, hv, tid, T, NT, HV, K, gk_is_last_only)
                      : 0.0f;
    }

    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();  // Barrier A: s_W, s_K, s_gk, s_S(tile 0), s_U(tile 0), s_MT(M) ready

    // 2) Concurrent warp-specialized compute: s_W, s_K, s_gk are immutable until Barrier B.
    if (is_s_warp) {
      if (do_s_this_chunk) {
        // Evaluate SFU exp2f ONCE per chunk and reuse across all NV_TILES.
        const float g0 = exp2f(s_gk[r0]);
        const float g1 = exp2f(s_gk[r1]);
        const int t_r0 = t0 + r0;
        const int t_r1 = t0 + r1;

        #pragma unroll
        for (int t = 0; t < NV_TILES; ++t) {
          const int v_base = t * kTileV;
          float (*tile_acc)[4] = &state_regs[t * 4];

          if (t > 0) {
            bar_sync_128<1>();
            cp_async_load_64x32(s_U, u_base, u_stride, t0, T, v_base, V, tid);
            cp_async_commit();
            store_warp_16x32_to_smem_bf16(s_S, tile_acc, row_base, group, t4);
            cp_async_wait_all();
            bar_sync_128<1>();
          }

          // Compute v_new = u - W @ S in two 16x16 halves (8 regs vs 16 regs for v_acc)
          // to eliminate local-memory spills at NV_TILES=4 under 128-reg launch bounds.
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col_base = h * 16;
            float v_acc[2][4] = {{0.0f}};
            warp_gemm_nn_16x16x64(v_acc, s_W, s_S, row_base, col_base, lane);

            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
              const int c0 = col_base + nj * 8 + 2 * t4;
              const int v0 = v_base + c0;
              const __nv_bfloat162 u0_bf2 =
                  *reinterpret_cast<const __nv_bfloat162*>(&s_U[r0 * kSmemStrideBF16_32 + c0]);
              const __nv_bfloat162 u1_bf2 =
                  *reinterpret_cast<const __nv_bfloat162*>(&s_U[r1 * kSmemStrideBF16_32 + c0]);
              const float2 u0_f2 = __bfloat1622float2(u0_bf2);
              const float2 u1_f2 = __bfloat1622float2(u1_bf2);
              const float vn00 = (t_r0 < T && v0 < V) ? (u0_f2.x - v_acc[nj][0]) : 0.0f;
              const float vn01 = (t_r0 < T && v0 + 1 < V) ? (u0_f2.y - v_acc[nj][1]) : 0.0f;
              const float vn10 = (t_r1 < T && v0 < V) ? (u1_f2.x - v_acc[nj][2]) : 0.0f;
              const float vn11 = (t_r1 < T && v0 + 1 < V) ? (u1_f2.y - v_acc[nj][3]) : 0.0f;
              *reinterpret_cast<__nv_bfloat162*>(&s_U[r0 * kSmemStrideBF16_32 + c0]) =
                  __floats2bfloat162_rn(vn00, vn01);
              *reinterpret_cast<__nv_bfloat162*>(&s_U[r1 * kSmemStrideBF16_32 + c0]) =
                  __floats2bfloat162_rn(vn10, vn11);
            }
          }
          bar_sync_128<1>();

          #pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            tile_acc[nj][0] *= g0;
            tile_acc[nj][1] *= g0;
            tile_acc[nj][2] *= g1;
            tile_acc[nj][3] *= g1;
          }
          warp_gemm_tn_16x32x64(tile_acc, s_K, s_U, row_base, lane);
        }
      }
    } else {
      if (need_m) {
        float t_acc[8][4] = {{0.0f}};
        warp_gemm_bf16_f32_tf32_nn_16x64x64(t_acc, s_W, s_MT, row_base, group, t4);
        bar_sync_128<2>();

        store_warp_16x64_to_smem_f32(s_MT, t_acc, row_base, group, t4);
        bar_sync_128<2>();

        float dm_acc[8][4] = {{0.0f}};
        warp_gemm_bf16_f32_tf32_tn_16x64x64(dm_acc, s_K, s_MT, row_base, group, t4);

        const float g0 = exp2f(s_gk[r0]);
        const float g1 = exp2f(s_gk[r1]);
        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
          state_regs[nj][0] = g0 * state_regs[nj][0] - dm_acc[nj][0];
          state_regs[nj][1] = g0 * state_regs[nj][1] - dm_acc[nj][1];
          state_regs[nj][2] = g1 * state_regs[nj][2] - dm_acc[nj][2];
          state_regs[nj][3] = g1 * state_regs[nj][3] - dm_acc[nj][3];
        }
      }
    }

    __syncthreads();  // Barrier B: all 8 warps finished chunk c before next chunk overwrites SMEM
  }

  // Epilogue: store S_tilde / h_init (warps 0..3) and M_fwd (warps 4..7) independently.
  if (is_s_warp) {
    if (need_s) {
      float* dst = (fwd_win > 0)
                       ? (h_init + ((static_cast<int64_t>(b) * P + target_fwd_p) * HV + hv) * K * V)
                       : (s_tilde + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * V);
      #pragma unroll
      for (int t = 0; t < NV_TILES; ++t) {
        store_warp_16x32_to_gmem_f32(dst, &state_regs[t * 4], row_base, group, t4, t * kTileV, K, V);
      }
    }
  } else {
    if (need_m) {
      float* dst = m_fwd + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * K;
      #pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        const int c0 = nj * 8 + 2 * t4;
        if (r0 < K && c0 + 1 < K) {
          *reinterpret_cast<float2*>(&dst[static_cast<int64_t>(r0) * K + c0]) =
              make_float2(state_regs[nj][0], state_regs[nj][1]);
        }
        if (r1 < K && c0 + 1 < K) {
          *reinterpret_cast<float2*>(&dst[static_cast<int64_t>(r1) * K + c0]) =
              make_float2(state_regs[nj][2], state_regs[nj][3]);
        }
      }
    }
  }
}

// ============================================================================
// Stage 1A-Overflow: Forward S_tilde only for V-tiles >= 4 (i.e. V > 128)
// Avoids recomputing M_fwd while supporting arbitrary V % 8 == 0 cleanly.
// SMEM: 28,928 B (~28.25 KiB <= 48 KiB -> >=3 CTAs/SM on L40S sm_89)
// ============================================================================
__global__ void __launch_bounds__(kThreadsPerBlock, 2) gdn2_cp_prepare_s_fwd_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const float* __restrict__ gk,
    const int16_t* __restrict__ fwd_win_len,
    const uint8_t* __restrict__ head_has_weak_fwd,
    float* __restrict__ s_tilde,
    float* __restrict__ h_init,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    int iv_offset,
    bool gk_is_last_only,
    bool skip_strong_in_prepare) {
  const int iv = static_cast<int>(blockIdx.x) + iv_offset;
  const int p = static_cast<int>(blockIdx.y);  // 0 .. P-2
  const int bh = static_cast<int>(blockIdx.z);
  const int target_p = p + 1;
  const int win_len = static_cast<int>(fwd_win_len[static_cast<int64_t>(bh) * P + target_p]);

  if (skip_strong_in_prepare && win_len > 0 && head_has_weak_fwd[bh] == 0) {
    return;
  }

  const int b = bh / HV;
  const int hv = bh % HV;
  const int h_k = hv / (HV / H);
  const int v_base = iv * kTileV;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const int row_base = warp * 16;

  const int p_start = partition_chunk_start(p, NT, P);
  const int p_end = partition_chunk_end(p, NT, P);
  const int c_start = (win_len > 0) ? max(p_start, p_end - win_len) : p_start;

  alignas(16) __shared__ __nv_bfloat16 s_W[kChunkSize * kSmemStrideBF16_64];  // 9,216 B
  alignas(16) __shared__ __nv_bfloat16 s_K[kChunkSize * kSmemStrideBF16_64];  // 9,216 B
  alignas(16) __shared__ __nv_bfloat16 s_S[kMaxK * kSmemStrideBF16_32];       // 5,120 B
  alignas(16) __shared__ __nv_bfloat16 s_U[kChunkSize * kSmemStrideBF16_32];  // 5,120 B
  alignas(16) __shared__ float s_gk[kMaxK];                                   //   256 B

  float s_acc[4][4];
  #pragma unroll
  for (int nj = 0; nj < 4; ++nj) {
    s_acc[nj][0] = 0.0f;
    s_acc[nj][1] = 0.0f;
    s_acc[nj][2] = 0.0f;
    s_acc[nj][3] = 0.0f;
  }

  const __nv_bfloat16* k_base = k + (static_cast<int64_t>(b) * T * H + h_k) * K;
  const __nv_bfloat16* w_base = w + (static_cast<int64_t>(b) * T * HV + hv) * K;
  const __nv_bfloat16* u_base = u + (static_cast<int64_t>(b) * T * HV + hv) * V;
  const int k_stride = H * K;
  const int w_stride = HV * K;
  const int u_stride = HV * V;

  const int r0 = row_base + group;
  const int r1 = r0 + 8;

  for (int c = c_start; c < p_end; ++c) {
    const int t0 = c * kChunkSize;

    cp_async_load_64x64(s_W, w_base, w_stride, t0, T, K, tid);
    cp_async_load_64x32(s_U, u_base, u_stride, t0, T, v_base, V, tid);
    cp_async_commit();
    cp_async_load_64x64(s_K, k_base, k_stride, t0, T, K, tid);
    cp_async_commit();

    store_warp_16x32_to_smem_bf16(s_S, s_acc, row_base, group, t4);
    if (tid < kMaxK) {
      s_gk[tid] = (tid < K)
                      ? load_gk_elem(gk, b, c, hv, tid, T, NT, HV, K, gk_is_last_only)
                      : 0.0f;
    }

    cp_async_wait_group<1>();
    __syncthreads();

    float v_acc[4][4] = {{0.0f}};
    warp_gemm_nn_16x32x64(v_acc, s_W, s_S, row_base, lane);

    const int t_r0 = t0 + r0;
    const int t_r1 = t0 + r1;
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      const int c0 = nj * 8 + 2 * t4;
      const int v0 = v_base + c0;
      const __nv_bfloat162 u0_bf2 = *reinterpret_cast<const __nv_bfloat162*>(&s_U[r0 * kSmemStrideBF16_32 + c0]);
      const __nv_bfloat162 u1_bf2 = *reinterpret_cast<const __nv_bfloat162*>(&s_U[r1 * kSmemStrideBF16_32 + c0]);
      const float2 u0_f2 = __bfloat1622float2(u0_bf2);
      const float2 u1_f2 = __bfloat1622float2(u1_bf2);
      const float vn00 = (t_r0 < T && v0 < V) ? (u0_f2.x - v_acc[nj][0]) : 0.0f;
      const float vn01 = (t_r0 < T && v0 + 1 < V) ? (u0_f2.y - v_acc[nj][1]) : 0.0f;
      const float vn10 = (t_r1 < T && v0 < V) ? (u1_f2.x - v_acc[nj][2]) : 0.0f;
      const float vn11 = (t_r1 < T && v0 + 1 < V) ? (u1_f2.y - v_acc[nj][3]) : 0.0f;
      *reinterpret_cast<__nv_bfloat162*>(&s_U[r0 * kSmemStrideBF16_32 + c0]) = __floats2bfloat162_rn(vn00, vn01);
      *reinterpret_cast<__nv_bfloat162*>(&s_U[r1 * kSmemStrideBF16_32 + c0]) = __floats2bfloat162_rn(vn10, vn11);
    }

    cp_async_wait_all();
    __syncthreads();

    const float g0 = exp2f(s_gk[r0]);
    const float g1 = exp2f(s_gk[r1]);
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      s_acc[nj][0] *= g0;
      s_acc[nj][1] *= g0;
      s_acc[nj][2] *= g1;
      s_acc[nj][3] *= g1;
    }
    warp_gemm_tn_16x32x64(s_acc, s_K, s_U, row_base, lane);
    __syncthreads();
  }

  float* dst = (win_len > 0)
                   ? (h_init + ((static_cast<int64_t>(b) * P + target_p) * HV + hv) * K * V)
                   : (s_tilde + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * V);
  store_warp_16x32_to_gmem_f32(dst, s_acc, row_base, group, t4, v_base, K, V);
}

// ============================================================================
// Stage 1B v2: Fused NV_TILES <= 4 Backward dS_tilde (8 warps, 4x2 warp grid)
// Optimizations:
//   - Fuses up to 4 V-tiles (V = 128) into a single CTA (blockIdx.x = p - 1,
//     blockIdx.y = bh), loading Q, K, W, A once per chunk instead of 4x!
//   - 4x2 warp grid (each warp holds [16, 16] per V-tile): peak 40 accumulators
//     -> <= 128 regs, 0 local spills!
//   - XOR-swizzled SMEM (swz_bf16_64 + swz_bf16_32) with double-buffered dO
//     (+ dV_init when !FUSE_DV_INIT) and ldmatrix.x4 / ldmatrix.x4.trans.
//   - Static SMEM: 8192*5 + 4096 + 256 = 45,312 B (44.25 KiB <= 48,128 B -> 2 CTAs/SM).
// ============================================================================
template <int NV_TILES, bool FUSE_DV_INIT>
__global__ void __launch_bounds__(kFusedThreadsPerBlock, 1) gdn2_cp_prepare_s_bwd_v2_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ do_ptr,
    const __nv_bfloat16* __restrict__ dv_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const float* __restrict__ gk,
    const int16_t* __restrict__ bwd_win_len,
    const uint8_t* __restrict__ head_has_weak_bwd,
    float* __restrict__ ds_tilde,
    float* __restrict__ dh_init,
    float scale,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    bool gk_is_last_only,
    bool skip_strong_in_prepare) {
  static_assert(NV_TILES >= 1 && NV_TILES <= kMaxFusedVTiles, "NV_TILES must be in [1, 4]");

  const int p = static_cast<int>(blockIdx.x) + 1;  // 1 .. P-1
  const int bh = static_cast<int>(blockIdx.y);
  const int target_p = p - 1;
  const int win_len = static_cast<int>(bwd_win_len[static_cast<int64_t>(bh) * P + target_p]);

  if (skip_strong_in_prepare && win_len > 0 && head_has_weak_bwd[bh] == 0) {
    return;
  }

  const int b = bh / HV;
  const int hv = bh % HV;
  const int h_k = hv / (HV / H);

  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int warp = tid >> 5;                      // 0..7
  const int m_warp = warp >> 1;                   // 0..3
  const int n_warp = warp & 1;                    // 0..1
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const int row_base = m_warp * 16;
  const int col_base = n_warp * 16;
  const int r0 = row_base + group;
  const int r1 = r0 + 8;

  const int p_start = partition_chunk_start(p, NT, P);
  const int p_end = partition_chunk_end(p, NT, P);
  const int c_high = (win_len > 0) ? min(p_end, p_start + win_len) : p_end;

  // Total Static SMEM = 8192*5 + 4096 + 256 = 45,312 B (<= 48,128 B).
  alignas(16) __shared__ __nv_bfloat16 s_K[kChunkSize * kMaxK];                 // 8,192 B
  alignas(16) __shared__ __nv_bfloat16 s_Q[kChunkSize * kMaxK];                 // 8,192 B
  alignas(16) __shared__ __nv_bfloat16 s_W[kChunkSize * kMaxK];                 // 8,192 B
  alignas(16) __shared__ __nv_bfloat16 s_buf_A_or_dVinit[2 * kChunkSize * kTileV]; // 8,192 B
  alignas(16) __shared__ __nv_bfloat16 s_dO[2 * kChunkSize * kTileV];           // 8,192 B
  alignas(16) __shared__ __nv_bfloat16 s_S_dV[kChunkSize * kTileV];             // 4,096 B
  alignas(16) __shared__ float s_gk[kMaxK];                                     //   256 B

  float ds_acc[NV_TILES][2][4];
  #pragma unroll
  for (int t = 0; t < NV_TILES; ++t) {
    #pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      ds_acc[t][nj][0] = 0.0f;
      ds_acc[t][nj][1] = 0.0f;
      ds_acc[t][nj][2] = 0.0f;
      ds_acc[t][nj][3] = 0.0f;
    }
  }

  const __nv_bfloat16* q_base = q + (static_cast<int64_t>(b) * T * H + h_k) * K;
  const __nv_bfloat16* k_base = k + (static_cast<int64_t>(b) * T * H + h_k) * K;
  const __nv_bfloat16* w_base = w + (static_cast<int64_t>(b) * T * HV + hv) * K;
  const __nv_bfloat16* do_base = do_ptr + (static_cast<int64_t>(b) * T * HV + hv) * V;
  const __nv_bfloat16* dv_base = (!FUSE_DV_INIT && dv_ptr != nullptr)
                                     ? (dv_ptr + (static_cast<int64_t>(b) * T * HV + hv) * V)
                                     : nullptr;
  const __nv_bfloat16* a_base = FUSE_DV_INIT
                                    ? (a_ptr + (static_cast<int64_t>(b) * T * HV + hv) * kChunkSize)
                                    : nullptr;
  const int64_t qk_stride = static_cast<int64_t>(H) * K;
  const int64_t w_stride = static_cast<int64_t>(HV) * K;
  const int64_t v_stride = static_cast<int64_t>(HV) * V;
  const int64_t a_stride = static_cast<int64_t>(HV) * kChunkSize;

  #pragma unroll 1
  for (int c = c_high - 1; c >= p_start; --c) {
    const int t0 = c * kChunkSize;

    // Group 1: K, dO[0], (dV_init[0] if !FUSE_DV_INIT), gk
    cp_async_load_64x64_256t_swz(s_K, k_base, qk_stride, t0, T, K, tid);
    cp_async_load_64x32_256t_swz(&s_dO[0], do_base, v_stride, t0, T, 0, V, tid);
    if constexpr (!FUSE_DV_INIT) {
      cp_async_load_64x32_256t_swz(&s_buf_A_or_dVinit[0], dv_base, v_stride, t0, T, 0, V, tid);
    }
    cp_async_load_gk_16t(s_gk, gk, b, c, hv, T, NT, HV, K, gk_is_last_only, tid);
    cp_async_commit();

    // Group 2: Q, W, (A if FUSE_DV_INIT)
    cp_async_load_64x64_256t_swz(s_Q, q_base, qk_stride, t0, T, K, tid);
    cp_async_load_64x64_256t_swz(s_W, w_base, w_stride, t0, T, K, tid);
    if constexpr (FUSE_DV_INIT) {
      cp_async_load_64x64_256t_swz(s_buf_A_or_dVinit, a_base, a_stride, t0, T, kChunkSize, tid);
    }
    cp_async_commit();

    cp_async_wait_group<1>();  // Wait Group 1 (K, dO[0], gk), overlap Group 2 with K @ dS
    __syncthreads();

    const float g0 = exp2f(s_gk[r0]);
    const float g1 = exp2f(s_gk[r1]);

    #pragma unroll
    for (int t = 0; t < NV_TILES; ++t) {
      const int u_cur = t & 1;
      const int u_nxt = u_cur ^ 1;
      __nv_bfloat16* s_dO_cur = &s_dO[u_cur * (kChunkSize * kTileV)];
      __nv_bfloat16* s_dO_nxt = &s_dO[u_nxt * (kChunkSize * kTileV)];
      __nv_bfloat16* s_dVi_cur = &s_buf_A_or_dVinit[u_cur * (kChunkSize * kTileV)];
      __nv_bfloat16* s_dVi_nxt = &s_buf_A_or_dVinit[u_nxt * (kChunkSize * kTileV)];

      if (t + 1 < NV_TILES) {
        const int next_v_base = (t + 1) * kTileV;
        cp_async_load_64x32_256t_swz(s_dO_nxt, do_base, v_stride, t0, T, next_v_base, V, tid);
        if constexpr (!FUSE_DV_INIT) {
          cp_async_load_64x32_256t_swz(s_dVi_nxt, dv_base, v_stride, t0, T, next_v_base, V, tid);
        }
        cp_async_commit();
      }

      store_warp_16x16_to_smem_bf16_swz_32(s_S_dV, ds_acc[t], row_base, col_base, group, t4);
      __syncthreads();

      float dv_acc[2][4] = {{0.0f}};
      warp_gemm_nn_16x16x64_swz_64x32(dv_acc, s_K, s_S_dV, row_base, col_base, lane);

      if (t == 0) {
        if (t + 1 < NV_TILES) {
          cp_async_wait_group<1>();  // Wait Group 2 (Q, W, A) while keeping dO[t+1] in flight
        } else {
          cp_async_wait_group<0>();  // Wait Group 2 (Q, W, A)
        }
        if constexpr (FUSE_DV_INIT) {
          __syncthreads();
          for (int idx = tid; idx < kChunkSize * kChunkSize; idx += kFusedThreadsPerBlock) {
            const int row_a = idx >> 6;
            const int col_a = idx & 63;
            if (row_a < col_a || (t0 + row_a) >= T || (t0 + col_a) >= T) {
              s_buf_A_or_dVinit[swz_bf16_64(row_a, col_a)] = __float2bfloat16_rn(0.0f);
            }
          }
        }
      }
      __syncthreads();

      if constexpr (FUSE_DV_INIT) {
        warp_gemm_tn_16x16x64_swz_64x32(dv_acc, s_buf_A_or_dVinit, s_dO_cur, row_base, col_base, lane);
      } else {
        const int dv_row = row_base + (lane & 15);
        const int dv_col = col_base + ((lane >> 4) << 3);
        uint32_t dv_reg[4];
        ldmatrix_x4(dv_reg, smem_u32addr(&s_dVi_cur[swz_bf16_32(dv_row, dv_col)]));
        const float2 d00 = bf16x2_u32_to_f32x2(dv_reg[0]);
        const float2 d01 = bf16x2_u32_to_f32x2(dv_reg[1]);
        const float2 d10 = bf16x2_u32_to_f32x2(dv_reg[2]);
        const float2 d11 = bf16x2_u32_to_f32x2(dv_reg[3]);
        dv_acc[0][0] += d00.x;
        dv_acc[0][1] += d00.y;
        dv_acc[0][2] += d01.x;
        dv_acc[0][3] += d01.y;
        dv_acc[1][0] += d10.x;
        dv_acc[1][1] += d10.y;
        dv_acc[1][2] += d11.x;
        dv_acc[1][3] += d11.y;
      }

      store_warp_16x16_to_smem_bf16_swz_32(s_S_dV, dv_acc, row_base, col_base, group, t4);
      __syncthreads();

      #pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        ds_acc[t][nj][0] *= g0;
        ds_acc[t][nj][1] *= g0;
        ds_acc[t][nj][2] *= g1;
        ds_acc[t][nj][3] *= g1;
      }

      {
        float qd_acc[2][4] = {{0.0f}};
        warp_gemm_tn_16x16x64_swz_64x32(qd_acc, s_Q, s_dO_cur, row_base, col_base, lane);
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          ds_acc[t][nj][0] += qd_acc[nj][0] * scale;
          ds_acc[t][nj][1] += qd_acc[nj][1] * scale;
          ds_acc[t][nj][2] += qd_acc[nj][2] * scale;
          ds_acc[t][nj][3] += qd_acc[nj][3] * scale;
        }
      }

      {
        float wdv_acc[2][4] = {{0.0f}};
        warp_gemm_tn_16x16x64_swz_64x32(wdv_acc, s_W, s_S_dV, row_base, col_base, lane);
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          ds_acc[t][nj][0] -= wdv_acc[nj][0];
          ds_acc[t][nj][1] -= wdv_acc[nj][1];
          ds_acc[t][nj][2] -= wdv_acc[nj][2];
          ds_acc[t][nj][3] -= wdv_acc[nj][3];
        }
      }

      if (t + 1 < NV_TILES) {
        cp_async_wait_group<0>();
      }
      __syncthreads();
    }
  }

  float* dst = (win_len > 0)
                   ? (dh_init + ((static_cast<int64_t>(b) * P + target_p) * HV + hv) * K * V)
                   : (ds_tilde + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * V);
  #pragma unroll
  for (int t = 0; t < NV_TILES; ++t) {
    store_warp_16x16_to_gmem_f32(dst, ds_acc[t], row_base, col_base, group, t4, t * kTileV, K, V);
  }
}

// ============================================================================
// Stage 1B v1 / Overflow: Backward dS_tilde for single V-tile (V > 128 or use_v2=false)
// SMEM: 34,048 B (~33.25 KiB <= 48 KiB -> >=2 CTAs/SM on L40S sm_89)
// ============================================================================
__global__ void __launch_bounds__(kThreadsPerBlock, 2) gdn2_cp_prepare_s_bwd_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ do_ptr,
    const __nv_bfloat16* __restrict__ dv_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const float* __restrict__ gk,
    const int16_t* __restrict__ bwd_win_len,
    const uint8_t* __restrict__ head_has_weak_bwd,
    float* __restrict__ ds_tilde,
    float* __restrict__ dh_init,
    float scale,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    int iv_offset,
    bool gk_is_last_only,
    bool skip_strong_in_prepare) {
  const int iv = static_cast<int>(blockIdx.x) + iv_offset;
  const int p = static_cast<int>(blockIdx.y) + 1;  // 1 .. P-1
  const int bh = static_cast<int>(blockIdx.z);
  const int target_p = p - 1;
  const int win_len = static_cast<int>(bwd_win_len[static_cast<int64_t>(bh) * P + target_p]);

  if (skip_strong_in_prepare && win_len > 0 && head_has_weak_bwd[bh] == 0) {
    return;
  }

  const int b = bh / HV;
  const int hv = bh % HV;
  const int h_k = hv / (HV / H);
  const int v_base = iv * kTileV;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const int row_base = warp * 16;

  const int p_start = partition_chunk_start(p, NT, P);
  const int p_end = partition_chunk_end(p, NT, P);
  const int c_high = (win_len > 0) ? min(p_end, p_start + win_len) : p_end;

  alignas(16) __shared__ __nv_bfloat16 s_mat1[kChunkSize * kSmemStrideBF16_64];  // 9,216 B
  alignas(16) __shared__ __nv_bfloat16 s_mat2[kChunkSize * kSmemStrideBF16_64];  // 9,216 B
  alignas(16) __shared__ __nv_bfloat16 s_S[kMaxK * kSmemStrideBF16_32];          // 5,120 B
  alignas(16) __shared__ __nv_bfloat16 s_do[kChunkSize * kSmemStrideBF16_32];    // 5,120 B
  alignas(16) __shared__ __nv_bfloat16 s_dv[kChunkSize * kSmemStrideBF16_32];    // 5,120 B
  alignas(16) __shared__ float s_gk[kMaxK];                                      //   256 B

  float ds_acc[4][4];
  #pragma unroll
  for (int nj = 0; nj < 4; ++nj) {
    ds_acc[nj][0] = 0.0f;
    ds_acc[nj][1] = 0.0f;
    ds_acc[nj][2] = 0.0f;
    ds_acc[nj][3] = 0.0f;
  }

  const __nv_bfloat16* q_base = q + (static_cast<int64_t>(b) * T * H + h_k) * K;
  const __nv_bfloat16* k_base = k + (static_cast<int64_t>(b) * T * H + h_k) * K;
  const __nv_bfloat16* w_base = w + (static_cast<int64_t>(b) * T * HV + hv) * K;
  const __nv_bfloat16* do_base = do_ptr + (static_cast<int64_t>(b) * T * HV + hv) * V;
  const __nv_bfloat16* dv_base = (dv_ptr != nullptr) ? (dv_ptr + (static_cast<int64_t>(b) * T * HV + hv) * V) : nullptr;
  const int64_t a_batch_off = (static_cast<int64_t>(b) * T * HV + hv) * kChunkSize;
  const int64_t qk_stride = static_cast<int64_t>(H) * K;
  const int64_t w_stride = static_cast<int64_t>(HV) * K;
  const int64_t v_stride = static_cast<int64_t>(HV) * V;
  const bool fuse_dv_init = (a_ptr != nullptr);

  const int r0 = row_base + group;
  const int r1 = r0 + 8;

  #pragma unroll 1
  for (int c = c_high - 1; c >= p_start; --c) {
    const int t0 = c * kChunkSize;

    // 1) Async load K_c, dO_c, Q_c (and dV_c if not fused)
    cp_async_load_64x64(s_mat1, k_base, qk_stride, t0, T, K, tid);
    cp_async_load_64x32(s_do, do_base, v_stride, t0, T, v_base, V, tid);
    if (!fuse_dv_init) {
      cp_async_load_64x32(s_dv, dv_base, v_stride, t0, T, v_base, V, tid);
    }
    cp_async_commit();
    cp_async_load_64x64(s_mat2, q_base, qk_stride, t0, T, K, tid);
    cp_async_commit();

    store_warp_16x32_to_smem_bf16(s_S, ds_acc, row_base, group, t4);
    if (tid < kMaxK) {
      s_gk[tid] = (tid < K)
                      ? load_gk_elem(gk, b, c, hv, tid, T, NT, HV, K, gk_is_last_only)
                      : 0.0f;
    }

    cp_async_wait_group<1>();
    __syncthreads();

    // 2) dv_acc = K_c @ dS
    float dv_acc[4][4] = {{0.0f}};
    warp_gemm_nn_16x32x64(dv_acc, s_mat1, s_S, row_base, lane);
    __syncthreads();

    // 3) Add dv_init = tril(A)^T @ dO (fused) or precomputed dv in s_dv
    if (fuse_dv_init) {
      cp_async_load_64x64(s_mat1, a_ptr + a_batch_off, static_cast<int64_t>(HV) * kChunkSize, t0, T, kChunkSize, tid);
      cp_async_commit();
      cp_async_wait_all();
      __syncthreads();
      for (int idx = tid; idx < kChunkSize * kChunkSize; idx += kThreadsPerBlock) {
        const int row_a = idx >> 6;
        const int col_a = idx & 63;
        if (row_a < col_a || (t0 + row_a) >= T || (t0 + col_a) >= T) {
          s_mat1[row_a * kSmemStrideBF16_64 + col_a] = __float2bfloat16_rn(0.0f);
        }
      }
      __syncthreads();
      warp_gemm_tn_16x32x64(dv_acc, s_mat1, s_do, row_base, lane);
      store_warp_16x32_to_smem_bf16(s_dv, dv_acc, row_base, group, t4);
    } else {
      const int t_r0 = t0 + r0;
      const int t_r1 = t0 + r1;
      #pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int c0 = nj * 8 + 2 * t4;
        const int v0 = v_base + c0;
        const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_dv[r0 * kSmemStrideBF16_32 + c0]));
        const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_dv[r1 * kSmemStrideBF16_32 + c0]));
        const float v00 = (t_r0 < T && v0 < V) ? (dv_acc[nj][0] + d0.x) : 0.0f;
        const float v01 = (t_r0 < T && v0 + 1 < V) ? (dv_acc[nj][1] + d0.y) : 0.0f;
        const float v10 = (t_r1 < T && v0 < V) ? (dv_acc[nj][2] + d1.x) : 0.0f;
        const float v11 = (t_r1 < T && v0 + 1 < V) ? (dv_acc[nj][3] + d1.y) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(&s_dv[r0 * kSmemStrideBF16_32 + c0]) = __floats2bfloat162_rn(v00, v01);
        *reinterpret_cast<__nv_bfloat162*>(&s_dv[r1 * kSmemStrideBF16_32 + c0]) = __floats2bfloat162_rn(v10, v11);
      }
      cp_async_wait_all();
    }

    // Issue cp.async for W_c into s_mat1 while computing Q_c^T @ dO_c from s_mat2
    __syncthreads();
    cp_async_load_64x64(s_mat1, w_base, w_stride, t0, T, K, tid);
    cp_async_commit();

    // 4) Decay dS by exp2(gk_last) and add scale * (Q_c^T @ dO_c)
    const float g0 = exp2f(s_gk[r0]);
    const float g1 = exp2f(s_gk[r1]);
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      ds_acc[nj][0] *= g0;
      ds_acc[nj][1] *= g0;
      ds_acc[nj][2] *= g1;
      ds_acc[nj][3] *= g1;
    }

    float qd_acc[4][4] = {{0.0f}};
    warp_gemm_tn_16x32x64(qd_acc, s_mat2, s_do, row_base, lane);
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      ds_acc[nj][0] += qd_acc[nj][0] * scale;
      ds_acc[nj][1] += qd_acc[nj][1] * scale;
      ds_acc[nj][2] += qd_acc[nj][2] * scale;
      ds_acc[nj][3] += qd_acc[nj][3] * scale;
    }

    // 5) Wait for W_c and subtract W_c^T @ dv_c
    cp_async_wait_all();
    __syncthreads();

    float wdv_acc[4][4] = {{0.0f}};
    warp_gemm_tn_16x32x64(wdv_acc, s_mat1, s_dv, row_base, lane);
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      ds_acc[nj][0] -= wdv_acc[nj][0];
      ds_acc[nj][1] -= wdv_acc[nj][1];
      ds_acc[nj][2] -= wdv_acc[nj][2];
      ds_acc[nj][3] -= wdv_acc[nj][3];
    }
    __syncthreads();
  }

  float* dst = (win_len > 0)
                   ? (dh_init + ((static_cast<int64_t>(b) * P + target_p) * HV + hv) * K * V)
                   : (ds_tilde + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * V);
  store_warp_16x32_to_gmem_f32(dst, ds_acc, row_base, group, t4, v_base, K, V);
}

// ============================================================================
// Stage 1C: Standalone Cumulative Transition Matrix M_p [K, K]
// Used for uncached standalone backward and debug/test prepare_m_only.
// Optimizations:
//   - Register-resident FP32 accumulator m_acc[8][4] across all chunks
//   - 2-pass Ozaki BF16_hi + BF16_lo mma.sync.m16n8k16 (matching sm_fwd_v2)
//   - XOR-swizzled SMEM (swz_bf16_64 + swz_bf16_16): 18,688 B (<= 48 KiB)
//   - True-skips immediately when win_len_table != nullptr && win_len > 0
// ============================================================================
template <bool IS_BWD, bool ALL_PARTITIONS>
__global__ void __launch_bounds__(kThreadsPerBlock, 2) gdn2_cp_prepare_m_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ gk,
    const int16_t* __restrict__ win_len_table,
    float* __restrict__ m_out,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int P,
    bool gk_is_last_only) {
  const int p = ALL_PARTITIONS
                    ? static_cast<int>(blockIdx.x)
                    : (IS_BWD ? (static_cast<int>(blockIdx.x) + 1) : static_cast<int>(blockIdx.x));
  const int bh = static_cast<int>(blockIdx.y);

  if constexpr (!ALL_PARTITIONS) {
    const int target_p = IS_BWD ? (p - 1) : (p + 1);
    if (win_len_table != nullptr && win_len_table[static_cast<int64_t>(bh) * P + target_p] > 0) {
      return;
    }
  }

  const int b = bh / HV;
  const int hv = bh % HV;
  const int h_k = hv / (HV / H);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const int row_base = warp * 16;
  const int r0 = row_base + group;
  const int r1 = r0 + 8;

  const int p_start = partition_chunk_start(p, NT, P);
  const int p_end = partition_chunk_end(p, NT, P);
  const int n_chunks = p_end - p_start;

  // Total Static SMEM = 8,192 + 8,192 + 2,048 + 256 = 18,688 B (18.25 KiB <= 48,128 B).
  alignas(16) __shared__ __nv_bfloat16 s_A1[kChunkSize * kMaxK];  // 8,192 B
  alignas(16) __shared__ __nv_bfloat16 s_A2[kChunkSize * kMaxK];  // 8,192 B
  alignas(16) __shared__ __nv_bfloat16 s_M[kMaxK * kTileVSmall];  // 2,048 B
  alignas(16) __shared__ float s_gk[kMaxK];                       //   256 B

  // Initialize M = I_K directly in FP32 registers!
  float m_acc[8][4];
  #pragma unroll
  for (int nj = 0; nj < 8; ++nj) {
    const int c0 = nj * 8 + 2 * t4;
    m_acc[nj][0] = (r0 == c0 && r0 < K) ? 1.0f : 0.0f;
    m_acc[nj][1] = (r0 == c0 + 1 && r0 < K) ? 1.0f : 0.0f;
    m_acc[nj][2] = (r1 == c0 && r1 < K) ? 1.0f : 0.0f;
    m_acc[nj][3] = (r1 == c0 + 1 && r1 < K) ? 1.0f : 0.0f;
  }

  const __nv_bfloat16* k_base = k + (static_cast<int64_t>(b) * T * H + h_k) * K;
  const __nv_bfloat16* w_base = w + (static_cast<int64_t>(b) * T * HV + hv) * K;
  const int64_t k_stride = static_cast<int64_t>(H) * K;
  const int64_t w_stride = static_cast<int64_t>(HV) * K;

  #pragma unroll 1
  for (int step = 0; step < n_chunks; ++step) {
    const int c = IS_BWD ? (p_end - 1 - step) : (p_start + step);
    const int t0 = c * kChunkSize;

    if constexpr (IS_BWD) {
      cp_async_load_64x64_128t_swz(s_A1, k_base, k_stride, t0, T, K, tid);
      cp_async_load_64x64_128t_swz(s_A2, w_base, w_stride, t0, T, K, tid);
    } else {
      cp_async_load_64x64_128t_swz(s_A1, w_base, w_stride, t0, T, K, tid);
      cp_async_load_64x64_128t_swz(s_A2, k_base, k_stride, t0, T, K, tid);
    }
    cp_async_load_gk_16t(s_gk, gk, b, c, hv, T, NT, HV, K, gk_is_last_only, tid);
    cp_async_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    const float g0 = exp2f(s_gk[r0]);
    const float g1 = exp2f(s_gk[r1]);

    #pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      float t_col[2][4] = {{0.0f}};

      #pragma unroll
      for (int k_sub = 0; k_sub < 2; ++k_sub) {
        const int c0 = k_sub * 8 + 2 * t4;
        *reinterpret_cast<__nv_bfloat162*>(&s_M[swz_bf16_16(r0, c0)]) =
            __floats2bfloat162_rn(m_acc[cb * 2 + k_sub][0], m_acc[cb * 2 + k_sub][1]);
        *reinterpret_cast<__nv_bfloat162*>(&s_M[swz_bf16_16(r1, c0)]) =
            __floats2bfloat162_rn(m_acc[cb * 2 + k_sub][2], m_acc[cb * 2 + k_sub][3]);
      }
      __syncthreads();
      warp_gemm_nn_16x16x64_swz_64x16(t_col, s_A1, s_M, row_base, lane);
      __syncthreads();

      #pragma unroll
      for (int k_sub = 0; k_sub < 2; ++k_sub) {
        const int c0 = k_sub * 8 + 2 * t4;
        const float x00 = m_acc[cb * 2 + k_sub][0];
        const float x01 = m_acc[cb * 2 + k_sub][1];
        const float x10 = m_acc[cb * 2 + k_sub][2];
        const float x11 = m_acc[cb * 2 + k_sub][3];
        const __nv_bfloat16 h00 = __float2bfloat16_rn(x00);
        const __nv_bfloat16 h01 = __float2bfloat16_rn(x01);
        const __nv_bfloat16 h10 = __float2bfloat16_rn(x10);
        const __nv_bfloat16 h11 = __float2bfloat16_rn(x11);
        const __nv_bfloat16 l00 = __float2bfloat16_rn(x00 - __bfloat162float(h00));
        const __nv_bfloat16 l01 = __float2bfloat16_rn(x01 - __bfloat162float(h01));
        const __nv_bfloat16 l10 = __float2bfloat16_rn(x10 - __bfloat162float(h10));
        const __nv_bfloat16 l11 = __float2bfloat16_rn(x11 - __bfloat162float(h11));
        *reinterpret_cast<uint32_t*>(&s_M[swz_bf16_16(r0, c0)]) = pack_bf16x2(l00, l01);
        *reinterpret_cast<uint32_t*>(&s_M[swz_bf16_16(r1, c0)]) = pack_bf16x2(l10, l11);
      }
      __syncthreads();
      warp_gemm_nn_16x16x64_swz_64x16(t_col, s_A1, s_M, row_base, lane);
      __syncthreads();

      float dm_col[2][4] = {{0.0f}};
      #pragma unroll
      for (int k_sub = 0; k_sub < 2; ++k_sub) {
        const int c0 = k_sub * 8 + 2 * t4;
        *reinterpret_cast<__nv_bfloat162*>(&s_M[swz_bf16_16(r0, c0)]) =
            __floats2bfloat162_rn(t_col[k_sub][0], t_col[k_sub][1]);
        *reinterpret_cast<__nv_bfloat162*>(&s_M[swz_bf16_16(r1, c0)]) =
            __floats2bfloat162_rn(t_col[k_sub][2], t_col[k_sub][3]);
      }
      __syncthreads();
      warp_gemm_tn_16x16x64_swz_64x16(dm_col, s_A2, s_M, row_base, lane);
      __syncthreads();

      #pragma unroll
      for (int k_sub = 0; k_sub < 2; ++k_sub) {
        const int c0 = k_sub * 8 + 2 * t4;
        const float x00 = t_col[k_sub][0];
        const float x01 = t_col[k_sub][1];
        const float x10 = t_col[k_sub][2];
        const float x11 = t_col[k_sub][3];
        const __nv_bfloat16 h00 = __float2bfloat16_rn(x00);
        const __nv_bfloat16 h01 = __float2bfloat16_rn(x01);
        const __nv_bfloat16 h10 = __float2bfloat16_rn(x10);
        const __nv_bfloat16 h11 = __float2bfloat16_rn(x11);
        const __nv_bfloat16 l00 = __float2bfloat16_rn(x00 - __bfloat162float(h00));
        const __nv_bfloat16 l01 = __float2bfloat16_rn(x01 - __bfloat162float(h01));
        const __nv_bfloat16 l10 = __float2bfloat16_rn(x10 - __bfloat162float(h10));
        const __nv_bfloat16 l11 = __float2bfloat16_rn(x11 - __bfloat162float(h11));
        *reinterpret_cast<uint32_t*>(&s_M[swz_bf16_16(r0, c0)]) = pack_bf16x2(l00, l01);
        *reinterpret_cast<uint32_t*>(&s_M[swz_bf16_16(r1, c0)]) = pack_bf16x2(l10, l11);
      }
      __syncthreads();
      warp_gemm_tn_16x16x64_swz_64x16(dm_col, s_A2, s_M, row_base, lane);
      __syncthreads();

      #pragma unroll
      for (int k_sub = 0; k_sub < 2; ++k_sub) {
        m_acc[cb * 2 + k_sub][0] = g0 * m_acc[cb * 2 + k_sub][0] - dm_col[k_sub][0];
        m_acc[cb * 2 + k_sub][1] = g0 * m_acc[cb * 2 + k_sub][1] - dm_col[k_sub][1];
        m_acc[cb * 2 + k_sub][2] = g1 * m_acc[cb * 2 + k_sub][2] - dm_col[k_sub][2];
        m_acc[cb * 2 + k_sub][3] = g1 * m_acc[cb * 2 + k_sub][3] - dm_col[k_sub][3];
      }
    }
  }

  float* dst = m_out + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * K;
  #pragma unroll
  for (int nj = 0; nj < 8; ++nj) {
    const int c0 = nj * 8 + 2 * t4;
    if (r0 < K && c0 + 1 < K) {
      *reinterpret_cast<float2*>(&dst[static_cast<int64_t>(r0) * K + c0]) =
          make_float2(m_acc[nj][0], m_acc[nj][1]);
    }
    if (r1 < K && c0 + 1 < K) {
      *reinterpret_cast<float2*>(&dst[static_cast<int64_t>(r1) * K + c0]) =
          make_float2(m_acc[nj][2], m_acc[nj][3]);
    }
  }
}

}  // namespace

void launch_cp_prepare_fwd(
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const __nv_bfloat16* u,
    const float* gk,
    const int16_t* fwd_win_len,
    const int16_t* bwd_win_len,
    const uint8_t* head_has_weak_fwd,
    float* s_tilde,
    float* h_init,
    float* m_fwd,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    bool gk_is_last_only,
    bool skip_strong_in_prepare,
    cudaStream_t stream,
    bool use_v2) {
  if (P <= 1) return;
  const int nv = (V + kTileV - 1) / kTileV;
  const int fused_tiles = (nv < kMaxFusedVTiles) ? nv : kMaxFusedVTiles;
  const int grid_p = (bwd_win_len != nullptr) ? P : (P - 1);
  const dim3 grid_fused(static_cast<unsigned int>(grid_p), static_cast<unsigned int>(B * HV));
  const dim3 block_fused(kFusedThreadsPerBlock);

  if (use_v2) {
    switch (fused_tiles) {
      case 1:
        gdn2_cp_prepare_sm_fwd_v2_kernel<1><<<grid_fused, block_fused, 0, stream>>>(
            k, w, u, gk, fwd_win_len, bwd_win_len, head_has_weak_fwd, s_tilde, h_init, m_fwd,
            T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
        break;
      case 2:
        gdn2_cp_prepare_sm_fwd_v2_kernel<2><<<grid_fused, block_fused, 0, stream>>>(
            k, w, u, gk, fwd_win_len, bwd_win_len, head_has_weak_fwd, s_tilde, h_init, m_fwd,
            T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
        break;
      case 3:
        gdn2_cp_prepare_sm_fwd_v2_kernel<3><<<grid_fused, block_fused, 0, stream>>>(
            k, w, u, gk, fwd_win_len, bwd_win_len, head_has_weak_fwd, s_tilde, h_init, m_fwd,
            T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
        break;
      default:
        gdn2_cp_prepare_sm_fwd_v2_kernel<4><<<grid_fused, block_fused, 0, stream>>>(
            k, w, u, gk, fwd_win_len, bwd_win_len, head_has_weak_fwd, s_tilde, h_init, m_fwd,
            T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
        break;
    }
  } else {
    switch (fused_tiles) {
      case 1:
        gdn2_cp_prepare_sm_fwd_kernel<1><<<grid_fused, block_fused, 0, stream>>>(
            k, w, u, gk, fwd_win_len, bwd_win_len, head_has_weak_fwd, s_tilde, h_init, m_fwd,
            T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
        break;
      case 2:
        gdn2_cp_prepare_sm_fwd_kernel<2><<<grid_fused, block_fused, 0, stream>>>(
            k, w, u, gk, fwd_win_len, bwd_win_len, head_has_weak_fwd, s_tilde, h_init, m_fwd,
            T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
        break;
      case 3:
        gdn2_cp_prepare_sm_fwd_kernel<3><<<grid_fused, block_fused, 0, stream>>>(
            k, w, u, gk, fwd_win_len, bwd_win_len, head_has_weak_fwd, s_tilde, h_init, m_fwd,
            T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
        break;
      default:
        gdn2_cp_prepare_sm_fwd_kernel<4><<<grid_fused, block_fused, 0, stream>>>(
            k, w, u, gk, fwd_win_len, bwd_win_len, head_has_weak_fwd, s_tilde, h_init, m_fwd,
            T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
        break;
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Arbitrary V > 128 overflow tiles: S-only without redundantly recomputing M_fwd.
  if (nv > kMaxFusedVTiles) {
    const dim3 grid_s(
        static_cast<unsigned int>(nv - kMaxFusedVTiles),
        static_cast<unsigned int>(P - 1),
        static_cast<unsigned int>(B * HV));
    const dim3 block_s(kThreadsPerBlock);
    gdn2_cp_prepare_s_fwd_kernel<<<grid_s, block_s, 0, stream>>>(
        k, w, u, gk, fwd_win_len, head_has_weak_fwd, s_tilde, h_init,
        T, NT, H, HV, K, V, P, kMaxFusedVTiles, gk_is_last_only, skip_strong_in_prepare);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void launch_cp_prepare_bwd(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* dv_ptr,
    const __nv_bfloat16* a_ptr,
    const float* gk,
    const int16_t* bwd_win_len,
    const uint8_t* head_has_weak_bwd,
    float* ds_tilde,
    float* dh_init,
    float* m_bwd,
    float scale,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    bool gk_is_last_only,
    bool skip_strong_in_prepare,
    bool compute_m,
    cudaStream_t stream,
    bool use_v2) {
  if (P <= 1) return;
  const int nv = (V + kTileV - 1) / kTileV;
  const dim3 block(kThreadsPerBlock);

  if (use_v2) {
    const int fused_tiles = (nv < kMaxFusedVTiles) ? nv : kMaxFusedVTiles;
    const dim3 grid_fused(static_cast<unsigned int>(P - 1), static_cast<unsigned int>(B * HV));
    const dim3 block_fused(kFusedThreadsPerBlock);
    const bool fuse_dv_init = (a_ptr != nullptr);
    if (fuse_dv_init) {
      switch (fused_tiles) {
        case 1:
          gdn2_cp_prepare_s_bwd_v2_kernel<1, true><<<grid_fused, block_fused, 0, stream>>>(
              q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
              ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
          break;
        case 2:
          gdn2_cp_prepare_s_bwd_v2_kernel<2, true><<<grid_fused, block_fused, 0, stream>>>(
              q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
              ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
          break;
        case 3:
          gdn2_cp_prepare_s_bwd_v2_kernel<3, true><<<grid_fused, block_fused, 0, stream>>>(
              q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
              ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
          break;
        default:
          gdn2_cp_prepare_s_bwd_v2_kernel<4, true><<<grid_fused, block_fused, 0, stream>>>(
              q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
              ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
          break;
      }
    } else {
      switch (fused_tiles) {
        case 1:
          gdn2_cp_prepare_s_bwd_v2_kernel<1, false><<<grid_fused, block_fused, 0, stream>>>(
              q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
              ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
          break;
        case 2:
          gdn2_cp_prepare_s_bwd_v2_kernel<2, false><<<grid_fused, block_fused, 0, stream>>>(
              q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
              ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
          break;
        case 3:
          gdn2_cp_prepare_s_bwd_v2_kernel<3, false><<<grid_fused, block_fused, 0, stream>>>(
              q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
              ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
          break;
        default:
          gdn2_cp_prepare_s_bwd_v2_kernel<4, false><<<grid_fused, block_fused, 0, stream>>>(
              q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
              ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, gk_is_last_only, skip_strong_in_prepare);
          break;
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (nv > kMaxFusedVTiles) {
      const dim3 grid_s(
          static_cast<unsigned int>(nv - kMaxFusedVTiles),
          static_cast<unsigned int>(P - 1),
          static_cast<unsigned int>(B * HV));
      gdn2_cp_prepare_s_bwd_kernel<<<grid_s, block, 0, stream>>>(
          q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
          ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, kMaxFusedVTiles, gk_is_last_only, skip_strong_in_prepare);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  } else {
    const dim3 grid_s(static_cast<unsigned int>(nv), static_cast<unsigned int>(P - 1), static_cast<unsigned int>(B * HV));
    gdn2_cp_prepare_s_bwd_kernel<<<grid_s, block, 0, stream>>>(
        q, k, w, do_ptr, dv_ptr, a_ptr, gk, bwd_win_len, head_has_weak_bwd,
        ds_tilde, dh_init, scale, T, NT, H, HV, K, V, P, 0, gk_is_last_only, skip_strong_in_prepare);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (compute_m) {
    const dim3 grid_m(static_cast<unsigned int>(P - 1), static_cast<unsigned int>(B * HV));
    gdn2_cp_prepare_m_kernel<true, false><<<grid_m, block, 0, stream>>>(
        k, w, gk, bwd_win_len, m_bwd, T, NT, H, HV, K, P, gk_is_last_only);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void launch_cp_prepare_m_only(
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const float* gk,
    const int16_t* win_len_table,
    float* m_out,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int P,
    bool gk_is_last_only,
    bool is_bwd,
    cudaStream_t stream) {
  if (P <= 0) return;
  const dim3 block(kThreadsPerBlock);
  if (win_len_table == nullptr) {
    const dim3 grid(static_cast<unsigned int>(P), static_cast<unsigned int>(B * HV));
    if (is_bwd) {
      gdn2_cp_prepare_m_kernel<true, true><<<grid, block, 0, stream>>>(
          k, w, gk, nullptr, m_out, T, NT, H, HV, K, P, gk_is_last_only);
    } else {
      gdn2_cp_prepare_m_kernel<false, true><<<grid, block, 0, stream>>>(
          k, w, gk, nullptr, m_out, T, NT, H, HV, K, P, gk_is_last_only);
    }
  } else {
    if (P <= 1) return;
    const dim3 grid(static_cast<unsigned int>(P - 1), static_cast<unsigned int>(B * HV));
    if (is_bwd) {
      gdn2_cp_prepare_m_kernel<true, false><<<grid, block, 0, stream>>>(
          k, w, gk, win_len_table, m_out, T, NT, H, HV, K, P, gk_is_last_only);
    } else {
      gdn2_cp_prepare_m_kernel<false, false><<<grid, block, 0, stream>>>(
          k, w, gk, win_len_table, m_out, T, NT, H, HV, K, P, gk_is_last_only);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gdn2_cp
