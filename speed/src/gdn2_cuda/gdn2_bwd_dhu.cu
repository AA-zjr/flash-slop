#include "gdn2_cuda_common.cuh"

#include <cuda_bf16.h>

namespace gdn2_cuda {

namespace {

constexpr int kDhuBT = 64;

constexpr uint32_t kDhuFlagGkLastOnly = 1u << 0;
constexpr uint32_t kDhuFlagGkFp32     = 1u << 1;
constexpr uint32_t kDhuFlagHasDht     = 1u << 2;
constexpr uint32_t kDhuFlagDhtFp32    = 1u << 3;
constexpr uint32_t kDhuFlagHasH0      = 1u << 4;

template <int COLS>
__device__ __forceinline__ int swz_bf16(int row, int col) {
  if constexpr (COLS == 64) {
    return swz_bf16_64(row, col);
  } else if constexpr (COLS == 32) {
    return swz_bf16_32(row, col);
  } else {
    return swz_bf16_16(row, col);
  }
}

__device__ __forceinline__ void mma_m16n8k16_bf16_b2(
    float d[4],
    const uint32_t a[4],
    uint32_t b0,
    uint32_t b1,
    const float c[4]) {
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

template <int COLS, int N_THREADS>
__device__ __forceinline__ void load_bf16_64xC_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int tid) {
  constexpr int kChunksPerRow = COLS / 8;
  constexpr int kTotalChunks = kDhuBT * kChunksPerRow;
  constexpr int kPasses = (kTotalChunks + N_THREADS - 1) / N_THREADS;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int idx = p * N_THREADS + tid;
    if (idx < kTotalChunks) {
      const int r = idx / kChunksPerRow;
      const int c = (idx % kChunksPerRow) * 8;
      const bool pred = (r < valid_rows);
      const void* src_ptr = pred
          ? static_cast<const void*>(g_src + static_cast<int64_t>(r) * row_stride + c)
          : static_cast<const void*>(g_src);
      cp_async_cg_16_pred(
          s_dst + swz_bf16<COLS>(r, c),
          src_ptr,
          pred);
    }
  }
}

// C[16, 16] += A[16, K_RED] @ B[K_RED, 16] (both swizzled row-major)
template <int A_COLS, int B_COLS, int K_RED>
__device__ __forceinline__ void warp_mma_nn_2(
    float acc[2][4],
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
    uint32_t b[4];
    ldmatrix_x4(a, smem_u32addr(s_A + swz_bf16<A_COLS>(a_r, kk + a_c_off)));
    ldmatrix_x4_trans(
        b, smem_u32addr(s_B + swz_bf16<B_COLS>(kk + b_r_off, b_col_base + b_c_off)));
    mma_m16n8k16_bf16_b2(acc[0], a, b[0], b[1], acc[0]);
    mma_m16n8k16_bf16_b2(acc[1], a, b[2], b[3], acc[1]);
  }
}

// C[16, 16] += A_orig^T[16, K_RED] @ B[K_RED, 16] (A_orig is [K_RED, A_COLS] swizzled)
template <int A_COLS, int B_COLS, int K_RED>
__device__ __forceinline__ void warp_mma_tn_2(
    float acc[2][4],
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
    uint32_t b[4];
    ldmatrix_x4_trans(a, smem_u32addr(s_A_orig + swz_bf16<A_COLS>(kk + a_k_off, a_m_off)));
    ldmatrix_x4_trans(
        b, smem_u32addr(s_B + swz_bf16<B_COLS>(kk + b_r_off, b_col_base + b_c_off)));
    mma_m16n8k16_bf16_b2(acc[0], a, b[0], b[1], acc[0]);
    mma_m16n8k16_bf16_b2(acc[1], a, b[2], b[3], acc[1]);
  }
}

// C[16, 16] += (tril(A_orig))^T[16, 64] @ B[64, BV] (A_orig is [64, 64] swizzled)
// Keeps only entries A_orig[j, i] where j >= i (i.e., i <= j in transposed matrix),
// skipping strictly lower 16x16 blocks and masking the single diagonal 16x16 block in-register.
template <int B_COLS>
__device__ __forceinline__ void warp_mma_tril_at_do(
    float acc[2][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_do,
    int a_col_base,
    int b_col_base,
    int lane) {
  const int a_k_off = (lane & 7) + ((lane & 16) >> 1);
  const int a_m_off = a_col_base + (lane & 8);
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;
  const uint32_t m_lo = ((lane >> 2) <= ((lane & 3) * 2)) ? 0x0000ffffu : 0u;
  const uint32_t m_hi = ((lane >> 2) <= ((lane & 3) * 2 + 1)) ? 0xffff0000u : 0u;
  const uint32_t diag_mask03 = m_lo | m_hi;

#pragma unroll
  for (int kk = 0; kk < kDhuBT; kk += 16) {
    if (kk < a_col_base) {
      continue;
    }
    uint32_t a[4];
    uint32_t b[4];
    ldmatrix_x4_trans(a, smem_u32addr(s_A + swz_bf16_64(kk + a_k_off, a_m_off)));
    if (kk == a_col_base) {
      a[0] &= diag_mask03;
      a[1] = 0u;
      a[3] &= diag_mask03;
    }
    ldmatrix_x4_trans(
        b, smem_u32addr(s_do + swz_bf16<B_COLS>(kk + b_r_off, b_col_base + b_c_off)));
    mma_m16n8k16_bf16_b2(acc[0], a, b[0], b[1], acc[0]);
    mma_m16n8k16_bf16_b2(acc[1], a, b[2], b[3], acc[1]);
  }
}

template <int DST_COLS>
__device__ __forceinline__ void store_mma_16x16_to_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const float acc[2][4],
    int row_base,
    int col_base,
    int lane,
    bool mask_valid_rows,
    int valid_rows) {
  const int r0 = row_base + (lane >> 2);
  const int r1 = r0 + 8;
  const int c_off = (lane & 3) << 1;
  const bool v0 = !mask_valid_rows || (r0 < valid_rows);
  const bool v1 = !mask_valid_rows || (r1 < valid_rows);
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int c = col_base + n * 8 + c_off;
    const uint32_t p0 = v0 ? f32x2_to_bf16x2_u32(acc[n][0], acc[n][1]) : 0u;
    const uint32_t p1 = v1 ? f32x2_to_bf16x2_u32(acc[n][2], acc[n][3]) : 0u;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16<DST_COLS>(r0, c)) = p0;
    *reinterpret_cast<uint32_t*>(s_dst + swz_bf16<DST_COLS>(r1, c)) = p1;
  }
}

template <int K_DIM, int BV, bool FUSE_DV_INIT>
__global__ __launch_bounds__(128 * (BV / 16), 2)
void gdn2_bwd_dhu_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const void* __restrict__ gk,
    const __nv_bfloat16* __restrict__ do_ptr,
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ dv,
    const void* __restrict__ dht,
    __nv_bfloat16* __restrict__ dh,
    float* __restrict__ dh0,
    __nv_bfloat16* __restrict__ dv2,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int V,
    float scale,
    uint32_t flags) {
  static_assert(K_DIM == 32 || K_DIM == 64, "K_DIM must be 32 or 64");
  static_assert(BV == 16 || BV == 32, "BV must be 16 or 32");

  constexpr int kThreads = 128 * (BV / 16);  // 128 for BV=16, 256 for BV=32
  constexpr int kDoStages = (BV == 16) ? 4 : 2;
  constexpr int kWarpsV = BV / 16;           // 1 for BV=16, 2 for BV=32
  constexpr int kKWarpsActive = K_DIM / 16;  // 2 for K=32, 4 for K=64

  const bool gk_is_last_only = (flags & kDhuFlagGkLastOnly) != 0u;
  const bool gk_is_fp32      = (flags & kDhuFlagGkFp32) != 0u;
  const bool use_dht         = (flags & kDhuFlagHasDht) != 0u;
  const bool dht_is_fp32     = (flags & kDhuFlagDhtFp32) != 0u;
  const bool use_h0          = (flags & kDhuFlagHasH0) != 0u;

  // Static SMEM:
  //   BV=16: 32,768 + 8,192 + 2,048 + 256 = 43,264 B (<= 48,128 B -> cuobjdump <= 44,288 B)
  //   BV=32: 32,768 + 8,192 + 4,096 + 256 = 45,312 B (<= 48,128 B -> cuobjdump <= 46,336 B)
  alignas(16) __shared__ __nv_bfloat16 s_mat[4][kDhuBT * kDhuBT];
  alignas(16) __shared__ __nv_bfloat16 s_do[kDoStages][kDhuBT * BV];
  alignas(16) __shared__ __nv_bfloat16 s_dh_dv[kDhuBT * BV];
  alignas(16) __shared__ float s_gk[kDhuBT];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = (kWarpsV == 1) ? warp_id : (warp_id >> 1);
  const int wn = (kWarpsV == 1) ? 0 : (warp_id & 1);
  const bool active_k_warp = (wm < kKWarpsActive);

  const int i_v = blockIdx.x;
  const int i_nh = blockIdx.y;
  const int i_b = i_nh / HV;
  const int i_hv = i_nh % HV;
  const int i_h_qk = i_hv / (HV / H);
  const int v_off = i_v * BV;

  const int64_t hk_stride = static_cast<int64_t>(H) * K_DIM;
  const int64_t hvk_stride = static_cast<int64_t>(HV) * K_DIM;
  const int64_t hvv_stride = static_cast<int64_t>(HV) * V;
  const int64_t ha_stride = static_cast<int64_t>(HV) * kDhuBT;
  const int64_t state_kv_stride = static_cast<int64_t>(K_DIM) * V;
  const int64_t state_hv_stride = static_cast<int64_t>(HV) * state_kv_stride;

  const int64_t bos = static_cast<int64_t>(i_b) * T;
  const int64_t boh = static_cast<int64_t>(i_b) * NT;

  const __nv_bfloat16* const q_base = q + (bos * H + i_h_qk) * K_DIM;
  const __nv_bfloat16* const k_base = k + (bos * H + i_h_qk) * K_DIM;
  const __nv_bfloat16* const w_base = w + (bos * HV + i_hv) * K_DIM;
  const __nv_bfloat16* const do_base = do_ptr + (bos * HV + i_hv) * V + v_off;
  const __nv_bfloat16* const A_base = FUSE_DV_INIT ? (A + (bos * HV + i_hv) * kDhuBT) : nullptr;
  const __nv_bfloat16* const dv_base = FUSE_DV_INIT ? nullptr : (dv + (bos * HV + i_hv) * V + v_off);
  __nv_bfloat16* const dh_base = dh + (boh * HV + i_hv) * state_kv_stride + v_off;
  __nv_bfloat16* const dv2_base = dv2 + (bos * HV + i_hv) * V + v_off;

  const int64_t gk_head_off = gk_is_last_only
      ? ((boh * HV + i_hv) * K_DIM)
      : ((bos * HV + i_hv) * K_DIM);
  const int64_t state_end_off = static_cast<int64_t>(i_nh) * state_kv_stride + v_off;

  // Initialize b_dh[K, BV] in FP32 registers (from dht if provided, else 0).
  float r_dh[2][4] = {};
  if (use_dht && active_k_warp) {
    const int r0 = wm * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_off = (lane & 3) << 1;
    if (dht_is_fp32) {
      const float* const dht_f = static_cast<const float*>(dht) + state_end_off;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int c = wn * 16 + n * 8 + c_off;
        const float2 d0 = *reinterpret_cast<const float2*>(dht_f + static_cast<int64_t>(r0) * V + c);
        const float2 d1 = *reinterpret_cast<const float2*>(dht_f + static_cast<int64_t>(r1) * V + c);
        r_dh[n][0] = d0.x;
        r_dh[n][1] = d0.y;
        r_dh[n][2] = d1.x;
        r_dh[n][3] = d1.y;
      }
    } else {
      const __nv_bfloat16* const dht_b = static_cast<const __nv_bfloat16*>(dht) + state_end_off;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int c = wn * 16 + n * 8 + c_off;
        const float2 d0 = bf16x2_u32_to_f32x2(
            *reinterpret_cast<const uint32_t*>(dht_b + static_cast<int64_t>(r0) * V + c));
        const float2 d1 = bf16x2_u32_to_f32x2(
            *reinterpret_cast<const uint32_t*>(dht_b + static_cast<int64_t>(r1) * V + c));
        r_dh[n][0] = d0.x;
        r_dh[n][1] = d0.y;
        r_dh[n][2] = d1.x;
        r_dh[n][3] = d1.y;
      }
    }
  }

  // Prologue: enqueue 4 cp.async groups for the last chunk c = NT - 1.
  {
    const int c_last = NT - 1;
    const int64_t t0_last = static_cast<int64_t>(c_last) * kDhuBT;
    const int L_last = T - static_cast<int>(t0_last);
    const int do_slot = c_last & (kDoStages - 1);

    load_bf16_64xC_swz<K_DIM, kThreads>(
        s_mat[0], k_base + t0_last * hk_stride, hk_stride, L_last, tid);
    cp_async_commit();

    if constexpr (FUSE_DV_INIT) {
      load_bf16_64xC_swz<kDhuBT, kThreads>(
          s_mat[1], A_base + t0_last * ha_stride, ha_stride, L_last, tid);
    } else {
      load_bf16_64xC_swz<BV, kThreads>(
          s_mat[1], dv_base + t0_last * hvv_stride, hvv_stride, L_last, tid);
    }
    load_bf16_64xC_swz<BV, kThreads>(
        s_do[do_slot], do_base + t0_last * hvv_stride, hvv_stride, L_last, tid);
    cp_async_commit();

    load_bf16_64xC_swz<K_DIM, kThreads>(
        s_mat[2], q_base + t0_last * hk_stride, hk_stride, L_last, tid);
    cp_async_commit();

    load_bf16_64xC_swz<K_DIM, kThreads>(
        s_mat[3], w_base + t0_last * hvk_stride, hvk_stride, L_last, tid);
    cp_async_commit();
  }

  // Reverse recurrence across chunks c = NT - 1 down to 0.
  for (int c = NT - 1; c >= 0; --c) {
    const int64_t t0 = static_cast<int64_t>(c) * kDhuBT;
    const int L = (c == NT - 1) ? (T - static_cast<int>(t0)) : kDhuBT;
    const int do_cur = c & (kDoStages - 1);
    const int do_nxt = (c - 1) & (kDoStages - 1);
    const bool has_next = (c > 0);
    const int64_t t0_next = static_cast<int64_t>(c - 1) * kDhuBT;

    // 1. Pack bf16(b_dh) into s_dh_dv while waiting for k_c in s_mat[0].
    if (active_k_warp) {
      store_mma_16x16_to_swz<BV>(s_dh_dv, r_dh, wm * 16, wn * 16, lane, false, kDhuBT);
    }
    cp_async_wait_group<3>();
    __syncthreads();

    // 2. Coalesced 128-bit store s_dh_dv -> dh[c], compute r_dv = k_c @ dh, prefetch k_{c-1}.
    {
      constexpr int kDhChunksPerRow = BV / 8;
      constexpr int kDhTotalChunks = K_DIM * kDhChunksPerRow;
      if (tid < kDhTotalChunks) {
        const int r = tid / kDhChunksPerRow;
        const int col = (tid % kDhChunksPerRow) * 8;
        const uint4 val = *reinterpret_cast<const uint4*>(s_dh_dv + swz_bf16<BV>(r, col));
        *reinterpret_cast<uint4*>(
            dh_base + static_cast<int64_t>(c) * state_hv_stride + static_cast<int64_t>(r) * V + col) =
            val;
      }
    }

    float r_dv[2][4] = {};
    warp_mma_nn_2<K_DIM, BV, K_DIM>(r_dv, s_mat[0], s_dh_dv, wm * 16, wn * 16, lane);
    __syncthreads();

    if (has_next) {
      load_bf16_64xC_swz<K_DIM, kThreads>(
          s_mat[0], k_base + t0_next * hk_stride, hk_stride, kDhuBT, tid);
      cp_async_commit();
    }

    // 3. Wait for (A_c/dv_c + do_c), compute r_dv += tril(A_c)^T @ do_c (or dv_c),
    //    stage bf16(r_dv) in s_dh_dv, and load exp2(gk_last) into s_gk.
    if (has_next) {
      cp_async_wait_group<3>();
    } else {
      cp_async_wait_group<2>();
    }
    __syncthreads();

    if constexpr (FUSE_DV_INIT) {
      warp_mma_tril_at_do<BV>(r_dv, s_mat[1], s_do[do_cur], wm * 16, wn * 16, lane);
    } else {
      const int r0 = wm * 16 + (lane >> 2);
      const int r1 = r0 + 8;
      const int c_off = (lane & 3) << 1;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int col = wn * 16 + n * 8 + c_off;
        const float2 d0 = bf16x2_u32_to_f32x2(
            *reinterpret_cast<const uint32_t*>(s_mat[1] + swz_bf16<BV>(r0, col)));
        const float2 d1 = bf16x2_u32_to_f32x2(
            *reinterpret_cast<const uint32_t*>(s_mat[1] + swz_bf16<BV>(r1, col)));
        r_dv[n][0] += d0.x;
        r_dv[n][1] += d0.y;
        r_dv[n][2] += d1.x;
        r_dv[n][3] += d1.y;
      }
    }

    store_mma_16x16_to_swz<BV>(s_dh_dv, r_dv, wm * 16, wn * 16, lane, true, L);

    if (tid < K_DIM) {
      const int64_t gk_idx = gk_head_off +
          (gk_is_last_only ? static_cast<int64_t>(c) : (t0 + L - 1)) * hvk_stride + tid;
      const float gk_val = gk_is_fp32
          ? static_cast<const float*>(gk)[gk_idx]
          : __bfloat162float(static_cast<const __nv_bfloat16*>(gk)[gk_idx]);
      s_gk[tid] = fast_exp2(gk_val);
    }
    __syncthreads();

    // Emit coalesced 128-bit dv2[c] stores from s_dh_dv and prefetch (A_{c-1}/dv_{c-1} + do_{c-1}).
    {
      constexpr int kDvChunksPerRow = BV / 8;
      constexpr int kDvTotalChunks = kDhuBT * kDvChunksPerRow;
      if (tid < kDvTotalChunks) {
        const int r = tid / kDvChunksPerRow;
        if (r < L) {
          const int col = (tid % kDvChunksPerRow) * 8;
          const uint4 val = *reinterpret_cast<const uint4*>(s_dh_dv + swz_bf16<BV>(r, col));
          *reinterpret_cast<uint4*>(
              dv2_base + (t0 + r) * hvv_stride + col) = val;
        }
      }
    }

    if (has_next) {
      if constexpr (FUSE_DV_INIT) {
        load_bf16_64xC_swz<kDhuBT, kThreads>(
            s_mat[1], A_base + t0_next * ha_stride, ha_stride, kDhuBT, tid);
      } else {
        load_bf16_64xC_swz<BV, kThreads>(
            s_mat[1], dv_base + t0_next * hvv_stride, hvv_stride, kDhuBT, tid);
      }
      load_bf16_64xC_swz<BV, kThreads>(
          s_do[do_nxt], do_base + t0_next * hvv_stride, hvv_stride, kDhuBT, tid);
      cp_async_commit();
    }

    // 4. Wait for q_c in s_mat[2], decay b_dh by exp2(gk_last), add scale * (q_c^T @ do_c),
    //    and prefetch q_{c-1}.
    if (has_next) {
      cp_async_wait_group<3>();
    } else {
      cp_async_wait_group<1>();
    }
    __syncthreads();

    if (active_k_warp) {
      float r_qdo[2][4] = {};
      warp_mma_tn_2<K_DIM, BV, kDhuBT>(
          r_qdo, s_mat[2], s_do[do_cur], wm * 16, wn * 16, lane);
      const int r0 = wm * 16 + (lane >> 2);
      const int r1 = r0 + 8;
      const float e0 = s_gk[r0];
      const float e1 = s_gk[r1];
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        r_dh[n][0] = fmaf(r_qdo[n][0], scale, r_dh[n][0] * e0);
        r_dh[n][1] = fmaf(r_qdo[n][1], scale, r_dh[n][1] * e0);
        r_dh[n][2] = fmaf(r_qdo[n][2], scale, r_dh[n][2] * e1);
        r_dh[n][3] = fmaf(r_qdo[n][3], scale, r_dh[n][3] * e1);
      }
    }
    __syncthreads();

    if (has_next) {
      load_bf16_64xC_swz<K_DIM, kThreads>(
          s_mat[2], q_base + t0_next * hk_stride, hk_stride, kDhuBT, tid);
      cp_async_commit();
    }

    // 5. Wait for w_c in s_mat[3], subtract w_c^T @ dv2_c from b_dh, and prefetch w_{c-1}.
    if (has_next) {
      cp_async_wait_group<3>();
    } else {
      cp_async_wait_group<0>();
    }
    __syncthreads();

    if (active_k_warp) {
      float r_wdv[2][4] = {};
      warp_mma_tn_2<K_DIM, BV, kDhuBT>(
          r_wdv, s_mat[3], s_dh_dv, wm * 16, wn * 16, lane);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        r_dh[n][0] -= r_wdv[n][0];
        r_dh[n][1] -= r_wdv[n][1];
        r_dh[n][2] -= r_wdv[n][2];
        r_dh[n][3] -= r_wdv[n][3];
      }
    }
    __syncthreads();

    if (has_next) {
      load_bf16_64xC_swz<K_DIM, kThreads>(
          s_mat[3], w_base + t0_next * hvk_stride, hvk_stride, kDhuBT, tid);
      cp_async_commit();
    }
  }

  // Epilogue: store dh0 (FP32) if h0 was provided.
  if (use_h0 && active_k_warp) {
    float* const dh0_f = dh0 + state_end_off;
    const int r0 = wm * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_off = (lane & 3) << 1;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int c = wn * 16 + n * 8 + c_off;
      *reinterpret_cast<float2*>(dh0_f + static_cast<int64_t>(r0) * V + c) =
          make_float2(r_dh[n][0], r_dh[n][1]);
      *reinterpret_cast<float2*>(dh0_f + static_cast<int64_t>(r1) * V + c) =
          make_float2(r_dh[n][2], r_dh[n][3]);
    }
  }
}

template <int K_DIM, int BV, bool FUSE_DV_INIT>
void dispatch_bwd_dhu_kernel(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const void* gk,
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* A,
    const __nv_bfloat16* dv,
    const void* dht,
    __nv_bfloat16* dh,
    float* dh0,
    __nv_bfloat16* dv2,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int V,
    float scale,
    uint32_t flags,
    cudaStream_t stream) {
  static bool carveout_set = false;
  if (!carveout_set) {
    const cudaError_t err = cudaFuncSetAttribute(
        gdn2_bwd_dhu_kernel<K_DIM, BV, FUSE_DV_INIT>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
    }
    carveout_set = true;
  }

  const dim3 grid((V + BV - 1) / BV, B * HV);
  const dim3 block(128 * (BV / 16));
  gdn2_bwd_dhu_kernel<K_DIM, BV, FUSE_DV_INIT><<<grid, block, 0, stream>>>(
      q, k, w, gk, do_ptr, A, dv, dht, dh, dh0, dv2,
      B, T, NT, H, HV, V, scale, flags);
}

template <int K_DIM, int BV>
void dispatch_bwd_dhu_fuse(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const void* gk,
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* A,
    const __nv_bfloat16* dv,
    const void* dht,
    __nv_bfloat16* dh,
    float* dh0,
    __nv_bfloat16* dv2,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int V,
    float scale,
    uint32_t flags,
    cudaStream_t stream) {
  if (A != nullptr) {
    dispatch_bwd_dhu_kernel<K_DIM, BV, true>(
        q, k, w, gk, do_ptr, A, dv, dht, dh, dh0, dv2,
        B, T, NT, H, HV, V, scale, flags, stream);
  } else {
    dispatch_bwd_dhu_kernel<K_DIM, BV, false>(
        q, k, w, gk, do_ptr, A, dv, dht, dh, dh0, dv2,
        B, T, NT, H, HV, V, scale, flags, stream);
  }
}

}  // namespace

void launch_bwd_dhu(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const void* gk,
    bool gk_is_fp32,
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* A,
    const __nv_bfloat16* dv,
    const void* dht,
    bool dht_is_fp32,
    __nv_bfloat16* dh,
    float* dh0,
    __nv_bfloat16* dv2,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    float scale,
    bool gk_is_last_only,
    cudaStream_t stream) {
  const uint32_t flags =
      (gk_is_last_only ? kDhuFlagGkLastOnly : 0u) |
      (gk_is_fp32 ? kDhuFlagGkFp32 : 0u) |
      ((dht != nullptr) ? kDhuFlagHasDht : 0u) |
      (dht_is_fp32 ? kDhuFlagDhtFp32 : 0u) |
      ((dh0 != nullptr) ? kDhuFlagHasH0 : 0u);

  const bool use_bv32 = ((V % 32) == 0) && (B * HV * (V / 32) >= 128);
  if (K == 64) {
    if (use_bv32) {
      dispatch_bwd_dhu_fuse<64, 32>(
          q, k, w, gk, do_ptr, A, dv, dht, dh, dh0, dv2,
          B, T, NT, H, HV, V, scale, flags, stream);
    } else {
      dispatch_bwd_dhu_fuse<64, 16>(
          q, k, w, gk, do_ptr, A, dv, dht, dh, dh0, dv2,
          B, T, NT, H, HV, V, scale, flags, stream);
    }
  } else {
    if (use_bv32) {
      dispatch_bwd_dhu_fuse<32, 32>(
          q, k, w, gk, do_ptr, A, dv, dht, dh, dh0, dv2,
          B, T, NT, H, HV, V, scale, flags, stream);
    } else {
      dispatch_bwd_dhu_fuse<32, 16>(
          q, k, w, gk, do_ptr, A, dv, dht, dh, dh0, dv2,
          B, T, NT, H, HV, V, scale, flags, stream);
    }
  }
}

}  // namespace gdn2_cuda
