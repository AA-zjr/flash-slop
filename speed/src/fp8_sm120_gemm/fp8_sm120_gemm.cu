#include "fp8_sm120_gemm_common.cuh"

namespace fp8_sm120_gemm {

namespace {

template <int BM, int BN, int kThreads, int kMTiles, int kNTiles>
__device__ __forceinline__ void store_epilogue(
    uint4* __restrict__ smem_raw_u4,
    void* __restrict__ C,
    const float (&acc_f32)[kMTiles][kNTiles][4],
    float scale_ab,
    int row_cta,
    int col_cta,
    int warp_row_base,
    int warp_col_base,
    int group_id_lane,
    int tid_in_group,
    int tid,
    int M,
    int N,
    bool out_bf16,
    bool accumulate) {
  if (out_bf16) {
    constexpr int kEpiStride = BN + 8;
    __nv_bfloat16* s_epi = reinterpret_cast<__nv_bfloat16*>(smem_raw_u4);
    __nv_bfloat16* C_bf16 = reinterpret_cast<__nv_bfloat16*>(C);
    const bool n_even = ((N & 1) == 0);

#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int local_r0 = warp_row_base + (mi << 4) + group_id_lane;
      const int local_r1 = local_r0 + 8;
      const int global_r0 = row_cta + local_r0;
      const int global_r1 = row_cta + local_r1;
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        const int local_c0 = warp_col_base + (ni << 3) + (tid_in_group << 1);
        const int global_c0 = col_cta + local_c0;
        float v0 = acc_f32[mi][ni][0] * scale_ab;
        float v1 = acc_f32[mi][ni][1] * scale_ab;
        float v2 = acc_f32[mi][ni][2] * scale_ab;
        float v3 = acc_f32[mi][ni][3] * scale_ab;

        if (accumulate) {
          if (global_r0 < M) {
            const int64_t off0 = static_cast<int64_t>(global_r0) * N + global_c0;
            if (n_even && (global_c0 + 1 < N)) {
              const uint32_t old0 = *reinterpret_cast<const uint32_t*>(C_bf16 + off0);
              const float2 o0 = bf16x2_u32_to_f32x2(old0);
              v0 += o0.x;
              v1 += o0.y;
            } else {
              if (global_c0 < N) v0 += __bfloat162float(C_bf16[off0]);
              if (global_c0 + 1 < N) v1 += __bfloat162float(C_bf16[off0 + 1]);
            }
          }
          if (global_r1 < M) {
            const int64_t off1 = static_cast<int64_t>(global_r1) * N + global_c0;
            if (n_even && (global_c0 + 1 < N)) {
              const uint32_t old1 = *reinterpret_cast<const uint32_t*>(C_bf16 + off1);
              const float2 o1 = bf16x2_u32_to_f32x2(old1);
              v2 += o1.x;
              v3 += o1.y;
            } else {
              if (global_c0 < N) v2 += __bfloat162float(C_bf16[off1]);
              if (global_c0 + 1 < N) v3 += __bfloat162float(C_bf16[off1 + 1]);
            }
          }
        }

        *reinterpret_cast<uint32_t*>(s_epi + local_r0 * kEpiStride + local_c0) =
            f32x2_to_bf16x2_u32(v0, v1);
        *reinterpret_cast<uint32_t*>(s_epi + local_r1 * kEpiStride + local_c0) =
            f32x2_to_bf16x2_u32(v2, v3);
      }
    }

    __syncthreads();

    constexpr int kVecCols = BN / 8;
    constexpr int kTotalVecs = BM * kVecCols;
    constexpr int kStoreIters = kTotalVecs / kThreads;
    static_assert(kTotalVecs % kThreads == 0, "Epilogue store vectors must divide kThreads");

    const bool n_vec_aligned = ((N & 7) == 0);
#pragma unroll
    for (int it = 0; it < kStoreIters; ++it) {
      const int vec_idx = tid + it * kThreads;
      const int r = vec_idx / kVecCols;
      const int c_vec = vec_idx % kVecCols;
      const int local_c = c_vec << 3;
      const int global_r = row_cta + r;
      const int global_c = col_cta + local_c;
      if (global_r < M) {
        if (n_vec_aligned && (global_c + 8 <= N)) {
          const uint4 pack =
              *reinterpret_cast<const uint4*>(s_epi + r * kEpiStride + local_c);
          *reinterpret_cast<uint4*>(
              C_bf16 + static_cast<int64_t>(global_r) * N + global_c) = pack;
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            if (global_c + e < N) {
              C_bf16[static_cast<int64_t>(global_r) * N + global_c + e] =
                  s_epi[r * kEpiStride + local_c + e];
            }
          }
        }
      }
    }
  } else {
    float* C_f32 = reinterpret_cast<float*>(C);
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int global_r0 = row_cta + warp_row_base + (mi << 4) + group_id_lane;
      const int global_r1 = global_r0 + 8;
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        const int global_c0 = col_cta + warp_col_base + (ni << 3) + (tid_in_group << 1);
        const float v0 = acc_f32[mi][ni][0] * scale_ab;
        const float v1 = acc_f32[mi][ni][1] * scale_ab;
        const float v2 = acc_f32[mi][ni][2] * scale_ab;
        const float v3 = acc_f32[mi][ni][3] * scale_ab;

        if (global_r0 < M) {
          float* dst0 = C_f32 + static_cast<int64_t>(global_r0) * N + global_c0;
          if (global_c0 < N) {
            if (accumulate) dst0[0] += v0;
            else dst0[0] = v0;
          }
          if (global_c0 + 1 < N) {
            if (accumulate) dst0[1] += v1;
            else dst0[1] = v1;
          }
        }
        if (global_r1 < M) {
          float* dst1 = C_f32 + static_cast<int64_t>(global_r1) * N + global_c0;
          if (global_c0 < N) {
            if (accumulate) dst1[0] += v2;
            else dst1[0] = v2;
          }
          if (global_c0 + 1 < N) {
            if (accumulate) dst1[1] += v3;
            else dst1[1] = v3;
          }
        }
      }
    }
  }
}

// =========================================================================
// Deterministic Split-K Reduction Epilogue (for small-M/N, huge-K Wgrad)
// =========================================================================
__global__ __launch_bounds__(256, 4) void fp8_sm120_splitk_reduce_kernel(
    const float* __restrict__ partial,
    void* __restrict__ C,
    float scale_ab,
    const float* __restrict__ scale_a_ptr,
    const float* __restrict__ scale_b_ptr,
    int64_t total_elems,
    int split_k,
    bool out_bf16,
    bool accumulate) {
  const float eff_scale =
      (scale_a_ptr != nullptr && scale_b_ptr != nullptr)
          ? ((*scale_a_ptr) * (*scale_b_ptr))
          : scale_ab;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int64_t vec_idx = idx * 4;
  if (vec_idx + 4 <= total_elems && ((total_elems & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(C) & 15u) == 0u)) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
      const float4 p = *reinterpret_cast<const float4*>(
          partial + static_cast<int64_t>(sp) * total_elems + vec_idx);
      s0 += p.x;
      s1 += p.y;
      s2 += p.z;
      s3 += p.w;
    }
    s0 *= eff_scale;
    s1 *= eff_scale;
    s2 *= eff_scale;
    s3 *= eff_scale;
    if (out_bf16) {
      __nv_bfloat16* C_bf16 = reinterpret_cast<__nv_bfloat16*>(C);
      if (accumulate) {
        const uint2 old_u = *reinterpret_cast<const uint2*>(C_bf16 + vec_idx);
        const float2 o01 = bf16x2_u32_to_f32x2(old_u.x);
        const float2 o23 = bf16x2_u32_to_f32x2(old_u.y);
        s0 += o01.x;
        s1 += o01.y;
        s2 += o23.x;
        s3 += o23.y;
      }
      uint2 out_u;
      out_u.x = f32x2_to_bf16x2_u32(s0, s1);
      out_u.y = f32x2_to_bf16x2_u32(s2, s3);
      *reinterpret_cast<uint2*>(C_bf16 + vec_idx) = out_u;
    } else {
      float* C_f32 = reinterpret_cast<float*>(C);
      if (accumulate) {
        const float4 old_f = *reinterpret_cast<const float4*>(C_f32 + vec_idx);
        s0 += old_f.x;
        s1 += old_f.y;
        s2 += old_f.z;
        s3 += old_f.w;
      }
      *reinterpret_cast<float4*>(C_f32 + vec_idx) = make_float4(s0, s1, s2, s3);
    }
    return;
  }
  for (int e = 0; e < 4; ++e) {
    const int64_t off = vec_idx + e;
    if (off >= total_elems) return;
    float acc = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
      acc += partial[static_cast<int64_t>(sp) * total_elems + off];
    }
    acc *= eff_scale;
    if (out_bf16) {
      __nv_bfloat16* C_bf16 = reinterpret_cast<__nv_bfloat16*>(C);
      if (accumulate) {
        acc += __bfloat162float(C_bf16[off]);
      }
      C_bf16[off] = __float2bfloat16(acc);
    } else {
      float* C_f32 = reinterpret_cast<float*>(C);
      if (accumulate) {
        C_f32[off] += acc;
      } else {
        C_f32[off] = acc;
      }
    }
  }
}

// =========================================================================
// Kernel A: Native sm_120a Single-CTA TMA + mbarrier + Interleaved Promotion
// Supports E4M3xE4M3, E5M2xE4M3, and E4M3xE5M2 via <A_E5M2, B_E5M2>.
// =========================================================================
template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_F32_MMA,
    int PROMO_STEPS,
    bool SPLIT_K,
    bool A_E5M2 = false,
    bool B_E5M2 = false>
__global__ __launch_bounds__(
    WARPS_M * WARPS_N * 32,
    (STAGES * (BM + BN) * BK + 64 <= 48128 ? 2 : 1))
void fp8_gemm_tn_sm120_tma_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    void* __restrict__ C,
    float scale_ab,
    const float* __restrict__ scale_a_ptr,
    const float* __restrict__ scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    int64_t split_out_stride,
    bool out_bf16,
    bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kWarps = WARPS_M * WARPS_N;
  constexpr int kThreads = kWarps * 32;
  constexpr int kWM = BM / WARPS_M;
  constexpr int kWN = BN / WARPS_N;
  constexpr int kMTiles = kWM / 16;
  constexpr int kNTiles = kWN / 8;
  constexpr int kNPairs = kNTiles / 2;
  static_assert((kNPairs & 1) == 0, "kNPairs must be even");
  static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");
  static_assert(
      USE_F32_MMA || PROMO_STEPS == 2 || PROMO_STEPS == 4 || PROMO_STEPS == 8,
      "PROMO_STEPS must be 2, 4, or 8");

  extern __shared__ uint4 smem_raw_u4[];
  uint8_t* smem_bytes = reinterpret_cast<uint8_t*>(smem_raw_u4);
  constexpr int kStageBytesA = BM * BK;
  constexpr int kStageBytesB = BN * BK;
  constexpr int kStageBytesTotal = kStageBytesA + kStageBytesB;
  uint8_t* smem_A = smem_bytes;
  uint8_t* smem_B = smem_bytes + STAGES * kStageBytesA;
  uint64_t* smem_mbar = reinterpret_cast<uint64_t*>(smem_bytes + STAGES * kStageBytesTotal);

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  const int pid = static_cast<int>(blockIdx.x);
  const int num_pid_in_group = kGroupM * grid_n;
  const int group_id = pid / num_pid_in_group;
  const int first_pid_m = group_id * kGroupM;
  const int rem_m = grid_m - first_pid_m;
  const int group_size_m = rem_m < kGroupM ? rem_m : kGroupM;
  const int pid_in_group = pid % num_pid_in_group;
  const int block_m = first_pid_m + (pid_in_group % group_size_m);
  const int block_n = pid_in_group / group_size_m;

  const int row_cta = block_m * BM;
  const int col_cta = block_n * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int warp_row_base = warp_m * kWM;
  const int warp_col_base = warp_n * kWN;
  const int group_id_lane = lane_id >> 2;
  const int tid_in_group = lane_id & 3;

  const int total_k_tiles = K / BK;
  int split_id = 0;
  int kt_begin = 0;
  int num_k_tiles = total_k_tiles;
  if constexpr (SPLIT_K) {
    split_id = static_cast<int>(blockIdx.y);
    const int base_tiles = total_k_tiles / split_k;
    const int rem_tiles = total_k_tiles % split_k;
    kt_begin = split_id * base_tiles + (split_id < rem_tiles ? split_id : rem_tiles);
    num_k_tiles = base_tiles + (split_id < rem_tiles ? 1 : 0);
    if (num_k_tiles <= 0) {
      return;
    }
  }
  constexpr int kPrefetchStages = STAGES - 1;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32addr(smem_mbar + s), 1);
    }
    mbar_fence_init();
  }
  __syncthreads();

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kPrefetchStages; ++s) {
      if (s < num_k_tiles) {
        const uint32_t bar = smem_u32addr(smem_mbar + s);
        const int k_coord = SPLIT_K ? ((kt_begin + s) * BK) : (s * BK);
        mbar_arrive_expect_tx(bar, static_cast<uint32_t>(kStageBytesTotal));
        tma_load_2d(smem_u32addr(smem_A + s * kStageBytesA), &tma_a, k_coord, row_cta, bar);
        tma_load_2d(smem_u32addr(smem_B + s * kStageBytesB), &tma_b, k_coord, col_cta, bar);
      }
    }
  }

  float acc_f32[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      acc_f32[mi][ni][0] = 0.0f;
      acc_f32[mi][ni][1] = 0.0f;
      acc_f32[mi][ni][2] = 0.0f;
      acc_f32[mi][ni][3] = 0.0f;
    }
  }

  uint32_t acc_f16[kMTiles][kNTiles][2];
  if constexpr (!USE_F32_MMA) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        acc_f16[mi][ni][0] = 0u;
        acc_f16[mi][ni][1] = 0u;
      }
    }
  }

  const int a_lane_r = lane_id & 15;
  const int a_lane_c = lane_id >> 4;
  const int b_lane_nt = lane_id >> 4;
  const int b_lane_c = (lane_id >> 3) & 1;
  const int b_lane_r = (b_lane_nt << 3) + (lane_id & 7);

  int stage_read = 0;
  int stage_write = kPrefetchStages;
  int phase = 0;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    mbar_wait_parity(smem_u32addr(smem_mbar + stage_read), phase);

    const int kt_prefetch = kt + kPrefetchStages;
    if (tid == 0 && kt_prefetch < num_k_tiles) {
      const uint32_t bar_w = smem_u32addr(smem_mbar + stage_write);
      const int k_coord = SPLIT_K ? ((kt_begin + kt_prefetch) * BK) : (kt_prefetch * BK);
      mbar_arrive_expect_tx(bar_w, static_cast<uint32_t>(kStageBytesTotal));
      tma_load_2d(
          smem_u32addr(smem_A + stage_write * kStageBytesA),
          &tma_a,
          k_coord,
          row_cta,
          bar_w);
      tma_load_2d(
          smem_u32addr(smem_B + stage_write * kStageBytesB),
          &tma_b,
          k_coord,
          col_cta,
          bar_w);
    }

    const uint8_t* sA = smem_A + stage_read * kStageBytesA;
    const uint8_t* sB = smem_B + stage_read * kStageBytesB;

    uint32_t a_frag[kMTiles][4];
    uint32_t b_frag[2][4];
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int r_a = warp_row_base + (mi << 4) + a_lane_r;
      ldmatrix_x4(a_frag[mi], smem_u32addr(sA + swz_fp8_byte<BK>(r_a, a_lane_c)));
    }
    ldmatrix_x4(
        b_frag[0], smem_u32addr(sB + swz_fp8_byte<BK>(warp_col_base + b_lane_r, b_lane_c)));

    compute_stage_interleaved<
        BM, BN, BK, kMTiles, kNTiles, kNPairs, USE_F32_MMA, PROMO_STEPS, A_E5M2, B_E5M2>(
        sA,
        sB,
        acc_f32,
        acc_f16,
        a_frag,
        b_frag,
        warp_row_base,
        warp_col_base,
        a_lane_r,
        a_lane_c,
        b_lane_r,
        b_lane_c,
        kt,
        num_k_tiles);

    if (++stage_read == STAGES) {
      stage_read = 0;
      phase ^= 1;
    }
    if (++stage_write == STAGES) {
      stage_write = 0;
    }
    __syncthreads();
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_inval(smem_u32addr(smem_mbar + s));
    }
  }
  __syncthreads();

  if constexpr (SPLIT_K) {
    void* dst_C = static_cast<void*>(
        reinterpret_cast<float*>(C) + static_cast<int64_t>(split_id) * split_out_stride);
    store_epilogue<BM, BN, kThreads, kMTiles, kNTiles>(
        smem_raw_u4,
        dst_C,
        acc_f32,
        1.0f,
        row_cta,
        col_cta,
        warp_row_base,
        warp_col_base,
        group_id_lane,
        tid_in_group,
        tid,
        M,
        N,
        false,
        false);
  } else {
    const float eff_scale =
        (scale_a_ptr != nullptr && scale_b_ptr != nullptr)
            ? ((*scale_a_ptr) * (*scale_b_ptr))
            : scale_ab;
    store_epilogue<BM, BN, kThreads, kMTiles, kNTiles>(
        smem_raw_u4,
        C,
        acc_f32,
        eff_scale,
        row_cta,
        col_cta,
        warp_row_base,
        warp_col_base,
        group_id_lane,
        tid_in_group,
        tid,
        M,
        N,
        out_bf16,
        accumulate);
  }
#else
  __trap();
#endif
}

// =========================================================================
// Kernel B: Precomputed-Pointer cp.async + Interleaved Promotion (A/B ctrl & sm_89 fallback)
// =========================================================================
template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_F32_MMA,
    int PROMO_STEPS>
__global__ __launch_bounds__(
    WARPS_M * WARPS_N * 32,
    (STAGES * (BM + BN) * BK <= 48128 ? 2 : 1))
void fp8_gemm_tn_sm120_cpasync_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    void* __restrict__ C,
    float scale_ab,
    const float* __restrict__ scale_a_ptr,
    const float* __restrict__ scale_b_ptr,
    int M,
    int N,
    int K,
    bool out_bf16,
    bool accumulate) {
  constexpr int kWarps = WARPS_M * WARPS_N;
  constexpr int kThreads = kWarps * 32;
  constexpr int kWM = BM / WARPS_M;
  constexpr int kWN = BN / WARPS_N;
  constexpr int kMTiles = kWM / 16;
  constexpr int kNTiles = kWN / 8;
  constexpr int kNPairs = kNTiles / 2;
  constexpr int kItersA = (BM * 4) / kThreads;
  constexpr int kItersB = (BN * 4) / kThreads;
  static_assert(BK == 64, "cp.async control tile uses BK=64");
  static_assert((kNPairs & 1) == 0, "kNPairs must be even");

  extern __shared__ uint4 smem_raw_u4[];
  uint8_t* smem_bytes = reinterpret_cast<uint8_t*>(smem_raw_u4);
  constexpr int kStageBytesA = BM * BK;
  constexpr int kStageBytesB = BN * BK;
  uint8_t* smem_A = smem_bytes;
  uint8_t* smem_B = smem_bytes + STAGES * kStageBytesA;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  const int pid = static_cast<int>(blockIdx.x);
  const int num_pid_in_group = kGroupM * grid_n;
  const int group_id = pid / num_pid_in_group;
  const int first_pid_m = group_id * kGroupM;
  const int rem_m = grid_m - first_pid_m;
  const int group_size_m = rem_m < kGroupM ? rem_m : kGroupM;
  const int pid_in_group = pid % num_pid_in_group;
  const int block_m = first_pid_m + (pid_in_group % group_size_m);
  const int block_n = pid_in_group / group_size_m;

  const int row_cta = block_m * BM;
  const int col_cta = block_n * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int warp_row_base = warp_m * kWM;
  const int warp_col_base = warp_n * kWN;
  const int group_id_lane = lane_id >> 2;
  const int tid_in_group = lane_id & 3;

  const uint8_t* g_a_ptr[kItersA];
  int s_a_off[kItersA];
  bool a_valid[kItersA];
#pragma unroll
  for (int it = 0; it < kItersA; ++it) {
    const int lin = tid + it * kThreads;
    const int r = lin >> 2;
    const int c = lin & 3;
    const int gr = row_cta + r;
    a_valid[it] = (gr < M);
    g_a_ptr[it] = A + static_cast<int64_t>(a_valid[it] ? gr : 0) * K + (c << 4);
    s_a_off[it] = swz_fp8_byte<BK>(r, c);
  }

  const uint8_t* g_b_ptr[kItersB];
  int s_b_off[kItersB];
  bool b_valid[kItersB];
#pragma unroll
  for (int it = 0; it < kItersB; ++it) {
    const int lin = tid + it * kThreads;
    const int r = lin >> 2;
    const int c = lin & 3;
    const int gr = col_cta + r;
    b_valid[it] = (gr < N);
    g_b_ptr[it] = B + static_cast<int64_t>(b_valid[it] ? gr : 0) * K + (c << 4);
    s_b_off[it] = swz_fp8_byte<BK>(r, c);
  }

  const int num_k_tiles = K / BK;
  constexpr int kPrefetchStages = STAGES - 1;

#pragma unroll
  for (int s = 0; s < kPrefetchStages; ++s) {
    if (s < num_k_tiles) {
      const int64_t k_off = static_cast<int64_t>(s) * BK;
      uint8_t* dstA = smem_A + s * kStageBytesA;
      uint8_t* dstB = smem_B + s * kStageBytesB;
#pragma unroll
      for (int it = 0; it < kItersA; ++it) {
        cp_async_cg_16_safe(dstA + s_a_off[it], g_a_ptr[it] + k_off, a_valid[it]);
      }
#pragma unroll
      for (int it = 0; it < kItersB; ++it) {
        cp_async_cg_16_safe(dstB + s_b_off[it], g_b_ptr[it] + k_off, b_valid[it]);
      }
    }
    cp_async_commit();
  }

  float acc_f32[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      acc_f32[mi][ni][0] = 0.0f;
      acc_f32[mi][ni][1] = 0.0f;
      acc_f32[mi][ni][2] = 0.0f;
      acc_f32[mi][ni][3] = 0.0f;
    }
  }

  uint32_t acc_f16[kMTiles][kNTiles][2];
  if constexpr (!USE_F32_MMA) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        acc_f16[mi][ni][0] = 0u;
        acc_f16[mi][ni][1] = 0u;
      }
    }
  }

  const int a_lane_r = lane_id & 15;
  const int a_lane_c = lane_id >> 4;
  const int b_lane_nt = lane_id >> 4;
  const int b_lane_c = (lane_id >> 3) & 1;
  const int b_lane_r = (b_lane_nt << 3) + (lane_id & 7);

  int stage_read = 0;
  int stage_write = kPrefetchStages;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    cp_async_wait_group<kPrefetchStages - 1>();
    __syncthreads();

    const uint8_t* sA = smem_A + stage_read * kStageBytesA;
    const uint8_t* sB = smem_B + stage_read * kStageBytesB;

    uint32_t a_frag[kMTiles][4];
    uint32_t b_frag[2][4];
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int r_a = warp_row_base + (mi << 4) + a_lane_r;
      ldmatrix_x4(a_frag[mi], smem_u32addr(sA + swz_fp8_byte<BK>(r_a, a_lane_c)));
    }
    ldmatrix_x4(
        b_frag[0], smem_u32addr(sB + swz_fp8_byte<BK>(warp_col_base + b_lane_r, b_lane_c)));

    const int kt_prefetch = kt + kPrefetchStages;
    if (kt_prefetch < num_k_tiles) {
      const int64_t k_off = static_cast<int64_t>(kt_prefetch) * BK;
      uint8_t* dstA = smem_A + stage_write * kStageBytesA;
      uint8_t* dstB = smem_B + stage_write * kStageBytesB;
#pragma unroll
      for (int it = 0; it < kItersA; ++it) {
        cp_async_cg_16_safe(dstA + s_a_off[it], g_a_ptr[it] + k_off, a_valid[it]);
      }
#pragma unroll
      for (int it = 0; it < kItersB; ++it) {
        cp_async_cg_16_safe(dstB + s_b_off[it], g_b_ptr[it] + k_off, b_valid[it]);
      }
    }
    cp_async_commit();

    compute_stage_interleaved<
        BM, BN, BK, kMTiles, kNTiles, kNPairs, USE_F32_MMA, PROMO_STEPS, false, false>(
        sA,
        sB,
        acc_f32,
        acc_f16,
        a_frag,
        b_frag,
        warp_row_base,
        warp_col_base,
        a_lane_r,
        a_lane_c,
        b_lane_r,
        b_lane_c,
        kt,
        num_k_tiles);

    if (++stage_read == STAGES) stage_read = 0;
    if (++stage_write == STAGES) stage_write = 0;
  }

  cp_async_wait_all();
  __syncthreads();

  const float eff_scale =
      (scale_a_ptr != nullptr && scale_b_ptr != nullptr)
          ? ((*scale_a_ptr) * (*scale_b_ptr))
          : scale_ab;

  store_epilogue<BM, BN, kThreads, kMTiles, kNTiles>(
      smem_raw_u4,
      C,
      acc_f32,
      eff_scale,
      row_cta,
      col_cta,
      warp_row_base,
      warp_col_base,
      group_id_lane,
      tid_in_group,
      tid,
      M,
      N,
      out_bf16,
      accumulate);
}

template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_F32_MMA,
    int PROMO_STEPS,
    bool A_E5M2,
    bool B_E5M2,
    bool ALLOW_SPLIT_K>
cudaError_t launch_tma_impl(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float* partial_buf,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    bool out_bf16,
    bool accumulate,
    cudaStream_t stream) {
  CUtensorMap tma_a{};
  CUtensorMap tma_b{};
  cudaError_t err = encode_fp8_tma_2d<BM, BK>(&tma_a, A, M, K);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_2d<BN, BK>(&tma_b, B, N, K);
  if (err != cudaSuccess) return err;

  constexpr int kSmemBytes = STAGES * (BM + BN) * BK + 64;
  constexpr int kThreads = WARPS_M * WARPS_N * 32;
  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  const int64_t total_elems = static_cast<int64_t>(M) * static_cast<int64_t>(N);
  dim3 block(kThreads, 1u, 1u);

  if (split_k <= 1) {
    auto kernel = fp8_gemm_tn_sm120_tma_kernel<
        BM, BN, BK, STAGES, WARPS_M, WARPS_N, USE_F32_MMA, PROMO_STEPS, false, A_E5M2, B_E5M2>;
    if constexpr (kSmemBytes > 48128) {
      err = cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
      if (err != cudaSuccess) return err;
    }
    dim3 grid(static_cast<unsigned int>(grid_m * grid_n), 1u, 1u);
    kernel<<<grid, block, kSmemBytes, stream>>>(
        tma_a, tma_b, C, scale_ab, scale_a_ptr, scale_b_ptr,
        M, N, K, 1, 0, out_bf16, accumulate);
    return cudaGetLastError();
  }

  if constexpr (!ALLOW_SPLIT_K) {
    return cudaErrorNotSupported;
  } else {
    auto kernel_sk = fp8_gemm_tn_sm120_tma_kernel<
        BM, BN, BK, STAGES, WARPS_M, WARPS_N, USE_F32_MMA, PROMO_STEPS, true, A_E5M2, B_E5M2>;
    if constexpr (kSmemBytes > 48128) {
      err = cudaFuncSetAttribute(
          kernel_sk, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
      if (err != cudaSuccess) return err;
    }
    dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k), 1u);
    kernel_sk<<<grid, block, kSmemBytes, stream>>>(
        tma_a, tma_b, static_cast<void*>(partial_buf), scale_ab, scale_a_ptr, scale_b_ptr,
        M, N, K, split_k, total_elems, false, false);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      return err;
    }
    const int64_t vec_tasks = (total_elems + 3) / 4;
    const unsigned int r_blocks = static_cast<unsigned int>((vec_tasks + 255) / 256);
    fp8_sm120_splitk_reduce_kernel<<<r_blocks, 256u, 0, stream>>>(
        partial_buf, C, scale_ab, scale_a_ptr, scale_b_ptr, total_elems, split_k, out_bf16, accumulate);
    return cudaGetLastError();
  }
}

template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_F32_MMA,
    int PROMO_STEPS>
cudaError_t launch_cpasync_impl(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    bool out_bf16,
    bool accumulate,
    cudaStream_t stream) {
  constexpr int kSmemBytes = STAGES * (BM + BN) * BK;
  constexpr int kThreads = WARPS_M * WARPS_N * 32;
  auto kernel = fp8_gemm_tn_sm120_cpasync_kernel<
      BM, BN, BK, STAGES, WARPS_M, WARPS_N, USE_F32_MMA, PROMO_STEPS>;
  if constexpr (kSmemBytes > 48128) {
    cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    if (err != cudaSuccess) return err;
  }
  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  dim3 grid(static_cast<unsigned int>(grid_m * grid_n), 1u, 1u);
  dim3 block(kThreads, 1u, 1u);
  kernel<<<grid, block, kSmemBytes, stream>>>(
      A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate);
  return cudaGetLastError();
}

template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_TMA,
    bool A_E5M2,
    bool B_E5M2,
    bool ALLOW_SPLIT_K,
    bool ALLOW_P2 = true>
cudaError_t dispatch_mode(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float* partial_buf,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    int mode,
    bool out_bf16,
    bool accumulate,
    cudaStream_t stream) {
  if constexpr (USE_TMA) {
    if (mode == 0) {
      return launch_tma_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, true, 2, A_E5M2, B_E5M2, ALLOW_SPLIT_K>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, out_bf16, accumulate, stream);
    }
    if constexpr (ALLOW_P2) {
      if (mode == 1) {
        return launch_tma_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 2, A_E5M2, B_E5M2, ALLOW_SPLIT_K>(
            A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, out_bf16, accumulate, stream);
      }
    }
    if (mode == 2) {
      return launch_tma_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 4, A_E5M2, B_E5M2, ALLOW_SPLIT_K>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, out_bf16, accumulate, stream);
    }
    if (mode == 3) {
      return launch_tma_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 8, A_E5M2, B_E5M2, ALLOW_SPLIT_K>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, out_bf16, accumulate, stream);
    }
  } else {
    if (split_k != 1) {
      return cudaErrorInvalidValue;
    }
    if (mode == 0) {
      return launch_cpasync_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, true, 2>(
          A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate, stream);
    }
    if (mode == 1) {
      return launch_cpasync_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 2>(
          A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate, stream);
    }
    if (mode == 2) {
      return launch_cpasync_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 4>(
          A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate, stream);
    }
    if (mode == 3) {
      return launch_cpasync_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 8>(
          A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate, stream);
    }
  }
  return cudaErrorInvalidValue;
}

}  // namespace

cudaError_t launch_fp8_gemm_tn_sm120_typed(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float* partial_buf,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    int mode,
    int tile_id,
    bool out_bf16,
    bool accumulate,
    bool a_e5m2,
    bool b_e5m2,
    cudaStream_t stream) {
  if (!a_e5m2 && !b_e5m2) {
    // E4M3 x E4M3: full tile/mode/Split-K matrix.
    if (tile_id == 0) {
      return dispatch_mode<96, 128, 64, 3, 2, 2, true, false, false, true>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    if (tile_id == 1) {
      return dispatch_mode<128, 128, 128, 3, 4, 2, true, false, false, true>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    if (tile_id == 2) {
      return dispatch_mode<128, 128, 128, 2, 4, 2, true, false, false, true>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    if (tile_id == 3) {
      return dispatch_mode<96, 128, 64, 3, 2, 2, false, false, false, false>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    return cudaErrorInvalidValue;
  }

  if (a_e5m2 && !b_e5m2) {
    // E5M2 x E4M3 (CE dgrad/wgrad & hybrid backward).
    if (tile_id == 0) {
      return dispatch_mode<96, 128, 64, 3, 2, 2, true, true, false, true, true>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    if (tile_id == 2) {
      if (mode == 1) {
        return dispatch_mode<96, 128, 64, 3, 2, 2, true, true, false, true, true>(
            A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
      }
      return dispatch_mode<128, 128, 128, 2, 4, 2, true, true, false, true, false>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    if (tile_id == 1) {
      if (mode == 1 || split_k > 1) {
        return dispatch_mode<96, 128, 64, 3, 2, 2, true, true, false, true, true>(
            A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
      }
      return dispatch_mode<128, 128, 128, 3, 4, 2, true, true, false, false, false>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    return cudaErrorNotSupported;
  }

  if (!a_e5m2 && b_e5m2) {
    // E4M3 x E5M2 (symmetric mixed-FP8 operand order).
    if (tile_id == 0) {
      return dispatch_mode<96, 128, 64, 3, 2, 2, true, false, true, false, true>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    if (tile_id == 2) {
      if (mode == 1) {
        return dispatch_mode<96, 128, 64, 3, 2, 2, true, false, true, false, true>(
            A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
      }
      return dispatch_mode<128, 128, 128, 2, 4, 2, true, false, true, false, false>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
    }
    return cudaErrorNotSupported;
  }

  return cudaErrorNotSupported;
}

cudaError_t launch_fp8_gemm_tn_sm120(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float* partial_buf,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    int mode,
    int tile_id,
    bool out_bf16,
    bool accumulate,
    cudaStream_t stream) {
  return launch_fp8_gemm_tn_sm120_typed(
      A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr,
      M, N, K, split_k, mode, tile_id, out_bf16, accumulate, false, false, stream);
}

}  // namespace fp8_sm120_gemm
