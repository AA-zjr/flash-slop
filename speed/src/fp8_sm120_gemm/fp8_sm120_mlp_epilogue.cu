#include "fp8_sm120_gemm_common.cuh"

namespace fp8_sm120_gemm {

namespace {

// =========================================================================
// Kernel 1 (P1a Forward): FP8 GEMM (fc1) + Fused Block-128 E4M3 Compression
//                         + SiLU + DelayedScaling Amax + E4M3 Quantization
// Eliminates the 160 MiB BF16 fc1_out HBM round-trip and Triton K2 kernel!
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
    (STAGES * (BM + BN) * BK + 64 <= 48128 ? 2 : 1))
void fp8_gemm_fc1_silu_quant_sm120_tma_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const float* __restrict__ scale_a_ptr,
    const float* __restrict__ scale_b_ptr,
    const float* __restrict__ fc2_in_scale_ptr,
    int32_t* __restrict__ fc2_in_amax_i32_ptr,
    uint8_t* __restrict__ act_e4m3_out,
    uint8_t* __restrict__ fc1_e4m3_out,
    float* __restrict__ fc1_scale_out,
    int M,
    int N,
    int K,
    bool save_fc1_comp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kWarps = WARPS_M * WARPS_N;
  constexpr int kThreads = kWarps * 32;
  constexpr int kWM = BM / WARPS_M;
  constexpr int kWN = BN / WARPS_N;
  constexpr int kMTiles = kWM / 16;
  constexpr int kNTiles = kWN / 8;
  constexpr int kNPairs = kNTiles / 2;
  static_assert(BN == 128, "MLP block-128 fused epilogue requires BN == 128");
  static_assert(WARPS_N == 2, "MLP block-128 fused epilogue requires WARPS_N == 2");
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
  const int grid_n = N >> 7;  // N % 128 == 0 checked on host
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
  const int col_cta = block_n << 7;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int warp_row_base = warp_m * kWM;
  const int warp_col_base = warp_n * kWN;
  const int group_id_lane = lane_id >> 2;
  const int tid_in_group = lane_id & 3;

  const int num_k_tiles = K / BK;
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
        const int k_coord = s * BK;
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
      const int k_coord = kt_prefetch * BK;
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

  // =========================================================================
  // Fused Epilogue (reuses TMA SMEM: 25,376 B for BM=96 / 33,824 B for BM=128)
  // =========================================================================
  uint8_t* s_act_u8 = smem_bytes;
  uint8_t* s_fc1_u8 = s_act_u8 + BM * 128;
  float* s_row_amax = reinterpret_cast<float*>(s_fc1_u8 + BM * 128);
  float* s_warp_amax = s_row_amax + 2 * BM;

  const float eff_scale = (*scale_a_ptr) * (*scale_b_ptr);
  const float fc2_scale = (*fc2_in_scale_ptr);
  float thread_act_amax = 0.0f;

#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int local_r0 = warp_row_base + (mi << 4) + group_id_lane;
    const int local_r1 = local_r0 + 8;
    const bool valid_r0 = (row_cta + local_r0) < M;
    const bool valid_r1 = (row_cta + local_r1) < M;
    float rmax0 = 0.0f;
    float rmax1 = 0.0f;
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int local_c0 = warp_col_base + (ni << 3) + (tid_in_group << 1);
      const float x0 = acc_f32[mi][ni][0] * eff_scale;
      const float x1 = acc_f32[mi][ni][1] * eff_scale;
      const float x2 = acc_f32[mi][ni][2] * eff_scale;
      const float x3 = acc_f32[mi][ni][3] * eff_scale;
      acc_f32[mi][ni][0] = x0;
      acc_f32[mi][ni][1] = x1;
      acc_f32[mi][ni][2] = x2;
      acc_f32[mi][ni][3] = x3;

      if (save_fc1_comp) {
        rmax0 = fmaxf(rmax0, fmaxf(fabsf(x0), fabsf(x1)));
        rmax1 = fmaxf(rmax1, fmaxf(fabsf(x2), fabsf(x3)));
      }

      const float a0 = x0 * fast_sigmoid_f32(x0);
      const float a1 = x1 * fast_sigmoid_f32(x1);
      const float a2 = x2 * fast_sigmoid_f32(x2);
      const float a3 = x3 * fast_sigmoid_f32(x3);

      if (valid_r0) {
        thread_act_amax = fmaxf(thread_act_amax, fmaxf(fabsf(a0), fabsf(a1)));
      }
      if (valid_r1) {
        thread_act_amax = fmaxf(thread_act_amax, fmaxf(fabsf(a2), fabsf(a3)));
      }

      *reinterpret_cast<uint16_t*>(s_act_u8 + (local_r0 << 7) + local_c0) =
          f32x2_to_e4m3x2_u16(a0 * fc2_scale, a1 * fc2_scale);
      *reinterpret_cast<uint16_t*>(s_act_u8 + (local_r1 << 7) + local_c0) =
          f32x2_to_e4m3x2_u16(a2 * fc2_scale, a3 * fc2_scale);
    }

    if (save_fc1_comp) {
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
      if (tid_in_group == 0) {
        s_row_amax[warp_n * BM + local_r0] = rmax0;
        s_row_amax[warp_n * BM + local_r1] = rmax1;
      }
    }
  }

  const float warp_amax = warp_reduce_max_f32(thread_act_amax);
  if (lane_id == 0) {
    s_warp_amax[warp_id] = warp_amax;
  }
  __syncthreads();

  if (tid == 0) {
    float cta_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      cta_amax = fmaxf(cta_amax, s_warp_amax[w]);
    }
    atomic_max_f32_cg(fc2_in_amax_i32_ptr, cta_amax);
  }

  // Coalesced 16B store: s_act_u8 [BM, 128] -> act_e4m3_out [M, N]
  constexpr int kVecCols = 128 / 16;  // 8 uint4 per row
  constexpr int kTotalVecs = BM * kVecCols;
  constexpr int kStoreIters = kTotalVecs / kThreads;
  static_assert(kTotalVecs % kThreads == 0, "Epilogue uint4 store vectors must divide kThreads");

#pragma unroll
  for (int it = 0; it < kStoreIters; ++it) {
    const int vec_idx = tid + it * kThreads;
    const int r = vec_idx >> 3;
    const int c_vec = vec_idx & 7;
    const int global_r = row_cta + r;
    if (global_r < M) {
      const uint4 pack =
          *reinterpret_cast<const uint4*>(s_act_u8 + (r << 7) + (c_vec << 4));
      *reinterpret_cast<uint4*>(
          act_e4m3_out + static_cast<int64_t>(global_r) * N + col_cta + (c_vec << 4)) = pack;
    }
  }

  if (save_fc1_comp) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int local_r0 = warp_row_base + (mi << 4) + group_id_lane;
      const int local_r1 = local_r0 + 8;
      const int global_r0 = row_cta + local_r0;
      const int global_r1 = row_cta + local_r1;
      const float amax0 = fmaxf(fmaxf(s_row_amax[local_r0], s_row_amax[BM + local_r0]), 1.0e-12f);
      const float amax1 = fmaxf(fmaxf(s_row_amax[local_r1], s_row_amax[BM + local_r1]), 1.0e-12f);
      const float blk_scale0 = amax0 / 448.0f;
      const float blk_scale1 = amax1 / 448.0f;
      const float inv_scale0 = 1.0f / blk_scale0;
      const float inv_scale1 = 1.0f / blk_scale1;

      if (warp_n == 0 && tid_in_group == 0) {
        const int64_t scale_base = static_cast<int64_t>(block_n) * M;
        if (global_r0 < M) {
          fc1_scale_out[scale_base + global_r0] = blk_scale0;
        }
        if (global_r1 < M) {
          fc1_scale_out[scale_base + global_r1] = blk_scale1;
        }
      }

#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        const int local_c0 = warp_col_base + (ni << 3) + (tid_in_group << 1);
        *reinterpret_cast<uint16_t*>(s_fc1_u8 + (local_r0 << 7) + local_c0) =
            f32x2_to_e4m3x2_u16(acc_f32[mi][ni][0] * inv_scale0, acc_f32[mi][ni][1] * inv_scale0);
        *reinterpret_cast<uint16_t*>(s_fc1_u8 + (local_r1 << 7) + local_c0) =
            f32x2_to_e4m3x2_u16(acc_f32[mi][ni][2] * inv_scale1, acc_f32[mi][ni][3] * inv_scale1);
      }
    }

    __syncthreads();

#pragma unroll
    for (int it = 0; it < kStoreIters; ++it) {
      const int vec_idx = tid + it * kThreads;
      const int r = vec_idx >> 3;
      const int c_vec = vec_idx & 7;
      const int global_r = row_cta + r;
      if (global_r < M) {
        const uint4 pack =
            *reinterpret_cast<const uint4*>(s_fc1_u8 + (r << 7) + (c_vec << 4));
        *reinterpret_cast<uint4*>(
            fc1_e4m3_out + static_cast<int64_t>(global_r) * N + col_cta + (c_vec << 4)) = pack;
      }
    }
  }
#else
  __trap();
#endif
}

// =========================================================================
// Kernel 2 (P1a Backward): FP8 GEMM (fc2 dgrad) + Fused Block-128 fc1 Dequant
//                          + SiLU/dSiLU Recompute + act_col + dfc1 row/col + Amax
// Eliminates the 160 MiB BF16 dact HBM round-trip and Triton K3 kernel!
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
    bool A_E5M2>
__global__ __launch_bounds__(
    WARPS_M * WARPS_N * 32,
    (STAGES * (BM + BN) * BK + 64 <= 48128 ? 2 : 1))
void fp8_gemm_fc2_dgrad_dsilu_quant_sm120_tma_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const float* __restrict__ scale_a_ptr,
    const float* __restrict__ scale_b_ptr,
    const uint8_t* __restrict__ fc1_e4m3_in,
    const float* __restrict__ fc1_scale_in,
    const float* __restrict__ fc2_in_scale_ptr,
    const float* __restrict__ fc1_go_scale_ptr,
    int32_t* __restrict__ fc1_go_amax_i32_ptr,
    uint8_t* __restrict__ act_col_out,
    uint8_t* __restrict__ dfc1_row_out,
    uint8_t* __restrict__ dfc1_col_out,
    int M,
    int N,
    int K,
    bool compute_act_col,
    bool compute_dfc1_row,
    bool compute_dfc1_col,
    bool dfc1_is_e5m2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kWarps = WARPS_M * WARPS_N;
  constexpr int kThreads = kWarps * 32;
  constexpr int kWM = BM / WARPS_M;
  constexpr int kWN = BN / WARPS_N;
  constexpr int kMTiles = kWM / 16;
  constexpr int kNTiles = kWN / 8;
  constexpr int kNPairs = kNTiles / 2;
  static_assert(BN == 128, "MLP block-128 fused bwd epilogue requires BN == 128");
  static_assert(WARPS_N == 2, "MLP block-128 fused bwd epilogue requires WARPS_N == 2");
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
  const int grid_n = N >> 7;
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
  const int col_cta = block_n << 7;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int warp_row_base = warp_m * kWM;
  const int warp_col_base = warp_n * kWN;
  const int group_id_lane = lane_id >> 2;
  const int tid_in_group = lane_id & 3;

  const int num_k_tiles = K / BK;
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
        const int k_coord = s * BK;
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
      const int k_coord = kt_prefetch * BK;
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
        BM, BN, BK, kMTiles, kNTiles, kNPairs, USE_F32_MMA, PROMO_STEPS, A_E5M2, false>(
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

  // =========================================================================
  // Fused Backward Epilogue (reuses TMA SMEM: 41,376 B BM=96 / 53,792 B BM=128)
  //   s_fc1_io:    BM * 128 B (loaded fc1_e4m3 -> overwritten in-place by dfc1_row!)
  //   s_blk_scale: BM * 4 B   (16B aligned for BM=96/128)
  //   s_act_t:     128 * (BM + 16) B (transposed act_col staging)
  //   s_dfc1_t:    128 * (BM + 16) B (transposed dfc1_col staging)
  //   s_warp_amax: kWarps * 4 B
  // =========================================================================
  constexpr int kTransStride = BM + 16;  // 112 for BM=96, 144 for BM=128 (16B aligned!)
  uint8_t* s_fc1_io = smem_bytes;
  float* s_blk_scale = reinterpret_cast<float*>(s_fc1_io + BM * 128);
  uint8_t* s_act_t = reinterpret_cast<uint8_t*>(s_blk_scale + BM);
  uint8_t* s_dfc1_t = s_act_t + 128 * kTransStride;
  float* s_warp_amax = reinterpret_cast<float*>(s_dfc1_t + 128 * kTransStride);

  constexpr int kVecCols = 128 / 16;
  constexpr int kTotalVecs = BM * kVecCols;
  constexpr int kIoIters = kTotalVecs / kThreads;
  static_assert(kTotalVecs % kThreads == 0, "Epilogue uint4 IO vectors must divide kThreads");

  // Step B1: Coalesced 16B load of fc1_e4m3 [BM, 128] and coalesced load of fc1_scale [BM].
#pragma unroll
  for (int it = 0; it < kIoIters; ++it) {
    const int vec_idx = tid + it * kThreads;
    const int r = vec_idx >> 3;
    const int c_vec = vec_idx & 7;
    const int global_r = row_cta + r;
    uint4 pack = make_uint4(0u, 0u, 0u, 0u);
    if (global_r < M) {
      pack = *reinterpret_cast<const uint4*>(
          fc1_e4m3_in + static_cast<int64_t>(global_r) * N + col_cta + (c_vec << 4));
    }
    *reinterpret_cast<uint4*>(s_fc1_io + (r << 7) + (c_vec << 4)) = pack;
  }
  if (tid < BM) {
    const int global_r = row_cta + tid;
    s_blk_scale[tid] =
        (global_r < M) ? fc1_scale_in[static_cast<int64_t>(block_n) * M + global_r] : 1.0f;
  }
  __syncthreads();

  // Step B2: Dequant fc1, recompute SiLU & dSiLU, update amax, stage row & transposed col outputs.
  const float eff_scale = (*scale_a_ptr) * (*scale_b_ptr);
  const float fc2_in_scale = compute_act_col ? (*fc2_in_scale_ptr) : 0.0f;
  const bool need_dfc1 = compute_dfc1_row || compute_dfc1_col;
  const float fc1_go_scale = need_dfc1 ? (*fc1_go_scale_ptr) : 0.0f;
  float thread_dfc1_amax = 0.0f;

#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int local_r0 = warp_row_base + (mi << 4) + group_id_lane;
    const int local_r1 = local_r0 + 8;
    const bool valid_r0 = (row_cta + local_r0) < M;
    const bool valid_r1 = (row_cta + local_r1) < M;
    const float bs0 = s_blk_scale[local_r0];
    const float bs1 = s_blk_scale[local_r1];

#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int local_c0 = warp_col_base + (ni << 3) + (tid_in_group << 1);
      const uint16_t f01_u16 =
          *reinterpret_cast<const uint16_t*>(s_fc1_io + (local_r0 << 7) + local_c0);
      const uint16_t f23_u16 =
          *reinterpret_cast<const uint16_t*>(s_fc1_io + (local_r1 << 7) + local_c0);
      const float2 x01_raw = e4m3x2_u16_to_f32x2(f01_u16);
      const float2 x23_raw = e4m3x2_u16_to_f32x2(f23_u16);
      const float x0 = x01_raw.x * bs0;
      const float x1 = x01_raw.y * bs0;
      const float x2 = x23_raw.x * bs1;
      const float x3 = x23_raw.y * bs1;

      const float sig0 = fast_sigmoid_f32(x0);
      const float sig1 = fast_sigmoid_f32(x1);
      const float sig2 = fast_sigmoid_f32(x2);
      const float sig3 = fast_sigmoid_f32(x3);

      if (compute_act_col) {
        const uint16_t aq01 = f32x2_to_e4m3x2_u16(
            (x0 * sig0) * fc2_in_scale, (x1 * sig1) * fc2_in_scale);
        const uint16_t aq23 = f32x2_to_e4m3x2_u16(
            (x2 * sig2) * fc2_in_scale, (x3 * sig3) * fc2_in_scale);
        s_act_t[local_c0 * kTransStride + local_r0] = static_cast<uint8_t>(aq01 & 0xffu);
        s_act_t[(local_c0 + 1) * kTransStride + local_r0] = static_cast<uint8_t>(aq01 >> 8);
        s_act_t[local_c0 * kTransStride + local_r1] = static_cast<uint8_t>(aq23 & 0xffu);
        s_act_t[(local_c0 + 1) * kTransStride + local_r1] = static_cast<uint8_t>(aq23 >> 8);
      }

      if (need_dfc1) {
        const float d0 = (acc_f32[mi][ni][0] * eff_scale) * sig0 * fmaf(x0, 1.0f - sig0, 1.0f);
        const float d1 = (acc_f32[mi][ni][1] * eff_scale) * sig1 * fmaf(x1, 1.0f - sig1, 1.0f);
        const float d2 = (acc_f32[mi][ni][2] * eff_scale) * sig2 * fmaf(x2, 1.0f - sig2, 1.0f);
        const float d3 = (acc_f32[mi][ni][3] * eff_scale) * sig3 * fmaf(x3, 1.0f - sig3, 1.0f);

        if (valid_r0) {
          thread_dfc1_amax = fmaxf(thread_dfc1_amax, fmaxf(fabsf(d0), fabsf(d1)));
        }
        if (valid_r1) {
          thread_dfc1_amax = fmaxf(thread_dfc1_amax, fmaxf(fabsf(d2), fabsf(d3)));
        }

        const uint16_t dq01 =
            dfc1_is_e5m2
                ? f32x2_to_e5m2x2_u16(d0 * fc1_go_scale, d1 * fc1_go_scale)
                : f32x2_to_e4m3x2_u16(d0 * fc1_go_scale, d1 * fc1_go_scale);
        const uint16_t dq23 =
            dfc1_is_e5m2
                ? f32x2_to_e5m2x2_u16(d2 * fc1_go_scale, d3 * fc1_go_scale)
                : f32x2_to_e4m3x2_u16(d2 * fc1_go_scale, d3 * fc1_go_scale);

        if (compute_dfc1_row) {
          // Disjoint per-thread ownership: safe in-place overwrite of s_fc1_io!
          *reinterpret_cast<uint16_t*>(s_fc1_io + (local_r0 << 7) + local_c0) = dq01;
          *reinterpret_cast<uint16_t*>(s_fc1_io + (local_r1 << 7) + local_c0) = dq23;
        }
        if (compute_dfc1_col) {
          s_dfc1_t[local_c0 * kTransStride + local_r0] = static_cast<uint8_t>(dq01 & 0xffu);
          s_dfc1_t[(local_c0 + 1) * kTransStride + local_r0] = static_cast<uint8_t>(dq01 >> 8);
          s_dfc1_t[local_c0 * kTransStride + local_r1] = static_cast<uint8_t>(dq23 & 0xffu);
          s_dfc1_t[(local_c0 + 1) * kTransStride + local_r1] = static_cast<uint8_t>(dq23 >> 8);
        }
      }
    }
  }

  if (need_dfc1) {
    const float warp_amax = warp_reduce_max_f32(thread_dfc1_amax);
    if (lane_id == 0) {
      s_warp_amax[warp_id] = warp_amax;
    }
  }
  __syncthreads();

  // Step B3: Global amax update + coalesced 16B stores for dfc1_row, act_col, dfc1_col.
  if (need_dfc1 && tid == 0) {
    float cta_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      cta_amax = fmaxf(cta_amax, s_warp_amax[w]);
    }
    atomic_max_f32_cg(fc1_go_amax_i32_ptr, cta_amax);
  }

  if (compute_dfc1_row) {
#pragma unroll
    for (int it = 0; it < kIoIters; ++it) {
      const int vec_idx = tid + it * kThreads;
      const int r = vec_idx >> 3;
      const int c_vec = vec_idx & 7;
      const int global_r = row_cta + r;
      if (global_r < M) {
        const uint4 pack =
            *reinterpret_cast<const uint4*>(s_fc1_io + (r << 7) + (c_vec << 4));
        *reinterpret_cast<uint4*>(
            dfc1_row_out + static_cast<int64_t>(global_r) * N + col_cta + (c_vec << 4)) = pack;
      }
    }
  }

  if (compute_act_col || compute_dfc1_col) {
    constexpr int kTransVecsPerCol = BM / 16;  // 6 for BM=96, 8 for BM=128
    constexpr int kTotalTransVecs = 128 * kTransVecsPerCol;
    constexpr int kTransIters = kTotalTransVecs / kThreads;
    static_assert(kTotalTransVecs % kThreads == 0, "Transposed uint4 vectors must divide kThreads");
    const bool m_vec_aligned = ((M & 15) == 0);

#pragma unroll
    for (int it = 0; it < kTransIters; ++it) {
      const int v = tid + it * kThreads;
      const int local_c = v / kTransVecsPerCol;
      const int r_base = (v % kTransVecsPerCol) << 4;
      const int global_c = col_cta + local_c;
      const int global_r = row_cta + r_base;
      if (global_r < M) {
        const int64_t dst_off = static_cast<int64_t>(global_c) * M + global_r;
        const int src_off = local_c * kTransStride + r_base;
        if (m_vec_aligned && (global_r + 16 <= M)) {
          if (compute_act_col) {
            *reinterpret_cast<uint4*>(act_col_out + dst_off) =
                *reinterpret_cast<const uint4*>(s_act_t + src_off);
          }
          if (compute_dfc1_col) {
            *reinterpret_cast<uint4*>(dfc1_col_out + dst_off) =
                *reinterpret_cast<const uint4*>(s_dfc1_t + src_off);
          }
        } else {
          if (compute_act_col) {
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              if (global_r + e < M) {
                act_col_out[dst_off + e] = s_act_t[src_off + e];
              }
            }
          }
          if (compute_dfc1_col) {
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              if (global_r + e < M) {
                dfc1_col_out[dst_off + e] = s_dfc1_t[src_off + e];
              }
            }
          }
        }
      }
    }
  }
#else
  __trap();
#endif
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
cudaError_t launch_fc1_silu_impl(
    const uint8_t* A,
    const uint8_t* B,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    const float* fc2_in_scale_ptr,
    int32_t* fc2_in_amax_i32_ptr,
    uint8_t* act_e4m3_out,
    uint8_t* fc1_e4m3_out,
    float* fc1_scale_out,
    int M,
    int N,
    int K,
    bool save_fc1_comp,
    cudaStream_t stream) {
  CUtensorMap tma_a{};
  CUtensorMap tma_b{};
  cudaError_t err = encode_fp8_tma_2d<BM, BK>(&tma_a, A, M, K);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_2d<BN, BK>(&tma_b, B, N, K);
  if (err != cudaSuccess) return err;

  constexpr int kSmemBytes = STAGES * (BM + BN) * BK + 64;
  constexpr int kThreads = WARPS_M * WARPS_N * 32;
  auto kernel = fp8_gemm_fc1_silu_quant_sm120_tma_kernel<
      BM, BN, BK, STAGES, WARPS_M, WARPS_N, USE_F32_MMA, PROMO_STEPS>;
  if constexpr (kSmemBytes > 48128) {
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    if (err != cudaSuccess) return err;
  }
  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = N >> 7;
  dim3 grid(static_cast<unsigned int>(grid_m * grid_n), 1u, 1u);
  dim3 block(kThreads, 1u, 1u);
  kernel<<<grid, block, kSmemBytes, stream>>>(
      tma_a, tma_b, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
      act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp);
  return cudaGetLastError();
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
    bool A_E5M2>
cudaError_t launch_fc2_dgrad_dsilu_impl(
    const uint8_t* A,
    const uint8_t* B,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    const uint8_t* fc1_e4m3_in,
    const float* fc1_scale_in,
    const float* fc2_in_scale_ptr,
    const float* fc1_go_scale_ptr,
    int32_t* fc1_go_amax_i32_ptr,
    uint8_t* act_col_out,
    uint8_t* dfc1_row_out,
    uint8_t* dfc1_col_out,
    int M,
    int N,
    int K,
    bool compute_act_col,
    bool compute_dfc1_row,
    bool compute_dfc1_col,
    bool dfc1_is_e5m2,
    cudaStream_t stream) {
  CUtensorMap tma_a{};
  CUtensorMap tma_b{};
  cudaError_t err = encode_fp8_tma_2d<BM, BK>(&tma_a, A, M, K);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_2d<BN, BK>(&tma_b, B, N, K);
  if (err != cudaSuccess) return err;

  constexpr int kSmemBytes = STAGES * (BM + BN) * BK + 64;
  constexpr int kThreads = WARPS_M * WARPS_N * 32;
  auto kernel = fp8_gemm_fc2_dgrad_dsilu_quant_sm120_tma_kernel<
      BM, BN, BK, STAGES, WARPS_M, WARPS_N, USE_F32_MMA, PROMO_STEPS, A_E5M2>;
  if constexpr (kSmemBytes > 48128) {
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    if (err != cudaSuccess) return err;
  }
  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = N >> 7;
  dim3 grid(static_cast<unsigned int>(grid_m * grid_n), 1u, 1u);
  dim3 block(kThreads, 1u, 1u);
  kernel<<<grid, block, kSmemBytes, stream>>>(
      tma_a, tma_b, scale_a_ptr, scale_b_ptr,
      fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
      act_col_out, dfc1_row_out, dfc1_col_out,
      M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_fp8_gemm_fc1_silu_quant_sm120(
    const uint8_t* A,
    const uint8_t* B,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    const float* fc2_in_scale_ptr,
    int32_t* fc2_in_amax_i32_ptr,
    uint8_t* act_e4m3_out,
    uint8_t* fc1_e4m3_out,
    float* fc1_scale_out,
    int M,
    int N,
    int K,
    int mode,
    int tile_id,
    bool save_fc1_comp,
    cudaStream_t stream) {
  if ((N & 127) != 0) {
    return cudaErrorInvalidValue;
  }
  if (tile_id == 0) {
    if (mode == 0) {
      return launch_fc1_silu_impl<96, 128, 64, 3, 2, 2, true, 2>(
          A, B, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
          act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp, stream);
    }
    if (mode == 1) {
      return launch_fc1_silu_impl<96, 128, 64, 3, 2, 2, false, 2>(
          A, B, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
          act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp, stream);
    }
    if (mode == 2) {
      return launch_fc1_silu_impl<96, 128, 64, 3, 2, 2, false, 4>(
          A, B, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
          act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp, stream);
    }
    if (mode == 3) {
      return launch_fc1_silu_impl<96, 128, 64, 3, 2, 2, false, 8>(
          A, B, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
          act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp, stream);
    }
    return cudaErrorInvalidValue;
  }
  if (tile_id == 2 || tile_id == 1) {
    if ((K & 127) != 0) {
      return cudaErrorInvalidValue;
    }
    if (mode == 0) {
      return launch_fc1_silu_impl<128, 128, 128, 2, 4, 2, true, 2>(
          A, B, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
          act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp, stream);
    }
    if (mode == 1) {
      return launch_fc1_silu_impl<128, 128, 128, 2, 4, 2, false, 2>(
          A, B, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
          act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp, stream);
    }
    if (mode == 2) {
      return launch_fc1_silu_impl<128, 128, 128, 2, 4, 2, false, 4>(
          A, B, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
          act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp, stream);
    }
    if (mode == 3) {
      return launch_fc1_silu_impl<128, 128, 128, 2, 4, 2, false, 8>(
          A, B, scale_a_ptr, scale_b_ptr, fc2_in_scale_ptr, fc2_in_amax_i32_ptr,
          act_e4m3_out, fc1_e4m3_out, fc1_scale_out, M, N, K, save_fc1_comp, stream);
    }
    return cudaErrorInvalidValue;
  }
  return cudaErrorNotSupported;
}

cudaError_t launch_fp8_gemm_fc2_dgrad_dsilu_quant_sm120(
    const uint8_t* A,
    const uint8_t* B,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    const uint8_t* fc1_e4m3_in,
    const float* fc1_scale_in,
    const float* fc2_in_scale_ptr,
    const float* fc1_go_scale_ptr,
    int32_t* fc1_go_amax_i32_ptr,
    uint8_t* act_col_out,
    uint8_t* dfc1_row_out,
    uint8_t* dfc1_col_out,
    int M,
    int N,
    int K,
    int mode,
    int tile_id,
    bool a_e5m2,
    bool compute_act_col,
    bool compute_dfc1_row,
    bool compute_dfc1_col,
    bool dfc1_is_e5m2,
    cudaStream_t stream) {
  if ((N & 127) != 0) {
    return cudaErrorInvalidValue;
  }
  if (a_e5m2) {
    // E5M2 dy x E4M3 W: strictly FP32-accumulated MMA (overflow-free under TE HYBRID).
    if (tile_id == 0) {
      return launch_fc2_dgrad_dsilu_impl<96, 128, 64, 3, 2, 2, true, 2, true>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    if ((tile_id == 2 || tile_id == 1) && (K & 127) == 0) {
      return launch_fc2_dgrad_dsilu_impl<128, 128, 128, 2, 4, 2, true, 2, true>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    return cudaErrorNotSupported;
  }

  if (tile_id == 0) {
    if (mode == 0) {
      return launch_fc2_dgrad_dsilu_impl<96, 128, 64, 3, 2, 2, true, 2, false>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    if (mode == 1) {
      return launch_fc2_dgrad_dsilu_impl<96, 128, 64, 3, 2, 2, false, 2, false>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    if (mode == 2) {
      return launch_fc2_dgrad_dsilu_impl<96, 128, 64, 3, 2, 2, false, 4, false>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    if (mode == 3) {
      return launch_fc2_dgrad_dsilu_impl<96, 128, 64, 3, 2, 2, false, 8, false>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    return cudaErrorInvalidValue;
  }
  if (tile_id == 2 || tile_id == 1) {
    if ((K & 127) != 0) {
      return cudaErrorInvalidValue;
    }
    if (mode == 0) {
      return launch_fc2_dgrad_dsilu_impl<128, 128, 128, 2, 4, 2, true, 2, false>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    if (mode == 1) {
      return launch_fc2_dgrad_dsilu_impl<128, 128, 128, 2, 4, 2, false, 2, false>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    if (mode == 2) {
      return launch_fc2_dgrad_dsilu_impl<128, 128, 128, 2, 4, 2, false, 4, false>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    if (mode == 3) {
      return launch_fc2_dgrad_dsilu_impl<128, 128, 128, 2, 4, 2, false, 8, false>(
          A, B, scale_a_ptr, scale_b_ptr,
          fc1_e4m3_in, fc1_scale_in, fc2_in_scale_ptr, fc1_go_scale_ptr, fc1_go_amax_i32_ptr,
          act_col_out, dfc1_row_out, dfc1_col_out,
          M, N, K, compute_act_col, compute_dfc1_row, compute_dfc1_col, dfc1_is_e5m2, stream);
    }
    return cudaErrorInvalidValue;
  }
  return cudaErrorNotSupported;
}

}  // namespace fp8_sm120_gemm
