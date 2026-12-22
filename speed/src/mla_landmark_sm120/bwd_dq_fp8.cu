#include "mla_landmark_sm120.h"

#include <cmath>
#include <type_traits>

namespace mla_landmark_sm120 {

namespace {

// Single-pass sm_120a TMA FP8 Landmark Attention Backward dQ (BM=64, BN=64, D=64, 4 warps, 3 CTAs/SM):
// - Unified 2-stage TMA pipeline over Phase 1 (sparse remote top-M) + Phase 2 (local historical).
// - S = Q@K^T & dP = dO@V^T in FP8-F16 (2048 FLOPs/clk/SM, or f32 toggle); dS@K ALWAYS in FP8-F32.
// - Per-row dynamic E4M3 scaling on ds_tilde (factoring gate * dp_scale / sum outside MMA -> zero underflow).
// - Exact FP32 Landmark col-63 rank-1 update reading K_fp8[63] directly from SMEM (zero extra HBM).
// - Phase 3 diagonal causal block executes in exact BF16 MMA using Delta_bf16 reusing 24 KiB SMEM.
template <bool HAS_REMOTE, bool USE_F32_MMA, bool BSHD_KV = false, bool STRICT_CAUSAL = false>
__global__ __launch_bounds__(128, 3)
void mla_landmark_bwd_dq_fp8_sm120_kernel(
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_kt,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_pk,
    const __grid_constant__ CUtensorMap tma_pkt,
    const __grid_constant__ CUtensorMap tma_pv,
    const __nv_bfloat16* __restrict__ Q_bf16,
    const __nv_bfloat16* __restrict__ KV_bf16,
    const __nv_bfloat16* __restrict__ A_bf16,
    const __nv_bfloat16* __restrict__ DO_bhtd,
    const uint8_t* __restrict__ Q_fp8,
    const uint8_t* __restrict__ DO_fp8,
    const float* __restrict__ scale_q,
    const float* __restrict__ scale_k,
    const float* __restrict__ scale_v,
    const float* __restrict__ scale_do,
    const float* __restrict__ scale_pk,
    const float* __restrict__ scale_pv,
    const int32_t* __restrict__ Routes,
    const float* __restrict__ LSE_in,
    const float* __restrict__ Delta_bf16,
    const float* __restrict__ Delta_fp8,
    __nv_bfloat16* __restrict__ DQ_out,
    int B,
    int T,
    int NP,
    int H,
    int R,
    int L_phys,
    int top_m,
    float scale,
    bool a_vec_ok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kStages = 2;
  constexpr int kTileBytes = 64 * 64;             // 4096 B per 64x64 FP8 tile
  constexpr int kStageBytesTotal = 3 * kTileBytes; // K + V + K_T = 12,288 B
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kInv448 = 1.0f / 448.0f;

  // Dynamic SMEM: 2 x 12 KiB + 16 B mbar = 24,592 B (3 CTAs/SM <= 100 KiB).
  extern __shared__ __align__(128) uint8_t smem_bytes[];
  uint8_t* smem_K = smem_bytes;
  uint8_t* smem_V = smem_K + kStages * kTileBytes;
  uint8_t* smem_Kt = smem_V + kStages * kTileBytes;
  uint64_t* smem_mbar = reinterpret_cast<uint64_t*>(smem_Kt + kStages * kTileBytes);

  // LPT reverse-order + 4-head L2 swizzle (exact match to fwd & Triton schedule).
  const int num_m = T >> 6;
  const int num_bh = B * H;
  const int group_h = num_bh < 4 ? num_bh : 4;
  const int launch_idx = static_cast<int>(blockIdx.y) * num_m + static_cast<int>(blockIdx.x);
  const int group_size = num_m * group_h;
  const int group_id = launch_idx / group_size;
  const int rem = launch_idx - group_id * group_size;
  const int first_bh = group_id * group_h;
  const int cur_group_h = (num_bh - first_bh) < group_h ? (num_bh - first_bh) : group_h;
  const int bh = first_bh + (rem % cur_group_h);
  const int rank = rem / cur_group_h;
  const int start_m = (num_m - 1) - rank;
  const int b = bh / H;
  const int h = bh - b * H;

  const int tid_cta = static_cast<int>(threadIdx.x);
  const int warp_id = tid_cta >> 5;
  const int lane_id = tid_cta & 31;
  const int group = lane_id >> 2;
  const int tid = lane_id & 3;

  const int b_lane_nt = lane_id >> 4;
  const int b_lane_c = (lane_id >> 3) & 1;
  const int b_lane_r = (b_lane_nt << 3) + (lane_id & 7);

  const int n_rem = HAS_REMOTE ? top_m : 0;
  const int total_blocks = n_rem + start_m;
  const int num_remote_blocks = HAS_REMOTE ? (NP >> 6) : 0;
  const int64_t route_base =
      HAS_REMOTE ? (static_cast<int64_t>(bh) * num_m + start_m) * top_m : 0;
  const float scale_log2 = scale * kLog2E;

  const int r0_local = (warp_id << 4) + group;
  const int r1_local = r0_local + 8;
  const int r0_abs = (start_m << 6) + r0_local;
  const int r1_abs = r0_abs + 8;
  const int64_t bh_r0 = static_cast<int64_t>(bh) * T + r0_abs;
  const int64_t bh_r1 = static_cast<int64_t>(bh) * T + r1_abs;

  const float lse0 = LSE_in[bh_r0];
  const float lse1 = LSE_in[bh_r1];
  const float del_bf16_0 = Delta_bf16[bh_r0];
  const float del_bf16_1 = Delta_bf16[bh_r1];
  const float del_hist_0 = (Delta_fp8 != nullptr) ? Delta_fp8[bh_r0] : del_bf16_0;
  const float del_hist_1 = (Delta_fp8 != nullptr) ? Delta_fp8[bh_r1] : del_bf16_1;

  // Persistent FP32 dQ accumulator (2 rows x 64 dims per lane).
  float dq_f32[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    dq_f32[n][0] = 0.0f;
    dq_f32[n][1] = 0.0f;
    dq_f32[n][2] = 0.0f;
    dq_f32[n][3] = 0.0f;
  }

  // =========================================================================
  // Unified Phase 1 (Remote Top-M) + Phase 2 (Local Historical 0..start_m-1)
  // =========================================================================
  if (total_blocks > 0) {
    const float q_scale_log2_r0 = scale_q[bh_r0] * scale_log2;
    const float q_scale_log2_r1 = scale_q[bh_r1] * scale_log2;
    const float do_scale_r0 = scale_do[bh_r0];
    const float do_scale_r1 = scale_do[bh_r1];

    uint32_t q_frag[2][4];
    uint32_t do_frag[2][4];
    {
      const uint8_t* q_row0 = Q_fp8 + bh_r0 * 64;
      const uint8_t* q_row1 = Q_fp8 + bh_r1 * 64;
      q_frag[0][0] = *reinterpret_cast<const uint32_t*>(q_row0 + (tid << 2));
      q_frag[0][1] = *reinterpret_cast<const uint32_t*>(q_row1 + (tid << 2));
      q_frag[0][2] = *reinterpret_cast<const uint32_t*>(q_row0 + 16 + (tid << 2));
      q_frag[0][3] = *reinterpret_cast<const uint32_t*>(q_row1 + 16 + (tid << 2));
      q_frag[1][0] = *reinterpret_cast<const uint32_t*>(q_row0 + 32 + (tid << 2));
      q_frag[1][1] = *reinterpret_cast<const uint32_t*>(q_row1 + 32 + (tid << 2));
      q_frag[1][2] = *reinterpret_cast<const uint32_t*>(q_row0 + 48 + (tid << 2));
      q_frag[1][3] = *reinterpret_cast<const uint32_t*>(q_row1 + 48 + (tid << 2));

      const uint8_t* do_row0 = DO_fp8 + bh_r0 * 64;
      const uint8_t* do_row1 = DO_fp8 + bh_r1 * 64;
      do_frag[0][0] = *reinterpret_cast<const uint32_t*>(do_row0 + (tid << 2));
      do_frag[0][1] = *reinterpret_cast<const uint32_t*>(do_row1 + (tid << 2));
      do_frag[0][2] = *reinterpret_cast<const uint32_t*>(do_row0 + 16 + (tid << 2));
      do_frag[0][3] = *reinterpret_cast<const uint32_t*>(do_row1 + 16 + (tid << 2));
      do_frag[1][0] = *reinterpret_cast<const uint32_t*>(do_row0 + 32 + (tid << 2));
      do_frag[1][1] = *reinterpret_cast<const uint32_t*>(do_row1 + 32 + (tid << 2));
      do_frag[1][2] = *reinterpret_cast<const uint32_t*>(do_row0 + 48 + (tid << 2));
      do_frag[1][3] = *reinterpret_cast<const uint32_t*>(do_row1 + 48 + (tid << 2));
    }

    auto issue_kv_tma = [&](int idx_t, int st) {
      const uint32_t bar = smem_u32addr(smem_mbar + st);
      mbar_arrive_expect_tx(bar, static_cast<uint32_t>(kStageBytesTotal));
      if constexpr (HAS_REMOTE) {
        if (idx_t < n_rem) {
          const int blk_id = Routes[route_base + idx_t];
          const int coord_y = bh * NP + (blk_id << 6);
          tma_load_2d(smem_u32addr(smem_K + st * kTileBytes), &tma_pk, 0, coord_y, bar);
          tma_load_2d(smem_u32addr(smem_V + st * kTileBytes), &tma_pv, 0, coord_y, bar);
          tma_load_2d(smem_u32addr(smem_Kt + st * kTileBytes), &tma_pkt, 0, coord_y, bar);
          return;
        }
      }
      const int kb = idx_t - n_rem;
      const int coord_y = (bh * num_m + kb) << 6;
      tma_load_2d(smem_u32addr(smem_K + st * kTileBytes), &tma_k, 0, coord_y, bar);
      tma_load_2d(smem_u32addr(smem_V + st * kTileBytes), &tma_v, 0, coord_y, bar);
      tma_load_2d(smem_u32addr(smem_Kt + st * kTileBytes), &tma_kt, 0, coord_y, bar);
    };

    if (tid_cta == 0) {
      mbar_init(smem_u32addr(smem_mbar + 0), 1);
      mbar_init(smem_u32addr(smem_mbar + 1), 1);
      mbar_fence_init();
    }
    __syncthreads();

    if (tid_cta == 0) {
      issue_kv_tma(0, 0);
      if (total_blocks > 1) {
        issue_kv_tma(1, 1);
      }
    }

    const int lm_lane = (group << 2) | 3;

    for (int idx = 0; idx < total_blocks; ++idx) {
      const int st = idx & 1;
      const int phase = (idx >> 1) & 1;
      mbar_wait_parity(smem_u32addr(smem_mbar + st), phase);

      float2 sk2;
      float sv_blk;
      if constexpr (HAS_REMOTE) {
        if (idx < n_rem) {
          const int blk_id = Routes[route_base + idx];
          const int64_t p_blk = static_cast<int64_t>(bh) * num_remote_blocks + blk_id;
          sk2 = reinterpret_cast<const float2*>(scale_pk)[p_blk];
          sv_blk = scale_pv[p_blk];
        } else {
          const int64_t l_blk = static_cast<int64_t>(bh) * num_m + (idx - n_rem);
          sk2 = reinterpret_cast<const float2*>(scale_k)[l_blk];
          sv_blk = scale_v[l_blk];
        }
      } else {
        const int64_t l_blk = static_cast<int64_t>(bh) * num_m + idx;
        sk2 = reinterpret_cast<const float2*>(scale_k)[l_blk];
        sv_blk = scale_v[l_blk];
      }
      const float sk_norm = sk2.x;
      const float sk_lm = sk2.y;
      const float s_scale0 = q_scale_log2_r0 * sk_norm;
      const float s_scale1 = q_scale_log2_r1 * sk_norm;
      const float dp_scale0 = do_scale_r0 * sv_blk;
      const float dp_scale1 = do_scale_r1 * sv_blk;

      const uint8_t* sK = smem_K + st * kTileBytes;
      const uint8_t* sV = smem_V + st * kTileBytes;
      const uint8_t* sKt = smem_Kt + st * kTileBytes;

      uint32_t b_frag[2][4];
      float p_u[8][4];
      float lm_r0, lm_r1;
      float sum0 = 0.0f;
      float sum1 = 0.0f;

      // 1) S = Q_fp8 @ K_fp8^T -> p_u (unscaled [0,1]) + lm_r0/1 + sum0/1
      ldmatrix_x4(b_frag[0], smem_u32addr(sK + swz_fp8_64b(b_lane_r, b_lane_c)));
      if constexpr (USE_F32_MMA) {
        float s_f32[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          s_f32[n][0] = 0.0f;
          s_f32[n][1] = 0.0f;
          s_f32[n][2] = 0.0f;
          s_f32[n][3] = 0.0f;
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          } else {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 0], q_frag[0], b_frag[cur][0], b_frag[cur][1]);
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 1], q_frag[0], b_frag[cur][2], b_frag[cur][3]);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 0], q_frag[1], b_frag[cur][0], b_frag[cur][1]);
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 1], q_frag[1], b_frag[cur][2], b_frag[cur][3]);
        }
        lm_r0 = __shfl_sync(0xffffffffu, s_f32[7][1], lm_lane) * (q_scale_log2_r0 * sk_lm);
        lm_r1 = __shfl_sync(0xffffffffu, s_f32[7][3], lm_lane) * (q_scale_log2_r1 * sk_lm);
        if (tid == 3) {
          s_f32[7][1] = -INFINITY;
          s_f32[7][3] = -INFINITY;
        }
        float nm_raw0 = -INFINITY;
        float nm_raw1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          nm_raw0 = fmaxf(nm_raw0, fmaxf(s_f32[n][0], s_f32[n][1]));
          nm_raw1 = fmaxf(nm_raw1, fmaxf(s_f32[n][2], s_f32[n][3]));
        }
        nm_raw0 = fmaxf(nm_raw0, __shfl_xor_sync(0xffffffffu, nm_raw0, 1));
        nm_raw0 = fmaxf(nm_raw0, __shfl_xor_sync(0xffffffffu, nm_raw0, 2));
        nm_raw1 = fmaxf(nm_raw1, __shfl_xor_sync(0xffffffffu, nm_raw1, 1));
        nm_raw1 = fmaxf(nm_raw1, __shfl_xor_sync(0xffffffffu, nm_raw1, 2));
        const float neg_nm0 = -nm_raw0 * s_scale0;
        const float neg_nm1 = -nm_raw1 * s_scale1;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          p_u[n][0] = ex2_approx_ftz(fmaf(s_f32[n][0], s_scale0, neg_nm0));
          p_u[n][1] = (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(s_f32[n][1], s_scale0, neg_nm0));
          p_u[n][2] = ex2_approx_ftz(fmaf(s_f32[n][2], s_scale1, neg_nm1));
          p_u[n][3] = (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(s_f32[n][3], s_scale1, neg_nm1));
          sum0 += p_u[n][0] + p_u[n][1];
          sum1 += p_u[n][2] + p_u[n][3];
        }
      } else {
        uint32_t s_f16[8][2];
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          } else {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f16(
              s_f16[np * 2 + 0][0], s_f16[np * 2 + 0][1], q_frag[0], b_frag[cur][0], b_frag[cur][1], 0u, 0u);
          mma_m16n8k32_e4m3_f16(
              s_f16[np * 2 + 1][0], s_f16[np * 2 + 1][1], q_frag[0], b_frag[cur][2], b_frag[cur][3], 0u, 0u);
        }
        uint32_t hmax0 = 0u;
        uint32_t hmax1 = 0u;
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f16(
              s_f16[np * 2 + 0][0], s_f16[np * 2 + 0][1], q_frag[1], b_frag[cur][0], b_frag[cur][1],
              s_f16[np * 2 + 0][0], s_f16[np * 2 + 0][1]);
          mma_m16n8k32_e4m3_f16(
              s_f16[np * 2 + 1][0], s_f16[np * 2 + 1][1], q_frag[1], b_frag[cur][2], b_frag[cur][3],
              s_f16[np * 2 + 1][0], s_f16[np * 2 + 1][1]);
          if (np == 1) {
            hmax0 = hmax2_u32(s_f16[0][0], s_f16[1][0]);
            hmax1 = hmax2_u32(s_f16[0][1], s_f16[1][1]);
          } else if (np > 1) {
            const int prev_n = (np - 1) * 2;
            hmax0 = hmax2_u32(hmax0, hmax2_u32(s_f16[prev_n][0], s_f16[prev_n + 1][0]));
            hmax1 = hmax2_u32(hmax1, hmax2_u32(s_f16[prev_n][1], s_f16[prev_n + 1][1]));
          }
        }
        const float2 lm_f01 = f16x2_to_f32x2(s_f16[7][0]);
        const float2 lm_f23 = f16x2_to_f32x2(s_f16[7][1]);
        lm_r0 = __shfl_sync(0xffffffffu, lm_f01.y, lm_lane) * (q_scale_log2_r0 * sk_lm);
        lm_r1 = __shfl_sync(0xffffffffu, lm_f23.y, lm_lane) * (q_scale_log2_r1 * sk_lm);
        if (tid == 3) {
          s_f16[7][0] = (s_f16[7][0] & 0x0000ffffu) | 0xfbff0000u;
          s_f16[7][1] = (s_f16[7][1] & 0x0000ffffu) | 0xfbff0000u;
        }
        hmax0 = hmax2_u32(hmax0, hmax2_u32(s_f16[6][0], s_f16[7][0]));
        hmax1 = hmax2_u32(hmax1, hmax2_u32(s_f16[6][1], s_f16[7][1]));
        const float2 fm0 = f16x2_to_f32x2(hmax0);
        const float2 fm1 = f16x2_to_f32x2(hmax1);
        float nm_raw0 = fmaxf(fm0.x, fm0.y);
        float nm_raw1 = fmaxf(fm1.x, fm1.y);
        nm_raw0 = fmaxf(nm_raw0, __shfl_xor_sync(0xffffffffu, nm_raw0, 1));
        nm_raw0 = fmaxf(nm_raw0, __shfl_xor_sync(0xffffffffu, nm_raw0, 2));
        nm_raw1 = fmaxf(nm_raw1, __shfl_xor_sync(0xffffffffu, nm_raw1, 1));
        nm_raw1 = fmaxf(nm_raw1, __shfl_xor_sync(0xffffffffu, nm_raw1, 2));
        const float neg_nm0 = -nm_raw0 * s_scale0;
        const float neg_nm1 = -nm_raw1 * s_scale1;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 f01 = f16x2_to_f32x2(s_f16[n][0]);
          const float2 f23 = f16x2_to_f32x2(s_f16[n][1]);
          p_u[n][0] = ex2_approx_ftz(fmaf(f01.x, s_scale0, neg_nm0));
          p_u[n][1] = (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(f01.y, s_scale0, neg_nm0));
          p_u[n][2] = ex2_approx_ftz(fmaf(f23.x, s_scale1, neg_nm1));
          p_u[n][3] = (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(f23.y, s_scale1, neg_nm1));
          sum0 += p_u[n][0] + p_u[n][1];
          sum1 += p_u[n][2] + p_u[n][3];
        }
      }
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      const float inv_sum0 = rcp_approx_ftz(sum0);
      const float inv_sum1 = rcp_approx_ftz(sum1);
      const float gate0 = ex2_approx_ftz(lm_r0 - lse0);
      const float gate1 = ex2_approx_ftz(lm_r1 - lse1);

      // 2) dP = dO_fp8 @ V_fp8^T -> avg_raw -> in-place ds_raw (overwriting p_u!) -> ds_frag[2][4]
      float avg_raw0 = 0.0f;
      float avg_raw1 = 0.0f;
      float amax_ds0 = 0.0f;
      float amax_ds1 = 0.0f;
      ldmatrix_x4(b_frag[0], smem_u32addr(sV + swz_fp8_64b(b_lane_r, b_lane_c)));

      if constexpr (USE_F32_MMA) {
        float dp_f32[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          dp_f32[n][0] = 0.0f;
          dp_f32[n][1] = 0.0f;
          dp_f32[n][2] = 0.0f;
          dp_f32[n][3] = 0.0f;
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sV + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          } else {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sV + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(dp_f32[np * 2 + 0], do_frag[0], b_frag[cur][0], b_frag[cur][1]);
          mma_m16n8k32_e4m3_f32(dp_f32[np * 2 + 1], do_frag[0], b_frag[cur][2], b_frag[cur][3]);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sV + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(dp_f32[np * 2 + 0], do_frag[1], b_frag[cur][0], b_frag[cur][1]);
          mma_m16n8k32_e4m3_f32(dp_f32[np * 2 + 1], do_frag[1], b_frag[cur][2], b_frag[cur][3]);
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          avg_raw0 = fmaf(p_u[n][0], dp_f32[n][0], avg_raw0);
          avg_raw0 = fmaf(p_u[n][1], dp_f32[n][1], avg_raw0);
          avg_raw1 = fmaf(p_u[n][2], dp_f32[n][2], avg_raw1);
          avg_raw1 = fmaf(p_u[n][3], dp_f32[n][3], avg_raw1);
        }
        avg_raw0 += __shfl_xor_sync(0xffffffffu, avg_raw0, 1);
        avg_raw0 += __shfl_xor_sync(0xffffffffu, avg_raw0, 2);
        avg_raw1 += __shfl_xor_sync(0xffffffffu, avg_raw1, 1);
        avg_raw1 += __shfl_xor_sync(0xffffffffu, avg_raw1, 2);
        avg_raw0 *= inv_sum0;
        avg_raw1 *= inv_sum1;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          p_u[n][0] *= (dp_f32[n][0] - avg_raw0);
          p_u[n][1] *= (dp_f32[n][1] - avg_raw0);
          p_u[n][2] *= (dp_f32[n][2] - avg_raw1);
          p_u[n][3] *= (dp_f32[n][3] - avg_raw1);
          amax_ds0 = fmaxf(amax_ds0, fmaxf(fabsf(p_u[n][0]), fabsf(p_u[n][1])));
          amax_ds1 = fmaxf(amax_ds1, fmaxf(fabsf(p_u[n][2]), fabsf(p_u[n][3])));
        }
      } else {
        uint32_t dp_f16[8][2];
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sV + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          } else {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sV + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f16(
              dp_f16[np * 2 + 0][0], dp_f16[np * 2 + 0][1], do_frag[0], b_frag[cur][0], b_frag[cur][1], 0u, 0u);
          mma_m16n8k32_e4m3_f16(
              dp_f16[np * 2 + 1][0], dp_f16[np * 2 + 1][1], do_frag[0], b_frag[cur][2], b_frag[cur][3], 0u, 0u);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sV + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f16(
              dp_f16[np * 2 + 0][0], dp_f16[np * 2 + 0][1], do_frag[1], b_frag[cur][0], b_frag[cur][1],
              dp_f16[np * 2 + 0][0], dp_f16[np * 2 + 0][1]);
          mma_m16n8k32_e4m3_f16(
              dp_f16[np * 2 + 1][0], dp_f16[np * 2 + 1][1], do_frag[1], b_frag[cur][2], b_frag[cur][3],
              dp_f16[np * 2 + 1][0], dp_f16[np * 2 + 1][1]);
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 d01 = f16x2_to_f32x2(dp_f16[n][0]);
          const float2 d23 = f16x2_to_f32x2(dp_f16[n][1]);
          avg_raw0 = fmaf(p_u[n][0], d01.x, avg_raw0);
          avg_raw0 = fmaf(p_u[n][1], d01.y, avg_raw0);
          avg_raw1 = fmaf(p_u[n][2], d23.x, avg_raw1);
          avg_raw1 = fmaf(p_u[n][3], d23.y, avg_raw1);
        }
        avg_raw0 += __shfl_xor_sync(0xffffffffu, avg_raw0, 1);
        avg_raw0 += __shfl_xor_sync(0xffffffffu, avg_raw0, 2);
        avg_raw1 += __shfl_xor_sync(0xffffffffu, avg_raw1, 1);
        avg_raw1 += __shfl_xor_sync(0xffffffffu, avg_raw1, 2);
        avg_raw0 *= inv_sum0;
        avg_raw1 *= inv_sum1;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 d01 = f16x2_to_f32x2(dp_f16[n][0]);
          const float2 d23 = f16x2_to_f32x2(dp_f16[n][1]);
          p_u[n][0] *= (d01.x - avg_raw0);
          p_u[n][1] *= (d01.y - avg_raw0);
          p_u[n][2] *= (d23.x - avg_raw1);
          p_u[n][3] *= (d23.y - avg_raw1);
          amax_ds0 = fmaxf(amax_ds0, fmaxf(fabsf(p_u[n][0]), fabsf(p_u[n][1])));
          amax_ds1 = fmaxf(amax_ds1, fmaxf(fabsf(p_u[n][2]), fabsf(p_u[n][3])));
        }
      }

      amax_ds0 = fmaxf(amax_ds0, __shfl_xor_sync(0xffffffffu, amax_ds0, 1));
      amax_ds0 = fmaxf(amax_ds0, __shfl_xor_sync(0xffffffffu, amax_ds0, 2));
      amax_ds1 = fmaxf(amax_ds1, __shfl_xor_sync(0xffffffffu, amax_ds1, 1));
      amax_ds1 = fmaxf(amax_ds1, __shfl_xor_sync(0xffffffffu, amax_ds1, 2));

      const float amax_c0 = fmaxf(amax_ds0, 1.0e-12f);
      const float amax_c1 = fmaxf(amax_ds1, 1.0e-12f);
      const float inv_ds0 = 448.0f * rcp_approx_ftz(amax_c0);
      const float inv_ds1 = 448.0f * rcp_approx_ftz(amax_c1);

      uint32_t ds_frag[2][4];
      uint16_t prev_ds0 = 0u;
      uint16_t prev_ds1 = 0u;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint16_t cur_ds0 = f32x2_to_e4m3x2_u16(p_u[n][0] * inv_ds0, p_u[n][1] * inv_ds0);
        const uint16_t cur_ds1 = f32x2_to_e4m3x2_u16(p_u[n][2] * inv_ds1, p_u[n][3] * inv_ds1);
        if ((n & 1) == 0) {
          prev_ds0 = cur_ds0;
          prev_ds1 = cur_ds1;
        } else {
          const int kh = n >> 2;
          const int fb = n & 2;
          ds_frag[kh][fb + 0] = pack_quad_16cols_e4m3(prev_ds0, cur_ds0, group, tid);
          ds_frag[kh][fb + 1] = pack_quad_16cols_e4m3(prev_ds1, cur_ds1, group, tid);
        }
      }

      // 3) Exact FP32 Landmark col-63 rank-1 update reading K_fp8[63] directly from SMEM sK!
      const float ds_lm0_k = gate0 * (avg_raw0 * dp_scale0 - del_hist_0) * sk_lm;
      const float ds_lm1_k = gate1 * (avg_raw1 * dp_scale1 - del_hist_1) * sk_lm;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int c0 = (n << 3) + (tid << 1);
        const uint16_t k2 = *reinterpret_cast<const uint16_t*>(
            sK + swz_fp8_64b(63, c0 >> 4) + (c0 & 15));
        const float2 klm = e4m3x2_u16_to_f32x2(k2);
        dq_f32[n][0] = fmaf(ds_lm0_k, klm.x, dq_f32[n][0]);
        dq_f32[n][1] = fmaf(ds_lm0_k, klm.y, dq_f32[n][1]);
        dq_f32[n][2] = fmaf(ds_lm1_k, klm.x, dq_f32[n][2]);
        dq_f32[n][3] = fmaf(ds_lm1_k, klm.y, dq_f32[n][3]);
      }

      // 4) dQ += (dS_norm_e4m3 @ K_T_e4m3) * row_dq_scale (ALWAYS FP8-F32 MMA!)
      const float row_dq_scale0 = gate0 * dp_scale0 * inv_sum0 * (amax_c0 * kInv448) * sk_norm;
      const float row_dq_scale1 = gate1 * dp_scale1 * inv_sum1 * (amax_c1 * kInv448) * sk_norm;

      float ddq[8][4];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        ddq[n][0] = 0.0f;
        ddq[n][1] = 0.0f;
        ddq[n][2] = 0.0f;
        ddq[n][3] = 0.0f;
      }
      ldmatrix_x4(b_frag[0], smem_u32addr(sKt + swz_fp8_64b(b_lane_r, b_lane_c)));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int cur = np & 1;
        const int nxt = cur ^ 1;
        if (np + 1 < 4) {
          ldmatrix_x4(b_frag[nxt], smem_u32addr(sKt + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
        } else {
          ldmatrix_x4(b_frag[nxt], smem_u32addr(sKt + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
        }
        mma_m16n8k32_e4m3_f32(ddq[np * 2 + 0], ds_frag[0], b_frag[cur][0], b_frag[cur][1]);
        mma_m16n8k32_e4m3_f32(ddq[np * 2 + 1], ds_frag[0], b_frag[cur][2], b_frag[cur][3]);
      }
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int cur = np & 1;
        const int nxt = cur ^ 1;
        if (np + 1 < 4) {
          ldmatrix_x4(b_frag[nxt], smem_u32addr(sKt + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
        }
        mma_m16n8k32_e4m3_f32(ddq[np * 2 + 0], ds_frag[1], b_frag[cur][0], b_frag[cur][1]);
        mma_m16n8k32_e4m3_f32(ddq[np * 2 + 1], ds_frag[1], b_frag[cur][2], b_frag[cur][3]);
        if (np > 0) {
          const int p0 = (np - 1) * 2;
          const int p1 = p0 + 1;
          dq_f32[p0][0] = fmaf(row_dq_scale0, ddq[p0][0], dq_f32[p0][0]);
          dq_f32[p0][1] = fmaf(row_dq_scale0, ddq[p0][1], dq_f32[p0][1]);
          dq_f32[p0][2] = fmaf(row_dq_scale1, ddq[p0][2], dq_f32[p0][2]);
          dq_f32[p0][3] = fmaf(row_dq_scale1, ddq[p0][3], dq_f32[p0][3]);
          dq_f32[p1][0] = fmaf(row_dq_scale0, ddq[p1][0], dq_f32[p1][0]);
          dq_f32[p1][1] = fmaf(row_dq_scale0, ddq[p1][1], dq_f32[p1][1]);
          dq_f32[p1][2] = fmaf(row_dq_scale1, ddq[p1][2], dq_f32[p1][2]);
          dq_f32[p1][3] = fmaf(row_dq_scale1, ddq[p1][3], dq_f32[p1][3]);
        }
      }
      dq_f32[6][0] = fmaf(row_dq_scale0, ddq[6][0], dq_f32[6][0]);
      dq_f32[6][1] = fmaf(row_dq_scale0, ddq[6][1], dq_f32[6][1]);
      dq_f32[6][2] = fmaf(row_dq_scale1, ddq[6][2], dq_f32[6][2]);
      dq_f32[6][3] = fmaf(row_dq_scale1, ddq[6][3], dq_f32[6][3]);
      dq_f32[7][0] = fmaf(row_dq_scale0, ddq[7][0], dq_f32[7][0]);
      dq_f32[7][1] = fmaf(row_dq_scale0, ddq[7][1], dq_f32[7][1]);
      dq_f32[7][2] = fmaf(row_dq_scale1, ddq[7][2], dq_f32[7][2]);
      dq_f32[7][3] = fmaf(row_dq_scale1, ddq[7][3], dq_f32[7][3]);

      // 5) Release stage `st` and prefetch idx + 2
      __syncthreads();
      if (tid_cta == 0 && idx + 2 < total_blocks) {
        issue_kv_tma(idx + 2, st);
      }
    }

    if (tid_cta == 0) {
      mbar_inval(smem_u32addr(smem_mbar + 0));
      mbar_inval(smem_u32addr(smem_mbar + 1));
    }
    __syncthreads();
  }

  // =========================================================================
  // Phase 3: Exact BF16 Diagonal Causal Block (kb == start_m) reusing SMEM
  // =========================================================================
  constexpr int kDiagStride = 72;
  __nv_bfloat16* s_K_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_bytes);
  __nv_bfloat16* s_V_bf16 = s_K_bf16 + 64 * kDiagStride;

  {
    const int row = tid_cta >> 1;
    const int half_c = (tid_cta & 1) << 5;
    const int64_t bt = static_cast<int64_t>(b) * T + ((start_m << 6) + row);
    __nv_bfloat16* sk_dst = s_K_bf16 + row * kDiagStride + half_c;
    __nv_bfloat16* sv_dst = s_V_bf16 + row * kDiagStride + half_c;

    if constexpr (BSHD_KV) {
      const __nv_bfloat16* k_row_src = KV_bf16 + (bt * H + h) * 64 + half_c;
      const __nv_bfloat16* v_row_src = A_bf16 + (bt * H + h) * 64 + half_c;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint4*>(sk_dst + j * 8) =
            *reinterpret_cast<const uint4*>(k_row_src + j * 8);
        *reinterpret_cast<uint4*>(sv_dst + j * 8) =
            *reinterpret_cast<const uint4*>(v_row_src + j * 8);
      }
    } else {
      const __nv_bfloat16* kv_row = KV_bf16 + (bt * H + h) * 112;
      if (half_c == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          *reinterpret_cast<uint4*>(sk_dst + j * 8) =
              *reinterpret_cast<const uint4*>(kv_row + j * 8);
        }
      } else {
        *reinterpret_cast<uint4*>(sk_dst + 0) = *reinterpret_cast<const uint4*>(kv_row + 32);
        *reinterpret_cast<uint4*>(sk_dst + 8) = *reinterpret_cast<const uint4*>(kv_row + 40);
        const __nv_bfloat16* kr_src = A_bf16 + bt * L_phys + (2 * R);
        if (a_vec_ok) {
          *reinterpret_cast<uint4*>(sk_dst + 16) = *reinterpret_cast<const uint4*>(kr_src + 0);
          *reinterpret_cast<uint4*>(sk_dst + 24) = *reinterpret_cast<const uint4*>(kr_src + 8);
        } else {
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            sk_dst[16 + e] = kr_src[e];
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint4*>(sv_dst + j * 8) =
            *reinterpret_cast<const uint4*>(kv_row + 48 + half_c + j * 8);
      }
    }
  }
  __syncthreads();

  const int64_t q_row0_off = (static_cast<int64_t>(b) * T + r0_abs) * H * 64 + h * 64;
  const int64_t q_row1_off = (static_cast<int64_t>(b) * T + r1_abs) * H * 64 + h * 64;
  const int64_t do_row0_off = BSHD_KV ? q_row0_off : (bh_r0 * 64);
  const int64_t do_row1_off = BSHD_KV ? q_row1_off : (bh_r1 * 64);

  float s_diag[8][4];
  float dp_diag[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    s_diag[n][0] = 0.0f;
    s_diag[n][1] = 0.0f;
    s_diag[n][2] = 0.0f;
    s_diag[n][3] = 0.0f;
    dp_diag[n][0] = 0.0f;
    dp_diag[n][1] = 0.0f;
    dp_diag[n][2] = 0.0f;
    dp_diag[n][3] = 0.0f;
  }

#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k0 = ks << 4;
    uint32_t qa[4];
    qa[0] = *reinterpret_cast<const uint32_t*>(Q_bf16 + q_row0_off + k0 + (tid << 1));
    qa[1] = *reinterpret_cast<const uint32_t*>(Q_bf16 + q_row1_off + k0 + (tid << 1));
    qa[2] = *reinterpret_cast<const uint32_t*>(Q_bf16 + q_row0_off + k0 + 8 + (tid << 1));
    qa[3] = *reinterpret_cast<const uint32_t*>(Q_bf16 + q_row1_off + k0 + 8 + (tid << 1));
    uint32_t doa[4];
    doa[0] = *reinterpret_cast<const uint32_t*>(DO_bhtd + do_row0_off + k0 + (tid << 1));
    doa[1] = *reinterpret_cast<const uint32_t*>(DO_bhtd + do_row1_off + k0 + (tid << 1));
    doa[2] = *reinterpret_cast<const uint32_t*>(DO_bhtd + do_row0_off + k0 + 8 + (tid << 1));
    doa[3] = *reinterpret_cast<const uint32_t*>(DO_bhtd + do_row1_off + k0 + 8 + (tid << 1));
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int k_idx = ((n << 3) + group) * kDiagStride + k0;
      const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(s_K_bf16 + k_idx + (tid << 1));
      const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(s_K_bf16 + k_idx + 8 + (tid << 1));
      mma_m16n8k16_bf16_f32(s_diag[n], qa, kb0, kb1);
      const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(s_V_bf16 + k_idx + (tid << 1));
      const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(s_V_bf16 + k_idx + 8 + (tid << 1));
      mma_m16n8k16_bf16_f32(dp_diag[n], doa, vb0, vb1);
    }
  }

  const int eff_r0 = STRICT_CAUSAL ? (r0_local - 1) : ((r0_local == 63) ? 62 : r0_local);
  const int eff_r1 = STRICT_CAUSAL ? (r1_local - 1) : ((r1_local == 63) ? 62 : r1_local);
  const bool lse_ok0 = (!STRICT_CAUSAL) || (lse0 > -INFINITY);
  const bool lse_ok1 = (!STRICT_CAUSAL) || (lse1 > -INFINITY);
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int c0 = (n << 3) + (tid << 1);
    const int c1 = c0 + 1;
    const float p0 = (lse_ok0 && eff_r0 >= c0) ? ex2_approx_ftz(fmaf(s_diag[n][0], scale_log2, -lse0)) : 0.0f;
    const float p1 = (lse_ok0 && eff_r0 >= c1) ? ex2_approx_ftz(fmaf(s_diag[n][1], scale_log2, -lse0)) : 0.0f;
    const float p2 = (lse_ok1 && eff_r1 >= c0) ? ex2_approx_ftz(fmaf(s_diag[n][2], scale_log2, -lse1)) : 0.0f;
    const float p3 = (lse_ok1 && eff_r1 >= c1) ? ex2_approx_ftz(fmaf(s_diag[n][3], scale_log2, -lse1)) : 0.0f;
    s_diag[n][0] = p0 * (dp_diag[n][0] - del_bf16_0);
    s_diag[n][1] = p1 * (dp_diag[n][1] - del_bf16_0);
    s_diag[n][2] = p2 * (dp_diag[n][2] - del_bf16_1);
    s_diag[n][3] = p3 * (dp_diag[n][3] - del_bf16_1);
  }

  // Exact BF16 dS_diag @ K_diag -> dq_f32
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int n0 = ks * 2;
    const int n1 = n0 + 1;
    uint32_t dsa[4];
    dsa[0] = f32x2_to_bf16x2_u32(s_diag[n0][0], s_diag[n0][1]);
    dsa[1] = f32x2_to_bf16x2_u32(s_diag[n0][2], s_diag[n0][3]);
    dsa[2] = f32x2_to_bf16x2_u32(s_diag[n1][0], s_diag[n1][1]);
    dsa[3] = f32x2_to_bf16x2_u32(s_diag[n1][2], s_diag[n1][3]);
    const int k0 = (ks << 4) + (tid << 1);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d = (n << 3) + group;
      const uint16_t k0v = __bfloat16_as_ushort(s_K_bf16[k0 * kDiagStride + d]);
      const uint16_t k1v = __bfloat16_as_ushort(s_K_bf16[(k0 + 1) * kDiagStride + d]);
      const uint16_t k2v = __bfloat16_as_ushort(s_K_bf16[(k0 + 8) * kDiagStride + d]);
      const uint16_t k3v = __bfloat16_as_ushort(s_K_bf16[(k0 + 9) * kDiagStride + d]);
      const uint32_t kb0 = static_cast<uint32_t>(k0v) | (static_cast<uint32_t>(k1v) << 16);
      const uint32_t kb1 = static_cast<uint32_t>(k2v) | (static_cast<uint32_t>(k3v) << 16);
      mma_m16n8k16_bf16_f32(dq_f32[n], dsa, kb0, kb1);
    }
  }

  // Final scaled BF16 BSHD dQ writeback
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int c0 = (n << 3) + (tid << 1);
    *reinterpret_cast<uint32_t*>(DQ_out + q_row0_off + c0) =
        f32x2_to_bf16x2_u32(dq_f32[n][0] * scale, dq_f32[n][1] * scale);
    *reinterpret_cast<uint32_t*>(DQ_out + q_row1_off + c0) =
        f32x2_to_bf16x2_u32(dq_f32[n][2] * scale, dq_f32[n][3] * scale);
  }
#else
  (void)tma_k; (void)tma_kt; (void)tma_v; (void)tma_pk; (void)tma_pkt; (void)tma_pv;
  (void)Q_bf16; (void)KV_bf16; (void)A_bf16; (void)DO_bhtd; (void)Q_fp8; (void)DO_fp8;
  (void)scale_q; (void)scale_k; (void)scale_v; (void)scale_do; (void)scale_pk; (void)scale_pv;
  (void)Routes; (void)LSE_in; (void)Delta_bf16; (void)Delta_fp8; (void)DQ_out;
  (void)B; (void)T; (void)NP; (void)H; (void)R; (void)L_phys; (void)top_m; (void)scale; (void)a_vec_ok;
#endif
}

template <bool HAS_REMOTE, bool USE_F32_MMA, bool BSHD_KV = false, bool STRICT_CAUSAL = false>
cudaError_t launch_bwd_dq_impl(
    const CUtensorMap& tma_k,
    const CUtensorMap& tma_kt,
    const CUtensorMap& tma_v,
    const CUtensorMap& tma_pk,
    const CUtensorMap& tma_pkt,
    const CUtensorMap& tma_pv,
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* KV_bf16,
    const __nv_bfloat16* A_bf16,
    const __nv_bfloat16* DO_bhtd,
    const uint8_t* Q_fp8,
    const uint8_t* DO_fp8,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const float* scale_do,
    const float* scale_pk,
    const float* scale_pv,
    const int32_t* Routes,
    const float* LSE_in,
    const float* Delta_bf16,
    const float* Delta_fp8,
    __nv_bfloat16* DQ_out,
    int B,
    int T,
    int NP,
    int H,
    int R,
    int L_phys,
    int top_m,
    float scale,
    bool a_vec_ok,
    cudaStream_t stream) {
  constexpr int kSmemBytes = 2 * 3 * 64 * 64 + 64;  // 24,640 B -> 3 CTAs/SM
  dim3 grid(static_cast<unsigned int>(T >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(128u, 1u, 1u);
  mla_landmark_bwd_dq_fp8_sm120_kernel<HAS_REMOTE, USE_F32_MMA, BSHD_KV, STRICT_CAUSAL><<<grid, block, kSmemBytes, stream>>>(
      tma_k, tma_kt, tma_v, tma_pk, tma_pkt, tma_pv,
      Q_bf16, KV_bf16, A_bf16, DO_bhtd, Q_fp8, DO_fp8,
      scale_q, scale_k, scale_v, scale_do, scale_pk, scale_pv,
      Routes, LSE_in, Delta_bf16, Delta_fp8, DQ_out,
      B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_landmark_bwd_dq_fp8_sm120(
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* KV_bf16,
    const __nv_bfloat16* A_bf16,
    const __nv_bfloat16* DO_bhtd,
    const uint8_t* Q_fp8,
    const uint8_t* K_fp8,
    const uint8_t* K_T_fp8,
    const uint8_t* V_fp8,
    const uint8_t* DO_fp8,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const float* scale_do,
    const uint8_t* PK_fp8,
    const uint8_t* PK_T_fp8,
    const uint8_t* PV_fp8,
    const float* scale_pk,
    const float* scale_pv,
    const int32_t* Routes,
    const float* LSE_in,
    const float* Delta_bf16,
    const float* Delta_fp8,
    __nv_bfloat16* DQ_out,
    int B,
    int T,
    int NP,
    int H,
    int R,
    int L_phys,
    int top_m,
    float scale,
    bool has_remote,
    bool use_f32_mma,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || (T & 63) != 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t local_rows = static_cast<int64_t>(B) * H * T;
  CUtensorMap tma_k{}, tma_kt{}, tma_v{}, tma_pk{}, tma_pkt{}, tma_pv{};

  cudaError_t err = encode_fp8_tma_64x64(&tma_k, K_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_kt, K_T_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_v, V_fp8, local_rows);
  if (err != cudaSuccess) return err;

  if (has_remote) {
    if (NP <= 0 || (NP & 63) != 0 || top_m <= 0 || PK_fp8 == nullptr || PK_T_fp8 == nullptr ||
        PV_fp8 == nullptr || scale_pk == nullptr || scale_pv == nullptr || Routes == nullptr) {
      return cudaErrorInvalidValue;
    }
    const int64_t remote_rows = static_cast<int64_t>(B) * H * NP;
    err = encode_fp8_tma_64x64(&tma_pk, PK_fp8, remote_rows);
    if (err != cudaSuccess) return err;
    err = encode_fp8_tma_64x64(&tma_pkt, PK_T_fp8, remote_rows);
    if (err != cudaSuccess) return err;
    err = encode_fp8_tma_64x64(&tma_pv, PV_fp8, remote_rows);
    if (err != cudaSuccess) return err;
  }

  const bool a_vec_ok =
      (((2 * R) & 7) == 0) && ((L_phys & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(A_bf16) & 15u) == 0u);

  if (has_remote) {
    if (use_f32_mma) {
      return launch_bwd_dq_impl<true, true>(
          tma_k, tma_kt, tma_v, tma_pk, tma_pkt, tma_pv,
          Q_bf16, KV_bf16, A_bf16, DO_bhtd, Q_fp8, DO_fp8,
          scale_q, scale_k, scale_v, scale_do, scale_pk, scale_pv,
          Routes, LSE_in, Delta_bf16, Delta_fp8, DQ_out,
          B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok, stream);
    }
    return launch_bwd_dq_impl<true, false>(
        tma_k, tma_kt, tma_v, tma_pk, tma_pkt, tma_pv,
        Q_bf16, KV_bf16, A_bf16, DO_bhtd, Q_fp8, DO_fp8,
        scale_q, scale_k, scale_v, scale_do, scale_pk, scale_pv,
        Routes, LSE_in, Delta_bf16, Delta_fp8, DQ_out,
        B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok, stream);
  }
  if (use_f32_mma) {
    return launch_bwd_dq_impl<false, true>(
        tma_k, tma_kt, tma_v, tma_pk, tma_pkt, tma_pv,
        Q_bf16, KV_bf16, A_bf16, DO_bhtd, Q_fp8, DO_fp8,
        scale_q, scale_k, scale_v, scale_do, scale_pk, scale_pv,
        Routes, LSE_in, Delta_bf16, Delta_fp8, DQ_out,
        B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok, stream);
  }
  return launch_bwd_dq_impl<false, false>(
      tma_k, tma_kt, tma_v, tma_pk, tma_pkt, tma_pv,
      Q_bf16, KV_bf16, A_bf16, DO_bhtd, Q_fp8, DO_fp8,
      scale_q, scale_k, scale_v, scale_do, scale_pk, scale_pv,
      Routes, LSE_in, Delta_bf16, Delta_fp8, DQ_out,
      B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok, stream);
}

cudaError_t launch_mola_landmark_bwd_dq_fp8_sm120(
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* K_bf16,
    const __nv_bfloat16* V_bf16,
    const __nv_bfloat16* DO_bshd,
    const uint8_t* Q_fp8,
    const uint8_t* K_fp8,
    const uint8_t* K_T_fp8,
    const uint8_t* V_fp8,
    const uint8_t* DO_fp8,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const float* scale_do,
    const uint8_t* PK_fp8,
    const uint8_t* PK_T_fp8,
    const uint8_t* PV_fp8,
    const float* scale_pk,
    const float* scale_pv,
    const int32_t* Routes,
    const float* LSE_in,
    const float* Delta_bf16,
    const float* Delta_fp8,
    __nv_bfloat16* DQ_out,
    int B,
    int T,
    int NP,
    int H,
    int top_m,
    float scale,
    bool has_remote,
    bool strict_causal,
    bool use_f32_mma,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || (T & 63) != 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t local_rows = static_cast<int64_t>(B) * H * T;
  CUtensorMap tma_k{}, tma_kt{}, tma_v{}, tma_pk{}, tma_pkt{}, tma_pv{};

  cudaError_t err = encode_fp8_tma_64x64(&tma_k, K_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_kt, K_T_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_v, V_fp8, local_rows);
  if (err != cudaSuccess) return err;

  if (has_remote) {
    if (NP <= 0 || (NP & 63) != 0 || top_m <= 0 || PK_fp8 == nullptr || PK_T_fp8 == nullptr ||
        PV_fp8 == nullptr || scale_pk == nullptr || scale_pv == nullptr || Routes == nullptr) {
      return cudaErrorInvalidValue;
    }
    const int64_t remote_rows = static_cast<int64_t>(B) * H * NP;
    err = encode_fp8_tma_64x64(&tma_pk, PK_fp8, remote_rows);
    if (err != cudaSuccess) return err;
    err = encode_fp8_tma_64x64(&tma_pkt, PK_T_fp8, remote_rows);
    if (err != cudaSuccess) return err;
    err = encode_fp8_tma_64x64(&tma_pv, PV_fp8, remote_rows);
    if (err != cudaSuccess) return err;
  }

  auto dispatch = [&](auto has_rem_c, auto f32_c, auto strict_c) {
    return launch_bwd_dq_impl<has_rem_c.value, f32_c.value, true, strict_c.value>(
        tma_k, tma_kt, tma_v, tma_pk, tma_pkt, tma_pv,
        Q_bf16, K_bf16, V_bf16, DO_bshd, Q_fp8, DO_fp8,
        scale_q, scale_k, scale_v, scale_do, scale_pk, scale_pv,
        Routes, LSE_in, Delta_bf16, Delta_fp8, DQ_out,
        B, T, NP, H, 0, 0, top_m, scale, true, stream);
  };
  if (has_remote) {
    if (use_f32_mma) {
      return strict_causal
          ? dispatch(std::true_type{}, std::true_type{}, std::true_type{})
          : dispatch(std::true_type{}, std::true_type{}, std::false_type{});
    }
    return strict_causal
        ? dispatch(std::true_type{}, std::false_type{}, std::true_type{})
        : dispatch(std::true_type{}, std::false_type{}, std::false_type{});
  }
  if (use_f32_mma) {
    return strict_causal
        ? dispatch(std::false_type{}, std::true_type{}, std::true_type{})
        : dispatch(std::false_type{}, std::true_type{}, std::false_type{});
  }
  return strict_causal
      ? dispatch(std::false_type{}, std::false_type{}, std::true_type{})
      : dispatch(std::false_type{}, std::false_type{}, std::false_type{});
}

}  // namespace mla_landmark_sm120
