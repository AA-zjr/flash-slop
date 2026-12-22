#include "mla_landmark_sm120.h"

#include <cmath>
#include <type_traits>

namespace mla_landmark_sm120 {

namespace {

// Single-pass sm_120a TMA FP8 Landmark Attention Forward (BM=64, BN=64, D=64, 4 warps, 4 CTAs/SM):
// - Double-buffered 2-stage TMA pipeline (18 KiB SMEM -> 4 resident CTAs/SM + 24 KiB L1 on RTX 5090).
// - Hardware MUFU.EX2 (ex2.approx.ftz.f32) + MUFU.RCP (rcp.approx.ftz.f32) + HMNMX2 (max.f16x2).
// - Zero-s_f32 in-place FP16 softmax with fused kLog2PScale + FFMA + interleaved quad shuffle.
// - Uniform scalar block scales (sk_norm, sk_lm, sv_blk) -> zero inner-loop vector LDGs.
// - Warp-uniform lazy alpha rescaling (__any_sync skips 32 FMULs + 2 MUFU.EX2 on ~85% of blocks).
// - Phase 3 diagonal causal block executes in exact BF16 MMA reusing SMEM.
template <bool HAS_REMOTE, bool USE_F32_MMA, bool BSHD_KV = false, bool STRICT_CAUSAL = false>
__global__ __launch_bounds__(128, 4)
void mla_landmark_fwd_fp8_sm120_kernel(
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_vt,
    const __grid_constant__ CUtensorMap tma_pk,
    const __grid_constant__ CUtensorMap tma_pv,
    const __nv_bfloat16* __restrict__ Q_bf16,
    const __nv_bfloat16* __restrict__ KV_bf16,
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint8_t* __restrict__ Q_fp8,
    const float* __restrict__ scale_q,
    const float* __restrict__ scale_k,
    const float* __restrict__ scale_v,
    const float* __restrict__ scale_pk,
    const float* __restrict__ scale_pv,
    const int32_t* __restrict__ Routes,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ LSE_out,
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
  constexpr int kTileBytes = 64 * 64;          // 4096 B per 64x64 FP8 tile
  constexpr int kStageBytesTotal = 2 * kTileBytes;
  constexpr float kLog2E = 1.4426950408889634f;
  // Folding PScale = 2^kLog2PScale directly into ex2 eliminates 32 FMULs + kInvPScale per block!
  constexpr float kLog2PScale = USE_F32_MMA ? 8.0f : 5.0f;  // 2^8=256 (f32), 2^5=32 (f16_safe)

  // Dynamic SMEM: 2 x 4 KiB K + 2 x 4 KiB V_T + 2 x 8 B mbar = 16,400 B (Phase 3 uses 18,432 B).
  extern __shared__ __align__(128) uint8_t smem_bytes[];
  uint8_t* smem_K = smem_bytes;
  uint8_t* smem_Vt = smem_bytes + kStages * kTileBytes;
  uint64_t* smem_mbar = reinterpret_cast<uint64_t*>(smem_bytes + 2 * kStages * kTileBytes);

  // LPT reverse-order + 4-head L2 swizzle (matches Triton production schedule).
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
  const int warp_id = tid_cta >> 5;   // 0..3 (each warp owns 16 query rows)
  const int lane_id = tid_cta & 31;
  const int group = lane_id >> 2;     // 0..7
  const int tid = lane_id & 3;        // 0..3

  const int b_lane_nt = lane_id >> 4;
  const int b_lane_c = (lane_id >> 3) & 1;
  const int b_lane_r = (b_lane_nt << 3) + (lane_id & 7);

  const int n_rem = HAS_REMOTE ? top_m : 0;
  const int total_blocks = n_rem + start_m;
  const int num_remote_blocks = HAS_REMOTE ? (NP >> 6) : 0;
  const int64_t route_base =
      HAS_REMOTE ? (static_cast<int64_t>(bh) * num_m + start_m) * top_m : 0;
  const float scale_log2 = scale * kLog2E;

  // Load Q_e4m3 & per-token scale_q ONCE into warp registers (zero inner-loop overhead).
  uint32_t q_frag[2][4];
  const int r0_abs_init = (start_m << 6) + (warp_id << 4) + group;
  const int r1_abs_init = r0_abs_init + 8;
  const float q_scale_log2_r0 = scale_q[static_cast<int64_t>(bh) * T + r0_abs_init] * scale_log2;
  const float q_scale_log2_r1 = scale_q[static_cast<int64_t>(bh) * T + r1_abs_init] * scale_log2;
  if (total_blocks > 0) {
    const uint8_t* q_row0 = Q_fp8 + (static_cast<int64_t>(bh) * T + r0_abs_init) * 64;
    const uint8_t* q_row1 = Q_fp8 + (static_cast<int64_t>(bh) * T + r1_abs_init) * 64;
    q_frag[0][0] = *reinterpret_cast<const uint32_t*>(q_row0 + (tid << 2));
    q_frag[0][1] = *reinterpret_cast<const uint32_t*>(q_row1 + (tid << 2));
    q_frag[0][2] = *reinterpret_cast<const uint32_t*>(q_row0 + 16 + (tid << 2));
    q_frag[0][3] = *reinterpret_cast<const uint32_t*>(q_row1 + 16 + (tid << 2));
    q_frag[1][0] = *reinterpret_cast<const uint32_t*>(q_row0 + 32 + (tid << 2));
    q_frag[1][1] = *reinterpret_cast<const uint32_t*>(q_row1 + 32 + (tid << 2));
    q_frag[1][2] = *reinterpret_cast<const uint32_t*>(q_row0 + 48 + (tid << 2));
    q_frag[1][3] = *reinterpret_cast<const uint32_t*>(q_row1 + 48 + (tid << 2));
  }

  // Output accumulator (FP32) + online Landmark softmax state (2 rows per lane).
  float acc_f32[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    acc_f32[n][0] = 0.0f;
    acc_f32[n][1] = 0.0f;
    acc_f32[n][2] = 0.0f;
    acc_f32[n][3] = 0.0f;
  }
  float m_prev0 = -INFINITY;
  float m_prev1 = -INFINITY;
  float l_prev0 = 0.0f;
  float l_prev1 = 0.0f;

  // =========================================================================
  // Unified Phase 1 (Remote Top-M) + Phase 2 (Local Historical 0..start_m-1)
  // =========================================================================
  if (total_blocks > 0) {
    auto issue_kv_tma = [&](int idx_t, int st) {
      const uint32_t bar = smem_u32addr(smem_mbar + st);
      mbar_arrive_expect_tx(bar, static_cast<uint32_t>(kStageBytesTotal));
      if constexpr (HAS_REMOTE) {
        if (idx_t < n_rem) {
          const int blk_id = Routes[route_base + idx_t];
          const int coord_y = bh * NP + (blk_id << 6);
          tma_load_2d(smem_u32addr(smem_K + st * kTileBytes), &tma_pk, 0, coord_y, bar);
          tma_load_2d(smem_u32addr(smem_Vt + st * kTileBytes), &tma_pv, 0, coord_y, bar);
          return;
        }
      }
      const int kb = idx_t - n_rem;
      const int coord_y = (bh * num_m + kb) << 6;
      tma_load_2d(smem_u32addr(smem_K + st * kTileBytes), &tma_k, 0, coord_y, bar);
      tma_load_2d(smem_u32addr(smem_Vt + st * kTileBytes), &tma_vt, 0, coord_y, bar);
    };

    if (tid_cta == 0) {
      mbar_init(smem_u32addr(smem_mbar + 0), 1);
      mbar_init(smem_u32addr(smem_mbar + 1), 1);
      mbar_fence_init();
    }
    __syncthreads();

    // Double-buffer prologue: fill stage 0 (idx=0) and stage 1 (idx=1).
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

      // 1. Wait for stage `st` TMA completion (while stage `st^1` is already prefetching idx+1!).
      mbar_wait_parity(smem_u32addr(smem_mbar + st), phase);

      // Uniform scalar block scales (1 ULDG.64 + 1 ULDG.32 across entire CTA!).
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

      const uint8_t* sK = smem_K + st * kTileBytes;
      const uint8_t* sVt = smem_Vt + st * kTileBytes;

      const float s_scale0 = q_scale_log2_r0 * sk_norm;
      const float s_scale1 = q_scale_log2_r1 * sk_norm;

      // 2. S = Q_e4m3 @ K_e4m3^T + Landmark 2-level Softmax + in-register P_e4m3 packing.
      uint32_t b_frag[2][4];
      uint32_t p_frag[2][4];
      float lm_r0, lm_r1;
      float sum0 = 0.0f;
      float sum1 = 0.0f;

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
        // ks = 0 (k=0..31)
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(
                b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          } else {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 0], q_frag[0], b_frag[cur][0], b_frag[cur][1]);
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 1], q_frag[0], b_frag[cur][2], b_frag[cur][3]);
        }
        // ks = 1 (k=32..63)
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(
                b_frag[nxt],
                smem_u32addr(sK + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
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

        const float neg_nm0 = kLog2PScale - nm_raw0 * s_scale0;
        const float neg_nm1 = kLog2PScale - nm_raw1 * s_scale1;

        uint16_t prev_p0 = 0u;
        uint16_t prev_p1 = 0u;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float p0 = ex2_approx_ftz(fmaf(s_f32[n][0], s_scale0, neg_nm0));
          const float p1 =
              (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(s_f32[n][1], s_scale0, neg_nm0));
          const float p2 = ex2_approx_ftz(fmaf(s_f32[n][2], s_scale1, neg_nm1));
          const float p3 =
              (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(s_f32[n][3], s_scale1, neg_nm1));
          sum0 += p0 + p1;
          sum1 += p2 + p3;
          const uint16_t cur_p0 = f32x2_to_e4m3x2_u16(p0, p1);
          const uint16_t cur_p1 = f32x2_to_e4m3x2_u16(p2, p3);
          if ((n & 1) == 0) {
            prev_p0 = cur_p0;
            prev_p1 = cur_p1;
          } else {
            const int kh = n >> 2;
            const int fb = n & 2;
            p_frag[kh][fb + 0] = pack_quad_16cols_e4m3(prev_p0, cur_p0, group, tid);
            p_frag[kh][fb + 1] = pack_quad_16cols_e4m3(prev_p1, cur_p1, group, tid);
          }
        }
      } else {
        uint32_t s_f16[8][2];
        // ks = 0 (hardware zero C -> 2048 FLOPs/clk/SM!)
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(
                b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          } else {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sK + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f16(
              s_f16[np * 2 + 0][0], s_f16[np * 2 + 0][1], q_frag[0], b_frag[cur][0], b_frag[cur][1], 0u, 0u);
          mma_m16n8k32_e4m3_f16(
              s_f16[np * 2 + 1][0], s_f16[np * 2 + 1][1], q_frag[0], b_frag[cur][2], b_frag[cur][3], 0u, 0u);
        }
        // ks = 1, overlapping HMNMX2 reduction of previous pair with current MMA!
        uint32_t hmax0 = 0u;
        uint32_t hmax1 = 0u;
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(
                b_frag[nxt],
                smem_u32addr(sK + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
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

        // Extract landmark col 63 (n=7, tid=3, hi half) and mask to -65504.0h before finishing HMNMX2.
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

        const float neg_nm0 = kLog2PScale - nm_raw0 * s_scale0;
        const float neg_nm1 = kLog2PScale - nm_raw1 * s_scale1;

        // Stream F2F + FFMA + MUFU.EX2 + F2FP + interleaved quad SHFL/PRMT (zero s_f32[8][4]!).
        uint16_t prev_p0 = 0u;
        uint16_t prev_p1 = 0u;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 f01 = f16x2_to_f32x2(s_f16[n][0]);
          const float2 f23 = f16x2_to_f32x2(s_f16[n][1]);
          const float p0 = ex2_approx_ftz(fmaf(f01.x, s_scale0, neg_nm0));
          const float p1 =
              (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(f01.y, s_scale0, neg_nm0));
          const float p2 = ex2_approx_ftz(fmaf(f23.x, s_scale1, neg_nm1));
          const float p3 =
              (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(f23.y, s_scale1, neg_nm1));
          sum0 += p0 + p1;
          sum1 += p2 + p3;
          const uint16_t cur_p0 = f32x2_to_e4m3x2_u16(p0, p1);
          const uint16_t cur_p1 = f32x2_to_e4m3x2_u16(p2, p3);
          if ((n & 1) == 0) {
            prev_p0 = cur_p0;
            prev_p1 = cur_p1;
          } else {
            const int kh = n >> 2;
            const int fb = n & 2;
            p_frag[kh][fb + 0] = pack_quad_16cols_e4m3(prev_p0, cur_p0, group, tid);
            p_frag[kh][fb + 1] = pack_quad_16cols_e4m3(prev_p1, cur_p1, group, tid);
          }
        }
      }

      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

      // 3. Online Landmark normalization update (warp-uniform lazy alpha skips 32 FMULs on ~85% of blocks!).
      float row_sv0, row_sv1;
      if (idx == 0) {
        m_prev0 = lm_r0;
        m_prev1 = lm_r1;
        l_prev0 = 1.0f;
        l_prev1 = 1.0f;
        row_sv0 = rcp_approx_ftz(sum0) * sv_blk;
        row_sv1 = rcp_approx_ftz(sum1) * sv_blk;
      } else if (__any_sync(0xffffffffu, (lm_r0 > m_prev0) || (lm_r1 > m_prev1))) {
        const float mc0 = fmaxf(m_prev0, lm_r0);
        const float mc1 = fmaxf(m_prev1, lm_r1);
        const float alpha0 = ex2_approx_ftz(m_prev0 - mc0);
        const float alpha1 = ex2_approx_ftz(m_prev1 - mc1);
        const float lm_p0 = ex2_approx_ftz(lm_r0 - mc0);
        const float lm_p1 = ex2_approx_ftz(lm_r1 - mc1);
        l_prev0 = fmaf(l_prev0, alpha0, lm_p0);
        l_prev1 = fmaf(l_prev1, alpha1, lm_p1);
        m_prev0 = mc0;
        m_prev1 = mc1;
        row_sv0 = (lm_p0 * rcp_approx_ftz(sum0)) * sv_blk;
        row_sv1 = (lm_p1 * rcp_approx_ftz(sum1)) * sv_blk;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          acc_f32[n][0] *= alpha0;
          acc_f32[n][1] *= alpha0;
          acc_f32[n][2] *= alpha1;
          acc_f32[n][3] *= alpha1;
        }
      } else {
        const float lm_p0 = ex2_approx_ftz(lm_r0 - m_prev0);
        const float lm_p1 = ex2_approx_ftz(lm_r1 - m_prev1);
        l_prev0 += lm_p0;
        l_prev1 += lm_p1;
        row_sv0 = (lm_p0 * rcp_approx_ftz(sum0)) * sv_blk;
        row_sv1 = (lm_p1 * rcp_approx_ftz(sum1)) * sv_blk;
      }

      // 4. delta_O = P_e4m3 @ V_T_e4m3^T ([16, 64] @ [64_d, 64_k]^T = [16, 64_d]) -> FP32 acc.
      ldmatrix_x4(b_frag[0], smem_u32addr(sVt + swz_fp8_64b(b_lane_r, b_lane_c)));
      if constexpr (USE_F32_MMA) {
        float do_f32[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          do_f32[n][0] = 0.0f;
          do_f32[n][1] = 0.0f;
          do_f32[n][2] = 0.0f;
          do_f32[n][3] = 0.0f;
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(
                b_frag[nxt],
                smem_u32addr(sVt + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          } else {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sVt + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(do_f32[np * 2 + 0], p_frag[0], b_frag[cur][0], b_frag[cur][1]);
          mma_m16n8k32_e4m3_f32(do_f32[np * 2 + 1], p_frag[0], b_frag[cur][2], b_frag[cur][3]);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(
                b_frag[nxt],
                smem_u32addr(sVt + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(do_f32[np * 2 + 0], p_frag[1], b_frag[cur][0], b_frag[cur][1]);
          mma_m16n8k32_e4m3_f32(do_f32[np * 2 + 1], p_frag[1], b_frag[cur][2], b_frag[cur][3]);
          if (np > 0) {
            const int p0 = (np - 1) * 2;
            const int p1 = p0 + 1;
            acc_f32[p0][0] = fmaf(row_sv0, do_f32[p0][0], acc_f32[p0][0]);
            acc_f32[p0][1] = fmaf(row_sv0, do_f32[p0][1], acc_f32[p0][1]);
            acc_f32[p0][2] = fmaf(row_sv1, do_f32[p0][2], acc_f32[p0][2]);
            acc_f32[p0][3] = fmaf(row_sv1, do_f32[p0][3], acc_f32[p0][3]);
            acc_f32[p1][0] = fmaf(row_sv0, do_f32[p1][0], acc_f32[p1][0]);
            acc_f32[p1][1] = fmaf(row_sv0, do_f32[p1][1], acc_f32[p1][1]);
            acc_f32[p1][2] = fmaf(row_sv1, do_f32[p1][2], acc_f32[p1][2]);
            acc_f32[p1][3] = fmaf(row_sv1, do_f32[p1][3], acc_f32[p1][3]);
          }
        }
        acc_f32[6][0] = fmaf(row_sv0, do_f32[6][0], acc_f32[6][0]);
        acc_f32[6][1] = fmaf(row_sv0, do_f32[6][1], acc_f32[6][1]);
        acc_f32[6][2] = fmaf(row_sv1, do_f32[6][2], acc_f32[6][2]);
        acc_f32[6][3] = fmaf(row_sv1, do_f32[6][3], acc_f32[6][3]);
        acc_f32[7][0] = fmaf(row_sv0, do_f32[7][0], acc_f32[7][0]);
        acc_f32[7][1] = fmaf(row_sv0, do_f32[7][1], acc_f32[7][1]);
        acc_f32[7][2] = fmaf(row_sv1, do_f32[7][2], acc_f32[7][2]);
        acc_f32[7][3] = fmaf(row_sv1, do_f32[7][3], acc_f32[7][3]);
      } else {
        uint32_t do_f16[8][2];
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(
                b_frag[nxt],
                smem_u32addr(sVt + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          } else {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sVt + swz_fp8_64b(b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f16(
              do_f16[np * 2 + 0][0], do_f16[np * 2 + 0][1], p_frag[0], b_frag[cur][0], b_frag[cur][1], 0u, 0u);
          mma_m16n8k32_e4m3_f16(
              do_f16[np * 2 + 1][0], do_f16[np * 2 + 1][1], p_frag[0], b_frag[cur][2], b_frag[cur][3], 0u, 0u);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(
                b_frag[nxt],
                smem_u32addr(sVt + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f16(
              do_f16[np * 2 + 0][0], do_f16[np * 2 + 0][1], p_frag[1], b_frag[cur][0], b_frag[cur][1],
              do_f16[np * 2 + 0][0], do_f16[np * 2 + 0][1]);
          mma_m16n8k32_e4m3_f16(
              do_f16[np * 2 + 1][0], do_f16[np * 2 + 1][1], p_frag[1], b_frag[cur][2], b_frag[cur][3],
              do_f16[np * 2 + 1][0], do_f16[np * 2 + 1][1]);
          // Interleave F2F + FFMA of previous pair (np-1) with current TC MMA!
          if (np > 0) {
            const int p0 = (np - 1) * 2;
            const int p1 = p0 + 1;
            const float2 a01 = f16x2_to_f32x2(do_f16[p0][0]);
            const float2 a23 = f16x2_to_f32x2(do_f16[p0][1]);
            acc_f32[p0][0] = fmaf(row_sv0, a01.x, acc_f32[p0][0]);
            acc_f32[p0][1] = fmaf(row_sv0, a01.y, acc_f32[p0][1]);
            acc_f32[p0][2] = fmaf(row_sv1, a23.x, acc_f32[p0][2]);
            acc_f32[p0][3] = fmaf(row_sv1, a23.y, acc_f32[p0][3]);
            const float2 b01 = f16x2_to_f32x2(do_f16[p1][0]);
            const float2 b23 = f16x2_to_f32x2(do_f16[p1][1]);
            acc_f32[p1][0] = fmaf(row_sv0, b01.x, acc_f32[p1][0]);
            acc_f32[p1][1] = fmaf(row_sv0, b01.y, acc_f32[p1][1]);
            acc_f32[p1][2] = fmaf(row_sv1, b23.x, acc_f32[p1][2]);
            acc_f32[p1][3] = fmaf(row_sv1, b23.y, acc_f32[p1][3]);
          }
        }
        {
          const float2 a01 = f16x2_to_f32x2(do_f16[6][0]);
          const float2 a23 = f16x2_to_f32x2(do_f16[6][1]);
          acc_f32[6][0] = fmaf(row_sv0, a01.x, acc_f32[6][0]);
          acc_f32[6][1] = fmaf(row_sv0, a01.y, acc_f32[6][1]);
          acc_f32[6][2] = fmaf(row_sv1, a23.x, acc_f32[6][2]);
          acc_f32[6][3] = fmaf(row_sv1, a23.y, acc_f32[6][3]);
          const float2 b01 = f16x2_to_f32x2(do_f16[7][0]);
          const float2 b23 = f16x2_to_f32x2(do_f16[7][1]);
          acc_f32[7][0] = fmaf(row_sv0, b01.x, acc_f32[7][0]);
          acc_f32[7][1] = fmaf(row_sv0, b01.y, acc_f32[7][1]);
          acc_f32[7][2] = fmaf(row_sv1, b23.x, acc_f32[7][2]);
          acc_f32[7][3] = fmaf(row_sv1, b23.y, acc_f32[7][3]);
        }
      }

      // 5. Release stage `st` and immediately prefetch idx + 2 into `st` while warps advance to `st^1`.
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
  // Phase 3: Exact BF16 Diagonal Causal Block (kb == start_m) reusing 18 KiB SMEM
  // =========================================================================
  constexpr int kDiagStride = 72;  // 72 BF16 = 144 B (16B aligned, avoids bank conflict)
  __nv_bfloat16* s_K_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_bytes);
  __nv_bfloat16* s_V_bf16 = s_K_bf16 + 64 * kDiagStride;

  // Cooperatively load K_diag [64, 64] & V_diag [64, 64] BF16 across 128 threads.
  {
    const int row = tid_cta >> 1;          // 0..63
    const int half_c = (tid_cta & 1) << 5; // 0 or 32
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

  const int r0_local = (warp_id << 4) + group;
  const int r1_local = r0_local + 8;
  const int r0_abs = (start_m << 6) + r0_local;
  const int r1_abs = r0_abs + 8;
  const int64_t q_row0_off = (static_cast<int64_t>(b) * T + r0_abs) * H * 64 + h * 64;
  const int64_t q_row1_off = (static_cast<int64_t>(b) * T + r1_abs) * H * 64 + h * 64;

  float s_diag[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    s_diag[n][0] = 0.0f;
    s_diag[n][1] = 0.0f;
    s_diag[n][2] = 0.0f;
    s_diag[n][3] = 0.0f;
  }

#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k0 = ks << 4;
    uint32_t qa[4];
    qa[0] = *reinterpret_cast<const uint32_t*>(Q_bf16 + q_row0_off + k0 + (tid << 1));
    qa[1] = *reinterpret_cast<const uint32_t*>(Q_bf16 + q_row1_off + k0 + (tid << 1));
    qa[2] = *reinterpret_cast<const uint32_t*>(Q_bf16 + q_row0_off + k0 + 8 + (tid << 1));
    qa[3] = *reinterpret_cast<const uint32_t*>(Q_bf16 + q_row1_off + k0 + 8 + (tid << 1));
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const __nv_bfloat16* k_row = s_K_bf16 + ((n << 3) + group) * kDiagStride + k0;
      const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(k_row + (tid << 1));
      const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(k_row + 8 + (tid << 1));
      mma_m16n8k16_bf16_f32(s_diag[n], qa, kb0, kb1);
    }
  }

  // Exact Landmark causal mask (strict j < t for U-MoLT Encoder MoLA; inclusive j <= t for Decoder/MLA).
  const int eff_r0 = STRICT_CAUSAL ? (r0_local - 1) : ((r0_local == 63) ? 62 : r0_local);
  const int eff_r1 = STRICT_CAUSAL ? (r1_local - 1) : ((r1_local == 63) ? 62 : r1_local);
  float md0 = -INFINITY;
  float md1 = -INFINITY;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int c0 = (n << 3) + (tid << 1);
    const int c1 = c0 + 1;
    s_diag[n][0] = (eff_r0 >= c0) ? (s_diag[n][0] * scale_log2) : -INFINITY;
    s_diag[n][1] = (eff_r0 >= c1) ? (s_diag[n][1] * scale_log2) : -INFINITY;
    s_diag[n][2] = (eff_r1 >= c0) ? (s_diag[n][2] * scale_log2) : -INFINITY;
    s_diag[n][3] = (eff_r1 >= c1) ? (s_diag[n][3] * scale_log2) : -INFINITY;
    md0 = fmaxf(md0, fmaxf(s_diag[n][0], s_diag[n][1]));
    md1 = fmaxf(md1, fmaxf(s_diag[n][2], s_diag[n][3]));
  }
  md0 = fmaxf(md0, __shfl_xor_sync(0xffffffffu, md0, 1));
  md0 = fmaxf(md0, __shfl_xor_sync(0xffffffffu, md0, 2));
  md1 = fmaxf(md1, __shfl_xor_sync(0xffffffffu, md1, 1));
  md1 = fmaxf(md1, __shfl_xor_sync(0xffffffffu, md1, 2));

  const float m_curr0 = (total_blocks == 0) ? md0 : fmaxf(m_prev0, md0);
  const float m_curr1 = (total_blocks == 0) ? md1 : fmaxf(m_prev1, md1);
  const bool has_any0 = (!STRICT_CAUSAL) || (m_curr0 > -INFINITY);
  const bool has_any1 = (!STRICT_CAUSAL) || (m_curr1 > -INFINITY);
  const float m_safe0 = has_any0 ? m_curr0 : 0.0f;
  const float m_safe1 = has_any1 ? m_curr1 : 0.0f;
  const float alpha0 = (total_blocks == 0 || !has_any0) ? 0.0f : ex2_approx_ftz(m_prev0 - m_safe0);
  const float alpha1 = (total_blocks == 0 || !has_any1) ? 0.0f : ex2_approx_ftz(m_prev1 - m_safe1);

  float ld0 = 0.0f;
  float ld1 = 0.0f;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    s_diag[n][0] = has_any0 ? ex2_approx_ftz(s_diag[n][0] - m_safe0) : 0.0f;
    s_diag[n][1] = has_any0 ? ex2_approx_ftz(s_diag[n][1] - m_safe0) : 0.0f;
    s_diag[n][2] = has_any1 ? ex2_approx_ftz(s_diag[n][2] - m_safe1) : 0.0f;
    s_diag[n][3] = has_any1 ? ex2_approx_ftz(s_diag[n][3] - m_safe1) : 0.0f;
    ld0 += s_diag[n][0] + s_diag[n][1];
    ld1 += s_diag[n][2] + s_diag[n][3];
  }
  ld0 += __shfl_xor_sync(0xffffffffu, ld0, 1);
  ld0 += __shfl_xor_sync(0xffffffffu, ld0, 2);
  ld1 += __shfl_xor_sync(0xffffffffu, ld1, 1);
  ld1 += __shfl_xor_sync(0xffffffffu, ld1, 2);
  const float l_curr0 = ld0 + l_prev0 * alpha0;
  const float l_curr1 = ld1 + l_prev1 * alpha1;

#pragma unroll
  for (int n = 0; n < 8; ++n) {
    acc_f32[n][0] *= alpha0;
    acc_f32[n][1] *= alpha0;
    acc_f32[n][2] *= alpha1;
    acc_f32[n][3] *= alpha1;
  }

  // Exact BF16 P_diag @ V_diag (mma.m16n8k16 A-operand directly matches S_diag layout!).
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int n0 = ks * 2;
    const int n1 = n0 + 1;
    uint32_t pa[4];
    pa[0] = f32x2_to_bf16x2_u32(s_diag[n0][0], s_diag[n0][1]);
    pa[1] = f32x2_to_bf16x2_u32(s_diag[n0][2], s_diag[n0][3]);
    pa[2] = f32x2_to_bf16x2_u32(s_diag[n1][0], s_diag[n1][1]);
    pa[3] = f32x2_to_bf16x2_u32(s_diag[n1][2], s_diag[n1][3]);
    const int k0 = (ks << 4) + (tid << 1);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d = (n << 3) + group;
      const uint16_t v0 = __bfloat16_as_ushort(s_V_bf16[k0 * kDiagStride + d]);
      const uint16_t v1 = __bfloat16_as_ushort(s_V_bf16[(k0 + 1) * kDiagStride + d]);
      const uint16_t v2 = __bfloat16_as_ushort(s_V_bf16[(k0 + 8) * kDiagStride + d]);
      const uint16_t v3 = __bfloat16_as_ushort(s_V_bf16[(k0 + 9) * kDiagStride + d]);
      const uint32_t vb0 = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
      const uint32_t vb1 = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
      mma_m16n8k16_bf16_f32(acc_f32[n], pa, vb0, vb1);
    }
  }

  // Final normalization and BSHD BF16 Out + FP32 LSE_log2 writeback.
  const float inv_l0 = (STRICT_CAUSAL && l_curr0 <= 0.0f) ? 0.0f : (1.0f / l_curr0);
  const float inv_l1 = (STRICT_CAUSAL && l_curr1 <= 0.0f) ? 0.0f : (1.0f / l_curr1);
  if (tid == 0) {
    const int64_t bh_t = static_cast<int64_t>(bh) * T;
    LSE_out[bh_t + r0_abs] = (STRICT_CAUSAL && l_curr0 <= 0.0f) ? -INFINITY : (m_safe0 + log2f(l_curr0));
    LSE_out[bh_t + r1_abs] = (STRICT_CAUSAL && l_curr1 <= 0.0f) ? -INFINITY : (m_safe1 + log2f(l_curr1));
  }
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int c0 = (n << 3) + (tid << 1);
    *reinterpret_cast<uint32_t*>(Out + q_row0_off + c0) =
        f32x2_to_bf16x2_u32(acc_f32[n][0] * inv_l0, acc_f32[n][1] * inv_l0);
    *reinterpret_cast<uint32_t*>(Out + q_row1_off + c0) =
        f32x2_to_bf16x2_u32(acc_f32[n][2] * inv_l1, acc_f32[n][3] * inv_l1);
  }
#else
  (void)tma_k;
  (void)tma_vt;
  (void)tma_pk;
  (void)tma_pv;
  (void)Q_bf16;
  (void)KV_bf16;
  (void)A_bf16;
  (void)Q_fp8;
  (void)scale_q;
  (void)scale_k;
  (void)scale_v;
  (void)scale_pk;
  (void)scale_pv;
  (void)Routes;
  (void)Out;
  (void)LSE_out;
  (void)B;
  (void)T;
  (void)NP;
  (void)H;
  (void)R;
  (void)L_phys;
  (void)top_m;
  (void)scale;
  (void)a_vec_ok;
#endif
}

template <bool HAS_REMOTE, bool USE_F32_MMA, bool BSHD_KV = false, bool STRICT_CAUSAL = false>
cudaError_t launch_fwd_impl(
    const CUtensorMap& tma_k,
    const CUtensorMap& tma_vt,
    const CUtensorMap& tma_pk,
    const CUtensorMap& tma_pv,
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* KV_bf16,
    const __nv_bfloat16* A_bf16,
    const uint8_t* Q_fp8,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const float* scale_pk,
    const float* scale_pv,
    const int32_t* Routes,
    __nv_bfloat16* Out,
    float* LSE_out,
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
  // 18,432 B fits 4 resident CTAs/SM within 100 KiB SMEM on RTX 5090 (leaving 24 KiB L1).
  constexpr int kSmemBytes = 2 * 64 * 72 * 2;
  dim3 grid(static_cast<unsigned int>(T >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(128u, 1u, 1u);
  mla_landmark_fwd_fp8_sm120_kernel<HAS_REMOTE, USE_F32_MMA, BSHD_KV, STRICT_CAUSAL><<<grid, block, kSmemBytes, stream>>>(
      tma_k, tma_vt, tma_pk, tma_pv,
      Q_bf16, KV_bf16, A_bf16,
      Q_fp8, scale_q, scale_k, scale_v, scale_pk, scale_pv,
      Routes, Out, LSE_out,
      B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_landmark_fwd_fp8_sm120(
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* KV_bf16,
    const __nv_bfloat16* A_bf16,
    const uint8_t* Q_fp8,
    const uint8_t* K_fp8,
    const uint8_t* V_T_fp8,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const uint8_t* PK_fp8,
    const uint8_t* PV_T_fp8,
    const float* scale_pk,
    const float* scale_pv,
    const int32_t* Routes,
    __nv_bfloat16* Out,
    float* LSE_out,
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
  CUtensorMap tma_k{};
  CUtensorMap tma_vt{};
  CUtensorMap tma_pk{};
  CUtensorMap tma_pv{};

  cudaError_t err = encode_fp8_tma_64x64(&tma_k, K_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_vt, V_T_fp8, local_rows);
  if (err != cudaSuccess) return err;

  if (has_remote) {
    if (NP <= 0 || (NP & 63) != 0 || top_m <= 0 || PK_fp8 == nullptr || PV_T_fp8 == nullptr ||
        scale_pk == nullptr || scale_pv == nullptr || Routes == nullptr) {
      return cudaErrorInvalidValue;
    }
    const int64_t remote_rows = static_cast<int64_t>(B) * H * NP;
    err = encode_fp8_tma_64x64(&tma_pk, PK_fp8, remote_rows);
    if (err != cudaSuccess) return err;
    err = encode_fp8_tma_64x64(&tma_pv, PV_T_fp8, remote_rows);
    if (err != cudaSuccess) return err;
  }

  const bool a_vec_ok =
      (((2 * R) & 7) == 0) && ((L_phys & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(A_bf16) & 15u) == 0u);

  if (has_remote) {
    if (use_f32_mma) {
      return launch_fwd_impl<true, true>(
          tma_k, tma_vt, tma_pk, tma_pv,
          Q_bf16, KV_bf16, A_bf16, Q_fp8, scale_q, scale_k, scale_v, scale_pk, scale_pv,
          Routes, Out, LSE_out, B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok, stream);
    }
    return launch_fwd_impl<true, false>(
        tma_k, tma_vt, tma_pk, tma_pv,
        Q_bf16, KV_bf16, A_bf16, Q_fp8, scale_q, scale_k, scale_v, scale_pk, scale_pv,
        Routes, Out, LSE_out, B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok, stream);
  }
  if (use_f32_mma) {
    return launch_fwd_impl<false, true>(
        tma_k, tma_vt, tma_pk, tma_pv,
        Q_bf16, KV_bf16, A_bf16, Q_fp8, scale_q, scale_k, scale_v, scale_pk, scale_pv,
        Routes, Out, LSE_out, B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok, stream);
  }
  return launch_fwd_impl<false, false>(
      tma_k, tma_vt, tma_pk, tma_pv,
      Q_bf16, KV_bf16, A_bf16, Q_fp8, scale_q, scale_k, scale_v, scale_pk, scale_pv,
      Routes, Out, LSE_out, B, T, NP, H, R, L_phys, top_m, scale, a_vec_ok, stream);
}

cudaError_t launch_mola_landmark_fwd_fp8_sm120(
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* K_bf16,
    const __nv_bfloat16* V_bf16,
    const uint8_t* Q_fp8,
    const uint8_t* K_fp8,
    const uint8_t* V_T_fp8,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const uint8_t* PK_fp8,
    const uint8_t* PV_T_fp8,
    const float* scale_pk,
    const float* scale_pv,
    const int32_t* Routes,
    __nv_bfloat16* Out,
    float* LSE_out,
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
  CUtensorMap tma_k{}, tma_vt{}, tma_pk{}, tma_pv{};

  cudaError_t err = encode_fp8_tma_64x64(&tma_k, K_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_vt, V_T_fp8, local_rows);
  if (err != cudaSuccess) return err;

  if (has_remote) {
    if (NP <= 0 || (NP & 63) != 0 || top_m <= 0 || PK_fp8 == nullptr || PV_T_fp8 == nullptr ||
        scale_pk == nullptr || scale_pv == nullptr || Routes == nullptr) {
      return cudaErrorInvalidValue;
    }
    const int64_t remote_rows = static_cast<int64_t>(B) * H * NP;
    err = encode_fp8_tma_64x64(&tma_pk, PK_fp8, remote_rows);
    if (err != cudaSuccess) return err;
    err = encode_fp8_tma_64x64(&tma_pv, PV_T_fp8, remote_rows);
    if (err != cudaSuccess) return err;
  }

  auto dispatch = [&](auto has_rem_c, auto f32_c, auto strict_c) {
    return launch_fwd_impl<has_rem_c.value, f32_c.value, true, strict_c.value>(
        tma_k, tma_vt, tma_pk, tma_pv,
        Q_bf16, K_bf16, V_bf16, Q_fp8, scale_q, scale_k, scale_v, scale_pk, scale_pv,
        Routes, Out, LSE_out, B, T, NP, H, 0, 0, top_m, scale, true, stream);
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
