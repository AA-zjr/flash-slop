#include "mla_landmark_sm120.h"

#include <cmath>

namespace mla_landmark_sm120 {

namespace {

__device__ __forceinline__ float warp_reduce_max_dkdv(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  return v;
}

__device__ __forceinline__ uint32_t load_bf16x2_safe(const __nv_bfloat16* ptr, bool aligned) {
  if (aligned) {
    return *reinterpret_cast<const uint32_t*>(ptr);
  }
  const uint16_t lo = __bfloat16_as_ushort(ptr[0]);
  const uint16_t hi = __bfloat16_as_ushort(ptr[1]);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Single-pass sm_120a TMA FP8 Landmark Attention Backward dK/dV (BM_K=64, BN_Q=64, D=64, 4 warps, 3 CTAs/SM):
// - Keeps K_fp8 (4 KiB) + V_fp8 (4 KiB) resident in SMEM across all later query blocks qb > kb.
// - Disjoint-phase double-buffered TMA: BufA=(Q, DO) overlaps Step 2 (dV/dK on BufB=(Q_T, DO_T))
//   and vice versa -> only 29.3 KiB SMEM -> guaranteed 3 CTAs/SM (12 warps/SM) on RTX 5090!
// - Reuses a single 4 KiB 64B-swizzled sTmp buffer for P^T (dV) then dS^T (dK) using 8-reg ds_q buffer.
// - Exact FP32 4-warp s_dk_lm[4][64] accumulator for Landmark col-63 gradient dK[63, :] (zero quantization!).
// - Transpose-free exact BF16 Phase 3 diagonal causal block (qb == kb) reusing 18.9 KiB SMEM.
// - Direct BSHD writeback into DKV [B, T, H, 112] + DKR_partial [B, H, T, 16] (zero atomics!).
template <bool USE_F32_MMA, bool BSHD_KV = false, bool STRICT_CAUSAL = false>
__global__ __launch_bounds__(128, 3)
void mla_landmark_bwd_dkdv_fp8_sm120_kernel(
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_qt,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_do,
    const __grid_constant__ CUtensorMap tma_dot,
    const __nv_bfloat16* __restrict__ Q_bf16,
    const __nv_bfloat16* __restrict__ KV_bf16,
    const __nv_bfloat16* __restrict__ A_bf16,
    const __nv_bfloat16* __restrict__ DO_bhtd,
    const float* __restrict__ scale_q,
    const float* __restrict__ scale_k,
    const float* __restrict__ scale_v,
    const float* __restrict__ scale_do,
    const float* __restrict__ LSE_in,
    const float* __restrict__ Delta_bf16,
    const float* __restrict__ Delta_fp8,
    __nv_bfloat16* __restrict__ DKV_out,
    __nv_bfloat16* __restrict__ DKR_partial_out,
    int B,
    int T,
    int H,
    int R,
    int L_phys,
    float scale,
    bool a_vec_ok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kTileBytes = 64 * 64;   // 4096 B
  constexpr int kPairBytes = 2 * kTileBytes;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kInv448 = 1.0f / 448.0f;

  // Dynamic SMEM layout (31,032 B <= 31,232 B -> 3 CTAs/SM <= 100 KiB on RTX 5090):
  //   0..4095:     sK      (4096 B)
  //   4096..8191:  sV      (4096 B)
  //   8192..12287: sQ      (4096 B, BufA)
  //   12288..16383:sDO     (4096 B, BufA)
  //   16384..20479:sQt     (4096 B, BufB)
  //   20480..24575:sDOt    (4096 B, BufB)
  //   24576..28671:sTmp    (4096 B, reused P^T -> dS^T)
  //   28672..29695:s_dk_lm (1024 B = 4 warps * 64 float32 exact FP32 Landmark dK[63, :])
  //   29696..29951:s_ds_lm (256 B  = 64 float32)
  //   29952..30975:s_meta  (1024 B = 4 * 64 float32 per-warp staged sq, sdo, lse, del -> 0 spills!)
  //   30976..30991:s_p_amax  (16 B = 4 float32)
  //   30992..31007:s_ds_amax (16 B = 4 float32)
  //   31008..31031:smem_mbar (24 B = 3 uint64)
  extern __shared__ __align__(128) uint8_t smem_bytes[];
  uint8_t* sK = smem_bytes + 0 * kTileBytes;
  uint8_t* sV = smem_bytes + 1 * kTileBytes;
  uint8_t* sQ = smem_bytes + 2 * kTileBytes;
  uint8_t* sDO = smem_bytes + 3 * kTileBytes;
  uint8_t* sQt = smem_bytes + 4 * kTileBytes;
  uint8_t* sDOt = smem_bytes + 5 * kTileBytes;
  uint8_t* sTmp = smem_bytes + 6 * kTileBytes;
  float* s_dk_lm = reinterpret_cast<float*>(smem_bytes + 7 * kTileBytes);
  float* s_ds_lm = s_dk_lm + 256;
  float* s_meta_sq = s_ds_lm + 64;
  float* s_meta_sdo = s_meta_sq + 64;
  float* s_meta_lse = s_meta_sdo + 64;
  float* s_meta_del = s_meta_lse + 64;
  float* s_p_amax = s_meta_del + 64;
  float* s_ds_amax = s_p_amax + 4;
  uint64_t* smem_mbar = reinterpret_cast<uint64_t*>(s_ds_amax + 4);

  // LPT order (kb=0 has the most query blocks!) + 4-head L2 swizzle (exact match to Triton dkdv).
  const int num_kb = T >> 6;
  const int num_bh = B * H;
  const int group_h = num_bh < 4 ? num_bh : 4;
  const int launch_idx = static_cast<int>(blockIdx.y) * num_kb + static_cast<int>(blockIdx.x);
  const int group_size = num_kb * group_h;
  const int group_id = launch_idx / group_size;
  const int rem = launch_idx - group_id * group_size;
  const int first_bh = group_id * group_h;
  const int cur_group_h = (num_bh - first_bh) < group_h ? (num_bh - first_bh) : group_h;
  const int bh = first_bh + (rem % cur_group_h);
  const int kb = rem / cur_group_h;
  const int b = bh / H;
  const int h = bh - b * H;

  const int tid_cta = static_cast<int>(threadIdx.x);
  const int warp_id = tid_cta >> 5;
  const int lane_id = tid_cta & 31;
  const int group = lane_id >> 2;
  const int tid = lane_id & 3;

  // ldmatrix.x4 lane coords for A-operand ([M=16, K=32]) and B-operand ([N=16, K=32]) in SWIZZLE_64B.
  const int a_lane_r = (((lane_id >> 3) & 1) << 3) + (lane_id & 7);
  const int a_lane_c = lane_id >> 4;
  const int b_lane_nt = lane_id >> 4;
  const int b_lane_c = (lane_id >> 3) & 1;
  const int b_lane_r = (b_lane_nt << 3) + (lane_id & 7);

  const float scale_log2 = scale * kLog2E;
  const int num_hist = (num_kb - 1) - kb;
  const float* del_hist_ptr = (Delta_fp8 != nullptr) ? Delta_fp8 : Delta_bf16;

  // Persistent FP32 accumulators (each warp owns 16 key/value rows: k0_local, k1_local).
  float dk_f32[8][4];
  float dv_f32[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    dk_f32[n][0] = 0.0f;
    dk_f32[n][1] = 0.0f;
    dk_f32[n][2] = 0.0f;
    dk_f32[n][3] = 0.0f;
    dv_f32[n][0] = 0.0f;
    dv_f32[n][1] = 0.0f;
    dv_f32[n][2] = 0.0f;
    dv_f32[n][3] = 0.0f;
  }

  // =========================================================================
  // Phase 1+2: Strictly Later Query Blocks (qb = kb + 1 .. num_kb - 1) in FP8
  // =========================================================================
  if (num_hist > 0) {
    const int64_t k_blk_idx = static_cast<int64_t>(bh) * num_kb + kb;
    const float2 sk2 = reinterpret_cast<const float2*>(scale_k)[k_blk_idx];
    const float sk_norm = sk2.x;
    const float sk_lm = sk2.y;
    const float sv_blk = scale_v[k_blk_idx];
    const float sk_norm_log2 = sk_norm * scale_log2;
    const float sk_lm_log2 = sk_lm * scale_log2;

    // Zero 4-warp exact FP32 Landmark accumulator in SMEM (keeps live regs <= 168 -> 0 spills!).
    s_dk_lm[(warp_id << 6) + (lane_id << 1)] = 0.0f;
    s_dk_lm[(warp_id << 6) + (lane_id << 1) + 1] = 0.0f;

    if (tid_cta == 0) {
      mbar_init(smem_u32addr(smem_mbar + 0), 1);  // mbar_kv
      mbar_init(smem_u32addr(smem_mbar + 1), 1);  // mbar_A (Q, DO)
      mbar_init(smem_u32addr(smem_mbar + 2), 1);  // mbar_B (Q_T, DO_T)
      mbar_fence_init();
    }
    __syncthreads();

    auto issue_bufA = [&](int qb_t) {
      const uint32_t bar = smem_u32addr(smem_mbar + 1);
      const int coord_y = (bh * num_kb + qb_t) << 6;
      mbar_arrive_expect_tx(bar, static_cast<uint32_t>(kPairBytes));
      tma_load_2d(smem_u32addr(sQ), &tma_q, 0, coord_y, bar);
      tma_load_2d(smem_u32addr(sDO), &tma_do, 0, coord_y, bar);
    };
    auto issue_bufB = [&](int qb_t) {
      const uint32_t bar = smem_u32addr(smem_mbar + 2);
      const int coord_y = (bh * num_kb + qb_t) << 6;
      mbar_arrive_expect_tx(bar, static_cast<uint32_t>(kPairBytes));
      tma_load_2d(smem_u32addr(sQt), &tma_qt, 0, coord_y, bar);
      tma_load_2d(smem_u32addr(sDOt), &tma_dot, 0, coord_y, bar);
    };

    if (tid_cta == 0) {
      // Load resident K & V once + prefetch first query block into BufA & BufB.
      const uint32_t bar_kv = smem_u32addr(smem_mbar + 0);
      const int k_coord_y = (bh * num_kb + kb) << 6;
      mbar_arrive_expect_tx(bar_kv, static_cast<uint32_t>(kPairBytes));
      tma_load_2d(smem_u32addr(sK), &tma_k, 0, k_coord_y, bar_kv);
      tma_load_2d(smem_u32addr(sV), &tma_v, 0, k_coord_y, bar_kv);
      issue_bufA(kb + 1);
      issue_bufB(kb + 1);
    }
    mbar_wait_parity(smem_u32addr(smem_mbar + 0), 0);

    const int q0_local = (warp_id << 4) + group;
    const int q1_local = q0_local + 8;
    const int q0_chunk = q0_local >> 4;
    const int q0_in = q0_local & 15;
    const int q1_chunk = q1_local >> 4;
    const int q1_in = q1_local & 15;
    const int lm_lane = (group << 2) | 3;

    for (int h_idx = 0; h_idx < num_hist; ++h_idx) {
      const int qb = kb + 1 + h_idx;
      const int phase = h_idx & 1;

      // 1. Coalesced per-warp staging of query metadata [16] into SMEM (overlaps TMA wait, 0 extra __syncthreads()!).
      {
        const int q_w = (warp_id << 4) + (lane_id & 15);
        const int64_t g_q = static_cast<int64_t>(bh) * T + ((qb << 6) + q_w);
        if (lane_id < 16) {
          s_meta_sq[q_w] = scale_q[g_q];
          s_meta_lse[q_w] = LSE_in[g_q];
        } else {
          s_meta_sdo[q_w] = scale_do[g_q];
          s_meta_del[q_w] = del_hist_ptr[g_q];
        }
        __syncwarp();
      }
      // Wait for BufA (sQ, sDO) of query block `qb`.
      mbar_wait_parity(smem_u32addr(smem_mbar + 1), phase);

      uint32_t p_f16[8][2];  // Compact FP16 storage for p_u in [0,1] (saves 16 regs -> 0 spills!)
      float lm_r0, lm_r1;
      float sum0 = 0.0f;
      float sum1 = 0.0f;

      // 2. S = sQ @ sK^T -> p_f16[8][2], lm_r0/1, sum0/1, gate0/1
      if constexpr (USE_F32_MMA) {
        uint32_t a_cur[4];
        uint32_t b_cur[4];
        float s_f32[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          s_f32[n][0] = 0.0f;
          s_f32[n][1] = 0.0f;
          s_f32[n][2] = 0.0f;
          s_f32[n][3] = 0.0f;
        }
        ldmatrix_x4(a_cur, smem_u32addr(sQ + swz_fp8_64b((warp_id << 4) + a_lane_r, a_lane_c)));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          ldmatrix_x4(b_cur, smem_u32addr(sK + swz_fp8_64b((np << 4) + b_lane_r, b_lane_c)));
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 0], a_cur, b_cur[0], b_cur[1]);
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 1], a_cur, b_cur[2], b_cur[3]);
        }
        ldmatrix_x4(a_cur, smem_u32addr(sQ + swz_fp8_64b((warp_id << 4) + a_lane_r, 2 | a_lane_c)));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          ldmatrix_x4(b_cur, smem_u32addr(sK + swz_fp8_64b((np << 4) + b_lane_r, 2 | b_lane_c)));
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 0], a_cur, b_cur[0], b_cur[1]);
          mma_m16n8k32_e4m3_f32(s_f32[np * 2 + 1], a_cur, b_cur[2], b_cur[3]);
        }
        const float sq0_s = s_meta_sq[q0_local];
        const float sq1_s = s_meta_sq[q1_local];
        const float s_scale0 = sq0_s * sk_norm_log2;
        const float s_scale1 = sq1_s * sk_norm_log2;
        lm_r0 = __shfl_sync(0xffffffffu, s_f32[7][1], lm_lane) * (sq0_s * sk_lm_log2);
        lm_r1 = __shfl_sync(0xffffffffu, s_f32[7][3], lm_lane) * (sq1_s * sk_lm_log2);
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
          const float p0 = ex2_approx_ftz(fmaf(s_f32[n][0], s_scale0, neg_nm0));
          const float p1 = (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(s_f32[n][1], s_scale0, neg_nm0));
          const float p2 = ex2_approx_ftz(fmaf(s_f32[n][2], s_scale1, neg_nm1));
          const float p3 = (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(s_f32[n][3], s_scale1, neg_nm1));
          sum0 += p0 + p1;
          sum1 += p2 + p3;
          p_f16[n][0] = f32x2_to_f16x2_u32(p0, p1);
          p_f16[n][1] = f32x2_to_f16x2_u32(p2, p3);
        }
      } else {
        uint32_t a_frag[2][4];
        uint32_t b_frag[2][4];
        ldmatrix_x4(a_frag[0], smem_u32addr(sQ + swz_fp8_64b((warp_id << 4) + a_lane_r, a_lane_c)));
        ldmatrix_x4(a_frag[1], smem_u32addr(sQ + swz_fp8_64b((warp_id << 4) + a_lane_r, 2 | a_lane_c)));
        ldmatrix_x4(b_frag[0], smem_u32addr(sK + swz_fp8_64b(b_lane_r, b_lane_c)));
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
              s_f16[np * 2 + 0][0], s_f16[np * 2 + 0][1], a_frag[0], b_frag[cur][0], b_frag[cur][1], 0u, 0u);
          mma_m16n8k32_e4m3_f16(
              s_f16[np * 2 + 1][0], s_f16[np * 2 + 1][1], a_frag[0], b_frag[cur][2], b_frag[cur][3], 0u, 0u);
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
              s_f16[np * 2 + 0][0], s_f16[np * 2 + 0][1], a_frag[1], b_frag[cur][0], b_frag[cur][1],
              s_f16[np * 2 + 0][0], s_f16[np * 2 + 0][1]);
          mma_m16n8k32_e4m3_f16(
              s_f16[np * 2 + 1][0], s_f16[np * 2 + 1][1], a_frag[1], b_frag[cur][2], b_frag[cur][3],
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
        const float sq0_s = s_meta_sq[q0_local];
        const float sq1_s = s_meta_sq[q1_local];
        const float s_scale0 = sq0_s * sk_norm_log2;
        const float s_scale1 = sq1_s * sk_norm_log2;
        const float2 lm_f01 = f16x2_to_f32x2(s_f16[7][0]);
        const float2 lm_f23 = f16x2_to_f32x2(s_f16[7][1]);
        lm_r0 = __shfl_sync(0xffffffffu, lm_f01.y, lm_lane) * (sq0_s * sk_lm_log2);
        lm_r1 = __shfl_sync(0xffffffffu, lm_f23.y, lm_lane) * (sq1_s * sk_lm_log2);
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
          const float p0 = ex2_approx_ftz(fmaf(f01.x, s_scale0, neg_nm0));
          const float p1 = (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(f01.y, s_scale0, neg_nm0));
          const float p2 = ex2_approx_ftz(fmaf(f23.x, s_scale1, neg_nm1));
          const float p3 = (n == 7 && tid == 3) ? 0.0f : ex2_approx_ftz(fmaf(f23.y, s_scale1, neg_nm1));
          sum0 += p0 + p1;
          sum1 += p2 + p3;
          p_f16[n][0] = f32x2_to_f16x2_u32(p0, p1);
          p_f16[n][1] = f32x2_to_f16x2_u32(p2, p3);
        }
      }
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      const float inv_sum0 = rcp_approx_ftz(sum0);
      const float inv_sum1 = rcp_approx_ftz(sum1);
      const float gate0 = ex2_approx_ftz(lm_r0 - s_meta_lse[q0_local]);
      const float gate1 = ex2_approx_ftz(lm_r1 - s_meta_lse[q1_local]);

      // 3. dP = sDO @ sV^T -> compact avg_raw, s_ds_lm, tile amaxes, sTmp (P^T), and 8-reg ds_q!
      float tile_p_scale = 0.0f;
      float tile_ds_scale = 0.0f;
      uint32_t ds_q0[4];
      uint32_t ds_q1[4];

      if constexpr (USE_F32_MMA) {
        uint32_t a_cur[4];
        uint32_t b_cur[4];
        float dp_f32[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          dp_f32[n][0] = 0.0f;
          dp_f32[n][1] = 0.0f;
          dp_f32[n][2] = 0.0f;
          dp_f32[n][3] = 0.0f;
        }
        ldmatrix_x4(a_cur, smem_u32addr(sDO + swz_fp8_64b((warp_id << 4) + a_lane_r, a_lane_c)));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          ldmatrix_x4(b_cur, smem_u32addr(sV + swz_fp8_64b((np << 4) + b_lane_r, b_lane_c)));
          mma_m16n8k32_e4m3_f32(dp_f32[np * 2 + 0], a_cur, b_cur[0], b_cur[1]);
          mma_m16n8k32_e4m3_f32(dp_f32[np * 2 + 1], a_cur, b_cur[2], b_cur[3]);
        }
        ldmatrix_x4(a_cur, smem_u32addr(sDO + swz_fp8_64b((warp_id << 4) + a_lane_r, 2 | a_lane_c)));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          ldmatrix_x4(b_cur, smem_u32addr(sV + swz_fp8_64b((np << 4) + b_lane_r, 2 | b_lane_c)));
          mma_m16n8k32_e4m3_f32(dp_f32[np * 2 + 0], a_cur, b_cur[0], b_cur[1]);
          mma_m16n8k32_e4m3_f32(dp_f32[np * 2 + 1], a_cur, b_cur[2], b_cur[3]);
        }
        float avg_raw0 = 0.0f;
        float avg_raw1 = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 pu01 = f16x2_to_f32x2(p_f16[n][0]);
          const float2 pu23 = f16x2_to_f32x2(p_f16[n][1]);
          avg_raw0 = fmaf(pu01.x, dp_f32[n][0], avg_raw0);
          avg_raw0 = fmaf(pu01.y, dp_f32[n][1], avg_raw0);
          avg_raw1 = fmaf(pu23.x, dp_f32[n][2], avg_raw1);
          avg_raw1 = fmaf(pu23.y, dp_f32[n][3], avg_raw1);
        }
        avg_raw0 += __shfl_xor_sync(0xffffffffu, avg_raw0, 1);
        avg_raw0 += __shfl_xor_sync(0xffffffffu, avg_raw0, 2);
        avg_raw1 += __shfl_xor_sync(0xffffffffu, avg_raw1, 1);
        avg_raw1 += __shfl_xor_sync(0xffffffffu, avg_raw1, 2);
        avg_raw0 *= inv_sum0;
        avg_raw1 *= inv_sum1;
        const float sq0_d = s_meta_sq[q0_local];
        const float sq1_d = s_meta_sq[q1_local];
        const float sdo0 = s_meta_sdo[q0_local];
        const float sdo1 = s_meta_sdo[q1_local];
        const float dp_scale0 = sdo0 * sv_blk;
        const float dp_scale1 = sdo1 * sv_blk;
        if (tid == 0) {
          s_ds_lm[q0_local] = gate0 * (avg_raw0 * dp_scale0 - s_meta_del[q0_local]) * sq0_d;
          s_ds_lm[q1_local] = gate1 * (avg_raw1 * dp_scale1 - s_meta_del[q1_local]) * sq1_d;
        }
        const float g_inv0 = gate0 * inv_sum0;
        const float g_inv1 = gate1 * inv_sum1;
        const float p_mult0 = g_inv0 * sdo0;
        const float p_mult1 = g_inv1 * sdo1;
        const float ds_mult0 = g_inv0 * dp_scale0 * sq0_d;
        const float ds_mult1 = g_inv1 * dp_scale1 * sq1_d;
        // Exact max_j(p_u) == 1.0f for every row -> max(P_sdo) == max(p_mult0, p_mult1) with ZERO loop!
        float local_ds_amax = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 pu01 = f16x2_to_f32x2(p_f16[n][0]);
          const float2 pu23 = f16x2_to_f32x2(p_f16[n][1]);
          const float ds0 = pu01.x * (dp_f32[n][0] - avg_raw0) * ds_mult0;
          const float ds1 = pu01.y * (dp_f32[n][1] - avg_raw0) * ds_mult0;
          const float ds2 = pu23.x * (dp_f32[n][2] - avg_raw1) * ds_mult1;
          const float ds3 = pu23.y * (dp_f32[n][3] - avg_raw1) * ds_mult1;
          dp_f32[n][0] = ds0;
          dp_f32[n][1] = ds1;
          dp_f32[n][2] = ds2;
          dp_f32[n][3] = ds3;
          local_ds_amax = fmaxf(
              local_ds_amax,
              fmaxf(fmaxf(fabsf(ds0), fabsf(ds1)), fmaxf(fabsf(ds2), fabsf(ds3))));
        }
        const float wp_amax = warp_reduce_max_dkdv(fmaxf(p_mult0, p_mult1));
        const float wds_amax = warp_reduce_max_dkdv(local_ds_amax);
        if (lane_id == 0) {
          s_p_amax[warp_id] = wp_amax;
          s_ds_amax[warp_id] = wds_amax;
        }
        __syncthreads();
        const float tile_p_amax = fmaxf(
            fmaxf(fmaxf(s_p_amax[0], s_p_amax[1]), fmaxf(s_p_amax[2], s_p_amax[3])), 1.0e-12f);
        const float tile_ds_amax = fmaxf(
            fmaxf(fmaxf(s_ds_amax[0], s_ds_amax[1]), fmaxf(s_ds_amax[2], s_ds_amax[3])), 1.0e-12f);
        tile_p_scale = tile_p_amax * kInv448;
        tile_ds_scale = tile_ds_amax * kInv448;
        const float inv_p0 = p_mult0 * (448.0f * rcp_approx_ftz(tile_p_amax));
        const float inv_p1 = p_mult1 * (448.0f * rcp_approx_ftz(tile_p_amax));
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int k0 = (n << 3) + (tid << 1);
          const int k1 = k0 + 1;
          const float2 pu01 = f16x2_to_f32x2(p_f16[n][0]);
          const float2 pu23 = f16x2_to_f32x2(p_f16[n][1]);
          const uint16_t pq0 = f32x2_to_e4m3x2_u16(pu01.x * inv_p0, pu01.y * inv_p0);
          const uint16_t pq1 = f32x2_to_e4m3x2_u16(pu23.x * inv_p1, pu23.y * inv_p1);
          sTmp[swz_fp8_64b(k0, q0_chunk) + q0_in] = static_cast<uint8_t>(pq0 & 0xffu);
          sTmp[swz_fp8_64b(k1, q0_chunk) + q0_in] = static_cast<uint8_t>(pq0 >> 8);
          sTmp[swz_fp8_64b(k0, q1_chunk) + q1_in] = static_cast<uint8_t>(pq1 & 0xffu);
          sTmp[swz_fp8_64b(k1, q1_chunk) + q1_in] = static_cast<uint8_t>(pq1 >> 8);
        }
        // p_f16[8][2], inv_p0, inv_p1 are now dead (-18 regs) before quantizing dp_f32 -> ds_q0/ds_q1!
        const float inv_tile_ds = 448.0f * rcp_approx_ftz(tile_ds_amax);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int n0 = p * 2;
          const int n1 = n0 + 1;
          const uint16_t dsq0_a = f32x2_to_e4m3x2_u16(dp_f32[n0][0] * inv_tile_ds, dp_f32[n0][1] * inv_tile_ds);
          const uint16_t dsq0_b = f32x2_to_e4m3x2_u16(dp_f32[n1][0] * inv_tile_ds, dp_f32[n1][1] * inv_tile_ds);
          const uint16_t dsq1_a = f32x2_to_e4m3x2_u16(dp_f32[n0][2] * inv_tile_ds, dp_f32[n0][3] * inv_tile_ds);
          const uint16_t dsq1_b = f32x2_to_e4m3x2_u16(dp_f32[n1][2] * inv_tile_ds, dp_f32[n1][3] * inv_tile_ds);
          ds_q0[p] = static_cast<uint32_t>(dsq0_a) | (static_cast<uint32_t>(dsq0_b) << 16);
          ds_q1[p] = static_cast<uint32_t>(dsq1_a) | (static_cast<uint32_t>(dsq1_b) << 16);
        }
      } else {
        uint32_t a_frag[2][4];
        uint32_t b_frag[2][4];
        ldmatrix_x4(a_frag[0], smem_u32addr(sDO + swz_fp8_64b((warp_id << 4) + a_lane_r, a_lane_c)));
        ldmatrix_x4(a_frag[1], smem_u32addr(sDO + swz_fp8_64b((warp_id << 4) + a_lane_r, 2 | a_lane_c)));
        ldmatrix_x4(b_frag[0], smem_u32addr(sV + swz_fp8_64b(b_lane_r, b_lane_c)));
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
              dp_f16[np * 2 + 0][0], dp_f16[np * 2 + 0][1], a_frag[0], b_frag[cur][0], b_frag[cur][1], 0u, 0u);
          mma_m16n8k32_e4m3_f16(
              dp_f16[np * 2 + 1][0], dp_f16[np * 2 + 1][1], a_frag[0], b_frag[cur][2], b_frag[cur][3], 0u, 0u);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int cur = np & 1;
          const int nxt = cur ^ 1;
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[nxt], smem_u32addr(sV + swz_fp8_64b(((np + 1) << 4) + b_lane_r, 2 | b_lane_c)));
          }
          mma_m16n8k32_e4m3_f16(
              dp_f16[np * 2 + 0][0], dp_f16[np * 2 + 0][1], a_frag[1], b_frag[cur][0], b_frag[cur][1],
              dp_f16[np * 2 + 0][0], dp_f16[np * 2 + 0][1]);
          mma_m16n8k32_e4m3_f16(
              dp_f16[np * 2 + 1][0], dp_f16[np * 2 + 1][1], a_frag[1], b_frag[cur][2], b_frag[cur][3],
              dp_f16[np * 2 + 1][0], dp_f16[np * 2 + 1][1]);
        }
        float avg_raw0 = 0.0f;
        float avg_raw1 = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 pu01 = f16x2_to_f32x2(p_f16[n][0]);
          const float2 pu23 = f16x2_to_f32x2(p_f16[n][1]);
          const float2 d01 = f16x2_to_f32x2(dp_f16[n][0]);
          const float2 d23 = f16x2_to_f32x2(dp_f16[n][1]);
          avg_raw0 = fmaf(pu01.x, d01.x, avg_raw0);
          avg_raw0 = fmaf(pu01.y, d01.y, avg_raw0);
          avg_raw1 = fmaf(pu23.x, d23.x, avg_raw1);
          avg_raw1 = fmaf(pu23.y, d23.y, avg_raw1);
        }
        avg_raw0 += __shfl_xor_sync(0xffffffffu, avg_raw0, 1);
        avg_raw0 += __shfl_xor_sync(0xffffffffu, avg_raw0, 2);
        avg_raw1 += __shfl_xor_sync(0xffffffffu, avg_raw1, 1);
        avg_raw1 += __shfl_xor_sync(0xffffffffu, avg_raw1, 2);
        avg_raw0 *= inv_sum0;
        avg_raw1 *= inv_sum1;
        const float sq0_d = s_meta_sq[q0_local];
        const float sq1_d = s_meta_sq[q1_local];
        const float sdo0 = s_meta_sdo[q0_local];
        const float sdo1 = s_meta_sdo[q1_local];
        const float dp_scale0 = sdo0 * sv_blk;
        const float dp_scale1 = sdo1 * sv_blk;
        if (tid == 0) {
          s_ds_lm[q0_local] = gate0 * (avg_raw0 * dp_scale0 - s_meta_del[q0_local]) * sq0_d;
          s_ds_lm[q1_local] = gate1 * (avg_raw1 * dp_scale1 - s_meta_del[q1_local]) * sq1_d;
        }
        const float g_inv0 = gate0 * inv_sum0;
        const float g_inv1 = gate1 * inv_sum1;
        const float p_mult0 = g_inv0 * sdo0;
        const float p_mult1 = g_inv1 * sdo1;
        const float ds_mult0 = g_inv0 * dp_scale0 * sq0_d;
        const float ds_mult1 = g_inv1 * dp_scale1 * sq1_d;
        // Exact max_j(p_u) == 1.0f -> max(P_sdo) == max(p_mult0, p_mult1) with ZERO loop!
        float local_ds_amax = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 pu01 = f16x2_to_f32x2(p_f16[n][0]);
          const float2 pu23 = f16x2_to_f32x2(p_f16[n][1]);
          const float2 d01 = f16x2_to_f32x2(dp_f16[n][0]);
          const float2 d23 = f16x2_to_f32x2(dp_f16[n][1]);
          const float ds0 = fabsf(pu01.x * (d01.x - avg_raw0) * ds_mult0);
          const float ds1 = fabsf(pu01.y * (d01.y - avg_raw0) * ds_mult0);
          const float ds2 = fabsf(pu23.x * (d23.x - avg_raw1) * ds_mult1);
          const float ds3 = fabsf(pu23.y * (d23.y - avg_raw1) * ds_mult1);
          local_ds_amax = fmaxf(local_ds_amax, fmaxf(fmaxf(ds0, ds1), fmaxf(ds2, ds3)));
        }
        const float wp_amax = warp_reduce_max_dkdv(fmaxf(p_mult0, p_mult1));
        const float wds_amax = warp_reduce_max_dkdv(local_ds_amax);
        if (lane_id == 0) {
          s_p_amax[warp_id] = wp_amax;
          s_ds_amax[warp_id] = wds_amax;
        }
        __syncthreads();
        const float tile_p_amax = fmaxf(
            fmaxf(fmaxf(s_p_amax[0], s_p_amax[1]), fmaxf(s_p_amax[2], s_p_amax[3])), 1.0e-12f);
        const float tile_ds_amax = fmaxf(
            fmaxf(fmaxf(s_ds_amax[0], s_ds_amax[1]), fmaxf(s_ds_amax[2], s_ds_amax[3])), 1.0e-12f);
        tile_p_scale = tile_p_amax * kInv448;
        tile_ds_scale = tile_ds_amax * kInv448;
        const float inv_p0 = p_mult0 * (448.0f * rcp_approx_ftz(tile_p_amax));
        const float inv_p1 = p_mult1 * (448.0f * rcp_approx_ftz(tile_p_amax));
        const float inv_ds0 = ds_mult0 * (448.0f * rcp_approx_ftz(tile_ds_amax));
        const float inv_ds1 = ds_mult1 * (448.0f * rcp_approx_ftz(tile_ds_amax));
        uint16_t prev_d0 = 0u;
        uint16_t prev_d1 = 0u;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int k0 = (n << 3) + (tid << 1);
          const int k1 = k0 + 1;
          const float2 pu01 = f16x2_to_f32x2(p_f16[n][0]);
          const float2 pu23 = f16x2_to_f32x2(p_f16[n][1]);
          const float2 d01 = f16x2_to_f32x2(dp_f16[n][0]);
          const float2 d23 = f16x2_to_f32x2(dp_f16[n][1]);
          const uint16_t pq0 = f32x2_to_e4m3x2_u16(pu01.x * inv_p0, pu01.y * inv_p0);
          const uint16_t pq1 = f32x2_to_e4m3x2_u16(pu23.x * inv_p1, pu23.y * inv_p1);
          sTmp[swz_fp8_64b(k0, q0_chunk) + q0_in] = static_cast<uint8_t>(pq0 & 0xffu);
          sTmp[swz_fp8_64b(k1, q0_chunk) + q0_in] = static_cast<uint8_t>(pq0 >> 8);
          sTmp[swz_fp8_64b(k0, q1_chunk) + q1_in] = static_cast<uint8_t>(pq1 & 0xffu);
          sTmp[swz_fp8_64b(k1, q1_chunk) + q1_in] = static_cast<uint8_t>(pq1 >> 8);
          const uint16_t dsq0 = f32x2_to_e4m3x2_u16(
              pu01.x * (d01.x - avg_raw0) * inv_ds0, pu01.y * (d01.y - avg_raw0) * inv_ds0);
          const uint16_t dsq1 = f32x2_to_e4m3x2_u16(
              pu23.x * (d23.x - avg_raw1) * inv_ds1, pu23.y * (d23.y - avg_raw1) * inv_ds1);
          if ((n & 1) == 0) {
            prev_d0 = dsq0;
            prev_d1 = dsq1;
          } else {
            const int p = n >> 1;
            ds_q0[p] = static_cast<uint32_t>(prev_d0) | (static_cast<uint32_t>(dsq0) << 16);
            ds_q1[p] = static_cast<uint32_t>(prev_d1) | (static_cast<uint32_t>(dsq1) << 16);
          }
        }
      }

      // 5. Exact FP32 Landmark dK[63, :] accumulation (1 SMEM load+store/block, 0 persistent regs!).
      {
        const int q_base_w = warp_id << 4;
        const int d0 = lane_id << 1;
        const int lm_off = (warp_id << 6) + d0;
        const int d_chunk = d0 >> 4;
        const int d_in = d0 & 15;
        float acc0 = s_dk_lm[lm_off];
        float acc1 = s_dk_lm[lm_off + 1];
#pragma unroll
        for (int iq = 0; iq < 16; ++iq) {
          const int q_i = q_base_w + iq;
          const float w_lm = s_ds_lm[q_i];
          const uint16_t q2 = *reinterpret_cast<const uint16_t*>(
              sQ + swz_fp8_64b(q_i, d_chunk) + d_in);
          const float2 qf = e4m3x2_u16_to_f32x2(q2);
          acc0 = fmaf(w_lm, qf.x, acc0);
          acc1 = fmaf(w_lm, qf.y, acc1);
        }
        s_dk_lm[lm_off] = acc0;
        s_dk_lm[lm_off + 1] = acc1;
      }

      // Release BufA (sQ, sDO) and publish sTmp (P^T); prefetch BufA for qb+1 immediately!
      __syncthreads();
      if (tid_cta == 0 && h_idx + 1 < num_hist) {
        issue_bufA(qb + 1);
      }

      // 6. Wait for BufB (sQt, sDOt) -> compute dV += tile_p_scale * (sTmp @ sDOt) (FP8-F32 MMA, 8-reg accum!)
      mbar_wait_parity(smem_u32addr(smem_mbar + 2), phase);
      {
        uint32_t a_frag[2][4];
        uint32_t b_frag[2][4];
        ldmatrix_x4(a_frag[0], smem_u32addr(sTmp + swz_fp8_64b((warp_id << 4) + a_lane_r, a_lane_c)));
        ldmatrix_x4(a_frag[1], smem_u32addr(sTmp + swz_fp8_64b((warp_id << 4) + a_lane_r, 2 | a_lane_c)));
        ldmatrix_x4(b_frag[0], smem_u32addr(sDOt + swz_fp8_64b(b_lane_r, b_lane_c)));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          float ddv0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          float ddv1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          ldmatrix_x4(b_frag[1], smem_u32addr(sDOt + swz_fp8_64b((np << 4) + b_lane_r, 2 | b_lane_c)));
          mma_m16n8k32_e4m3_f32(ddv0, a_frag[0], b_frag[0][0], b_frag[0][1]);
          mma_m16n8k32_e4m3_f32(ddv1, a_frag[0], b_frag[0][2], b_frag[0][3]);
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[0], smem_u32addr(sDOt + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(ddv0, a_frag[1], b_frag[1][0], b_frag[1][1]);
          mma_m16n8k32_e4m3_f32(ddv1, a_frag[1], b_frag[1][2], b_frag[1][3]);
          const int p0 = np * 2;
          const int p1 = p0 + 1;
          dv_f32[p0][0] = fmaf(tile_p_scale, ddv0[0], dv_f32[p0][0]);
          dv_f32[p0][1] = fmaf(tile_p_scale, ddv0[1], dv_f32[p0][1]);
          dv_f32[p0][2] = fmaf(tile_p_scale, ddv0[2], dv_f32[p0][2]);
          dv_f32[p0][3] = fmaf(tile_p_scale, ddv0[3], dv_f32[p0][3]);
          dv_f32[p1][0] = fmaf(tile_p_scale, ddv1[0], dv_f32[p1][0]);
          dv_f32[p1][1] = fmaf(tile_p_scale, ddv1[1], dv_f32[p1][1]);
          dv_f32[p1][2] = fmaf(tile_p_scale, ddv1[2], dv_f32[p1][2]);
          dv_f32[p1][3] = fmaf(tile_p_scale, ddv1[3], dv_f32[p1][3]);
        }
      }

      // 7. Reuse sTmp for transposed dS^T -> compute dK += tile_ds_scale * (sTmp @ sQt) (FP8-F32 MMA!)
      __syncthreads();
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int k_e0 = ((p * 2) << 3) + (tid << 1);
        const int k_e1 = k_e0 + 1;
        const int k_o0 = ((p * 2 + 1) << 3) + (tid << 1);
        const int k_o1 = k_o0 + 1;
        const uint32_t w0 = ds_q0[p];
        const uint32_t w1 = ds_q1[p];
        sTmp[swz_fp8_64b(k_e0, q0_chunk) + q0_in] = static_cast<uint8_t>(w0 & 0xffu);
        sTmp[swz_fp8_64b(k_e1, q0_chunk) + q0_in] = static_cast<uint8_t>((w0 >> 8) & 0xffu);
        sTmp[swz_fp8_64b(k_o0, q0_chunk) + q0_in] = static_cast<uint8_t>((w0 >> 16) & 0xffu);
        sTmp[swz_fp8_64b(k_o1, q0_chunk) + q0_in] = static_cast<uint8_t>((w0 >> 24) & 0xffu);
        sTmp[swz_fp8_64b(k_e0, q1_chunk) + q1_in] = static_cast<uint8_t>(w1 & 0xffu);
        sTmp[swz_fp8_64b(k_e1, q1_chunk) + q1_in] = static_cast<uint8_t>((w1 >> 8) & 0xffu);
        sTmp[swz_fp8_64b(k_o0, q1_chunk) + q1_in] = static_cast<uint8_t>((w1 >> 16) & 0xffu);
        sTmp[swz_fp8_64b(k_o1, q1_chunk) + q1_in] = static_cast<uint8_t>((w1 >> 24) & 0xffu);
      }
      __syncthreads();
      {
        uint32_t a_frag[2][4];
        uint32_t b_frag[2][4];
        ldmatrix_x4(a_frag[0], smem_u32addr(sTmp + swz_fp8_64b((warp_id << 4) + a_lane_r, a_lane_c)));
        ldmatrix_x4(a_frag[1], smem_u32addr(sTmp + swz_fp8_64b((warp_id << 4) + a_lane_r, 2 | a_lane_c)));
        ldmatrix_x4(b_frag[0], smem_u32addr(sQt + swz_fp8_64b(b_lane_r, b_lane_c)));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          float ddk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          float ddk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          ldmatrix_x4(b_frag[1], smem_u32addr(sQt + swz_fp8_64b((np << 4) + b_lane_r, 2 | b_lane_c)));
          mma_m16n8k32_e4m3_f32(ddk0, a_frag[0], b_frag[0][0], b_frag[0][1]);
          mma_m16n8k32_e4m3_f32(ddk1, a_frag[0], b_frag[0][2], b_frag[0][3]);
          if (np + 1 < 4) {
            ldmatrix_x4(b_frag[0], smem_u32addr(sQt + swz_fp8_64b(((np + 1) << 4) + b_lane_r, b_lane_c)));
          }
          mma_m16n8k32_e4m3_f32(ddk0, a_frag[1], b_frag[1][0], b_frag[1][1]);
          mma_m16n8k32_e4m3_f32(ddk1, a_frag[1], b_frag[1][2], b_frag[1][3]);
          const int p0 = np * 2;
          const int p1 = p0 + 1;
          dk_f32[p0][0] = fmaf(tile_ds_scale, ddk0[0], dk_f32[p0][0]);
          dk_f32[p0][1] = fmaf(tile_ds_scale, ddk0[1], dk_f32[p0][1]);
          dk_f32[p0][2] = fmaf(tile_ds_scale, ddk0[2], dk_f32[p0][2]);
          dk_f32[p0][3] = fmaf(tile_ds_scale, ddk0[3], dk_f32[p0][3]);
          dk_f32[p1][0] = fmaf(tile_ds_scale, ddk1[0], dk_f32[p1][0]);
          dk_f32[p1][1] = fmaf(tile_ds_scale, ddk1[1], dk_f32[p1][1]);
          dk_f32[p1][2] = fmaf(tile_ds_scale, ddk1[2], dk_f32[p1][2]);
          dk_f32[p1][3] = fmaf(tile_ds_scale, ddk1[3], dk_f32[p1][3]);
        }
      }

      // Release BufB (sQt, sDOt) & sTmp; prefetch BufB for qb+1!
      __syncthreads();
      if (tid_cta == 0 && h_idx + 1 < num_hist) {
        issue_bufB(qb + 1);
      }
    }

    // Fold 4-warp exact FP32 Landmark accumulators into row 63 (s_dk_lm already published at loop-end sync!).
    if (warp_id == 3 && group == 7) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int c0 = (n << 3) + (tid << 1);
        const int c1 = c0 + 1;
        dk_f32[n][2] += s_dk_lm[0 + c0] + s_dk_lm[64 + c0] + s_dk_lm[128 + c0] + s_dk_lm[192 + c0];
        dk_f32[n][3] += s_dk_lm[0 + c1] + s_dk_lm[64 + c1] + s_dk_lm[128 + c1] + s_dk_lm[192 + c1];
      }
    }

    if (tid_cta == 0) {
      mbar_inval(smem_u32addr(smem_mbar + 0));
      mbar_inval(smem_u32addr(smem_mbar + 1));
      mbar_inval(smem_u32addr(smem_mbar + 2));
    }
    __syncthreads();
  }

  // =========================================================================
  // Phase 3: Transpose-Free Exact BF16 Diagonal Causal Block (qb == kb)
  // =========================================================================
  constexpr int kDiagStride = 72;  // 72 BF16 = 144 B
  __nv_bfloat16* s_Q_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_bytes);
  __nv_bfloat16* s_DO_bf16 = s_Q_bf16 + 64 * kDiagStride;
  float* s_lse_diag = reinterpret_cast<float*>(s_DO_bf16 + 64 * kDiagStride);
  float* s_del_diag = s_lse_diag + 64;

  // Cooperatively load Q_diag [64, 64], DO_diag [64, 64], LSE_diag [64], Delta_bf16_diag [64].
  {
    const int row = tid_cta >> 1;
    const int half_c = (tid_cta & 1) << 5;
    const int t_abs = (kb << 6) + row;
    const int64_t q_off = (static_cast<int64_t>(b) * T + t_abs) * H * 64 + h * 64 + half_c;
    const int64_t do_off = BSHD_KV ? q_off : ((static_cast<int64_t>(bh) * T + t_abs) * 64 + half_c);
    __nv_bfloat16* sq_dst = s_Q_bf16 + row * kDiagStride + half_c;
    __nv_bfloat16* sdo_dst = s_DO_bf16 + row * kDiagStride + half_c;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      *reinterpret_cast<uint4*>(sq_dst + j * 8) = *reinterpret_cast<const uint4*>(Q_bf16 + q_off + j * 8);
      *reinterpret_cast<uint4*>(sdo_dst + j * 8) = *reinterpret_cast<const uint4*>(DO_bhtd + do_off + j * 8);
    }
    if (tid_cta < 64) {
      const int64_t bh_t = static_cast<int64_t>(bh) * T + ((kb << 6) + tid_cta);
      s_lse_diag[tid_cta] = LSE_in[bh_t];
      s_del_diag[tid_cta] = Delta_bf16[bh_t];
    }
  }
  __syncthreads();

  const int k0_local = (warp_id << 4) + group;
  const int k1_local = k0_local + 8;
  const int k0_abs = (kb << 6) + k0_local;
  const int k1_abs = k0_abs + 8;
  const int64_t bt_k0 = static_cast<int64_t>(b) * T + k0_abs;
  const int64_t bt_k1 = static_cast<int64_t>(b) * T + k1_abs;
  const __nv_bfloat16* kv_row0 = BSHD_KV ? (KV_bf16 + (bt_k0 * H + h) * 64) : (KV_bf16 + (bt_k0 * H + h) * 112);
  const __nv_bfloat16* kv_row1 = BSHD_KV ? (KV_bf16 + (bt_k1 * H + h) * 64) : (KV_bf16 + (bt_k1 * H + h) * 112);
  const __nv_bfloat16* kr_row0 = BSHD_KV ? (A_bf16 + (bt_k0 * H + h) * 64) : (A_bf16 + bt_k0 * L_phys + (2 * R));
  const __nv_bfloat16* kr_row1 = BSHD_KV ? (A_bf16 + (bt_k1 * H + h) * 64) : (A_bf16 + bt_k1 * L_phys + (2 * R));

  // Stream 16-query tiles (ks_q = 0..3): only 16 temp FP32 regs (saves 48 regs -> 0 spills!) with exact BF16 math!
#pragma unroll 1
  for (int ks_q = 0; ks_q < 4; ++ks_q) {
    float st0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float st1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dpt0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dpt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n0 = ks_q * 2;
    const int n1 = n0 + 1;
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
      const int k0 = kd << 4;
      uint32_t ka[4];
      uint32_t va[4];
      if constexpr (BSHD_KV) {
        ka[0] = *reinterpret_cast<const uint32_t*>(kv_row0 + k0 + (tid << 1));
        ka[1] = *reinterpret_cast<const uint32_t*>(kv_row1 + k0 + (tid << 1));
        ka[2] = *reinterpret_cast<const uint32_t*>(kv_row0 + k0 + 8 + (tid << 1));
        ka[3] = *reinterpret_cast<const uint32_t*>(kv_row1 + k0 + 8 + (tid << 1));
        va[0] = *reinterpret_cast<const uint32_t*>(kr_row0 + k0 + (tid << 1));
        va[1] = *reinterpret_cast<const uint32_t*>(kr_row1 + k0 + (tid << 1));
        va[2] = *reinterpret_cast<const uint32_t*>(kr_row0 + k0 + 8 + (tid << 1));
        va[3] = *reinterpret_cast<const uint32_t*>(kr_row1 + k0 + 8 + (tid << 1));
      } else {
        if (kd < 3) {
          ka[0] = *reinterpret_cast<const uint32_t*>(kv_row0 + k0 + (tid << 1));
          ka[1] = *reinterpret_cast<const uint32_t*>(kv_row1 + k0 + (tid << 1));
          ka[2] = *reinterpret_cast<const uint32_t*>(kv_row0 + k0 + 8 + (tid << 1));
          ka[3] = *reinterpret_cast<const uint32_t*>(kv_row1 + k0 + 8 + (tid << 1));
        } else {
          ka[0] = load_bf16x2_safe(kr_row0 + (tid << 1), a_vec_ok);
          ka[1] = load_bf16x2_safe(kr_row1 + (tid << 1), a_vec_ok);
          ka[2] = load_bf16x2_safe(kr_row0 + 8 + (tid << 1), a_vec_ok);
          ka[3] = load_bf16x2_safe(kr_row1 + 8 + (tid << 1), a_vec_ok);
        }
        va[0] = *reinterpret_cast<const uint32_t*>(kv_row0 + 48 + k0 + (tid << 1));
        va[1] = *reinterpret_cast<const uint32_t*>(kv_row1 + 48 + k0 + (tid << 1));
        va[2] = *reinterpret_cast<const uint32_t*>(kv_row0 + 48 + k0 + 8 + (tid << 1));
        va[3] = *reinterpret_cast<const uint32_t*>(kv_row1 + 48 + k0 + 8 + (tid << 1));
      }
      const int q_idx0 = ((n0 << 3) + group) * kDiagStride + k0;
      const int q_idx1 = ((n1 << 3) + group) * kDiagStride + k0;
      mma_m16n8k16_bf16_f32(
          st0, ka,
          *reinterpret_cast<const uint32_t*>(s_Q_bf16 + q_idx0 + (tid << 1)),
          *reinterpret_cast<const uint32_t*>(s_Q_bf16 + q_idx0 + 8 + (tid << 1)));
      mma_m16n8k16_bf16_f32(
          st1, ka,
          *reinterpret_cast<const uint32_t*>(s_Q_bf16 + q_idx1 + (tid << 1)),
          *reinterpret_cast<const uint32_t*>(s_Q_bf16 + q_idx1 + 8 + (tid << 1)));
      mma_m16n8k16_bf16_f32(
          dpt0, va,
          *reinterpret_cast<const uint32_t*>(s_DO_bf16 + q_idx0 + (tid << 1)),
          *reinterpret_cast<const uint32_t*>(s_DO_bf16 + q_idx0 + 8 + (tid << 1)));
      mma_m16n8k16_bf16_f32(
          dpt1, va,
          *reinterpret_cast<const uint32_t*>(s_DO_bf16 + q_idx1 + (tid << 1)),
          *reinterpret_cast<const uint32_t*>(s_DO_bf16 + q_idx1 + 8 + (tid << 1)));
    }

    auto make_causal_p_ds = [&](float (&st)[4], float (&dpt)[4], int n_idx) {
      const int c0 = (n_idx << 3) + (tid << 1);
      const int c1 = c0 + 1;
      const int eff_c0 = STRICT_CAUSAL ? (c0 - 1) : ((c0 == 63) ? 62 : c0);
      const int eff_c1 = STRICT_CAUSAL ? (c1 - 1) : ((c1 == 63) ? 62 : c1);
      const float lse_c0 = s_lse_diag[c0];
      const float lse_c1 = s_lse_diag[c1];
      const bool ok_c0 = (!STRICT_CAUSAL) || (lse_c0 > -INFINITY);
      const bool ok_c1 = (!STRICT_CAUSAL) || (lse_c1 > -INFINITY);
      const float del_c0 = s_del_diag[c0];
      const float del_c1 = s_del_diag[c1];
      const float p0 = (ok_c0 && eff_c0 >= k0_local) ? ex2_approx_ftz(fmaf(st[0], scale_log2, -lse_c0)) : 0.0f;
      const float p1 = (ok_c1 && eff_c1 >= k0_local) ? ex2_approx_ftz(fmaf(st[1], scale_log2, -lse_c1)) : 0.0f;
      const float p2 = (ok_c0 && eff_c0 >= k1_local) ? ex2_approx_ftz(fmaf(st[2], scale_log2, -lse_c0)) : 0.0f;
      const float p3 = (ok_c1 && eff_c1 >= k1_local) ? ex2_approx_ftz(fmaf(st[3], scale_log2, -lse_c1)) : 0.0f;
      st[0] = p0;
      st[1] = p1;
      st[2] = p2;
      st[3] = p3;
      dpt[0] = p0 * (dpt[0] - del_c0);
      dpt[1] = p1 * (dpt[1] - del_c1);
      dpt[2] = p2 * (dpt[2] - del_c0);
      dpt[3] = p3 * (dpt[3] - del_c1);
    };
    make_causal_p_ds(st0, dpt0, n0);
    make_causal_p_ds(st1, dpt1, n1);

    uint32_t pa[4];
    pa[0] = f32x2_to_bf16x2_u32(st0[0], st0[1]);
    pa[1] = f32x2_to_bf16x2_u32(st0[2], st0[3]);
    pa[2] = f32x2_to_bf16x2_u32(st1[0], st1[1]);
    pa[3] = f32x2_to_bf16x2_u32(st1[2], st1[3]);
    uint32_t dsa[4];
    dsa[0] = f32x2_to_bf16x2_u32(dpt0[0], dpt0[1]);
    dsa[1] = f32x2_to_bf16x2_u32(dpt0[2], dpt0[3]);
    dsa[2] = f32x2_to_bf16x2_u32(dpt1[0], dpt1[1]);
    dsa[3] = f32x2_to_bf16x2_u32(dpt1[2], dpt1[3]);
    const int q0_k = (ks_q << 4) + (tid << 1);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d = (n << 3) + group;
      const uint16_t do0 = __bfloat16_as_ushort(s_DO_bf16[q0_k * kDiagStride + d]);
      const uint16_t do1 = __bfloat16_as_ushort(s_DO_bf16[(q0_k + 1) * kDiagStride + d]);
      const uint16_t do2 = __bfloat16_as_ushort(s_DO_bf16[(q0_k + 8) * kDiagStride + d]);
      const uint16_t do3 = __bfloat16_as_ushort(s_DO_bf16[(q0_k + 9) * kDiagStride + d]);
      const uint32_t dob0 = static_cast<uint32_t>(do0) | (static_cast<uint32_t>(do1) << 16);
      const uint32_t dob1 = static_cast<uint32_t>(do2) | (static_cast<uint32_t>(do3) << 16);
      mma_m16n8k16_bf16_f32(dv_f32[n], pa, dob0, dob1);

      const uint16_t q0v = __bfloat16_as_ushort(s_Q_bf16[q0_k * kDiagStride + d]);
      const uint16_t q1v = __bfloat16_as_ushort(s_Q_bf16[(q0_k + 1) * kDiagStride + d]);
      const uint16_t q2v = __bfloat16_as_ushort(s_Q_bf16[(q0_k + 8) * kDiagStride + d]);
      const uint16_t q3v = __bfloat16_as_ushort(s_Q_bf16[(q0_k + 9) * kDiagStride + d]);
      const uint32_t qb0 = static_cast<uint32_t>(q0v) | (static_cast<uint32_t>(q1v) << 16);
      const uint32_t qb1 = static_cast<uint32_t>(q2v) | (static_cast<uint32_t>(q3v) << 16);
      mma_m16n8k16_bf16_f32(dk_f32[n], dsa, qb0, qb1);
    }
  }

  // Final direct BSHD writeback:
  //   BSHD_KV=true:  DK_out [B,T,H,64] in DKV_out, DV_out [B,T,H,64] in DKR_partial_out
  //   BSHD_KV=false: DKV_out[..., 0:48]=dk*scale, [..., 48:112]=dv, DKR_partial_out=dk[..., 48:64]*scale
  if constexpr (BSHD_KV) {
    __nv_bfloat16* dk_row0 = DKV_out + (bt_k0 * H + h) * 64;
    __nv_bfloat16* dk_row1 = DKV_out + (bt_k1 * H + h) * 64;
    __nv_bfloat16* dv_row0 = DKR_partial_out + (bt_k0 * H + h) * 64;
    __nv_bfloat16* dv_row1 = DKR_partial_out + (bt_k1 * H + h) * 64;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int c0 = (n << 3) + (tid << 1);
      *reinterpret_cast<uint32_t*>(dk_row0 + c0) =
          f32x2_to_bf16x2_u32(dk_f32[n][0] * scale, dk_f32[n][1] * scale);
      *reinterpret_cast<uint32_t*>(dk_row1 + c0) =
          f32x2_to_bf16x2_u32(dk_f32[n][2] * scale, dk_f32[n][3] * scale);
      *reinterpret_cast<uint32_t*>(dv_row0 + c0) =
          f32x2_to_bf16x2_u32(dv_f32[n][0], dv_f32[n][1]);
      *reinterpret_cast<uint32_t*>(dv_row1 + c0) =
          f32x2_to_bf16x2_u32(dv_f32[n][2], dv_f32[n][3]);
    }
  } else {
    __nv_bfloat16* dkv_row0 = DKV_out + (bt_k0 * H + h) * 112;
    __nv_bfloat16* dkv_row1 = DKV_out + (bt_k1 * H + h) * 112;
    __nv_bfloat16* dkr_row0 = DKR_partial_out + (static_cast<int64_t>(bh) * T + k0_abs) * 16;
    __nv_bfloat16* dkr_row1 = DKR_partial_out + (static_cast<int64_t>(bh) * T + k1_abs) * 16;

#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int c0 = (n << 3) + (tid << 1);
      *reinterpret_cast<uint32_t*>(dkv_row0 + 48 + c0) =
          f32x2_to_bf16x2_u32(dv_f32[n][0], dv_f32[n][1]);
      *reinterpret_cast<uint32_t*>(dkv_row1 + 48 + c0) =
          f32x2_to_bf16x2_u32(dv_f32[n][2], dv_f32[n][3]);
      const uint32_t dk0_u32 = f32x2_to_bf16x2_u32(dk_f32[n][0] * scale, dk_f32[n][1] * scale);
      const uint32_t dk1_u32 = f32x2_to_bf16x2_u32(dk_f32[n][2] * scale, dk_f32[n][3] * scale);
      if (n < 6) {
        *reinterpret_cast<uint32_t*>(dkv_row0 + c0) = dk0_u32;
        *reinterpret_cast<uint32_t*>(dkv_row1 + c0) = dk1_u32;
      } else {
        const int r_off = c0 - 48;
        *reinterpret_cast<uint32_t*>(dkr_row0 + r_off) = dk0_u32;
        *reinterpret_cast<uint32_t*>(dkr_row1 + r_off) = dk1_u32;
      }
    }
  }
#else
  (void)tma_q; (void)tma_qt; (void)tma_k; (void)tma_v; (void)tma_do; (void)tma_dot;
  (void)Q_bf16; (void)KV_bf16; (void)A_bf16; (void)DO_bhtd;
  (void)scale_q; (void)scale_k; (void)scale_v; (void)scale_do;
  (void)LSE_in; (void)Delta_bf16; (void)Delta_fp8; (void)DKV_out; (void)DKR_partial_out;
  (void)B; (void)T; (void)H; (void)R; (void)L_phys; (void)scale; (void)a_vec_ok;
#endif
}

template <bool USE_F32_MMA, bool BSHD_KV = false, bool STRICT_CAUSAL = false>
cudaError_t launch_bwd_dkdv_impl(
    const CUtensorMap& tma_q,
    const CUtensorMap& tma_qt,
    const CUtensorMap& tma_k,
    const CUtensorMap& tma_v,
    const CUtensorMap& tma_do,
    const CUtensorMap& tma_dot,
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* KV_bf16,
    const __nv_bfloat16* A_bf16,
    const __nv_bfloat16* DO_bhtd,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const float* scale_do,
    const float* LSE_in,
    const float* Delta_bf16,
    const float* Delta_fp8,
    __nv_bfloat16* DKV_out,
    __nv_bfloat16* DKR_partial_out,
    int B,
    int T,
    int H,
    int R,
    int L_phys,
    float scale,
    bool a_vec_ok,
    cudaStream_t stream) {
  constexpr int kSmemBytes = 31232;  // 30.5 KiB (+1 KiB overhead = 31.5 KiB -> 3 CTAs/SM <= 100 KiB)
  dim3 grid(static_cast<unsigned int>(T >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(128u, 1u, 1u);
  mla_landmark_bwd_dkdv_fp8_sm120_kernel<USE_F32_MMA, BSHD_KV, STRICT_CAUSAL><<<grid, block, kSmemBytes, stream>>>(
      tma_q, tma_qt, tma_k, tma_v, tma_do, tma_dot,
      Q_bf16, KV_bf16, A_bf16, DO_bhtd,
      scale_q, scale_k, scale_v, scale_do,
      LSE_in, Delta_bf16, Delta_fp8, DKV_out, DKR_partial_out,
      B, T, H, R, L_phys, scale, a_vec_ok);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_landmark_bwd_dkdv_fp8_sm120(
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* KV_bf16,
    const __nv_bfloat16* A_bf16,
    const __nv_bfloat16* DO_bhtd,
    const uint8_t* Q_fp8,
    const uint8_t* Q_T_fp8,
    const uint8_t* K_fp8,
    const uint8_t* V_fp8,
    const uint8_t* DO_fp8,
    const uint8_t* DO_T_fp8,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const float* scale_do,
    const float* LSE_in,
    const float* Delta_bf16,
    const float* Delta_fp8,
    __nv_bfloat16* DKV_out,
    __nv_bfloat16* DKR_partial_out,
    int B,
    int T,
    int H,
    int R,
    int L_phys,
    float scale,
    bool use_f32_mma,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || (T & 63) != 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t local_rows = static_cast<int64_t>(B) * H * T;
  CUtensorMap tma_q{}, tma_qt{}, tma_k{}, tma_v{}, tma_do{}, tma_dot{};

  cudaError_t err = encode_fp8_tma_64x64(&tma_q, Q_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_qt, Q_T_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_k, K_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_v, V_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_do, DO_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_dot, DO_T_fp8, local_rows);
  if (err != cudaSuccess) return err;

  const bool a_vec_ok =
      (((2 * R) & 1) == 0) && ((L_phys & 1) == 0) &&
      ((reinterpret_cast<uintptr_t>(A_bf16) & 3u) == 0u);

  if (use_f32_mma) {
    return launch_bwd_dkdv_impl<true>(
        tma_q, tma_qt, tma_k, tma_v, tma_do, tma_dot,
        Q_bf16, KV_bf16, A_bf16, DO_bhtd,
        scale_q, scale_k, scale_v, scale_do,
        LSE_in, Delta_bf16, Delta_fp8, DKV_out, DKR_partial_out,
        B, T, H, R, L_phys, scale, a_vec_ok, stream);
  }
  return launch_bwd_dkdv_impl<false>(
      tma_q, tma_qt, tma_k, tma_v, tma_do, tma_dot,
      Q_bf16, KV_bf16, A_bf16, DO_bhtd,
      scale_q, scale_k, scale_v, scale_do,
      LSE_in, Delta_bf16, Delta_fp8, DKV_out, DKR_partial_out,
      B, T, H, R, L_phys, scale, a_vec_ok, stream);
}

cudaError_t launch_mola_landmark_bwd_dkdv_fp8_sm120(
    const __nv_bfloat16* Q_bf16,
    const __nv_bfloat16* K_bf16,
    const __nv_bfloat16* V_bf16,
    const __nv_bfloat16* DO_bshd,
    const uint8_t* Q_fp8,
    const uint8_t* Q_T_fp8,
    const uint8_t* K_fp8,
    const uint8_t* V_fp8,
    const uint8_t* DO_fp8,
    const uint8_t* DO_T_fp8,
    const float* scale_q,
    const float* scale_k,
    const float* scale_v,
    const float* scale_do,
    const float* LSE_in,
    const float* Delta_bf16,
    const float* Delta_fp8,
    __nv_bfloat16* DK_out,
    __nv_bfloat16* DV_out,
    int B,
    int T,
    int H,
    float scale,
    bool strict_causal,
    bool use_f32_mma,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || (T & 63) != 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t local_rows = static_cast<int64_t>(B) * H * T;
  CUtensorMap tma_q{}, tma_qt{}, tma_k{}, tma_v{}, tma_do{}, tma_dot{};

  cudaError_t err = encode_fp8_tma_64x64(&tma_q, Q_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_qt, Q_T_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_k, K_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_v, V_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_do, DO_fp8, local_rows);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_64x64(&tma_dot, DO_T_fp8, local_rows);
  if (err != cudaSuccess) return err;

  if (use_f32_mma) {
    return strict_causal
        ? launch_bwd_dkdv_impl<true, true, true>(
              tma_q, tma_qt, tma_k, tma_v, tma_do, tma_dot,
              Q_bf16, K_bf16, V_bf16, DO_bshd,
              scale_q, scale_k, scale_v, scale_do,
              LSE_in, Delta_bf16, Delta_fp8, DK_out, DV_out,
              B, T, H, 0, 0, scale, true, stream)
        : launch_bwd_dkdv_impl<true, true, false>(
              tma_q, tma_qt, tma_k, tma_v, tma_do, tma_dot,
              Q_bf16, K_bf16, V_bf16, DO_bshd,
              scale_q, scale_k, scale_v, scale_do,
              LSE_in, Delta_bf16, Delta_fp8, DK_out, DV_out,
              B, T, H, 0, 0, scale, true, stream);
  }
  return strict_causal
      ? launch_bwd_dkdv_impl<false, true, true>(
            tma_q, tma_qt, tma_k, tma_v, tma_do, tma_dot,
            Q_bf16, K_bf16, V_bf16, DO_bshd,
            scale_q, scale_k, scale_v, scale_do,
            LSE_in, Delta_bf16, Delta_fp8, DK_out, DV_out,
            B, T, H, 0, 0, scale, true, stream)
      : launch_bwd_dkdv_impl<false, true, false>(
            tma_q, tma_qt, tma_k, tma_v, tma_do, tma_dot,
            Q_bf16, K_bf16, V_bf16, DO_bshd,
            scale_q, scale_k, scale_v, scale_do,
            LSE_in, Delta_bf16, Delta_fp8, DK_out, DV_out,
            B, T, H, 0, 0, scale, true, stream);
}

}  // namespace mla_landmark_sm120
