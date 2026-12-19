#include "gdn2_cuda_common.cuh"

#include <cuda_bf16.h>

namespace gdn2_cuda {

namespace {

constexpr int kRecBT = 64;
constexpr int kRecThreads = 256;
constexpr float kRcpLn2 = 1.442695040888963403296f;

constexpr uint32_t kRecFlagALogFp32      = 1u << 0;
constexpr uint32_t kRecFlagDtBiasFp32    = 1u << 1;
constexpr uint32_t kRecFlagHasDtBias     = 1u << 2;
constexpr uint32_t kRecFlagUseLowerBound = 1u << 3;
constexpr uint32_t kRecFlagUseBwSigmoid  = 1u << 4;
constexpr uint32_t kRecFlagUseWSigmoid   = 1u << 5;

constexpr uint32_t kRecAlignAkk16 = 1u << 0;
constexpr uint32_t kRecAlignAkk8  = 1u << 1;
constexpr uint32_t kRecAlignV16   = 1u << 2;
constexpr uint32_t kRecAlignV8    = 1u << 3;
constexpr uint32_t kRecAlignW16   = 1u << 4;
constexpr uint32_t kRecAlignW8    = 1u << 5;
constexpr uint32_t kRecAlignG16   = 1u << 6;
constexpr uint32_t kRecAlignG8    = 1u << 7;
constexpr uint32_t kRecAlignB16   = 1u << 8;
constexpr uint32_t kRecAlignB8    = 1u << 9;
constexpr uint32_t kRecAlignQ16   = 1u << 10;
constexpr uint32_t kRecAlignQ8    = 1u << 11;
constexpr uint32_t kRecAlignK16   = 1u << 12;
constexpr uint32_t kRecAlignK8    = 1u << 13;

__device__ __forceinline__ float rec_load_scalar_f32(const void* ptr, int idx, bool is_fp32) {
  if (is_fp32) {
    return static_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ int rec_swz_g_idx(int row, int col) {
  return ((row >> 5) << 11) + swz_f32_32x64(row & 31, col);
}

__device__ __forceinline__ uint4 rec_load_bf16x8(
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

template <int SMEM_COLS>
__device__ __forceinline__ void rec_load_64xC_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    bool align16,
    bool align8,
    int tid) {
  constexpr int kChunksPerRow = SMEM_COLS / 8;
  constexpr int kTotalChunks = kRecBT * kChunksPerRow;
  constexpr int kPasses = (kTotalChunks + kRecThreads - 1) / kRecThreads;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int idx = p * kRecThreads + tid;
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
        *reinterpret_cast<uint4*>(s_dst + s_off) = rec_load_bf16x8(src_ptr, false, align8);
      } else {
        *reinterpret_cast<uint4*>(s_dst + s_off) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
}

template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void rec_warp_mma_nn(
    float (&acc)[WN][4],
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
    const int a_idx = (A_COLS == 64) ? swz_bf16_64(a_r, kk + a_c_off) : swz_bf16_32(a_r, kk + a_c_off);
    ldmatrix_x4(a, smem_u32addr(s_A + a_idx));

#pragma unroll
    for (int n2 = 0; n2 < WN; n2 += 2) {
      uint32_t b[4];
      const int bc = b_col_base + n2 * 8 + b_c_off;
      const int b_idx = (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, bc) : swz_bf16_32(kk + b_r_off, bc);
      ldmatrix_x4_trans(b, smem_u32addr(s_B + b_idx));
      uint32_t b0[2] = {b[0], b[1]};
      uint32_t b1[2] = {b[2], b[3]};
      mma_m16n8k16_bf16(acc[n2 + 0], a, b0, acc[n2 + 0]);
      mma_m16n8k16_bf16(acc[n2 + 1], a, b1, acc[n2 + 1]);
    }
  }
}

template <int DST_COLS, int WN>
__device__ __forceinline__ void rec_store_mma_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const float (&acc)[WN][4],
    int row_base,
    int col_base,
    int lane) {
  const int r0 = row_base + (lane >> 2);
  const int r1 = r0 + 8;
  const int c_off = (lane & 3) << 1;
#pragma unroll
  for (int n = 0; n < WN; ++n) {
    const int c = col_base + n * 8 + c_off;
    const int idx0 = (DST_COLS == 64) ? swz_bf16_64(r0, c) : swz_bf16_32(r0, c);
    const int idx1 = (DST_COLS == 64) ? swz_bf16_64(r1, c) : swz_bf16_32(r1, c);
    *reinterpret_cast<uint32_t*>(s_dst + idx0) = f32x2_to_bf16x2_u32(acc[n][0], acc[n][1]);
    *reinterpret_cast<uint32_t*>(s_dst + idx1) = f32x2_to_bf16x2_u32(acc[n][2], acc[n][3]);
  }
}

template <int SMEM_COLS>
__device__ __forceinline__ void rec_store_swz_64xC_to_gmem(
    __nv_bfloat16* __restrict__ g_dst,
    const __nv_bfloat16* __restrict__ s_src,
    int64_t row_stride,
    int valid_rows,
    int valid_cols,
    int tid) {
  constexpr int kChunksPerRow = SMEM_COLS / 8;
  constexpr int kTotalChunks = kRecBT * kChunksPerRow;
  constexpr int kPasses = (kTotalChunks + kRecThreads - 1) / kRecThreads;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int idx = p * kRecThreads + tid;
    if (idx < kTotalChunks) {
      const int r = idx / kChunksPerRow;
      const int c = (idx % kChunksPerRow) * 8;
      if ((r < valid_rows) && (c < valid_cols)) {
        const int s_off = (SMEM_COLS == 64) ? swz_bf16_64(r, c) : swz_bf16_32(r, c);
        const uint4 val = *reinterpret_cast<const uint4*>(s_src + s_off);
        *reinterpret_cast<uint4*>(g_dst + static_cast<int64_t>(r) * row_stride + c) = val;
      }
    }
  }
}

// Derived core recompute kernel:
//   Replaces kda_gate_chunk_cumsum + recompute_w_u_fwd_gdn2 + index_select.
//   Static SMEM = 8,192 + 16,384 + 4,096 = 28,672 B (28.0 KiB <= 31,744 B -> 3 CTAs/SM on sm_120a!).
//   Zero 80 MiB FP32 g_cumsum allocation; emits only compact g_last [B, NT, HV, K].
__global__ __launch_bounds__(kRecThreads, 3) void gdn2_recompute_gate_wy_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ Akk,
    const __nv_bfloat16* __restrict__ g_org,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ w_wy_out,
    __nv_bfloat16* __restrict__ u_wy_out,
    __nv_bfloat16* __restrict__ qg_out,
    __nv_bfloat16* __restrict__ kg_out,
    float* __restrict__ g_last_out,
    int64_t sb_b,
    int64_t sb_t,
    int64_t sw_b,
    int64_t sw_t,
    int64_t sg_b,
    int64_t sg_t,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    float lower_bound,
    float b_scale,
    uint32_t flags,
    uint32_t align_flags) {
  const bool a_log_is_fp32   = (flags & kRecFlagALogFp32) != 0u;
  const bool dt_bias_is_fp32 = (flags & kRecFlagDtBiasFp32) != 0u;
  const bool has_dt_bias     = (flags & kRecFlagHasDtBias) != 0u;
  const bool use_lower_bound = (flags & kRecFlagUseLowerBound) != 0u;
  const bool use_bw_sigmoid  = (flags & kRecFlagUseBwSigmoid) != 0u;
  const bool use_w_sigmoid   = (flags & kRecFlagUseWSigmoid) != 0u;

  const bool akk_align16 = (align_flags & kRecAlignAkk16) != 0u;
  const bool akk_align8  = (align_flags & kRecAlignAkk8) != 0u;
  const bool v_align16   = (align_flags & kRecAlignV16) != 0u;
  const bool v_align8    = (align_flags & kRecAlignV8) != 0u;
  const bool w_align16   = (align_flags & kRecAlignW16) != 0u;
  const bool w_align8    = (align_flags & kRecAlignW8) != 0u;
  const bool g_align16   = (align_flags & kRecAlignG16) != 0u;
  const bool g_align8    = (align_flags & kRecAlignG8) != 0u;
  const bool b_align16   = (align_flags & kRecAlignB16) != 0u;
  const bool b_align8    = (align_flags & kRecAlignB8) != 0u;
  const bool q_align16   = (align_flags & kRecAlignQ16) != 0u;
  const bool q_align8    = (align_flags & kRecAlignQ8) != 0u;
  const bool k_align16   = (align_flags & kRecAlignK16) != 0u;
  const bool k_align8    = (align_flags & kRecAlignK8) != 0u;

  alignas(16) __shared__ __nv_bfloat16 s_Akk[kRecBT * 64];  // 8,192 B
  union RecSharedOverlay {
    struct Phase1VW {
      alignas(16) __nv_bfloat16 s_v[kRecBT * 64];           // 8,192 B
      alignas(16) __nv_bfloat16 s_w[kRecBT * 64];           // 8,192 B
    } p1;
    alignas(16) float s_g[kRecBT * 64];                     // 16,384 B
  };
  alignas(16) __shared__ RecSharedOverlay rec_ov;
  alignas(16) __shared__ __nv_bfloat16 s_k32[kRecBT * 32];  // 4,096 B

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;     // 0..31
  const int wm4 = warp_id >> 1;  // 0..3
  const int wn2 = warp_id & 1;   // 0..1

  const int i_t = blockIdx.x;
  const int i_bhv = blockIdx.y;
  const int i_b = i_bhv / HV;
  const int i_hv = i_bhv % HV;
  const int groups = HV / H;
  const int i_hk = i_hv / groups;

  const int t_cta = i_t * kRecBT;
  const int valid_rows = max(0, min(kRecBT, T - t_cta));
  if (valid_rows <= 0) {
    return;
  }
  const int last_loc = valid_rows - 1;

  // 0. Load Akk [64, 64] into s_Akk (resident across Phase 1 & Phase 2B)
  const int64_t hv_a_stride = static_cast<int64_t>(HV) * kRecBT;
  const __nv_bfloat16* Akk_chunk =
      Akk + (static_cast<int64_t>(i_b) * T + t_cta) * hv_a_stride + static_cast<int64_t>(i_hv) * kRecBT;
  rec_load_64xC_swz<64>(s_Akk, Akk_chunk, hv_a_stride, valid_rows, kRecBT, akk_align16, akk_align8, tid);
  cp_async_commit();

  // ==========================================================================
  // PHASE 1: u_wy = Akk @ (v * w_gate) in 64-col V slices
  // ==========================================================================
  {
    const int64_t hv_v_stride = static_cast<int64_t>(HV) * V;
    const __nv_bfloat16* v_chunk =
        v + (static_cast<int64_t>(i_b) * T + t_cta) * hv_v_stride + static_cast<int64_t>(i_hv) * V;
    const __nv_bfloat16* wg_chunk =
        w_gate + static_cast<int64_t>(i_b) * sw_b + static_cast<int64_t>(t_cta) * sw_t + static_cast<int64_t>(i_hv) * V;
    __nv_bfloat16* u_chunk =
        u_wy_out + (static_cast<int64_t>(i_b) * T + t_cta) * hv_v_stride + static_cast<int64_t>(i_hv) * V;

    for (int v_off = 0; v_off < V; v_off += 64) {
      const int v_cols = min(64, V - v_off);
      rec_load_64xC_swz<64>(rec_ov.p1.s_v, v_chunk + v_off, hv_v_stride, valid_rows, v_cols, v_align16, v_align8, tid);
      rec_load_64xC_swz<64>(rec_ov.p1.s_w, wg_chunk + v_off, sw_t, valid_rows, v_cols, w_align16, w_align8, tid);
      cp_async_commit();
      cp_async_wait_all();
      __syncthreads();

#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * kRecThreads + tid;
        const int r = idx >> 3;
        const int c = (idx & 7) << 3;
        const int s_off = swz_bf16_64(r, c);
        if ((r < valid_rows) && (c < v_cols)) {
          const uint4 v_u4 = *reinterpret_cast<const uint4*>(rec_ov.p1.s_v + s_off);
          const uint4 w_u4 = *reinterpret_cast<const uint4*>(rec_ov.p1.s_w + s_off);
          const uint32_t v_w[4] = {v_u4.x, v_u4.y, v_u4.z, v_u4.w};
          const uint32_t w_w[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
          uint32_t out_w[4];
#pragma unroll
          for (int p2 = 0; p2 < 4; ++p2) {
            const float2 vf = bf16x2_u32_to_f32x2(v_w[p2]);
            const float2 wf = bf16x2_u32_to_f32x2(w_w[p2]);
            const float wg0 = use_w_sigmoid ? fast_sigmoid(wf.x) : wf.x;
            const float wg1 = use_w_sigmoid ? fast_sigmoid(wf.y) : wf.y;
            out_w[p2] = f32x2_to_bf16x2_u32(vf.x * wg0, vf.y * wg1);
          }
          *reinterpret_cast<uint4*>(rec_ov.p1.s_v + s_off) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        } else {
          *reinterpret_cast<uint4*>(rec_ov.p1.s_v + s_off) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      float acc_u[4][4] = {};
      const int u_col_base = wn2 * 32;
      rec_warp_mma_nn<64, 64, 64, 4>(acc_u, s_Akk, rec_ov.p1.s_v, wm4 * 16, u_col_base, lane);
      __syncthreads();
      rec_store_mma_swz<64, 4>(rec_ov.p1.s_w, acc_u, wm4 * 16, u_col_base, lane);
      __syncthreads();
      rec_store_swz_64xC_to_gmem<64>(u_chunk + v_off, rec_ov.p1.s_w, hv_v_stride, valid_rows, v_cols, tid);
      __syncthreads();
    }
  }

  // ==========================================================================
  // PHASE 2A: g_org -> gate activation + chunk cumsum -> rec_ov.s_g + g_last_out
  // ==========================================================================
  const float A_exp = __expf(rec_load_scalar_f32(A_log, i_hk, a_log_is_fp32));
  const __nv_bfloat16* g_org_chunk =
      g_org + static_cast<int64_t>(i_b) * sg_b + static_cast<int64_t>(t_cta) * sg_t + static_cast<int64_t>(i_hk) * K;
  const int64_t g_last_base = (static_cast<int64_t>(i_b) * NT + i_t) * HV * K + static_cast<int64_t>(i_hv) * K;

  for (int k_off = 0; k_off < K; k_off += 32) {
    const int k_cols = min(32, K - k_off);
    rec_load_64xC_swz<32>(s_k32, g_org_chunk + k_off, sg_t, valid_rows, k_cols, g_align16, g_align8, tid);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

#pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
      const int c_loc = warp_id * 4 + ci;  // 0..31
      const int k_i = k_off + c_loc;
      if (c_loc < k_cols) {
        const float bias_k = has_dt_bias ? rec_load_scalar_f32(dt_bias, i_hk * K + k_i, dt_bias_is_fp32) : 0.0f;

        float g0_step = 0.0f;
        if (lane < valid_rows) {
          const float gs0 = __bfloat162float(s_k32[swz_bf16_32(lane, c_loc)]) + bias_k;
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
        rec_ov.s_g[rec_swz_g_idx(lane, k_i)] = cs0_l2;

        const int r1 = 32 + lane;
        float g1_step = 0.0f;
        if (r1 < valid_rows) {
          const float gs1 = __bfloat162float(s_k32[swz_bf16_32(r1, c_loc)]) + bias_k;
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
        rec_ov.s_g[rec_swz_g_idx(r1, k_i)] = cs1_l2;

        const float g_last_v = (last_loc < 32)
            ? __shfl_sync(0xffffffffu, cs0_l2, last_loc)
            : __shfl_sync(0xffffffffu, cs1_l2, last_loc - 32);
        if (lane == 0) {
          g_last_out[g_last_base + k_i] = g_last_v;
        }
      }
    }
    __syncthreads();
  }

  // ==========================================================================
  // PHASE 2B: Emit qg, kg, and w_wy = Akk @ (k * b * exp2(g)) in 32-col K slices
  // ==========================================================================
  {
    const int64_t hk_stride = static_cast<int64_t>(H) * K;
    const int64_t hv_k_stride = static_cast<int64_t>(HV) * K;
    const __nv_bfloat16* q_chunk = q + (static_cast<int64_t>(i_b) * T + t_cta) * hk_stride + static_cast<int64_t>(i_hk) * K;
    const __nv_bfloat16* k_chunk = k + (static_cast<int64_t>(i_b) * T + t_cta) * hk_stride + static_cast<int64_t>(i_hk) * K;
    const __nv_bfloat16* b_chunk = b + static_cast<int64_t>(i_b) * sb_b + static_cast<int64_t>(t_cta) * sb_t + static_cast<int64_t>(i_hk) * K;
    __nv_bfloat16* qg_chunk = qg_out   + (static_cast<int64_t>(i_b) * T + t_cta) * hv_k_stride + static_cast<int64_t>(i_hv) * K;
    __nv_bfloat16* kg_chunk = kg_out   + (static_cast<int64_t>(i_b) * T + t_cta) * hv_k_stride + static_cast<int64_t>(i_hv) * K;
    __nv_bfloat16* w_chunk  = w_wy_out + (static_cast<int64_t>(i_b) * T + t_cta) * hv_k_stride + static_cast<int64_t>(i_hv) * K;

    for (int k_off = 0; k_off < K; k_off += 32) {
      const int k_cols = min(32, K - k_off);
      const int r = tid >> 2;             // 0..63
      const int c_loc = (tid & 3) << 3;   // 0, 8, 16, 24
      const int k_i = k_off + c_loc;
      const int s_off = swz_bf16_32(r, c_loc);

      if ((r < valid_rows) && (c_loc < k_cols)) {
        const uint4 q_u4 = rec_load_bf16x8(q_chunk + static_cast<int64_t>(r) * hk_stride + k_i, q_align16, q_align8);
        const uint4 k_u4 = rec_load_bf16x8(k_chunk + static_cast<int64_t>(r) * hk_stride + k_i, k_align16, k_align8);
        const uint4 b_u4 = rec_load_bf16x8(b_chunk + static_cast<int64_t>(r) * sb_t + k_i, b_align16, b_align8);
        const uint32_t q_w[4] = {q_u4.x, q_u4.y, q_u4.z, q_u4.w};
        const uint32_t k_w[4] = {k_u4.x, k_u4.y, k_u4.z, k_u4.w};
        const uint32_t b_w[4] = {b_u4.x, b_u4.y, b_u4.z, b_u4.w};
        uint32_t qg_w[4];
        uint32_t kg_w[4];
        uint32_t kbg_w[4];
#pragma unroll
        for (int p2 = 0; p2 < 4; ++p2) {
          const int col = k_i + p2 * 2;
          const float2 qf = bf16x2_u32_to_f32x2(q_w[p2]);
          const float2 kf = bf16x2_u32_to_f32x2(k_w[p2]);
          const float2 bf = bf16x2_u32_to_f32x2(b_w[p2]);
          const float g0 = rec_ov.s_g[rec_swz_g_idx(r, col + 0)];
          const float g1 = rec_ov.s_g[rec_swz_g_idx(r, col + 1)];
          const float gn0 = rec_ov.s_g[rec_swz_g_idx(last_loc, col + 0)];
          const float gn1 = rec_ov.s_g[rec_swz_g_idx(last_loc, col + 1)];
          const float eg0 = fast_exp2(g0);
          const float eg1 = fast_exp2(g1);
          const float b0 = use_bw_sigmoid ? (b_scale * fast_sigmoid(bf.x)) : bf.x;
          const float b1 = use_bw_sigmoid ? (b_scale * fast_sigmoid(bf.y)) : bf.y;
          qg_w[p2]  = f32x2_to_bf16x2_u32(qf.x * eg0, qf.y * eg1);
          kg_w[p2]  = f32x2_to_bf16x2_u32(kf.x * fast_exp2(gn0 - g0), kf.y * fast_exp2(gn1 - g1));
          kbg_w[p2] = f32x2_to_bf16x2_u32(kf.x * b0 * eg0, kf.y * b1 * eg1);
        }
        *reinterpret_cast<uint4*>(qg_chunk + static_cast<int64_t>(r) * hv_k_stride + k_i) =
            make_uint4(qg_w[0], qg_w[1], qg_w[2], qg_w[3]);
        *reinterpret_cast<uint4*>(kg_chunk + static_cast<int64_t>(r) * hv_k_stride + k_i) =
            make_uint4(kg_w[0], kg_w[1], kg_w[2], kg_w[3]);
        *reinterpret_cast<uint4*>(s_k32 + s_off) =
            make_uint4(kbg_w[0], kbg_w[1], kbg_w[2], kbg_w[3]);
      } else {
        *reinterpret_cast<uint4*>(s_k32 + s_off) = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      float acc_w[2][4] = {};
      const int w_col_base = wn2 * 16;
      rec_warp_mma_nn<64, 32, 64, 2>(acc_w, s_Akk, s_k32, wm4 * 16, w_col_base, lane);
      __syncthreads();
      rec_store_mma_swz<32, 2>(s_k32, acc_w, wm4 * 16, w_col_base, lane);
      __syncthreads();
      rec_store_swz_64xC_to_gmem<32>(w_chunk + k_off, s_k32, hv_k_stride, valid_rows, k_cols, tid);
      __syncthreads();
    }
  }
}

inline bool rec_check_align16(const void* ptr, int B, int64_t sb, int64_t st, int dim_mult) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return ((addr & 15u) == 0u) && (B == 1 || (sb & 7) == 0) && ((st & 7) == 0) && ((dim_mult & 7) == 0);
}

inline bool rec_check_align8(const void* ptr, int B, int64_t sb, int64_t st, int dim_mult) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return ((addr & 7u) == 0u) && (B == 1 || (sb & 3) == 0) && ((st & 3) == 0) && ((dim_mult & 3) == 0);
}

}  // namespace

void launch_recompute_gate_wy(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* b,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* Akk,
    const __nv_bfloat16* g_org,
    const void* A_log,
    bool a_log_is_fp32,
    const void* dt_bias,
    bool dt_bias_is_fp32,
    __nv_bfloat16* w_wy_out,
    __nv_bfloat16* u_wy_out,
    __nv_bfloat16* qg_out,
    __nv_bfloat16* kg_out,
    float* g_last_out,
    int64_t sb_b,
    int64_t sb_t,
    int64_t sw_b,
    int64_t sw_t,
    int64_t sg_b,
    int64_t sg_t,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    bool use_lower_bound,
    float lower_bound,
    float b_scale,
    bool use_bw_sigmoid,
    bool use_w_sigmoid,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || NT <= 0 || H <= 0 || HV <= 0) {
    return;
  }

  uint32_t flags = 0u;
  if (a_log_is_fp32)         flags |= kRecFlagALogFp32;
  if (dt_bias_is_fp32)       flags |= kRecFlagDtBiasFp32;
  if (dt_bias != nullptr)    flags |= kRecFlagHasDtBias;
  if (use_lower_bound)       flags |= kRecFlagUseLowerBound;
  if (use_bw_sigmoid)        flags |= kRecFlagUseBwSigmoid;
  if (use_w_sigmoid)         flags |= kRecFlagUseWSigmoid;

  uint32_t align_flags = 0u;
  if (rec_check_align16(Akk, B, static_cast<int64_t>(T) * HV * kRecBT, static_cast<int64_t>(HV) * kRecBT, 8)) {
    align_flags |= kRecAlignAkk16;
  }
  if (rec_check_align8(Akk, B, static_cast<int64_t>(T) * HV * kRecBT, static_cast<int64_t>(HV) * kRecBT, 8)) {
    align_flags |= kRecAlignAkk8;
  }
  if (rec_check_align16(v, B, static_cast<int64_t>(T) * HV * V, static_cast<int64_t>(HV) * V, V)) {
    align_flags |= kRecAlignV16;
  }
  if (rec_check_align8(v, B, static_cast<int64_t>(T) * HV * V, static_cast<int64_t>(HV) * V, V)) {
    align_flags |= kRecAlignV8;
  }
  if (rec_check_align16(w_gate, B, sw_b, sw_t, V)) align_flags |= kRecAlignW16;
  if (rec_check_align8(w_gate, B, sw_b, sw_t, V))  align_flags |= kRecAlignW8;
  if (rec_check_align16(g_org, B, sg_b, sg_t, K))  align_flags |= kRecAlignG16;
  if (rec_check_align8(g_org, B, sg_b, sg_t, K))   align_flags |= kRecAlignG8;
  if (rec_check_align16(b, B, sb_b, sb_t, K))      align_flags |= kRecAlignB16;
  if (rec_check_align8(b, B, sb_b, sb_t, K))       align_flags |= kRecAlignB8;
  if (rec_check_align16(q, B, static_cast<int64_t>(T) * H * K, static_cast<int64_t>(H) * K, K)) align_flags |= kRecAlignQ16;
  if (rec_check_align8(q, B, static_cast<int64_t>(T) * H * K, static_cast<int64_t>(H) * K, K))  align_flags |= kRecAlignQ8;
  if (rec_check_align16(k, B, static_cast<int64_t>(T) * H * K, static_cast<int64_t>(H) * K, K)) align_flags |= kRecAlignK16;
  if (rec_check_align8(k, B, static_cast<int64_t>(T) * H * K, static_cast<int64_t>(H) * K, K))  align_flags |= kRecAlignK8;

  const dim3 grid(NT, B * HV);
  const dim3 block(kRecThreads);
  gdn2_recompute_gate_wy_kernel<<<grid, block, 0, stream>>>(
      q, k, v, b, w_gate, Akk, g_org, A_log, dt_bias,
      w_wy_out, u_wy_out, qg_out, kg_out, g_last_out,
      sb_b, sb_t, sw_b, sw_t, sg_b, sg_t,
      B, T, NT, H, HV, K, V,
      lower_bound, b_scale, flags, align_flags);
}

}  // namespace gdn2_cuda
