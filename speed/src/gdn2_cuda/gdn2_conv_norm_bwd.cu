#include "gdn2_cuda_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace gdn2_cuda {

namespace {

constexpr int kConvBD = 128;         // 32 lanes * 4 channels/lane
constexpr int kConvG = 256;          // 8 sliding 32-token windows per CTA
constexpr int kConvStepRows = 32;    // 8 warps * 4 consecutive rows/warp
constexpr int kConvNSteps = kConvG / kConvStepRows;  // 8
constexpr int kConvThreads = 256;    // 8 warps
constexpr float kFp8E5M2Max = 57344.0f;
constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ float load_param_f32(const void* ptr, int idx, bool is_fp32) {
  if (is_fp32) {
    return static_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

// Compute dpre for one row `r_dpre` (with x rows at `r_x .. r_x+3`) purely in warp registers:
//   - 32 lanes * 4 channels/lane = 128 channels (BD=128).
//   - When is_qk=true and K_DIM=64: lanes 0..15 reduce Head 0, lanes 16..31 reduce Head 1
//     simultaneously in 4 __shfl_xor_sync ops (ZERO SMEM, ZERO __syncthreads!).
//   - When is_qk=true and K_DIM=128: all 32 lanes reduce 1 head in 5 __shfl_xor_sync ops.
template <int K_DIM>
__device__ __forceinline__ void compute_dpre_row_warp(
    const __nv_bfloat16 (&s_x)[38][kConvBD],
    float (&s_dpre)[35][kConvBD],
    const __nv_bfloat16* __restrict__ dy_row_ptr,
    bool valid_row,
    int r_x,
    int r_dpre,
    bool is_qk,
    const float w0[4],
    const float w1[4],
    const float w2[4],
    const float w3[4],
    const float b[4],
    float eps,
    int lane) {
  const int c0 = lane * 4;
  float u[4];
  float dsilu[4];
  float dy[4];

  if (valid_row) {
    // Load 4 BF16s from dy_row_ptr via 64-bit uint2 (32 lanes * 8B = 256B coalesced)
    const uint2 dy_raw = *reinterpret_cast<const uint2*>(dy_row_ptr + c0);
    const __nv_bfloat16* dy_bf = reinterpret_cast<const __nv_bfloat16*>(&dy_raw);

    const uint2 x0_raw = *reinterpret_cast<const uint2*>(&s_x[r_x + 0][c0]);
    const uint2 x1_raw = *reinterpret_cast<const uint2*>(&s_x[r_x + 1][c0]);
    const uint2 x2_raw = *reinterpret_cast<const uint2*>(&s_x[r_x + 2][c0]);
    const uint2 x3_raw = *reinterpret_cast<const uint2*>(&s_x[r_x + 3][c0]);
    const __nv_bfloat16* x0_bf = reinterpret_cast<const __nv_bfloat16*>(&x0_raw);
    const __nv_bfloat16* x1_bf = reinterpret_cast<const __nv_bfloat16*>(&x1_raw);
    const __nv_bfloat16* x2_bf = reinterpret_cast<const __nv_bfloat16*>(&x2_raw);
    const __nv_bfloat16* x3_bf = reinterpret_cast<const __nv_bfloat16*>(&x3_raw);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dy[j] = __bfloat162float(dy_bf[j]);
      float z = b[j];
      z = fmaf(w0[j], __bfloat162float(x0_bf[j]), z);
      z = fmaf(w1[j], __bfloat162float(x1_bf[j]), z);
      z = fmaf(w2[j], __bfloat162float(x2_bf[j]), z);
      z = fmaf(w3[j], __bfloat162float(x3_bf[j]), z);
      const float sig = fast_sigmoid(z);
      u[j] = z * sig;
      dsilu[j] = sig * (1.0f + z * (1.0f - sig));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dy[j] = 0.0f;
      u[j] = 0.0f;
      dsilu[j] = 0.0f;
    }
  }

  float dp[4];
  if (is_qk) {
    float ss = 0.0f;
    float dt = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ss = fmaf(u[j], u[j], ss);
      dt = fmaf(dy[j], u[j], dt);
    }
    if constexpr (K_DIM == 64) {
      // Half-warp reduction: lanes 0..15 and 16..31 reduce independently!
#pragma unroll
      for (int delta = 8; delta >= 1; delta >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, delta);
        dt += __shfl_xor_sync(0xffffffffu, dt, delta);
      }
    } else {
      // Full-warp reduction for K_DIM == 128
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, delta);
        dt += __shfl_xor_sync(0xffffffffu, dt, delta);
      }
    }
    const float rs = rsqrtf(ss + eps);
    const float c3 = rs * rs * rs * dt;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dp[j] = valid_row ? ((rs * dy[j] - u[j] * c3) * dsilu[j]) : 0.0f;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dp[j] = valid_row ? (dy[j] * dsilu[j]) : 0.0f;
    }
  }

  *reinterpret_cast<float4*>(&s_dpre[r_dpre][c0]) = make_float4(dp[0], dp[1], dp[2], dp[3]);
}

// Pure CUDA fused QKV ShortConv1d(W=4) + SiLU + QK-L2Norm backward kernel.
// Resources:
//   - 256 threads (8 warps), 31.0 KiB SMEM (<= 32 KiB -> 3 CTAs/SM = 50% occ on sm_89/sm_120!)
//   - ZERO SMEM bank conflicts on s_x, s_dpre, and XOR-swizzled s_e5_u32
//   - Direct warp-shuffle L2Norm (0 barriers inside L2Norm!)
//   - Native PTX cvt.rn.satfinite.e5m2x2.f32 + 100% coalesced row (128B) & col (32B) stores
//   - Direct L2 atomicAdd for dweight & dbias (eliminates 6.25 MiB partials + 2 ATen .sum() launches)
constexpr uint32_t kConvFlagWeightFp32 = 1u << 0;
constexpr uint32_t kConvFlagBiasFp32   = 1u << 1;
constexpr uint32_t kConvFlagHasPrefix  = 1u << 2;
constexpr uint32_t kConvFlagHasBias    = 1u << 3;
constexpr uint32_t kConvFlagHasDx      = 1u << 4;
constexpr uint32_t kConvFlagHasDw      = 1u << 5;
constexpr uint32_t kConvFlagHasDb      = 1u << 6;
constexpr uint32_t kConvFlagXAlign16   = 1u << 7;
constexpr uint32_t kConvFlagXAlign8    = 1u << 8;
constexpr uint32_t kConvFlagPreAlign8  = 1u << 9;

template <
    int K_DIM,
    bool FP8_OUT,
    bool FP8_COLWISE,
    bool FP8_IS_E4M3 = false>
__global__ __launch_bounds__(kConvThreads, (FP8_OUT && FP8_COLWISE) ? 2 : 3) void gdn2_conv_silu_l2norm_w4_bwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ prefix,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    const __nv_bfloat16* __restrict__ dq,
    const __nv_bfloat16* __restrict__ dk,
    const __nv_bfloat16* __restrict__ dv,
    __nv_bfloat16* __restrict__ dx_bf16,
    uint8_t* __restrict__ dx_row_e5m2,
    uint8_t* __restrict__ dx_col_e5m2,
    const float* __restrict__ fp8_scale,
    float* __restrict__ fp8_amax,
    float* __restrict__ dweight_f32,
    float* __restrict__ dbias_f32,
    int64_t x_stride_b,
    int64_t x_stride_t,
    int64_t pre_stride_b,
    int64_t pre_stride_t,
    int B,
    int T,
    int C,
    int qk_dim,
    int v_dim,
    int h_blk,
    int n_groups,
    float eps,
    uint32_t flags) {
  const bool weight_is_fp32 = (flags & kConvFlagWeightFp32) != 0u;
  const bool bias_is_fp32   = (flags & kConvFlagBiasFp32) != 0u;
  const bool has_prefix     = (flags & kConvFlagHasPrefix) != 0u;
  const bool has_bias       = (flags & kConvFlagHasBias) != 0u;
  const bool has_dx         = (flags & kConvFlagHasDx) != 0u;
  const bool has_dw         = (flags & kConvFlagHasDw) != 0u;
  const bool has_db         = (flags & kConvFlagHasDb) != 0u;
  const bool x_align16      = (flags & kConvFlagXAlign16) != 0u;
  const bool x_align8       = (flags & kConvFlagXAlign8) != 0u;
  const bool pre_align8     = (flags & kConvFlagPreAlign8) != 0u;
  // Exact 31.0 KiB SMEM budget (<= 32 KiB -> 3 CTAs/SM on SM89/SM120, 6 CTAs/SM on SM90):
  //   s_x:       38 * 128 * 2 =  9,728 B
  //   s_dpre:    35 * 128 * 4 = 17,920 B
  //   s_e5_u32:  32 *  32 * 4 =  4,096 B (only allocated when FP8_OUT && FP8_COLWISE; else 16 B)
  //   Total:     31,744 B (31.0 KiB) in FP8 colwise, 27,664 B (27.0 KiB) in BF16 / row-only!
  alignas(16) __shared__ __nv_bfloat16 s_x[38][kConvBD];
  alignas(16) __shared__ float s_dpre[35][kConvBD];
  alignas(16) __shared__ uint32_t s_e5_u32[FP8_OUT && FP8_COLWISE ? 32 : 1][FP8_OUT && FP8_COLWISE ? 32 : 4];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;   // 0..7
  const int lane = tid & 31;      // 0..31 -> owns 4 contiguous channels c0..c0+3
  const int c0 = lane * 4;

  const int i_bg = blockIdx.x;
  const int i_b = i_bg / n_groups;
  const int i_g = i_bg % n_groups;
  const int i_sh = blockIdx.y;
  const int t_cta = i_g * kConvG;
  const int ch_base = i_sh * kConvBD;

  const bool is_q = (i_sh < h_blk);
  const bool is_k = (!is_q) && (i_sh < 2 * h_blk);
  const bool is_qk = is_q || is_k;

  const __nv_bfloat16* __restrict__ dy_base = nullptr;
  int dy_stride_t = 0;
  int dy_col_off = 0;
  if (is_q) {
    dy_base = dq + static_cast<int64_t>(i_b) * T * qk_dim;
    dy_stride_t = qk_dim;
    dy_col_off = i_sh * kConvBD;
  } else if (is_k) {
    dy_base = dk + static_cast<int64_t>(i_b) * T * qk_dim;
    dy_stride_t = qk_dim;
    dy_col_off = (i_sh - h_blk) * kConvBD;
  } else {
    dy_base = dv + static_cast<int64_t>(i_b) * T * v_dim;
    dy_stride_t = v_dim;
    dy_col_off = (i_sh - 2 * h_blk) * kConvBD;
  }

  const __nv_bfloat16* __restrict__ x_batch = x + static_cast<int64_t>(i_b) * x_stride_b + ch_base;
  const __nv_bfloat16* __restrict__ pre_batch =
      has_prefix ? (prefix + static_cast<int64_t>(i_b) * pre_stride_b + ch_base) : nullptr;

  // Keep per-lane weights (4x4) and bias (4) in registers (20 regs, 0 SMEM!)
  float w0[4], w1[4], w2[4], w3[4], b_reg[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int ch = ch_base + c0 + j;
    w0[j] = load_param_f32(weight, ch * 4 + 0, weight_is_fp32);
    w1[j] = load_param_f32(weight, ch * 4 + 1, weight_is_fp32);
    w2[j] = load_param_f32(weight, ch * 4 + 2, weight_is_fp32);
    w3[j] = load_param_f32(weight, ch * 4 + 3, weight_is_fp32);
    b_reg[j] = has_bias ? load_param_f32(bias, ch, bias_is_fp32) : 0.0f;
  }

  float acc_dw0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_dw1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_dw2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_dw3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float local_amax = 0.0f;
  const float sc_v = FP8_OUT ? fp8_scale[0] : 1.0f;

  // ==========================================================================
  // Pre-loop: prime s_x[0..5] (tokens t_cta - 3 .. t_cta + 2) & s_dpre[0..2]
  //   Only 2 barriers total (vs 6 in TileLang)!
  // ==========================================================================
  if (warp_id < 6) {
    const int r = warp_id;
    const int src_t = t_cta + r - 3;
    if (src_t >= 0) {
      if (src_t < T) {
        const __nv_bfloat16* src = x_batch + static_cast<int64_t>(src_t) * x_stride_t + c0;
        if (x_align8) {
          *reinterpret_cast<uint2*>(&s_x[r][c0]) = *reinterpret_cast<const uint2*>(src);
        } else {
          s_x[r][c0 + 0] = src[0];
          s_x[r][c0 + 1] = src[1];
          s_x[r][c0 + 2] = src[2];
          s_x[r][c0 + 3] = src[3];
        }
      } else {
        *reinterpret_cast<uint2*>(&s_x[r][c0]) = make_uint2(0u, 0u);
      }
    } else if (has_prefix) {
      const __nv_bfloat16* psrc = pre_batch + static_cast<int64_t>(src_t + 3) * pre_stride_t + c0;
      if (pre_align8) {
        *reinterpret_cast<uint2*>(&s_x[r][c0]) = *reinterpret_cast<const uint2*>(psrc);
      } else {
        s_x[r][c0 + 0] = psrc[0];
        s_x[r][c0 + 1] = psrc[1];
        s_x[r][c0 + 2] = psrc[2];
        s_x[r][c0 + 3] = psrc[3];
      }
    } else {
      *reinterpret_cast<uint2*>(&s_x[r][c0]) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  if (warp_id < 3) {
    const int r = warp_id;
    const int t_row = t_cta + r;
    const bool valid_p = (t_row < T);
    const __nv_bfloat16* dy_ptr =
        valid_p ? (dy_base + static_cast<int64_t>(t_row) * dy_stride_t + dy_col_off) : nullptr;
    compute_dpre_row_warp<K_DIM>(
        s_x, s_dpre, dy_ptr, valid_p, r, r, is_qk, w0, w1, w2, w3, b_reg, eps, lane);
  }
  __syncthreads();

  // ==========================================================================
  // Main loop: 8 sliding 32-token windows (256 tokens/CTA)
  // ==========================================================================
  for (int step = 0; step < kConvNSteps; ++step) {
    const int t_step = t_cta + step * kConvStepRows;
    if (t_step >= T) {
      break;
    }

    // 1. Coalesced load of 32 new x rows -> s_x[6..37] (tokens t_step+3 .. t_step+34).
    //    Fast path (16B-aligned contiguous or strided slice): 2x cp.async.cg.16.
    //    General strided path (8B-aligned uint2 or 2B scalar): zero-copy with full coalescing.
    if (x_align16) {
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int idx16 = pass * kConvThreads + tid;  // 0..511 (16B chunks in 32x128 bf16)
        const int r = idx16 >> 4;                     // 0..31
        const int col8 = (idx16 & 15) << 3;           // 0, 8, ..., 120
        const int t_row = t_step + 3 + r;
        const bool pred = (t_row < T);
        cp_async_cg_16_pred(
            &s_x[6 + r][col8],
            x_batch + static_cast<int64_t>(t_row) * x_stride_t + col8,
            pred);
      }
      cp_async_commit();
      cp_async_wait_all();
    } else {
      const int r_base_x = warp_id * 4;
#pragma unroll
      for (int dr = 0; dr < 4; ++dr) {
        const int r = r_base_x + dr;
        const int t_row = t_step + 3 + r;
        if (t_row < T) {
          const __nv_bfloat16* src = x_batch + static_cast<int64_t>(t_row) * x_stride_t + c0;
          if (x_align8) {
            *reinterpret_cast<uint2*>(&s_x[6 + r][c0]) = *reinterpret_cast<const uint2*>(src);
          } else {
            s_x[6 + r][c0 + 0] = src[0];
            s_x[6 + r][c0 + 1] = src[1];
            s_x[6 + r][c0 + 2] = src[2];
            s_x[6 + r][c0 + 3] = src[3];
          }
        } else {
          *reinterpret_cast<uint2*>(&s_x[6 + r][c0]) = make_uint2(0u, 0u);
        }
      }
    }
    __syncthreads();

    // 2. Compute s_dpre[3..34] in registers (each warp handles 4 consecutive rows).
    //    Zero SMEM reduction, zero extra barriers!
    const int r_base = warp_id * 4;
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int r = r_base + dr;
      const int t_row = t_step + 3 + r;
      const bool valid_r = (t_row < T);
      const __nv_bfloat16* dy_ptr =
          valid_r ? (dy_base + static_cast<int64_t>(t_row) * dy_stride_t + dy_col_off) : nullptr;
      compute_dpre_row_warp<K_DIM>(
          s_x, s_dpre, dy_ptr, valid_r, r + 3, r + 3, is_qk, w0, w1, w2, w3, b_reg, eps, lane);
    }
    __syncthreads();

    // 3. Emit dx (BF16 or FP8 E5M2 row + in-register 4x4 transpose -> s_e5_u32) + accum dw/db
    uint32_t row_e5[4];
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int rr = r_base + dr;
      const int t_out = t_step + rr;
      const float4 dp0 = *reinterpret_cast<const float4*>(&s_dpre[rr + 0][c0]);
      const float dp_arr[4] = {dp0.x, dp0.y, dp0.z, dp0.w};

      if (t_out < T) {
        if (has_db) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc_db[j] += dp_arr[j];
          }
        }
        if (has_dw) {
          const uint2 x0_raw = *reinterpret_cast<const uint2*>(&s_x[rr + 0][c0]);
          const uint2 x1_raw = *reinterpret_cast<const uint2*>(&s_x[rr + 1][c0]);
          const uint2 x2_raw = *reinterpret_cast<const uint2*>(&s_x[rr + 2][c0]);
          const uint2 x3_raw = *reinterpret_cast<const uint2*>(&s_x[rr + 3][c0]);
          const __nv_bfloat16* x0_bf = reinterpret_cast<const __nv_bfloat16*>(&x0_raw);
          const __nv_bfloat16* x1_bf = reinterpret_cast<const __nv_bfloat16*>(&x1_raw);
          const __nv_bfloat16* x2_bf = reinterpret_cast<const __nv_bfloat16*>(&x2_raw);
          const __nv_bfloat16* x3_bf = reinterpret_cast<const __nv_bfloat16*>(&x3_raw);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc_dw0[j] = fmaf(dp_arr[j], __bfloat162float(x0_bf[j]), acc_dw0[j]);
            acc_dw1[j] = fmaf(dp_arr[j], __bfloat162float(x1_bf[j]), acc_dw1[j]);
            acc_dw2[j] = fmaf(dp_arr[j], __bfloat162float(x2_bf[j]), acc_dw2[j]);
            acc_dw3[j] = fmaf(dp_arr[j], __bfloat162float(x3_bf[j]), acc_dw3[j]);
          }
        }
      }

      if (has_dx) {
        if (t_out < T) {
          const float4 dp1 = *reinterpret_cast<const float4*>(&s_dpre[rr + 1][c0]);
          const float4 dp2 = *reinterpret_cast<const float4*>(&s_dpre[rr + 2][c0]);
          const float4 dp3 = *reinterpret_cast<const float4*>(&s_dpre[rr + 3][c0]);
          const float dp1_a[4] = {dp1.x, dp1.y, dp1.z, dp1.w};
          const float dp2_a[4] = {dp2.x, dp2.y, dp2.z, dp2.w};
          const float dp3_a[4] = {dp3.x, dp3.y, dp3.z, dp3.w};

          float dx_f[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float v = dp_arr[j] * w3[j];
            v = fmaf(dp1_a[j], w2[j], v);
            v = fmaf(dp2_a[j], w1[j], v);
            v = fmaf(dp3_a[j], w0[j], v);
            dx_f[j] = v;
          }

          if constexpr (FP8_OUT) {
            constexpr float kFp8Max = FP8_IS_E4M3 ? kFp8E4M3Max : kFp8E5M2Max;
            float q_in[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              // Match Wave 27 BF16-rounded amax & scaling boundary before FP8 quantization
              const float bf_v = __bfloat162float(__float2bfloat16(dx_f[j]));
              local_amax = fmaxf(local_amax, fabsf(bf_v));
              q_in[j] = fmaxf(fminf(bf_v * sc_v, kFp8Max), -kFp8Max);
            }
            const uint32_t e5_packed = FP8_IS_E4M3
                                           ? f32x4_to_e4m3x4_u32(q_in[0], q_in[1], q_in[2], q_in[3])
                                           : f32x4_to_e5m2x4_u32(q_in[0], q_in[1], q_in[2], q_in[3]);
            // Coalesced 128B warp store (32 lanes * 4B = 128B full cache line!)
            const int64_t row_off = (static_cast<int64_t>(i_b) * T + t_out) * C + ch_base + c0;
            *reinterpret_cast<uint32_t*>(dx_row_e5m2 + row_off) = e5_packed;
            row_e5[dr] = e5_packed;
          } else {
            uint2 bf_out;
            bf_out.x = f32x2_to_bf16x2_u32(dx_f[0], dx_f[1]);
            bf_out.y = f32x2_to_bf16x2_u32(dx_f[2], dx_f[3]);
            const int64_t row_off = (static_cast<int64_t>(i_b) * T + t_out) * C + ch_base + c0;
            *reinterpret_cast<uint2*>(dx_bf16 + row_off) = bf_out;
          }
        } else if constexpr (FP8_OUT) {
          row_e5[dr] = 0u;
        }
      }
    }

    // 3b. In-register 4x4 byte transpose -> 0-bank-conflict s_e5_u32 -> coalesced 32B sector dx_col!
    if constexpr (FP8_OUT && FP8_COLWISE) {
      if (has_dx) {
      // Transpose 4x4 bytes in two halves (lo then hi) to stay <= 80 regs with 0 stack on sm_120a!
      {
        const uint32_t t01_lo = __byte_perm(row_e5[0], row_e5[1], 0x5140u);
        const uint32_t t23_lo = __byte_perm(row_e5[2], row_e5[3], 0x5140u);
        s_e5_u32[lane][(warp_id * 4 + 0) ^ lane] = __byte_perm(t01_lo, t23_lo, 0x5410u);
        s_e5_u32[lane][(warp_id * 4 + 1) ^ lane] = __byte_perm(t01_lo, t23_lo, 0x7632u);
      }
      {
        const uint32_t t01_hi = __byte_perm(row_e5[0], row_e5[1], 0x7362u);
        const uint32_t t23_hi = __byte_perm(row_e5[2], row_e5[3], 0x7362u);
        s_e5_u32[lane][(warp_id * 4 + 2) ^ lane] = __byte_perm(t01_hi, t23_hi, 0x5410u);
        s_e5_u32[lane][(warp_id * 4 + 3) ^ lane] = __byte_perm(t01_hi, t23_hi, 0x7632u);
      }
      __syncthreads();

      // Emit 128 channels x 8 uint32_t (= 32 contiguous bytes/channel = 1 full sector)
      // 4 passes of 32 channels: keep pass unrolled=1 so 64-bit dst pointers stay <= 80 regs on sm_120a!
      const int64_t M_total = static_cast<int64_t>(B) * T;
      const int64_t t_col_base = static_cast<int64_t>(i_b) * T + t_step;
      const int w_out = lane & 7;         // 0..7 (4-row group -> 32B contiguous sector)
      const int j_out = (lane >> 3) & 3;  // 0..3 (channel within 4-ch lane group)
      const int t_chunk = t_step + w_out * 4;
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const int src_lane = pass * 8 + warp_id;  // 0..31
        const int ch_global = ch_base + src_lane * 4 + j_out;
        const uint32_t packed = s_e5_u32[src_lane][(w_out * 4 + j_out) ^ src_lane];
        uint8_t* dst =
            dx_col_e5m2 + static_cast<int64_t>(ch_global) * M_total + t_col_base + w_out * 4;
        if ((t_chunk + 4 <= T) && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
          *reinterpret_cast<uint32_t*>(dst) = packed;
        } else if (t_chunk < T) {
          const int rem = min(4, T - t_chunk);
          if (rem >= 1) dst[0] = static_cast<uint8_t>(packed & 0xffu);
          if (rem >= 2) dst[1] = static_cast<uint8_t>((packed >> 8) & 0xffu);
          if (rem >= 3) dst[2] = static_cast<uint8_t>((packed >> 16) & 0xffu);
          if (rem >= 4) dst[3] = static_cast<uint8_t>((packed >> 24) & 0xffu);
        }
      }
      }
    }

    // 4. Slide non-overlapping halo rows into s_x[0..5] and s_dpre[0..2]
    if (step + 1 < kConvNSteps && (t_step + kConvStepRows) < T) {
      if (!(has_dx && FP8_OUT && FP8_COLWISE)) {
        __syncthreads();
      }
      if (warp_id < 6) {
        *reinterpret_cast<uint2*>(&s_x[warp_id][c0]) =
            *reinterpret_cast<const uint2*>(&s_x[32 + warp_id][c0]);
      }
      if (warp_id < 3) {
        *reinterpret_cast<float4*>(&s_dpre[warp_id][c0]) =
            *reinterpret_cast<const float4*>(&s_dpre[32 + warp_id][c0]);
      }
      __syncthreads();
    }
  }

  // ==========================================================================
  // Epilogue 1: Warp-shuffle CTA amax -> 1 global atomicMax (zero SMEM conflict!)
  // ==========================================================================
  if constexpr (FP8_OUT) {
    if (has_dx) {
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, delta));
      }
      __syncthreads();
      if (lane == 0) {
        s_dpre[0][warp_id] = local_amax;
      }
      __syncthreads();
      if (tid == 0) {
        float cta_amax = s_dpre[0][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
          cta_amax = fmaxf(cta_amax, s_dpre[0][w]);
        }
        atomic_max_nonneg_f32(fp8_amax, cta_amax);
      }
    }
  }

  // ==========================================================================
  // Epilogue 2: Reduce 8 warps -> 1 in s_dpre & emit direct L2 atomicAdd into
  //   dweight_f32 [C, 4] and dbias_f32 [C] (eliminates 6.25 MiB partials + 2 .sum()s!)
  // ==========================================================================
  if (has_db) {
    __syncthreads();
    *reinterpret_cast<float4*>(&s_dpre[warp_id][c0]) =
        make_float4(acc_db[0], acc_db[1], acc_db[2], acc_db[3]);
    __syncthreads();
    if (tid < kConvBD) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += s_dpre[w][tid];
      }
      atomicAdd(dbias_f32 + ch_base + tid, sum);
    }
  }

  if (has_dw) {
    __syncthreads();
    // Stage 4 taps x 8 warps = 32 rows in s_dpre[0..31][0..127] (fits inside 35 rows!)
    *reinterpret_cast<float4*>(&s_dpre[0 * 8 + warp_id][c0]) =
        make_float4(acc_dw0[0], acc_dw0[1], acc_dw0[2], acc_dw0[3]);
    *reinterpret_cast<float4*>(&s_dpre[1 * 8 + warp_id][c0]) =
        make_float4(acc_dw1[0], acc_dw1[1], acc_dw1[2], acc_dw1[3]);
    *reinterpret_cast<float4*>(&s_dpre[2 * 8 + warp_id][c0]) =
        make_float4(acc_dw2[0], acc_dw2[1], acc_dw2[2], acc_dw2[3]);
    *reinterpret_cast<float4*>(&s_dpre[3 * 8 + warp_id][c0]) =
        make_float4(acc_dw3[0], acc_dw3[1], acc_dw3[2], acc_dw3[3]);
    __syncthreads();

    // 256 threads reduce 512 (channel, tap) entries in 2 iterations -> direct L2 atomicAdd!
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * kConvThreads + tid;  // 0..511
      const int ch_loc = idx >> 2;             // 0..127
      const int tap = idx & 3;                 // 0..3
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += s_dpre[tap * 8 + w][ch_loc];
      }
      atomicAdd(dweight_f32 + (ch_base + ch_loc) * 4 + tap, sum);
    }
  }
}

template <int K_DIM, bool FP8_OUT, bool FP8_COLWISE, bool FP8_IS_E4M3 = false>
void dispatch_conv_bwd_flags(
    const __nv_bfloat16* x,
    const __nv_bfloat16* prefix,
    const void* weight,
    bool weight_is_fp32,
    const void* bias,
    bool bias_is_fp32,
    const __nv_bfloat16* dq,
    const __nv_bfloat16* dk,
    const __nv_bfloat16* dv,
    __nv_bfloat16* dx_bf16,
    uint8_t* dx_row_e5m2,
    uint8_t* dx_col_e5m2,
    const float* fp8_scale,
    float* fp8_amax,
    float* dweight_f32,
    float* dbias_f32,
    int64_t x_stride_b,
    int64_t x_stride_t,
    int64_t pre_stride_b,
    int64_t pre_stride_t,
    int B,
    int T,
    int C,
    int H,
    int HV,
    int V,
    float eps,
    cudaStream_t stream) {
  const int qk_dim = H * K_DIM;
  const int v_dim = HV * V;
  const int h_blk = qk_dim / kConvBD;
  const int grid_heads = C / kConvBD;
  const int n_groups = (T + kConvG - 1) / kConvG;
  const dim3 grid(B * n_groups, grid_heads);
  const dim3 block(kConvThreads);

  const bool has_pre = (prefix != nullptr);
  const bool has_bias = (bias != nullptr);
  const bool has_dx = FP8_OUT ? (dx_row_e5m2 != nullptr) : (dx_bf16 != nullptr);
  const bool has_dw = (dweight_f32 != nullptr);
  const bool has_db = (dbias_f32 != nullptr);
  const uintptr_t x_addr = reinterpret_cast<uintptr_t>(x);
  const bool x_align16 =
      ((x_addr & 15u) == 0u) && (B == 1 || (x_stride_b & 7) == 0) && ((x_stride_t & 7) == 0);
  const bool x_align8 =
      ((x_addr & 7u) == 0u) && (B == 1 || (x_stride_b & 3) == 0) && ((x_stride_t & 3) == 0);
  const uintptr_t pre_addr = reinterpret_cast<uintptr_t>(prefix);
  const bool pre_align8 =
      has_pre && ((pre_addr & 7u) == 0u) && (B == 1 || (pre_stride_b & 3) == 0) && ((pre_stride_t & 3) == 0);

  uint32_t flags = 0u;
  if (weight_is_fp32) flags |= kConvFlagWeightFp32;
  if (bias_is_fp32)   flags |= kConvFlagBiasFp32;
  if (has_pre)        flags |= kConvFlagHasPrefix;
  if (has_bias)       flags |= kConvFlagHasBias;
  if (has_dx)         flags |= kConvFlagHasDx;
  if (has_dw)         flags |= kConvFlagHasDw;
  if (has_db)         flags |= kConvFlagHasDb;
  if (x_align16)      flags |= kConvFlagXAlign16;
  if (x_align8)       flags |= kConvFlagXAlign8;
  if (pre_align8)     flags |= kConvFlagPreAlign8;

  gdn2_conv_silu_l2norm_w4_bwd_kernel<K_DIM, FP8_OUT, FP8_COLWISE, FP8_IS_E4M3><<<grid, block, 0, stream>>>(
      x, prefix, weight, bias, dq, dk, dv,
      dx_bf16, dx_row_e5m2, dx_col_e5m2, fp8_scale, fp8_amax,
      dweight_f32, dbias_f32,
      x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
      B, T, C, qk_dim, v_dim, h_blk, n_groups, eps, flags);
}

}  // namespace

void launch_conv_silu_l2norm_w4_bwd_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* prefix,
    const void* weight,
    bool weight_is_fp32,
    const void* bias,
    bool bias_is_fp32,
    const __nv_bfloat16* dq,
    const __nv_bfloat16* dk,
    const __nv_bfloat16* dv,
    __nv_bfloat16* dx,
    float* dweight_f32,
    float* dbias_f32,
    int64_t x_stride_b,
    int64_t x_stride_t,
    int64_t pre_stride_b,
    int64_t pre_stride_t,
    int B,
    int T,
    int C,
    int H,
    int HV,
    int K,
    int V,
    float eps,
    cudaStream_t stream) {
  if (K == 64) {
    dispatch_conv_bwd_flags<64, false, false>(
        x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
        dx, nullptr, nullptr, nullptr, nullptr, dweight_f32, dbias_f32,
        x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
        B, T, C, H, HV, V, eps, stream);
  } else {
    dispatch_conv_bwd_flags<128, false, false>(
        x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
        dx, nullptr, nullptr, nullptr, nullptr, dweight_f32, dbias_f32,
        x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
        B, T, C, H, HV, V, eps, stream);
  }
}

void launch_conv_silu_l2norm_w4_bwd_e5m2(
    const __nv_bfloat16* x,
    const __nv_bfloat16* prefix,
    const void* weight,
    bool weight_is_fp32,
    const void* bias,
    bool bias_is_fp32,
    const __nv_bfloat16* dq,
    const __nv_bfloat16* dk,
    const __nv_bfloat16* dv,
    uint8_t* dx_row_e5m2,
    uint8_t* dx_col_e5m2,
    const float* fp8_scale,
    float* fp8_amax,
    float* dweight_f32,
    float* dbias_f32,
    int64_t x_stride_b,
    int64_t x_stride_t,
    int64_t pre_stride_b,
    int64_t pre_stride_t,
    int B,
    int T,
    int C,
    int H,
    int HV,
    int K,
    int V,
    float eps,
    bool fp8_is_e4m3,
    cudaStream_t stream) {
  const bool need_col = (dx_col_e5m2 != nullptr);
  if (fp8_is_e4m3) {
    if (K == 64) {
      if (need_col) {
        dispatch_conv_bwd_flags<64, true, true, true>(
            x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
            nullptr, dx_row_e5m2, dx_col_e5m2, fp8_scale, fp8_amax, dweight_f32, dbias_f32,
            x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
            B, T, C, H, HV, V, eps, stream);
      } else {
        dispatch_conv_bwd_flags<64, true, false, true>(
            x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
            nullptr, dx_row_e5m2, nullptr, fp8_scale, fp8_amax, dweight_f32, dbias_f32,
            x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
            B, T, C, H, HV, V, eps, stream);
      }
    } else {
      if (need_col) {
        dispatch_conv_bwd_flags<128, true, true, true>(
            x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
            nullptr, dx_row_e5m2, dx_col_e5m2, fp8_scale, fp8_amax, dweight_f32, dbias_f32,
            x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
            B, T, C, H, HV, V, eps, stream);
      } else {
        dispatch_conv_bwd_flags<128, true, false, true>(
            x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
            nullptr, dx_row_e5m2, nullptr, fp8_scale, fp8_amax, dweight_f32, dbias_f32,
            x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
            B, T, C, H, HV, V, eps, stream);
      }
    }
    return;
  }
  if (K == 64) {
    if (need_col) {
      dispatch_conv_bwd_flags<64, true, true, false>(
          x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
          nullptr, dx_row_e5m2, dx_col_e5m2, fp8_scale, fp8_amax, dweight_f32, dbias_f32,
          x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
          B, T, C, H, HV, V, eps, stream);
    } else {
      dispatch_conv_bwd_flags<64, true, false, false>(
          x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
          nullptr, dx_row_e5m2, nullptr, fp8_scale, fp8_amax, dweight_f32, dbias_f32,
          x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
          B, T, C, H, HV, V, eps, stream);
    }
  } else {
    if (need_col) {
      dispatch_conv_bwd_flags<128, true, true, false>(
          x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
          nullptr, dx_row_e5m2, dx_col_e5m2, fp8_scale, fp8_amax, dweight_f32, dbias_f32,
          x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
          B, T, C, H, HV, V, eps, stream);
    } else {
      dispatch_conv_bwd_flags<128, true, false, false>(
          x, prefix, weight, weight_is_fp32, bias, bias_is_fp32, dq, dk, dv,
          nullptr, dx_row_e5m2, nullptr, fp8_scale, fp8_amax, dweight_f32, dbias_f32,
          x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
          B, T, C, H, HV, V, eps, stream);
    }
  }
}

}  // namespace gdn2_cuda
