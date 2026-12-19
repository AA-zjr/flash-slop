#include "gdn2_cuda_common.cuh"

#include <cuda_bf16.h>

namespace gdn2_cuda {

namespace {

constexpr int kConvFwdBT = 64;
constexpr int kConvFwdBD = 128;       // 32 lanes * 4 channels/lane
constexpr int kConvFwdThreads = 256;  // 8 warps

constexpr uint32_t kConvFwdFlagWeightFp32 = 1u << 0;
constexpr uint32_t kConvFwdFlagBiasFp32   = 1u << 1;
constexpr uint32_t kConvFwdFlagHasPrefix  = 1u << 2;
constexpr uint32_t kConvFwdFlagHasBias    = 1u << 3;
constexpr uint32_t kConvFwdFlagXAlign16   = 1u << 4;
constexpr uint32_t kConvFwdFlagXAlign8    = 1u << 5;
constexpr uint32_t kConvFwdFlagPreAlign8  = 1u << 6;

__device__ __forceinline__ float load_fwd_param_f32(
    const void* ptr,
    int idx,
    bool is_fp32) {
  if (is_fp32) {
    return static_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ uint2 load_x_or_zero_u2(
    const __nv_bfloat16* ptr,
    bool align8) {
  if (align8) {
    return *reinterpret_cast<const uint2*>(ptr);
  }
  return make_uint2(
      pack_bf16x2(ptr[0], ptr[1]),
      pack_bf16x2(ptr[2], ptr[3]));
}

// Pure CUDA fused QKV ShortConv1d(W=4) + SiLU + QK-L2Norm forward kernel.
// Resources:
//   - 256 threads (8 warps), __launch_bounds__(256, 3)
//   - 17,408 B static SMEM (17.0 KiB <= 31,744 B -> cuobjdump <= 18.0 KiB <= 32 KiB)
//   - 4 passes of 256 threads for 16B-aligned x cp.async.cg.16, plus 8B uint2 & 2B scalar tiers
//   - Zero-copy strided x and prefix support (stride(2) == 1)
//   - Warp-shuffle QK L2Norm (0 SMEM, 0 extra barriers; only 1 __syncthreads() in kernel)
//   - Zero &local_var for clean CUDA 12.9 SROA (STACK: 0, LOCAL: 0, 0 spills)
template <int K_DIM>
__global__ __launch_bounds__(kConvFwdThreads, 3) void gdn2_conv_silu_l2norm_w4_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ prefix,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t x_stride_b,
    int64_t x_stride_t,
    int64_t pre_stride_b,
    int64_t pre_stride_t,
    int B,
    int T,
    int qk_dim,
    int v_dim,
    int h_blk,
    int n_t_blocks,
    float eps,
    uint32_t flags) {
  const bool weight_is_fp32 = (flags & kConvFwdFlagWeightFp32) != 0u;
  const bool bias_is_fp32   = (flags & kConvFwdFlagBiasFp32) != 0u;
  const bool has_prefix     = (flags & kConvFwdFlagHasPrefix) != 0u;
  const bool has_bias       = (flags & kConvFwdFlagHasBias) != 0u;
  const bool x_align16      = (flags & kConvFwdFlagXAlign16) != 0u;
  const bool x_align8       = (flags & kConvFwdFlagXAlign8) != 0u;
  const bool pre_align8     = (flags & kConvFwdFlagPreAlign8) != 0u;

  // 68 * 128 * 2 = 17,408 B (17.0 KiB <= 31,744 B)
  alignas(16) __shared__ __nv_bfloat16 s_x[68][kConvFwdBD];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;   // 0..7
  const int lane = tid & 31;      // 0..31 -> 4 contiguous channels c0..c0+3
  const int c0 = lane * 4;

  const int i_bt = blockIdx.x;
  const int i_b = i_bt / n_t_blocks;
  const int i_t = i_bt % n_t_blocks;
  const int t_cta = i_t * kConvFwdBT;

  const int i_sh = blockIdx.y;
  const int ch_base = i_sh * kConvFwdBD;

  const bool is_q = (i_sh < h_blk);
  const bool is_k = (!is_q) && (i_sh < 2 * h_blk);
  const bool is_qk = is_q || is_k;

  __nv_bfloat16* __restrict__ out_base = nullptr;
  int64_t out_stride_t = 0;
  int out_col_off = 0;
  if (is_q) {
    out_stride_t = static_cast<int64_t>(qk_dim);
    out_base = q_out + static_cast<int64_t>(i_b) * T * out_stride_t;
    out_col_off = i_sh * kConvFwdBD;
  } else if (is_k) {
    out_stride_t = static_cast<int64_t>(qk_dim);
    out_base = k_out + static_cast<int64_t>(i_b) * T * out_stride_t;
    out_col_off = (i_sh - h_blk) * kConvFwdBD;
  } else {
    out_stride_t = static_cast<int64_t>(v_dim);
    out_base = v_out + static_cast<int64_t>(i_b) * T * out_stride_t;
    out_col_off = (i_sh - 2 * h_blk) * kConvFwdBD;
  }

  const __nv_bfloat16* __restrict__ x_batch =
      x + static_cast<int64_t>(i_b) * x_stride_b + ch_base;
  const __nv_bfloat16* __restrict__ pre_batch =
      has_prefix ? (prefix + static_cast<int64_t>(i_b) * pre_stride_b + ch_base) : nullptr;

  // 1. Load 64 main rows -> s_x[3..66] (4 passes of 256 threads for 16B cp.async)
  if (x_align16) {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int idx16 = pass * kConvFwdThreads + tid;  // 0..1023 (16B chunks in 64x128 bf16)
      const int r = idx16 >> 4;                        // 0..63
      const int col8 = (idx16 & 15) << 3;              // 0, 8, ..., 120
      const int t_row = t_cta + r;
      const bool pred = (t_row < T);
      const __nv_bfloat16* src_ptr =
          pred ? (x_batch + static_cast<int64_t>(t_row) * x_stride_t + col8) : x_batch;
      cp_async_cg_16_pred(&s_x[3 + r][col8], src_ptr, pred);
    }
    cp_async_commit();
  } else {
    const int r_base_x = warp_id * 8;
#pragma unroll
    for (int dr = 0; dr < 8; ++dr) {
      const int r = r_base_x + dr;
      const int t_row = t_cta + r;
      if (t_row < T) {
        const __nv_bfloat16* src = x_batch + static_cast<int64_t>(t_row) * x_stride_t + c0;
        *reinterpret_cast<uint2*>(&s_x[3 + r][c0]) = load_x_or_zero_u2(src, x_align8);
      } else {
        *reinterpret_cast<uint2*>(&s_x[3 + r][c0]) = make_uint2(0u, 0u);
      }
    }
  }

  // 2. Load 3 halo rows -> s_x[0..2] (warp 0..2 while cp.async is in flight)
  if (warp_id < 3) {
    const int r = warp_id;
    const int src_t = t_cta + r - 3;
    if (src_t >= 0) {
      if (src_t < T) {
        const __nv_bfloat16* src = x_batch + static_cast<int64_t>(src_t) * x_stride_t + c0;
        *reinterpret_cast<uint2*>(&s_x[r][c0]) = load_x_or_zero_u2(src, x_align8);
      } else {
        *reinterpret_cast<uint2*>(&s_x[r][c0]) = make_uint2(0u, 0u);
      }
    } else if (has_prefix) {
      const __nv_bfloat16* psrc =
          pre_batch + static_cast<int64_t>(src_t + 3) * pre_stride_t + c0;
      *reinterpret_cast<uint2*>(&s_x[r][c0]) = load_x_or_zero_u2(psrc, pre_align8);
    } else {
      *reinterpret_cast<uint2*>(&s_x[r][c0]) = make_uint2(0u, 0u);
    }
  }

  // 3. Load per-lane weights (4x4) and bias (4) into FP32 registers while cp.async runs
  float w0[4], w1[4], w2[4], w3[4], b_reg[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int ch = ch_base + c0 + j;
    w0[j] = load_fwd_param_f32(weight, ch * 4 + 0, weight_is_fp32);
    w1[j] = load_fwd_param_f32(weight, ch * 4 + 1, weight_is_fp32);
    w2[j] = load_fwd_param_f32(weight, ch * 4 + 2, weight_is_fp32);
    w3[j] = load_fwd_param_f32(weight, ch * 4 + 3, weight_is_fp32);
    b_reg[j] = has_bias ? load_fwd_param_f32(bias, ch, bias_is_fp32) : 0.0f;
  }

  if (x_align16) {
    cp_async_wait_all();
  }
  __syncthreads();  // Single CTA barrier in the entire kernel

  // 4. Sliding 8-row per-warp conv(W=4) + SiLU + warp-shuffle QK L2Norm + coalesced uint2 store
  const int r_base = warp_id * 8;
  float x0_0, x0_1, x0_2, x0_3;
  float x1_0, x1_1, x1_2, x1_3;
  float x2_0, x2_1, x2_2, x2_3;
  {
    const uint2 r0 = *reinterpret_cast<const uint2*>(&s_x[r_base + 0][c0]);
    const float2 a0 = bf16x2_u32_to_f32x2(r0.x);
    const float2 b0 = bf16x2_u32_to_f32x2(r0.y);
    x0_0 = a0.x;
    x0_1 = a0.y;
    x0_2 = b0.x;
    x0_3 = b0.y;

    const uint2 r1 = *reinterpret_cast<const uint2*>(&s_x[r_base + 1][c0]);
    const float2 a1 = bf16x2_u32_to_f32x2(r1.x);
    const float2 b1 = bf16x2_u32_to_f32x2(r1.y);
    x1_0 = a1.x;
    x1_1 = a1.y;
    x1_2 = b1.x;
    x1_3 = b1.y;

    const uint2 r2 = *reinterpret_cast<const uint2*>(&s_x[r_base + 2][c0]);
    const float2 a2 = bf16x2_u32_to_f32x2(r2.x);
    const float2 b2 = bf16x2_u32_to_f32x2(r2.y);
    x2_0 = a2.x;
    x2_1 = a2.y;
    x2_2 = b2.x;
    x2_3 = b2.y;
  }

#pragma unroll
  for (int dr = 0; dr < 8; ++dr) {
    const int t_out = t_cta + r_base + dr;
    const uint2 r3 = *reinterpret_cast<const uint2*>(&s_x[r_base + dr + 3][c0]);
    const float2 a3 = bf16x2_u32_to_f32x2(r3.x);
    const float2 b3 = bf16x2_u32_to_f32x2(r3.y);
    const float x3_0 = a3.x;
    const float x3_1 = a3.y;
    const float x3_2 = b3.x;
    const float x3_3 = b3.y;

    if (t_out < T) {
      float z0 = fmaf(w3[0], x3_0, fmaf(w2[0], x2_0, fmaf(w1[0], x1_0, fmaf(w0[0], x0_0, b_reg[0]))));
      float z1 = fmaf(w3[1], x3_1, fmaf(w2[1], x2_1, fmaf(w1[1], x1_1, fmaf(w0[1], x0_1, b_reg[1]))));
      float z2 = fmaf(w3[2], x3_2, fmaf(w2[2], x2_2, fmaf(w1[2], x1_2, fmaf(w0[2], x0_2, b_reg[2]))));
      float z3 = fmaf(w3[3], x3_3, fmaf(w2[3], x2_3, fmaf(w1[3], x1_3, fmaf(w0[3], x0_3, b_reg[3]))));

      float u0 = z0 * fast_sigmoid(z0);
      float u1 = z1 * fast_sigmoid(z1);
      float u2 = z2 * fast_sigmoid(z2);
      float u3 = z3 * fast_sigmoid(z3);

      if (is_qk) {
        float ss = fmaf(u3, u3, fmaf(u2, u2, fmaf(u1, u1, u0 * u0)));
        if constexpr (K_DIM == 64) {
#pragma unroll
          for (int delta = 8; delta >= 1; delta >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, delta);
          }
        } else {
#pragma unroll
          for (int delta = 16; delta >= 1; delta >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, delta);
          }
        }
        const float rstd = rsqrtf(ss + eps);
        u0 *= rstd;
        u1 *= rstd;
        u2 *= rstd;
        u3 *= rstd;
      }

      const int64_t out_off = static_cast<int64_t>(t_out) * out_stride_t + out_col_off + c0;
      *reinterpret_cast<uint2*>(out_base + out_off) = make_uint2(
          f32x2_to_bf16x2_u32(u0, u1),
          f32x2_to_bf16x2_u32(u2, u3));
    }

    x0_0 = x1_0; x0_1 = x1_1; x0_2 = x1_2; x0_3 = x1_3;
    x1_0 = x2_0; x1_1 = x2_1; x1_2 = x2_2; x1_3 = x2_3;
    x2_0 = x3_0; x2_1 = x3_1; x2_2 = x3_2; x2_3 = x3_3;
  }
}

template <int K_DIM>
void dispatch_conv_fwd(
    const __nv_bfloat16* x,
    const __nv_bfloat16* prefix,
    const void* weight,
    bool weight_is_fp32,
    const void* bias,
    bool bias_is_fp32,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int64_t x_stride_b,
    int64_t x_stride_t,
    int64_t pre_stride_b,
    int64_t pre_stride_t,
    int B,
    int T,
    int C,
    int num_heads,
    int num_v_heads,
    int head_v_dim,
    float eps,
    cudaStream_t stream) {
  const int qk_dim = num_heads * K_DIM;
  const int v_dim = num_v_heads * head_v_dim;
  const int h_blk = qk_dim / kConvFwdBD;
  const int grid_heads = C / kConvFwdBD;
  const int n_t_blocks = (T + kConvFwdBT - 1) / kConvFwdBT;
  const dim3 grid(B * n_t_blocks, grid_heads);
  const dim3 block(kConvFwdThreads);

  const bool has_pre = (prefix != nullptr);
  const bool has_bias = (bias != nullptr);
  const uintptr_t x_addr = reinterpret_cast<uintptr_t>(x);
  const bool x_align16 =
      ((x_addr & 15u) == 0u) && (B == 1 || (x_stride_b & 7) == 0) && ((x_stride_t & 7) == 0);
  const bool x_align8 =
      ((x_addr & 7u) == 0u) && (B == 1 || (x_stride_b & 3) == 0) && ((x_stride_t & 3) == 0);
  const uintptr_t pre_addr = reinterpret_cast<uintptr_t>(prefix);
  const bool pre_align8 =
      has_pre && ((pre_addr & 7u) == 0u) && (B == 1 || (pre_stride_b & 3) == 0) && ((pre_stride_t & 3) == 0);

  uint32_t flags = 0u;
  if (weight_is_fp32) flags |= kConvFwdFlagWeightFp32;
  if (bias_is_fp32)   flags |= kConvFwdFlagBiasFp32;
  if (has_pre)        flags |= kConvFwdFlagHasPrefix;
  if (has_bias)       flags |= kConvFwdFlagHasBias;
  if (x_align16)      flags |= kConvFwdFlagXAlign16;
  if (x_align8)       flags |= kConvFwdFlagXAlign8;
  if (pre_align8)     flags |= kConvFwdFlagPreAlign8;

  gdn2_conv_silu_l2norm_w4_fwd_kernel<K_DIM><<<grid, block, 0, stream>>>(
      x, prefix, weight, bias, q_out, k_out, v_out,
      x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
      B, T, qk_dim, v_dim, h_blk, n_t_blocks, eps, flags);
}

}  // namespace

void launch_conv_silu_l2norm_w4_fwd_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* prefix,
    const void* weight,
    bool weight_is_fp32,
    const void* bias,
    bool bias_is_fp32,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int64_t x_stride_b,
    int64_t x_stride_t,
    int64_t pre_stride_b,
    int64_t pre_stride_t,
    int B,
    int T,
    int C,
    int num_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    float eps,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || C <= 0) {
    return;
  }
  if (head_k_dim == 64) {
    dispatch_conv_fwd<64>(
        x, prefix, weight, weight_is_fp32, bias, bias_is_fp32,
        q_out, k_out, v_out,
        x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
        B, T, C, num_heads, num_v_heads, head_v_dim, eps, stream);
  } else {
    dispatch_conv_fwd<128>(
        x, prefix, weight, weight_is_fp32, bias, bias_is_fp32,
        q_out, k_out, v_out,
        x_stride_b, x_stride_t, pre_stride_b, pre_stride_t,
        B, T, C, num_heads, num_v_heads, head_v_dim, eps, stream);
  }
}

}  // namespace gdn2_cuda
