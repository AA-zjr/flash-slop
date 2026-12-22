#include "mla_landmark_sm120.h"

#include <cmath>

namespace mla_landmark_sm120 {

namespace {

__device__ __forceinline__ float quad_reduce_sum(float v, unsigned quad_mask) {
  v += __shfl_xor_sync(quad_mask, v, 1);
  v += __shfl_xor_sync(quad_mask, v, 2);
  return v;
}

__device__ __forceinline__ float octet_reduce_sum(float v, unsigned octet_mask) {
  v += __shfl_xor_sync(octet_mask, v, 1);
  v += __shfl_xor_sync(octet_mask, v, 2);
  v += __shfl_xor_sync(octet_mask, v, 4);
  return v;
}

__device__ __forceinline__ float warp_octets_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  return v;
}

__device__ __forceinline__ float sum_sq_u4_bf16(uint4 v) {
  const float2 f0 = bf16x2_u32_to_f32x2(v.x);
  const float2 f1 = bf16x2_u32_to_f32x2(v.y);
  const float2 f2 = bf16x2_u32_to_f32x2(v.z);
  const float2 f3 = bf16x2_u32_to_f32x2(v.w);
  float s = f0.x * f0.x + f0.y * f0.y;
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  s = fmaf(f3.y, f3.y, s);
  return s;
}

__device__ __forceinline__ uint4 scale_mul_w_u4_bf16(
    uint4 v,
    float rstd,
    const float* s_w_seg) {
  const float2 f0 = bf16x2_u32_to_f32x2(v.x);
  const float2 f1 = bf16x2_u32_to_f32x2(v.y);
  const float2 f2 = bf16x2_u32_to_f32x2(v.z);
  const float2 f3 = bf16x2_u32_to_f32x2(v.w);
  return make_uint4(
      f32x2_to_bf16x2_u32(f0.x * rstd * s_w_seg[0], f0.y * rstd * s_w_seg[1]),
      f32x2_to_bf16x2_u32(f1.x * rstd * s_w_seg[2], f1.y * rstd * s_w_seg[3]),
      f32x2_to_bf16x2_u32(f2.x * rstd * s_w_seg[4], f2.y * rstd * s_w_seg[5]),
      f32x2_to_bf16x2_u32(f3.x * rstd * s_w_seg[6], f3.y * rstd * s_w_seg[7]));
}

__device__ __forceinline__ float dot_dk_w_x_u4_bf16(
    uint4 dk_u4,
    uint4 x_u4,
    const float* s_w_seg) {
  const float2 d0 = bf16x2_u32_to_f32x2(dk_u4.x);
  const float2 x0 = bf16x2_u32_to_f32x2(x_u4.x);
  float s = (d0.x * s_w_seg[0]) * x0.x + (d0.y * s_w_seg[1]) * x0.y;
  const float2 d1 = bf16x2_u32_to_f32x2(dk_u4.y);
  const float2 x1 = bf16x2_u32_to_f32x2(x_u4.y);
  s = fmaf(d1.x * s_w_seg[2], x1.x, s);
  s = fmaf(d1.y * s_w_seg[3], x1.y, s);
  const float2 d2 = bf16x2_u32_to_f32x2(dk_u4.z);
  const float2 x2 = bf16x2_u32_to_f32x2(x_u4.z);
  s = fmaf(d2.x * s_w_seg[4], x2.x, s);
  s = fmaf(d2.y * s_w_seg[5], x2.y, s);
  const float2 d3 = bf16x2_u32_to_f32x2(dk_u4.w);
  const float2 x3 = bf16x2_u32_to_f32x2(x_u4.w);
  s = fmaf(d3.x * s_w_seg[6], x3.x, s);
  s = fmaf(d3.y * s_w_seg[7], x3.y, s);
  return s;
}

__device__ __forceinline__ uint4 bwd_dx_dw_u4_bf16(
    uint4 dk_u4,
    uint4 x_u4,
    const float* s_w_seg,
    float rs,
    float coeff,
    float (&dw)[8]) {
  const float2 d0 = bf16x2_u32_to_f32x2(dk_u4.x);
  const float2 x0 = bf16x2_u32_to_f32x2(x_u4.x);
  dw[0] = fmaf(d0.x * x0.x, rs, dw[0]);
  dw[1] = fmaf(d0.y * x0.y, rs, dw[1]);
  const uint32_t w0 = f32x2_to_bf16x2_u32(
      rs * (d0.x * s_w_seg[0]) - x0.x * coeff,
      rs * (d0.y * s_w_seg[1]) - x0.y * coeff);

  const float2 d1 = bf16x2_u32_to_f32x2(dk_u4.y);
  const float2 x1 = bf16x2_u32_to_f32x2(x_u4.y);
  dw[2] = fmaf(d1.x * x1.x, rs, dw[2]);
  dw[3] = fmaf(d1.y * x1.y, rs, dw[3]);
  const uint32_t w1 = f32x2_to_bf16x2_u32(
      rs * (d1.x * s_w_seg[2]) - x1.x * coeff,
      rs * (d1.y * s_w_seg[3]) - x1.y * coeff);

  const float2 d2 = bf16x2_u32_to_f32x2(dk_u4.z);
  const float2 x2 = bf16x2_u32_to_f32x2(x_u4.z);
  dw[4] = fmaf(d2.x * x2.x, rs, dw[4]);
  dw[5] = fmaf(d2.y * x2.y, rs, dw[5]);
  const uint32_t w2 = f32x2_to_bf16x2_u32(
      rs * (d2.x * s_w_seg[4]) - x2.x * coeff,
      rs * (d2.y * s_w_seg[5]) - x2.y * coeff);

  const float2 d3 = bf16x2_u32_to_f32x2(dk_u4.w);
  const float2 x3 = bf16x2_u32_to_f32x2(x_u4.w);
  dw[6] = fmaf(d3.x * x3.x, rs, dw[6]);
  dw[7] = fmaf(d3.y * x3.y, rs, dw[7]);
  const uint32_t w3 = f32x2_to_bf16x2_u32(
      rs * (d3.x * s_w_seg[6]) - x3.x * coeff,
      rs * (d3.y * s_w_seg[7]) - x3.y * coeff);

  return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ void bwd_accum_dkr_dw_u4_bf16(
    uint4 dk_u4,
    uint4 x_u4,
    const float* s_w_seg,
    float rs,
    float coeff,
    float (&dw)[8],
    float* dkr_seg) {
  const float2 d0 = bf16x2_u32_to_f32x2(dk_u4.x);
  const float2 x0 = bf16x2_u32_to_f32x2(x_u4.x);
  dw[0] = fmaf(d0.x * x0.x, rs, dw[0]);
  dw[1] = fmaf(d0.y * x0.y, rs, dw[1]);
  dkr_seg[0] += rs * (d0.x * s_w_seg[0]) - x0.x * coeff;
  dkr_seg[1] += rs * (d0.y * s_w_seg[1]) - x0.y * coeff;

  const float2 d1 = bf16x2_u32_to_f32x2(dk_u4.y);
  const float2 x1 = bf16x2_u32_to_f32x2(x_u4.y);
  dw[2] = fmaf(d1.x * x1.x, rs, dw[2]);
  dw[3] = fmaf(d1.y * x1.y, rs, dw[3]);
  dkr_seg[2] += rs * (d1.x * s_w_seg[2]) - x1.x * coeff;
  dkr_seg[3] += rs * (d1.y * s_w_seg[3]) - x1.y * coeff;

  const float2 d2 = bf16x2_u32_to_f32x2(dk_u4.z);
  const float2 x2 = bf16x2_u32_to_f32x2(x_u4.z);
  dw[4] = fmaf(d2.x * x2.x, rs, dw[4]);
  dw[5] = fmaf(d2.y * x2.y, rs, dw[5]);
  dkr_seg[4] += rs * (d2.x * s_w_seg[4]) - x2.x * coeff;
  dkr_seg[5] += rs * (d2.y * s_w_seg[5]) - x2.y * coeff;

  const float2 d3 = bf16x2_u32_to_f32x2(dk_u4.w);
  const float2 x3 = bf16x2_u32_to_f32x2(x_u4.w);
  dw[6] = fmaf(d3.x * x3.x, rs, dw[6]);
  dw[7] = fmaf(d3.y * x3.y, rs, dw[7]);
  dkr_seg[6] += rs * (d3.x * s_w_seg[6]) - x3.x * coeff;
  dkr_seg[7] += rs * (d3.y * s_w_seg[7]) - x3.y * coeff;
}

__device__ __forceinline__ void accum_u4_bf16_to_f32_8(uint4 v, float* dst) {
  const float2 f0 = bf16x2_u32_to_f32x2(v.x);
  dst[0] += f0.x;
  dst[1] += f0.y;
  const float2 f1 = bf16x2_u32_to_f32x2(v.y);
  dst[2] += f1.x;
  dst[3] += f1.y;
  const float2 f2 = bf16x2_u32_to_f32x2(v.z);
  dst[4] += f2.x;
  dst[5] += f2.y;
  const float2 f3 = bf16x2_u32_to_f32x2(v.w);
  dst[6] += f3.x;
  dst[7] += f3.y;
}

__device__ __forceinline__ uint4 pack_f32_ptr8_to_u4_bf16(const float* src) {
  return make_uint4(
      f32x2_to_bf16x2_u32(src[0], src[1]),
      f32x2_to_bf16x2_u32(src[2], src[3]),
      f32x2_to_bf16x2_u32(src[4], src[5]),
      f32x2_to_bf16x2_u32(src[6], src[7]));
}

// ============================================================================
// 1. U-MoLT Pack [k_nope(48), k_rope(16)] + QK-RMSNorm(64) + Contiguous V Split
//    Forward: 4-lane quad per (token, head), 16B uint4 loads/stores, 256 B SMEM (42 regs, 0 stack).
// ============================================================================
template <bool HAS_NORM, bool SAVE_COMPACT, bool W_IS_F32>
__global__ __launch_bounds__(256, 4)
void umolt_pack_kv_qknorm_fwd_kernel(
    const __nv_bfloat16* __restrict__ KV_bshd,
    const __nv_bfloat16* __restrict__ K_rope,
    const void* __restrict__ K_norm_w,
    __nv_bfloat16* __restrict__ K_out,
    __nv_bfloat16* __restrict__ V_out,
    __nv_bfloat16* __restrict__ K_nope_save,
    float* __restrict__ Rstd_out,
    int64_t M,
    int H,
    float eps) {
  __shared__ alignas(16) float s_w[64];

  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (HAS_NORM) {
    if (tid < 64) {
      if constexpr (W_IS_F32) {
        s_w[tid] = reinterpret_cast<const float*>(K_norm_w)[tid];
      } else {
        s_w[tid] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(K_norm_w)[tid]);
      }
    }
    __syncthreads();
  }

  const int quad_in_cta = tid >> 2;
  const int lane_q = tid & 3;
  const int c_seg = lane_q << 4;
  const unsigned quad_mask = 0xfu << ((tid & 31) & ~3);

  const int64_t total_rows = M * static_cast<int64_t>(H);
  const int64_t mh = static_cast<int64_t>(blockIdx.x) * 64 + quad_in_cta;
  if (mh >= total_rows) {
    return;
  }
  const int64_t row = mh / H;
  const int64_t kv_base = mh * 112;
  const int64_t out_base = mh * 64;

  // 1) Contiguous V split: KV[..., 48:112] -> V_out[..., 0:64] (2 x 16B uint4).
  const __nv_bfloat16* v_src = KV_bshd + kv_base + 48 + c_seg;
  __nv_bfloat16* v_dst = V_out + out_base + c_seg;
  const uint4 v0 = *reinterpret_cast<const uint4*>(v_src);
  const uint4 v1 = *reinterpret_cast<const uint4*>(v_src + 8);
  *reinterpret_cast<uint4*>(v_dst) = v0;
  *reinterpret_cast<uint4*>(v_dst + 8) = v1;

  // 2) K = [k_nope (0..47), k_rope (48..63)]
  uint4 k0, k1;
  if (lane_q < 3) {
    const __nv_bfloat16* kn_src = KV_bshd + kv_base + c_seg;
    k0 = *reinterpret_cast<const uint4*>(kn_src);
    k1 = *reinterpret_cast<const uint4*>(kn_src + 8);
    if constexpr (SAVE_COMPACT) {
      __nv_bfloat16* kn_dst = K_nope_save + mh * 48 + c_seg;
      *reinterpret_cast<uint4*>(kn_dst) = k0;
      *reinterpret_cast<uint4*>(kn_dst + 8) = k1;
    }
  } else {
    const __nv_bfloat16* kr_src = K_rope + row * 16;
    k0 = *reinterpret_cast<const uint4*>(kr_src);
    k1 = *reinterpret_cast<const uint4*>(kr_src + 8);
  }

  __nv_bfloat16* k_dst = K_out + out_base + c_seg;
  if constexpr (HAS_NORM) {
    const float ss_part = sum_sq_u4_bf16(k0) + sum_sq_u4_bf16(k1);
    const float ss = quad_reduce_sum(ss_part, quad_mask);
    const float rstd = 1.0f / sqrtf(ss * (1.0f / 64.0f) + eps);
    if constexpr (SAVE_COMPACT) {
      if (lane_q == 0) {
        Rstd_out[mh] = rstd;
      }
    }
    *reinterpret_cast<uint4*>(k_dst) = scale_mul_w_u4_bf16(k0, rstd, &s_w[c_seg]);
    *reinterpret_cast<uint4*>(k_dst + 8) = scale_mul_w_u4_bf16(k1, rstd, &s_w[c_seg + 8]);
  } else {
    *reinterpret_cast<uint4*>(k_dst) = k0;
    *reinterpret_cast<uint4*>(k_dst + 8) = k1;
  }
}

// ============================================================================
// 2. U-MoLT Pack KV + QK-RMSNorm(64) Backward:
//    - 8-lane octet per token row (256 threads = 32 octets/CTA, 8 bf16 = 1 uint4/lane)
//    - Direct dKV [M, H, 112] assembly (16B uint4)
//    - Direct cross-head dK_rope [M, 16] reduction in SMEM (zero dkr_partial / _dkr_reduce!)
//    - Direct CTA-level dW [64] atomicAdd into FP32 DW_out (zero dw_part / 1-CTA reduce!)
//    - <= 64 regs/thread, 0 B STACK, 0 B LOCAL, 4 CTAs/SM = 1024 threads/SM.
// ============================================================================
template <bool HAS_NORM, bool W_IS_F32>
__global__ __launch_bounds__(256, 4)
void umolt_pack_kv_qknorm_bwd_kernel(
    const __nv_bfloat16* __restrict__ DK_out,
    const __nv_bfloat16* __restrict__ DV_out,
    const __nv_bfloat16* __restrict__ K_nope_save,
    const __nv_bfloat16* __restrict__ K_rope,
    const void* __restrict__ K_norm_w,
    const float* __restrict__ Rstd,
    __nv_bfloat16* __restrict__ DKV_out,
    __nv_bfloat16* __restrict__ DKR_out,
    float* __restrict__ DW_out,
    int64_t M,
    int H) {
  __shared__ alignas(16) float s_w[64];
  __shared__ alignas(16) float s_dkr[32][16];
  __shared__ alignas(16) float s_dw[8][64];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int octet_id = tid >> 3;  // 0..31 (32 octets per CTA)
  const int lane_o = tid & 7;     // 0..5 -> k_nope[0..47], 6..7 -> k_rope[0..15]
  const int c_seg = lane_o << 3;
  const unsigned octet_mask = 0xffu << (lane_id & ~7);

  if constexpr (HAS_NORM) {
    if (tid < 64) {
      if constexpr (W_IS_F32) {
        s_w[tid] = reinterpret_cast<const float*>(K_norm_w)[tid];
      } else {
        s_w[tid] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(K_norm_w)[tid]);
      }
    }
    __syncthreads();
  }

  float dw_acc[8];
  if constexpr (HAS_NORM) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dw_acc[i] = 0.0f;
    }
  }

  const int64_t stride_rows = static_cast<int64_t>(gridDim.x) * 32;
#pragma unroll 1
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + octet_id; row < M; row += stride_rows) {
    if (lane_o >= 6) {
      const int r_off = (lane_o - 6) << 3;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_dkr[octet_id][r_off + i] = 0.0f;
      }
    }

#pragma unroll 1
    for (int h = 0; h < H; ++h) {
      const int64_t mh = row * static_cast<int64_t>(H) + h;
      const int64_t in_base = mh * 64 + c_seg;
      const int64_t kv_base = mh * 112;

      // Copy dV [64] -> dKV[..., 48:112] (1 x 16B uint4 per lane)
      *reinterpret_cast<uint4*>(DKV_out + kv_base + 48 + c_seg) =
          *reinterpret_cast<const uint4*>(DV_out + in_base);

      const uint4 dk_u4 = *reinterpret_cast<const uint4*>(DK_out + in_base);

      if constexpr (HAS_NORM) {
        const uint4 x_u4 = (lane_o < 6)
            ? *reinterpret_cast<const uint4*>(K_nope_save + mh * 48 + c_seg)
            : *reinterpret_cast<const uint4*>(K_rope + row * 16 + ((lane_o - 6) << 3));
        const float rs = Rstd[mh];
        const float dot = octet_reduce_sum(dot_dk_w_x_u4_bf16(dk_u4, x_u4, &s_w[c_seg]), octet_mask);
        const float coeff = rs * rs * rs * dot * (1.0f / 64.0f);

        if (lane_o < 6) {
          *reinterpret_cast<uint4*>(DKV_out + kv_base + c_seg) =
              bwd_dx_dw_u4_bf16(dk_u4, x_u4, &s_w[c_seg], rs, coeff, dw_acc);
        } else {
          const int r_off = (lane_o - 6) << 3;
          bwd_accum_dkr_dw_u4_bf16(dk_u4, x_u4, &s_w[c_seg], rs, coeff, dw_acc, &s_dkr[octet_id][r_off]);
        }
      } else {
        if (lane_o < 6) {
          *reinterpret_cast<uint4*>(DKV_out + kv_base + c_seg) = dk_u4;
        } else {
          const int r_off = (lane_o - 6) << 3;
          accum_u4_bf16_to_f32_8(dk_u4, &s_dkr[octet_id][r_off]);
        }
      }
    }

    if (lane_o >= 6) {
      const int r_off = (lane_o - 6) << 3;
      *reinterpret_cast<uint4*>(DKR_out + row * 16 + r_off) =
          pack_f32_ptr8_to_u4_bf16(&s_dkr[octet_id][r_off]);
    }
  }

  // All 256 threads are 100% converged here for CTA-level dW reduction!
  if constexpr (HAS_NORM) {
    if (DW_out != nullptr) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w_sum = warp_octets_reduce_sum(dw_acc[i]);
        if ((lane_id >> 3) == 0) {
          s_dw[warp_id][c_seg + i] = w_sum;
        }
      }
      __syncthreads();
      if (tid < 64) {
        const float cta_sum =
            (s_dw[0][tid] + s_dw[1][tid]) +
            (s_dw[2][tid] + s_dw[3][tid]) +
            (s_dw[4][tid] + s_dw[5][tid]) +
            (s_dw[6][tid] + s_dw[7][tid]);
        atomicAdd(&DW_out[tid], cta_sum);
      }
    }
  }
}

// ============================================================================
// 3. Fast D=64 QK-RMSNorm Forward & Backward (for U-MoLT q_qk_norm [B,T,H,64])
//    Eliminates TE rmsnorm_bwd_general + rmsnorm_bwd_finalize_general overhead!
// ============================================================================
template <bool W_IS_F32, bool SAVE_RSTD>
__global__ __launch_bounds__(256, 4)
void umolt_rmsnorm64_fwd_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ Rstd_out,
    int64_t N_rows,
    float eps) {
  __shared__ alignas(16) float s_w[64];

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 64) {
    if constexpr (W_IS_F32) {
      s_w[tid] = reinterpret_cast<const float*>(W)[tid];
    } else {
      s_w[tid] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(W)[tid]);
    }
  }
  __syncthreads();

  const int quad_in_cta = tid >> 2;
  const int lane_q = tid & 3;
  const int c_seg = lane_q << 4;
  const unsigned quad_mask = 0xfu << ((tid & 31) & ~3);

  const int64_t row = static_cast<int64_t>(blockIdx.x) * 64 + quad_in_cta;
  if (row >= N_rows) {
    return;
  }
  const int64_t off = row * 64 + c_seg;
  const uint4 x0 = *reinterpret_cast<const uint4*>(X + off);
  const uint4 x1 = *reinterpret_cast<const uint4*>(X + off + 8);
  const float ss_part = sum_sq_u4_bf16(x0) + sum_sq_u4_bf16(x1);
  const float ss = quad_reduce_sum(ss_part, quad_mask);
  const float rstd = 1.0f / sqrtf(ss * (1.0f / 64.0f) + eps);
  if constexpr (SAVE_RSTD) {
    if (lane_q == 0) {
      Rstd_out[row] = rstd;
    }
  }
  *reinterpret_cast<uint4*>(Y + off) = scale_mul_w_u4_bf16(x0, rstd, &s_w[c_seg]);
  *reinterpret_cast<uint4*>(Y + off + 8) = scale_mul_w_u4_bf16(x1, rstd, &s_w[c_seg + 8]);
}

template <bool W_IS_F32>
__global__ __launch_bounds__(256, 4)
void umolt_rmsnorm64_bwd_kernel(
    const __nv_bfloat16* __restrict__ DY,
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ W,
    const float* __restrict__ Rstd,
    __nv_bfloat16* __restrict__ DX,
    float* __restrict__ DW_out,
    int64_t N_rows) {
  __shared__ alignas(16) float s_w[64];
  __shared__ alignas(16) float s_dw[8][64];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int octet_id = tid >> 3;  // 0..31 (32 octets per CTA)
  const int lane_o = tid & 7;
  const int c_seg = lane_o << 3;
  const unsigned octet_mask = 0xffu << (lane_id & ~7);

  if (tid < 64) {
    if constexpr (W_IS_F32) {
      s_w[tid] = reinterpret_cast<const float*>(W)[tid];
    } else {
      s_w[tid] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(W)[tid]);
    }
  }
  __syncthreads();

  float dw_acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dw_acc[i] = 0.0f;
  }

  const int64_t stride_rows = static_cast<int64_t>(gridDim.x) * 32;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + octet_id; row < N_rows; row += stride_rows) {
    const int64_t off = row * 64 + c_seg;
    const uint4 dy_u4 = *reinterpret_cast<const uint4*>(DY + off);
    const uint4 x_u4 = *reinterpret_cast<const uint4*>(X + off);
    const float rs = Rstd[row];
    const float dot = octet_reduce_sum(dot_dk_w_x_u4_bf16(dy_u4, x_u4, &s_w[c_seg]), octet_mask);
    const float coeff = rs * rs * rs * dot * (1.0f / 64.0f);

    *reinterpret_cast<uint4*>(DX + off) =
        bwd_dx_dw_u4_bf16(dy_u4, x_u4, &s_w[c_seg], rs, coeff, dw_acc);
  }

  if (DW_out != nullptr) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float w_sum = warp_octets_reduce_sum(dw_acc[i]);
      if ((lane_id >> 3) == 0) {
        s_dw[warp_id][c_seg + i] = w_sum;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const float cta_sum =
          (s_dw[0][tid] + s_dw[1][tid]) +
          (s_dw[2][tid] + s_dw[3][tid]) +
          (s_dw[4][tid] + s_dw[5][tid]) +
          (s_dw[6][tid] + s_dw[7][tid]);
      atomicAdd(&DW_out[tid], cta_sum);
    }
  }
}

}  // namespace

cudaError_t launch_umolt_pack_kv_qknorm_fwd(
    const __nv_bfloat16* KV_bshd,
    const __nv_bfloat16* K_rope,
    const void* K_norm_w,
    __nv_bfloat16* K_out,
    __nv_bfloat16* V_out,
    __nv_bfloat16* K_nope_save,
    float* Rstd_out,
    int64_t M,
    int H,
    float eps,
    bool has_norm,
    bool save_compact,
    bool w_is_f32,
    cudaStream_t stream) {
  if (M <= 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t total_rows = M * static_cast<int64_t>(H);
  const unsigned int grid_x = static_cast<unsigned int>((total_rows + 63) / 64);
  dim3 grid(grid_x, 1u, 1u);
  dim3 block(256u, 1u, 1u);

  if (!has_norm) {
    umolt_pack_kv_qknorm_fwd_kernel<false, false, true><<<grid, block, 0, stream>>>(
        KV_bshd, K_rope, nullptr, K_out, V_out, nullptr, nullptr, M, H, eps);
  } else if (save_compact) {
    if (w_is_f32) {
      umolt_pack_kv_qknorm_fwd_kernel<true, true, true><<<grid, block, 0, stream>>>(
          KV_bshd, K_rope, K_norm_w, K_out, V_out, K_nope_save, Rstd_out, M, H, eps);
    } else {
      umolt_pack_kv_qknorm_fwd_kernel<true, true, false><<<grid, block, 0, stream>>>(
          KV_bshd, K_rope, K_norm_w, K_out, V_out, K_nope_save, Rstd_out, M, H, eps);
    }
  } else {
    if (w_is_f32) {
      umolt_pack_kv_qknorm_fwd_kernel<true, false, true><<<grid, block, 0, stream>>>(
          KV_bshd, K_rope, K_norm_w, K_out, V_out, nullptr, nullptr, M, H, eps);
    } else {
      umolt_pack_kv_qknorm_fwd_kernel<true, false, false><<<grid, block, 0, stream>>>(
          KV_bshd, K_rope, K_norm_w, K_out, V_out, nullptr, nullptr, M, H, eps);
    }
  }
  return cudaGetLastError();
}

cudaError_t launch_umolt_pack_kv_qknorm_bwd(
    const __nv_bfloat16* DK_out,
    const __nv_bfloat16* DV_out,
    const __nv_bfloat16* K_nope_save,
    const __nv_bfloat16* K_rope,
    const void* K_norm_w,
    const float* Rstd,
    __nv_bfloat16* DKV_out,
    __nv_bfloat16* DKR_out,
    float* DW_out,
    int64_t M,
    int H,
    bool has_norm,
    bool w_is_f32,
    cudaStream_t stream) {
  if (M <= 0 || H <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t max_blocks = (M + 31) / 32;
  const unsigned int grid_x = static_cast<unsigned int>(max_blocks < 340 ? max_blocks : 340);
  dim3 grid(grid_x, 1u, 1u);
  dim3 block(256u, 1u, 1u);

  if (!has_norm) {
    umolt_pack_kv_qknorm_bwd_kernel<false, true><<<grid, block, 0, stream>>>(
        DK_out, DV_out, nullptr, K_rope, nullptr, nullptr, DKV_out, DKR_out, nullptr, M, H);
  } else if (w_is_f32) {
    umolt_pack_kv_qknorm_bwd_kernel<true, true><<<grid, block, 0, stream>>>(
        DK_out, DV_out, K_nope_save, K_rope, K_norm_w, Rstd, DKV_out, DKR_out, DW_out, M, H);
  } else {
    umolt_pack_kv_qknorm_bwd_kernel<true, false><<<grid, block, 0, stream>>>(
        DK_out, DV_out, K_nope_save, K_rope, K_norm_w, Rstd, DKV_out, DKR_out, DW_out, M, H);
  }
  return cudaGetLastError();
}

cudaError_t launch_umolt_rmsnorm64_fwd(
    const __nv_bfloat16* X,
    const void* W,
    __nv_bfloat16* Y,
    float* Rstd_out,
    int64_t N_rows,
    float eps,
    bool save_rstd,
    bool w_is_f32,
    cudaStream_t stream) {
  if (N_rows <= 0) {
    return cudaErrorInvalidValue;
  }
  const unsigned int grid_x = static_cast<unsigned int>((N_rows + 63) / 64);
  dim3 grid(grid_x, 1u, 1u);
  dim3 block(256u, 1u, 1u);

  if (save_rstd) {
    if (w_is_f32) {
      umolt_rmsnorm64_fwd_kernel<true, true><<<grid, block, 0, stream>>>(
          X, W, Y, Rstd_out, N_rows, eps);
    } else {
      umolt_rmsnorm64_fwd_kernel<false, true><<<grid, block, 0, stream>>>(
          X, W, Y, Rstd_out, N_rows, eps);
    }
  } else {
    if (w_is_f32) {
      umolt_rmsnorm64_fwd_kernel<true, false><<<grid, block, 0, stream>>>(
          X, W, Y, nullptr, N_rows, eps);
    } else {
      umolt_rmsnorm64_fwd_kernel<false, false><<<grid, block, 0, stream>>>(
          X, W, Y, nullptr, N_rows, eps);
    }
  }
  return cudaGetLastError();
}

cudaError_t launch_umolt_rmsnorm64_bwd(
    const __nv_bfloat16* DY,
    const __nv_bfloat16* X,
    const void* W,
    const float* Rstd,
    __nv_bfloat16* DX,
    float* DW_out,
    int64_t N_rows,
    bool w_is_f32,
    cudaStream_t stream) {
  if (N_rows <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t max_blocks = (N_rows + 31) / 32;
  const unsigned int grid_x = static_cast<unsigned int>(max_blocks < 512 ? max_blocks : 512);
  dim3 grid(grid_x, 1u, 1u);
  dim3 block(256u, 1u, 1u);

  if (w_is_f32) {
    umolt_rmsnorm64_bwd_kernel<true><<<grid, block, 0, stream>>>(
        DY, X, W, Rstd, DX, DW_out, N_rows);
  } else {
    umolt_rmsnorm64_bwd_kernel<false><<<grid, block, 0, stream>>>(
        DY, X, W, Rstd, DX, DW_out, N_rows);
  }
  return cudaGetLastError();
}

}  // namespace mla_landmark_sm120
