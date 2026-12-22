#include "mla_landmark_sm120.h"

#include <cmath>

namespace mla_landmark_sm120 {

namespace {

constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float octet_reduce_sum(float v, unsigned octet_mask) {
  v += __shfl_xor_sync(octet_mask, v, 1);
  v += __shfl_xor_sync(octet_mask, v, 2);
  v += __shfl_xor_sync(octet_mask, v, 4);
  return v;
}

__device__ __forceinline__ float dot_u4_bf16_u4_bf16(uint4 a, uint4 b) {
  const float2 a0 = bf16x2_u32_to_f32x2(a.x);
  const float2 b0 = bf16x2_u32_to_f32x2(b.x);
  float s = a0.x * b0.x + a0.y * b0.y;
  const float2 a1 = bf16x2_u32_to_f32x2(a.y);
  const float2 b1 = bf16x2_u32_to_f32x2(b.y);
  s = fmaf(a1.x, b1.x, s);
  s = fmaf(a1.y, b1.y, s);
  const float2 a2 = bf16x2_u32_to_f32x2(a.z);
  const float2 b2 = bf16x2_u32_to_f32x2(b.z);
  s = fmaf(a2.x, b2.x, s);
  s = fmaf(a2.y, b2.y, s);
  const float2 a3 = bf16x2_u32_to_f32x2(a.w);
  const float2 b3 = bf16x2_u32_to_f32x2(b.w);
  s = fmaf(a3.x, b3.x, s);
  s = fmaf(a3.y, b3.y, s);
  return s;
}

__device__ __forceinline__ void fma_scaled_u4_bf16(
    float (&acc)[8],
    uint4 v,
    float scale) {
  const float2 f0 = bf16x2_u32_to_f32x2(v.x);
  acc[0] = fmaf(f0.x, scale, acc[0]);
  acc[1] = fmaf(f0.y, scale, acc[1]);
  const float2 f1 = bf16x2_u32_to_f32x2(v.y);
  acc[2] = fmaf(f1.x, scale, acc[2]);
  acc[3] = fmaf(f1.y, scale, acc[3]);
  const float2 f2 = bf16x2_u32_to_f32x2(v.z);
  acc[4] = fmaf(f2.x, scale, acc[4]);
  acc[5] = fmaf(f2.y, scale, acc[5]);
  const float2 f3 = bf16x2_u32_to_f32x2(v.w);
  acc[6] = fmaf(f3.x, scale, acc[6]);
  acc[7] = fmaf(f3.y, scale, acc[7]);
}

__device__ __forceinline__ void rescale_fma_u4_bf16(
    float (&acc)[8],
    float keep,
    uint4 v,
    float add) {
  const float2 f0 = bf16x2_u32_to_f32x2(v.x);
  acc[0] = fmaf(acc[0], keep, add * f0.x);
  acc[1] = fmaf(acc[1], keep, add * f0.y);
  const float2 f1 = bf16x2_u32_to_f32x2(v.y);
  acc[2] = fmaf(acc[2], keep, add * f1.x);
  acc[3] = fmaf(acc[3], keep, add * f1.y);
  const float2 f2 = bf16x2_u32_to_f32x2(v.z);
  acc[4] = fmaf(acc[4], keep, add * f2.x);
  acc[5] = fmaf(acc[5], keep, add * f2.y);
  const float2 f3 = bf16x2_u32_to_f32x2(v.w);
  acc[6] = fmaf(acc[6], keep, add * f3.x);
  acc[7] = fmaf(acc[7], keep, add * f3.y);
}

__device__ __forceinline__ uint4 pack_scaled_f32_8_to_u4_bf16(
    const float (&acc)[8],
    float inv_acc) {
  return make_uint4(
      f32x2_to_bf16x2_u32(acc[0] * inv_acc, acc[1] * inv_acc),
      f32x2_to_bf16x2_u32(acc[2] * inv_acc, acc[3] * inv_acc),
      f32x2_to_bf16x2_u32(acc[4] * inv_acc, acc[5] * inv_acc),
      f32x2_to_bf16x2_u32(acc[6] * inv_acc, acc[7] * inv_acc));
}

__device__ __forceinline__ uint4 add_scaled_u4_bf16(
    uint4 base_u4,
    const float (&acc)[8],
    float scale) {
  const float2 f0 = bf16x2_u32_to_f32x2(base_u4.x);
  const uint32_t w0 = f32x2_to_bf16x2_u32(fmaf(acc[0], scale, f0.x), fmaf(acc[1], scale, f0.y));
  const float2 f1 = bf16x2_u32_to_f32x2(base_u4.y);
  const uint32_t w1 = f32x2_to_bf16x2_u32(fmaf(acc[2], scale, f1.x), fmaf(acc[3], scale, f1.y));
  const float2 f2 = bf16x2_u32_to_f32x2(base_u4.z);
  const uint32_t w2 = f32x2_to_bf16x2_u32(fmaf(acc[4], scale, f2.x), fmaf(acc[5], scale, f2.y));
  const float2 f3 = bf16x2_u32_to_f32x2(base_u4.w);
  const uint32_t w3 = f32x2_to_bf16x2_u32(fmaf(acc[6], scale, f3.x), fmaf(acc[7], scale, f3.y));
  return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ uint32_t scale_pair_opt_accum2_bf16(
    uint32_t src_w,
    float coeff,
    bool has_a,
    uint32_t a_w,
    bool has_b,
    uint32_t b_w) {
  const float2 s = bf16x2_u32_to_f32x2(src_w);
  float r0 = s.x * coeff;
  float r1 = s.y * coeff;
  if (has_a) {
    const float2 a = bf16x2_u32_to_f32x2(a_w);
    r0 += a.x;
    r1 += a.y;
  }
  if (has_b) {
    const float2 b = bf16x2_u32_to_f32x2(b_w);
    r0 += b.x;
    r1 += b.y;
  }
  return f32x2_to_bf16x2_u32(r0, r1);
}

__device__ __forceinline__ uint4 scale_u4_opt_accum2_bf16(
    uint4 src_u4,
    float coeff,
    const __nv_bfloat16* acc1_ptr,
    const __nv_bfloat16* acc2_ptr) {
  const bool has_a = (acc1_ptr != nullptr);
  const bool has_b = (acc2_ptr != nullptr);
  uint4 a = make_uint4(0u, 0u, 0u, 0u);
  uint4 b = make_uint4(0u, 0u, 0u, 0u);
  if (has_a) {
    a = *reinterpret_cast<const uint4*>(acc1_ptr);
  }
  if (has_b) {
    b = *reinterpret_cast<const uint4*>(acc2_ptr);
  }
  return make_uint4(
      scale_pair_opt_accum2_bf16(src_u4.x, coeff, has_a, a.x, has_b, b.x),
      scale_pair_opt_accum2_bf16(src_u4.y, coeff, has_a, a.y, has_b, b.y),
      scale_pair_opt_accum2_bf16(src_u4.z, coeff, has_a, a.z, has_b, b.z),
      scale_pair_opt_accum2_bf16(src_u4.w, coeff, has_a, a.w, has_b, b.w));
}

template <bool LSE_IS_LOG2>
__device__ __forceinline__ void fwd_merge_slot(
    uint4 qv,
    const __nv_bfloat16* k_ptr,
    const __nv_bfloat16* v_ptr,
    float eff_scale,
    unsigned octet_mask,
    float& m,
    float& acc,
    float (&o)[8]) {
  const uint4 kv = *reinterpret_cast<const uint4*>(k_ptr);
  const float qk = octet_reduce_sum(dot_u4_bf16_u4_bf16(qv, kv), octet_mask);
  const float sc = qk * eff_scale;
  const float m_new = fmaxf(m, sc);
  const float keep = (m > -INFINITY) ? (LSE_IS_LOG2 ? exp2f(m - m_new) : expf(m - m_new)) : 0.0f;
  const float add = LSE_IS_LOG2 ? exp2f(sc - m_new) : expf(sc - m_new);
  acc = acc * keep + add;
  const uint4 vv = *reinterpret_cast<const uint4*>(v_ptr);
  rescale_fma_u4_bf16(o, keep, vv, add);
  m = m_new;
}

template <bool LSE_IS_LOG2>
__device__ __forceinline__ void bwd_merge_slot(
    uint4 qv,
    uint4 dov,
    const __nv_bfloat16* k_ptr,
    const __nv_bfloat16* v_ptr,
    __nv_bfloat16* dk_out_ptr,
    __nv_bfloat16* dv_out_ptr,
    const __nv_bfloat16* dk_acc1_ptr,
    const __nv_bfloat16* dv_acc1_ptr,
    const __nv_bfloat16* dk_acc2_ptr,
    const __nv_bfloat16* dv_acc2_ptr,
    float scale,
    float eff_scale,
    float lse_safe,
    bool lse_ok,
    float delta,
    unsigned octet_mask,
    float (&dq)[8]) {
  const uint4 kv = *reinterpret_cast<const uint4*>(k_ptr);
  const float qk = octet_reduce_sum(dot_u4_bf16_u4_bf16(qv, kv), octet_mask);
  const float sv = qk * eff_scale - lse_safe;
  const float prob = lse_ok ? (LSE_IS_LOG2 ? exp2f(sv) : expf(sv)) : 0.0f;

  const uint4 vv = *reinterpret_cast<const uint4*>(v_ptr);
  const float dov_dot = octet_reduce_sum(dot_u4_bf16_u4_bf16(dov, vv), octet_mask);
  const float dsc = prob * (dov_dot - delta);

  fma_scaled_u4_bf16(dq, kv, dsc);

  if (dk_out_ptr != nullptr) {
    *reinterpret_cast<uint4*>(dk_out_ptr) = scale_u4_opt_accum2_bf16(
        qv, dsc * scale, dk_acc1_ptr, dk_acc2_ptr);
  }
  if (dv_out_ptr != nullptr) {
    *reinterpret_cast<uint4*>(dv_out_ptr) = scale_u4_opt_accum2_bf16(
        dov, prob, dv_acc1_ptr, dv_acc2_ptr);
  }
}

// ============================================================================
// 1. MoLA Direct Depth Merge Forward (D=64, G=1, 1..4 slots, 0 B SMEM, 0 sync)
//    8-lane octet per (b, t, h) row -> 8 bf16 = 16 B (1 x uint4) per lane,
//    8 lanes x 16 B = exact 128 B cache line coalesced transaction, 32 rows/CTA.
// ============================================================================
template <int NUM_SLOTS, bool LSE_IS_LOG2>
__global__ __launch_bounds__(256, 4)
void mola_depth_merge_direct_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ SEQ_OUT,
    const float* __restrict__ SEQ_LSE,
    const __nv_bfloat16* __restrict__ K0,
    const __nv_bfloat16* __restrict__ V0,
    const __nv_bfloat16* __restrict__ K1,
    const __nv_bfloat16* __restrict__ V1,
    const __nv_bfloat16* __restrict__ K2,
    const __nv_bfloat16* __restrict__ V2,
    const __nv_bfloat16* __restrict__ K3,
    const __nv_bfloat16* __restrict__ V3,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ JOINT_LSE,
    int B,
    int T,
    int H,
    float scale) {
  const int tid = static_cast<int>(threadIdx.x);
  const int octet_in_cta = tid >> 3;
  const int lane_o = tid & 7;
  const int c_seg = lane_o << 3;
  const unsigned octet_mask = 0xffu << ((tid & 31) & ~7);

  const int64_t total_rows = static_cast<int64_t>(B) * T * H;
  const int64_t row_id = static_cast<int64_t>(blockIdx.x) * 32 + octet_in_cta;
  if (row_id >= total_rows) {
    return;
  }

  const int64_t bt = row_id / H;
  const int h = static_cast<int>(row_id - bt * H);
  const int b = static_cast<int>(bt / T);
  const int t = static_cast<int>(bt - static_cast<int64_t>(b) * T);
  const int64_t lse_idx = (static_cast<int64_t>(b) * H + h) * T + t;
  const int64_t off = row_id * 64 + c_seg;

  const uint4 qv = *reinterpret_cast<const uint4*>(Q + off);
  float m = SEQ_LSE[lse_idx];
  const bool has_seq = (m > -INFINITY);
  float acc = has_seq ? 1.0f : 0.0f;

  float o[8];
  if (has_seq) {
    const uint4 sv = *reinterpret_cast<const uint4*>(SEQ_OUT + off);
    const float2 a0 = bf16x2_u32_to_f32x2(sv.x);
    const float2 a1 = bf16x2_u32_to_f32x2(sv.y);
    const float2 a2 = bf16x2_u32_to_f32x2(sv.z);
    const float2 a3 = bf16x2_u32_to_f32x2(sv.w);
    o[0] = a0.x; o[1] = a0.y; o[2] = a1.x; o[3] = a1.y;
    o[4] = a2.x; o[5] = a2.y; o[6] = a3.x; o[7] = a3.y;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o[i] = 0.0f;
    }
  }

  const float eff_scale = LSE_IS_LOG2 ? (scale * kLog2E) : scale;
  if constexpr (NUM_SLOTS >= 1) {
    fwd_merge_slot<LSE_IS_LOG2>(qv, K0 + off, V0 + off, eff_scale, octet_mask, m, acc, o);
  }
  if constexpr (NUM_SLOTS >= 2) {
    fwd_merge_slot<LSE_IS_LOG2>(qv, K1 + off, V1 + off, eff_scale, octet_mask, m, acc, o);
  }
  if constexpr (NUM_SLOTS >= 3) {
    fwd_merge_slot<LSE_IS_LOG2>(qv, K2 + off, V2 + off, eff_scale, octet_mask, m, acc, o);
  }
  if constexpr (NUM_SLOTS >= 4) {
    fwd_merge_slot<LSE_IS_LOG2>(qv, K3 + off, V3 + off, eff_scale, octet_mask, m, acc, o);
  }

  const float inv_acc = (acc > 0.0f) ? (1.0f / acc) : 0.0f;
  *reinterpret_cast<uint4*>(OUT + off) = pack_scaled_f32_8_to_u4_bf16(o, inv_acc);
  if (lane_o == 0) {
    const float joint_lse =
        (acc > 0.0f) ? (m + (LSE_IS_LOG2 ? log2f(acc) : logf(acc))) : -INFINITY;
    JOINT_LSE[lse_idx] = joint_lse;
  }
}

// ============================================================================
// 2. MoLA Direct Depth Merge Backward (D=64, G=1, 1..4 slots, 0 B SMEM, <=64 regs, 0 STACK)
//    - 8-lane octet per (b, t, h) row (1 x 16B uint4 per lane)
//    - Skips OUT read completely when DELTA_IN != nullptr (HAS_DELTA_IN=true)
//    - Supports in-place DQ_OUT == DQ_SEQ
//    - Supports fused depth-bank gradient accumulation via DK_ACC/DV_ACC & own_is_seq
// ============================================================================
template <int NUM_SLOTS, bool LSE_IS_LOG2, bool HAS_DELTA_IN>
__global__ __launch_bounds__(256, 4)
void mola_depth_merge_direct_bwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K0,
    const __nv_bfloat16* __restrict__ V0,
    const __nv_bfloat16* __restrict__ K1,
    const __nv_bfloat16* __restrict__ V1,
    const __nv_bfloat16* __restrict__ K2,
    const __nv_bfloat16* __restrict__ V2,
    const __nv_bfloat16* __restrict__ K3,
    const __nv_bfloat16* __restrict__ V3,
    const __nv_bfloat16* __restrict__ OUT,
    const __nv_bfloat16* __restrict__ GRAD_OUT,
    const float* __restrict__ JOINT_LSE,
    const float* __restrict__ DELTA_IN,
    const __nv_bfloat16* DQ_SEQ,
    __nv_bfloat16* DQ_OUT,
    __nv_bfloat16* DK0_out,
    __nv_bfloat16* DV0_out,
    __nv_bfloat16* DK1_out,
    __nv_bfloat16* DV1_out,
    __nv_bfloat16* DK2_out,
    __nv_bfloat16* DV2_out,
    __nv_bfloat16* DK3_out,
    __nv_bfloat16* DV3_out,
    const __nv_bfloat16* DK0_acc,
    const __nv_bfloat16* DV0_acc,
    const __nv_bfloat16* DK1_acc,
    const __nv_bfloat16* DV1_acc,
    const __nv_bfloat16* DK2_acc,
    const __nv_bfloat16* DV2_acc,
    const __nv_bfloat16* DK3_acc,
    const __nv_bfloat16* DV3_acc,
    const __nv_bfloat16* DK_last_acc2,
    const __nv_bfloat16* DV_last_acc2,
    int B,
    int T,
    int H,
    float scale) {
  const int tid = static_cast<int>(threadIdx.x);
  const int octet_in_cta = tid >> 3;
  const int lane_o = tid & 7;
  const int c_seg = lane_o << 3;
  const unsigned octet_mask = 0xffu << ((tid & 31) & ~7);

  const int64_t total_rows = static_cast<int64_t>(B) * T * H;
  const int64_t row_id = static_cast<int64_t>(blockIdx.x) * 32 + octet_in_cta;
  if (row_id >= total_rows) {
    return;
  }

  const int64_t bt = row_id / H;
  const int h = static_cast<int>(row_id - bt * H);
  const int b = static_cast<int>(bt / T);
  const int t = static_cast<int>(bt - static_cast<int64_t>(b) * T);
  const int64_t lse_idx = (static_cast<int64_t>(b) * H + h) * T + t;
  const int64_t off = row_id * 64 + c_seg;

  const uint4 qv = *reinterpret_cast<const uint4*>(Q + off);
  const uint4 dov = *reinterpret_cast<const uint4*>(GRAD_OUT + off);

  float delta;
  if constexpr (HAS_DELTA_IN) {
    delta = DELTA_IN[lse_idx];
  } else {
    const uint4 ov = *reinterpret_cast<const uint4*>(OUT + off);
    delta = octet_reduce_sum(dot_u4_bf16_u4_bf16(dov, ov), octet_mask);
  }

  const float lse = JOINT_LSE[lse_idx];
  const bool lse_ok = (lse > -INFINITY);
  const float lse_safe = lse_ok ? lse : 0.0f;
  const float eff_scale = LSE_IS_LOG2 ? (scale * kLog2E) : scale;

  float dq[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dq[i] = 0.0f;
  }

  if constexpr (NUM_SLOTS >= 1) {
    const __nv_bfloat16* dk_a2 = (NUM_SLOTS == 1 && DK_last_acc2 != nullptr) ? (DK_last_acc2 + off) : nullptr;
    const __nv_bfloat16* dv_a2 = (NUM_SLOTS == 1 && DV_last_acc2 != nullptr) ? (DV_last_acc2 + off) : nullptr;
    bwd_merge_slot<LSE_IS_LOG2>(
        qv, dov,
        K0 + off, V0 + off,
        DK0_out != nullptr ? (DK0_out + off) : nullptr,
        DV0_out != nullptr ? (DV0_out + off) : nullptr,
        DK0_acc != nullptr ? (DK0_acc + off) : nullptr,
        DV0_acc != nullptr ? (DV0_acc + off) : nullptr,
        dk_a2, dv_a2,
        scale, eff_scale, lse_safe, lse_ok, delta, octet_mask, dq);
  }
  if constexpr (NUM_SLOTS >= 2) {
    const __nv_bfloat16* dk_a2 = (NUM_SLOTS == 2 && DK_last_acc2 != nullptr) ? (DK_last_acc2 + off) : nullptr;
    const __nv_bfloat16* dv_a2 = (NUM_SLOTS == 2 && DV_last_acc2 != nullptr) ? (DV_last_acc2 + off) : nullptr;
    bwd_merge_slot<LSE_IS_LOG2>(
        qv, dov,
        K1 + off, V1 + off,
        DK1_out != nullptr ? (DK1_out + off) : nullptr,
        DV1_out != nullptr ? (DV1_out + off) : nullptr,
        DK1_acc != nullptr ? (DK1_acc + off) : nullptr,
        DV1_acc != nullptr ? (DV1_acc + off) : nullptr,
        dk_a2, dv_a2,
        scale, eff_scale, lse_safe, lse_ok, delta, octet_mask, dq);
  }
  if constexpr (NUM_SLOTS >= 3) {
    const __nv_bfloat16* dk_a2 = (NUM_SLOTS == 3 && DK_last_acc2 != nullptr) ? (DK_last_acc2 + off) : nullptr;
    const __nv_bfloat16* dv_a2 = (NUM_SLOTS == 3 && DV_last_acc2 != nullptr) ? (DV_last_acc2 + off) : nullptr;
    bwd_merge_slot<LSE_IS_LOG2>(
        qv, dov,
        K2 + off, V2 + off,
        DK2_out != nullptr ? (DK2_out + off) : nullptr,
        DV2_out != nullptr ? (DV2_out + off) : nullptr,
        DK2_acc != nullptr ? (DK2_acc + off) : nullptr,
        DV2_acc != nullptr ? (DV2_acc + off) : nullptr,
        dk_a2, dv_a2,
        scale, eff_scale, lse_safe, lse_ok, delta, octet_mask, dq);
  }
  if constexpr (NUM_SLOTS >= 4) {
    const __nv_bfloat16* dk_a2 = (NUM_SLOTS == 4 && DK_last_acc2 != nullptr) ? (DK_last_acc2 + off) : nullptr;
    const __nv_bfloat16* dv_a2 = (NUM_SLOTS == 4 && DV_last_acc2 != nullptr) ? (DV_last_acc2 + off) : nullptr;
    bwd_merge_slot<LSE_IS_LOG2>(
        qv, dov,
        K3 + off, V3 + off,
        DK3_out != nullptr ? (DK3_out + off) : nullptr,
        DV3_out != nullptr ? (DV3_out + off) : nullptr,
        DK3_acc != nullptr ? (DK3_acc + off) : nullptr,
        DV3_acc != nullptr ? (DV3_acc + off) : nullptr,
        dk_a2, dv_a2,
        scale, eff_scale, lse_safe, lse_ok, delta, octet_mask, dq);
  }

  const uint4 dqs = *reinterpret_cast<const uint4*>(DQ_SEQ + off);
  *reinterpret_cast<uint4*>(DQ_OUT + off) = add_scaled_u4_bf16(dqs, dq, scale);
}

}  // namespace

cudaError_t launch_mola_depth_merge_direct_fwd(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* SEQ_OUT,
    const float* SEQ_LSE,
    const __nv_bfloat16* K0,
    const __nv_bfloat16* V0,
    const __nv_bfloat16* K1,
    const __nv_bfloat16* V1,
    const __nv_bfloat16* K2,
    const __nv_bfloat16* V2,
    const __nv_bfloat16* K3,
    const __nv_bfloat16* V3,
    __nv_bfloat16* OUT,
    float* JOINT_LSE,
    int B,
    int T,
    int H,
    int num_slots,
    float scale,
    bool lse_is_log2,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || H <= 0 || num_slots < 1 || num_slots > 4) {
    return cudaErrorInvalidValue;
  }
  const int64_t total_rows = static_cast<int64_t>(B) * T * H;
  const unsigned int grid_x = static_cast<unsigned int>((total_rows + 31) / 32);
  dim3 grid(grid_x, 1u, 1u);
  dim3 block(256u, 1u, 1u);

#define DISPATCH_FWD(NS, LOG2)                                                    \
  mola_depth_merge_direct_fwd_kernel<NS, LOG2><<<grid, block, 0, stream>>>(       \
      Q, SEQ_OUT, SEQ_LSE, K0, V0, K1, V1, K2, V2, K3, V3,                        \
      OUT, JOINT_LSE, B, T, H, scale)

  if (lse_is_log2) {
    switch (num_slots) {
      case 1: DISPATCH_FWD(1, true); break;
      case 2: DISPATCH_FWD(2, true); break;
      case 3: DISPATCH_FWD(3, true); break;
      case 4: DISPATCH_FWD(4, true); break;
    }
  } else {
    switch (num_slots) {
      case 1: DISPATCH_FWD(1, false); break;
      case 2: DISPATCH_FWD(2, false); break;
      case 3: DISPATCH_FWD(3, false); break;
      case 4: DISPATCH_FWD(4, false); break;
    }
  }
#undef DISPATCH_FWD
  return cudaGetLastError();
}

cudaError_t launch_mola_depth_merge_direct_bwd(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K0,
    const __nv_bfloat16* V0,
    const __nv_bfloat16* K1,
    const __nv_bfloat16* V1,
    const __nv_bfloat16* K2,
    const __nv_bfloat16* V2,
    const __nv_bfloat16* K3,
    const __nv_bfloat16* V3,
    const __nv_bfloat16* OUT,
    const __nv_bfloat16* GRAD_OUT,
    const float* JOINT_LSE,
    const float* DELTA_IN,
    const __nv_bfloat16* DQ_SEQ,
    __nv_bfloat16* DQ_OUT,
    __nv_bfloat16* DK0_out,
    __nv_bfloat16* DV0_out,
    __nv_bfloat16* DK1_out,
    __nv_bfloat16* DV1_out,
    __nv_bfloat16* DK2_out,
    __nv_bfloat16* DV2_out,
    __nv_bfloat16* DK3_out,
    __nv_bfloat16* DV3_out,
    const __nv_bfloat16* DK0_acc,
    const __nv_bfloat16* DV0_acc,
    const __nv_bfloat16* DK1_acc,
    const __nv_bfloat16* DV1_acc,
    const __nv_bfloat16* DK2_acc,
    const __nv_bfloat16* DV2_acc,
    const __nv_bfloat16* DK3_acc,
    const __nv_bfloat16* DV3_acc,
    const __nv_bfloat16* DK_last_acc2,
    const __nv_bfloat16* DV_last_acc2,
    int B,
    int T,
    int H,
    int num_slots,
    float scale,
    bool lse_is_log2,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || H <= 0 || num_slots < 1 || num_slots > 4) {
    return cudaErrorInvalidValue;
  }
  const int64_t total_rows = static_cast<int64_t>(B) * T * H;
  const unsigned int grid_x = static_cast<unsigned int>((total_rows + 31) / 32);
  dim3 grid(grid_x, 1u, 1u);
  dim3 block(256u, 1u, 1u);
  const bool has_delta = (DELTA_IN != nullptr);

#define DISPATCH_BWD(NS, LOG2, HD)                                                 \
  mola_depth_merge_direct_bwd_kernel<NS, LOG2, HD><<<grid, block, 0, stream>>>(    \
      Q, K0, V0, K1, V1, K2, V2, K3, V3,                                           \
      OUT, GRAD_OUT, JOINT_LSE, DELTA_IN, DQ_SEQ, DQ_OUT,                          \
      DK0_out, DV0_out, DK1_out, DV1_out, DK2_out, DV2_out, DK3_out, DV3_out,      \
      DK0_acc, DV0_acc, DK1_acc, DV1_acc, DK2_acc, DV2_acc, DK3_acc, DV3_acc,      \
      DK_last_acc2, DV_last_acc2, B, T, H, scale)

  if (lse_is_log2) {
    if (has_delta) {
      switch (num_slots) {
        case 1: DISPATCH_BWD(1, true, true); break;
        case 2: DISPATCH_BWD(2, true, true); break;
        case 3: DISPATCH_BWD(3, true, true); break;
        case 4: DISPATCH_BWD(4, true, true); break;
      }
    } else {
      switch (num_slots) {
        case 1: DISPATCH_BWD(1, true, false); break;
        case 2: DISPATCH_BWD(2, true, false); break;
        case 3: DISPATCH_BWD(3, true, false); break;
        case 4: DISPATCH_BWD(4, true, false); break;
      }
    }
  } else {
    if (has_delta) {
      switch (num_slots) {
        case 1: DISPATCH_BWD(1, false, true); break;
        case 2: DISPATCH_BWD(2, false, true); break;
        case 3: DISPATCH_BWD(3, false, true); break;
        case 4: DISPATCH_BWD(4, false, true); break;
      }
    } else {
      switch (num_slots) {
        case 1: DISPATCH_BWD(1, false, false); break;
        case 2: DISPATCH_BWD(2, false, false); break;
        case 3: DISPATCH_BWD(3, false, false); break;
        case 4: DISPATCH_BWD(4, false, false); break;
      }
    }
  }
#undef DISPATCH_BWD
  return cudaGetLastError();
}

}  // namespace mla_landmark_sm120
