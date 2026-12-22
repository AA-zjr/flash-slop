#include "mla_landmark_sm120.h"

namespace mla_landmark_sm120 {

namespace {

// 4-lane quad reduction (all 4 threads on the same row). Zero __syncthreads()!
__device__ __forceinline__ float quad_reduce_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}

// Warp-wide max over 8 rows where each 4-lane quad already holds its row max.
__device__ __forceinline__ float warp_rows_reduce_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  return v;
}

__device__ __forceinline__ void load_16_bf16_to_f32_aligned(
    const __nv_bfloat16* ptr,
    float (&out)[16]) {
  const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
  const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
  const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
    const float2 f2 = __bfloat1622float2(b2);
    out[2 * i] = f2.x;
    out[2 * i + 1] = f2.y;
  }
}

__device__ __forceinline__ void load_16_bf16_to_f32_safe(
    const __nv_bfloat16* ptr,
    float (&out)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    out[i] = __bfloat162float(ptr[i]);
  }
}

__device__ __forceinline__ float max_abs_16(const float (&v)[16]) {
  float m = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    m = fmaxf(m, fabsf(v[i]));
  }
  return m;
}

__device__ __forceinline__ float max_abs_u4x2_bf16(uint4 v0, uint4 v1) {
  const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  float m = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
    const float2 f2 = __bfloat1622float2(b2);
    m = fmaxf(m, fmaxf(fabsf(f2.x), fabsf(f2.y)));
  }
  return m;
}

__device__ __forceinline__ uint4 quantize_16_to_e4m3_u4(
    const float (&v)[16],
    float inv_scale) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint16_t p0 = f32x2_to_e4m3x2_u16(v[4 * i + 0] * inv_scale, v[4 * i + 1] * inv_scale);
    const uint16_t p1 = f32x2_to_e4m3x2_u16(v[4 * i + 2] * inv_scale, v[4 * i + 3] * inv_scale);
    w[i] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// Single-pass fused pack + E4M3 quantization (single __syncthreads() per 64-token block):
//   - Q_fp8   [B*H, T, 64]       uint8 (per-token scaled -> zero inner-loop overhead, isolates Q landmark row 63)
//   - K_fp8   [B*H, T, 64]       uint8 (2-scalar per block: sk_norm for tokens 0..62, sk_lm for landmark token 63)
//   - V_T_fp8 [B*H, NT, 64, 64]  uint8 (1-scalar per block over tokens 0..62, transposed [D=64, t_local=64], V[63]=0)
//   - scale_q [B*H, T]           FP32  (per-token)
//   - scale_k [B*H, NT, 2]       FP32  (float2: {sk_norm, sk_lm})
//   - scale_v [B*H, NT]          FP32  (per-block scalar over tokens 0..62)
template <bool BSHD_KV = false>
__global__ __launch_bounds__(256, 3)
void mla_pack_qkv_fp8_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KV,
    const __nv_bfloat16* __restrict__ A,
    uint8_t* __restrict__ Q_fp8,
    uint8_t* __restrict__ K_fp8,
    uint8_t* __restrict__ V_T_fp8,
    float* __restrict__ scale_q,
    float* __restrict__ scale_k,
    float* __restrict__ scale_v,
    int T,
    int H,
    int R,
    int L_phys,
    float max_val,
    bool a_vec_ok) {
  // 65-BF16 padded row stride = 130 B -> odd bank stride, zero bank conflicts on transpose!
  __shared__ alignas(16) __nv_bfloat16 s_v_bf16[64][65];
  __shared__ alignas(16) float s_k_amax[8];
  __shared__ alignas(16) float s_v_amax[8];

  const int blk = static_cast<int>(blockIdx.x);
  const int bh = static_cast<int>(blockIdx.y);
  const int b = bh / H;
  const int h = bh - b * H;
  const int num_blocks = T >> 6;
  const int64_t blk_idx = static_cast<int64_t>(bh) * num_blocks + blk;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;         // 0..7
  const int lane_id = tid & 31;         // 0..31
  const int t_local = tid >> 2;         // 0..63
  const int lane_q = tid & 3;           // 0..3 within 4-lane quad
  const int c_seg = lane_q << 4;        // 0, 16, 32, 48
  const int t_abs = (blk << 6) + t_local;
  const int64_t bt = static_cast<int64_t>(b) * T + t_abs;
  const int64_t bh_t = static_cast<int64_t>(bh) * T + t_abs;
  const int64_t bh_t_off = bh_t * 64 + c_seg;

  // 1) Q: per-token E4M3 quantization (zero __syncthreads!)
  float q_f[16];
  const __nv_bfloat16* q_ptr = Q + (bt * H + h) * 64 + c_seg;
  load_16_bf16_to_f32_aligned(q_ptr, q_f);
  const float amax_q = quad_reduce_max(max_abs_16(q_f));
  const float sq = fmaxf(amax_q, 1.0e-12f) / max_val;
  *reinterpret_cast<uint4*>(Q_fp8 + bh_t_off) = quantize_16_to_e4m3_u4(q_f, 1.0f / sq);
  if (lane_q == 0) {
    scale_q[bh_t] = sq;
  }

  // 2) K: BSHD [B,T,H,64] (MoLA) or [K_nope(48), K_rope(16)] (legacy MLA).
  float k_f[16];
  if constexpr (BSHD_KV) {
    load_16_bf16_to_f32_aligned(KV + (bt * H + h) * 64 + c_seg, k_f);
  } else {
    if (c_seg < 48) {
      const __nv_bfloat16* kn_ptr = KV + (bt * H + h) * 112 + c_seg;
      load_16_bf16_to_f32_aligned(kn_ptr, k_f);
    } else {
      const __nv_bfloat16* kr_ptr = A + bt * L_phys + (2 * R);
      if (a_vec_ok) {
        load_16_bf16_to_f32_aligned(kr_ptr, k_f);
      } else {
        load_16_bf16_to_f32_safe(kr_ptr, k_f);
      }
    }
  }
  const float k_tok_amax = quad_reduce_max(max_abs_16(k_f));
  const float k_norm_w = warp_rows_reduce_max((t_local < 63) ? k_tok_amax : 0.0f);
  if (lane_id == 0) {
    s_k_amax[warp_id] = k_norm_w;
  }
  if (t_local == 63) {
    const float sk_lm = fmaxf(k_tok_amax, 1.0e-12f) / max_val;
    *reinterpret_cast<uint4*>(K_fp8 + bh_t_off) = quantize_16_to_e4m3_u4(k_f, 1.0f / sk_lm);
    if (lane_q == 0) {
      scale_k[blk_idx * 2 + 1] = sk_lm;
    }
  }

  // 3) V: BSHD [B,T,H,64] in A (MoLA) or KV[..., 48:112] (legacy MLA); row 63 zeroed.
  float v_local_max = 0.0f;
  if (t_local < 63) {
    const __nv_bfloat16* v_ptr = BSHD_KV
        ? (A + (bt * H + h) * 64 + c_seg)
        : (KV + (bt * H + h) * 112 + 48 + c_seg);
    const uint4 v0 = *reinterpret_cast<const uint4*>(v_ptr);
    const uint4 v1 = *reinterpret_cast<const uint4*>(v_ptr + 8);
    if constexpr (BSHD_KV) {
      const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 f2 = bf16x2_u32_to_f32x2(words[i]);
        v_local_max = fmaxf(v_local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        s_v_bf16[t_local][c_seg + 2 * i] = __ushort_as_bfloat16(static_cast<uint16_t>(words[i] & 0xffffu));
        s_v_bf16[t_local][c_seg + 2 * i + 1] = __ushort_as_bfloat16(static_cast<uint16_t>(words[i] >> 16));
      }
    } else {
      v_local_max = max_abs_u4x2_bf16(v0, v1);
      const __nv_bfloat16* vp0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
      const __nv_bfloat16* vp1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_v_bf16[t_local][c_seg + i] = vp0[i];
        s_v_bf16[t_local][c_seg + 8 + i] = vp1[i];
      }
    }
  } else {
    const __nv_bfloat16 zero_bf16 = __ushort_as_bfloat16(0u);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      s_v_bf16[63][c_seg + i] = zero_bf16;
    }
  }
  const float v_w = warp_reduce_max(v_local_max);
  if (lane_id == 0) {
    s_v_amax[warp_id] = v_w;
  }

  __syncthreads();

  // Finalize 8-warp block reductions for sk_norm and sv_blk (all 256 threads in registers).
  float amax_k_norm = 0.0f;
  float amax_v = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    amax_k_norm = fmaxf(amax_k_norm, s_k_amax[w]);
    amax_v = fmaxf(amax_v, s_v_amax[w]);
  }
  const float sk_norm = fmaxf(amax_k_norm, 1.0e-12f) / max_val;
  const float sv_blk = fmaxf(amax_v, 1.0e-12f) / max_val;

  if (t_local < 63) {
    *reinterpret_cast<uint4*>(K_fp8 + bh_t_off) = quantize_16_to_e4m3_u4(k_f, 1.0f / sk_norm);
  }

  // Transpose read V -> V_T_fp8[blk, d_out, t_seg..t_seg+15] using uniform block scale sv_blk.
  const int d_out = t_local;
  const int t_seg = c_seg;
  float vt_f[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    vt_f[i] = __bfloat162float(s_v_bf16[t_seg + i][d_out]);
  }
  const int64_t vt_row = blk_idx * 64 + d_out;
  *reinterpret_cast<uint4*>(V_T_fp8 + vt_row * 64 + t_seg) =
      quantize_16_to_e4m3_u4(vt_f, 1.0f / sv_blk);

  if (tid == 0) {
    scale_k[blk_idx * 2 + 0] = sk_norm;
    scale_v[blk_idx] = sv_blk;
  }
}

// Quantize & block-transpose remote PrefixK [BH, NP, 64] (2-scalar: sk_norm, sk_lm) & PrefixV (1-scalar sv_blk).
// True-skips inactive blocks immediately via active_mask [BH, NR] when provided!
__global__ __launch_bounds__(256, 3)
void mla_pack_prefix_fp8_kernel(
    const __nv_bfloat16* __restrict__ PrefixK,
    const __nv_bfloat16* __restrict__ PrefixV,
    const uint8_t* __restrict__ active_mask,
    uint8_t* __restrict__ PK_fp8,
    uint8_t* __restrict__ PV_T_fp8,
    float* __restrict__ scale_pk,
    float* __restrict__ scale_pv,
    int NP,
    float max_val) {
  const int blk = static_cast<int>(blockIdx.x);
  const int bh = static_cast<int>(blockIdx.y);
  const int num_blocks = NP >> 6;
  const int64_t blk_idx = static_cast<int64_t>(bh) * num_blocks + blk;

  if (active_mask != nullptr && active_mask[blk_idx] == 0u) {
    return;
  }

  __shared__ alignas(16) __nv_bfloat16 s_v_bf16[64][65];
  __shared__ alignas(16) float s_k_amax[8];
  __shared__ alignas(16) float s_v_amax[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int t_local = tid >> 2;
  const int lane_q = tid & 3;
  const int c_seg = lane_q << 4;
  const int p_abs = (blk << 6) + t_local;
  const int64_t bh_p = static_cast<int64_t>(bh) * NP + p_abs;
  const int64_t off = bh_p * 64 + c_seg;

  // 1) PrefixK: isolate landmark row 63 from normal rows 0..62.
  float pk_f[16];
  load_16_bf16_to_f32_aligned(PrefixK + off, pk_f);
  const float k_tok_amax = quad_reduce_max(max_abs_16(pk_f));
  const float k_norm_w = warp_rows_reduce_max((t_local < 63) ? k_tok_amax : 0.0f);
  if (lane_id == 0) {
    s_k_amax[warp_id] = k_norm_w;
  }
  if (t_local == 63) {
    const float sk_lm = fmaxf(k_tok_amax, 1.0e-12f) / max_val;
    *reinterpret_cast<uint4*>(PK_fp8 + off) = quantize_16_to_e4m3_u4(pk_f, 1.0f / sk_lm);
    if (lane_q == 0) {
      scale_pk[blk_idx * 2 + 1] = sk_lm;
    }
  }

  // 2) PrefixV -> stage for transpose, excluding unused row 63.
  float v_local_max = 0.0f;
  if (t_local < 63) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(PrefixV + off);
    const uint4 v1 = *reinterpret_cast<const uint4*>(PrefixV + off + 8);
    v_local_max = max_abs_u4x2_bf16(v0, v1);
    const __nv_bfloat16* vp0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
    const __nv_bfloat16* vp1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_v_bf16[t_local][c_seg + i] = vp0[i];
      s_v_bf16[t_local][c_seg + 8 + i] = vp1[i];
    }
  } else {
    const __nv_bfloat16 zero_bf16 = __ushort_as_bfloat16(0u);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      s_v_bf16[63][c_seg + i] = zero_bf16;
    }
  }
  const float v_w = warp_reduce_max(v_local_max);
  if (lane_id == 0) {
    s_v_amax[warp_id] = v_w;
  }

  __syncthreads();

  float amax_k_norm = 0.0f;
  float amax_v = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    amax_k_norm = fmaxf(amax_k_norm, s_k_amax[w]);
    amax_v = fmaxf(amax_v, s_v_amax[w]);
  }
  const float sk_norm = fmaxf(amax_k_norm, 1.0e-12f) / max_val;
  const float sv_blk = fmaxf(amax_v, 1.0e-12f) / max_val;

  if (t_local < 63) {
    *reinterpret_cast<uint4*>(PK_fp8 + off) = quantize_16_to_e4m3_u4(pk_f, 1.0f / sk_norm);
  }

  const int d_out = t_local;
  const int t_seg = c_seg;
  float vt_f[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    vt_f[i] = __bfloat162float(s_v_bf16[t_seg + i][d_out]);
  }
  const int64_t vt_row = blk_idx * 64 + d_out;
  *reinterpret_cast<uint4*>(PV_T_fp8 + vt_row * 64 + t_seg) =
      quantize_16_to_e4m3_u4(vt_f, 1.0f / sv_blk);

  if (tid == 0) {
    scale_pk[blk_idx * 2 + 0] = sk_norm;
    scale_pv[blk_idx] = sv_blk;
  }
}

// Helper: store 16 quantized uint8 bytes into s_fp8_t[t_local][c_seg..c_seg+15],
// sync, and write transposed 16 bytes for [d_out=t_local][t_seg..t_seg+15].
__device__ __forceinline__ void store_u4_to_smem_u8(
    uint8_t (&s_t)[64][65],
    int row,
    int col_seg,
    uint4 v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s_t[row][col_seg + 4 * i + 0] = static_cast<uint8_t>(w[i] & 0xffu);
    s_t[row][col_seg + 4 * i + 1] = static_cast<uint8_t>((w[i] >> 8) & 0xffu);
    s_t[row][col_seg + 4 * i + 2] = static_cast<uint8_t>((w[i] >> 16) & 0xffu);
    s_t[row][col_seg + 4 * i + 3] = static_cast<uint8_t>((w[i] >> 24) & 0xffu);
  }
}

__device__ __forceinline__ uint4 load_transposed_u4_from_smem_u8(
    const uint8_t (&s_t)[64][65],
    int d_out,
    int t_seg) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t b0 = s_t[t_seg + 4 * i + 0][d_out];
    const uint32_t b1 = s_t[t_seg + 4 * i + 1][d_out];
    const uint32_t b2 = s_t[t_seg + 4 * i + 2][d_out];
    const uint32_t b3 = s_t[t_seg + 4 * i + 3][d_out];
    w[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// Single-pass fused backward packer (4.2 KiB SMEM, 0 spills):
// Produces all FP8 tiles needed by BOTH bwd_dq and bwd_dkdv:
//   - Q_fp8 + Q_T_fp8 (per-token scale_q)
//   - K_fp8 + K_T_fp8 (2-scalar {sk_norm, sk_lm}, K_T col 63 explicitly zeroed for dS_norm @ K_norm!)
//   - V_fp8 (non-transposed, 1-scalar sv_blk over tokens 0..62, row 63 explicitly zeroed!)
//   - DO_fp8 + DO_T_fp8 + scale_do + matched delta_fp8 = sum(Out * dequant(DO_fp8))!
//     (When DO_fp8_in != nullptr, reuses fused gating.py DO_fp8/scale_do/delta_fp8 and only transposes DO_T_fp8!)
template <bool BSHD_KV = false>
__global__ __launch_bounds__(256, 3)
void mla_pack_bwd_qkv_do_fp8_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KV,
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ DO_bhtd,
    const __nv_bfloat16* __restrict__ Out_bshd,
    const uint8_t* __restrict__ DO_fp8_in,
    uint8_t* __restrict__ Q_fp8,
    uint8_t* __restrict__ Q_T_fp8,
    uint8_t* __restrict__ K_fp8,
    uint8_t* __restrict__ K_T_fp8,
    uint8_t* __restrict__ V_fp8,
    uint8_t* __restrict__ DO_fp8,
    uint8_t* __restrict__ DO_T_fp8,
    float* __restrict__ scale_q,
    float* __restrict__ scale_k,
    float* __restrict__ scale_v,
    float* __restrict__ scale_do,
    float* __restrict__ delta_bf16,
    float* __restrict__ delta_fp8,
    int T,
    int H,
    int R,
    int L_phys,
    float max_val,
    bool a_vec_ok) {
  __shared__ alignas(16) uint8_t s_fp8_t[64][65];
  __shared__ alignas(16) float s_k_amax[8];
  __shared__ alignas(16) float s_v_amax[8];

  const int blk = static_cast<int>(blockIdx.x);
  const int bh = static_cast<int>(blockIdx.y);
  const int b = bh / H;
  const int h = bh - b * H;
  const int num_blocks = T >> 6;
  const int64_t blk_idx = static_cast<int64_t>(bh) * num_blocks + blk;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int t_local = tid >> 2;
  const int lane_q = tid & 3;
  const int c_seg = lane_q << 4;
  const int t_abs = (blk << 6) + t_local;
  const int64_t bt = static_cast<int64_t>(b) * T + t_abs;
  const int64_t bh_t = static_cast<int64_t>(bh) * T + t_abs;
  const int64_t bh_t_off = bh_t * 64 + c_seg;
  const int64_t t_row_out = blk_idx * 64 + t_local;  // d_out = t_local for transposed write

  // 1) Q -> Q_fp8 + stage in s_fp8_t for Q_T_fp8
  {
    float q_f[16];
    load_16_bf16_to_f32_aligned(Q + (bt * H + h) * 64 + c_seg, q_f);
    const float amax_q = quad_reduce_max(max_abs_16(q_f));
    const float sq = fmaxf(amax_q, 1.0e-12f) / max_val;
    const uint4 q_u4 = quantize_16_to_e4m3_u4(q_f, 1.0f / sq);
    *reinterpret_cast<uint4*>(Q_fp8 + bh_t_off) = q_u4;
    if (lane_q == 0) {
      scale_q[bh_t] = sq;
    }
    store_u4_to_smem_u8(s_fp8_t, t_local, c_seg, q_u4);
  }

  // 2) Load K and V in parallel before the first __syncthreads() to overlap amax reductions!
  float k_f[16];
  if constexpr (BSHD_KV) {
    load_16_bf16_to_f32_aligned(KV + (bt * H + h) * 64 + c_seg, k_f);
  } else {
    if (c_seg < 48) {
      load_16_bf16_to_f32_aligned(KV + (bt * H + h) * 112 + c_seg, k_f);
    } else {
      const __nv_bfloat16* kr_ptr = A + bt * L_phys + (2 * R);
      if (a_vec_ok) {
        load_16_bf16_to_f32_aligned(kr_ptr, k_f);
      } else {
        load_16_bf16_to_f32_safe(kr_ptr, k_f);
      }
    }
  }
  const float k_tok_amax = quad_reduce_max(max_abs_16(k_f));
  const float k_norm_w = warp_rows_reduce_max((t_local < 63) ? k_tok_amax : 0.0f);
  if (lane_id == 0) {
    s_k_amax[warp_id] = k_norm_w;
  }
  if (t_local == 63) {
    const float sk_lm = fmaxf(k_tok_amax, 1.0e-12f) / max_val;
    *reinterpret_cast<uint4*>(K_fp8 + bh_t_off) = quantize_16_to_e4m3_u4(k_f, 1.0f / sk_lm);
    if (lane_q == 0) {
      scale_k[blk_idx * 2 + 1] = sk_lm;
    }
  }

  float v_f[16];
  float v_local_max = 0.0f;
  if (t_local < 63) {
    const __nv_bfloat16* v_ptr = BSHD_KV
        ? (A + (bt * H + h) * 64 + c_seg)
        : (KV + (bt * H + h) * 112 + 48 + c_seg);
    load_16_bf16_to_f32_aligned(v_ptr, v_f);
    v_local_max = max_abs_16(v_f);
  }
  const float v_w = warp_reduce_max(v_local_max);
  if (lane_id == 0) {
    s_v_amax[warp_id] = v_w;
  }

  __syncthreads();

  // Emit Q_T_fp8 from s_fp8_t
  *reinterpret_cast<uint4*>(Q_T_fp8 + t_row_out * 64 + c_seg) =
      load_transposed_u4_from_smem_u8(s_fp8_t, t_local, c_seg);

  // Finalize K & V block scales
  float amax_k_norm = 0.0f;
  float amax_v = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    amax_k_norm = fmaxf(amax_k_norm, s_k_amax[w]);
    amax_v = fmaxf(amax_v, s_v_amax[w]);
  }
  const float sk_norm = fmaxf(amax_k_norm, 1.0e-12f) / max_val;
  const float sv_blk = fmaxf(amax_v, 1.0e-12f) / max_val;
  if (tid == 0) {
    scale_k[blk_idx * 2 + 0] = sk_norm;
    scale_v[blk_idx] = sv_blk;
  }

  // Emit V_fp8 (non-transposed, row 63 zeroed)
  if (t_local < 63) {
    *reinterpret_cast<uint4*>(V_fp8 + bh_t_off) = quantize_16_to_e4m3_u4(v_f, 1.0f / sv_blk);
  } else {
    *reinterpret_cast<uint4*>(V_fp8 + bh_t_off) = make_uint4(0u, 0u, 0u, 0u);
  }

  // Ensure Q_T_fp8 reads completed before reusing s_fp8_t for K_T_fp8!
  __syncthreads();

  // 3) K_fp8 (rows 0..62) + stage K_T_fp8 (row 63 explicitly zeroed!)
  {
    uint4 k_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (t_local < 63) {
      k_u4 = quantize_16_to_e4m3_u4(k_f, 1.0f / sk_norm);
      *reinterpret_cast<uint4*>(K_fp8 + bh_t_off) = k_u4;
    }
    store_u4_to_smem_u8(s_fp8_t, t_local, c_seg, k_u4);
  }
  __syncthreads();
  *reinterpret_cast<uint4*>(K_T_fp8 + t_row_out * 64 + c_seg) =
      load_transposed_u4_from_smem_u8(s_fp8_t, t_local, c_seg);

  __syncthreads();

  // 4) DO_fp8 + DO_T_fp8 + matched delta_bf16 & delta_fp8 = sum(Out * dequant(DO_fp8))
  {
    uint4 do_u4;
    if (DO_fp8_in != nullptr) {
      do_u4 = *reinterpret_cast<const uint4*>(DO_fp8_in + bh_t_off);
    } else {
      float do_f[16];
      const __nv_bfloat16* do_src = BSHD_KV
          ? (DO_bhtd + (bt * H + h) * 64 + c_seg)
          : (DO_bhtd + bh_t_off);
      load_16_bf16_to_f32_aligned(do_src, do_f);
      const float amax_do = quad_reduce_max(max_abs_16(do_f));
      const float sdo = fmaxf(amax_do, 1.0e-12f) / max_val;
      do_u4 = quantize_16_to_e4m3_u4(do_f, 1.0f / sdo);
      *reinterpret_cast<uint4*>(DO_fp8 + bh_t_off) = do_u4;
      if (lane_q == 0) {
        scale_do[bh_t] = sdo;
      }
      if (Out_bshd != nullptr && (delta_fp8 != nullptr || delta_bf16 != nullptr)) {
        float o_f[16];
        load_16_bf16_to_f32_aligned(Out_bshd + (bt * H + h) * 64 + c_seg, o_f);
        if (delta_bf16 != nullptr) {
          float part_b = 0.0f;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            part_b = fmaf(o_f[i], do_f[i], part_b);
          }
          part_b += __shfl_xor_sync(0xffffffffu, part_b, 1);
          part_b += __shfl_xor_sync(0xffffffffu, part_b, 2);
          if (lane_q == 0) {
            delta_bf16[bh_t] = part_b;
          }
        }
        if (delta_fp8 != nullptr) {
          const uint32_t w[4] = {do_u4.x, do_u4.y, do_u4.z, do_u4.w};
          float part = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 d01 = e4m3x2_u16_to_f32x2(static_cast<uint16_t>(w[i] & 0xffffu));
            const float2 d23 = e4m3x2_u16_to_f32x2(static_cast<uint16_t>(w[i] >> 16));
            part = fmaf(o_f[4 * i + 0], d01.x, part);
            part = fmaf(o_f[4 * i + 1], d01.y, part);
            part = fmaf(o_f[4 * i + 2], d23.x, part);
            part = fmaf(o_f[4 * i + 3], d23.y, part);
          }
          part += __shfl_xor_sync(0xffffffffu, part, 1);
          part += __shfl_xor_sync(0xffffffffu, part, 2);
          if (lane_q == 0) {
            delta_fp8[bh_t] = part * sdo;
          }
        }
      }
    }
    store_u4_to_smem_u8(s_fp8_t, t_local, c_seg, do_u4);
  }
  __syncthreads();
  *reinterpret_cast<uint4*>(DO_T_fp8 + t_row_out * 64 + c_seg) =
      load_transposed_u4_from_smem_u8(s_fp8_t, t_local, c_seg);
}

// Active-masked remote PrefixK/PrefixV backward packer (true-skips inactive blocks!):
// Produces PK_fp8 + PK_T_fp8 (col 63 zeroed, {sk_norm, sk_lm}) + PV_fp8 (non-transposed, row 63 zeroed).
__global__ __launch_bounds__(256, 3)
void mla_pack_prefix_bwd_fp8_kernel(
    const __nv_bfloat16* __restrict__ PrefixK,
    const __nv_bfloat16* __restrict__ PrefixV,
    const uint8_t* __restrict__ active_mask,
    uint8_t* __restrict__ PK_fp8,
    uint8_t* __restrict__ PK_T_fp8,
    uint8_t* __restrict__ PV_fp8,
    float* __restrict__ scale_pk,
    float* __restrict__ scale_pv,
    int NP,
    float max_val) {
  const int blk = static_cast<int>(blockIdx.x);
  const int bh = static_cast<int>(blockIdx.y);
  const int num_blocks = NP >> 6;
  const int64_t blk_idx = static_cast<int64_t>(bh) * num_blocks + blk;

  if (active_mask != nullptr && active_mask[blk_idx] == 0u) {
    return;
  }

  __shared__ alignas(16) uint8_t s_fp8_t[64][65];
  __shared__ alignas(16) float s_k_amax[8];
  __shared__ alignas(16) float s_v_amax[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int t_local = tid >> 2;
  const int lane_q = tid & 3;
  const int c_seg = lane_q << 4;
  const int p_abs = (blk << 6) + t_local;
  const int64_t bh_p = static_cast<int64_t>(bh) * NP + p_abs;
  const int64_t off = bh_p * 64 + c_seg;

  float pk_f[16];
  load_16_bf16_to_f32_aligned(PrefixK + off, pk_f);
  const float k_tok_amax = quad_reduce_max(max_abs_16(pk_f));
  const float k_norm_w = warp_rows_reduce_max((t_local < 63) ? k_tok_amax : 0.0f);
  if (lane_id == 0) {
    s_k_amax[warp_id] = k_norm_w;
  }
  if (t_local == 63) {
    const float sk_lm = fmaxf(k_tok_amax, 1.0e-12f) / max_val;
    *reinterpret_cast<uint4*>(PK_fp8 + off) = quantize_16_to_e4m3_u4(pk_f, 1.0f / sk_lm);
    if (lane_q == 0) {
      scale_pk[blk_idx * 2 + 1] = sk_lm;
    }
  }

  float pv_f[16];
  float v_local_max = 0.0f;
  if (t_local < 63) {
    load_16_bf16_to_f32_aligned(PrefixV + off, pv_f);
    v_local_max = max_abs_16(pv_f);
  }
  const float v_w = warp_reduce_max(v_local_max);
  if (lane_id == 0) {
    s_v_amax[warp_id] = v_w;
  }

  __syncthreads();

  float amax_k_norm = 0.0f;
  float amax_v = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    amax_k_norm = fmaxf(amax_k_norm, s_k_amax[w]);
    amax_v = fmaxf(amax_v, s_v_amax[w]);
  }
  const float sk_norm = fmaxf(amax_k_norm, 1.0e-12f) / max_val;
  const float sv_blk = fmaxf(amax_v, 1.0e-12f) / max_val;
  if (tid == 0) {
    scale_pk[blk_idx * 2 + 0] = sk_norm;
    scale_pv[blk_idx] = sv_blk;
  }

  uint4 pk_u4 = make_uint4(0u, 0u, 0u, 0u);
  if (t_local < 63) {
    pk_u4 = quantize_16_to_e4m3_u4(pk_f, 1.0f / sk_norm);
    *reinterpret_cast<uint4*>(PK_fp8 + off) = pk_u4;
    *reinterpret_cast<uint4*>(PV_fp8 + off) = quantize_16_to_e4m3_u4(pv_f, 1.0f / sv_blk);
  } else {
    *reinterpret_cast<uint4*>(PV_fp8 + off) = make_uint4(0u, 0u, 0u, 0u);
  }
  store_u4_to_smem_u8(s_fp8_t, t_local, c_seg, pk_u4);
  __syncthreads();

  const int64_t t_row_out = blk_idx * 64 + t_local;
  *reinterpret_cast<uint4*>(PK_T_fp8 + t_row_out * 64 + c_seg) =
      load_transposed_u4_from_smem_u8(s_fp8_t, t_local, c_seg);
}

}  // namespace

cudaError_t launch_pack_qkv_fp8(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* KV,
    const __nv_bfloat16* A,
    uint8_t* Q_fp8,
    uint8_t* K_fp8,
    uint8_t* V_T_fp8,
    float* scale_q,
    float* scale_k,
    float* scale_v,
    int B,
    int T,
    int H,
    int R,
    int L_phys,
    float max_val,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || (T & 63) != 0 || H <= 0 || max_val <= 0.0f) {
    return cudaErrorInvalidValue;
  }
  const bool a_vec_ok =
      (((2 * R) & 7) == 0) && ((L_phys & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
  dim3 grid(static_cast<unsigned int>(T >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(256u, 1u, 1u);
  mla_pack_qkv_fp8_kernel<false><<<grid, block, 0, stream>>>(
      Q, KV, A, Q_fp8, K_fp8, V_T_fp8, scale_q, scale_k, scale_v,
      T, H, R, L_phys, max_val, a_vec_ok);
  return cudaGetLastError();
}

cudaError_t launch_pack_mola_qkv_fp8(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K,
    const __nv_bfloat16* V,
    uint8_t* Q_fp8,
    uint8_t* K_fp8,
    uint8_t* V_T_fp8,
    float* scale_q,
    float* scale_k,
    float* scale_v,
    int B,
    int T,
    int H,
    float max_val,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || (T & 63) != 0 || H <= 0 || max_val <= 0.0f) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(static_cast<unsigned int>(T >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(256u, 1u, 1u);
  mla_pack_qkv_fp8_kernel<true><<<grid, block, 0, stream>>>(
      Q, K, V, Q_fp8, K_fp8, V_T_fp8, scale_q, scale_k, scale_v,
      T, H, 0, 0, max_val, true);
  return cudaGetLastError();
}

cudaError_t launch_pack_prefix_fp8(
    const __nv_bfloat16* PrefixK,
    const __nv_bfloat16* PrefixV,
    const uint8_t* active_mask,
    uint8_t* PK_fp8,
    uint8_t* PV_T_fp8,
    float* scale_pk,
    float* scale_pv,
    int B,
    int H,
    int NP,
    float max_val,
    cudaStream_t stream) {
  if (B <= 0 || H <= 0 || NP <= 0 || (NP & 63) != 0 || max_val <= 0.0f) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(static_cast<unsigned int>(NP >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(256u, 1u, 1u);
  mla_pack_prefix_fp8_kernel<<<grid, block, 0, stream>>>(
      PrefixK, PrefixV, active_mask, PK_fp8, PV_T_fp8, scale_pk, scale_pv, NP, max_val);
  return cudaGetLastError();
}

cudaError_t launch_pack_bwd_qkv_do_fp8(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* KV,
    const __nv_bfloat16* A,
    const __nv_bfloat16* DO_bhtd,
    const __nv_bfloat16* Out_bshd,
    const uint8_t* DO_fp8_in,
    uint8_t* Q_fp8,
    uint8_t* Q_T_fp8,
    uint8_t* K_fp8,
    uint8_t* K_T_fp8,
    uint8_t* V_fp8,
    uint8_t* DO_fp8,
    uint8_t* DO_T_fp8,
    float* scale_q,
    float* scale_k,
    float* scale_v,
    float* scale_do,
    float* delta_fp8,
    int B,
    int T,
    int H,
    int R,
    int L_phys,
    float max_val,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || (T & 63) != 0 || H <= 0 || max_val <= 0.0f) {
    return cudaErrorInvalidValue;
  }
  const bool a_vec_ok =
      (((2 * R) & 7) == 0) && ((L_phys & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
  dim3 grid(static_cast<unsigned int>(T >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(256u, 1u, 1u);
  mla_pack_bwd_qkv_do_fp8_kernel<false><<<grid, block, 0, stream>>>(
      Q, KV, A, DO_bhtd, Out_bshd, DO_fp8_in,
      Q_fp8, Q_T_fp8, K_fp8, K_T_fp8, V_fp8, DO_fp8, DO_T_fp8,
      scale_q, scale_k, scale_v, scale_do, nullptr, delta_fp8,
      T, H, R, L_phys, max_val, a_vec_ok);
  return cudaGetLastError();
}

cudaError_t launch_pack_bwd_mola_qkv_do_fp8(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K,
    const __nv_bfloat16* V,
    const __nv_bfloat16* DO_bshd,
    const __nv_bfloat16* Out_bshd,
    const uint8_t* DO_fp8_in,
    uint8_t* Q_fp8,
    uint8_t* Q_T_fp8,
    uint8_t* K_fp8,
    uint8_t* K_T_fp8,
    uint8_t* V_fp8,
    uint8_t* DO_fp8,
    uint8_t* DO_T_fp8,
    float* scale_q,
    float* scale_k,
    float* scale_v,
    float* scale_do,
    float* delta_bf16,
    float* delta_fp8,
    int B,
    int T,
    int H,
    float max_val,
    cudaStream_t stream) {
  if (B <= 0 || T <= 0 || (T & 63) != 0 || H <= 0 || max_val <= 0.0f) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(static_cast<unsigned int>(T >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(256u, 1u, 1u);
  mla_pack_bwd_qkv_do_fp8_kernel<true><<<grid, block, 0, stream>>>(
      Q, K, V, DO_bshd, Out_bshd, DO_fp8_in,
      Q_fp8, Q_T_fp8, K_fp8, K_T_fp8, V_fp8, DO_fp8, DO_T_fp8,
      scale_q, scale_k, scale_v, scale_do, delta_bf16, delta_fp8,
      T, H, 0, 0, max_val, true);
  return cudaGetLastError();
}

cudaError_t launch_pack_prefix_bwd_fp8(
    const __nv_bfloat16* PrefixK,
    const __nv_bfloat16* PrefixV,
    const uint8_t* active_mask,
    uint8_t* PK_fp8,
    uint8_t* PK_T_fp8,
    uint8_t* PV_fp8,
    float* scale_pk,
    float* scale_pv,
    int B,
    int H,
    int NP,
    float max_val,
    cudaStream_t stream) {
  if (B <= 0 || H <= 0 || NP <= 0 || (NP & 63) != 0 || max_val <= 0.0f) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(static_cast<unsigned int>(NP >> 6), static_cast<unsigned int>(B * H), 1u);
  dim3 block(256u, 1u, 1u);
  mla_pack_prefix_bwd_fp8_kernel<<<grid, block, 0, stream>>>(
      PrefixK, PrefixV, active_mask, PK_fp8, PK_T_fp8, PV_fp8, scale_pk, scale_pv, NP, max_val);
  return cudaGetLastError();
}

}  // namespace mla_landmark_sm120
