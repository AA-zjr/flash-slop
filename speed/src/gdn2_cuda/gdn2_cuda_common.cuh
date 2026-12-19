#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace gdn2_cuda {

#ifdef __CUDACC__

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

// 16-byte asynchronous global -> shared copy (sm_80 / sm_89 / sm_90 / sm_120).
// When pred == false, src-size = 0 zero-fills all 16 bytes in shared memory.
__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_ptr,
    const void* gmem_ptr,
    bool pred) {
  const uint32_t smem_addr = smem_u32addr(smem_ptr);
  const int src_bytes = pred ? 16 : 0;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :
      : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

// Warp-level ldmatrix.x4 (normal and transposed) for 16x16 BF16 tiles.
__device__ __forceinline__ void ldmatrix_x4(uint32_t d[4], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t d[4], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(smem_addr));
}

// Warp-level ldmatrix.x2 (normal and transposed) for 16x8 / 8x16 BF16 tiles.
__device__ __forceinline__ void ldmatrix_x2(uint32_t d[2], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1])
      : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t d[2], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1])
      : "r"(smem_addr));
}

// Warp-level Tensor Core BF16 MMA: D[16x8] = A[16x16] * B[16x8] + C[16x8]
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  const uint16_t u_lo = __bfloat16_as_ushort(lo);
  const uint16_t u_hi = __bfloat16_as_ushort(hi);
  return static_cast<uint32_t>(u_lo) | (static_cast<uint32_t>(u_hi) << 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
  return pack_bf16x2(__float2bfloat16(lo), __float2bfloat16(hi));
}

// Unpack 2 BF16 values from a uint32_t without taking local variable addresses (keeps SROA intact on sm_120a).
__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t u) {
  return make_float2(
      __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u & 0xffffu))),
      __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u >> 16))));
}

// Pack 4 FP32 values into 4 E5M2 bytes (little-endian: f0=byte0 .. f3=byte3).
// Compiles to two hardware cvt.rn.satfinite.e5m2x2.f32 instructions on sm_89+.
__device__ __forceinline__ uint32_t f32x4_to_e5m2x4_u32(
    float f0,
    float f1,
    float f2,
    float f3) {
  const __nv_fp8x2_storage_t p01 =
      __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E5M2);
  const __nv_fp8x2_storage_t p23 =
      __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E5M2);
  return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
}

// Fast device math helpers matching Triton / TileLang fast-math semantics.
__device__ __forceinline__ float fast_sigmoid(float x) {
  return __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_exp2(float x) {
  // Lowers to 1 MUFU.EX2 instruction via __expf(x * ln2) while remaining
  // transparent to NVVM/ptxas rematerialization (unlike opaque inline asm).
  return __expf(x * 0.6931471805599453125f);
}

// Atomic max for non-negative FP32 values (e.g., FP8 amax >= 0.0f).
__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
  if (val > 0.0f) {
    atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
  }
}

// Zero-bank-conflict XOR swizzles (preserve 8-bf16 / 16B alignment for cp.async + ldmatrix):
//   [*, 64] BF16 (128B/row, 8 x 16B chunks): chunk c -> c ^ (row & 7)
__device__ __forceinline__ int swz_bf16_64(int row, int col) {
  return (row << 6) + (col ^ ((row & 7) << 3));
}

//   [*, 32] BF16 (64B/row, 4 x 16B chunks): chunk c -> c ^ ((row >> 1) & 3)
//   Guarantees 8 consecutive rows hit all 8 distinct 4-bank groups (0 bank conflicts).
__device__ __forceinline__ int swz_bf16_32(int row, int col) {
  return (row << 5) + (col ^ (((row >> 1) & 3) << 3));
}

//   [*, 16] BF16 (32B/row, 2 x 16B chunks): chunk c -> c ^ ((row >> 2) & 1)
//   Guarantees 8 consecutive rows hit all 8 distinct 4-bank groups (0 bank conflicts).
__device__ __forceinline__ int swz_bf16_16(int row, int col) {
  return (row << 4) + (col ^ (((row >> 2) & 1) << 3));
}

//   [32, 64] FP32 (256B/row): col ^ (row & 31) -> 0 bank conflicts on column-wise 32-row scan.
__device__ __forceinline__ int swz_f32_32x64(int row, int col) {
  return (row << 6) + (col ^ (row & 31));
}

//   [32, 32] FP32 (128B/row): col ^ (row & 31) -> 0 bank conflicts on column-wise 32-row scan.
__device__ __forceinline__ int swz_f32_32x32(int row, int col) {
  return (row << 5) + (col ^ (row & 31));
}

#endif  // __CUDACC__

// ============================================================================
// M3a: Pure CUDA qkv_conv_silu_l2norm_w4_fwd (8 warps, <=31.7 KiB SMEM)
// ============================================================================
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
    cudaStream_t stream);

// ============================================================================
// M3b: Pure CUDA qkv_conv_silu_l2norm_w4_bwd (BF16 + Wave 27 FP8 E5M2 epilogue)
// ============================================================================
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
    cudaStream_t stream);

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
    cudaStream_t stream);

// ============================================================================
// M1a: Pure CUDA wy_intra_gate_bwd (8 warps, <=48 KiB SMEM, 2 CTAs/SM)
// ============================================================================
void launch_wy_intra_gate_bwd(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* b,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* g_org,
    const __nv_bfloat16* Akk,
    const __nv_bfloat16* h,
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* dh,
    const __nv_bfloat16* dv,
    const void* A_log,
    bool a_log_is_fp32,
    const void* dt_bias,
    bool dt_bias_is_fp32,
    __nv_bfloat16* dv2,
    __nv_bfloat16* dw,
    __nv_bfloat16* dq2,
    __nv_bfloat16* dk2,
    __nv_bfloat16* db2,
    __nv_bfloat16* dg_out,
    float* dA_log_f32,
    float* dt_bias_f32,
    int B,
    int T,
    int NT,
    int H,
    int K,
    int V,
    float scale,
    bool use_lower_bound,
    float lower_bound,
    float b_scale,
    bool fuse_bw_sigmoid,
    bool fuse_w_sigmoid,
    cudaStream_t stream);

// ============================================================================
// M2: Pure CUDA chunk_gdn2_bwd_dhu (4-stage cp.async reverse recurrence)
// ============================================================================
void launch_bwd_dhu(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const void* gk,
    bool gk_is_fp32,
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* A,
    const __nv_bfloat16* dv,
    const void* dht,
    bool dht_is_fp32,
    __nv_bfloat16* dh,
    float* dh0,
    __nv_bfloat16* dv2,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    float scale,
    bool gk_is_last_only,
    cudaStream_t stream);

void launch_rmsnorm_gate_lowrank_bwd(
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* o_pre,
    const __nv_bfloat16* g0,
    const __nv_bfloat16* gw,
    const __nv_bfloat16* gb,
    const void* norm_weight,
    bool norm_w_is_fp32,
    const float* rstd,
    __nv_bfloat16* do_core,
    __nv_bfloat16* dg0_out,
    void* d_norm_weight,
    void* dg_w,
    bool dgw_is_fp32,
    void* dg_b,
    bool dgb_is_fp32,
    bool accum_wgrad_inplace,
    bool accum_bgrad_inplace,
    float* partial_nw_f32,
    float* partial_dgw_f32,
    float* partial_dgb_f32,
    int64_t sdo_m,
    int64_t sdo_h,
    int64_t so_m,
    int64_t so_h,
    int64_t sg0_m,
    int64_t sgw_row,
    int64_t srstd_m,
    int64_t sdoc_m,
    int64_t sdoc_h,
    int64_t sdg0_m,
    int64_t sdgw_row,
    int M,
    int HV,
    int V,
    int R,
    int g_split,
    cudaStream_t stream);

void launch_conv_lowrank_intra_wy_fwd(
    const __nv_bfloat16* qkv_raw,
    const __nv_bfloat16* conv_prefix,
    const void* conv_weight,
    bool conv_weight_is_fp32,
    const void* conv_bias,
    bool conv_bias_is_fp32,
    const __nv_bfloat16* f0,
    const __nv_bfloat16* fw,
    const __nv_bfloat16* b0,
    const __nv_bfloat16* bw,
    const __nv_bfloat16* w0,
    const __nv_bfloat16* ww,
    const void* A_log,
    bool a_log_is_fp32,
    const void* dt_bias,
    bool dt_bias_is_fp32,
    __nv_bfloat16* Aqk_out,
    __nv_bfloat16* Akk_out,
    __nv_bfloat16* w_wy_out,
    __nv_bfloat16* u_wy_out,
    __nv_bfloat16* qg_out,
    __nv_bfloat16* kg_out,
    float* g_last_out,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* b_guarded_out,
    int64_t sq_b,
    int64_t sq_t,
    int64_t sp_b,
    int64_t sp_t,
    int64_t sf_b,
    int64_t sf_t,
    int64_t sb_b,
    int64_t sb_t,
    int64_t sw_b,
    int64_t sw_t,
    int64_t fw_stride,
    int64_t bw_stride,
    int64_t ww_stride,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int R_f,
    int R_b,
    int R_w,
    float eps,
    float scale,
    bool use_lower_bound,
    float lower_bound,
    float b_scale,
    bool use_bw_sigmoid,
    bool use_w_sigmoid,
    bool beta_guard,
    float beta_guard_margin,
    bool beta_guard_b_is_logits,
    bool save_qkv,
    bool store_akk,
    bool save_b_guarded,
    cudaStream_t stream);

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
    cudaStream_t stream);

void launch_fwd_h_o_rmsnorm(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const __nv_bfloat16* u,
    const void* gk,
    bool gk_is_fp32,
    bool gk_is_last_only,
    const __nv_bfloat16* A,
    const void* h0,
    bool h0_is_fp32,
    const float* h_init_cp,
    const int16_t* fwd_win_len,
    const uint8_t* head_has_weak_fwd,
    const void* norm_weight,
    bool norm_weight_is_fp32,
    float norm_eps,
    const __nv_bfloat16* out_gate_full,
    int64_t sog_b,
    int64_t sog_t,
    int64_t sog_h,
    const __nv_bfloat16* g0,
    int64_t sg0_m,
    const __nv_bfloat16* gw,
    int64_t sgw_row,
    const void* gb,
    bool gb_is_fp32,
    __nv_bfloat16* h_out,
    __nv_bfloat16* v_new_out,
    void* ht_out,
    bool ht_is_fp32,
    __nv_bfloat16* o_pre_out,
    float* rstd_out,
    __nv_bfloat16* bf16_y_out,
    uint8_t* fp8_out_row,
    uint8_t* fp8_out_col,
    const float* fp8_scale,
    float* fp8_amax,
    int B,
    int T,
    int NT,
    int P,
    int H,
    int HV,
    int K,
    int V,
    int R,
    float scale,
    cudaStream_t stream);

void launch_bwd_cp_fused(
    const __nv_bfloat16* qg,
    const __nv_bfloat16* kg,
    const __nv_bfloat16* w_wy,
    const void* g_last,
    bool g_last_is_fp32,
    bool gk_is_last_only,
    bool g_last_has_hv,
    const __nv_bfloat16* Aqk,
    bool aqk_has_hv,
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* b,
    int64_t b_stride_b,
    int64_t b_stride_t,
    const __nv_bfloat16* w_gate,
    int64_t w_stride_b,
    int64_t w_stride_t,
    const __nv_bfloat16* g_org,
    const __nv_bfloat16* Akk,
    bool akk_has_hv,
    const __nv_bfloat16* h,
    const __nv_bfloat16* do_ptr,
    const void* A_log,
    bool a_log_is_fp32,
    const void* dt_bias,
    bool dt_bias_is_fp32,
    const void* dh_init_cp,
    bool dh_init_is_fp32,
    const int16_t* bwd_win_len,
    const uint8_t* head_has_weak_bwd,
    __nv_bfloat16* dq,
    __nv_bfloat16* dk,
    __nv_bfloat16* dv_out,
    __nv_bfloat16* db,
    __nv_bfloat16* dw_gate,
    __nv_bfloat16* dg_org,
    float* dh0,
    float* dA_partial,
    float* dbias_partial,
    float* dA_log_f32,
    float* dt_bias_f32,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P_bwd,
    float scale,
    bool use_lower_bound,
    float lower_bound,
    float b_scale,
    bool fuse_bw_sigmoid,
    bool fuse_w_sigmoid,
    cudaStream_t stream);

}  // namespace gdn2_cuda
