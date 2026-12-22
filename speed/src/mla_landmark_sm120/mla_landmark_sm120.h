#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mla_landmark_sm120 {

// Overflow-free per-64-block E4M3FN magnitude caps:
//   - f16_safe: 64 * 28^2 = 50,176 < 65,504 (strictly overflow-free in FP16 MMA!)
//               and P*V: 63 * 32 * 28 = 56,448 < 65,504 (strictly overflow-free!)
//   - f32:      full E4M3FN range 448.0f with FP32 MMA accumulation.
constexpr float kQkvCapF16Safe = 28.0f;
constexpr float kPScaleF16Safe = 32.0f;
constexpr float kQkvCapF32 = 448.0f;
constexpr float kPScaleF32 = 256.0f;

#ifdef __CUDACC__
__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

// Exact bit-for-bit match to CU_TENSOR_MAP_SWIZZLE_64B (BK = 64 bytes).
__device__ __forceinline__ int swz_fp8_64b(int row, int chunk_16b) {
  const int swz_c = chunk_16b ^ ((row >> 1) & 3);
  return (row << 6) + (swz_c << 4);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, int arrive_count) {
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], %1;\n"
      :
      : "r"(mbar_addr), "r"(arrive_count)
      : "memory");
}

__device__ __forceinline__ void mbar_inval(uint32_t mbar_addr) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" : : "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
      :
      : "r"(mbar_addr), "r"(tx_bytes)
      : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint32_t mbar_addr, int phase) {
  asm volatile(
      "{\n"
      "  .reg .pred P1;\n"
      "LAB_WAIT_%=:\n"
      "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "  @!P1 bra LAB_WAIT_%=;\n"
      "}\n"
      :
      : "r"(mbar_addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t smem_addr,
    const CUtensorMap* tma_desc,
    int coord_x,
    int coord_y,
    uint32_t mbar_addr) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n"
      :
      : "r"(smem_addr), "l"(tma_desc), "r"(coord_x), "r"(coord_y), "r"(mbar_addr)
      : "memory");
}
#endif

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&d)[4], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(smem_addr));
}

// Warp-level FP8 E4M3 x E4M3 -> FP32 MMA (1024 FLOPs/clk/SM on sm_120a).
__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// Warp-level FP8 E4M3 x E4M3 -> FP16 MMA (2048 FLOPs/clk/SM = 4x BF16 on sm_120a).
__device__ __forceinline__ void mma_m16n8k32_e4m3_f16(
    uint32_t& d0,
    uint32_t& d1,
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1,
    uint32_t c0,
    uint32_t c1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, "
      "{%2, %3, %4, %5}, "
      "{%6, %7}, "
      "{%8, %9};\n"
      : "=r"(d0), "=r"(d1)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(c0), "r"(c1));
}

// Warp-level BF16 x BF16 -> FP32 MMA (used for exact diagonal causal block).
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

__device__ __forceinline__ float2 f16x2_to_f32x2(uint32_t h2) {
  float f0, f1;
  asm("{\n"
      "  .reg .b16 h0, h1;\n"
      "  mov.b32 {h0, h1}, %2;\n"
      "  cvt.f32.f16 %0, h0;\n"
      "  cvt.f32.f16 %1, h1;\n"
      "}\n"
      : "=f"(f0), "=f"(f1)
      : "r"(h2));
  return make_float2(f0, f1);
}

__device__ __forceinline__ uint32_t f32x2_to_f16x2_u32(float lo, float hi) {
  uint32_t r;
  asm("{\n"
      "  .reg .b16 h0, h1;\n"
      "  cvt.rn.f16.f32 h0, %1;\n"
      "  cvt.rn.f16.f32 h1, %2;\n"
      "  mov.b32 %0, {h0, h1};\n"
      "}\n"
      : "=r"(r)
      : "f"(lo), "f"(hi));
  return r;
}

__device__ __forceinline__ uint32_t hmax2_u32(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float rcp_approx_ftz(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
  const uint16_t u_lo = __bfloat16_as_ushort(__float2bfloat16(lo));
  const uint16_t u_hi = __bfloat16_as_ushort(__float2bfloat16(hi));
  return static_cast<uint32_t>(u_lo) | (static_cast<uint32_t>(u_hi) << 16);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_u16(float lo, float hi) {
  return static_cast<uint16_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float2 e4m3x2_u16_to_f32x2(uint16_t u) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u));
  return f16x2_to_f32x2(h2);
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t u) {
  const __nv_bfloat16 lo = __ushort_as_bfloat16(static_cast<uint16_t>(u & 0xffffu));
  const __nv_bfloat16 hi = __ushort_as_bfloat16(static_cast<uint16_t>(u >> 16));
  return make_float2(__bfloat162float(lo), __bfloat162float(hi));
}

// Pack two adjacent 8-col tiles (e4m3x2 each) from 4-lane quad into mma.m16n8k32 A-operand uint32.
__device__ __forceinline__ uint32_t pack_quad_16cols_e4m3(
    uint16_t lo16,
    uint16_t hi16,
    int group,
    int tid) {
  const uint32_t both = static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16);
  const int src_a = (group << 2) | ((tid & 1) << 1);
  const int src_b = src_a | 1;
  const uint32_t va = __shfl_sync(0xffffffffu, both, src_a);
  const uint32_t vb = __shfl_sync(0xffffffffu, both, src_b);
  return (tid < 2) ? __byte_perm(va, vb, 0x5410u) : __byte_perm(va, vb, 0x7632u);
}

using CuTensorMapEncodeTiledFn = CUresult (*)(
    CUtensorMap*,
    CUtensorMapDataType,
    cuuint32_t,
    void*,
    const cuuint64_t*,
    const cuuint64_t*,
    const cuuint32_t*,
    const cuuint32_t*,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);

inline CuTensorMapEncodeTiledFn get_encode_tiled_fn() {
  static CuTensorMapEncodeTiledFn cached = nullptr;
  static bool initialized = false;
  if (initialized) {
    return cached;
  }
  initialized = true;
  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
  const cudaError_t err =
      cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status);
  if (err == cudaSuccess && status == cudaDriverEntryPointSuccess && ptr != nullptr) {
    cached = reinterpret_cast<CuTensorMapEncodeTiledFn>(ptr);
  }
  return cached;
}

inline cudaError_t encode_fp8_tma_64x64(
    CUtensorMap* desc,
    const uint8_t* base_ptr,
    int64_t rows) {
  auto fn = get_encode_tiled_fn();
  if (fn == nullptr) {
    return cudaErrorUnsupportedPtxVersion;
  }
  const cuuint64_t global_dim[2] = {64ull, static_cast<cuuint64_t>(rows)};
  const cuuint64_t global_strides[1] = {64ull};
  const cuuint32_t box_dim[2] = {64u, 64u};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  const CUresult res = fn(
      desc,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      2u,
      const_cast<void*>(static_cast<const void*>(base_ptr)),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return (res == CUDA_SUCCESS) ? cudaSuccess : cudaErrorInvalidValue;
}
#endif  // __CUDACC__

// Host C++ launcher declarations.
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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

// U-MoLT MoLA contiguous BSHD Q/K/V [B, T, H, 64] + strict/inclusive causal launchers.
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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

// U-MoLT P1-B: Pack KV + QK-RMSNorm(64) & Fast D=64 QK-RMSNorm.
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
    cudaStream_t stream);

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
    cudaStream_t stream);

cudaError_t launch_umolt_rmsnorm64_fwd(
    const __nv_bfloat16* X,
    const void* W,
    __nv_bfloat16* Y,
    float* Rstd_out,
    int64_t N_rows,
    float eps,
    bool save_rstd,
    bool w_is_f32,
    cudaStream_t stream);

cudaError_t launch_umolt_rmsnorm64_bwd(
    const __nv_bfloat16* DY,
    const __nv_bfloat16* X,
    const void* W,
    const float* Rstd,
    __nv_bfloat16* DX,
    float* DW_out,
    int64_t N_rows,
    bool w_is_f32,
    cudaStream_t stream);

// U-MoLT P1-C: Direct 1..4-slot Depth Merge Forward & Backward (D=64, G=1).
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
    cudaStream_t stream);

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
    cudaStream_t stream);

}  // namespace mla_landmark_sm120
