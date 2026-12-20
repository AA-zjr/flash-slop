#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fp8_sm120_gemm {

constexpr int kGroupM = 8;

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

// Safe 16B async copy into SMEM (for cp.async control/fallback tile).
__device__ __forceinline__ void cp_async_cg_16_safe(
    uint8_t* smem_dst,
    const uint8_t* gmem_src,
    bool valid_row) {
  if (valid_row) {
    const uint32_t dst_addr = smem_u32addr(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :
        : "r"(dst_addr), "l"(gmem_src)
        : "memory");
  } else {
    *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
  }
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

// Warp-level FP8 {E4M3|E5M2} x {E4M3|E5M2} -> FP32 MMA (1024 FLOPs/clk/SM on sm_120a).
template <bool A_E5M2, bool B_E5M2>
__device__ __forceinline__ void mma_m16n8k32_fp8_f32(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
  if constexpr (!A_E5M2 && !B_E5M2) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
  } else if constexpr (A_E5M2 && !B_E5M2) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
  } else if constexpr (!A_E5M2 && B_E5M2) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
  }
}

// Warp-level FP8 {E4M3|E5M2} x {E4M3|E5M2} -> FP16 MMA (2x peak: 2048 FLOPs/clk/SM on sm_120a).
template <bool A_E5M2, bool B_E5M2>
__device__ __forceinline__ void mma_m16n8k32_fp8_f16(
    uint32_t& d0,
    uint32_t& d1,
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1,
    uint32_t c0,
    uint32_t c1) {
  if constexpr (!A_E5M2 && !B_E5M2) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(c0), "r"(c1));
  } else if constexpr (A_E5M2 && !B_E5M2) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e5m2.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(c0), "r"(c1));
  } else if constexpr (!A_E5M2 && B_E5M2) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e5m2.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(c0), "r"(c1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e5m2.e5m2.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(c0), "r"(c1));
  }
}

// Direct PTX .H0/.H1 f16x2 -> float2 unpack & accumulate (zero shift/mask, zero &local_var).
__device__ __forceinline__ void f16x2_add_to_f32x2(uint32_t h2, float& a0, float& a1) {
  float f0, f1;
  asm volatile(
      "{\n"
      "  .reg .b16 h0, h1;\n"
      "  mov.b32 {h0, h1}, %2;\n"
      "  cvt.f32.f16 %0, h0;\n"
      "  cvt.f32.f16 %1, h1;\n"
      "}\n"
      : "=f"(f0), "=f"(f1)
      : "r"(h2));
  a0 += f0;
  a1 += f1;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
  const uint16_t u_lo = __bfloat16_as_ushort(__float2bfloat16(lo));
  const uint16_t u_hi = __bfloat16_as_ushort(__float2bfloat16(hi));
  return static_cast<uint32_t>(u_lo) | (static_cast<uint32_t>(u_hi) << 16);
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t u) {
  return make_float2(
      __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u & 0xffffu))),
      __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u >> 16))));
}

// Pack two FP32 values into packed {lo_byte, hi_byte} E4M3FN uint16 (satfinite).
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_u16(float lo, float hi) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
}

// Pack two FP32 values into packed {lo_byte, hi_byte} E5M2 uint16 (satfinite).
__device__ __forceinline__ uint16_t f32x2_to_e5m2x2_u16(float lo, float hi) {
  uint16_t out;
  asm("cvt.rn.satfinite.e5m2x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
}

// Unpack packed {lo_byte, hi_byte} E4M3FN uint16 -> float2 (exact via FP16 intermediate).
__device__ __forceinline__ float2 e4m3x2_u16_to_f32x2(uint16_t u16) {
  float f0, f1;
  asm(
      "{\n"
      "  .reg .b32 h2;\n"
      "  .reg .b16 h0, h1;\n"
      "  cvt.rn.f16x2.e4m3x2 h2, %2;\n"
      "  mov.b32 {h0, h1}, h2;\n"
      "  cvt.f32.f16 %0, h0;\n"
      "  cvt.f32.f16 %1, h1;\n"
      "}\n"
      : "=f"(f0), "=f"(f1)
      : "h"(u16));
  return make_float2(f0, f1);
}

// Fast hardware MUFU.EX2 + MUFU.RCP sigmoid (~22-bit accuracy, zero NaN on extremes).
__device__ __forceinline__ float fast_sigmoid_f32(float x) {
  constexpr float kNegLog2E = -1.4426950408889634074f;
  float ex;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(x * kNegLog2E));
  float sig;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(1.0f + ex));
  return sig;
}

__device__ __forceinline__ float rcp_approx_ftz_f32(float x) {
  float out;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  return v;
}

// .cg-guarded non-negative FP32 atomicMax (exact semantic match to TE DelayedScaling amax).
__device__ __forceinline__ void atomic_max_f32_cg(int32_t* amax_i32_ptr, float val) {
  const int32_t val_i32 = __float_as_int(fmaxf(val, 0.0f));
  if (val_i32 > __ldcg(amax_i32_ptr)) {
    atomicMax(amax_i32_ptr, val_i32);
  }
}

// Exact bit-for-bit match to hardware CU_TENSOR_MAP_SWIZZLE_64B (Swizzle<2,4,3>)
// and CU_TENSOR_MAP_SWIZZLE_128B (Swizzle<3,4,3>).
template <int BK>
__device__ __forceinline__ int swz_fp8_byte(int row, int chunk_16b) {
  if constexpr (BK == 64) {
    const int swz_c = chunk_16b ^ ((row >> 1) & 3);
    return (row << 6) + (swz_c << 4);
  } else {
    static_assert(BK == 128, "Only BK=64 (SWIZZLE_64B) and BK=128 (SWIZZLE_128B) supported");
    const int swz_c = chunk_16b ^ (row & 7);
    return (row << 7) + (swz_c << 4);
  }
}

template <
    int BK,
    int kMTiles,
    int kNTiles,
    int kNPairs,
    bool USE_F32_MMA,
    bool USE_ZERO_C,
    bool DO_PROMO,
    int KS,
    int kSubSteps,
    bool A_E5M2 = false,
    bool B_E5M2 = false>
__device__ __forceinline__ void run_ks_step(
    const uint8_t* __restrict__ sA,
    const uint8_t* __restrict__ sB,
    float (&acc_f32)[kMTiles][kNTiles][4],
    uint32_t (&acc_f16)[kMTiles][kNTiles][2],
    uint32_t (&a_frag)[kMTiles][4],
    uint32_t (&b_frag)[2][4],
    int warp_row_base,
    int warp_col_base,
    int a_lane_r,
    int a_lane_c,
    int b_lane_r,
    int b_lane_c) {
  constexpr int c_base = KS << 1;

#pragma unroll
  for (int np = 0; np < kNPairs; ++np) {
    const int cur = np & 1;
    const int nxt = cur ^ 1;

    // Prefetch next B pair (or next ks np=0 into b_frag[0] on final np).
    if (np + 1 < kNPairs) {
      const int r_b_nxt = warp_col_base + ((np + 1) << 4) + b_lane_r;
      ldmatrix_x4(
          b_frag[nxt],
          smem_u32addr(sB + swz_fp8_byte<BK>(r_b_nxt, c_base | b_lane_c)));
    } else if constexpr (KS + 1 < kSubSteps) {
      const int r_b_nxt = warp_col_base + b_lane_r;
      ldmatrix_x4(
          b_frag[nxt],
          smem_u32addr(sB + swz_fp8_byte<BK>(r_b_nxt, ((KS + 1) << 1) | b_lane_c)));
    }

#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      if constexpr (USE_F32_MMA) {
        mma_m16n8k32_fp8_f32<A_E5M2, B_E5M2>(
            acc_f32[mi][np * 2 + 0], a_frag[mi], b_frag[cur][0], b_frag[cur][1]);
        mma_m16n8k32_fp8_f32<A_E5M2, B_E5M2>(
            acc_f32[mi][np * 2 + 1], a_frag[mi], b_frag[cur][2], b_frag[cur][3]);
      } else if constexpr (USE_ZERO_C) {
        // Window start: feed hardware zero (0u -> RZ), zero SEL & zero acc_f16=0u moves!
        mma_m16n8k32_fp8_f16<A_E5M2, B_E5M2>(
            acc_f16[mi][np * 2 + 0][0],
            acc_f16[mi][np * 2 + 0][1],
            a_frag[mi],
            b_frag[cur][0],
            b_frag[cur][1],
            0u,
            0u);
        mma_m16n8k32_fp8_f16<A_E5M2, B_E5M2>(
            acc_f16[mi][np * 2 + 1][0],
            acc_f16[mi][np * 2 + 1][1],
            a_frag[mi],
            b_frag[cur][2],
            b_frag[cur][3],
            0u,
            0u);
      } else {
        mma_m16n8k32_fp8_f16<A_E5M2, B_E5M2>(
            acc_f16[mi][np * 2 + 0][0],
            acc_f16[mi][np * 2 + 0][1],
            a_frag[mi],
            b_frag[cur][0],
            b_frag[cur][1],
            acc_f16[mi][np * 2 + 0][0],
            acc_f16[mi][np * 2 + 0][1]);
        mma_m16n8k32_fp8_f16<A_E5M2, B_E5M2>(
            acc_f16[mi][np * 2 + 1][0],
            acc_f16[mi][np * 2 + 1][1],
            a_frag[mi],
            b_frag[cur][2],
            b_frag[cur][3],
            acc_f16[mi][np * 2 + 1][0],
            acc_f16[mi][np * 2 + 1][1]);
      }

      // After final use of a_frag[mi] in this ks, prefetch next ks a_frag[mi] in-place!
      if constexpr (KS + 1 < kSubSteps) {
        if (np == kNPairs - 1) {
          const int r_a = warp_row_base + (mi << 4) + a_lane_r;
          ldmatrix_x4(
              a_frag[mi],
              smem_u32addr(sA + swz_fp8_byte<BK>(r_a, ((KS + 1) << 1) | a_lane_c)));
        }
      }
    }

    // Interleaved FP16 -> FP32 Promotion: overlap previous np's promotion with current np's MMAs!
    if constexpr (!USE_F32_MMA && DO_PROMO) {
      if (np > 0) {
        const int prev_n0 = (np - 1) * 2;
        const int prev_n1 = prev_n0 + 1;
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          f16x2_add_to_f32x2(
              acc_f16[mi][prev_n0][0], acc_f32[mi][prev_n0][0], acc_f32[mi][prev_n0][1]);
          f16x2_add_to_f32x2(
              acc_f16[mi][prev_n0][1], acc_f32[mi][prev_n0][2], acc_f32[mi][prev_n0][3]);
          f16x2_add_to_f32x2(
              acc_f16[mi][prev_n1][0], acc_f32[mi][prev_n1][0], acc_f32[mi][prev_n1][1]);
          f16x2_add_to_f32x2(
              acc_f16[mi][prev_n1][1], acc_f32[mi][prev_n1][2], acc_f32[mi][prev_n1][3]);
        }
      }
    }
  }  // end np

  // Finish promoting only the final np pair (1/4 of total).
  if constexpr (!USE_F32_MMA && DO_PROMO) {
    const int last_n0 = (kNPairs - 1) * 2;
    const int last_n1 = last_n0 + 1;
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      f16x2_add_to_f32x2(
          acc_f16[mi][last_n0][0], acc_f32[mi][last_n0][0], acc_f32[mi][last_n0][1]);
      f16x2_add_to_f32x2(
          acc_f16[mi][last_n0][1], acc_f32[mi][last_n0][2], acc_f32[mi][last_n0][3]);
      f16x2_add_to_f32x2(
          acc_f16[mi][last_n1][0], acc_f32[mi][last_n1][0], acc_f32[mi][last_n1][1]);
      f16x2_add_to_f32x2(
          acc_f16[mi][last_n1][1], acc_f32[mi][last_n1][2], acc_f32[mi][last_n1][3]);
    }
  }
}

template <
    int BM,
    int BN,
    int BK,
    int kMTiles,
    int kNTiles,
    int kNPairs,
    bool USE_F32_MMA,
    int PROMO_STEPS,
    bool A_E5M2 = false,
    bool B_E5M2 = false>
__device__ __forceinline__ void compute_stage_interleaved(
    const uint8_t* __restrict__ sA,
    const uint8_t* __restrict__ sB,
    float (&acc_f32)[kMTiles][kNTiles][4],
    uint32_t (&acc_f16)[kMTiles][kNTiles][2],
    uint32_t (&a_frag)[kMTiles][4],
    uint32_t (&b_frag)[2][4],
    int warp_row_base,
    int warp_col_base,
    int a_lane_r,
    int a_lane_c,
    int b_lane_r,
    int b_lane_c,
    int kt,
    int num_k_tiles) {
  constexpr int kSubSteps = BK / 32;  // 2 for BK=64, 4 for BK=128

  if constexpr (USE_F32_MMA) {
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, true, false, false, 0, kSubSteps, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, true, false, false, 1, kSubSteps, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    if constexpr (kSubSteps == 4) {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, true, false, false, 2, kSubSteps, A_E5M2, B_E5M2>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, true, false, false, 3, kSubSteps, A_E5M2, B_E5M2>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    }
  } else if constexpr (BK == 64 && PROMO_STEPS == 2) {
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 0, 2, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, 1, 2, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
  } else if constexpr (BK == 128 && PROMO_STEPS == 2) {
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 0, 4, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, 1, 4, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 2, 4, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, 3, 4, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
  } else if constexpr (BK == 128 && PROMO_STEPS == 4) {
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 0, 4, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 1, 4, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 2, 4, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, 3, 4, A_E5M2, B_E5M2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
  } else {
    constexpr int kStagePeriod = PROMO_STEPS / kSubSteps;  // 2 or 4
    const bool win_start = ((kt & (kStagePeriod - 1)) == 0);
    const bool win_end =
        ((kt & (kStagePeriod - 1)) == (kStagePeriod - 1)) || (kt == num_k_tiles - 1);
    if (win_start) {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 0, kSubSteps, A_E5M2, B_E5M2>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    } else {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 0, kSubSteps, A_E5M2, B_E5M2>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    }
    if constexpr (kSubSteps == 4) {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 1, 4, A_E5M2, B_E5M2>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 2, 4, A_E5M2, B_E5M2>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    }
    if (win_end) {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, kSubSteps - 1, kSubSteps, A_E5M2, B_E5M2>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    } else {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, kSubSteps - 1, kSubSteps, A_E5M2, B_E5M2>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    }
  }
}

// Dynamic driver entry point lookup for cuTensorMapEncodeTiled (zero -lcuda link dependency).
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
  if (cached != nullptr) {
    return cached;
  }
  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
  const cudaError_t err =
      cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status);
  if (err == cudaSuccess && status == cudaDriverEntryPointSuccess && ptr != nullptr) {
    cached = reinterpret_cast<CuTensorMapEncodeTiledFn>(ptr);
  }
  return cached;
}

template <int BOX_ROWS, int BK>
inline cudaError_t encode_fp8_tma_2d(
    CUtensorMap* desc,
    const uint8_t* base_ptr,
    int rows,
    int K) {
  auto fn = get_encode_tiled_fn();
  if (fn == nullptr) {
    return cudaErrorUnsupportedPtxVersion;
  }
  const cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(rows)};
  const cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(K)};
  const cuuint32_t box_dim[2] = {static_cast<cuuint32_t>(BK), static_cast<cuuint32_t>(BOX_ROWS)};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  constexpr CUtensorMapSwizzle kSwizzle =
      (BK == 64) ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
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
      kSwizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return (res == CUDA_SUCCESS) ? cudaSuccess : cudaErrorInvalidValue;
}

}  // namespace fp8_sm120_gemm
