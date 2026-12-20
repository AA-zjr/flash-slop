#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fp8_sm120_gemm {

namespace {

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

// Warp-level FP8 E4M3 x E4M3 -> FP32 MMA (control baseline: 1024 FLOPs/clk/SM on sm_120a).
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

// Warp-level FP8 E4M3 x E4M3 -> FP16 MMA (full-rate 2x: 2048 FLOPs/clk/SM on sm_120a).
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
    int kSubSteps>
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
        mma_m16n8k32_e4m3_f32(
            acc_f32[mi][np * 2 + 0], a_frag[mi], b_frag[cur][0], b_frag[cur][1]);
        mma_m16n8k32_e4m3_f32(
            acc_f32[mi][np * 2 + 1], a_frag[mi], b_frag[cur][2], b_frag[cur][3]);
      } else if constexpr (USE_ZERO_C) {
        // Window start: feed hardware zero (0u -> RZ), zero SEL & zero acc_f16=0u moves!
        mma_m16n8k32_e4m3_f16(
            acc_f16[mi][np * 2 + 0][0],
            acc_f16[mi][np * 2 + 0][1],
            a_frag[mi],
            b_frag[cur][0],
            b_frag[cur][1],
            0u,
            0u);
        mma_m16n8k32_e4m3_f16(
            acc_f16[mi][np * 2 + 1][0],
            acc_f16[mi][np * 2 + 1][1],
            a_frag[mi],
            b_frag[cur][2],
            b_frag[cur][3],
            0u,
            0u);
      } else {
        mma_m16n8k32_e4m3_f16(
            acc_f16[mi][np * 2 + 0][0],
            acc_f16[mi][np * 2 + 0][1],
            a_frag[mi],
            b_frag[cur][0],
            b_frag[cur][1],
            acc_f16[mi][np * 2 + 0][0],
            acc_f16[mi][np * 2 + 0][1]);
        mma_m16n8k32_e4m3_f16(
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
    int PROMO_STEPS>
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
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, true, false, false, 0, kSubSteps>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, true, false, false, 1, kSubSteps>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    if constexpr (kSubSteps == 4) {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, true, false, false, 2, kSubSteps>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, true, false, false, 3, kSubSteps>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    }
  } else if constexpr (BK == 64 && PROMO_STEPS == 2) {
    // Compile-time exact: ks=0 zero-inits, ks=1 promotes! Zero branches, zero SEL!
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 0, 2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, 1, 2>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
  } else if constexpr (BK == 128 && PROMO_STEPS == 2) {
    // Two K=64 windows inside each BK=128 stage: zero branches, zero SEL!
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 0, 4>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, 1, 4>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 2, 4>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, 3, 4>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
  } else if constexpr (BK == 128 && PROMO_STEPS == 4) {
    // Exact 1-to-1 match: 1 BK=128 stage = 1 K=128 promotion window! Zero branches, zero SEL!
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 0, 4>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 1, 4>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 2, 4>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, 3, 4>(
        sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
  } else {
    // Multi-stage window: (BK=64, P=4/8) or (BK=128, P=8). Uniform CTA-wide branch -> 0 SEL!
    constexpr int kStagePeriod = PROMO_STEPS / kSubSteps;  // 2 or 4
    const bool win_start = ((kt & (kStagePeriod - 1)) == 0);
    const bool win_end =
        ((kt & (kStagePeriod - 1)) == (kStagePeriod - 1)) || (kt == num_k_tiles - 1);
    if (win_start) {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, true, false, 0, kSubSteps>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    } else {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 0, kSubSteps>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    }
    if constexpr (kSubSteps == 4) {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 1, 4>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, 2, 4>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    }
    if (win_end) {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, true, kSubSteps - 1, kSubSteps>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    } else {
      run_ks_step<BK, kMTiles, kNTiles, kNPairs, false, false, false, kSubSteps - 1, kSubSteps>(
          sA, sB, acc_f32, acc_f16, a_frag, b_frag, warp_row_base, warp_col_base, a_lane_r, a_lane_c, b_lane_r, b_lane_c);
    }
  }
}

template <int BM, int BN, int kThreads, int kMTiles, int kNTiles>
__device__ __forceinline__ void store_epilogue(
    uint4* __restrict__ smem_raw_u4,
    void* __restrict__ C,
    const float (&acc_f32)[kMTiles][kNTiles][4],
    float scale_ab,
    int row_cta,
    int col_cta,
    int warp_row_base,
    int warp_col_base,
    int group_id_lane,
    int tid_in_group,
    int tid,
    int M,
    int N,
    bool out_bf16,
    bool accumulate) {
  if (out_bf16) {
    constexpr int kEpiStride = BN + 8;
    __nv_bfloat16* s_epi = reinterpret_cast<__nv_bfloat16*>(smem_raw_u4);
    __nv_bfloat16* C_bf16 = reinterpret_cast<__nv_bfloat16*>(C);
    const bool n_even = ((N & 1) == 0);

#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int local_r0 = warp_row_base + (mi << 4) + group_id_lane;
      const int local_r1 = local_r0 + 8;
      const int global_r0 = row_cta + local_r0;
      const int global_r1 = row_cta + local_r1;
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        const int local_c0 = warp_col_base + (ni << 3) + (tid_in_group << 1);
        const int global_c0 = col_cta + local_c0;
        float v0 = acc_f32[mi][ni][0] * scale_ab;
        float v1 = acc_f32[mi][ni][1] * scale_ab;
        float v2 = acc_f32[mi][ni][2] * scale_ab;
        float v3 = acc_f32[mi][ni][3] * scale_ab;

        if (accumulate) {
          if (global_r0 < M) {
            const int64_t off0 = static_cast<int64_t>(global_r0) * N + global_c0;
            if (n_even && (global_c0 + 1 < N)) {
              const uint32_t old0 = *reinterpret_cast<const uint32_t*>(C_bf16 + off0);
              const float2 o0 = bf16x2_u32_to_f32x2(old0);
              v0 += o0.x;
              v1 += o0.y;
            } else {
              if (global_c0 < N) v0 += __bfloat162float(C_bf16[off0]);
              if (global_c0 + 1 < N) v1 += __bfloat162float(C_bf16[off0 + 1]);
            }
          }
          if (global_r1 < M) {
            const int64_t off1 = static_cast<int64_t>(global_r1) * N + global_c0;
            if (n_even && (global_c0 + 1 < N)) {
              const uint32_t old1 = *reinterpret_cast<const uint32_t*>(C_bf16 + off1);
              const float2 o1 = bf16x2_u32_to_f32x2(old1);
              v2 += o1.x;
              v3 += o1.y;
            } else {
              if (global_c0 < N) v2 += __bfloat162float(C_bf16[off1]);
              if (global_c0 + 1 < N) v3 += __bfloat162float(C_bf16[off1 + 1]);
            }
          }
        }

        *reinterpret_cast<uint32_t*>(s_epi + local_r0 * kEpiStride + local_c0) =
            f32x2_to_bf16x2_u32(v0, v1);
        *reinterpret_cast<uint32_t*>(s_epi + local_r1 * kEpiStride + local_c0) =
            f32x2_to_bf16x2_u32(v2, v3);
      }
    }

    __syncthreads();

    constexpr int kVecCols = BN / 8;
    constexpr int kTotalVecs = BM * kVecCols;
    constexpr int kStoreIters = kTotalVecs / kThreads;
    static_assert(kTotalVecs % kThreads == 0, "Epilogue store vectors must divide kThreads");

    const bool n_vec_aligned = ((N & 7) == 0);
#pragma unroll
    for (int it = 0; it < kStoreIters; ++it) {
      const int vec_idx = tid + it * kThreads;
      const int r = vec_idx / kVecCols;
      const int c_vec = vec_idx % kVecCols;
      const int local_c = c_vec << 3;
      const int global_r = row_cta + r;
      const int global_c = col_cta + local_c;
      if (global_r < M) {
        if (n_vec_aligned && (global_c + 8 <= N)) {
          const uint4 pack =
              *reinterpret_cast<const uint4*>(s_epi + r * kEpiStride + local_c);
          *reinterpret_cast<uint4*>(
              C_bf16 + static_cast<int64_t>(global_r) * N + global_c) = pack;
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            if (global_c + e < N) {
              C_bf16[static_cast<int64_t>(global_r) * N + global_c + e] =
                  s_epi[r * kEpiStride + local_c + e];
            }
          }
        }
      }
    }
  } else {
    float* C_f32 = reinterpret_cast<float*>(C);
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int global_r0 = row_cta + warp_row_base + (mi << 4) + group_id_lane;
      const int global_r1 = global_r0 + 8;
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        const int global_c0 = col_cta + warp_col_base + (ni << 3) + (tid_in_group << 1);
        const float v0 = acc_f32[mi][ni][0] * scale_ab;
        const float v1 = acc_f32[mi][ni][1] * scale_ab;
        const float v2 = acc_f32[mi][ni][2] * scale_ab;
        const float v3 = acc_f32[mi][ni][3] * scale_ab;

        if (global_r0 < M) {
          float* dst0 = C_f32 + static_cast<int64_t>(global_r0) * N + global_c0;
          if (global_c0 < N) {
            if (accumulate) dst0[0] += v0;
            else dst0[0] = v0;
          }
          if (global_c0 + 1 < N) {
            if (accumulate) dst0[1] += v1;
            else dst0[1] = v1;
          }
        }
        if (global_r1 < M) {
          float* dst1 = C_f32 + static_cast<int64_t>(global_r1) * N + global_c0;
          if (global_c0 < N) {
            if (accumulate) dst1[0] += v2;
            else dst1[0] = v2;
          }
          if (global_c0 + 1 < N) {
            if (accumulate) dst1[1] += v3;
            else dst1[1] = v3;
          }
        }
      }
    }
  }
}

// =========================================================================
// Deterministic Split-K Reduction Epilogue (for small-M/N, huge-K Wgrad)
// =========================================================================
__global__ __launch_bounds__(256, 4) void fp8_sm120_splitk_reduce_kernel(
    const float* __restrict__ partial,
    void* __restrict__ C,
    float scale_ab,
    const float* __restrict__ scale_a_ptr,
    const float* __restrict__ scale_b_ptr,
    int64_t total_elems,
    int split_k,
    bool out_bf16,
    bool accumulate) {
  const float eff_scale =
      (scale_a_ptr != nullptr && scale_b_ptr != nullptr)
          ? ((*scale_a_ptr) * (*scale_b_ptr))
          : scale_ab;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int64_t vec_idx = idx * 4;
  if (vec_idx + 4 <= total_elems && ((total_elems & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(C) & 15u) == 0u)) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
      const float4 p = *reinterpret_cast<const float4*>(
          partial + static_cast<int64_t>(sp) * total_elems + vec_idx);
      s0 += p.x;
      s1 += p.y;
      s2 += p.z;
      s3 += p.w;
    }
    s0 *= eff_scale;
    s1 *= eff_scale;
    s2 *= eff_scale;
    s3 *= eff_scale;
    if (out_bf16) {
      __nv_bfloat16* C_bf16 = reinterpret_cast<__nv_bfloat16*>(C);
      if (accumulate) {
        const uint2 old_u = *reinterpret_cast<const uint2*>(C_bf16 + vec_idx);
        const float2 o01 = bf16x2_u32_to_f32x2(old_u.x);
        const float2 o23 = bf16x2_u32_to_f32x2(old_u.y);
        s0 += o01.x;
        s1 += o01.y;
        s2 += o23.x;
        s3 += o23.y;
      }
      uint2 out_u;
      out_u.x = f32x2_to_bf16x2_u32(s0, s1);
      out_u.y = f32x2_to_bf16x2_u32(s2, s3);
      *reinterpret_cast<uint2*>(C_bf16 + vec_idx) = out_u;
    } else {
      float* C_f32 = reinterpret_cast<float*>(C);
      if (accumulate) {
        const float4 old_f = *reinterpret_cast<const float4*>(C_f32 + vec_idx);
        s0 += old_f.x;
        s1 += old_f.y;
        s2 += old_f.z;
        s3 += old_f.w;
      }
      *reinterpret_cast<float4*>(C_f32 + vec_idx) = make_float4(s0, s1, s2, s3);
    }
    return;
  }
  for (int e = 0; e < 4; ++e) {
    const int64_t off = vec_idx + e;
    if (off >= total_elems) return;
    float acc = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
      acc += partial[static_cast<int64_t>(sp) * total_elems + off];
    }
    acc *= eff_scale;
    if (out_bf16) {
      __nv_bfloat16* C_bf16 = reinterpret_cast<__nv_bfloat16*>(C);
      if (accumulate) {
        acc += __bfloat162float(C_bf16[off]);
      }
      C_bf16[off] = __float2bfloat16(acc);
    } else {
      float* C_f32 = reinterpret_cast<float*>(C);
      if (accumulate) {
        C_f32[off] += acc;
      } else {
        C_f32[off] = acc;
      }
    }
  }
}

// =========================================================================
// Kernel A: Native sm_120a Single-CTA TMA + mbarrier + Interleaved Promotion
// =========================================================================
template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_F32_MMA,
    int PROMO_STEPS,
    bool SPLIT_K>
__global__ __launch_bounds__(
    WARPS_M * WARPS_N * 32,
    (STAGES * (BM + BN) * BK + 64 <= 48128 ? 2 : 1))
void fp8_gemm_tn_sm120_tma_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    void* __restrict__ C,
    float scale_ab,
    const float* __restrict__ scale_a_ptr,
    const float* __restrict__ scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    int64_t split_out_stride,
    bool out_bf16,
    bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kWarps = WARPS_M * WARPS_N;
  constexpr int kThreads = kWarps * 32;
  constexpr int kWM = BM / WARPS_M;
  constexpr int kWN = BN / WARPS_N;
  constexpr int kMTiles = kWM / 16;
  constexpr int kNTiles = kWN / 8;
  constexpr int kNPairs = kNTiles / 2;
  static_assert((kNPairs & 1) == 0, "kNPairs must be even");
  static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");
  static_assert(
      USE_F32_MMA || PROMO_STEPS == 2 || PROMO_STEPS == 4 || PROMO_STEPS == 8,
      "PROMO_STEPS must be 2, 4, or 8");

  extern __shared__ uint4 smem_raw_u4[];
  uint8_t* smem_bytes = reinterpret_cast<uint8_t*>(smem_raw_u4);
  constexpr int kStageBytesA = BM * BK;
  constexpr int kStageBytesB = BN * BK;
  constexpr int kStageBytesTotal = kStageBytesA + kStageBytesB;
  uint8_t* smem_A = smem_bytes;
  uint8_t* smem_B = smem_bytes + STAGES * kStageBytesA;
  // Place mbarrier array AFTER all 1024B-aligned TMA tile buffers so A/B stay 128B+ aligned.
  uint64_t* smem_mbar = reinterpret_cast<uint64_t*>(smem_bytes + STAGES * kStageBytesTotal);

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  const int pid = static_cast<int>(blockIdx.x);
  const int num_pid_in_group = kGroupM * grid_n;
  const int group_id = pid / num_pid_in_group;
  const int first_pid_m = group_id * kGroupM;
  const int rem_m = grid_m - first_pid_m;
  const int group_size_m = rem_m < kGroupM ? rem_m : kGroupM;
  const int pid_in_group = pid % num_pid_in_group;
  const int block_m = first_pid_m + (pid_in_group % group_size_m);
  const int block_n = pid_in_group / group_size_m;

  const int row_cta = block_m * BM;
  const int col_cta = block_n * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int warp_row_base = warp_m * kWM;
  const int warp_col_base = warp_n * kWN;
  const int group_id_lane = lane_id >> 2;
  const int tid_in_group = lane_id & 3;

  const int total_k_tiles = K / BK;
  int split_id = 0;
  int kt_begin = 0;
  int num_k_tiles = total_k_tiles;
  if constexpr (SPLIT_K) {
    split_id = static_cast<int>(blockIdx.y);
    const int base_tiles = total_k_tiles / split_k;
    const int rem_tiles = total_k_tiles % split_k;
    kt_begin = split_id * base_tiles + (split_id < rem_tiles ? split_id : rem_tiles);
    num_k_tiles = base_tiles + (split_id < rem_tiles ? 1 : 0);
    if (num_k_tiles <= 0) {
      return;
    }
  }
  constexpr int kPrefetchStages = STAGES - 1;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32addr(smem_mbar + s), 1);
    }
    mbar_fence_init();
  }
  __syncthreads();

  // Prologue: tid==0 launches (STAGES - 1) TMA loads asynchronously.
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kPrefetchStages; ++s) {
      if (s < num_k_tiles) {
        const uint32_t bar = smem_u32addr(smem_mbar + s);
        const int k_coord = SPLIT_K ? ((kt_begin + s) * BK) : (s * BK);
        mbar_arrive_expect_tx(bar, static_cast<uint32_t>(kStageBytesTotal));
        tma_load_2d(smem_u32addr(smem_A + s * kStageBytesA), &tma_a, k_coord, row_cta, bar);
        tma_load_2d(smem_u32addr(smem_B + s * kStageBytesB), &tma_b, k_coord, col_cta, bar);
      }
    }
  }

  float acc_f32[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      acc_f32[mi][ni][0] = 0.0f;
      acc_f32[mi][ni][1] = 0.0f;
      acc_f32[mi][ni][2] = 0.0f;
      acc_f32[mi][ni][3] = 0.0f;
    }
  }

  uint32_t acc_f16[kMTiles][kNTiles][2];
  if constexpr (!USE_F32_MMA) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        acc_f16[mi][ni][0] = 0u;
        acc_f16[mi][ni][1] = 0u;
      }
    }
  }

  const int a_lane_r = lane_id & 15;
  const int a_lane_c = lane_id >> 4;
  const int b_lane_nt = lane_id >> 4;
  const int b_lane_c = (lane_id >> 3) & 1;
  const int b_lane_r = (b_lane_nt << 3) + (lane_id & 7);

  int stage_read = 0;
  int stage_write = kPrefetchStages;
  int phase = 0;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    // 1. Wait for current TMA stage to complete.
    mbar_wait_parity(smem_u32addr(smem_mbar + stage_read), phase);

    // 2. tid==0 immediately issues next TMA prefetch into stage_write (safe: end-of-loop sync).
    const int kt_prefetch = kt + kPrefetchStages;
    if (tid == 0 && kt_prefetch < num_k_tiles) {
      const uint32_t bar_w = smem_u32addr(smem_mbar + stage_write);
      const int k_coord = SPLIT_K ? ((kt_begin + kt_prefetch) * BK) : (kt_prefetch * BK);
      mbar_arrive_expect_tx(bar_w, static_cast<uint32_t>(kStageBytesTotal));
      tma_load_2d(
          smem_u32addr(smem_A + stage_write * kStageBytesA),
          &tma_a,
          k_coord,
          row_cta,
          bar_w);
      tma_load_2d(
          smem_u32addr(smem_B + stage_write * kStageBytesB),
          &tma_b,
          k_coord,
          col_cta,
          bar_w);
    }

    const uint8_t* sA = smem_A + stage_read * kStageBytesA;
    const uint8_t* sB = smem_B + stage_read * kStageBytesB;

    // 3. Preload ks=0 fragments upfront and execute all sub-steps with interleaved promotion.
    uint32_t a_frag[kMTiles][4];
    uint32_t b_frag[2][4];
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int r_a = warp_row_base + (mi << 4) + a_lane_r;
      ldmatrix_x4(a_frag[mi], smem_u32addr(sA + swz_fp8_byte<BK>(r_a, a_lane_c)));
    }
    ldmatrix_x4(
        b_frag[0], smem_u32addr(sB + swz_fp8_byte<BK>(warp_col_base + b_lane_r, b_lane_c)));

    compute_stage_interleaved<BM, BN, BK, kMTiles, kNTiles, kNPairs, USE_F32_MMA, PROMO_STEPS>(
        sA,
        sB,
        acc_f32,
        acc_f16,
        a_frag,
        b_frag,
        warp_row_base,
        warp_col_base,
        a_lane_r,
        a_lane_c,
        b_lane_r,
        b_lane_c,
        kt,
        num_k_tiles);

    // 4. Advance ring indices and ensure all warps finish reading stage_read before reuse.
    if (++stage_read == STAGES) {
      stage_read = 0;
      phase ^= 1;
    }
    if (++stage_write == STAGES) {
      stage_write = 0;
    }
    __syncthreads();
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_inval(smem_u32addr(smem_mbar + s));
    }
  }
  __syncthreads();

  if constexpr (SPLIT_K) {
    void* dst_C = static_cast<void*>(
        reinterpret_cast<float*>(C) + static_cast<int64_t>(split_id) * split_out_stride);
    store_epilogue<BM, BN, kThreads, kMTiles, kNTiles>(
        smem_raw_u4,
        dst_C,
        acc_f32,
        1.0f,
        row_cta,
        col_cta,
        warp_row_base,
        warp_col_base,
        group_id_lane,
        tid_in_group,
        tid,
        M,
        N,
        false,
        false);
  } else {
    const float eff_scale =
        (scale_a_ptr != nullptr && scale_b_ptr != nullptr)
            ? ((*scale_a_ptr) * (*scale_b_ptr))
            : scale_ab;
    store_epilogue<BM, BN, kThreads, kMTiles, kNTiles>(
        smem_raw_u4,
        C,
        acc_f32,
        eff_scale,
        row_cta,
        col_cta,
        warp_row_base,
        warp_col_base,
        group_id_lane,
        tid_in_group,
        tid,
        M,
        N,
        out_bf16,
        accumulate);
  }
#else
  __trap();
#endif
}

// =========================================================================
// Kernel B: Precomputed-Pointer cp.async + Interleaved Promotion (A/B ctrl & sm_89 fallback)
// =========================================================================
template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_F32_MMA,
    int PROMO_STEPS>
__global__ __launch_bounds__(
    WARPS_M * WARPS_N * 32,
    (STAGES * (BM + BN) * BK <= 48128 ? 2 : 1))
void fp8_gemm_tn_sm120_cpasync_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    void* __restrict__ C,
    float scale_ab,
    const float* __restrict__ scale_a_ptr,
    const float* __restrict__ scale_b_ptr,
    int M,
    int N,
    int K,
    bool out_bf16,
    bool accumulate) {
  constexpr int kWarps = WARPS_M * WARPS_N;
  constexpr int kThreads = kWarps * 32;
  constexpr int kWM = BM / WARPS_M;
  constexpr int kWN = BN / WARPS_N;
  constexpr int kMTiles = kWM / 16;
  constexpr int kNTiles = kWN / 8;
  constexpr int kNPairs = kNTiles / 2;
  constexpr int kItersA = (BM * 4) / kThreads;
  constexpr int kItersB = (BN * 4) / kThreads;
  static_assert(BK == 64, "cp.async control tile uses BK=64");
  static_assert((kNPairs & 1) == 0, "kNPairs must be even");

  extern __shared__ uint4 smem_raw_u4[];
  uint8_t* smem_bytes = reinterpret_cast<uint8_t*>(smem_raw_u4);
  constexpr int kStageBytesA = BM * BK;
  constexpr int kStageBytesB = BN * BK;
  uint8_t* smem_A = smem_bytes;
  uint8_t* smem_B = smem_bytes + STAGES * kStageBytesA;

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  const int pid = static_cast<int>(blockIdx.x);
  const int num_pid_in_group = kGroupM * grid_n;
  const int group_id = pid / num_pid_in_group;
  const int first_pid_m = group_id * kGroupM;
  const int rem_m = grid_m - first_pid_m;
  const int group_size_m = rem_m < kGroupM ? rem_m : kGroupM;
  const int pid_in_group = pid % num_pid_in_group;
  const int block_m = first_pid_m + (pid_in_group % group_size_m);
  const int block_n = pid_in_group / group_size_m;

  const int row_cta = block_m * BM;
  const int col_cta = block_n * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;
  const int warp_row_base = warp_m * kWM;
  const int warp_col_base = warp_n * kWN;
  const int group_id_lane = lane_id >> 2;
  const int tid_in_group = lane_id & 3;

  // Precompute global pointers, validity masks, and swizzled SMEM offsets ONCE before K-loop!
  const uint8_t* g_a_ptr[kItersA];
  int s_a_off[kItersA];
  bool a_valid[kItersA];
#pragma unroll
  for (int it = 0; it < kItersA; ++it) {
    const int lin = tid + it * kThreads;
    const int r = lin >> 2;
    const int c = lin & 3;
    const int gr = row_cta + r;
    a_valid[it] = (gr < M);
    g_a_ptr[it] = A + static_cast<int64_t>(a_valid[it] ? gr : 0) * K + (c << 4);
    s_a_off[it] = swz_fp8_byte<BK>(r, c);
  }

  const uint8_t* g_b_ptr[kItersB];
  int s_b_off[kItersB];
  bool b_valid[kItersB];
#pragma unroll
  for (int it = 0; it < kItersB; ++it) {
    const int lin = tid + it * kThreads;
    const int r = lin >> 2;
    const int c = lin & 3;
    const int gr = col_cta + r;
    b_valid[it] = (gr < N);
    g_b_ptr[it] = B + static_cast<int64_t>(b_valid[it] ? gr : 0) * K + (c << 4);
    s_b_off[it] = swz_fp8_byte<BK>(r, c);
  }

  const int num_k_tiles = K / BK;
  constexpr int kPrefetchStages = STAGES - 1;

#pragma unroll
  for (int s = 0; s < kPrefetchStages; ++s) {
    if (s < num_k_tiles) {
      const int64_t k_off = static_cast<int64_t>(s) * BK;
      uint8_t* dstA = smem_A + s * kStageBytesA;
      uint8_t* dstB = smem_B + s * kStageBytesB;
#pragma unroll
      for (int it = 0; it < kItersA; ++it) {
        cp_async_cg_16_safe(dstA + s_a_off[it], g_a_ptr[it] + k_off, a_valid[it]);
      }
#pragma unroll
      for (int it = 0; it < kItersB; ++it) {
        cp_async_cg_16_safe(dstB + s_b_off[it], g_b_ptr[it] + k_off, b_valid[it]);
      }
    }
    cp_async_commit();
  }

  float acc_f32[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      acc_f32[mi][ni][0] = 0.0f;
      acc_f32[mi][ni][1] = 0.0f;
      acc_f32[mi][ni][2] = 0.0f;
      acc_f32[mi][ni][3] = 0.0f;
    }
  }

  uint32_t acc_f16[kMTiles][kNTiles][2];
  if constexpr (!USE_F32_MMA) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        acc_f16[mi][ni][0] = 0u;
        acc_f16[mi][ni][1] = 0u;
      }
    }
  }

  const int a_lane_r = lane_id & 15;
  const int a_lane_c = lane_id >> 4;
  const int b_lane_nt = lane_id >> 4;
  const int b_lane_c = (lane_id >> 3) & 1;
  const int b_lane_r = (b_lane_nt << 3) + (lane_id & 7);

  int stage_read = 0;
  int stage_write = kPrefetchStages;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    cp_async_wait_group<kPrefetchStages - 1>();
    __syncthreads();

    const uint8_t* sA = smem_A + stage_read * kStageBytesA;
    const uint8_t* sB = smem_B + stage_read * kStageBytesB;

    uint32_t a_frag[kMTiles][4];
    uint32_t b_frag[2][4];
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int r_a = warp_row_base + (mi << 4) + a_lane_r;
      ldmatrix_x4(a_frag[mi], smem_u32addr(sA + swz_fp8_byte<BK>(r_a, a_lane_c)));
    }
    ldmatrix_x4(
        b_frag[0], smem_u32addr(sB + swz_fp8_byte<BK>(warp_col_base + b_lane_r, b_lane_c)));

    const int kt_prefetch = kt + kPrefetchStages;
    if (kt_prefetch < num_k_tiles) {
      const int64_t k_off = static_cast<int64_t>(kt_prefetch) * BK;
      uint8_t* dstA = smem_A + stage_write * kStageBytesA;
      uint8_t* dstB = smem_B + stage_write * kStageBytesB;
#pragma unroll
      for (int it = 0; it < kItersA; ++it) {
        cp_async_cg_16_safe(dstA + s_a_off[it], g_a_ptr[it] + k_off, a_valid[it]);
      }
#pragma unroll
      for (int it = 0; it < kItersB; ++it) {
        cp_async_cg_16_safe(dstB + s_b_off[it], g_b_ptr[it] + k_off, b_valid[it]);
      }
    }
    cp_async_commit();

    compute_stage_interleaved<BM, BN, BK, kMTiles, kNTiles, kNPairs, USE_F32_MMA, PROMO_STEPS>(
        sA,
        sB,
        acc_f32,
        acc_f16,
        a_frag,
        b_frag,
        warp_row_base,
        warp_col_base,
        a_lane_r,
        a_lane_c,
        b_lane_r,
        b_lane_c,
        kt,
        num_k_tiles);

    if (++stage_read == STAGES) stage_read = 0;
    if (++stage_write == STAGES) stage_write = 0;
  }

  cp_async_wait_all();
  __syncthreads();

  const float eff_scale =
      (scale_a_ptr != nullptr && scale_b_ptr != nullptr)
          ? ((*scale_a_ptr) * (*scale_b_ptr))
          : scale_ab;

  store_epilogue<BM, BN, kThreads, kMTiles, kNTiles>(
      smem_raw_u4,
      C,
      acc_f32,
      eff_scale,
      row_cta,
      col_cta,
      warp_row_base,
      warp_col_base,
      group_id_lane,
      tid_in_group,
      tid,
      M,
      N,
      out_bf16,
      accumulate);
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

CuTensorMapEncodeTiledFn get_encode_tiled_fn() {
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
cudaError_t encode_fp8_tma_2d(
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

template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_F32_MMA,
    int PROMO_STEPS>
cudaError_t launch_tma_impl(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float* partial_buf,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    bool out_bf16,
    bool accumulate,
    cudaStream_t stream) {
  CUtensorMap tma_a{};
  CUtensorMap tma_b{};
  cudaError_t err = encode_fp8_tma_2d<BM, BK>(&tma_a, A, M, K);
  if (err != cudaSuccess) return err;
  err = encode_fp8_tma_2d<BN, BK>(&tma_b, B, N, K);
  if (err != cudaSuccess) return err;

  constexpr int kSmemBytes = STAGES * (BM + BN) * BK + 64;
  constexpr int kThreads = WARPS_M * WARPS_N * 32;
  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  const int64_t total_elems = static_cast<int64_t>(M) * static_cast<int64_t>(N);
  dim3 block(kThreads, 1u, 1u);

  if (split_k <= 1) {
    auto kernel = fp8_gemm_tn_sm120_tma_kernel<
        BM,
        BN,
        BK,
        STAGES,
        WARPS_M,
        WARPS_N,
        USE_F32_MMA,
        PROMO_STEPS,
        false>;
    if constexpr (kSmemBytes > 48128) {
      err = cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
      if (err != cudaSuccess) return err;
    }
    dim3 grid(static_cast<unsigned int>(grid_m * grid_n), 1u, 1u);
    kernel<<<grid, block, kSmemBytes, stream>>>(
        tma_a,
        tma_b,
        C,
        scale_ab,
        scale_a_ptr,
        scale_b_ptr,
        M,
        N,
        K,
        1,
        0,
        out_bf16,
        accumulate);
    return cudaGetLastError();
  }

  auto kernel_sk = fp8_gemm_tn_sm120_tma_kernel<
      BM,
      BN,
      BK,
      STAGES,
      WARPS_M,
      WARPS_N,
      USE_F32_MMA,
      PROMO_STEPS,
      true>;
  if constexpr (kSmemBytes > 48128) {
    err = cudaFuncSetAttribute(
        kernel_sk, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    if (err != cudaSuccess) return err;
  }
  dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k), 1u);
  kernel_sk<<<grid, block, kSmemBytes, stream>>>(
      tma_a,
      tma_b,
      static_cast<void*>(partial_buf),
      scale_ab,
      scale_a_ptr,
      scale_b_ptr,
      M,
      N,
      K,
      split_k,
      total_elems,
      false,
      false);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }
  const int64_t vec_tasks = (total_elems + 3) / 4;
  const unsigned int r_blocks = static_cast<unsigned int>((vec_tasks + 255) / 256);
  fp8_sm120_splitk_reduce_kernel<<<r_blocks, 256u, 0, stream>>>(
      partial_buf, C, scale_ab, scale_a_ptr, scale_b_ptr, total_elems, split_k, out_bf16, accumulate);
  return cudaGetLastError();
}

template <
    int BM,
    int BN,
    int BK,
    int STAGES,
    int WARPS_M,
    int WARPS_N,
    bool USE_F32_MMA,
    int PROMO_STEPS>
cudaError_t launch_cpasync_impl(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    bool out_bf16,
    bool accumulate,
    cudaStream_t stream) {
  constexpr int kSmemBytes = STAGES * (BM + BN) * BK;
  constexpr int kThreads = WARPS_M * WARPS_N * 32;
  auto kernel = fp8_gemm_tn_sm120_cpasync_kernel<
      BM,
      BN,
      BK,
      STAGES,
      WARPS_M,
      WARPS_N,
      USE_F32_MMA,
      PROMO_STEPS>;
  if constexpr (kSmemBytes > 48128) {
    cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    if (err != cudaSuccess) return err;
  }
  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  dim3 grid(static_cast<unsigned int>(grid_m * grid_n), 1u, 1u);
  dim3 block(kThreads, 1u, 1u);
  kernel<<<grid, block, kSmemBytes, stream>>>(
      A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate);
  return cudaGetLastError();
}

template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, bool USE_TMA>
cudaError_t dispatch_mode(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float* partial_buf,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    int mode,
    bool out_bf16,
    bool accumulate,
    cudaStream_t stream) {
  if constexpr (USE_TMA) {
    if (mode == 0) {
      return launch_tma_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, true, 2>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, out_bf16, accumulate, stream);
    }
    if (mode == 1) {
      return launch_tma_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 2>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, out_bf16, accumulate, stream);
    }
    if (mode == 2) {
      return launch_tma_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 4>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, out_bf16, accumulate, stream);
    }
    if (mode == 3) {
      return launch_tma_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 8>(
          A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, out_bf16, accumulate, stream);
    }
  } else {
    if (split_k != 1) {
      return cudaErrorInvalidValue;
    }
    if (mode == 0) {
      return launch_cpasync_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, true, 2>(
          A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate, stream);
    }
    if (mode == 1) {
      return launch_cpasync_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 2>(
          A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate, stream);
    }
    if (mode == 2) {
      return launch_cpasync_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 4>(
          A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate, stream);
    }
    if (mode == 3) {
      return launch_cpasync_impl<BM, BN, BK, STAGES, WARPS_M, WARPS_N, false, 8>(
          A, B, C, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, out_bf16, accumulate, stream);
    }
  }
  return cudaErrorInvalidValue;
}

}  // namespace

cudaError_t launch_fp8_gemm_tn_sm120(
    const uint8_t* A,
    const uint8_t* B,
    void* C,
    float* partial_buf,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    int M,
    int N,
    int K,
    int split_k,
    int mode,
    int tile_id,
    bool out_bf16,
    bool accumulate,
    cudaStream_t stream) {
  // tile 0: 96x128x64 s3, 4 warps (2x2), TMA SWIZZLE_64B, 42 KiB SMEM (2 CTAs/SM = 8 warps/SM)
  if (tile_id == 0) {
    return dispatch_mode<96, 128, 64, 3, 2, 2, true>(
        A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
  }
  // tile 1: 128x128x128 s3, 8 warps (4x2), TMA SWIZZLE_128B, 96 KiB SMEM (half barriers!)
  if (tile_id == 1) {
    return dispatch_mode<128, 128, 128, 3, 4, 2, true>(
        A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
  }
  // tile 2: 128x128x128 s2, 8 warps (4x2), TMA SWIZZLE_128B, 64 KiB SMEM (+64 KiB L1)
  if (tile_id == 2) {
    return dispatch_mode<128, 128, 128, 2, 4, 2, true>(
        A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
  }
  // tile 3: 96x128x64 s3, 4 warps (2x2), precomputed-ptr cp.async (A/B control & sm_89 fallback)
  if (tile_id == 3) {
    return dispatch_mode<96, 128, 64, 3, 2, 2, false>(
        A, B, C, partial_buf, scale_ab, scale_a_ptr, scale_b_ptr, M, N, K, split_k, mode, out_bf16, accumulate, stream);
  }
  return cudaErrorInvalidValue;
}

}  // namespace fp8_sm120_gemm
