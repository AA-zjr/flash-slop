#include "gdn2_cuda_common.cuh"

#include <cuda_bf16.h>

namespace gdn2_cuda {

namespace {

constexpr int kWyBT = 64;
constexpr int kWyBV = 32;
constexpr int kWyThreads = 256;  // 8 warps: 2x4 warp grid (wm in 0..1, wn in 0..3)
constexpr float kRcpLn2 = 1.442695040888963403296f;

__device__ __forceinline__ float load_scalar_f32(const void* ptr, int idx, bool is_fp32) {
  if (is_fp32) {
    return static_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

// Persistent [64, K_DIM] FP32 swizzled index with 0 bank conflicts in BOTH row & col scans.
template <int K_DIM>
__device__ __forceinline__ int swz_g_idx(int row, int col) {
  if constexpr (K_DIM == 64) {
    return ((row >> 5) << 11) + swz_f32_32x64(row & 31, col);
  } else {
    return ((row >> 5) << 10) + swz_f32_32x32(row & 31, col);
  }
}

// Swizzled BF16 [*, K_DIM] index (K_DIM in {64, 32}).
template <int K_DIM>
__device__ __forceinline__ int swz_k_idx(int row, int col) {
  if constexpr (K_DIM == 64) {
    return swz_bf16_64(row, col);
  } else {
    return swz_bf16_32(row, col);
  }
}

// Coalesced 128-bit cp.async load of a [64, COLS] BF16 tile (COLS in {64, 32})
// into a XOR-swizzled SMEM buffer using all 256 threads.
template <int COLS, bool IS_EVEN_T>
__device__ __forceinline__ void load_bf16_64xC_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int row_stride,
    int valid_rows,
    int tid) {
  constexpr int kChunksPerRow = COLS / 8;          // 8 for COLS=64, 4 for COLS=32
  constexpr int kTotalChunks = 64 * kChunksPerRow; // 512 or 256
  constexpr int kPasses = kTotalChunks / kWyThreads;  // 2 or 1
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int idx = p * kWyThreads + tid;
    const int r = idx / kChunksPerRow;
    const int c = (idx % kChunksPerRow) * 8;
    const int s_off = (COLS == 64) ? swz_bf16_64(r, c) : swz_bf16_32(r, c);
    const bool pred = IS_EVEN_T ? true : (r < valid_rows);
    cp_async_cg_16_pred(
        s_dst + s_off,
        g_src + static_cast<uint32_t>(r * row_stride + c),
        pred);
  }
}

// Coalesced 128-bit cp.async load of a [32, K_DIM] BF16 tile
// into a XOR-swizzled [32, K_DIM] SMEM buffer using up to 256 threads.
template <int K_DIM, bool IS_EVEN_T>
__device__ __forceinline__ void load_bf16_32xK_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int row_stride,
    int valid_rows,
    int tid) {
  constexpr int kChunksPerRow = K_DIM / 8;         // 8 for K=64, 4 for K=32
  constexpr int kTotalChunks = 32 * kChunksPerRow; // 256 or 128
  if (tid < kTotalChunks) {
    const int r = tid / kChunksPerRow;
    const int c = (tid % kChunksPerRow) * 8;
    const bool pred = IS_EVEN_T ? true : (r < valid_rows);
    cp_async_cg_16_pred(
        s_dst + swz_k_idx<K_DIM>(r, c),
        g_src + static_cast<uint32_t>(r * row_stride + c),
        pred);
  }
}

// Coalesced 128-bit cp.async load of a [K_DIM, 32] BF16 state tile (h or dh)
// into a XOR-swizzled [K_DIM, 32] SMEM buffer using all 256 threads.
template <int K_DIM>
__device__ __forceinline__ void load_bf16_Kx32_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int row_stride,
    int tid) {
  constexpr int kTotalChunks = K_DIM * 4;  // 256 for K=64, 128 for K=32
  if (tid < kTotalChunks) {
    const int r = tid >> 2;
    const int c = (tid & 3) << 3;
    cp_async_cg_16_pred(
        s_dst + swz_bf16_32(r, c),
        g_src + static_cast<uint32_t>(r * row_stride + c),
        true);
  }
}

// ============================================================================
// Warp-level Swizzled MMA Helpers (m16n8k16.row.col.f32.bf16.bf16.f32)
// ============================================================================

// C[16, 8*WN] += A[16, K_RED] @ B[K_RED, 8*WN]  (both swizzled row-major)
template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void warp_mma_nn(
    float acc[WN][4],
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
    const int a_idx =
        (A_COLS == 64) ? swz_bf16_64(a_r, kk + a_c_off) : swz_bf16_32(a_r, kk + a_c_off);
    ldmatrix_x4(a, smem_u32addr(s_A + a_idx));

    if constexpr (WN == 1) {
      // Load 16x8 B tile with ldmatrix_x2_trans (lanes 0..15 pass rows 0..15, col=b_col_base)
      uint32_t b[2];
      const int b_idx =
          (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, b_col_base) : swz_bf16_32(kk + b_r_off, b_col_base);
      ldmatrix_x2_trans(b, smem_u32addr(s_B + b_idx));
      mma_m16n8k16_bf16(acc[0], a, b, acc[0]);
    } else {
#pragma unroll
      for (int n2 = 0; n2 < WN; n2 += 2) {
        uint32_t b[4];
        const int bc = b_col_base + n2 * 8 + b_c_off;
        const int b_idx = (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, bc) : swz_bf16_32(kk + b_r_off, bc);
        ldmatrix_x4_trans(b, smem_u32addr(s_B + b_idx));
        mma_m16n8k16_bf16(acc[n2 + 0], a, &b[0], acc[n2 + 0]);
        mma_m16n8k16_bf16(acc[n2 + 1], a, &b[2], acc[n2 + 1]);
      }
    }
  }
}

// C[16, 8*WN] += A[16, K_RED] @ B_rhs^T[K_RED, 8*WN]  (B_rhs stored as [N, K_RED] swizzled)
template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void warp_mma_nt(
    float acc[WN][4],
    const __nv_bfloat16* __restrict__ s_A,
    const __nv_bfloat16* __restrict__ s_B,
    int a_row_base,
    int b_row_base,
    int lane) {
  const int a_r = a_row_base + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_n_off_x4 = (lane & 7) + ((lane & 16) >> 1);
  const int b_k_off_x4 = lane & 8;

#pragma unroll
  for (int kk = 0; kk < K_RED; kk += 16) {
    uint32_t a[4];
    const int a_idx =
        (A_COLS == 64) ? swz_bf16_64(a_r, kk + a_c_off) : swz_bf16_32(a_r, kk + a_c_off);
    ldmatrix_x4(a, smem_u32addr(s_A + a_idx));

    if constexpr (WN == 1) {
      // B_rhs[8, 16]: lanes 0..7 -> rows 0..7 col kk+0; lanes 8..15 -> rows 0..7 col kk+8
      uint32_t b[2];
      const int br = b_row_base + (lane & 7);
      const int bk = kk + (lane & 8);
      const int b_idx = (B_COLS == 64) ? swz_bf16_64(br, bk) : swz_bf16_32(br, bk);
      ldmatrix_x2(b, smem_u32addr(s_B + b_idx));
      mma_m16n8k16_bf16(acc[0], a, b, acc[0]);
    } else {
#pragma unroll
      for (int n2 = 0; n2 < WN; n2 += 2) {
        uint32_t b[4];
        const int br = b_row_base + n2 * 8 + b_n_off_x4;
        const int bk = kk + b_k_off_x4;
        const int b_idx = (B_COLS == 64) ? swz_bf16_64(br, bk) : swz_bf16_32(br, bk);
        ldmatrix_x4(b, smem_u32addr(s_B + b_idx));
        mma_m16n8k16_bf16(acc[n2 + 0], a, &b[0], acc[n2 + 0]);
        mma_m16n8k16_bf16(acc[n2 + 1], a, &b[2], acc[n2 + 1]);
      }
    }
  }
}

// C[16, 8*WN] += A_orig^T[16, K_RED] @ B[K_RED, 8*WN]  (A_orig stored as [K_RED, M] swizzled)
template <int A_COLS, int B_COLS, int K_RED, int WN>
__device__ __forceinline__ void warp_mma_tn(
    float acc[WN][4],
    const __nv_bfloat16* __restrict__ s_A_orig,
    const __nv_bfloat16* __restrict__ s_B,
    int a_col_base,
    int b_col_base,
    int lane) {
  const int a_k_off = (lane & 7) + ((lane & 16) >> 1);
  const int a_m_off = a_col_base + (lane & 8);
  const int b_r_off = lane & 15;
  const int b_c_off = (lane >> 4) << 3;

#pragma unroll
  for (int kk = 0; kk < K_RED; kk += 16) {
    uint32_t a[4];
    const int a_idx =
        (A_COLS == 64) ? swz_bf16_64(kk + a_k_off, a_m_off) : swz_bf16_32(kk + a_k_off, a_m_off);
    ldmatrix_x4_trans(a, smem_u32addr(s_A_orig + a_idx));

    if constexpr (WN == 1) {
      uint32_t b[2];
      const int b_idx =
          (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, b_col_base) : swz_bf16_32(kk + b_r_off, b_col_base);
      ldmatrix_x2_trans(b, smem_u32addr(s_B + b_idx));
      mma_m16n8k16_bf16(acc[0], a, b, acc[0]);
    } else {
#pragma unroll
      for (int n2 = 0; n2 < WN; n2 += 2) {
        uint32_t b[4];
        const int bc = b_col_base + n2 * 8 + b_c_off;
        const int b_idx = (B_COLS == 64) ? swz_bf16_64(kk + b_r_off, bc) : swz_bf16_32(kk + b_r_off, bc);
        ldmatrix_x4_trans(b, smem_u32addr(s_B + b_idx));
        mma_m16n8k16_bf16(acc[n2 + 0], a, &b[0], acc[n2 + 0]);
        mma_m16n8k16_bf16(acc[n2 + 1], a, &b[2], acc[n2 + 1]);
      }
    }
  }
}

// Store a warp's [16, 8*WN] MMA register tile into a swizzled BF16 SMEM buffer.
template <int DST_COLS, int WN>
__device__ __forceinline__ void store_mma_tile_to_swz(
    __nv_bfloat16* __restrict__ s_dst,
    const float acc[WN][4],
    int row_base,
    int col_base,
    int lane,
    float scale_f = 1.0f,
    bool mask_valid_rows = false,
    int valid_rows = 64) {
  const int r0 = row_base + (lane >> 2);
  const int r1 = r0 + 8;
  const int c_off = (lane & 3) << 1;
  const bool v0 = !mask_valid_rows || (r0 < valid_rows);
  const bool v1 = !mask_valid_rows || (r1 < valid_rows);
#pragma unroll
  for (int n = 0; n < WN; ++n) {
    const int c = col_base + n * 8 + c_off;
    const int idx0 = (DST_COLS == 64) ? swz_bf16_64(r0, c) : swz_bf16_32(r0, c);
    const int idx1 = (DST_COLS == 64) ? swz_bf16_64(r1, c) : swz_bf16_32(r1, c);
    const uint32_t p0 = v0 ? f32x2_to_bf16x2_u32(acc[n][0] * scale_f, acc[n][1] * scale_f) : 0u;
    const uint32_t p1 = v1 ? f32x2_to_bf16x2_u32(acc[n][2] * scale_f, acc[n][3] * scale_f) : 0u;
    *reinterpret_cast<uint32_t*>(s_dst + idx0) = p0;
    *reinterpret_cast<uint32_t*>(s_dst + idx1) = p1;
  }
}

// Coalesced 128-bit global store from a swizzled [32, K_DIM] BF16 SMEM buffer.
template <int K_DIM, bool IS_EVEN_T>
__device__ __forceinline__ void store_swz_32xK_to_gmem(
    __nv_bfloat16* __restrict__ g_dst,
    const __nv_bfloat16* __restrict__ s_src,
    int row_stride,
    int valid_rows,
    int tid) {
  constexpr int kChunksPerRow = K_DIM / 8;         // 8 for K=64, 4 for K=32
  constexpr int kTotalChunks = 32 * kChunksPerRow; // 256 or 128
  if (tid < kTotalChunks) {
    const int r = tid / kChunksPerRow;
    const int c = (tid % kChunksPerRow) * 8;
    if (IS_EVEN_T || (r < valid_rows)) {
      const uint4 val = *reinterpret_cast<const uint4*>(s_src + swz_k_idx<K_DIM>(r, c));
      *reinterpret_cast<uint4*>(g_dst + static_cast<uint32_t>(r * row_stride + c)) = val;
    }
  }
}

// ============================================================================
// Pure CUDA Fused WY + Intra-Gate Backward Kernel (M1a)
//
// Resources (for K=64, V=128, BT=64, BV=32):
//   - 256 threads (8 warps, 2x4 warp grid)
//   - SMEM = 46,080 B (45.0 KiB <= 48.0 KiB -> 2 CTAs/SM on SM89/SM120, 4 CTAs/SM on SM90!)
//   - ZERO SMEM bank conflicts across ALL buffers (swz_bf16_64, swz_bf16_32, swz_g_idx)
//   - dq_raw / dk_raw / dw_flow stay in FULL FP32 registers across Phase 1 -> Phase 2 (0 SMEM!)
//   - Upper-right 32x32 dead quadrant of dAkk/dAqk skipped (-25% Phase 1 MMAs, -4 KiB SMEM!)
//   - 100% coalesced 128-bit global stores (32/32 B sector utilization vs 18/32 B in TileLang!)
//   - Warp-shuffle forward & reverse cumsum + direct L2 atomicAdd for dA_log & dt_bias!
// ============================================================================
constexpr uint32_t kWyFlagALogFp32   = 1u << 0;
constexpr uint32_t kWyFlagBiasFp32   = 1u << 1;
constexpr uint32_t kWyFlagHasBias    = 1u << 2;
constexpr uint32_t kWyFlagLowerBound = 1u << 3;
constexpr uint32_t kWyFlagFuseBSig   = 1u << 4;
constexpr uint32_t kWyFlagFuseWSig   = 1u << 5;

#ifndef GDN2_CUDA_SM
#define GDN2_CUDA_SM 80
#endif
constexpr int kWyStashDAkk0Slots = (GDN2_CUDA_SM >= 120) ? 6 : 8;
constexpr int kWyStashDk0Slots   = (GDN2_CUDA_SM >= 120) ? 2 : 3;

template <int K_DIM, bool IS_EVEN_T>
__global__ __launch_bounds__(kWyThreads, (GDN2_CUDA_SM >= 120 || (K_DIM == 64 && !IS_EVEN_T)) ? 1 : 2)
void gdn2_wy_intra_gate_bwd_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ g_org,
    const __nv_bfloat16* __restrict__ Akk,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ do_ptr,
    const __nv_bfloat16* __restrict__ dh,
    const __nv_bfloat16* __restrict__ dv,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ dv2,
    __nv_bfloat16* __restrict__ dw,
    __nv_bfloat16* __restrict__ dq2,
    __nv_bfloat16* __restrict__ dk2,
    __nv_bfloat16* __restrict__ db2,
    __nv_bfloat16* __restrict__ dg_out,
    float* __restrict__ dA_log_f32,
    float* __restrict__ dt_bias_f32,
    int B,
    int T,
    int NT,
    int H,
    int V,
    float scale,
    float lower_bound,
    float b_scale,
    float inv_b_scale,
    uint32_t flags) {
  static_assert(K_DIM == 64 || K_DIM == 32, "K_DIM must be 64 or 32");
  const bool a_log_is_fp32   = (flags & kWyFlagALogFp32) != 0u;
  const bool dt_bias_is_fp32 = (flags & kWyFlagBiasFp32) != 0u;
  const bool has_bias        = (flags & kWyFlagHasBias) != 0u;
  const bool use_lower_bound = (flags & kWyFlagLowerBound) != 0u;
  const bool fuse_b_sig      = (flags & kWyFlagFuseBSig) != 0u;
  const bool fuse_w_sig      = (flags & kWyFlagFuseWSig) != 0u;
  constexpr int WN_K = (K_DIM / 4) / 8;  // 2 for K=64 (16 cols/warp), 1 for K=32 (8 cols/warp)
  constexpr int WARP_K_COLS = K_DIM / 4; // 16 for K=64, 8 for K=32
  constexpr int COLS_PER_WARP = K_DIM / 8;  // 8 for K=64, 4 for K=32 (for 32-row column scans)

  // Persistent SMEM: 16,384 B for K=64 (8,192 B for K=32)
  alignas(16) __shared__ float s_g[kWyBT * K_DIM];

  // Phase 0+1 / Phase 2 overlaid SMEM union: exact 28,672 B (28.0 KiB) for K=64!
  // Plus StashOverlay (3,072 B): Grand total = 16,384 + 28,672 + 3,072 = 48,128 B (47.0 KiB)!
  // Stays <= 49,152 B EVEN after Blackwell sm_120a's +1,024 B reserved CTA SMEM!
  //   - Phase 1: st.dAkk0[6 * 128] stashes 6/8 of r_dAkk[0] (wn<2 only -> -6 regs, 0 bank conflicts!)
  //   - Phase 2: st.p2 holds s_carry (256B), s_aux (256B), and s_dk0[2*256] (2,048B -> -2 regs across i_i==1!)
  union StashOverlay {
    alignas(16) float dAkk0[kWyStashDAkk0Slots * 128];  //  3,072 B (sm_120a) or 4,096 B (sm_80/89/90)
    struct Phase2Stash {
      alignas(16) float s_carry[K_DIM];                 //    256 B
      alignas(16) float s_aux[K_DIM];                   //    256 B (s_dgk -> s_dbias -> s_warp_red)
      alignas(16) uint32_t s_dk0[kWyStashDk0Slots * kWyThreads];  // 2,048 B (sm_120a) or 3,072 B (sm_80/89/90)
    } p2;
  };
  alignas(16) __shared__ StashOverlay st;

  union SharedOverlay {
    struct Phase1Bufs {
      alignas(16) __nv_bfloat16 s_A[kWyBT * kWyBT];     //  8,192 B (Akk, swz_bf16_64)
      alignas(16) __nv_bfloat16 s_w[kWyBT * K_DIM];     //  8,192 B (Phase 0 g_org -> k*b*exp2(g) -> -w_wy)
      union Phase1VBuf {
        struct {
          alignas(16) __nv_bfloat16 s_v0[kWyBT * kWyBV];  //  4,096 B (dv/dvb/do/dh)
          alignas(16) __nv_bfloat16 s_v1[kWyBT * kWyBV];  //  4,096 B (v/u_wy/v_new)
        } vv;
        alignas(16) __nv_bfloat16 s_k_ep[kWyBT * K_DIM];  //  8,192 B (Phase 0 k / Phase 1 epilogue s_ep)
      } vbuf;
      alignas(16) __nv_bfloat16 s_h[K_DIM * kWyBV];     //  4,096 B (h tile [K_DIM, 32])
    } p1;
    struct Phase2Bufs {
      union BlkPair {
        struct {
          alignas(16) __nv_bfloat16 dAkk[32 * 32];      //  2,048 B
          alignas(16) __nv_bfloat16 dAqk[32 * 32];      //  2,048 B
        } ab;
        alignas(16) __nv_bfloat16 tile32xK[32 * K_DIM]; //  4,096 B (K=64) or 2,048 B (K=32): db2 & g_org staging
      };
      BlkPair blk[3];                                   // 12,288 B ([0]=rows0..31 diag, [1]=lower off, [2]=rows32..63 diag)
      union SaveOrK {
        alignas(16) __nv_bfloat16 k64[kWyBT * K_DIM];   //  8,192 B (transient k for s_carry)
        struct {
          alignas(16) __nv_bfloat16 u_dq0[32 * K_DIM];  //  4,096 B (stashed u_dq[0] across i_i==1)
          alignas(16) __nv_bfloat16 u_dw0[32 * K_DIM];  //  4,096 B (stashed u_dw[0] across i_i==1)
        } saved;
      } sk;
      union SubScratch {
        struct SubBF16 {
          alignas(16) __nv_bfloat16 s_sub0[32 * K_DIM]; //  4,096 B
          alignas(16) __nv_bfloat16 s_sub1[32 * K_DIM]; //  4,096 B
        } bf;
        alignas(16) float s_dg_buf[32 * K_DIM];         //  8,192 B (overlaid on s_sub0+s_sub1!)
      } sub;
    } p2;
  };
  alignas(16) __shared__ SharedOverlay ov;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;     // 0..31
  const int wm = warp_id >> 2;   // 0..1 (16-row sub-tile inside 32-row half)
  const int wn = warp_id & 3;    // 0..3 (col block: 16 cols for K=64, 8 cols for K=32)

  const int i_t = blockIdx.x;
  const int i_bh = blockIdx.y;
  const int i_b = i_bh / H;
  const int i_h = i_bh % H;
  const int t_s = i_t * kWyBT;
  int valid_rows = IS_EVEN_T ? kWyBT : max(0, min(kWyBT, T - t_s));

  int hk_stride = H * K_DIM;
  const int hv_stride = H * V;

  const float A_exp = __expf(load_scalar_f32(A_log, i_h, a_log_is_fp32));

  // ==========================================================================
  // PHASE 0:
  //   - Coalesced 128-bit cp.async of Akk -> ov.p1.s_A, k -> ov.p1.vbuf.s_k_ep,
  //     and g_org -> ov.p1.s_w (eliminates 32x uncoalesced HBM reads of g_org!)
  //   - 8-warp pure warp-shuffle forward cumsum on SMEM g_org -> s_g (0 bank conflicts!)
  //   - Compute s_w = bf16(k * b_f * exp2(g_l2)), then s_w = -Akk @ s_w = -w_wy
  // ==========================================================================
  {
    const int64_t chunk_k_off_p0 =
        (static_cast<int64_t>(i_b) * T + t_s) * hk_stride + static_cast<int64_t>(i_h) * K_DIM;
    const int ha_stride = H * kWyBT;
    const int64_t chunk_a_off =
        (static_cast<int64_t>(i_b) * T + t_s) * ha_stride + static_cast<int64_t>(i_h) * kWyBT;
    const int tid_p0 = tid ^ 128;  // Warp-ID bit flip only: 100% coalesced, prevents NVVM cross-phase pointer CSE!
    __nv_bfloat16* const s_k_p0 = ov.p1.vbuf.s_k_ep;
    load_bf16_64xC_swz<kWyBT, IS_EVEN_T>(ov.p1.s_A, Akk + chunk_a_off, ha_stride, valid_rows, tid_p0);
    load_bf16_64xC_swz<K_DIM, IS_EVEN_T>(s_k_p0, k + chunk_k_off_p0, hk_stride, valid_rows, tid_p0);
    load_bf16_64xC_swz<K_DIM, IS_EVEN_T>(ov.p1.s_w, g_org + chunk_k_off_p0, hk_stride, valid_rows, tid_p0);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    // Parallel warp-shuffle forward cumsum from SMEM ov.p1.s_w (0 bank conflicts, 0 HBM stalls!)
    for (int ci = 0; ci < COLS_PER_WARP; ++ci) {
      const int k_i = warp_id * COLS_PER_WARP + ci;
      const float bias_k = has_bias ? load_scalar_f32(dt_bias, i_h * K_DIM + k_i, dt_bias_is_fp32) : 0.0f;

      // First half: rows 0..31
      float g0_step = 0.0f;
      if (IS_EVEN_T || (lane < valid_rows)) {
        const float g_raw = __bfloat162float(ov.p1.s_w[swz_k_idx<K_DIM>(lane, k_i)]);
        const float gs = g_raw + bias_k;
        if (use_lower_bound) {
          g0_step = lower_bound * fast_sigmoid(A_exp * gs);
        } else {
          const float sp = (gs > 20.0f) ? gs : __logf(1.0f + __expf(gs));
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
      s_g[swz_g_idx<K_DIM>(lane, k_i)] = cs0 * kRcpLn2;

      // Second half: rows 32..63
      const int r1 = 32 + lane;
      float g1_step = 0.0f;
      if (IS_EVEN_T || (r1 < valid_rows)) {
        const float g_raw = __bfloat162float(ov.p1.s_w[swz_k_idx<K_DIM>(r1, k_i)]);
        const float gs = g_raw + bias_k;
        if (use_lower_bound) {
          g1_step = lower_bound * fast_sigmoid(A_exp * gs);
        } else {
          const float sp = (gs > 20.0f) ? gs : __logf(1.0f + __expf(gs));
          g1_step = -A_exp * sp;
        }
      }
      float cs1 = g1_step;
#pragma unroll
      for (int delta = 1; delta < 32; delta <<= 1) {
        const float other = __shfl_up_sync(0xffffffffu, cs1, delta);
        if (lane >= delta) cs1 += other;
      }
      s_g[swz_g_idx<K_DIM>(r1, k_i)] = (cs1 + carry0) * kRcpLn2;
    }
    __syncthreads();

    // Build s_w[r, k] = bf16(k * b_f * exp2(g_l2)) using coalesced 128-bit b loads
    constexpr int kChunksPerRow = K_DIM / 8;
    constexpr int kTotalChunks = kWyBT * kChunksPerRow;
    constexpr int kPasses = (kTotalChunks + kWyThreads - 1) / kWyThreads;
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
      const int idx = p * kWyThreads + tid_p0;
      if (idx < kTotalChunks) {
        const int r = idx / kChunksPerRow;
        const int c = (idx % kChunksPerRow) * 8;
        const int s_off = swz_k_idx<K_DIM>(r, c);
        if (IS_EVEN_T || (r < valid_rows)) {
          const uint4 k_raw = *reinterpret_cast<const uint4*>(s_k_p0 + s_off);
          const uint4 b_raw = *reinterpret_cast<const uint4*>((b + chunk_k_off_p0) + static_cast<uint32_t>(r * hk_stride + c));
          const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
          const __nv_bfloat16* b_bf = reinterpret_cast<const __nv_bfloat16*>(&b_raw);
#pragma unroll
          for (int j2 = 0; j2 < 4; ++j2) {
            const int j0 = j2 * 2;
            const int j1 = j0 + 1;
            float b0 = __bfloat162float(b_bf[j0]);
            float b1 = __bfloat162float(b_bf[j1]);
            if (fuse_b_sig) {
              b0 = b_scale * fast_sigmoid(b0);
              b1 = b_scale * fast_sigmoid(b1);
            }
            const float w0_v = __bfloat162float(k_bf[j0]) * b0 * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c + j0)]);
            const float w1_v = __bfloat162float(k_bf[j1]) * b1 * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c + j1)]);
            *reinterpret_cast<uint32_t*>(ov.p1.s_w + s_off + j0) = f32x2_to_bf16x2_u32(w0_v, w1_v);
          }
        } else {
          *reinterpret_cast<uint4*>(ov.p1.s_w + s_off) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  }
  __syncthreads();

  // Compute -w_wy = -(Akk @ s_w) into registers, then overwrite ov.p1.s_w
  {
    float r_w0[WN_K][4] = {};
    float r_w1[WN_K][4] = {};
    const int c_base = wn * WARP_K_COLS;
    warp_mma_nn<kWyBT, K_DIM, kWyBT, WN_K>(r_w0, ov.p1.s_A, ov.p1.s_w, wm * 16, c_base, lane);
    warp_mma_nn<kWyBT, K_DIM, kWyBT, WN_K>(r_w1, ov.p1.s_A, ov.p1.s_w, 32 + wm * 16, c_base, lane);
    __syncthreads();
    store_mma_tile_to_swz<K_DIM, WN_K>(ov.p1.s_w, r_w0, wm * 16, c_base, lane, -1.0f);
    store_mma_tile_to_swz<K_DIM, WN_K>(ov.p1.s_w, r_w1, 32 + wm * 16, c_base, lane, -1.0f);
  }
  __syncthreads();

  // ==========================================================================
  // PHASE 1: Single-pass V-sweep (BV=32, NV=V/32)
  //   - u_dq, u_dk, u_dw stay packed as BF16x2 in ONLY 24 regs (vs 48 FP32 -> 0 spills!)
  //   - r_dAkk[0] (wn<2 only = 128 threads) stashed in st.dAkk0 (4 KiB, -8 regs, 0 bank conflicts!)
  //   - Upper-right 32x32 dead quadrant of r_dAkk/r_dAqk skipped (-25% MMAs!)
  //   - r_dgk_acc accumulates h * dh directly in 1 register/thread (0 SMEM!)
  // ==========================================================================
  uint32_t u_dq[2][WN_K][2] = {};
  uint32_t u_dk[2][WN_K][2] = {};
  uint32_t u_dw[2][WN_K][2] = {};
  float r_dAkk0_hi[2] = {};  // Remaining 2/8 floats of r_dAkk[0] (st.dAkk0 holds 6/8 to fit 47 KiB SMEM!)
  float r_dAkk1[2][4] = {};
  float r_dAqk[2][2][4] = {};
  float r_dgk_acc = 0.0f;

  const int NV = V / kWyBV;
  const int k_col_base = wn * WARP_K_COLS;
  const int dA_col_base = wn * 16;
  const bool skip_upper_right = (wn >= 2);  // sub==0 && wn>=2 is rows 0..31, cols 32..63
  const int t128 = (wm * 2 + wn) * 32 + lane;  // unique 0..127 index when !skip_upper_right

  if (!skip_upper_right) {
#pragma unroll
    for (int s = 0; s < kWyStashDAkk0Slots; ++s) {
      st.dAkk0[s * 128 + t128] = 0.0f;
    }
  }

  auto unpack_accum_bf16x2 = [](uint32_t (&dst)[WN_K][2], const float src[WN_K][4], bool first) {
#pragma unroll
    for (int n = 0; n < WN_K; ++n) {
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        float p0 = 0.0f, p1 = 0.0f;
        if (!first) {
          const float2 pv = bf16x2_u32_to_f32x2(dst[n][rh]);
          p0 = pv.x;
          p1 = pv.y;
        }
        dst[n][rh] = f32x2_to_bf16x2_u32(p0 + src[n][rh * 2 + 0], p1 + src[n][rh * 2 + 1]);
      }
    }
  };

  {
    const int64_t chunk_v_off =
        (static_cast<int64_t>(i_b) * T + t_s) * hv_stride + static_cast<int64_t>(i_h) * V;
    const int64_t state_off =
        ((static_cast<int64_t>(i_b) * NT + i_t) * H + i_h) * (static_cast<int64_t>(K_DIM) * V);

    for (int i_v = 0; i_v < NV; ++i_v) {
      const int v_off = i_v * kWyBV;
      const bool first_v = (i_v == 0);

      // 1. Async-load dv -> s_v0, v -> s_v1, h -> s_h simultaneously
      __nv_bfloat16* const s_v0 = ov.p1.vbuf.vv.s_v0;
      __nv_bfloat16* const s_v1 = ov.p1.vbuf.vv.s_v1;
      load_bf16_64xC_swz<kWyBV, IS_EVEN_T>(s_v0, dv + chunk_v_off + v_off, hv_stride, valid_rows, tid);
      load_bf16_64xC_swz<kWyBV, IS_EVEN_T>(s_v1, v + chunk_v_off + v_off, hv_stride, valid_rows, tid);
      load_bf16_Kx32_swz<K_DIM>(ov.p1.s_h, h + state_off + v_off, V, tid);
      cp_async_commit();
      cp_async_wait_all();
      __syncthreads();

      // 2. u_dw += dv @ h^T (ldmatrix_x4 via WN_K!)
      {
        float tmp[WN_K][4] = {};
        warp_mma_nt<kWyBV, kWyBV, kWyBV, WN_K>(tmp, s_v0, ov.p1.s_h, wm * 16, k_col_base, lane);
        unpack_accum_bf16x2(u_dw[0], tmp, first_v);
      }
      {
        float tmp[WN_K][4] = {};
        warp_mma_nt<kWyBV, kWyBV, kWyBV, WN_K>(tmp, s_v0, ov.p1.s_h, 32 + wm * 16, k_col_base, lane);
        unpack_accum_bf16x2(u_dw[1], tmp, first_v);
      }

      // 3-6. Scoped r_work[2][1][4] so it dies cleanly before Steps 7-9!
      {
        // 3. dvb = Akk^T @ dv  (stored in [64, 32] warp registers r_work[2][4] = 8 regs!)
        float r_work[2][1][4] = {};
        warp_mma_tn<kWyBT, kWyBV, kWyBT, 1>(r_work[0], ov.p1.s_A, s_v0, wm * 16, wn * 8, lane);
        warp_mma_tn<kWyBT, kWyBV, kWyBT, 1>(r_work[1], ov.p1.s_A, s_v0, 32 + wm * 16, wn * 8, lane);
        __syncthreads();

        // 4. Load w_gate -> s_v0 (dv is dead!), apply w_gate & emit dv2/dw coalesced!
        load_bf16_64xC_swz<kWyBV, IS_EVEN_T>(s_v0, w_gate + chunk_v_off + v_off, hv_stride, valid_rows, tid);
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        {
          const int c_w = wn * 8 + ((lane & 3) << 1);
          const int r_base = wm * 16 + (lane >> 2);
          uint32_t v_u32[4];
          // Each thread owns 4 disjoint (r, c_w) locations in s_v0/s_v1 -> in-place update!
          // Eliminates wg_u32[4] (-4 regs at Phase 1 peak!) AND 1 __syncthreads() per V-tile!
#pragma unroll
          for (int q4 = 0; q4 < 4; ++q4) {
            const int r = r_base + ((q4 & 2) ? 32 : 0) + ((q4 & 1) ? 8 : 0);
            const bool vr = IS_EVEN_T || (r < valid_rows);
            const int idx = swz_bf16_32(r, c_w);
            const uint32_t wg_raw = *reinterpret_cast<const uint32_t*>(s_v0 + idx);
            const uint32_t v_raw = *reinterpret_cast<const uint32_t*>(s_v1 + idx);
            const float2 wg_f2 = bf16x2_u32_to_f32x2(wg_raw);
            const float2 v_f2 = bf16x2_u32_to_f32x2(v_raw);
            const float dvb0 = r_work[q4 >> 1][0][(q4 & 1) * 2 + 0];
            const float dvb1 = r_work[q4 >> 1][0][(q4 & 1) * 2 + 1];
            float wg0 = wg_f2.x;
            float wg1 = wg_f2.y;
            if (fuse_w_sig) {
              wg0 = fast_sigmoid(wg0);
              wg1 = fast_sigmoid(wg1);
            }
            const float v0 = v_f2.x;
            const float v1 = v_f2.y;
            float dw0 = dvb0 * v0;
            float dw1 = dvb1 * v1;
            if (fuse_w_sig) {
              dw0 = dw0 * wg0 * (1.0f - wg0);
              dw1 = dw1 * wg1 * (1.0f - wg1);
            }
            *reinterpret_cast<uint32_t*>(s_v0 + idx) = f32x2_to_bf16x2_u32(dvb0 * wg0, dvb1 * wg1);
            *reinterpret_cast<uint32_t*>(s_v1 + idx) = f32x2_to_bf16x2_u32(dw0, dw1);
            v_u32[q4] = vr ? f32x2_to_bf16x2_u32(v0 * wg0, v1 * wg1) : 0u;
          }
          __syncthreads();

          // 100% coalesced 128-bit uint4 stores of dv2 & dw
          {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            if (IS_EVEN_T || (r < valid_rows)) {
              const int s_off = swz_bf16_32(r, c);
              const uint32_t loc_off = static_cast<uint32_t>(r * hv_stride + v_off + c);
              *reinterpret_cast<uint4*>((dv2 + chunk_v_off) + loc_off) = *reinterpret_cast<const uint4*>(s_v0 + s_off);
              *reinterpret_cast<uint4*>((dw + chunk_v_off) + loc_off) = *reinterpret_cast<const uint4*>(s_v1 + s_off);
            }
          }
          __syncthreads();

          // Write dvb (directly from r_work!) -> s_v0 and v*wg (v_u32) -> s_v1 for u_wy = Akk @ (v*wg)
#pragma unroll
          for (int q4 = 0; q4 < 4; ++q4) {
            const int r = r_base + ((q4 & 2) ? 32 : 0) + ((q4 & 1) ? 8 : 0);
            const bool vr = IS_EVEN_T || (r < valid_rows);
            const int idx = swz_bf16_32(r, c_w);
            const float dvb0 = r_work[q4 >> 1][0][(q4 & 1) * 2 + 0];
            const float dvb1 = r_work[q4 >> 1][0][(q4 & 1) * 2 + 1];
            *reinterpret_cast<uint32_t*>(s_v0 + idx) = vr ? f32x2_to_bf16x2_u32(dvb0, dvb1) : 0u;
            *reinterpret_cast<uint32_t*>(s_v1 + idx) = v_u32[q4];
          }
        }
        __syncthreads();

        // 5. Recompute u_wy = Akk @ (v*wg) -> s_v1, accumulate r_dAkk += dvb @ u_wy^T,
        //    and recompute v_new = u_wy + (-w_wy) @ h!
        r_work[0][0][0] = r_work[0][0][1] = r_work[0][0][2] = r_work[0][0][3] = 0.0f;
        r_work[1][0][0] = r_work[1][0][1] = r_work[1][0][2] = r_work[1][0][3] = 0.0f;
        warp_mma_nn<kWyBT, kWyBV, kWyBT, 1>(r_work[0], ov.p1.s_A, s_v1, wm * 16, wn * 8, lane);
        warp_mma_nn<kWyBT, kWyBV, kWyBT, 1>(r_work[1], ov.p1.s_A, s_v1, 32 + wm * 16, wn * 8, lane);
        __syncthreads();
        store_mma_tile_to_swz<kWyBV, 1>(s_v1, r_work[0], wm * 16, wn * 8, lane);
        store_mma_tile_to_swz<kWyBV, 1>(s_v1, r_work[1], 32 + wm * 16, wn * 8, lane);
        __syncthreads();

        // r_dAkk += s_v0 (dvb) @ s_v1 (u_wy)^T  (6/8 of r_dAkk[0] in st.dAkk0, 2/8 in r_dAkk0_hi!)
        if (!skip_upper_right) {
          float r0[2][4];
#pragma unroll
          for (int s = 0; s < kWyStashDAkk0Slots; ++s) {
            r0[s >> 2][s & 3] = st.dAkk0[s * 128 + t128];
          }
          if constexpr (kWyStashDAkk0Slots < 8) {
            r0[1][2] = r_dAkk0_hi[0];
            r0[1][3] = r_dAkk0_hi[1];
          }
          warp_mma_nt<kWyBV, kWyBV, kWyBV, 2>(r0, s_v0, s_v1, wm * 16, dA_col_base, lane);
#pragma unroll
          for (int s = 0; s < kWyStashDAkk0Slots; ++s) {
            st.dAkk0[s * 128 + t128] = r0[s >> 2][s & 3];
          }
          if constexpr (kWyStashDAkk0Slots < 8) {
            r_dAkk0_hi[0] = r0[1][2];
            r_dAkk0_hi[1] = r0[1][3];
          }
        }
        warp_mma_nt<kWyBV, kWyBV, kWyBV, 2>(r_dAkk1, s_v0, s_v1, 32 + wm * 16, dA_col_base, lane);

        // v_new = u_wy (already in r_work!) + s_w (-w_wy) @ s_h (h)
        warp_mma_nn<K_DIM, kWyBV, K_DIM, 1>(r_work[0], ov.p1.s_w, ov.p1.s_h, wm * 16, wn * 8, lane);
        warp_mma_nn<K_DIM, kWyBV, K_DIM, 1>(r_work[1], ov.p1.s_w, ov.p1.s_h, 32 + wm * 16, wn * 8, lane);
        __syncthreads();

        // 6. Async-load do -> s_v0 overlapped with storing v_new -> s_v1!
        load_bf16_64xC_swz<kWyBV, IS_EVEN_T>(s_v0, do_ptr + chunk_v_off + v_off, hv_stride, valid_rows, tid);
        cp_async_commit();
        store_mma_tile_to_swz<kWyBV, 1>(s_v1, r_work[0], wm * 16, wn * 8, lane, 1.0f, !IS_EVEN_T, valid_rows);
        store_mma_tile_to_swz<kWyBV, 1>(s_v1, r_work[1], 32 + wm * 16, wn * 8, lane, 1.0f, !IS_EVEN_T, valid_rows);
        cp_async_wait_all();
        __syncthreads();
      }

      // 7. r_dAqk += do @ v_new^T (SKIP upper-right 32x32!) and u_dq += do @ h^T
      if (!skip_upper_right) {
        warp_mma_nt<kWyBV, kWyBV, kWyBV, 2>(r_dAqk[0], s_v0, s_v1, wm * 16, dA_col_base, lane);
      }
      warp_mma_nt<kWyBV, kWyBV, kWyBV, 2>(r_dAqk[1], s_v0, s_v1, 32 + wm * 16, dA_col_base, lane);
      {
        float tmp[WN_K][4] = {};
        warp_mma_nt<kWyBV, kWyBV, kWyBV, WN_K>(tmp, s_v0, ov.p1.s_h, wm * 16, k_col_base, lane);
        unpack_accum_bf16x2(u_dq[0], tmp, first_v);
      }
      {
        float tmp[WN_K][4] = {};
        warp_mma_nt<kWyBV, kWyBV, kWyBV, WN_K>(tmp, s_v0, ov.p1.s_h, 32 + wm * 16, k_col_base, lane);
        __syncthreads();
        // 8. Load dh -> s_v0 overlapped with u_dq[1] pack!
        load_bf16_Kx32_swz<K_DIM>(s_v0, dh + state_off + v_off, V, tid);
        cp_async_commit();
        unpack_accum_bf16x2(u_dq[1], tmp, first_v);
        cp_async_wait_all();
      }
      __syncthreads();

      // 9. u_dk += v_new (s_v1) @ dh (s_v0)^T AND r_dgk_acc += sum_v h * dh
      {
        float tmp[WN_K][4] = {};
        warp_mma_nt<kWyBV, kWyBV, kWyBV, WN_K>(tmp, s_v1, s_v0, wm * 16, k_col_base, lane);
        unpack_accum_bf16x2(u_dk[0], tmp, first_v);
      }
      {
        float tmp[WN_K][4] = {};
        warp_mma_nt<kWyBV, kWyBV, kWyBV, WN_K>(tmp, s_v1, s_v0, 32 + wm * 16, k_col_base, lane);
        unpack_accum_bf16x2(u_dk[1], tmp, first_v);
      }
      {
        // 4 threads per k_i for K=64 (8 threads per k_i for K=32): each thread loads 8 (or 4) BF16s!
        const int k_i = tid / (kWyThreads / K_DIM);
        const int vg = tid % (kWyThreads / K_DIM);
        if constexpr (K_DIM == 64) {
          const int v_c = vg * 8;
          const int s_off = swz_bf16_32(k_i, v_c);
          const uint4 h_raw = *reinterpret_cast<const uint4*>(ov.p1.s_h + s_off);
          const uint4 dh_raw = *reinterpret_cast<const uint4*>(s_v0 + s_off);
          const __nv_bfloat16* h_bf = reinterpret_cast<const __nv_bfloat16*>(&h_raw);
          const __nv_bfloat16* dh_bf = reinterpret_cast<const __nv_bfloat16*>(&dh_raw);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            r_dgk_acc = fmaf(__bfloat162float(h_bf[j]), __bfloat162float(dh_bf[j]), r_dgk_acc);
          }
        } else {
          const int v_c = vg * 4;
          const int s_off = swz_bf16_32(k_i, v_c);
          const uint2 h_raw = *reinterpret_cast<const uint2*>(ov.p1.s_h + s_off);
          const uint2 dh_raw = *reinterpret_cast<const uint2*>(s_v0 + s_off);
          const __nv_bfloat16* h_bf = reinterpret_cast<const __nv_bfloat16*>(&h_raw);
          const __nv_bfloat16* dh_bf = reinterpret_cast<const __nv_bfloat16*>(&dh_raw);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            r_dgk_acc = fmaf(__bfloat162float(h_bf[j]), __bfloat162float(dh_bf[j]), r_dgk_acc);
          }
        }
      }
      __syncthreads();
    }
  }

  // ==========================================================================
  // Phase 1 Epilogue:
  //   dkgb = Akk^T @ (-dw_flow)  (stored packed into u_dw[0/1]!)
  //   r_dAkk += (-dkgb) @ (-w_wy)^T  (skip upper-right 32x32!)
  //   Reuse explicit union member ov.p1.vbuf.s_k_ep [64, K_DIM] (0 UB)!
  // ==========================================================================
  __nv_bfloat16* s_ep = ov.p1.vbuf.s_k_ep;
  {
    const int r0_0 = wm * 16 + (lane >> 2);
    const int r1_0 = r0_0 + 8;
    const int c_off = (lane & 3) << 1;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int rr[2] = {sub * 32 + r0_0, sub * 32 + r1_0};
#pragma unroll
      for (int n = 0; n < WN_K; ++n) {
        const int c = k_col_base + n * 8 + c_off;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int r = rr[rh];
          const bool vr = IS_EVEN_T || (r < valid_rows);
          uint32_t neg_u = 0u;
          if (vr) {
            const uint32_t raw = u_dw[sub][n][rh];
            // Exact BF16 sign-bit flip (no float conversion!)
            neg_u = raw ^ 0x80008000u;
          }
          *reinterpret_cast<uint32_t*>(s_ep + swz_k_idx<K_DIM>(r, c)) = neg_u;
        }
      }
    }
  }
  __syncthreads();

  // Compute dkgb = Akk^T @ s_ep sequentially one 32-row half at a time
  {
    float tmp[WN_K][4] = {};
    warp_mma_tn<kWyBT, K_DIM, kWyBT, WN_K>(tmp, ov.p1.s_A, s_ep, wm * 16, k_col_base, lane);
    unpack_accum_bf16x2(u_dw[0], tmp, true);
  }
  {
    float tmp[WN_K][4] = {};
    warp_mma_tn<kWyBT, K_DIM, kWyBT, WN_K>(tmp, ov.p1.s_A, s_ep, 32 + wm * 16, k_col_base, lane);
    unpack_accum_bf16x2(u_dw[1], tmp, true);
  }
  __syncthreads();
  {
    const int r0_0 = wm * 16 + (lane >> 2);
    const int r1_0 = r0_0 + 8;
    const int c_off = (lane & 3) << 1;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int rr[2] = {sub * 32 + r0_0, sub * 32 + r1_0};
#pragma unroll
      for (int n = 0; n < WN_K; ++n) {
        const int c = k_col_base + n * 8 + c_off;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int r = rr[rh];
          const bool vr = IS_EVEN_T || (r < valid_rows);
          const uint32_t neg_u = vr ? (u_dw[sub][n][rh] ^ 0x80008000u) : 0u;
          *reinterpret_cast<uint32_t*>(s_ep + swz_k_idx<K_DIM>(r, c)) = neg_u;
        }
      }
    }
  }
  __syncthreads();

  // Finalize r_dAkk[0] into local r_dAkk0 before __syncthreads() switches st -> st.p2!
  float r_dAkk0[2][4] = {};
  if (!skip_upper_right) {
#pragma unroll
    for (int s = 0; s < kWyStashDAkk0Slots; ++s) {
      r_dAkk0[s >> 2][s & 3] = st.dAkk0[s * 128 + t128];
    }
    if constexpr (kWyStashDAkk0Slots < 8) {
      r_dAkk0[1][2] = r_dAkk0_hi[0];
      r_dAkk0[1][3] = r_dAkk0_hi[1];
    }
    warp_mma_nt<K_DIM, K_DIM, K_DIM, 2>(r_dAkk0, s_ep, ov.p1.s_w, wm * 16, dA_col_base, lane);
  }
  warp_mma_nt<K_DIM, K_DIM, K_DIM, 2>(r_dAkk1, s_ep, ov.p1.s_w, 32 + wm * 16, dA_col_base, lane);
  __syncthreads();

  // ==========================================================================
  // Transition Phase 1 -> Phase 2 (ALL of ov.p1 & st.dAkk0 are now dead!):
  //   - Emit s_dgk into st.p2.s_aux via pure warp shuffle
  //   - Mask & store 3 lower 32x32 blocks of r_dAkk/r_dAqk -> ov.p2.blk[0..2].ab (12 KiB)
  //   - Coalesced 128-bit cp.async of k -> ov.p2.sk.k64 (8 KiB, 100% L1/L2 hit!)
  // ==========================================================================
  {
    constexpr int kTpk = kWyThreads / K_DIM;  // 4 for K=64, 8 for K=32
#pragma unroll
    for (int delta = kTpk / 2; delta >= 1; delta >>= 1) {
      r_dgk_acc += __shfl_xor_sync(0xffffffffu, r_dgk_acc, delta);
    }
    if ((tid % kTpk) == 0) {
      st.p2.s_aux[tid / kTpk] = r_dgk_acc;
    }
  }
  // Prevent NVVM from CSE-dragging Phase 0 64-bit offsets, strides, or valid_rows across Phase 1!
  int i_t_p2 = i_t;
  int H_p2 = H;
  asm volatile("" : "+r"(i_t_p2), "+r"(H_p2));
  hk_stride = H_p2 * K_DIM;
  valid_rows = IS_EVEN_T ? kWyBT : max(0, min(kWyBT, T - i_t_p2 * kWyBT));
  const int64_t chunk_k_off =
      (static_cast<int64_t>(i_b) * T + i_t_p2 * kWyBT) * hk_stride + static_cast<int64_t>(i_h) * K_DIM;
  load_bf16_64xC_swz<K_DIM, IS_EVEN_T>(ov.p2.sk.k64, k + chunk_k_off, hk_stride, valid_rows, tid ^ 64);
  cp_async_commit();

  {
    const int r_loc0 = wm * 16 + (lane >> 2);
    const int r_loc1 = r_loc0 + 8;
    const int c_off = (lane & 3) << 1;

    // Block 0: sub=0 (rows 0..31), wn in {0, 1} (cols 0..31)
    if (wn < 2) {
      const int c_base32 = wn * 16;
      const int rr[2] = {r_loc0, r_loc1};
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int c0 = c_base32 + n * 8 + c_off;
        const int c1 = c0 + 1;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int r = rr[rh];
          const bool vr = IS_EVEN_T || (r < valid_rows);
          const float a0 = (vr && (r > c0)) ? (-r_dAkk0[n][rh * 2 + 0]) : 0.0f;
          const float a1 = (vr && (r > c1)) ? (-r_dAkk0[n][rh * 2 + 1]) : 0.0f;
          const float q0 = (vr && (r >= c0)) ? (r_dAqk[0][n][rh * 2 + 0] * scale) : 0.0f;
          const float q1 = (vr && (r >= c1)) ? (r_dAqk[0][n][rh * 2 + 1] * scale) : 0.0f;
          const int s_off = swz_bf16_32(r, c0);
          *reinterpret_cast<uint32_t*>(ov.p2.blk[0].ab.dAkk + s_off) = f32x2_to_bf16x2_u32(a0, a1);
          *reinterpret_cast<uint32_t*>(ov.p2.blk[0].ab.dAqk + s_off) = f32x2_to_bf16x2_u32(q0, q1);
        }
      }
    }

    // Block 1 (wn < 2: rows 32..63, cols 0..31 -> ALWAYS r > c!) &
    // Block 2 (wn >= 2: rows 32..63, cols 32..63 -> diagonal block!)
    {
      const int blk = (wn < 2) ? 1 : 2;
      const int c_base32 = (wn & 1) * 16;
      const int rr[2] = {r_loc0, r_loc1};
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int c0 = c_base32 + n * 8 + c_off;
        const int c1 = c0 + 1;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int r = rr[rh];
          const int r_abs = 32 + r;
          const bool vr = IS_EVEN_T || (r_abs < valid_rows);
          const bool s0 = (blk == 1) ? vr : (vr && (r > c0));
          const bool s1 = (blk == 1) ? vr : (vr && (r > c1));
          const bool t0 = (blk == 1) ? vr : (vr && (r >= c0));
          const bool t1 = (blk == 1) ? vr : (vr && (r >= c1));
          const float a0 = s0 ? (-r_dAkk1[n][rh * 2 + 0]) : 0.0f;
          const float a1 = s1 ? (-r_dAkk1[n][rh * 2 + 1]) : 0.0f;
          const float q0 = t0 ? (r_dAqk[1][n][rh * 2 + 0] * scale) : 0.0f;
          const float q1 = t1 ? (r_dAqk[1][n][rh * 2 + 1] * scale) : 0.0f;
          const int s_off = swz_bf16_32(r, c0);
          *reinterpret_cast<uint32_t*>(ov.p2.blk[blk].ab.dAkk + s_off) = f32x2_to_bf16x2_u32(a0, a1);
          *reinterpret_cast<uint32_t*>(ov.p2.blk[blk].ab.dAqk + s_off) = f32x2_to_bf16x2_u32(q0, q1);
        }
      }
    }
  }
  cp_async_wait_all();
  __syncthreads();

  // Compute s_carry[k] = s_dgk[k] * exp2(g[last_loc, k]) + sum_r kg(r, k) * dk_raw(r, k)
  // Stage u_dk (already packed BF16x2!) transiently into ov.p2.sub.bf.s_sub0/s_sub1
  // so 8 warps reduce all 64 rows via pure warp shuffle with ZERO s_part!
  {
    const int r0_0 = wm * 16 + (lane >> 2);
    const int r1_0 = r0_0 + 8;
    const int c_off = (lane & 3) << 1;
    const int rr[2] = {r0_0, r1_0};
#pragma unroll
    for (int n = 0; n < WN_K; ++n) {
      const int c = k_col_base + n * 8 + c_off;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int idx = swz_k_idx<K_DIM>(rr[rh], c);
        *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + idx) = u_dk[0][n][rh];
        *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + idx) = u_dk[1][n][rh];
      }
    }
  }
  __syncthreads();

  {
    const int last_loc_c = IS_EVEN_T ? (kWyBT - 1) : max(0, valid_rows - 1);
    for (int ci = 0; ci < COLS_PER_WARP; ++ci) {
      const int k_i = warp_id * COLS_PER_WARP + ci;
      const float g_last = s_g[swz_g_idx<K_DIM>(last_loc_c, k_i)];
      float sum = 0.0f;
      if (IS_EVEN_T || (lane < valid_rows)) {
        const float k0 = __bfloat162float(ov.p2.sk.k64[swz_k_idx<K_DIM>(lane, k_i)]);
        const float dk0 = __bfloat162float(ov.p2.sub.bf.s_sub0[swz_k_idx<K_DIM>(lane, k_i)]);
        const float kg0 = k0 * fast_exp2(g_last - s_g[swz_g_idx<K_DIM>(lane, k_i)]);
        sum = fmaf(kg0, dk0, sum);
      }
      const int r1 = 32 + lane;
      if (IS_EVEN_T || (r1 < valid_rows)) {
        const float k1 = __bfloat162float(ov.p2.sk.k64[swz_k_idx<K_DIM>(r1, k_i)]);
        const float dk1 = __bfloat162float(ov.p2.sub.bf.s_sub1[swz_k_idx<K_DIM>(lane, k_i)]);
        const float kg1 = k1 * fast_exp2(g_last - s_g[swz_g_idx<K_DIM>(r1, k_i)]);
        sum = fmaf(kg1, dk1, sum);
      }
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, delta);
      }
      if (lane == 0) {
        st.p2.s_carry[k_i] = st.p2.s_aux[k_i] * fast_exp2(g_last) + sum;
      }
    }
  }
  __syncthreads();

  // Stash u_dq[0] & u_dw[0] in ov.p2.sk.saved (-8 regs) and 3/4 of u_dk[0] in st.p2.s_dk0 (-3 regs)!
  {
    const int r0_0 = wm * 16 + (lane >> 2);
    const int r1_0 = r0_0 + 8;
    const int c_off = (lane & 3) << 1;
    const int rr[2] = {r0_0, r1_0};
#pragma unroll
    for (int n = 0; n < WN_K; ++n) {
      const int c = k_col_base + n * 8 + c_off;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int idx = swz_k_idx<K_DIM>(rr[rh], c);
        *reinterpret_cast<uint32_t*>(ov.p2.sk.saved.u_dq0 + idx) = u_dq[0][n][rh];
        *reinterpret_cast<uint32_t*>(ov.p2.sk.saved.u_dw0 + idx) = u_dw[0][n][rh];
      }
    }
  }
  if constexpr (WN_K == 2) {
    st.p2.s_dk0[0 * kWyThreads + tid] = u_dk[0][0][0];
    st.p2.s_dk0[1 * kWyThreads + tid] = u_dk[0][0][1];
    if constexpr (kWyStashDk0Slots >= 3) {
      st.p2.s_dk0[2 * kWyThreads + tid] = u_dk[0][1][0];
    }
  }
  __syncthreads();

  // ==========================================================================
  // PHASE 2: Macro-GEMM BC=32 (i_i = 1 [rows 32..63], then i_i = 0 [rows 0..31])
  //   - u_dq[0]/u_dw[0] stashed in ov.p2.sk.saved (-8 live regs across i_i==1!)
  //   - db2 staged in dead blk[2]/blk[0] tile (-4 regs, -4 barriers!)
  //   - g_org cp.async loaded coalesced 128-bit into dead blk[2]/blk[0] tile
  //     (0 uncoalesced HBM reads in reverse cumsum!)
  // ==========================================================================
  float r_da_acc = 0.0f;

  const int mma_r0 = wm * 16 + (lane >> 2);
  const int mma_r1 = mma_r0 + 8;
  const int mma_c_off = (lane & 3) << 1;

#pragma unroll
  for (int rev_i = 0; rev_i < 2; ++rev_i) {
    const int i_i = 1 - rev_i;
    const int r0 = i_i * 32;
    const int end_ri = (i_i == 1)
                           ? (IS_EVEN_T ? 63 : max(32, min(63, valid_rows - 1)))
                           : (IS_EVEN_T ? 31 : max(0, min(31, valid_rows - 1)));

    float f_dq2[WN_K][4] = {};
    float f_dk2[WN_K][4] = {};
    float f_dkt[WN_K][4] = {};

    if (i_i == 1) {
      // ---- i_i == 1 (rows 32..63): Lower off-diag (block 1) + Diagonal (block 2) ----
      // A) Lower off-diag: s_sub0[m, k] = bf16(k[m, k] * exp2(g[32, k] - g[m, k]))
      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        if (tid < kTotalChunks) {
          const int m = tid / kChunksPerRow;
          const int c = (tid % kChunksPerRow) * 8;
          const bool vj = IS_EVEN_T || ((32 < valid_rows) && (m < valid_rows));
          const int s_off = swz_k_idx<K_DIM>(m, c);
          if (vj) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(
                (k + chunk_k_off) + static_cast<uint32_t>(m * hk_stride + c));
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
              const int j0 = j2 * 2, j1 = j0 + 1;
              const float v0 = __bfloat162float(k_bf[j0]) *
                               fast_exp2(s_g[swz_g_idx<K_DIM>(32, c + j0)] - s_g[swz_g_idx<K_DIM>(m, c + j0)]);
              const float v1 = __bfloat162float(k_bf[j1]) *
                               fast_exp2(s_g[swz_g_idx<K_DIM>(32, c + j1)] - s_g[swz_g_idx<K_DIM>(m, c + j1)]);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + s_off + j0) = f32x2_to_bf16x2_u32(v0, v1);
            }
          } else {
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub0 + s_off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();

      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dq2, ov.p2.blk[1].ab.dAqk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dk2, ov.p2.blk[1].ab.dAkk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r_abs = 32 + rr[rh];
            const bool vr = IS_EVEN_T || (r_abs < valid_rows);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int k_i = k_col_base + n * 8 + mma_c_off + j;
              const float gqn = vr ? fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, k_i)] - s_g[swz_g_idx<K_DIM>(32, k_i)]) : 0.0f;
              f_dq2[n][rh * 2 + j] *= gqn;
              f_dk2[n][rh * 2 + j] *= gqn;
            }
          }
        }
      }
      __syncthreads();

      // B) Diagonal dq2/dk2 (block 2) with hi/lo BF16x2 precision
      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        if (tid < kTotalChunks) {
          const int r = tid / kChunksPerRow;
          const int c = (tid % kChunksPerRow) * 8;
          const int r_abs = 32 + r;
          const bool vr = IS_EVEN_T || (r_abs < valid_rows);
          const int dst_off = swz_k_idx<K_DIM>(r, c);
          if (vr) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(
                (k + chunk_k_off) + static_cast<uint32_t>(r_abs * hk_stride + c));
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
              const int j0 = j2 * 2, j1 = j0 + 1;
              const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j0)]);
              const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j1)]);
              const float f0 = __bfloat162float(k_bf[j0]) * fast_exp2(gn0 - s_g[swz_g_idx<K_DIM>(r_abs, c + j0)]);
              const float f1 = __bfloat162float(k_bf[j1]) * fast_exp2(gn1 - s_g[swz_g_idx<K_DIM>(r_abs, c + j1)]);
              const __nv_bfloat16 h0 = __float2bfloat16(f0);
              const __nv_bfloat16 h1 = __float2bfloat16(f1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + dst_off + j0) =
                  f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
            }
          } else {
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();

      // Reuse f_dkt as scratch for diagonal dq2, then diagonal dk2 (ldmatrix_x4 via WN_K!)
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[2].ab.dAqk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[2].ab.dAqk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r_abs = 32 + rr[rh];
            const bool vr = IS_EVEN_T || (r_abs < valid_rows);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int e = rh * 2 + j;
              const int k_i = k_col_base + n * 8 + mma_c_off + j;
              const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(32, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
              const float eg = vr ? fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, k_i)] - gn_d) : 0.0f;
              f_dq2[n][e] = fmaf(f_dkt[n][e], eg, f_dq2[n][e]);
              f_dkt[n][e] = 0.0f;
            }
          }
        }
      }
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[2].ab.dAkk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[2].ab.dAkk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r_abs = 32 + rr[rh];
            const bool vr = IS_EVEN_T || (r_abs < valid_rows);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int e = rh * 2 + j;
              const int k_i = k_col_base + n * 8 + mma_c_off + j;
              const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(32, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
              const float eg = vr ? fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, k_i)] - gn_d) : 0.0f;
              f_dk2[n][e] = fmaf(f_dkt[n][e], eg, f_dk2[n][e]);
              f_dkt[n][e] = 0.0f;
            }
          }
        }
      }
      __syncthreads();

      // Early-emit dq2 & db2 for i_i == 1 right after Step B so u_dq[1] & u_dw[1] (-8 regs!)
      // DIE BEFORE Step C! __syncwarp() fences per-(n,rh) loads so ptxas reuses temporaries.
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const int r_abs = 32 + r;
            const bool vr = IS_EVEN_T || (r_abs < valid_rows);
            const int k_c = k_col_base + n * 8 + mma_c_off;
            const int idx = swz_k_idx<K_DIM>(r, k_c);
            uint32_t q_u32 = 0u, k_u32 = 0u, b_u32 = 0u;
            if (vr) {
              const uint32_t off = static_cast<uint32_t>(r_abs * hk_stride + k_c);
              q_u32 = *reinterpret_cast<const uint32_t*>((q + chunk_k_off) + off);
              k_u32 = *reinterpret_cast<const uint32_t*>((k + chunk_k_off) + off);
              b_u32 = *reinterpret_cast<const uint32_t*>((b + chunk_k_off) + off);
            }
            const float2 q_f2 = bf16x2_u32_to_f32x2(q_u32);
            const float2 k_f2 = bf16x2_u32_to_f32x2(k_u32);
            const float2 b_f2 = bf16x2_u32_to_f32x2(b_u32);
            const float2 r_dq_f2 = bf16x2_u32_to_f32x2(u_dq[1][n][rh]);
            const float2 r_dw_f2 = bf16x2_u32_to_f32x2(u_dw[1][n][rh]);
            const float q_arr[2] = {q_f2.x, q_f2.y};
            const float k_arr[2] = {k_f2.x, k_f2.y};
            const float b_arr[2] = {b_f2.x, b_f2.y};
            const float r_dq_arr[2] = {r_dq_f2.x, r_dq_f2.y};
            const float r_dw_arr[2] = {r_dw_f2.x, r_dw_f2.y};
            float dq_pair[2], db_pair[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int e = rh * 2 + j;
              const int k_i = k_c + j;
              const float gk_exp = fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, k_i)]);
              const float q_f = q_arr[j];
              const float k_f = k_arr[j];
              float b_f = b_arr[j];
              if (fuse_b_sig) {
                b_f = b_scale * fast_sigmoid(b_f);
              }
              const float dq_final = fmaf(r_dq_arr[j], gk_exp * scale, f_dq2[n][e]);
              const float dk_comb = fmaf(r_dw_arr[j], gk_exp, f_dk2[n][e]);
              float db_o = dk_comb * k_f;
              if (fuse_b_sig) {
                db_o = db_o * b_f * (1.0f - b_f * inv_b_scale);
              }
              const float dk_l = dk_comb * b_f;
              dq_pair[j] = dq_final;
              db_pair[j] = db_o;
              f_dk2[n][e] = dk_l;
              f_dq2[n][e] = vr ? (q_f * dq_final + dk_l * k_f) : 0.0f;
            }
            *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + idx) = f32x2_to_bf16x2_u32(dq_pair[0], dq_pair[1]);
            *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + idx) = f32x2_to_bf16x2_u32(db_pair[0], db_pair[1]);
          }
        }
      }
      __syncthreads();
      {
        const int sub_valid_1 = IS_EVEN_T ? 32 : max(0, min(32, valid_rows - 32));
        const int64_t sub_k_off_1 = chunk_k_off + static_cast<int64_t>(32) * hk_stride;
        store_swz_32xK_to_gmem<K_DIM, IS_EVEN_T>(dq2 + sub_k_off_1, ov.p2.sub.bf.s_sub0, hk_stride, sub_valid_1, tid);
        store_swz_32xK_to_gmem<K_DIM, IS_EVEN_T>(db2 + sub_k_off_1, ov.p2.sub.bf.s_sub1, hk_stride, sub_valid_1, tid);
      }
      __syncthreads();

      // C) Diagonal dkt (block 2): q * eg -> s_sub0/s_sub1, then k * b_f * eg -> s_sub0/s_sub1
      // Zero-instruction anti-CSE barrier on mma_r0/mma_c_off prevents CUDA 12.9 sm_120a from dragging
      // Step A's 8 s_g values across Step B into Step C (-32 B stack!).
      int c_step_c_k = k_col_base;
      int c_step_c_r0 = mma_r0;
      asm volatile("" : "+r"(c_step_c_k), "+r"(c_step_c_r0));
      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        if (tid < kTotalChunks) {
          const int r = tid / kChunksPerRow;
          const int c = (tid % kChunksPerRow) * 8;
          const int r_abs = 32 + r;
          const bool vr = IS_EVEN_T || (r_abs < valid_rows);
          const int dst_off = swz_k_idx<K_DIM>(r, c);
          if (vr) {
            const uint4 q_raw = *reinterpret_cast<const uint4*>(
                (q + chunk_k_off) + static_cast<uint32_t>(r_abs * hk_stride + c));
            const __nv_bfloat16* q_bf = reinterpret_cast<const __nv_bfloat16*>(&q_raw);
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
              const int j0 = j2 * 2, j1 = j0 + 1;
              const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j0)]);
              const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j1)]);
              const float f0 = __bfloat162float(q_bf[j0]) * fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c + j0)] - gn0);
              const float f1 = __bfloat162float(q_bf[j1]) * fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c + j1)] - gn1);
              const __nv_bfloat16 h0 = __float2bfloat16(f0);
              const __nv_bfloat16 h1 = __float2bfloat16(f1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + dst_off + j0) =
                  f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
            }
          } else {
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[2].ab.dAqk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[2].ab.dAqk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      __syncthreads();

      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        if (tid < kTotalChunks) {
          const int r = tid / kChunksPerRow;
          const int c = (tid % kChunksPerRow) * 8;
          const int r_abs = 32 + r;
          const bool vr = IS_EVEN_T || (r_abs < valid_rows);
          const int dst_off = swz_k_idx<K_DIM>(r, c);
          if (vr) {
            const uint32_t loc_off = static_cast<uint32_t>(r_abs * hk_stride + c);
            const uint4 k_raw = *reinterpret_cast<const uint4*>((k + chunk_k_off) + loc_off);
            const uint4 b_raw = *reinterpret_cast<const uint4*>((b + chunk_k_off) + loc_off);
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
            const __nv_bfloat16* b_bf = reinterpret_cast<const __nv_bfloat16*>(&b_raw);
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
              const int j0 = j2 * 2, j1 = j0 + 1;
              float b0 = __bfloat162float(b_bf[j0]);
              float b1 = __bfloat162float(b_bf[j1]);
              if (fuse_b_sig) {
                b0 = b_scale * fast_sigmoid(b0);
                b1 = b_scale * fast_sigmoid(b1);
              }
              const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j0)]);
              const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(32, c + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j1)]);
              const float f0 = (__bfloat162float(k_bf[j0]) * b0) * fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c + j0)] - gn0);
              const float f1 = (__bfloat162float(k_bf[j1]) * b1) * fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c + j1)] - gn1);
              const __nv_bfloat16 h0 = __float2bfloat16(f0);
              const __nv_bfloat16 h1 = __float2bfloat16(f1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + dst_off + j0) =
                  f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
            }
          } else {
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[2].ab.dAkk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[2].ab.dAkk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      {
        const int rr[2] = {c_step_c_r0, c_step_c_r0 + 8};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r_abs = 32 + rr[rh];
            const bool vr = IS_EVEN_T || (r_abs < valid_rows);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int k_i = c_step_c_k + n * 8 + mma_c_off + j;
              const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(32, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
              f_dkt[n][rh * 2 + j] *= vr ? fast_exp2(gn_d - s_g[swz_g_idx<K_DIM>(r_abs, k_i)]) : 0.0f;
            }
          }
        }
      }
    } else {
      // ---- i_i == 0 (rows 0..31): Diag dkt (block 0) -> Upper off-diag (block 1) -> Diag dq/dk (block 0) ----
      __syncthreads();
      // Zero-instruction anti-CSE barrier at i_i==0 entry prevents CUDA 12.9 sm_120a from dragging
      // i_i==1's swizzle/row/col indices across 35 KB of SASS into i_i==0!
      int tid_i0 = tid;
      asm volatile("" : "+r"(tid_i0));
      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        if (tid_i0 < kTotalChunks) {
          const int r = tid_i0 / kChunksPerRow;
          const int c = (tid_i0 % kChunksPerRow) * 8;
          const bool vr = IS_EVEN_T || (r < valid_rows);
          const int dst_off = swz_k_idx<K_DIM>(r, c);
          if (vr) {
            const uint4 q_raw = *reinterpret_cast<const uint4*>(
                (q + chunk_k_off) + static_cast<uint32_t>(r * hk_stride + c));
            const __nv_bfloat16* q_bf = reinterpret_cast<const __nv_bfloat16*>(&q_raw);
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
              const int j0 = j2 * 2, j1 = j0 + 1;
              const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j0)]);
              const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j1)]);
              const float f0 = __bfloat162float(q_bf[j0]) * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c + j0)] - gn0);
              const float f1 = __bfloat162float(q_bf[j1]) * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c + j1)] - gn1);
              const __nv_bfloat16 h0 = __float2bfloat16(f0);
              const __nv_bfloat16 h1 = __float2bfloat16(f1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + dst_off + j0) =
                  f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
            }
          } else {
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[0].ab.dAqk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[0].ab.dAqk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      __syncthreads();

      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        if (tid < kTotalChunks) {
          const int r = tid / kChunksPerRow;
          const int c = (tid % kChunksPerRow) * 8;
          const bool vr = IS_EVEN_T || (r < valid_rows);
          const int dst_off = swz_k_idx<K_DIM>(r, c);
          if (vr) {
            const uint32_t loc_off = static_cast<uint32_t>(r * hk_stride + c);
            const uint4 k_raw = *reinterpret_cast<const uint4*>((k + chunk_k_off) + loc_off);
            const uint4 b_raw = *reinterpret_cast<const uint4*>((b + chunk_k_off) + loc_off);
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
            const __nv_bfloat16* b_bf = reinterpret_cast<const __nv_bfloat16*>(&b_raw);
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
              const int j0 = j2 * 2, j1 = j0 + 1;
              float b0 = __bfloat162float(b_bf[j0]);
              float b1 = __bfloat162float(b_bf[j1]);
              if (fuse_b_sig) {
                b0 = b_scale * fast_sigmoid(b0);
                b1 = b_scale * fast_sigmoid(b1);
              }
              const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j0)]);
              const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j1)]);
              const float f0 = (__bfloat162float(k_bf[j0]) * b0) * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c + j0)] - gn0);
              const float f1 = (__bfloat162float(k_bf[j1]) * b1) * fast_exp2(s_g[swz_g_idx<K_DIM>(r, c + j1)] - gn1);
              const __nv_bfloat16 h0 = __float2bfloat16(f0);
              const __nv_bfloat16 h1 = __float2bfloat16(f1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + dst_off + j0) =
                  f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
            }
          } else {
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[0].ab.dAkk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, ov.p2.blk[0].ab.dAkk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const bool vr = IS_EVEN_T || (r < valid_rows);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int k_i = k_col_base + n * 8 + mma_c_off + j;
              const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(0, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
              f_dkt[n][rh * 2 + j] *= vr ? fast_exp2(gn_d - s_g[swz_g_idx<K_DIM>(r, k_i)]) : 0.0f;
            }
          }
        }
      }
      __syncthreads();

      // Upper off-diag (block 1 transposed) using free f_dq2 as temp
      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        if (tid < kTotalChunks) {
          const int m = tid / kChunksPerRow;
          const int c = (tid % kChunksPerRow) * 8;
          const int r_abs = 32 + m;
          const bool vj = IS_EVEN_T || (r_abs < valid_rows);
          const int dst_off = swz_k_idx<K_DIM>(m, c);
          if (vj) {
            const uint32_t loc_off = static_cast<uint32_t>(r_abs * hk_stride + c);
            const uint4 q_raw = *reinterpret_cast<const uint4*>((q + chunk_k_off) + loc_off);
            const uint4 k_raw = *reinterpret_cast<const uint4*>((k + chunk_k_off) + loc_off);
            const uint4 b_raw = *reinterpret_cast<const uint4*>((b + chunk_k_off) + loc_off);
            const __nv_bfloat16* q_bf = reinterpret_cast<const __nv_bfloat16*>(&q_raw);
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
            const __nv_bfloat16* b_bf = reinterpret_cast<const __nv_bfloat16*>(&b_raw);
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
              const int j0 = j2 * 2, j1 = j0 + 1;
              const float gkn0 = fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c + j0)] - s_g[swz_g_idx<K_DIM>(end_ri, c + j0)]);
              const float gkn1 = fast_exp2(s_g[swz_g_idx<K_DIM>(r_abs, c + j1)] - s_g[swz_g_idx<K_DIM>(end_ri, c + j1)]);
              float b0 = __bfloat162float(b_bf[j0]);
              float b1 = __bfloat162float(b_bf[j1]);
              if (fuse_b_sig) {
                b0 = b_scale * fast_sigmoid(b0);
                b1 = b_scale * fast_sigmoid(b1);
              }
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + dst_off + j0) =
                  f32x2_to_bf16x2_u32(__bfloat162float(q_bf[j0]) * gkn0, __bfloat162float(q_bf[j1]) * gkn1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + dst_off + j0) = f32x2_to_bf16x2_u32(
                  (__bfloat162float(k_bf[j0]) * b0) * gkn0,
                  (__bfloat162float(k_bf[j1]) * b1) * gkn1);
            }
          } else {
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dq2, ov.p2.blk[1].ab.dAqk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_tn<32, K_DIM, 32, WN_K>(f_dq2, ov.p2.blk[1].ab.dAkk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const bool vr = IS_EVEN_T || (r < valid_rows);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int k_i = k_col_base + n * 8 + mma_c_off + j;
              if (vr) {
                f_dkt[n][rh * 2 + j] = fmaf(
                    f_dq2[n][rh * 2 + j],
                    fast_exp2(s_g[swz_g_idx<K_DIM>(end_ri, k_i)] - s_g[swz_g_idx<K_DIM>(r, k_i)]),
                    f_dkt[n][rh * 2 + j]);
              }
              f_dq2[n][rh * 2 + j] = 0.0f;
            }
          }
        }
      }
      __syncthreads();

      // Diagonal dq2 & dk2 directly into f_dq2 & f_dk2 (block 0)
      {
        constexpr int kChunksPerRow = K_DIM / 8;
        constexpr int kTotalChunks = 32 * kChunksPerRow;
        if (tid < kTotalChunks) {
          const int r = tid / kChunksPerRow;
          const int c = (tid % kChunksPerRow) * 8;
          const bool vr = IS_EVEN_T || (r < valid_rows);
          const int dst_off = swz_k_idx<K_DIM>(r, c);
          if (vr) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(
                (k + chunk_k_off) + static_cast<uint32_t>(r * hk_stride + c));
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
              const int j0 = j2 * 2, j1 = j0 + 1;
              const float gn0 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c + j0)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j0)]);
              const float gn1 = 0.5f * (s_g[swz_g_idx<K_DIM>(0, c + j1)] + s_g[swz_g_idx<K_DIM>(end_ri, c + j1)]);
              const float f0 = __bfloat162float(k_bf[j0]) * fast_exp2(gn0 - s_g[swz_g_idx<K_DIM>(r, c + j0)]);
              const float f1 = __bfloat162float(k_bf[j1]) * fast_exp2(gn1 - s_g[swz_g_idx<K_DIM>(r, c + j1)]);
              const __nv_bfloat16 h0 = __float2bfloat16(f0);
              const __nv_bfloat16 h1 = __float2bfloat16(f1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + dst_off + j0) = pack_bf16x2(h0, h1);
              *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + dst_off + j0) =
                  f32x2_to_bf16x2_u32(f0 - __bfloat162float(h0), f1 - __bfloat162float(h1));
            }
          } else {
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub0 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(ov.p2.sub.bf.s_sub1 + dst_off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dq2, ov.p2.blk[0].ab.dAqk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dq2, ov.p2.blk[0].ab.dAqk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dk2, ov.p2.blk[0].ab.dAkk, ov.p2.sub.bf.s_sub0, wm * 16, k_col_base, lane);
      warp_mma_nn<32, K_DIM, 32, WN_K>(f_dk2, ov.p2.blk[0].ab.dAkk, ov.p2.sub.bf.s_sub1, wm * 16, k_col_base, lane);
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const bool vr = IS_EVEN_T || (r < valid_rows);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int e = rh * 2 + j;
              const int k_i = k_col_base + n * 8 + mma_c_off + j;
              const float gn_d = 0.5f * (s_g[swz_g_idx<K_DIM>(0, k_i)] + s_g[swz_g_idx<K_DIM>(end_ri, k_i)]);
              const float eg = vr ? fast_exp2(s_g[swz_g_idx<K_DIM>(r, k_i)] - gn_d) : 0.0f;
              f_dq2[n][e] *= eg;
              f_dk2[n][e] *= eg;
            }
          }
        }
      }
    }

    // ---- (4) Finalize outputs & overlap g_org cp.async into dead blk tile ----
    __syncthreads();
    __nv_bfloat16* const s_dead_tile = (i_i == 1) ? ov.p2.blk[2].tile32xK : ov.p2.blk[0].tile32xK;
    const int sub_valid = IS_EVEN_T ? 32 : max(0, min(32, valid_rows - r0));
    const int64_t sub_k_off = chunk_k_off + static_cast<int64_t>(r0) * hk_stride;
    const int last_loc_4 = IS_EVEN_T ? (kWyBT - 1) : max(0, valid_rows - 1);
    if (i_i == 1) {
      // dq2 & db2 already emitted right after Step B; only dk2 & dg2_v remain!
      // Overlap g_org cp.async load into dead blk[2] with Step 4 + dk2 store!
      load_bf16_32xK_swz<K_DIM, IS_EVEN_T>(s_dead_tile, g_org + sub_k_off, hk_stride, sub_valid, tid);
      cp_async_commit();
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const int r_abs = 32 + r;
            const bool vr = IS_EVEN_T || (r_abs < valid_rows);
            const int k_c = k_col_base + n * 8 + mma_c_off;
            const int idx = swz_k_idx<K_DIM>(r, k_c);
            uint32_t k_u32 = 0u;
            if (vr) {
              k_u32 = *reinterpret_cast<const uint32_t*>(
                  (k + chunk_k_off) + static_cast<uint32_t>(r_abs * hk_stride + k_c));
            }
            const float2 k_f2 = bf16x2_u32_to_f32x2(k_u32);
            const float2 r_dk_f2 = bf16x2_u32_to_f32x2(u_dk[1][n][rh]);
            const float k_arr[2] = {k_f2.x, k_f2.y};
            const float r_dk_arr[2] = {r_dk_f2.x, r_dk_f2.y};
            float dk_pair[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int e = rh * 2 + j;
              const int k_i = k_c + j;
              const float k_f = k_arr[j];
              const float r_dk_v = r_dk_arr[j];
              const float dk_inter = vr ? (r_dk_v * fast_exp2(
                  s_g[swz_g_idx<K_DIM>(last_loc_4, k_i)] - s_g[swz_g_idx<K_DIM>(r_abs, k_i)])) : 0.0f;
              const float dkt_v = f_dkt[n][e];
              dk_pair[j] = f_dk2[n][e] + dk_inter + dkt_v;
              f_dq2[n][e] = vr ? (f_dq2[n][e] - (dkt_v + dk_inter) * k_f) : 0.0f;
            }
            *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + idx) = f32x2_to_bf16x2_u32(dk_pair[0], dk_pair[1]);
          }
        }
      }
      __syncthreads();
      store_swz_32xK_to_gmem<K_DIM, IS_EVEN_T>(dk2 + sub_k_off, ov.p2.sub.bf.s_sub0, hk_stride, sub_valid, tid);
      __syncthreads();
    } else {
      // i_i == 0: stage dq2 -> s_sub0, dk2 -> s_sub1, db2 -> s_dead_tile in 1 barrier!
      // __syncwarp() fences per-(n,rh) loads/math so ptxas reuses temporaries (-20+ regs!).
      {
        const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
        for (int n = 0; n < WN_K; ++n) {
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            const int r = rr[rh];
            const bool vr = IS_EVEN_T || (r < valid_rows);
            const int k_c = k_col_base + n * 8 + mma_c_off;
            const int idx = swz_k_idx<K_DIM>(r, k_c);
            uint32_t q_u32 = 0u, k_u32 = 0u, b_u32 = 0u;
            if (vr) {
              const uint32_t off = static_cast<uint32_t>(r * hk_stride + k_c);
              q_u32 = *reinterpret_cast<const uint32_t*>((q + chunk_k_off) + off);
              k_u32 = *reinterpret_cast<const uint32_t*>((k + chunk_k_off) + off);
              b_u32 = *reinterpret_cast<const uint32_t*>((b + chunk_k_off) + off);
            }
            const float2 q_f2 = bf16x2_u32_to_f32x2(q_u32);
            const float2 k_f2 = bf16x2_u32_to_f32x2(k_u32);
            const float2 b_f2 = bf16x2_u32_to_f32x2(b_u32);
            const uint32_t r_dq_raw = *reinterpret_cast<const uint32_t*>(ov.p2.sk.saved.u_dq0 + idx);
            const uint32_t r_dw_raw = *reinterpret_cast<const uint32_t*>(ov.p2.sk.saved.u_dw0 + idx);
            uint32_t r_dk_raw;
            if constexpr (WN_K == 2) {
              const int slot = n * 2 + rh;
              r_dk_raw = (slot < kWyStashDk0Slots) ? st.p2.s_dk0[slot * kWyThreads + tid] : u_dk[0][n][rh];
            } else {
              r_dk_raw = u_dk[0][n][rh];
            }
            const float2 r_dq_f2 = bf16x2_u32_to_f32x2(r_dq_raw);
            const float2 r_dw_f2 = bf16x2_u32_to_f32x2(r_dw_raw);
            const float2 r_dk_f2 = bf16x2_u32_to_f32x2(r_dk_raw);
            const float q_arr[2] = {q_f2.x, q_f2.y};
            const float k_arr[2] = {k_f2.x, k_f2.y};
            const float b_arr[2] = {b_f2.x, b_f2.y};
            const float r_dq_arr[2] = {r_dq_f2.x, r_dq_f2.y};
            const float r_dw_arr[2] = {r_dw_f2.x, r_dw_f2.y};
            const float r_dk_arr[2] = {r_dk_f2.x, r_dk_f2.y};
            float dq_pair[2], dk_pair[2], db_pair[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int e = rh * 2 + j;
              const int k_i = k_c + j;
              const float g_val = s_g[swz_g_idx<K_DIM>(r, k_i)];
              const float gk_exp = fast_exp2(g_val);
              const float q_f = q_arr[j];
              const float k_f = k_arr[j];
              float b_f = b_arr[j];
              if (fuse_b_sig) {
                b_f = b_scale * fast_sigmoid(b_f);
              }
              const float dq_final = fmaf(r_dq_arr[j], gk_exp * scale, f_dq2[n][e]);
              const float dk_comb = fmaf(r_dw_arr[j], gk_exp, f_dk2[n][e]);
              float db_o = dk_comb * k_f;
              if (fuse_b_sig) {
                db_o = db_o * b_f * (1.0f - b_f * inv_b_scale);
              }
              const float dk_l = dk_comb * b_f;
              const float dk_inter =
                  vr ? (r_dk_arr[j] * fast_exp2(s_g[swz_g_idx<K_DIM>(last_loc_4, k_i)] - g_val)) : 0.0f;
              const float dkt_v = f_dkt[n][e];
              dq_pair[j] = dq_final;
              dk_pair[j] = dk_l + dk_inter + dkt_v;
              db_pair[j] = db_o;
              f_dq2[n][e] = vr ? (q_f * dq_final + (dk_l - dkt_v - dk_inter) * k_f) : 0.0f;
            }
            *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub0 + idx) = f32x2_to_bf16x2_u32(dq_pair[0], dq_pair[1]);
            *reinterpret_cast<uint32_t*>(ov.p2.sub.bf.s_sub1 + idx) = f32x2_to_bf16x2_u32(dk_pair[0], dk_pair[1]);
            *reinterpret_cast<uint32_t*>(s_dead_tile + idx) = f32x2_to_bf16x2_u32(db_pair[0], db_pair[1]);
          }
        }
      }
      __syncthreads();
      store_swz_32xK_to_gmem<K_DIM, IS_EVEN_T>(dq2 + sub_k_off, ov.p2.sub.bf.s_sub0, hk_stride, sub_valid, tid);
      store_swz_32xK_to_gmem<K_DIM, IS_EVEN_T>(dk2 + sub_k_off, ov.p2.sub.bf.s_sub1, hk_stride, sub_valid, tid);
      store_swz_32xK_to_gmem<K_DIM, IS_EVEN_T>(db2 + sub_k_off, s_dead_tile, hk_stride, sub_valid, tid);
      __syncthreads();
      load_bf16_32xK_swz<K_DIM, IS_EVEN_T>(s_dead_tile, g_org + sub_k_off, hk_stride, sub_valid, tid);
      cp_async_commit();
    }

    // ---- (5) Stage f_dq2 -> s_dg_buf while g_org cp.async completes, then reverse cumsum! ----
    {
      const int rr[2] = {mma_r0, mma_r1};
#pragma unroll
      for (int n = 0; n < WN_K; ++n) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int r = rr[rh];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int k_i = k_col_base + n * 8 + mma_c_off + j;
            const int idx = (K_DIM == 64) ? swz_f32_32x64(r, k_i) : swz_f32_32x32(r, k_i);
            ov.p2.sub.s_dg_buf[idx] = f_dq2[n][rh * 2 + j];
          }
        }
      }
    }
    cp_async_wait_all();
    __syncthreads();

    // Each warp handles COLS_PER_WARP columns, lane 0..31 = rows 0..31 -> 5-step __shfl_down_sync!
    for (int ci = 0; ci < COLS_PER_WARP; ++ci) {
      const int k_i = warp_id * COLS_PER_WARP + ci;
      const int idx = (K_DIM == 64) ? swz_f32_32x64(lane, k_i) : swz_f32_32x32(lane, k_i);
      float suf = ov.p2.sub.s_dg_buf[idx];
#pragma unroll
      for (int delta = 1; delta < 32; delta <<= 1) {
        const float other = __shfl_down_sync(0xffffffffu, suf, delta);
        if (lane + delta < 32) suf += other;
      }
      const float sub_total = __shfl_sync(0xffffffffu, suf, 0);
      // Only lane 0 reads & updates st.p2.s_carry[k_i] -> zero intra-warp WAR race under ITS!
      const float carry_in = __shfl_sync(0xffffffffu, (lane == 0) ? st.p2.s_carry[k_i] : 0.0f, 0);
      if (lane == 0) {
        st.p2.s_carry[k_i] = carry_in + sub_total;
      }

      const int r_abs = r0 + lane;
      const bool vr = IS_EVEN_T || (r_abs < valid_rows);
      float dg_o = 0.0f;
      if (vr) {
        const float dyg = suf + carry_in;
        const float gorg_raw = __bfloat162float(s_dead_tile[swz_k_idx<K_DIM>(lane, k_i)]);
        const float bias_k = has_bias ? load_scalar_f32(dt_bias, i_h * K_DIM + k_i, dt_bias_is_fp32) : 0.0f;
        const float gorg = gorg_raw + bias_k;
        float da_term = 0.0f;
        if (use_lower_bound) {
          const float sig = fast_sigmoid(A_exp * gorg);
          dg_o = (dyg * (lower_bound * sig * (1.0f - sig))) * A_exp;
          da_term = dg_o * gorg;
        } else {
          const float neg_A = -A_exp;
          const float sp_v = (gorg > 20.0f) ? gorg : __logf(1.0f + __expf(gorg));
          const float yg_v = neg_A * sp_v;
          dg_o = neg_A * (dyg * fast_sigmoid(gorg));
          da_term = dyg * yg_v;
        }
        r_da_acc += da_term;
      }
      // Write dg_o back into s_dg_buf (0 bank conflicts!) for coalesced 128-bit store of dg_out!
      ov.p2.sub.s_dg_buf[idx] = dg_o;

      if (has_bias) {
        float db_sum = dg_o;
#pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
          db_sum += __shfl_xor_sync(0xffffffffu, db_sum, delta);
        }
        if (lane == 0) {
          if (i_i == 1) {
            st.p2.s_aux[k_i] = db_sum;
          } else {
            atomicAdd(dt_bias_f32 + i_h * K_DIM + k_i, st.p2.s_aux[k_i] + db_sum);
          }
        }
      }
    }
    __syncthreads();

    // 100% coalesced 128-bit BF16 global store of dg_out[32, K_DIM]
    // Warp-ID bit flip on i_i==0 prevents CUDA 12.9 from CSE-dragging 8 swz_f32 indices across halves (-32B stack!)
    {
      constexpr int kChunksPerRow = K_DIM / 8;
      constexpr int kTotalChunks = 32 * kChunksPerRow;
      const int tid_dg = (i_i == 1) ? tid : ((K_DIM == 64) ? (tid ^ 128) : tid);
      if (tid_dg < kTotalChunks) {
        const int r = tid_dg / kChunksPerRow;
        const int c = (tid_dg % kChunksPerRow) * 8;
        if (IS_EVEN_T || (r < sub_valid)) {
          auto pack_dg = [&](int j0) -> uint32_t {
            const int i0 = (K_DIM == 64) ? swz_f32_32x64(r, j0) : swz_f32_32x32(r, j0);
            const int i1 = (K_DIM == 64) ? swz_f32_32x64(r, j0 + 1) : swz_f32_32x32(r, j0 + 1);
            return f32x2_to_bf16x2_u32(ov.p2.sub.s_dg_buf[i0], ov.p2.sub.s_dg_buf[i1]);
          };
          const uint4 dg_pack = make_uint4(pack_dg(c + 0), pack_dg(c + 2), pack_dg(c + 4), pack_dg(c + 6));
          *reinterpret_cast<uint4*>((dg_out + sub_k_off) + static_cast<uint32_t>(r * hk_stride + c)) = dg_pack;
        }
      }
    }
  }

  // ==========================================================================
  // Step 2C: Fused Warp-Shuffle Reduction + Direct L2 atomicAdd for dA_log!
  //   (dt_bias already emitted in i_i == 0 above! 0 partial buffers, 1 barrier!)
  // ==========================================================================
#pragma unroll
  for (int delta = 16; delta >= 1; delta >>= 1) {
    r_da_acc += __shfl_xor_sync(0xffffffffu, r_da_acc, delta);
  }
  if (lane == 0) {
    st.p2.s_aux[warp_id] = r_da_acc;
  }
  __syncthreads();
  if (tid == 0) {
    float cta_da = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      cta_da += st.p2.s_aux[w];
    }
    atomicAdd(dA_log_f32 + i_h, cta_da);
  }
}

template <int K_DIM, bool IS_EVEN_T>
void dispatch_wy_flags(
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
    int V,
    float scale,
    bool use_lower_bound,
    float lower_bound,
    float b_scale,
    float inv_b_scale,
    bool fuse_bw_sigmoid,
    bool fuse_w_sigmoid,
    cudaStream_t stream) {
  const dim3 grid(NT, B * H);
  const dim3 block(kWyThreads);
  const uint32_t flags =
      (a_log_is_fp32 ? kWyFlagALogFp32 : 0u) |
      (dt_bias_is_fp32 ? kWyFlagBiasFp32 : 0u) |
      ((dt_bias != nullptr) ? kWyFlagHasBias : 0u) |
      (use_lower_bound ? kWyFlagLowerBound : 0u) |
      (fuse_bw_sigmoid ? kWyFlagFuseBSig : 0u) |
      (fuse_w_sigmoid ? kWyFlagFuseWSig : 0u);

  // Unlock 100 KiB SMEM on Ada (sm_89) / 99 KiB on Blackwell GeForce (sm_120) so
  // 2 x 44.75 KiB = 89.5 KiB fits 2 full CTAs/SM (16 warps/SM) instead of 1 CTA/SM at default 64 KiB!
  static bool carveout_set = false;
  if (!carveout_set) {
    const cudaError_t err = cudaFuncSetAttribute(
        gdn2_wy_intra_gate_bwd_kernel<K_DIM, IS_EVEN_T>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
    }
    carveout_set = true;
  }

  gdn2_wy_intra_gate_bwd_kernel<K_DIM, IS_EVEN_T><<<grid, block, 0, stream>>>(
      q, k, v, b, w_gate, g_org, Akk, h, do_ptr, dh, dv,
      A_log, dt_bias,
      dv2, dw, dq2, dk2, db2, dg_out, dA_log_f32, dt_bias_f32,
      B, T, NT, H, V, scale, lower_bound, b_scale, inv_b_scale,
      flags);
}

}  // namespace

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
    cudaStream_t stream) {
  const float inv_b_scale = (b_scale == 0.0f) ? 0.0f : (1.0f / b_scale);
  const bool is_even = ((T % kWyBT) == 0);
  if (K == 64) {
    if (is_even) {
      dispatch_wy_flags<64, true>(
          q, k, v, b, w_gate, g_org, Akk, h, do_ptr, dh, dv,
          A_log, a_log_is_fp32, dt_bias, dt_bias_is_fp32,
          dv2, dw, dq2, dk2, db2, dg_out, dA_log_f32, dt_bias_f32,
          B, T, NT, H, V, scale, use_lower_bound, lower_bound,
          b_scale, inv_b_scale, fuse_bw_sigmoid, fuse_w_sigmoid, stream);
    } else {
      dispatch_wy_flags<64, false>(
          q, k, v, b, w_gate, g_org, Akk, h, do_ptr, dh, dv,
          A_log, a_log_is_fp32, dt_bias, dt_bias_is_fp32,
          dv2, dw, dq2, dk2, db2, dg_out, dA_log_f32, dt_bias_f32,
          B, T, NT, H, V, scale, use_lower_bound, lower_bound,
          b_scale, inv_b_scale, fuse_bw_sigmoid, fuse_w_sigmoid, stream);
    }
  } else {
    if (is_even) {
      dispatch_wy_flags<32, true>(
          q, k, v, b, w_gate, g_org, Akk, h, do_ptr, dh, dv,
          A_log, a_log_is_fp32, dt_bias, dt_bias_is_fp32,
          dv2, dw, dq2, dk2, db2, dg_out, dA_log_f32, dt_bias_f32,
          B, T, NT, H, V, scale, use_lower_bound, lower_bound,
          b_scale, inv_b_scale, fuse_bw_sigmoid, fuse_w_sigmoid, stream);
    } else {
      dispatch_wy_flags<32, false>(
          q, k, v, b, w_gate, g_org, Akk, h, do_ptr, dh, dv,
          A_log, a_log_is_fp32, dt_bias, dt_bias_is_fp32,
          dv2, dw, dq2, dk2, db2, dg_out, dA_log_f32, dt_bias_f32,
          B, T, NT, H, V, scale, use_lower_bound, lower_bound,
          b_scale, inv_b_scale, fuse_bw_sigmoid, fuse_w_sigmoid, stream);
    }
  }
}

}  // namespace gdn2_cuda
