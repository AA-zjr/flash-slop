#include "gdn2_intracard_cp.h"

#include <c10/cuda/CUDAException.h>

#include <atomic>

namespace gdn2_cp {
namespace {

int get_cached_sm_count() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    return 132;
  }
  static constexpr int kMaxCachedDevices = 64;
  static std::atomic<int> cached_sm_counts[kMaxCachedDevices];
  if (dev < kMaxCachedDevices) {
    const int cached = cached_sm_counts[dev].load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
  }
  int sm_count = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      sm_count <= 0) {
    return 132;
  }
  if (dev < kMaxCachedDevices) {
    cached_sm_counts[dev].store(sm_count, std::memory_order_relaxed);
  }
  return sm_count;
}

int select_merge_tile_v(int B, int HV, int V, int tile_v_override) {
  if (tile_v_override == kTileVSmall || tile_v_override == kTileV) {
    return tile_v_override;
  }
  const int sm_count = get_cached_sm_count();
  const int64_t ctas_v32 = static_cast<int64_t>((V + kTileV - 1) / kTileV) * B * HV;
  return (ctas_v32 < sm_count && V >= kTileVSmall) ? kTileVSmall : kTileV;
}

// 3-pass TF32x3 MMA: C[16xTILE_V] += A_f32[16x64] @ B_f32[64xTILE_V]
// Preserves full IEEE FP32 accuracy across multi-partition M-chain merges.
// Zero bank conflicts on both s_A (stride 68 -> 4 mod 32) and s_B (stride 40/24 -> +-8 mod 32).
template <int TILE_V>
__device__ __forceinline__ void warp_gemm_tf32x3_16xTVx64(
    float acc[TILE_V / 8][4],
    const float* __restrict__ s_A,
    const float* __restrict__ s_B,
    int row_base,
    int group,
    int t4) {
  static_assert(TILE_V == 16 || TILE_V == 32, "TILE_V must be 16 or 32");
  constexpr int kNJ = TILE_V / 8;
  constexpr int kStrideB = (TILE_V == 16) ? kSmemStrideF32_16 : kSmemStrideF32_32;
  const int r0 = row_base + group;
  const int r1 = r0 + 8;

  #pragma unroll
  for (int kk = 0; kk < 64; kk += 8) {
    const int k0 = kk + t4;
    const int k4 = k0 + 4;
    uint32_t a_hi[4], a_lo[4];
    split_f32_to_tf32_pair(s_A[r0 * kSmemStrideF32_64 + k0], a_hi[0], a_lo[0]);
    split_f32_to_tf32_pair(s_A[r1 * kSmemStrideF32_64 + k0], a_hi[1], a_lo[1]);
    split_f32_to_tf32_pair(s_A[r0 * kSmemStrideF32_64 + k4], a_hi[2], a_lo[2]);
    split_f32_to_tf32_pair(s_A[r1 * kSmemStrideF32_64 + k4], a_hi[3], a_lo[3]);

    #pragma unroll
    for (int nj = 0; nj < kNJ; ++nj) {
      const int col = nj * 8 + group;
      uint32_t b_hi[2], b_lo[2];
      split_f32_to_tf32_pair(s_B[k0 * kStrideB + col], b_hi[0], b_lo[0]);
      split_f32_to_tf32_pair(s_B[k4 * kStrideB + col], b_hi[1], b_lo[1]);
      mma_m16n8k8_tf32(acc[nj], a_hi, b_hi, acc[nj]);
      mma_m16n8k8_tf32(acc[nj], a_hi, b_lo, acc[nj]);
      mma_m16n8k8_tf32(acc[nj], a_lo, b_hi, acc[nj]);
    }
  }
}

// ============================================================================
// Stage 2: Cross-partition FP32/TF32x3 boundary state merge with true-skip,
// adaptive TILE_V (16 vs 32), and zero-copy TRANSPOSE_M (M_bwd = M_fwd^T).
// Grid: (ceil(V / TILE_V), B * HV), Block: 128 (4 warps)
// SMEM:
//   TILE_V=32: 17,408 + 10,240 = 27,648 B (~27.0 KiB <= 48 KiB -> >=3 CTAs/SM)
//   TILE_V=16: 17,408 +  6,144 = 23,552 B (~23.0 KiB <= 48 KiB -> >=4 CTAs/SM)
// ============================================================================
template <bool IS_BWD, int TILE_V, bool TRANSPOSE_M>
__global__ void gdn2_cp_merge_kernel(
    const float* __restrict__ s_tilde,
    const float* __restrict__ m_mat,
    const float* __restrict__ edge_state,
    const int16_t* __restrict__ win_len_table,
    const uint8_t* __restrict__ head_has_weak,
    float* __restrict__ state_init,
    int HV,
    int K,
    int V,
    int P) {
  static_assert(TILE_V == 16 || TILE_V == 32, "TILE_V must be 16 or 32");
  constexpr int kNJ = TILE_V / 8;
  constexpr int kSmemStrideS = (TILE_V == 16) ? kSmemStrideF32_16 : kSmemStrideF32_32;
  constexpr int kTileVShift = (TILE_V == 16) ? 4 : 5;
  constexpr int kTileVMask = TILE_V - 1;

  const int iv = static_cast<int>(blockIdx.x);
  const int bh = static_cast<int>(blockIdx.y);
  const int b = bh / HV;
  const int hv = bh % HV;
  const int v_base = iv * TILE_V;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int t4 = lane & 3;
  const int row_base = warp * 16;

  alignas(16) __shared__ float s_M[kMaxK * kSmemStrideF32_64];  // 17,408 B
  alignas(16) __shared__ float s_S[kMaxK * kSmemStrideS];       //  6,144 B (16) or 10,240 B (32)

  const int edge_p = IS_BWD ? (P - 1) : 0;
  float* edge_dst = state_init + ((static_cast<int64_t>(b) * P + edge_p) * HV + hv) * K * V;
  const float* edge_src = (edge_state != nullptr)
                              ? (edge_state + static_cast<int64_t>(bh) * K * V)
                              : nullptr;

  // Populate boundary edge (p=0 fwd or p=P-1 bwd) and stage into s_S.
  for (int idx = tid; idx < kMaxK * TILE_V; idx += kThreadsPerBlock) {
    const int rk = idx >> kTileVShift;
    const int cv = idx & kTileVMask;
    const int v_abs = v_base + cv;
    float val = 0.0f;
    if (rk < K && v_abs < V) {
      if (edge_src != nullptr) {
        val = edge_src[static_cast<int64_t>(rk) * V + v_abs];
      }
      edge_dst[static_cast<int64_t>(rk) * V + v_abs] = val;
    }
    s_S[rk * kSmemStrideS + cv] = val;
  }

  // Whole-head true-skip: all interior boundaries were already written by Stage 1.
  if (P <= 1 || head_has_weak[bh] == 0) {
    return;
  }
  __syncthreads();

  const int r0 = row_base + group;
  const int r1 = r0 + 8;

  for (int step = 1; step < P; ++step) {
    const int p = IS_BWD ? (P - 1 - step) : step;
    const int src_p = IS_BWD ? (p + 1) : (p - 1);
    const int16_t wlen = win_len_table[static_cast<int64_t>(bh) * P + p];

    if (wlen > 0) {
      // Strong-decay boundary: state_init[p] is already finalized by Stage 1.
      // Only reload s_S if the next boundary in the scan order is weak-decay.
      if (step + 1 < P) {
        const int next_p = IS_BWD ? (p - 1) : (p + 1);
        if (win_len_table[static_cast<int64_t>(bh) * P + next_p] == 0) {
          const float* cur_src = state_init + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * V;
          for (int idx = tid; idx < kMaxK * TILE_V; idx += kThreadsPerBlock) {
            const int rk = idx >> kTileVShift;
            const int cv = idx & kTileVMask;
            const int v_abs = v_base + cv;
            s_S[rk * kSmemStrideS + cv] =
                (rk < K && v_abs < V) ? cur_src[static_cast<int64_t>(rk) * V + v_abs] : 0.0f;
          }
          __syncthreads();
        }
      }
      continue;
    }

    // Weak-decay boundary: state_init[p] = s_tilde[src_p] + op(M[src_p]) @ s_S
    // When TRANSPOSE_M=true, global reads stay 100% coalesced (m_src[src_r, src_c])
    // and scatter transposed into s_M[src_c, src_r] so s_M holds M_fwd[src_p]^T == M_bwd[src_p].
    const float* m_src = m_mat + ((static_cast<int64_t>(b) * P + src_p) * HV + hv) * K * K;
    for (int idx = tid; idx < kMaxK * kMaxK; idx += kThreadsPerBlock) {
      const int src_r = idx >> 6;
      const int src_c = idx & 63;
      const float val =
          (src_r < K && src_c < K) ? m_src[static_cast<int64_t>(src_r) * K + src_c] : 0.0f;
      if constexpr (TRANSPOSE_M) {
        s_M[src_c * kSmemStrideF32_64 + src_r] = val;
      } else {
        s_M[src_r * kSmemStrideF32_64 + src_c] = val;
      }
    }
    __syncthreads();

    float acc[kNJ][4];
    #pragma unroll
    for (int nj = 0; nj < kNJ; ++nj) {
      acc[nj][0] = 0.0f;
      acc[nj][1] = 0.0f;
      acc[nj][2] = 0.0f;
      acc[nj][3] = 0.0f;
    }
    warp_gemm_tf32x3_16xTVx64<TILE_V>(acc, s_M, s_S, row_base, group, t4);
    __syncthreads();

    const float* st_src = s_tilde + ((static_cast<int64_t>(b) * P + src_p) * HV + hv) * K * V;
    float* dst = state_init + ((static_cast<int64_t>(b) * P + p) * HV + hv) * K * V;
    #pragma unroll
    for (int nj = 0; nj < kNJ; ++nj) {
      const int c0 = nj * 8 + 2 * t4;
      const int v0 = v_base + c0;
      const int v1 = v0 + 1;
      if (r0 < K && v0 < V) {
        const float val = acc[nj][0] + st_src[static_cast<int64_t>(r0) * V + v0];
        dst[static_cast<int64_t>(r0) * V + v0] = val;
        s_S[r0 * kSmemStrideS + c0] = val;
      } else {
        s_S[r0 * kSmemStrideS + c0] = 0.0f;
      }
      if (r0 < K && v1 < V) {
        const float val = acc[nj][1] + st_src[static_cast<int64_t>(r0) * V + v1];
        dst[static_cast<int64_t>(r0) * V + v1] = val;
        s_S[r0 * kSmemStrideS + c0 + 1] = val;
      } else {
        s_S[r0 * kSmemStrideS + c0 + 1] = 0.0f;
      }
      if (r1 < K && v0 < V) {
        const float val = acc[nj][2] + st_src[static_cast<int64_t>(r1) * V + v0];
        dst[static_cast<int64_t>(r1) * V + v0] = val;
        s_S[r1 * kSmemStrideS + c0] = val;
      } else {
        s_S[r1 * kSmemStrideS + c0] = 0.0f;
      }
      if (r1 < K && v1 < V) {
        const float val = acc[nj][3] + st_src[static_cast<int64_t>(r1) * V + v1];
        dst[static_cast<int64_t>(r1) * V + v1] = val;
        s_S[r1 * kSmemStrideS + c0 + 1] = val;
      } else {
        s_S[r1 * kSmemStrideS + c0 + 1] = 0.0f;
      }
    }
    __syncthreads();
  }
}

template <bool IS_BWD, int TILE_V>
void launch_cp_merge_typed(
    const float* s_tilde,
    const float* m_mat,
    const float* edge_state,
    const int16_t* win_len_table,
    const uint8_t* head_has_weak,
    float* state_init,
    int B,
    int HV,
    int K,
    int V,
    int P,
    bool transpose_m,
    cudaStream_t stream) {
  const int nv = (V + TILE_V - 1) / TILE_V;
  const dim3 grid(static_cast<unsigned int>(nv), static_cast<unsigned int>(B * HV));
  const dim3 block(kThreadsPerBlock);
  if (transpose_m) {
    gdn2_cp_merge_kernel<IS_BWD, TILE_V, true><<<grid, block, 0, stream>>>(
        s_tilde, m_mat, edge_state, win_len_table, head_has_weak, state_init, HV, K, V, P);
  } else {
    gdn2_cp_merge_kernel<IS_BWD, TILE_V, false><<<grid, block, 0, stream>>>(
        s_tilde, m_mat, edge_state, win_len_table, head_has_weak, state_init, HV, K, V, P);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void launch_cp_merge_fwd(
    const float* s_tilde,
    const float* m_fwd,
    const float* initial_state,
    const int16_t* fwd_win_len,
    const uint8_t* head_has_weak_fwd,
    float* h_init,
    int B,
    int HV,
    int K,
    int V,
    int P,
    bool transpose_m,
    int tile_v_override,
    cudaStream_t stream) {
  const int tile_v = select_merge_tile_v(B, HV, V, tile_v_override);
  if (tile_v == kTileVSmall) {
    launch_cp_merge_typed<false, kTileVSmall>(
        s_tilde, m_fwd, initial_state, fwd_win_len, head_has_weak_fwd, h_init,
        B, HV, K, V, P, transpose_m, stream);
  } else {
    launch_cp_merge_typed<false, kTileV>(
        s_tilde, m_fwd, initial_state, fwd_win_len, head_has_weak_fwd, h_init,
        B, HV, K, V, P, transpose_m, stream);
  }
}

void launch_cp_merge_bwd(
    const float* ds_tilde,
    const float* m_bwd,
    const float* dht,
    const int16_t* bwd_win_len,
    const uint8_t* head_has_weak_bwd,
    float* dh_init,
    int B,
    int HV,
    int K,
    int V,
    int P,
    bool transpose_m,
    int tile_v_override,
    cudaStream_t stream) {
  const int tile_v = select_merge_tile_v(B, HV, V, tile_v_override);
  if (tile_v == kTileVSmall) {
    launch_cp_merge_typed<true, kTileVSmall>(
        ds_tilde, m_bwd, dht, bwd_win_len, head_has_weak_bwd, dh_init,
        B, HV, K, V, P, transpose_m, stream);
  } else {
    launch_cp_merge_typed<true, kTileV>(
        ds_tilde, m_bwd, dht, bwd_win_len, head_has_weak_bwd, dh_init,
        B, HV, K, V, P, transpose_m, stream);
  }
}

}  // namespace gdn2_cp
