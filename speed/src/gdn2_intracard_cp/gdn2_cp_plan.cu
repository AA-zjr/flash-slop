#include "gdn2_intracard_cp.h"

#include <c10/cuda/CUDAException.h>
#include <cmath>

namespace gdn2_cp {
namespace {

__device__ __forceinline__ float load_gk_chunk(
    const float* __restrict__ gk,
    int b,
    int c,
    int hv,
    int k_idx,
    int T,
    int NT,
    int HV,
    int K,
    bool gk_is_last_only) {
  if (gk_is_last_only) {
    const int64_t idx = ((static_cast<int64_t>(b) * NT + c) * HV + hv) * K + k_idx;
    return gk[idx];
  }
  const int last_t = min((c + 1) * kChunkSize, T) - 1;
  const int64_t idx = ((static_cast<int64_t>(b) * T + last_t) * HV + hv) * K + k_idx;
  return gk[idx];
}

// Parallel Stage 0 planner: grid = (P, B * HV), block = 64 (2 warps).
//   - Warp 0 computes forward boundary p (scanning partition p-1 backwards).
//   - Warp 1 computes backward boundary p (scanning partition p+1 forwards).
// Each warp covers all K <= 64 channels in 32 lanes (2 channels/lane), so the
// max reduction uses pure warp shuffles with ZERO __shared__ and ZERO __syncthreads().
// Caller / launch_cp_plan pre-zeros head_has_weak_{fwd,bwd}; any weak boundary
// sets head_has_weak_*[bh] = 1 (byte-atomic identical-value store, zero host sync).
__global__ void gdn2_cp_plan_kernel(
    const float* __restrict__ gk,
    int16_t* __restrict__ fwd_win_len,
    int16_t* __restrict__ bwd_win_len,
    uint8_t* __restrict__ head_has_weak_fwd,
    uint8_t* __restrict__ head_has_weak_bwd,
    int T,
    int NT,
    int HV,
    int K,
    int P,
    float tau_log2,
    bool gk_is_last_only,
    bool compute_fwd,
    bool compute_bwd) {
  const int p = static_cast<int>(blockIdx.x);   // 0 .. P-1
  const int bh = static_cast<int>(blockIdx.y);  // 0 .. B*HV-1
  const int b = bh / HV;
  const int hv = bh % HV;
  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int lane = tid & 31;
  const int warp = tid >> 5;  // 0 = fwd, 1 = bwd

  const int k0 = lane;
  const int k1 = lane + 32;
  const bool valid0 = (k0 < K);
  const bool valid1 = (k1 < K);
  const bool allow_trunc = isfinite(tau_log2) && (tau_log2 < 0.0f);

  if (warp == 0) {
    if (!compute_fwd) {
      return;
    }
    if (p == 0) {
      if (lane == 0) {
        fwd_win_len[static_cast<int64_t>(bh) * P + 0] = 0;
      }
      return;
    }
    const int prev_start = partition_chunk_start(p - 1, NT, P);
    const int prev_end = partition_chunk_end(p - 1, NT, P);
    const int prev_len = prev_end - prev_start;

    int16_t found_win = 0;
    if (allow_trunc && prev_len > 0) {
      float acc0 = valid0 ? 0.0f : -1e30f;
      float acc1 = valid1 ? 0.0f : -1e30f;
      for (int step = 1; step <= prev_len; ++step) {
        const int c = prev_end - step;
        if (valid0) {
          acc0 += load_gk_chunk(gk, b, c, hv, k0, T, NT, HV, K, gk_is_last_only);
        }
        if (valid1) {
          acc1 += load_gk_chunk(gk, b, c, hv, k1, T, NT, HV, K, gk_is_last_only);
        }
        float wmax = fmaxf(acc0, acc1);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, offset));
        }
        if (wmax <= tau_log2) {
          found_win = static_cast<int16_t>(step);
          break;
        }
      }
    }
    if (lane == 0) {
      fwd_win_len[static_cast<int64_t>(bh) * P + p] = found_win;
      if (found_win == 0) {
        head_has_weak_fwd[bh] = 1;
      }
    }
  } else {
    if (!compute_bwd) {
      return;
    }
    if (p == P - 1) {
      if (lane == 0) {
        bwd_win_len[static_cast<int64_t>(bh) * P + (P - 1)] = 0;
      }
      return;
    }
    const int next_start = partition_chunk_start(p + 1, NT, P);
    const int next_end = partition_chunk_end(p + 1, NT, P);
    const int next_len = next_end - next_start;

    int16_t found_win = 0;
    if (allow_trunc && next_len > 0) {
      float acc0 = valid0 ? 0.0f : -1e30f;
      float acc1 = valid1 ? 0.0f : -1e30f;
      for (int step = 1; step <= next_len; ++step) {
        const int c = next_start + step - 1;
        if (valid0) {
          acc0 += load_gk_chunk(gk, b, c, hv, k0, T, NT, HV, K, gk_is_last_only);
        }
        if (valid1) {
          acc1 += load_gk_chunk(gk, b, c, hv, k1, T, NT, HV, K, gk_is_last_only);
        }
        float wmax = fmaxf(acc0, acc1);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, offset));
        }
        if (wmax <= tau_log2) {
          found_win = static_cast<int16_t>(step);
          break;
        }
      }
    }
    if (lane == 0) {
      bwd_win_len[static_cast<int64_t>(bh) * P + p] = found_win;
      if (found_win == 0) {
        head_has_weak_bwd[bh] = 1;
      }
    }
  }
}

}  // namespace

void launch_cp_plan(
    const float* gk,
    int16_t* fwd_win_len,
    int16_t* bwd_win_len,
    uint8_t* head_has_weak_fwd,
    uint8_t* head_has_weak_bwd,
    int B,
    int T,
    int NT,
    int HV,
    int K,
    int P,
    float tau_log2,
    bool gk_is_last_only,
    bool compute_fwd,
    bool compute_bwd,
    cudaStream_t stream) {
  if ((!compute_fwd && !compute_bwd) || P <= 0 || B <= 0 || HV <= 0) {
    return;
  }
  const size_t n_heads = static_cast<size_t>(B) * static_cast<size_t>(HV);
  if (compute_fwd && head_has_weak_fwd != nullptr) {
    C10_CUDA_CHECK(cudaMemsetAsync(head_has_weak_fwd, 0, n_heads, stream));
  }
  if (compute_bwd && head_has_weak_bwd != nullptr) {
    C10_CUDA_CHECK(cudaMemsetAsync(head_has_weak_bwd, 0, n_heads, stream));
  }
  const dim3 grid(static_cast<unsigned int>(P), static_cast<unsigned int>(B * HV));
  const dim3 block(64);
  gdn2_cp_plan_kernel<<<grid, block, 0, stream>>>(
      gk,
      fwd_win_len,
      bwd_win_len,
      head_has_weak_fwd,
      head_has_weak_bwd,
      T,
      NT,
      HV,
      K,
      P,
      tau_log2,
      gk_is_last_only,
      compute_fwd,
      compute_bwd);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gdn2_cp
