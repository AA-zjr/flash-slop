#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

namespace gdn2_cp {

constexpr int kChunkSize = 64;
constexpr int kMaxK = 64;
constexpr int kTileV = 32;
constexpr int kTileVSmall = 16;
constexpr int kThreadsPerBlock = 128;       // 4 warps
constexpr int kFusedThreadsPerBlock = 256;  // 8 warps (warps 0..3 S_tilde, warps 4..7 M_fwd)
constexpr int kMaxFusedVTiles = 4;          // up to 4 * 32 = 128 V-cols per fused forward CTA

// Padded shared memory strides (16-byte aligned) to eliminate 32-bank conflicts
// and support 128-bit cp.async + ldmatrix.sync.aligned.x4.m8n8.b16 directly.
constexpr int kSmemStrideBF16_64 = 72;   // 64 + 8 bf16 = 144 B (9 * 16B)
constexpr int kSmemStrideBF16_32 = 40;   // 32 + 8 bf16 =  80 B (5 * 16B)
constexpr int kSmemStrideF32_64 = 68;    // 64 + 4 float (0-conflict A reads in TF32x3 merge)
constexpr int kSmemStrideF32_64_B = 72;  // 64 + 8 float (0-conflict B reads in TF32 prepare_m)
constexpr int kSmemStrideF32_32 = 40;    // 32 + 8 float (0-conflict B reads in merge TILE_V=32)
constexpr int kSmemStrideF32_16 = 24;    // 16 + 8 float (0-conflict B reads in merge TILE_V=16)

#ifdef __CUDACC__

__device__ __forceinline__ int partition_chunk_start(int p, int NT, int P) {
  return (p * NT) / P;
}

__device__ __forceinline__ int partition_chunk_end(int p, int NT, int P) {
  return ((p + 1) * NT) / P;
}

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

// Named CTA-scoped 128-thread (4-warp) PTX barrier for warp-specialized fused kernels.
// Barrier IDs 1..15 are disjoint from __syncthreads() (barrier 0).
template <int BAR_ID>
__device__ __forceinline__ void bar_sync_128() {
  static_assert(BAR_ID >= 1 && BAR_ID <= 15, "BAR_ID must be in [1, 15]");
  asm volatile("bar.sync %0, 128;\n" : : "n"(BAR_ID) : "memory");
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

__device__ __forceinline__ int swz_bf16_64(int row, int col) {
  return (row << 6) + (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ int swz_bf16_32(int row, int col) {
  return (row << 5) + (col ^ (((row >> 1) & 3) << 3));
}

__device__ __forceinline__ int swz_bf16_16(int row, int col) {
  return (row << 4) + (col ^ (((row >> 2) & 1) << 3));
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t u) {
  return make_float2(
      __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u & 0xffffu))),
      __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u >> 16))));
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  const uint16_t u_lo = __bfloat16_as_ushort(lo);
  const uint16_t u_hi = __bfloat16_as_ushort(hi);
  return static_cast<uint32_t>(u_lo) | (static_cast<uint32_t>(u_hi) << 16);
}

__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ void split_f32_to_tf32_pair(
    float x,
    uint32_t& hi,
    uint32_t& lo) {
  hi = f32_to_tf32_rna(x);
  const float hi_f = __uint_as_float(hi);
  lo = f32_to_tf32_rna(x - hi_f);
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

// Warp-level Tensor Core TF32 MMA: D[16x8] = A[16x8] * B[8x8] + C[16x8]
// Used in Stage 2 3-pass (FP32 x FP32) TF32x3 boundary merge.
__device__ __forceinline__ void mma_m16n8k8_tf32(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

#endif  // __CUDACC__

// Stage 0: GPU decay-window planner (zero host sync).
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
    cudaStream_t stream);

// Stage 1: Fused forward S_tilde / truncated rollout + weak-decay M_fwd.
// When bwd_win_len != nullptr, also computes M_fwd[p] for all backward-weak
// partitions p in [1..P-1] (including p == P-1 when bwd_win_len[bh, P-2] == 0).
void launch_cp_prepare_fwd(
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const __nv_bfloat16* u,
    const float* gk,
    const int16_t* fwd_win_len,
    const int16_t* bwd_win_len,
    const uint8_t* head_has_weak_fwd,
    float* s_tilde,
    float* h_init,
    float* m_fwd,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    bool gk_is_last_only,
    bool skip_strong_in_prepare,
    cudaStream_t stream,
    bool use_v2 = true);

// Stage 1: Backward dS_tilde / truncated rollout + optional weak-decay M_bwd.
// When compute_m == false (M_fwd^T cached from forward), m_bwd may be nullptr
// and prepare_m_kernel is completely skipped.
void launch_cp_prepare_bwd(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const __nv_bfloat16* do_ptr,
    const __nv_bfloat16* dv_ptr,
    const __nv_bfloat16* a_ptr,
    const float* gk,
    const int16_t* bwd_win_len,
    const uint8_t* head_has_weak_bwd,
    float* ds_tilde,
    float* dh_init,
    float* m_bwd,
    float scale,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int V,
    int P,
    bool gk_is_last_only,
    bool skip_strong_in_prepare,
    bool compute_m,
    cudaStream_t stream,
    bool use_v2 = true);

// Debug/test helper: compute cumulative transition matrix M_fwd or M_bwd [B, P, HV, K, K].
// When win_len_table == nullptr, computes M[p] for all p in [0..P-1].
void launch_cp_prepare_m_only(
    const __nv_bfloat16* k,
    const __nv_bfloat16* w,
    const float* gk,
    const int16_t* win_len_table,
    float* m_out,
    int B,
    int T,
    int NT,
    int H,
    int HV,
    int K,
    int P,
    bool gk_is_last_only,
    bool is_bwd,
    cudaStream_t stream);

// Stage 2: Cross-partition FP32/TF32x3 boundary state merge with true-skip,
// adaptive TILE_V (16 vs 32), and optional zero-copy transposed M (M_bwd = M_fwd^T).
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
    cudaStream_t stream);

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
    cudaStream_t stream);

}  // namespace gdn2_cp

// PyTorch C++ entrypoints
std::vector<torch::Tensor> gdn2_cp_plan_cuda(
    const torch::Tensor& gk,
    int64_t T,
    int64_t P,
    double tau_log2,
    bool gk_is_last_only,
    bool compute_fwd,
    bool compute_bwd);

std::vector<torch::Tensor> gdn2_cp_prepare_fwd_cuda(
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& u,
    const torch::Tensor& gk,
    const c10::optional<torch::Tensor>& initial_state,
    int64_t P,
    double tau_log2,
    bool gk_is_last_only,
    bool skip_strong_in_prepare = false,
    bool compute_bwd_cache = false,
    bool use_v2 = true);

std::vector<torch::Tensor> gdn2_cp_prepare_bwd_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& do_tensor,
    const c10::optional<torch::Tensor>& dv_tensor,
    const c10::optional<torch::Tensor>& a_tensor,
    const torch::Tensor& gk,
    const c10::optional<torch::Tensor>& dht,
    double scale,
    int64_t P,
    double tau_log2,
    bool gk_is_last_only,
    bool skip_strong_in_prepare = false,
    const c10::optional<torch::Tensor>& cached_m_fwd = c10::nullopt,
    const c10::optional<torch::Tensor>& cached_bwd_win = c10::nullopt,
    const c10::optional<torch::Tensor>& cached_weak_bwd = c10::nullopt,
    bool use_v2 = true);

torch::Tensor gdn2_cp_prepare_m_only_cuda(
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& gk,
    const c10::optional<torch::Tensor>& win_len,
    int64_t P,
    bool gk_is_last_only,
    bool is_bwd);

torch::Tensor gdn2_cp_merge_only_cuda(
    const torch::Tensor& s_tilde,
    const torch::Tensor& m_mat,
    const c10::optional<torch::Tensor>& edge_state,
    const torch::Tensor& win_len,
    const torch::Tensor& head_has_weak,
    bool is_bwd,
    bool transpose_m = false,
    int64_t tile_v = 0,
    const c10::optional<torch::Tensor>& state_init_in = c10::nullopt);
