#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

namespace {

constexpr int kKernelWidth = 4;
constexpr int kChannelTile = 64;
constexpr int kTimeTile = 128;
constexpr int kHalo = kKernelWidth - 1;
constexpr int kGradComponents = kKernelWidth + 1;  // dW[4] + dbias

__device__ __forceinline__ float load_bf16(const __nv_bfloat16* ptr) {
  return __bfloat162float(*ptr);
}

__device__ __forceinline__ float silu_grad_from_pre_activation(float z) {
  const float sigmoid = 1.0f / (1.0f + __expf(-z));
  return sigmoid * (1.0f + z * (1.0f - sigmoid));
}

__device__ __forceinline__ float load_split_grad(
    const __nv_bfloat16* dq,
    const __nv_bfloat16* dk,
    const __nv_bfloat16* dv,
    int64_t t,
    int64_t c,
    int64_t stream_channels) {
  const int64_t stream = c / stream_channels;
  const int64_t local_c = c - stream * stream_channels;
  const int64_t offset = t * stream_channels + local_c;
  if (stream == 0) {
    return load_bf16(dq + offset);
  }
  if (stream == 1) {
    return load_bf16(dk + offset);
  }
  return load_bf16(dv + offset);
}

__global__ void split_conv_dx_partials_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ dq,
    const __nv_bfloat16* __restrict__ dk,
    const __nv_bfloat16* __restrict__ dv,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ partials,
    int64_t T,
    int64_t C,
    int64_t stream_channels) {
  const int lane = threadIdx.x;
  const int64_t c = static_cast<int64_t>(blockIdx.x) * kChannelTile + lane;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kTimeTile;
  const int tile_index = blockIdx.y;

  extern __shared__ float shared_dpre[];

  float w0 = 0.0f;
  float w1 = 0.0f;
  float w2 = 0.0f;
  float w3 = 0.0f;
  float b = 0.0f;
  if (c < C) {
    const __nv_bfloat16* wc = weight + c * kKernelWidth;
    w0 = load_bf16(wc + 0);
    w1 = load_bf16(wc + 1);
    w2 = load_bf16(wc + 2);
    w3 = load_bf16(wc + 3);
    b = load_bf16(bias + c);
  }

#pragma unroll 1
  for (int local_t = 0; local_t < kTimeTile + kHalo; ++local_t) {
    float dpre = 0.0f;
    const int64_t t = t0 + local_t;
    if (c < C && t < T) {
      float z = b;
      if (t >= 3) z += load_bf16(x + (t - 3) * C + c) * w0;
      if (t >= 2) z += load_bf16(x + (t - 2) * C + c) * w1;
      if (t >= 1) z += load_bf16(x + (t - 1) * C + c) * w2;
      z += load_bf16(x + t * C + c) * w3;
      const float grad = load_split_grad(dq, dk, dv, t, c, stream_channels);
      dpre = grad * silu_grad_from_pre_activation(z);
    }
    shared_dpre[local_t * kChannelTile + lane] = dpre;
  }
  __syncthreads();

  if (c >= C) {
    return;
  }

  float dw0 = 0.0f;
  float dw1 = 0.0f;
  float dw2 = 0.0f;
  float dw3 = 0.0f;
  float db = 0.0f;

#pragma unroll 1
  for (int local_t = 0; local_t < kTimeTile; ++local_t) {
    const int64_t t = t0 + local_t;
    if (t >= T) {
      break;
    }

    const float dpre = shared_dpre[local_t * kChannelTile + lane];
    db += dpre;
    if (t >= 3) dw0 += dpre * load_bf16(x + (t - 3) * C + c);
    if (t >= 2) dw1 += dpre * load_bf16(x + (t - 2) * C + c);
    if (t >= 1) dw2 += dpre * load_bf16(x + (t - 1) * C + c);
    dw3 += dpre * load_bf16(x + t * C + c);

    float dx_value = dpre * w3;
    if (t + 1 < T) dx_value += shared_dpre[(local_t + 1) * kChannelTile + lane] * w2;
    if (t + 2 < T) dx_value += shared_dpre[(local_t + 2) * kChannelTile + lane] * w1;
    if (t + 3 < T) dx_value += shared_dpre[(local_t + 3) * kChannelTile + lane] * w0;
    dx[t * C + c] = __float2bfloat16_rn(dx_value);
  }

  const int64_t partial_base =
      (static_cast<int64_t>(tile_index) * C + c) * kGradComponents;
  partials[partial_base + 0] = dw0;
  partials[partial_base + 1] = dw1;
  partials[partial_base + 2] = dw2;
  partials[partial_base + 3] = dw3;
  partials[partial_base + 4] = db;
}

__global__ void reduce_conv_partials_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ dweight,
    __nv_bfloat16* __restrict__ dbias,
    int64_t C,
    int num_time_tiles) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }

  float dw0 = 0.0f;
  float dw1 = 0.0f;
  float dw2 = 0.0f;
  float dw3 = 0.0f;
  float db = 0.0f;
#pragma unroll 1
  for (int tile = 0; tile < num_time_tiles; ++tile) {
    const int64_t base = (static_cast<int64_t>(tile) * C + c) * kGradComponents;
    dw0 += partials[base + 0];
    dw1 += partials[base + 1];
    dw2 += partials[base + 2];
    dw3 += partials[base + 3];
    db += partials[base + 4];
  }
  __nv_bfloat16* out = dweight + c * kKernelWidth;
  out[0] = __float2bfloat16_rn(dw0);
  out[1] = __float2bfloat16_rn(dw1);
  out[2] = __float2bfloat16_rn(dw2);
  out[3] = __float2bfloat16_rn(dw3);
  dbias[c] = __float2bfloat16_rn(db);
}

}  // namespace

std::vector<torch::Tensor> sm120_kda_split_conv_backward_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    const torch::Tensor& dq,
    const torch::Tensor& dk,
    const torch::Tensor& dv) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t T = x.size(1);
  const int64_t C = x.size(2);
  const int64_t stream_channels = C / 3;
  const int num_time_tiles = static_cast<int>((T + kTimeTile - 1) / kTimeTile);

  auto dx = torch::empty_like(x);
  auto dweight = torch::empty_like(weight);
  auto dbias = torch::empty_like(bias);
  auto partials = torch::empty(
      {num_time_tiles, C, kGradComponents},
      x.options().dtype(torch::kFloat32));

  const dim3 block(kChannelTile);
  const dim3 grid(
      static_cast<unsigned int>((C + kChannelTile - 1) / kChannelTile),
      static_cast<unsigned int>(num_time_tiles));
  const size_t shared_bytes =
      static_cast<size_t>(kTimeTile + kHalo) * kChannelTile * sizeof(float);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  split_conv_dx_partials_kernel<<<grid, block, shared_bytes, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
      partials.data_ptr<float>(),
      T,
      C,
      stream_channels);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  constexpr int kReduceThreads = 256;
  const dim3 reduce_block(kReduceThreads);
  const dim3 reduce_grid(static_cast<unsigned int>((C + kReduceThreads - 1) / kReduceThreads));
  reduce_conv_partials_kernel<<<reduce_grid, reduce_block, 0, stream>>>(
      partials.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(dweight.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dbias.data_ptr<at::BFloat16>()),
      C,
      num_time_tiles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {dx, dweight, dbias};
}
