#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace fp8_sm120_gemm {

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
    cudaStream_t stream);

}  // namespace fp8_sm120_gemm

namespace {

void check_fp8_2d_input(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 2, name, " must be 2D");
  TORCH_CHECK(
      t.scalar_type() == torch::kUInt8 || t.scalar_type() == torch::kFloat8_e4m3fn,
      name,
      " must have dtype uint8 or float8_e4m3fn");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
      name,
      " data pointer must be 16-byte aligned");
}

torch::Tensor prepare_output(
    const c10::optional<torch::Tensor>& out_opt,
    int64_t M,
    int64_t N,
    const torch::Device& dev,
    bool out_bf16,
    bool accumulate) {
  const auto want_dtype = out_bf16 ? torch::kBFloat16 : torch::kFloat32;
  if (out_opt.has_value() && out_opt->defined()) {
    torch::Tensor out = *out_opt;
    TORCH_CHECK(out.is_cuda(), "out must be a CUDA tensor");
    TORCH_CHECK(out.device() == dev, "out must be on the same CUDA device");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N, "out shape mismatch");
    TORCH_CHECK(out.scalar_type() == want_dtype, "out dtype mismatch");
    return out;
  }
  TORCH_CHECK(!accumulate, "accumulate=True requires an explicit pre-allocated out tensor");
  return torch::empty({M, N}, torch::TensorOptions().device(dev).dtype(want_dtype));
}

// Stream-keyed persistent FP32 Split-K workspace (<= 32 MiB) to eliminate per-call
// caching-allocator churn across hundreds of Split-K Wgrad calls per step.
constexpr int64_t kMaxCachedSplitKElems = 8LL * 1024LL * 1024LL;  // 32 MiB FP32

struct SplitKWorkspaceKey {
  int device;
  uintptr_t stream;
  bool operator==(const SplitKWorkspaceKey& o) const {
    return device == o.device && stream == o.stream;
  }
};

float* get_splitk_workspace(
    const torch::Device& dev,
    cudaStream_t stream,
    int64_t need_elems,
    torch::Tensor& temp_holder) {
  if (need_elems > kMaxCachedSplitKElems) {
    temp_holder = torch::empty(
        {need_elems}, torch::TensorOptions().device(dev).dtype(torch::kFloat32));
    return temp_holder.data_ptr<float>();
  }
  static std::mutex mu;
  // Intentional immortal container so static ~Tensor() never runs after CUDA driver teardown.
  static auto* cache = new std::vector<std::pair<SplitKWorkspaceKey, torch::Tensor>>();
  const SplitKWorkspaceKey key{dev.index(), reinterpret_cast<uintptr_t>(stream)};
  std::lock_guard<std::mutex> lock(mu);
  for (auto& kv : *cache) {
    if (kv.first == key) {
      if (!kv.second.defined() || kv.second.numel() < need_elems) {
        kv.second = torch::empty(
            {need_elems}, torch::TensorOptions().device(dev).dtype(torch::kFloat32));
      }
      return kv.second.data_ptr<float>();
    }
  }
  torch::Tensor buf = torch::empty(
      {need_elems}, torch::TensorOptions().device(dev).dtype(torch::kFloat32));
  cache->emplace_back(key, buf);
  return cache->back().second.data_ptr<float>();
}

void check_fp32_scalar_device(
    const torch::Tensor& t,
    const torch::Device& dev,
    const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device as a");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must have dtype float32");
  TORCH_CHECK(t.numel() == 1, name, " must contain exactly 1 element");
}

torch::Tensor launch_checked(
    const torch::Tensor& a,
    const torch::Tensor& b,
    float scale_ab,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    const c10::optional<torch::Tensor>& out_opt,
    int64_t mode,
    int64_t tile_id,
    bool out_bf16,
    bool accumulate,
    int64_t split_k) {
  check_fp8_2d_input(a, "a");
  check_fp8_2d_input(b, "b");
  const auto dev = a.device();
  TORCH_CHECK(b.device() == dev, "b must be on the same CUDA device as a");

  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "b.size(1) must equal a.size(1) (K)");
  TORCH_CHECK(M > 0 && N > 0 && K > 0, "M, N, K must be > 0");
  TORCH_CHECK(mode >= 0 && mode <= 3, "mode must be in {0:f32, 1:p2_k64, 2:p4_k128, 3:p8_k256}");
  TORCH_CHECK(
      tile_id >= 0 && tile_id <= 3,
      "tile_id must be in {0:96x128_4w_tma, 1:128x128_bk128_s3_tma, 2:128x128_bk128_s2_tma, 3:96x128_4w_cpasync}");
  const int64_t k_align = (tile_id == 1 || tile_id == 2) ? 128 : 64;
  TORCH_CHECK((K % k_align) == 0, "K must be a multiple of ", k_align, ", got ", K);
  TORCH_CHECK(split_k >= 1 && split_k <= 16, "split_k must be in [1, 16], got ", split_k);
  if (split_k > 1) {
    TORCH_CHECK(tile_id != 3, "split_k > 1 is only supported on TMA tiles (0, 1, 2)");
    const int64_t total_k_tiles = K / k_align;
    TORCH_CHECK(
        total_k_tiles >= split_k,
        "split_k=",
        split_k,
        " exceeds total K tiles=",
        total_k_tiles);
  }

  // Guard TMA tiles cleanly on sm_90+ / sm_120a (tile 3 works on sm_89+).
  if (tile_id != 3) {
    const auto* prop = at::cuda::getDeviceProperties(a.get_device());
    TORCH_CHECK(
        prop->major >= 9,
        "TMA tiles require sm_90+ (got sm_",
        prop->major,
        prop->minor,
        "); use tile_id=3 (cp.async) on sm_89");
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  torch::Tensor out = prepare_output(out_opt, M, N, dev, out_bf16, accumulate);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
  torch::Tensor partial_tmp;
  float* partial_ptr = nullptr;
  if (split_k > 1) {
    const int64_t need_elems = split_k * M * N;
    partial_ptr = get_splitk_workspace(dev, stream, need_elems, partial_tmp);
  }

  const cudaError_t err = fp8_sm120_gemm::launch_fp8_gemm_tn_sm120(
      reinterpret_cast<const uint8_t*>(a.data_ptr()),
      reinterpret_cast<const uint8_t*>(b.data_ptr()),
      out.data_ptr(),
      partial_ptr,
      scale_ab,
      scale_a_ptr,
      scale_b_ptr,
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      static_cast<int>(split_k),
      static_cast<int>(mode),
      static_cast<int>(tile_id),
      out_bf16,
      accumulate,
      stream);
  TORCH_CHECK(
      err == cudaSuccess,
      "fp8_gemm_tn_sm120_cuda launch failed: ",
      cudaGetErrorString(err));
  return out;
}

}  // namespace

torch::Tensor fp8_gemm_tn_sm120_cuda(
    const torch::Tensor& a,
    const torch::Tensor& b,
    double scale_ab,
    const c10::optional<torch::Tensor>& out_opt,
    int64_t mode,
    int64_t tile_id,
    bool out_bf16,
    bool accumulate,
    int64_t split_k) {
  return launch_checked(
      a,
      b,
      static_cast<float>(scale_ab),
      nullptr,
      nullptr,
      out_opt,
      mode,
      tile_id,
      out_bf16,
      accumulate,
      split_k);
}

torch::Tensor fp8_gemm_tn_sm120_devscale_cuda(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& scale_a_inv,
    const torch::Tensor& scale_b_inv,
    const c10::optional<torch::Tensor>& out_opt,
    int64_t mode,
    int64_t tile_id,
    bool out_bf16,
    bool accumulate,
    int64_t split_k) {
  const auto dev = a.device();
  check_fp32_scalar_device(scale_a_inv, dev, "scale_a_inv");
  check_fp32_scalar_device(scale_b_inv, dev, "scale_b_inv");
  return launch_checked(
      a,
      b,
      1.0f,
      scale_a_inv.data_ptr<float>(),
      scale_b_inv.data_ptr<float>(),
      out_opt,
      mode,
      tile_id,
      out_bf16,
      accumulate,
      split_k);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "fp8_gemm_tn_sm120",
      &fp8_gemm_tn_sm120_cuda,
      "SM120a FP8 E4M3 TN GEMM with TMA + FP16-acc + interleaved FP32 promotion + Split-K",
      py::arg("a"),
      py::arg("b"),
      py::arg("scale_ab"),
      py::arg("out"),
      py::arg("mode"),
      py::arg("tile_id"),
      py::arg("out_bf16"),
      py::arg("accumulate"),
      py::arg("split_k") = 1);
  m.def(
      "fp8_gemm_tn_sm120_devscale",
      &fp8_gemm_tn_sm120_devscale_cuda,
      "SM120a FP8 E4M3 TN GEMM with zero-sync 1-element FP32 device scale_inv pointers + Split-K",
      py::arg("a"),
      py::arg("b"),
      py::arg("scale_a_inv"),
      py::arg("scale_b_inv"),
      py::arg("out"),
      py::arg("mode"),
      py::arg("tile_id"),
      py::arg("out_bf16"),
      py::arg("accumulate"),
      py::arg("split_k") = 1);
}
