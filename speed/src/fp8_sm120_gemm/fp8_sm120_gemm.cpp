#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace fp8_sm120_gemm {

cudaError_t launch_fp8_gemm_tn_sm120_typed(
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
    bool a_e5m2,
    bool b_e5m2,
    cudaStream_t stream);

cudaError_t launch_fp8_gemm_fc1_silu_quant_sm120(
    const uint8_t* A,
    const uint8_t* B,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    const float* fc2_in_scale_ptr,
    int32_t* fc2_in_amax_i32_ptr,
    uint8_t* act_e4m3_out,
    uint8_t* fc1_e4m3_out,
    float* fc1_scale_out,
    int M,
    int N,
    int K,
    int mode,
    int tile_id,
    bool save_fc1_comp,
    cudaStream_t stream);

cudaError_t launch_fp8_gemm_fc2_dgrad_dsilu_quant_sm120(
    const uint8_t* A,
    const uint8_t* B,
    const float* scale_a_ptr,
    const float* scale_b_ptr,
    const uint8_t* fc1_e4m3_in,
    const float* fc1_scale_in,
    const float* fc2_in_scale_ptr,
    const float* fc1_go_scale_ptr,
    int32_t* fc1_go_amax_i32_ptr,
    uint8_t* act_col_out,
    uint8_t* dfc1_row_out,
    uint8_t* dfc1_col_out,
    int M,
    int N,
    int K,
    int mode,
    int tile_id,
    bool a_e5m2,
    bool compute_act_col,
    bool compute_dfc1_row,
    bool compute_dfc1_col,
    bool dfc1_is_e5m2,
    cudaStream_t stream);

}  // namespace fp8_sm120_gemm

namespace {

void check_fp8_2d_input(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 2, name, " must be 2D");
  TORCH_CHECK(
      t.scalar_type() == torch::kUInt8 ||
          t.scalar_type() == torch::kFloat8_e4m3fn ||
          t.scalar_type() == torch::kFloat8_e5m2,
      name,
      " must have dtype uint8, float8_e4m3fn, or float8_e5m2");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
      name,
      " data pointer must be 16-byte aligned");
}

void check_fp8_2d_output(
    const torch::Tensor& t,
    int64_t rows,
    int64_t cols,
    const torch::Device& dev,
    const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 2 && t.size(0) == rows && t.size(1) == cols, name, " shape mismatch");
  TORCH_CHECK(
      t.scalar_type() == torch::kUInt8 ||
          t.scalar_type() == torch::kFloat8_e4m3fn ||
          t.scalar_type() == torch::kFloat8_e5m2,
      name,
      " must have dtype uint8, float8_e4m3fn, or float8_e5m2");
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

void check_amax_scalar_device(
    const torch::Tensor& t,
    const torch::Device& dev,
    const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device as a");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(
      t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kInt32,
      name,
      " must have dtype float32 or int32");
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
    int64_t split_k,
    bool a_e5m2,
    bool b_e5m2) {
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
  TORCH_CHECK(!(a_e5m2 && b_e5m2), "E5M2 x E5M2 is not supported");
  if (a_e5m2 || b_e5m2) {
    TORCH_CHECK(tile_id != 3, "Mixed E5M2/E4M3 GEMM requires a TMA tile (0, 1, 2)");
  }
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

  const cudaError_t err = fp8_sm120_gemm::launch_fp8_gemm_tn_sm120_typed(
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
      a_e5m2,
      b_e5m2,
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
    int64_t split_k,
    bool a_e5m2,
    bool b_e5m2) {
  return launch_checked(
      a, b, static_cast<float>(scale_ab), nullptr, nullptr,
      out_opt, mode, tile_id, out_bf16, accumulate, split_k, a_e5m2, b_e5m2);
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
    int64_t split_k,
    bool a_e5m2,
    bool b_e5m2) {
  const auto dev = a.device();
  check_fp32_scalar_device(scale_a_inv, dev, "scale_a_inv");
  check_fp32_scalar_device(scale_b_inv, dev, "scale_b_inv");
  return launch_checked(
      a, b, 1.0f, scale_a_inv.data_ptr<float>(), scale_b_inv.data_ptr<float>(),
      out_opt, mode, tile_id, out_bf16, accumulate, split_k, a_e5m2, b_e5m2);
}

void fp8_gemm_fc1_silu_quant_sm120_cuda(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& scale_a_inv,
    const torch::Tensor& scale_b_inv,
    const torch::Tensor& fc2_in_scale,
    const torch::Tensor& fc2_in_amax,
    const torch::Tensor& act_e4m3_out,
    const c10::optional<torch::Tensor>& fc1_e4m3_out_opt,
    const c10::optional<torch::Tensor>& fc1_scale_out_opt,
    int64_t mode,
    int64_t tile_id,
    bool save_fc1_comp) {
  check_fp8_2d_input(a, "a");
  check_fp8_2d_input(b, "b");
  const auto dev = a.device();
  TORCH_CHECK(b.device() == dev, "b must be on the same CUDA device as a");
  check_fp32_scalar_device(scale_a_inv, dev, "scale_a_inv");
  check_fp32_scalar_device(scale_b_inv, dev, "scale_b_inv");
  check_fp32_scalar_device(fc2_in_scale, dev, "fc2_in_scale");
  check_amax_scalar_device(fc2_in_amax, dev, "fc2_in_amax");

  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "b.size(1) must equal a.size(1) (K)");
  TORCH_CHECK(M > 0 && N > 0 && K > 0, "M, N, K must be > 0");
  TORCH_CHECK((N % 128) == 0, "N must be a multiple of 128 for block-128 MLP epilogue, got ", N);
  TORCH_CHECK(mode >= 0 && mode <= 3, "mode must be in {0..3}");
  TORCH_CHECK(tile_id == 0 || tile_id == 1 || tile_id == 2, "tile_id must be a TMA tile (0, 1, 2)");
  const int64_t k_align = (tile_id == 0) ? 64 : 128;
  TORCH_CHECK((K % k_align) == 0, "K must be a multiple of ", k_align, ", got ", K);

  const auto* prop = at::cuda::getDeviceProperties(a.get_device());
  TORCH_CHECK(prop->major >= 9, "SM120 TMA MLP epilogue requires sm_90+");

  check_fp8_2d_output(act_e4m3_out, M, N, dev, "act_e4m3_out");
  uint8_t* fc1_e4m3_ptr = nullptr;
  float* fc1_scale_ptr = nullptr;
  if (save_fc1_comp) {
    TORCH_CHECK(
        fc1_e4m3_out_opt.has_value() && fc1_e4m3_out_opt->defined(),
        "fc1_e4m3_out required when save_fc1_comp=True");
    TORCH_CHECK(
        fc1_scale_out_opt.has_value() && fc1_scale_out_opt->defined(),
        "fc1_scale_out required when save_fc1_comp=True");
    check_fp8_2d_output(*fc1_e4m3_out_opt, M, N, dev, "fc1_e4m3_out");
    const torch::Tensor& sc = *fc1_scale_out_opt;
    TORCH_CHECK(
        sc.is_cuda() && sc.device() == dev && sc.is_contiguous() &&
            sc.scalar_type() == torch::kFloat32 && sc.dim() == 2 &&
            sc.size(0) == (N / 128) && sc.size(1) == M,
        "fc1_scale_out shape/dtype mismatch (expected [N/128, M] float32)");
    fc1_e4m3_ptr = reinterpret_cast<uint8_t*>(fc1_e4m3_out_opt->data_ptr());
    fc1_scale_ptr = sc.data_ptr<float>();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
  const cudaError_t err = fp8_sm120_gemm::launch_fp8_gemm_fc1_silu_quant_sm120(
      reinterpret_cast<const uint8_t*>(a.data_ptr()),
      reinterpret_cast<const uint8_t*>(b.data_ptr()),
      scale_a_inv.data_ptr<float>(),
      scale_b_inv.data_ptr<float>(),
      fc2_in_scale.data_ptr<float>(),
      reinterpret_cast<int32_t*>(fc2_in_amax.data_ptr()),
      reinterpret_cast<uint8_t*>(act_e4m3_out.data_ptr()),
      fc1_e4m3_ptr,
      fc1_scale_ptr,
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      static_cast<int>(mode),
      static_cast<int>(tile_id),
      save_fc1_comp,
      stream);
  TORCH_CHECK(
      err == cudaSuccess,
      "fp8_gemm_fc1_silu_quant_sm120 launch failed: ",
      cudaGetErrorString(err));
}

void fp8_gemm_fc2_dgrad_dsilu_quant_sm120_cuda(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& scale_a_inv,
    const torch::Tensor& scale_b_inv,
    const torch::Tensor& fc1_e4m3_in,
    const torch::Tensor& fc1_scale_in,
    const c10::optional<torch::Tensor>& fc2_in_scale_opt,
    const c10::optional<torch::Tensor>& fc1_go_scale_opt,
    const c10::optional<torch::Tensor>& fc1_go_amax_opt,
    const c10::optional<torch::Tensor>& act_col_out_opt,
    const c10::optional<torch::Tensor>& dfc1_row_out_opt,
    const c10::optional<torch::Tensor>& dfc1_col_out_opt,
    int64_t mode,
    int64_t tile_id,
    bool a_e5m2,
    bool dfc1_is_e5m2) {
  check_fp8_2d_input(a, "a");
  check_fp8_2d_input(b, "b");
  const auto dev = a.device();
  TORCH_CHECK(b.device() == dev, "b must be on the same CUDA device as a");
  check_fp32_scalar_device(scale_a_inv, dev, "scale_a_inv");
  check_fp32_scalar_device(scale_b_inv, dev, "scale_b_inv");

  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "b.size(1) must equal a.size(1) (K)");
  TORCH_CHECK(M > 0 && N > 0 && K > 0, "M, N, K must be > 0");
  TORCH_CHECK((N % 128) == 0, "N must be a multiple of 128 for block-128 MLP bwd epilogue, got ", N);
  TORCH_CHECK(mode >= 0 && mode <= 3, "mode must be in {0..3}");
  TORCH_CHECK(tile_id == 0 || tile_id == 1 || tile_id == 2, "tile_id must be a TMA tile (0, 1, 2)");
  const int64_t k_align = (tile_id == 0) ? 64 : 128;
  TORCH_CHECK((K % k_align) == 0, "K must be a multiple of ", k_align, ", got ", K);

  const auto* prop = at::cuda::getDeviceProperties(a.get_device());
  TORCH_CHECK(prop->major >= 9, "SM120 TMA MLP bwd epilogue requires sm_90+");

  check_fp8_2d_output(fc1_e4m3_in, M, N, dev, "fc1_e4m3_in");
  TORCH_CHECK(
      fc1_scale_in.is_cuda() && fc1_scale_in.device() == dev && fc1_scale_in.is_contiguous() &&
          fc1_scale_in.scalar_type() == torch::kFloat32 && fc1_scale_in.dim() == 2 &&
          fc1_scale_in.size(0) == (N / 128) && fc1_scale_in.size(1) == M,
      "fc1_scale_in shape/dtype mismatch (expected [N/128, M] float32)");

  const bool compute_act_col = act_col_out_opt.has_value() && act_col_out_opt->defined();
  const bool compute_dfc1_row = dfc1_row_out_opt.has_value() && dfc1_row_out_opt->defined();
  const bool compute_dfc1_col = dfc1_col_out_opt.has_value() && dfc1_col_out_opt->defined();
  TORCH_CHECK(
      compute_act_col || compute_dfc1_row || compute_dfc1_col,
      "At least one of act_col_out, dfc1_row_out, dfc1_col_out must be provided");

  const float* fc2_in_scale_ptr = nullptr;
  uint8_t* act_col_ptr = nullptr;
  if (compute_act_col) {
    TORCH_CHECK(
        fc2_in_scale_opt.has_value() && fc2_in_scale_opt->defined(),
        "fc2_in_scale required when act_col_out is provided");
    check_fp32_scalar_device(*fc2_in_scale_opt, dev, "fc2_in_scale");
    check_fp8_2d_output(*act_col_out_opt, N, M, dev, "act_col_out");
    fc2_in_scale_ptr = fc2_in_scale_opt->data_ptr<float>();
    act_col_ptr = reinterpret_cast<uint8_t*>(act_col_out_opt->data_ptr());
  }

  const float* fc1_go_scale_ptr = nullptr;
  int32_t* fc1_go_amax_ptr = nullptr;
  uint8_t* dfc1_row_ptr = nullptr;
  uint8_t* dfc1_col_ptr = nullptr;
  if (compute_dfc1_row || compute_dfc1_col) {
    TORCH_CHECK(
        fc1_go_scale_opt.has_value() && fc1_go_scale_opt->defined(),
        "fc1_go_scale required when dfc1_row_out or dfc1_col_out is provided");
    TORCH_CHECK(
        fc1_go_amax_opt.has_value() && fc1_go_amax_opt->defined(),
        "fc1_go_amax required when dfc1_row_out or dfc1_col_out is provided");
    check_fp32_scalar_device(*fc1_go_scale_opt, dev, "fc1_go_scale");
    check_amax_scalar_device(*fc1_go_amax_opt, dev, "fc1_go_amax");
    fc1_go_scale_ptr = fc1_go_scale_opt->data_ptr<float>();
    fc1_go_amax_ptr = reinterpret_cast<int32_t*>(fc1_go_amax_opt->data_ptr());
    if (compute_dfc1_row) {
      check_fp8_2d_output(*dfc1_row_out_opt, M, N, dev, "dfc1_row_out");
      dfc1_row_ptr = reinterpret_cast<uint8_t*>(dfc1_row_out_opt->data_ptr());
    }
    if (compute_dfc1_col) {
      check_fp8_2d_output(*dfc1_col_out_opt, N, M, dev, "dfc1_col_out");
      dfc1_col_ptr = reinterpret_cast<uint8_t*>(dfc1_col_out_opt->data_ptr());
    }
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
  const cudaError_t err = fp8_sm120_gemm::launch_fp8_gemm_fc2_dgrad_dsilu_quant_sm120(
      reinterpret_cast<const uint8_t*>(a.data_ptr()),
      reinterpret_cast<const uint8_t*>(b.data_ptr()),
      scale_a_inv.data_ptr<float>(),
      scale_b_inv.data_ptr<float>(),
      reinterpret_cast<const uint8_t*>(fc1_e4m3_in.data_ptr()),
      fc1_scale_in.data_ptr<float>(),
      fc2_in_scale_ptr,
      fc1_go_scale_ptr,
      fc1_go_amax_ptr,
      act_col_ptr,
      dfc1_row_ptr,
      dfc1_col_ptr,
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      static_cast<int>(mode),
      static_cast<int>(tile_id),
      a_e5m2,
      compute_act_col,
      compute_dfc1_row,
      compute_dfc1_col,
      dfc1_is_e5m2,
      stream);
  TORCH_CHECK(
      err == cudaSuccess,
      "fp8_gemm_fc2_dgrad_dsilu_quant_sm120 launch failed: ",
      cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "fp8_gemm_tn_sm120",
      &fp8_gemm_tn_sm120_cuda,
      "SM120a FP8 {E4M3|E5M2} TN GEMM with TMA + FP16-acc + interleaved FP32 promotion + Split-K",
      py::arg("a"),
      py::arg("b"),
      py::arg("scale_ab"),
      py::arg("out"),
      py::arg("mode"),
      py::arg("tile_id"),
      py::arg("out_bf16"),
      py::arg("accumulate"),
      py::arg("split_k") = 1,
      py::arg("a_e5m2") = false,
      py::arg("b_e5m2") = false);
  m.def(
      "fp8_gemm_tn_sm120_devscale",
      &fp8_gemm_tn_sm120_devscale_cuda,
      "SM120a FP8 {E4M3|E5M2} TN GEMM with zero-sync 1-element FP32 device scale_inv pointers + Split-K",
      py::arg("a"),
      py::arg("b"),
      py::arg("scale_a_inv"),
      py::arg("scale_b_inv"),
      py::arg("out"),
      py::arg("mode"),
      py::arg("tile_id"),
      py::arg("out_bf16"),
      py::arg("accumulate"),
      py::arg("split_k") = 1,
      py::arg("a_e5m2") = false,
      py::arg("b_e5m2") = false);
  m.def(
      "fp8_gemm_fc1_silu_quant_sm120",
      &fp8_gemm_fc1_silu_quant_sm120_cuda,
      "SM120a FP8 FC1 GEMM + fused block-128 E4M3 compression + SiLU + amax + E4M3 quantization",
      py::arg("a"),
      py::arg("b"),
      py::arg("scale_a_inv"),
      py::arg("scale_b_inv"),
      py::arg("fc2_in_scale"),
      py::arg("fc2_in_amax"),
      py::arg("act_e4m3_out"),
      py::arg("fc1_e4m3_out"),
      py::arg("fc1_scale_out"),
      py::arg("mode"),
      py::arg("tile_id"),
      py::arg("save_fc1_comp"));
  m.def(
      "fp8_gemm_fc2_dgrad_dsilu_quant_sm120",
      &fp8_gemm_fc2_dgrad_dsilu_quant_sm120_cuda,
      "SM120a FP8 FC2 dgrad GEMM + fused block-128 fc1 dequant + dSiLU + act_col + dfc1 row/col + amax",
      py::arg("a"),
      py::arg("b"),
      py::arg("scale_a_inv"),
      py::arg("scale_b_inv"),
      py::arg("fc1_e4m3_in"),
      py::arg("fc1_scale_in"),
      py::arg("fc2_in_scale"),
      py::arg("fc1_go_scale"),
      py::arg("fc1_go_amax"),
      py::arg("act_col_out"),
      py::arg("dfc1_row_out"),
      py::arg("dfc1_col_out"),
      py::arg("mode"),
      py::arg("tile_id"),
      py::arg("a_e5m2") = false,
      py::arg("dfc1_is_e5m2") = false);
}
