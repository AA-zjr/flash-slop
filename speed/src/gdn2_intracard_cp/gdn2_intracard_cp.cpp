#include "gdn2_intracard_cp.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <vector>

namespace {

void check_cuda_contiguous(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_same_device(const torch::Tensor& t, const torch::Device& dev, const char* name) {
  TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device");
}

void check_bf16_4d(const torch::Tensor& t, const char* name) {
  check_cuda_contiguous(t, name);
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must be bfloat16");
  TORCH_CHECK(t.dim() == 4, name, " must be 4D");
}

void check_fp32_4d(const torch::Tensor& t, const char* name) {
  check_cuda_contiguous(t, name);
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.dim() == 4, name, " must be 4D");
}

void check_fp32_5d(const torch::Tensor& t, const char* name) {
  check_cuda_contiguous(t, name);
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.dim() == 5, name, " must be 5D");
}

}  // namespace

std::vector<torch::Tensor> gdn2_cp_plan_cuda(
    const torch::Tensor& gk,
    int64_t T,
    int64_t P,
    double tau_log2,
    bool gk_is_last_only,
    bool compute_fwd,
    bool compute_bwd) {
  check_fp32_4d(gk, "gk");
  const int64_t B = gk.size(0);
  const int64_t HV = gk.size(2);
  const int64_t K = gk.size(3);
  const int64_t NT = (T + gdn2_cp::kChunkSize - 1) / gdn2_cp::kChunkSize;

  TORCH_CHECK(B > 0 && T > 0 && HV > 0, "B, T, HV must be > 0");
  TORCH_CHECK(K > 0 && K <= gdn2_cp::kMaxK, "K must be in (0, 64], got ", K);
  TORCH_CHECK(P >= 2 && P <= NT, "P must be in [2, NT], got P=", P, " NT=", NT);
  if (gk_is_last_only) {
    TORCH_CHECK(gk.size(1) == NT, "gk_last must have dim 1 == NT");
  } else {
    TORCH_CHECK(gk.size(1) == T, "gk must have dim 1 == T");
  }

  const c10::cuda::CUDAGuard device_guard(gk.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(gk.get_device()).stream();

  auto i16_opts = gk.options().dtype(torch::kInt16);
  auto u8_opts = gk.options().dtype(torch::kUInt8);
  auto fwd_win = compute_fwd ? torch::empty({B * HV, P}, i16_opts) : torch::zeros({B * HV, P}, i16_opts);
  auto bwd_win = compute_bwd ? torch::empty({B * HV, P}, i16_opts) : torch::zeros({B * HV, P}, i16_opts);
  auto weak_fwd = torch::zeros({B * HV}, u8_opts);
  auto weak_bwd = torch::zeros({B * HV}, u8_opts);

  gdn2_cp::launch_cp_plan(
      gk.data_ptr<float>(),
      fwd_win.data_ptr<int16_t>(),
      bwd_win.data_ptr<int16_t>(),
      weak_fwd.data_ptr<uint8_t>(),
      weak_bwd.data_ptr<uint8_t>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(P),
      static_cast<float>(tau_log2),
      gk_is_last_only,
      compute_fwd,
      compute_bwd,
      stream);

  return {fwd_win, bwd_win, weak_fwd, weak_bwd};
}

std::vector<torch::Tensor> gdn2_cp_prepare_fwd_cuda(
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& u,
    const torch::Tensor& gk,
    const c10::optional<torch::Tensor>& initial_state,
    int64_t P,
    double tau_log2,
    bool gk_is_last_only,
    bool skip_strong_in_prepare,
    bool compute_bwd_cache,
    bool use_v2) {
  check_bf16_4d(k, "k");
  check_bf16_4d(w, "w");
  check_bf16_4d(u, "u");
  check_fp32_4d(gk, "gk");
  const auto dev = k.device();
  check_same_device(w, dev, "w");
  check_same_device(u, dev, "u");
  check_same_device(gk, dev, "gk");

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t H = k.size(2);
  const int64_t K = k.size(3);
  const int64_t HV = u.size(2);
  const int64_t V = u.size(3);
  const int64_t NT = (T + gdn2_cp::kChunkSize - 1) / gdn2_cp::kChunkSize;

  TORCH_CHECK(B > 0 && T > 0 && H > 0 && HV > 0, "B, T, H, HV must be > 0");
  TORCH_CHECK(K > 0 && K <= gdn2_cp::kMaxK && (K % 8 == 0), "K must be in (0, 64] and %8==0");
  TORCH_CHECK(V > 0 && (V % 8 == 0), "V must be >0 and %8==0");
  TORCH_CHECK(HV >= H && (HV % H == 0), "HV must be a multiple of H");
  TORCH_CHECK(w.sizes() == torch::IntArrayRef({B, T, HV, K}), "w shape mismatch");
  TORCH_CHECK(u.sizes() == torch::IntArrayRef({B, T, HV, V}), "u shape mismatch");
  TORCH_CHECK(P >= 2 && P <= NT, "P must be in [2, NT]");
  if (gk_is_last_only) {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, NT, HV, K}), "gk_last shape mismatch");
  } else {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, T, HV, K}), "gk shape mismatch");
  }

  const float* h0_ptr = nullptr;
  torch::Tensor h0_f32;
  if (initial_state.has_value() && initial_state->defined()) {
    check_same_device(*initial_state, dev, "initial_state");
    h0_f32 = initial_state->scalar_type() == torch::kFloat32
                 ? initial_state->contiguous()
                 : initial_state->to(torch::kFloat32).contiguous();
    check_fp32_4d(h0_f32, "initial_state");
    TORCH_CHECK(h0_f32.sizes() == torch::IntArrayRef({B, HV, K, V}), "initial_state shape mismatch");
    h0_ptr = h0_f32.data_ptr<float>();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(k.get_device()).stream();

  auto f32_opts = k.options().dtype(torch::kFloat32);
  auto i16_opts = k.options().dtype(torch::kInt16);
  auto u8_opts = k.options().dtype(torch::kUInt8);

  auto fwd_win = torch::empty({B * HV, P}, i16_opts);
  auto weak_fwd = torch::empty({B * HV}, u8_opts);
  auto s_tilde = torch::empty({B, P, HV, K, V}, f32_opts);
  auto h_init = torch::zeros({B, P, HV, K, V}, f32_opts);
  auto m_fwd = torch::zeros({B, P, HV, K, K}, f32_opts);

  torch::Tensor bwd_win = compute_bwd_cache ? torch::empty({B * HV, P}, i16_opts)
                                            : torch::empty({0}, i16_opts);
  torch::Tensor weak_bwd = compute_bwd_cache ? torch::empty({B * HV}, u8_opts)
                                             : torch::empty({0}, u8_opts);

  int16_t* bwd_win_ptr = compute_bwd_cache ? bwd_win.data_ptr<int16_t>() : nullptr;
  uint8_t* weak_bwd_ptr = compute_bwd_cache ? weak_bwd.data_ptr<uint8_t>() : nullptr;

  gdn2_cp::launch_cp_plan(
      gk.data_ptr<float>(),
      fwd_win.data_ptr<int16_t>(),
      bwd_win_ptr,
      weak_fwd.data_ptr<uint8_t>(),
      weak_bwd_ptr,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(P),
      static_cast<float>(tau_log2),
      gk_is_last_only,
      /*compute_fwd=*/true,
      /*compute_bwd=*/compute_bwd_cache,
      stream);

  gdn2_cp::launch_cp_prepare_fwd(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(u.data_ptr<at::BFloat16>()),
      gk.data_ptr<float>(),
      fwd_win.data_ptr<int16_t>(),
      bwd_win_ptr,
      weak_fwd.data_ptr<uint8_t>(),
      s_tilde.data_ptr<float>(),
      h_init.data_ptr<float>(),
      m_fwd.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(H),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<int>(P),
      gk_is_last_only,
      skip_strong_in_prepare,
      stream,
      use_v2);

  gdn2_cp::launch_cp_merge_fwd(
      s_tilde.data_ptr<float>(),
      m_fwd.data_ptr<float>(),
      h0_ptr,
      fwd_win.data_ptr<int16_t>(),
      weak_fwd.data_ptr<uint8_t>(),
      h_init.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<int>(P),
      /*transpose_m=*/false,
      /*tile_v_override=*/0,
      stream);

  if (compute_bwd_cache) {
    return {h_init, fwd_win, weak_fwd, m_fwd, bwd_win, weak_bwd};
  }
  // Drop temporary m_fwd immediately when backward cache is disabled to avoid VRAM retention.
  return {h_init, fwd_win, weak_fwd, torch::empty({0}, f32_opts), bwd_win, weak_bwd};
}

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
    bool skip_strong_in_prepare,
    const c10::optional<torch::Tensor>& cached_m_fwd,
    const c10::optional<torch::Tensor>& cached_bwd_win,
    const c10::optional<torch::Tensor>& cached_weak_bwd,
    bool use_v2) {
  check_bf16_4d(q, "q");
  check_bf16_4d(k, "k");
  check_bf16_4d(w, "w");
  check_bf16_4d(do_tensor, "do");
  check_fp32_4d(gk, "gk");
  const auto dev = q.device();
  check_same_device(k, dev, "k");
  check_same_device(w, dev, "w");
  check_same_device(do_tensor, dev, "do");
  check_same_device(gk, dev, "gk");

  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t K = q.size(3);
  const int64_t HV = do_tensor.size(2);
  const int64_t V = do_tensor.size(3);
  const int64_t NT = (T + gdn2_cp::kChunkSize - 1) / gdn2_cp::kChunkSize;

  TORCH_CHECK(B > 0 && T > 0 && H > 0 && HV > 0, "B, T, H, HV must be > 0");
  TORCH_CHECK(K > 0 && K <= gdn2_cp::kMaxK && (K % 8 == 0), "K must be in (0, 64] and %8==0");
  TORCH_CHECK(V > 0 && (V % 8 == 0), "V must be >0 and %8==0");
  TORCH_CHECK(HV >= H && (HV % H == 0), "HV must be a multiple of H");
  TORCH_CHECK(k.sizes() == torch::IntArrayRef({B, T, H, K}), "k shape mismatch");
  TORCH_CHECK(w.sizes() == torch::IntArrayRef({B, T, HV, K}), "w shape mismatch");
  TORCH_CHECK(P >= 2 && P <= NT, "P must be in [2, NT]");
  if (gk_is_last_only) {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, NT, HV, K}), "gk_last shape mismatch");
  } else {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, T, HV, K}), "gk shape mismatch");
  }

  const bool has_dv = dv_tensor.has_value() && dv_tensor->defined();
  const bool has_a = a_tensor.has_value() && a_tensor->defined();
  TORCH_CHECK(has_dv ^ has_a, "Exactly one of dv or A must be provided");

  const __nv_bfloat16* dv_ptr = nullptr;
  const __nv_bfloat16* a_ptr = nullptr;
  if (has_dv) {
    check_bf16_4d(*dv_tensor, "dv");
    check_same_device(*dv_tensor, dev, "dv");
    TORCH_CHECK(dv_tensor->sizes() == torch::IntArrayRef({B, T, HV, V}), "dv shape mismatch");
    dv_ptr = reinterpret_cast<const __nv_bfloat16*>(dv_tensor->data_ptr<at::BFloat16>());
  } else {
    check_bf16_4d(*a_tensor, "A");
    check_same_device(*a_tensor, dev, "A");
    TORCH_CHECK(
        a_tensor->sizes() == torch::IntArrayRef({B, T, HV, gdn2_cp::kChunkSize}),
        "A shape mismatch");
    a_ptr = reinterpret_cast<const __nv_bfloat16*>(a_tensor->data_ptr<at::BFloat16>());
  }

  const float* dht_ptr = nullptr;
  torch::Tensor dht_f32;
  if (dht.has_value() && dht->defined()) {
    check_same_device(*dht, dev, "dht");
    dht_f32 = dht->scalar_type() == torch::kFloat32
                  ? dht->contiguous()
                  : dht->to(torch::kFloat32).contiguous();
    check_fp32_4d(dht_f32, "dht");
    TORCH_CHECK(dht_f32.sizes() == torch::IntArrayRef({B, HV, K, V}), "dht shape mismatch");
    dht_ptr = dht_f32.data_ptr<float>();
  }

  // Fail-closed validation of cached forward plan + M_fwd^T reuse tensors.
  const bool has_cached_m = cached_m_fwd.has_value() && cached_m_fwd->defined();
  const bool has_cached_win = cached_bwd_win.has_value() && cached_bwd_win->defined();
  const bool has_cached_weak = cached_weak_bwd.has_value() && cached_weak_bwd->defined();
  const int n_cached = static_cast<int>(has_cached_m) + static_cast<int>(has_cached_win) +
                       static_cast<int>(has_cached_weak);
  TORCH_CHECK(
      n_cached == 0 || n_cached == 3,
      "cached_m_fwd, cached_bwd_win, and cached_weak_bwd must either all be provided or all omitted");
  const bool use_cache = (n_cached == 3);

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();

  auto f32_opts = q.options().dtype(torch::kFloat32);
  auto i16_opts = q.options().dtype(torch::kInt16);
  auto u8_opts = q.options().dtype(torch::kUInt8);

  auto ds_tilde = torch::empty({B, P, HV, K, V}, f32_opts);
  auto dh_init = torch::zeros({B, P, HV, K, V}, f32_opts);

  if (use_cache) {
    check_fp32_5d(*cached_m_fwd, "cached_m_fwd");
    check_same_device(*cached_m_fwd, dev, "cached_m_fwd");
    TORCH_CHECK(
        cached_m_fwd->sizes() == torch::IntArrayRef({B, P, HV, K, K}),
        "cached_m_fwd shape mismatch");

    check_cuda_contiguous(*cached_bwd_win, "cached_bwd_win");
    check_same_device(*cached_bwd_win, dev, "cached_bwd_win");
    TORCH_CHECK(cached_bwd_win->scalar_type() == torch::kInt16, "cached_bwd_win must be int16");
    TORCH_CHECK(
        cached_bwd_win->sizes() == torch::IntArrayRef({B * HV, P}),
        "cached_bwd_win shape mismatch");

    check_cuda_contiguous(*cached_weak_bwd, "cached_weak_bwd");
    check_same_device(*cached_weak_bwd, dev, "cached_weak_bwd");
    TORCH_CHECK(cached_weak_bwd->scalar_type() == torch::kUInt8, "cached_weak_bwd must be uint8");
    TORCH_CHECK(
        cached_weak_bwd->sizes() == torch::IntArrayRef({B * HV}),
        "cached_weak_bwd shape mismatch");

    // Fast cached path: skip Stage 0 plan AND skip Stage 1C prepare_m completely!
    gdn2_cp::launch_cp_prepare_bwd(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(do_tensor.data_ptr<at::BFloat16>()),
        dv_ptr,
        a_ptr,
        gk.data_ptr<float>(),
        cached_bwd_win->data_ptr<int16_t>(),
        cached_weak_bwd->data_ptr<uint8_t>(),
        ds_tilde.data_ptr<float>(),
        dh_init.data_ptr<float>(),
        /*m_bwd=*/nullptr,
        static_cast<float>(scale),
        static_cast<int>(B),
        static_cast<int>(T),
        static_cast<int>(NT),
        static_cast<int>(H),
        static_cast<int>(HV),
        static_cast<int>(K),
        static_cast<int>(V),
        static_cast<int>(P),
        gk_is_last_only,
        skip_strong_in_prepare,
        /*compute_m=*/false,
        stream,
        use_v2);

    // Exact algebraic identity: M_bwd[p] == M_fwd[p]^T, transposed on-the-fly in SMEM!
    gdn2_cp::launch_cp_merge_bwd(
        ds_tilde.data_ptr<float>(),
        cached_m_fwd->data_ptr<float>(),
        dht_ptr,
        cached_bwd_win->data_ptr<int16_t>(),
        cached_weak_bwd->data_ptr<uint8_t>(),
        dh_init.data_ptr<float>(),
        static_cast<int>(B),
        static_cast<int>(HV),
        static_cast<int>(K),
        static_cast<int>(V),
        static_cast<int>(P),
        /*transpose_m=*/true,
        /*tile_v_override=*/0,
        stream);

    return {dh_init, *cached_bwd_win, *cached_weak_bwd};
  }

  // Standalone uncached path: full Stage 0 plan + Stage 1B dS + Stage 1C M_bwd + Stage 2 merge.
  auto bwd_win = torch::empty({B * HV, P}, i16_opts);
  auto weak_bwd = torch::empty({B * HV}, u8_opts);
  auto m_bwd = torch::zeros({B, P, HV, K, K}, f32_opts);

  gdn2_cp::launch_cp_plan(
      gk.data_ptr<float>(),
      nullptr,
      bwd_win.data_ptr<int16_t>(),
      nullptr,
      weak_bwd.data_ptr<uint8_t>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(P),
      static_cast<float>(tau_log2),
      gk_is_last_only,
      /*compute_fwd=*/false,
      /*compute_bwd=*/true,
      stream);

  gdn2_cp::launch_cp_prepare_bwd(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(do_tensor.data_ptr<at::BFloat16>()),
      dv_ptr,
      a_ptr,
      gk.data_ptr<float>(),
      bwd_win.data_ptr<int16_t>(),
      weak_bwd.data_ptr<uint8_t>(),
      ds_tilde.data_ptr<float>(),
      dh_init.data_ptr<float>(),
      m_bwd.data_ptr<float>(),
      static_cast<float>(scale),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(H),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<int>(P),
      gk_is_last_only,
      skip_strong_in_prepare,
      /*compute_m=*/true,
      stream,
      use_v2);

  gdn2_cp::launch_cp_merge_bwd(
      ds_tilde.data_ptr<float>(),
      m_bwd.data_ptr<float>(),
      dht_ptr,
      bwd_win.data_ptr<int16_t>(),
      weak_bwd.data_ptr<uint8_t>(),
      dh_init.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<int>(P),
      /*transpose_m=*/false,
      /*tile_v_override=*/0,
      stream);

  return {dh_init, bwd_win, weak_bwd};
}

torch::Tensor gdn2_cp_prepare_m_only_cuda(
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& gk,
    const c10::optional<torch::Tensor>& win_len,
    int64_t P,
    bool gk_is_last_only,
    bool is_bwd) {
  check_bf16_4d(k, "k");
  check_bf16_4d(w, "w");
  check_fp32_4d(gk, "gk");
  const auto dev = k.device();
  check_same_device(w, dev, "w");
  check_same_device(gk, dev, "gk");

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t H = k.size(2);
  const int64_t K = k.size(3);
  const int64_t HV = w.size(2);
  const int64_t NT = (T + gdn2_cp::kChunkSize - 1) / gdn2_cp::kChunkSize;

  TORCH_CHECK(B > 0 && T > 0 && H > 0 && HV > 0, "B, T, H, HV must be > 0");
  TORCH_CHECK(K > 0 && K <= gdn2_cp::kMaxK && (K % 8 == 0), "K must be in (0, 64] and %8==0");
  TORCH_CHECK(HV >= H && (HV % H == 0), "HV must be a multiple of H");
  TORCH_CHECK(w.sizes() == torch::IntArrayRef({B, T, HV, K}), "w shape mismatch");
  TORCH_CHECK(P >= 1 && P <= NT, "P must be in [1, NT]");
  if (gk_is_last_only) {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, NT, HV, K}), "gk_last shape mismatch");
  } else {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, T, HV, K}), "gk shape mismatch");
  }

  const int16_t* win_ptr = nullptr;
  if (win_len.has_value() && win_len->defined()) {
    TORCH_CHECK(P >= 2, "P must be >= 2 when win_len is provided");
    check_cuda_contiguous(*win_len, "win_len");
    check_same_device(*win_len, dev, "win_len");
    TORCH_CHECK(win_len->scalar_type() == torch::kInt16, "win_len must be int16");
    TORCH_CHECK(win_len->sizes() == torch::IntArrayRef({B * HV, P}), "win_len shape mismatch");
    win_ptr = win_len->data_ptr<int16_t>();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(k.get_device()).stream();

  auto m_out = torch::zeros({B, P, HV, K, K}, k.options().dtype(torch::kFloat32));
  gdn2_cp::launch_cp_prepare_m_only(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      gk.data_ptr<float>(),
      win_ptr,
      m_out.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(H),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(P),
      gk_is_last_only,
      is_bwd,
      stream);

  return m_out;
}

torch::Tensor gdn2_cp_merge_only_cuda(
    const torch::Tensor& s_tilde,
    const torch::Tensor& m_mat,
    const c10::optional<torch::Tensor>& edge_state,
    const torch::Tensor& win_len,
    const torch::Tensor& head_has_weak,
    bool is_bwd,
    bool transpose_m,
    int64_t tile_v,
    const c10::optional<torch::Tensor>& state_init_in) {
  check_fp32_5d(s_tilde, "s_tilde");
  check_fp32_5d(m_mat, "m_mat");
  check_cuda_contiguous(win_len, "win_len");
  check_cuda_contiguous(head_has_weak, "head_has_weak");
  const auto dev = s_tilde.device();
  check_same_device(m_mat, dev, "m_mat");
  check_same_device(win_len, dev, "win_len");
  check_same_device(head_has_weak, dev, "head_has_weak");

  const int64_t B = s_tilde.size(0);
  const int64_t P = s_tilde.size(1);
  const int64_t HV = s_tilde.size(2);
  const int64_t K = s_tilde.size(3);
  const int64_t V = s_tilde.size(4);

  TORCH_CHECK(B > 0 && HV > 0, "B and HV must be > 0");
  TORCH_CHECK(P >= 2, "P must be >= 2");
  TORCH_CHECK(K > 0 && K <= gdn2_cp::kMaxK && (K % 8 == 0), "K must be in (0, 64] and %8==0");
  TORCH_CHECK(V > 0 && (V % 8 == 0), "V must be >0 and %8==0");
  TORCH_CHECK(m_mat.sizes() == torch::IntArrayRef({B, P, HV, K, K}), "m_mat shape mismatch");
  TORCH_CHECK(win_len.scalar_type() == torch::kInt16, "win_len must be int16");
  TORCH_CHECK(win_len.sizes() == torch::IntArrayRef({B * HV, P}), "win_len shape mismatch");
  TORCH_CHECK(head_has_weak.scalar_type() == torch::kUInt8, "head_has_weak must be uint8");
  TORCH_CHECK(head_has_weak.sizes() == torch::IntArrayRef({B * HV}), "head_has_weak shape mismatch");
  TORCH_CHECK(
      tile_v == 0 || tile_v == gdn2_cp::kTileVSmall || tile_v == gdn2_cp::kTileV,
      "tile_v must be 0 (auto), 16, or 32, got ",
      tile_v);

  const float* edge_ptr = nullptr;
  torch::Tensor edge_f32;
  if (edge_state.has_value() && edge_state->defined()) {
    check_same_device(*edge_state, dev, "edge_state");
    edge_f32 = edge_state->scalar_type() == torch::kFloat32
                   ? edge_state->contiguous()
                   : edge_state->to(torch::kFloat32).contiguous();
    check_fp32_4d(edge_f32, "edge_state");
    TORCH_CHECK(edge_f32.sizes() == torch::IntArrayRef({B, HV, K, V}), "edge_state shape mismatch");
    edge_ptr = edge_f32.data_ptr<float>();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(s_tilde.get_device()).stream();

  torch::Tensor state_init;
  if (state_init_in.has_value() && state_init_in->defined()) {
    check_fp32_5d(*state_init_in, "state_init_in");
    check_same_device(*state_init_in, dev, "state_init_in");
    TORCH_CHECK(
        state_init_in->sizes() == torch::IntArrayRef({B, P, HV, K, V}),
        "state_init_in shape mismatch");
    state_init = state_init_in->clone();
  } else {
    state_init = torch::zeros_like(s_tilde);
  }

  if (is_bwd) {
    gdn2_cp::launch_cp_merge_bwd(
        s_tilde.data_ptr<float>(),
        m_mat.data_ptr<float>(),
        edge_ptr,
        win_len.data_ptr<int16_t>(),
        head_has_weak.data_ptr<uint8_t>(),
        state_init.data_ptr<float>(),
        static_cast<int>(B),
        static_cast<int>(HV),
        static_cast<int>(K),
        static_cast<int>(V),
        static_cast<int>(P),
        transpose_m,
        static_cast<int>(tile_v),
        stream);
  } else {
    gdn2_cp::launch_cp_merge_fwd(
        s_tilde.data_ptr<float>(),
        m_mat.data_ptr<float>(),
        edge_ptr,
        win_len.data_ptr<int16_t>(),
        head_has_weak.data_ptr<uint8_t>(),
        state_init.data_ptr<float>(),
        static_cast<int>(B),
        static_cast<int>(HV),
        static_cast<int>(K),
        static_cast<int>(V),
        static_cast<int>(P),
        transpose_m,
        static_cast<int>(tile_v),
        stream);
  }

  return state_init;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan", &gdn2_cp_plan_cuda, "GDN-2 Intra-Card CP Stage 0 decay-window planner (CUDA)");
  m.def(
      "prepare_fwd",
      &gdn2_cp_prepare_fwd_cuda,
      "GDN-2 Intra-Card CP forward boundary state preparation (CUDA)",
      py::arg("k"),
      py::arg("w"),
      py::arg("u"),
      py::arg("gk"),
      py::arg("initial_state"),
      py::arg("P"),
      py::arg("tau_log2"),
      py::arg("gk_is_last_only"),
      py::arg("skip_strong_in_prepare") = false,
      py::arg("compute_bwd_cache") = false,
      py::arg("use_v2") = true);
  m.def(
      "prepare_bwd",
      &gdn2_cp_prepare_bwd_cuda,
      "GDN-2 Intra-Card CP backward boundary gradient preparation (CUDA)",
      py::arg("q"),
      py::arg("k"),
      py::arg("w"),
      py::arg("do_tensor"),
      py::arg("dv_tensor"),
      py::arg("a_tensor"),
      py::arg("gk"),
      py::arg("dht"),
      py::arg("scale"),
      py::arg("P"),
      py::arg("tau_log2"),
      py::arg("gk_is_last_only"),
      py::arg("skip_strong_in_prepare") = false,
      py::arg("cached_m_fwd") = c10::nullopt,
      py::arg("cached_bwd_win") = c10::nullopt,
      py::arg("cached_weak_bwd") = c10::nullopt,
      py::arg("use_v2") = true);
  m.def(
      "prepare_m_only",
      &gdn2_cp_prepare_m_only_cuda,
      "Debug/test helper: compute cumulative transition matrix M_fwd or M_bwd [B, P, HV, K, K]",
      py::arg("k"),
      py::arg("w"),
      py::arg("gk"),
      py::arg("win_len"),
      py::arg("P"),
      py::arg("gk_is_last_only"),
      py::arg("is_bwd"));
  m.def(
      "merge_only",
      &gdn2_cp_merge_only_cuda,
      "Debug/test helper: Stage 2 boundary merge with explicit transpose_m and tile_v (0=auto, 16, 32)",
      py::arg("s_tilde"),
      py::arg("m_mat"),
      py::arg("edge_state"),
      py::arg("win_len"),
      py::arg("head_has_weak"),
      py::arg("is_bwd"),
      py::arg("transpose_m") = false,
      py::arg("tile_v") = 0,
      py::arg("state_init_in") = c10::nullopt);
}
