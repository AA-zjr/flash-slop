#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <tuple>

#include "mla_landmark_sm120.h"

namespace {

void check_bf16_cuda_contig(const torch::Tensor& t, const char* name, int ndim) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == ndim, name, " must have ndim=", ndim, ", got ", t.dim());
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must be bfloat16");
}

void check_u8_cuda_contig_aligned(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(
      t.scalar_type() == torch::kUInt8 || t.scalar_type() == torch::kFloat8_e4m3fn,
      name,
      " must be uint8 or float8_e4m3fn");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
      name,
      " must be 16-byte aligned");
}

void check_f32_cuda_contig(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
pack_qkv_fp8_binding(
    const torch::Tensor& q_bshd,
    const torch::Tensor& kv_bshd,
    const torch::Tensor& qkv_latent,
    int64_t R,
    int64_t L_phys,
    double max_val) {
  check_bf16_cuda_contig(q_bshd, "q_bshd", 4);
  check_bf16_cuda_contig(kv_bshd, "kv_bshd", 4);
  check_bf16_cuda_contig(qkv_latent, "qkv_latent", 2);

  const int64_t B = q_bshd.size(0);
  const int64_t T = q_bshd.size(1);
  const int64_t H = q_bshd.size(2);
  TORCH_CHECK(q_bshd.size(3) == 64, "q_bshd head dim must be 64");
  TORCH_CHECK(
      kv_bshd.sizes() == torch::IntArrayRef({B, T, H, 112}),
      "kv_bshd shape mismatch");
  TORCH_CHECK(
      qkv_latent.size(0) == B * T && qkv_latent.size(1) == L_phys,
      "qkv_latent shape mismatch");
  TORCH_CHECK(T > 0 && (T % 64) == 0, "T must be a positive multiple of 64");
  TORCH_CHECK(2 * R + 16 <= L_phys, "qkv_latent L_phys too small for R=", R);

  const c10::cuda::CUDAGuard guard(q_bshd.device());
  const auto u8_opts = torch::TensorOptions().device(q_bshd.device()).dtype(torch::kUInt8);
  const auto f32_opts = torch::TensorOptions().device(q_bshd.device()).dtype(torch::kFloat32);
  const int64_t NT = T / 64;

  auto q_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto k_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto vt_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto scale_q = torch::empty({B * H, T}, f32_opts);
  auto scale_k = torch::empty({B * H, NT, 2}, f32_opts);
  auto scale_v = torch::empty({B * H, NT}, f32_opts);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bshd.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_pack_qkv_fp8(
      reinterpret_cast<const __nv_bfloat16*>(q_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(qkv_latent.data_ptr()),
      q_fp8.data_ptr<uint8_t>(),
      k_fp8.data_ptr<uint8_t>(),
      vt_fp8.data_ptr<uint8_t>(),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(H),
      static_cast<int>(R),
      static_cast<int>(L_phys),
      static_cast<float>(max_val),
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_pack_qkv_fp8 failed: ", cudaGetErrorString(err));
  return std::make_tuple(q_fp8, k_fp8, vt_fp8, scale_q, scale_k, scale_v);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
pack_prefix_fp8_binding(
    const torch::Tensor& prefix_k,
    const torch::Tensor& prefix_v,
    const c10::optional<torch::Tensor>& active_mask_opt,
    double max_val) {
  check_bf16_cuda_contig(prefix_k, "prefix_k", 4);
  check_bf16_cuda_contig(prefix_v, "prefix_v", 4);
  const int64_t B = prefix_k.size(0);
  const int64_t H = prefix_k.size(1);
  const int64_t NP = prefix_k.size(2);
  TORCH_CHECK(prefix_k.size(3) == 64, "prefix_k head dim must be 64");
  TORCH_CHECK(prefix_v.sizes() == prefix_k.sizes(), "prefix_v shape mismatch");
  TORCH_CHECK(NP > 0 && (NP % 64) == 0, "NP must be a positive multiple of 64");
  const int64_t NR = NP / 64;

  const uint8_t* mask_ptr = nullptr;
  if (active_mask_opt.has_value() && active_mask_opt->defined()) {
    const torch::Tensor& m = *active_mask_opt;
    TORCH_CHECK(m.is_cuda() && m.is_contiguous(), "active_mask must be contiguous CUDA");
    TORCH_CHECK(m.scalar_type() == torch::kUInt8, "active_mask must be uint8");
    TORCH_CHECK(m.dim() == 2 && m.size(0) == B * H && m.size(1) == NR, "active_mask shape mismatch");
    mask_ptr = m.data_ptr<uint8_t>();
  }

  const c10::cuda::CUDAGuard guard(prefix_k.device());
  const auto u8_opts = torch::TensorOptions().device(prefix_k.device()).dtype(torch::kUInt8);
  const auto f32_opts = torch::TensorOptions().device(prefix_k.device()).dtype(torch::kFloat32);

  auto pk_fp8 = torch::empty({B, H, NP, 64}, u8_opts);
  auto pv_t_fp8 = torch::empty({B, H, NR, 64, 64}, u8_opts);
  auto scale_pk = torch::empty({B * H, NR, 2}, f32_opts);
  auto scale_pv = torch::empty({B * H, NR}, f32_opts);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(prefix_k.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_pack_prefix_fp8(
      reinterpret_cast<const __nv_bfloat16*>(prefix_k.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(prefix_v.data_ptr()),
      mask_ptr,
      pk_fp8.data_ptr<uint8_t>(),
      pv_t_fp8.data_ptr<uint8_t>(),
      scale_pk.data_ptr<float>(),
      scale_pv.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(H),
      static_cast<int>(NP),
      static_cast<float>(max_val),
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_pack_prefix_fp8 failed: ", cudaGetErrorString(err));
  return std::make_tuple(pk_fp8, pv_t_fp8, scale_pk, scale_pv);
}

std::tuple<torch::Tensor, torch::Tensor> landmark_fwd_fp8_sm120_binding(
    const torch::Tensor& q_bf16,
    const torch::Tensor& kv_bf16,
    const torch::Tensor& qkv_latent,
    const torch::Tensor& q_fp8,
    const torch::Tensor& k_fp8,
    const torch::Tensor& vt_fp8,
    const torch::Tensor& scale_q,
    const torch::Tensor& scale_k,
    const torch::Tensor& scale_v,
    const c10::optional<torch::Tensor>& pk_fp8_opt,
    const c10::optional<torch::Tensor>& pv_t_fp8_opt,
    const c10::optional<torch::Tensor>& scale_pk_opt,
    const c10::optional<torch::Tensor>& scale_pv_opt,
    const c10::optional<torch::Tensor>& routes_opt,
    int64_t R,
    int64_t L_phys,
    double scale,
    bool use_f32_mma) {
  check_bf16_cuda_contig(q_bf16, "q_bf16", 4);
  check_bf16_cuda_contig(kv_bf16, "kv_bf16", 4);
  check_bf16_cuda_contig(qkv_latent, "qkv_latent", 2);
  check_u8_cuda_contig_aligned(q_fp8, "q_fp8");
  check_u8_cuda_contig_aligned(k_fp8, "k_fp8");
  check_u8_cuda_contig_aligned(vt_fp8, "vt_fp8");
  check_f32_cuda_contig(scale_q, "scale_q");
  check_f32_cuda_contig(scale_k, "scale_k");
  check_f32_cuda_contig(scale_v, "scale_v");

  const int64_t B = q_bf16.size(0);
  const int64_t T = q_bf16.size(1);
  const int64_t H = q_bf16.size(2);
  const int64_t NT = T / 64;
  TORCH_CHECK(T > 0 && (T % 64) == 0 && q_bf16.size(3) == 64, "Invalid q_bf16 shape");
  TORCH_CHECK(q_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "q_fp8 shape mismatch");
  TORCH_CHECK(k_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "k_fp8 shape mismatch");
  TORCH_CHECK(vt_fp8.sizes() == torch::IntArrayRef({B, H, NT, 64, 64}), "vt_fp8 shape mismatch");
  TORCH_CHECK(scale_q.sizes() == torch::IntArrayRef({B * H, T}), "scale_q shape mismatch");
  TORCH_CHECK(scale_k.sizes() == torch::IntArrayRef({B * H, NT, 2}), "scale_k shape mismatch");
  TORCH_CHECK(scale_v.sizes() == torch::IntArrayRef({B * H, NT}), "scale_v shape mismatch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(scale_k.data_ptr()) & 7u) == 0u, "scale_k must be 8-byte aligned");

  const bool has_remote =
      routes_opt.has_value() && routes_opt->defined() &&
      pk_fp8_opt.has_value() && pk_fp8_opt->defined();
  const uint8_t* pk_ptr = nullptr;
  const uint8_t* pv_ptr = nullptr;
  const float* spk_ptr = nullptr;
  const float* spv_ptr = nullptr;
  const int32_t* routes_ptr = nullptr;
  int64_t NP = 0;
  int64_t top_m = 0;

  if (has_remote) {
    TORCH_CHECK(
        pv_t_fp8_opt.has_value() && pv_t_fp8_opt->defined() &&
        scale_pk_opt.has_value() && scale_pk_opt->defined() &&
        scale_pv_opt.has_value() && scale_pv_opt->defined(),
        "Remote mode requires pk_fp8, pv_t_fp8, scale_pk, scale_pv, and routes");
    const torch::Tensor& pk = *pk_fp8_opt;
    const torch::Tensor& pv = *pv_t_fp8_opt;
    const torch::Tensor& spk = *scale_pk_opt;
    const torch::Tensor& spv = *scale_pv_opt;
    const torch::Tensor& rt = *routes_opt;
    check_u8_cuda_contig_aligned(pk, "pk_fp8");
    check_u8_cuda_contig_aligned(pv, "pv_t_fp8");
    check_f32_cuda_contig(spk, "scale_pk");
    check_f32_cuda_contig(spv, "scale_pv");
    TORCH_CHECK(rt.is_cuda() && rt.is_contiguous() && rt.scalar_type() == torch::kInt32, "routes must be contiguous int32 CUDA");
    NP = pk.size(2);
    const int64_t NR = NP / 64;
    TORCH_CHECK(NP > 0 && (NP % 64) == 0, "NP must be a positive multiple of 64");
    TORCH_CHECK(pk.sizes() == torch::IntArrayRef({B, H, NP, 64}), "pk_fp8 shape mismatch");
    TORCH_CHECK(pv.sizes() == torch::IntArrayRef({B, H, NR, 64, 64}), "pv_t_fp8 shape mismatch");
    TORCH_CHECK(spk.sizes() == torch::IntArrayRef({B * H, NR, 2}), "scale_pk shape mismatch");
    TORCH_CHECK(spv.sizes() == torch::IntArrayRef({B * H, NR}), "scale_pv shape mismatch");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(spk.data_ptr()) & 7u) == 0u, "scale_pk must be 8-byte aligned");
    TORCH_CHECK(rt.dim() == 4 && rt.size(0) == B && rt.size(1) == H && rt.size(2) == NT, "routes shape mismatch");
    top_m = rt.size(3);
    TORCH_CHECK(top_m > 0, "top_m must be > 0");
    pk_ptr = reinterpret_cast<const uint8_t*>(pk.data_ptr());
    pv_ptr = reinterpret_cast<const uint8_t*>(pv.data_ptr());
    spk_ptr = spk.data_ptr<float>();
    spv_ptr = spv.data_ptr<float>();
    routes_ptr = rt.data_ptr<int32_t>();
  }

  const c10::cuda::CUDAGuard guard(q_bf16.device());
  auto out_bshd = torch::empty({B, T, H, 64}, q_bf16.options());
  auto lse_buf = torch::empty({B * H, T}, torch::TensorOptions().device(q_bf16.device()).dtype(torch::kFloat32));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bf16.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_landmark_fwd_fp8_sm120(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(qkv_latent.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(vt_fp8.data_ptr()),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      pk_ptr,
      pv_ptr,
      spk_ptr,
      spv_ptr,
      routes_ptr,
      reinterpret_cast<__nv_bfloat16*>(out_bshd.data_ptr()),
      lse_buf.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NP),
      static_cast<int>(H),
      static_cast<int>(R),
      static_cast<int>(L_phys),
      static_cast<int>(top_m),
      static_cast<float>(scale),
      has_remote,
      use_f32_mma,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_landmark_fwd_fp8_sm120 failed: ", cudaGetErrorString(err));
  return std::make_tuple(out_bshd, lse_buf);
}

std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, c10::optional<torch::Tensor>>
pack_bwd_qkv_do_fp8_binding(
    const torch::Tensor& q_bshd,
    const torch::Tensor& kv_bshd,
    const torch::Tensor& qkv_latent,
    const torch::Tensor& do_bhtd,
    const c10::optional<torch::Tensor>& out_bshd_opt,
    const c10::optional<torch::Tensor>& do_fp8_in_opt,
    const c10::optional<torch::Tensor>& scale_do_in_opt,
    const c10::optional<torch::Tensor>& delta_fp8_in_opt,
    int64_t R,
    int64_t L_phys,
    double max_val) {
  check_bf16_cuda_contig(q_bshd, "q_bshd", 4);
  check_bf16_cuda_contig(kv_bshd, "kv_bshd", 4);
  check_bf16_cuda_contig(qkv_latent, "qkv_latent", 2);
  check_bf16_cuda_contig(do_bhtd, "do_bhtd", 4);

  const int64_t B = q_bshd.size(0);
  const int64_t T = q_bshd.size(1);
  const int64_t H = q_bshd.size(2);
  const int64_t NT = T / 64;
  TORCH_CHECK(q_bshd.size(3) == 64 && T > 0 && (T % 64) == 0, "Invalid q_bshd shape");
  TORCH_CHECK(kv_bshd.sizes() == torch::IntArrayRef({B, T, H, 112}), "kv_bshd shape mismatch");
  TORCH_CHECK(qkv_latent.size(0) == B * T && qkv_latent.size(1) == L_phys, "qkv_latent shape mismatch");
  TORCH_CHECK(do_bhtd.sizes() == torch::IntArrayRef({B, H, T, 64}), "do_bhtd shape mismatch");
  TORCH_CHECK(2 * R + 16 <= L_phys, "qkv_latent L_phys too small");

  const c10::cuda::CUDAGuard guard(q_bshd.device());
  const auto u8_opts = torch::TensorOptions().device(q_bshd.device()).dtype(torch::kUInt8);
  const auto f32_opts = torch::TensorOptions().device(q_bshd.device()).dtype(torch::kFloat32);

  auto q_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto q_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto k_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto k_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto v_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto do_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto scale_q = torch::empty({B * H, T}, f32_opts);
  auto scale_k = torch::empty({B * H, NT, 2}, f32_opts);
  auto scale_v = torch::empty({B * H, NT}, f32_opts);

  const bool has_prefused_do =
      do_fp8_in_opt.has_value() && do_fp8_in_opt->defined() &&
      scale_do_in_opt.has_value() && scale_do_in_opt->defined();
  torch::Tensor do_fp8;
  torch::Tensor scale_do;
  const uint8_t* do_fp8_in_ptr = nullptr;
  c10::optional<torch::Tensor> delta_fp8_out = c10::nullopt;
  float* delta_fp8_ptr = nullptr;
  const __nv_bfloat16* out_bshd_ptr = nullptr;

  if (has_prefused_do) {
    do_fp8 = *do_fp8_in_opt;
    scale_do = *scale_do_in_opt;
    check_u8_cuda_contig_aligned(do_fp8, "do_fp8_in");
    check_f32_cuda_contig(scale_do, "scale_do_in");
    TORCH_CHECK(do_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "do_fp8_in shape mismatch");
    TORCH_CHECK(scale_do.sizes() == torch::IntArrayRef({B * H, T}), "scale_do_in shape mismatch");
    do_fp8_in_ptr = reinterpret_cast<const uint8_t*>(do_fp8.data_ptr());
    if (delta_fp8_in_opt.has_value() && delta_fp8_in_opt->defined()) {
      check_f32_cuda_contig(*delta_fp8_in_opt, "delta_fp8_in");
      TORCH_CHECK(delta_fp8_in_opt->sizes() == torch::IntArrayRef({B * H, T}), "delta_fp8_in shape mismatch");
      delta_fp8_out = *delta_fp8_in_opt;
    }
  } else {
    do_fp8 = torch::empty({B, H, T, 64}, u8_opts);
    scale_do = torch::empty({B * H, T}, f32_opts);
    if (out_bshd_opt.has_value() && out_bshd_opt->defined()) {
      check_bf16_cuda_contig(*out_bshd_opt, "out_bshd", 4);
      TORCH_CHECK(out_bshd_opt->sizes() == torch::IntArrayRef({B, T, H, 64}), "out_bshd shape mismatch");
      out_bshd_ptr = reinterpret_cast<const __nv_bfloat16*>(out_bshd_opt->data_ptr());
      auto df = torch::empty({B * H, T}, f32_opts);
      delta_fp8_ptr = df.data_ptr<float>();
      delta_fp8_out = df;
    }
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bshd.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_pack_bwd_qkv_do_fp8(
      reinterpret_cast<const __nv_bfloat16*>(q_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(qkv_latent.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(do_bhtd.data_ptr()),
      out_bshd_ptr,
      do_fp8_in_ptr,
      q_fp8.data_ptr<uint8_t>(),
      q_t_fp8.data_ptr<uint8_t>(),
      k_fp8.data_ptr<uint8_t>(),
      k_t_fp8.data_ptr<uint8_t>(),
      v_fp8.data_ptr<uint8_t>(),
      reinterpret_cast<uint8_t*>(do_fp8.data_ptr()),
      do_t_fp8.data_ptr<uint8_t>(),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      scale_do.data_ptr<float>(),
      delta_fp8_ptr,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(H),
      static_cast<int>(R),
      static_cast<int>(L_phys),
      static_cast<float>(max_val),
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_pack_bwd_qkv_do_fp8 failed: ", cudaGetErrorString(err));
  return std::make_tuple(
      q_fp8, q_t_fp8, k_fp8, k_t_fp8, v_fp8, do_fp8, do_t_fp8,
      scale_q, scale_k, scale_v, scale_do, delta_fp8_out);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
pack_prefix_bwd_fp8_binding(
    const torch::Tensor& prefix_k,
    const torch::Tensor& prefix_v,
    const c10::optional<torch::Tensor>& active_mask_opt,
    double max_val) {
  check_bf16_cuda_contig(prefix_k, "prefix_k", 4);
  check_bf16_cuda_contig(prefix_v, "prefix_v", 4);
  const int64_t B = prefix_k.size(0);
  const int64_t H = prefix_k.size(1);
  const int64_t NP = prefix_k.size(2);
  TORCH_CHECK(prefix_k.size(3) == 64 && NP > 0 && (NP % 64) == 0, "Invalid prefix_k shape");
  TORCH_CHECK(prefix_v.sizes() == prefix_k.sizes(), "prefix_v shape mismatch");
  const int64_t NR = NP / 64;

  const uint8_t* mask_ptr = nullptr;
  if (active_mask_opt.has_value() && active_mask_opt->defined()) {
    const torch::Tensor& m = *active_mask_opt;
    TORCH_CHECK(m.is_cuda() && m.is_contiguous() && m.scalar_type() == torch::kUInt8, "Invalid active_mask");
    TORCH_CHECK(m.dim() == 2 && m.size(0) == B * H && m.size(1) == NR, "active_mask shape mismatch");
    mask_ptr = m.data_ptr<uint8_t>();
  }

  const c10::cuda::CUDAGuard guard(prefix_k.device());
  const auto u8_opts = torch::TensorOptions().device(prefix_k.device()).dtype(torch::kUInt8);
  const auto f32_opts = torch::TensorOptions().device(prefix_k.device()).dtype(torch::kFloat32);

  auto pk_fp8 = torch::empty({B, H, NP, 64}, u8_opts);
  auto pk_t_fp8 = torch::empty({B, H, NR, 64, 64}, u8_opts);
  auto pv_fp8 = torch::empty({B, H, NP, 64}, u8_opts);
  auto scale_pk = torch::empty({B * H, NR, 2}, f32_opts);
  auto scale_pv = torch::empty({B * H, NR}, f32_opts);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(prefix_k.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_pack_prefix_bwd_fp8(
      reinterpret_cast<const __nv_bfloat16*>(prefix_k.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(prefix_v.data_ptr()),
      mask_ptr,
      pk_fp8.data_ptr<uint8_t>(),
      pk_t_fp8.data_ptr<uint8_t>(),
      pv_fp8.data_ptr<uint8_t>(),
      scale_pk.data_ptr<float>(),
      scale_pv.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(H),
      static_cast<int>(NP),
      static_cast<float>(max_val),
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_pack_prefix_bwd_fp8 failed: ", cudaGetErrorString(err));
  return std::make_tuple(pk_fp8, pk_t_fp8, pv_fp8, scale_pk, scale_pv);
}

torch::Tensor landmark_bwd_dq_fp8_sm120_binding(
    const torch::Tensor& q_bf16,
    const torch::Tensor& kv_bf16,
    const torch::Tensor& qkv_latent,
    const torch::Tensor& do_bhtd,
    const torch::Tensor& q_fp8,
    const torch::Tensor& k_fp8,
    const torch::Tensor& k_t_fp8,
    const torch::Tensor& v_fp8,
    const torch::Tensor& do_fp8,
    const torch::Tensor& scale_q,
    const torch::Tensor& scale_k,
    const torch::Tensor& scale_v,
    const torch::Tensor& scale_do,
    const c10::optional<torch::Tensor>& pk_fp8_opt,
    const c10::optional<torch::Tensor>& pk_t_fp8_opt,
    const c10::optional<torch::Tensor>& pv_fp8_opt,
    const c10::optional<torch::Tensor>& scale_pk_opt,
    const c10::optional<torch::Tensor>& scale_pv_opt,
    const c10::optional<torch::Tensor>& routes_opt,
    const torch::Tensor& lse_in,
    const torch::Tensor& delta_bf16,
    const c10::optional<torch::Tensor>& delta_fp8_opt,
    int64_t R,
    int64_t L_phys,
    double scale,
    bool use_f32_mma) {
  check_bf16_cuda_contig(q_bf16, "q_bf16", 4);
  check_bf16_cuda_contig(kv_bf16, "kv_bf16", 4);
  check_bf16_cuda_contig(qkv_latent, "qkv_latent", 2);
  check_bf16_cuda_contig(do_bhtd, "do_bhtd", 4);
  check_u8_cuda_contig_aligned(q_fp8, "q_fp8");
  check_u8_cuda_contig_aligned(k_fp8, "k_fp8");
  check_u8_cuda_contig_aligned(k_t_fp8, "k_t_fp8");
  check_u8_cuda_contig_aligned(v_fp8, "v_fp8");
  check_u8_cuda_contig_aligned(do_fp8, "do_fp8");
  check_f32_cuda_contig(scale_q, "scale_q");
  check_f32_cuda_contig(scale_k, "scale_k");
  check_f32_cuda_contig(scale_v, "scale_v");
  check_f32_cuda_contig(scale_do, "scale_do");
  check_f32_cuda_contig(lse_in, "lse_in");
  check_f32_cuda_contig(delta_bf16, "delta_bf16");

  const int64_t B = q_bf16.size(0);
  const int64_t T = q_bf16.size(1);
  const int64_t H = q_bf16.size(2);
  const int64_t NT = T / 64;
  TORCH_CHECK(T > 0 && (T % 64) == 0 && q_bf16.size(3) == 64, "Invalid q_bf16 shape");
  TORCH_CHECK(q_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "q_fp8 shape mismatch");
  TORCH_CHECK(k_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "k_fp8 shape mismatch");
  TORCH_CHECK(k_t_fp8.sizes() == torch::IntArrayRef({B, H, NT, 64, 64}), "k_t_fp8 shape mismatch");
  TORCH_CHECK(v_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "v_fp8 shape mismatch");
  TORCH_CHECK(do_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "do_fp8 shape mismatch");
  TORCH_CHECK(scale_k.sizes() == torch::IntArrayRef({B * H, NT, 2}), "scale_k shape mismatch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(scale_k.data_ptr()) & 7u) == 0u, "scale_k alignment");
  TORCH_CHECK(lse_in.sizes() == torch::IntArrayRef({B * H, T}), "lse_in shape mismatch");
  TORCH_CHECK(delta_bf16.sizes() == torch::IntArrayRef({B * H, T}), "delta_bf16 shape mismatch");

  const float* del_fp8_ptr = nullptr;
  if (delta_fp8_opt.has_value() && delta_fp8_opt->defined()) {
    check_f32_cuda_contig(*delta_fp8_opt, "delta_fp8");
    TORCH_CHECK(delta_fp8_opt->sizes() == torch::IntArrayRef({B * H, T}), "delta_fp8 shape mismatch");
    del_fp8_ptr = delta_fp8_opt->data_ptr<float>();
  }

  const bool has_remote =
      routes_opt.has_value() && routes_opt->defined() &&
      pk_fp8_opt.has_value() && pk_fp8_opt->defined();
  const uint8_t* pk_ptr = nullptr;
  const uint8_t* pkt_ptr = nullptr;
  const uint8_t* pv_ptr = nullptr;
  const float* spk_ptr = nullptr;
  const float* spv_ptr = nullptr;
  const int32_t* routes_ptr = nullptr;
  int64_t NP = 0;
  int64_t top_m = 0;

  if (has_remote) {
    TORCH_CHECK(
        pk_t_fp8_opt.has_value() && pk_t_fp8_opt->defined() &&
        pv_fp8_opt.has_value() && pv_fp8_opt->defined() &&
        scale_pk_opt.has_value() && scale_pk_opt->defined() &&
        scale_pv_opt.has_value() && scale_pv_opt->defined(),
        "Remote bwd_dq requires pk_fp8, pk_t_fp8, pv_fp8, scale_pk, scale_pv, routes");
    const torch::Tensor& pk = *pk_fp8_opt;
    const torch::Tensor& pkt = *pk_t_fp8_opt;
    const torch::Tensor& pv = *pv_fp8_opt;
    const torch::Tensor& spk = *scale_pk_opt;
    const torch::Tensor& spv = *scale_pv_opt;
    const torch::Tensor& rt = *routes_opt;
    check_u8_cuda_contig_aligned(pk, "pk_fp8");
    check_u8_cuda_contig_aligned(pkt, "pk_t_fp8");
    check_u8_cuda_contig_aligned(pv, "pv_fp8");
    check_f32_cuda_contig(spk, "scale_pk");
    check_f32_cuda_contig(spv, "scale_pv");
    TORCH_CHECK(rt.is_cuda() && rt.is_contiguous() && rt.scalar_type() == torch::kInt32, "routes must be int32 CUDA");
    NP = pk.size(2);
    const int64_t NR = NP / 64;
    TORCH_CHECK(NP > 0 && (NP % 64) == 0, "NP must be a positive multiple of 64");
    TORCH_CHECK(pk.sizes() == torch::IntArrayRef({B, H, NP, 64}), "pk_fp8 shape mismatch");
    TORCH_CHECK(pkt.sizes() == torch::IntArrayRef({B, H, NR, 64, 64}), "pk_t_fp8 shape mismatch");
    TORCH_CHECK(pv.sizes() == torch::IntArrayRef({B, H, NP, 64}), "pv_fp8 shape mismatch");
    TORCH_CHECK(spk.sizes() == torch::IntArrayRef({B * H, NR, 2}), "scale_pk shape mismatch");
    TORCH_CHECK(spv.sizes() == torch::IntArrayRef({B * H, NR}), "scale_pv shape mismatch");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(spk.data_ptr()) & 7u) == 0u, "scale_pk alignment");
    TORCH_CHECK(rt.dim() == 4 && rt.size(0) == B && rt.size(1) == H && rt.size(2) == NT, "routes shape mismatch");
    top_m = rt.size(3);
    TORCH_CHECK(top_m > 0, "top_m must be > 0");
    pk_ptr = reinterpret_cast<const uint8_t*>(pk.data_ptr());
    pkt_ptr = reinterpret_cast<const uint8_t*>(pkt.data_ptr());
    pv_ptr = reinterpret_cast<const uint8_t*>(pv.data_ptr());
    spk_ptr = spk.data_ptr<float>();
    spv_ptr = spv.data_ptr<float>();
    routes_ptr = rt.data_ptr<int32_t>();
  }

  const c10::cuda::CUDAGuard guard(q_bf16.device());
  auto dq_out = torch::empty({B, T, H, 64}, q_bf16.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bf16.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_landmark_bwd_dq_fp8_sm120(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(qkv_latent.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(do_bhtd.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(k_t_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(v_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(do_fp8.data_ptr()),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      scale_do.data_ptr<float>(),
      pk_ptr,
      pkt_ptr,
      pv_ptr,
      spk_ptr,
      spv_ptr,
      routes_ptr,
      lse_in.data_ptr<float>(),
      delta_bf16.data_ptr<float>(),
      del_fp8_ptr,
      reinterpret_cast<__nv_bfloat16*>(dq_out.data_ptr()),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NP),
      static_cast<int>(H),
      static_cast<int>(R),
      static_cast<int>(L_phys),
      static_cast<int>(top_m),
      static_cast<float>(scale),
      has_remote,
      use_f32_mma,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_landmark_bwd_dq_fp8_sm120 failed: ", cudaGetErrorString(err));
  return dq_out;
}

std::tuple<torch::Tensor, torch::Tensor> landmark_bwd_dkdv_fp8_sm120_binding(
    const torch::Tensor& q_bf16,
    const torch::Tensor& kv_bf16,
    const torch::Tensor& qkv_latent,
    const torch::Tensor& do_bhtd,
    const torch::Tensor& q_fp8,
    const torch::Tensor& q_t_fp8,
    const torch::Tensor& k_fp8,
    const torch::Tensor& v_fp8,
    const torch::Tensor& do_fp8,
    const torch::Tensor& do_t_fp8,
    const torch::Tensor& scale_q,
    const torch::Tensor& scale_k,
    const torch::Tensor& scale_v,
    const torch::Tensor& scale_do,
    const torch::Tensor& lse_in,
    const torch::Tensor& delta_bf16,
    const c10::optional<torch::Tensor>& delta_fp8_opt,
    int64_t R,
    int64_t L_phys,
    double scale,
    bool use_f32_mma) {
  check_bf16_cuda_contig(q_bf16, "q_bf16", 4);
  check_bf16_cuda_contig(kv_bf16, "kv_bf16", 4);
  check_bf16_cuda_contig(qkv_latent, "qkv_latent", 2);
  check_bf16_cuda_contig(do_bhtd, "do_bhtd", 4);
  check_u8_cuda_contig_aligned(q_fp8, "q_fp8");
  check_u8_cuda_contig_aligned(q_t_fp8, "q_t_fp8");
  check_u8_cuda_contig_aligned(k_fp8, "k_fp8");
  check_u8_cuda_contig_aligned(v_fp8, "v_fp8");
  check_u8_cuda_contig_aligned(do_fp8, "do_fp8");
  check_u8_cuda_contig_aligned(do_t_fp8, "do_t_fp8");
  check_f32_cuda_contig(scale_q, "scale_q");
  check_f32_cuda_contig(scale_k, "scale_k");
  check_f32_cuda_contig(scale_v, "scale_v");
  check_f32_cuda_contig(scale_do, "scale_do");
  check_f32_cuda_contig(lse_in, "lse_in");
  check_f32_cuda_contig(delta_bf16, "delta_bf16");

  const int64_t B = q_bf16.size(0);
  const int64_t T = q_bf16.size(1);
  const int64_t H = q_bf16.size(2);
  const int64_t NT = T / 64;
  TORCH_CHECK(T > 0 && (T % 64) == 0 && q_bf16.size(3) == 64, "Invalid q_bf16 shape");
  TORCH_CHECK(q_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "q_fp8 shape mismatch");
  TORCH_CHECK(q_t_fp8.sizes() == torch::IntArrayRef({B, H, NT, 64, 64}), "q_t_fp8 shape mismatch");
  TORCH_CHECK(k_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "k_fp8 shape mismatch");
  TORCH_CHECK(v_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "v_fp8 shape mismatch");
  TORCH_CHECK(do_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "do_fp8 shape mismatch");
  TORCH_CHECK(do_t_fp8.sizes() == torch::IntArrayRef({B, H, NT, 64, 64}), "do_t_fp8 shape mismatch");
  TORCH_CHECK(scale_k.sizes() == torch::IntArrayRef({B * H, NT, 2}), "scale_k shape mismatch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(scale_k.data_ptr()) & 7u) == 0u, "scale_k alignment");

  const float* del_fp8_ptr = nullptr;
  if (delta_fp8_opt.has_value() && delta_fp8_opt->defined()) {
    check_f32_cuda_contig(*delta_fp8_opt, "delta_fp8");
    TORCH_CHECK(delta_fp8_opt->sizes() == torch::IntArrayRef({B * H, T}), "delta_fp8 shape mismatch");
    del_fp8_ptr = delta_fp8_opt->data_ptr<float>();
  }

  const c10::cuda::CUDAGuard guard(q_bf16.device());
  auto dkv_out = torch::empty({B, T, H, 112}, q_bf16.options());
  auto dkr_partial = torch::empty({B, H, T, 16}, q_bf16.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bf16.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_landmark_bwd_dkdv_fp8_sm120(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(qkv_latent.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(do_bhtd.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_t_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(v_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(do_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(do_t_fp8.data_ptr()),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      scale_do.data_ptr<float>(),
      lse_in.data_ptr<float>(),
      delta_bf16.data_ptr<float>(),
      del_fp8_ptr,
      reinterpret_cast<__nv_bfloat16*>(dkv_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(dkr_partial.data_ptr()),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(H),
      static_cast<int>(R),
      static_cast<int>(L_phys),
      static_cast<float>(scale),
      use_f32_mma,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_landmark_bwd_dkdv_fp8_sm120 failed: ", cudaGetErrorString(err));
  return std::make_tuple(dkv_out, dkr_partial);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
pack_mola_qkv_fp8_binding(
    const torch::Tensor& q_bshd,
    const torch::Tensor& k_bshd,
    const torch::Tensor& v_bshd,
    double max_val) {
  check_bf16_cuda_contig(q_bshd, "q_bshd", 4);
  check_bf16_cuda_contig(k_bshd, "k_bshd", 4);
  check_bf16_cuda_contig(v_bshd, "v_bshd", 4);
  const int64_t B = q_bshd.size(0);
  const int64_t T = q_bshd.size(1);
  const int64_t H = q_bshd.size(2);
  TORCH_CHECK(q_bshd.size(3) == 64 && T > 0 && (T % 64) == 0, "Invalid q_bshd shape");
  TORCH_CHECK(k_bshd.sizes() == q_bshd.sizes() && v_bshd.sizes() == q_bshd.sizes(), "k/v shape mismatch");

  const c10::cuda::CUDAGuard guard(q_bshd.device());
  const auto u8_opts = torch::TensorOptions().device(q_bshd.device()).dtype(torch::kUInt8);
  const auto f32_opts = torch::TensorOptions().device(q_bshd.device()).dtype(torch::kFloat32);
  const int64_t NT = T / 64;

  auto q_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto k_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto vt_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto scale_q = torch::empty({B * H, T}, f32_opts);
  auto scale_k = torch::empty({B * H, NT, 2}, f32_opts);
  auto scale_v = torch::empty({B * H, NT}, f32_opts);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bshd.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_pack_mola_qkv_fp8(
      reinterpret_cast<const __nv_bfloat16*>(q_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v_bshd.data_ptr()),
      q_fp8.data_ptr<uint8_t>(),
      k_fp8.data_ptr<uint8_t>(),
      vt_fp8.data_ptr<uint8_t>(),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(H),
      static_cast<float>(max_val),
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_pack_mola_qkv_fp8 failed: ", cudaGetErrorString(err));
  return std::make_tuple(q_fp8, k_fp8, vt_fp8, scale_q, scale_k, scale_v);
}

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
pack_bwd_mola_qkv_do_fp8_binding(
    const torch::Tensor& q_bshd,
    const torch::Tensor& k_bshd,
    const torch::Tensor& v_bshd,
    const torch::Tensor& do_bshd,
    const torch::Tensor& out_bshd,
    double max_val) {
  check_bf16_cuda_contig(q_bshd, "q_bshd", 4);
  check_bf16_cuda_contig(k_bshd, "k_bshd", 4);
  check_bf16_cuda_contig(v_bshd, "v_bshd", 4);
  check_bf16_cuda_contig(do_bshd, "do_bshd", 4);
  check_bf16_cuda_contig(out_bshd, "out_bshd", 4);
  const int64_t B = q_bshd.size(0);
  const int64_t T = q_bshd.size(1);
  const int64_t H = q_bshd.size(2);
  TORCH_CHECK(q_bshd.size(3) == 64 && T > 0 && (T % 64) == 0, "Invalid q_bshd shape");
  TORCH_CHECK(
      k_bshd.sizes() == q_bshd.sizes() && v_bshd.sizes() == q_bshd.sizes() &&
      do_bshd.sizes() == q_bshd.sizes() && out_bshd.sizes() == q_bshd.sizes(),
      "mola bwd pack tensor shape mismatch");

  const c10::cuda::CUDAGuard guard(q_bshd.device());
  const auto u8_opts = torch::TensorOptions().device(q_bshd.device()).dtype(torch::kUInt8);
  const auto f32_opts = torch::TensorOptions().device(q_bshd.device()).dtype(torch::kFloat32);
  const int64_t NT = T / 64;

  auto q_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto q_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto k_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto k_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto v_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto do_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto do_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto scale_q = torch::empty({B * H, T}, f32_opts);
  auto scale_k = torch::empty({B * H, NT, 2}, f32_opts);
  auto scale_v = torch::empty({B * H, NT}, f32_opts);
  auto scale_do = torch::empty({B * H, T}, f32_opts);
  auto delta_bf16 = torch::empty({B * H, T}, f32_opts);
  auto delta_fp8 = torch::empty({B * H, T}, f32_opts);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bshd.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_pack_bwd_mola_qkv_do_fp8(
      reinterpret_cast<const __nv_bfloat16*>(q_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(do_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(out_bshd.data_ptr()),
      q_fp8.data_ptr<uint8_t>(),
      q_t_fp8.data_ptr<uint8_t>(),
      k_fp8.data_ptr<uint8_t>(),
      k_t_fp8.data_ptr<uint8_t>(),
      v_fp8.data_ptr<uint8_t>(),
      do_fp8.data_ptr<uint8_t>(),
      do_t_fp8.data_ptr<uint8_t>(),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      scale_do.data_ptr<float>(),
      delta_bf16.data_ptr<float>(),
      delta_fp8.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(H),
      static_cast<float>(max_val),
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_pack_bwd_mola_qkv_do_fp8 failed: ", cudaGetErrorString(err));
  return std::make_tuple(
      q_fp8, q_t_fp8, k_fp8, k_t_fp8, v_fp8, do_fp8, do_t_fp8,
      scale_q, scale_k, scale_v, scale_do, delta_bf16, delta_fp8);
}

std::tuple<torch::Tensor, torch::Tensor> mola_landmark_fwd_fp8_sm120_binding(
    const torch::Tensor& q_bf16,
    const torch::Tensor& k_bf16,
    const torch::Tensor& v_bf16,
    const torch::Tensor& q_fp8,
    const torch::Tensor& k_fp8,
    const torch::Tensor& vt_fp8,
    const torch::Tensor& scale_q,
    const torch::Tensor& scale_k,
    const torch::Tensor& scale_v,
    const c10::optional<torch::Tensor>& pk_fp8_opt,
    const c10::optional<torch::Tensor>& pv_t_fp8_opt,
    const c10::optional<torch::Tensor>& scale_pk_opt,
    const c10::optional<torch::Tensor>& scale_pv_opt,
    const c10::optional<torch::Tensor>& routes_opt,
    double scale,
    bool strict_causal,
    bool use_f32_mma) {
  check_bf16_cuda_contig(q_bf16, "q_bf16", 4);
  check_bf16_cuda_contig(k_bf16, "k_bf16", 4);
  check_bf16_cuda_contig(v_bf16, "v_bf16", 4);
  check_u8_cuda_contig_aligned(q_fp8, "q_fp8");
  check_u8_cuda_contig_aligned(k_fp8, "k_fp8");
  check_u8_cuda_contig_aligned(vt_fp8, "vt_fp8");
  check_f32_cuda_contig(scale_q, "scale_q");
  check_f32_cuda_contig(scale_k, "scale_k");
  check_f32_cuda_contig(scale_v, "scale_v");

  const int64_t B = q_bf16.size(0);
  const int64_t T = q_bf16.size(1);
  const int64_t H = q_bf16.size(2);
  const int64_t NT = T / 64;
  TORCH_CHECK(T > 0 && (T % 64) == 0 && q_bf16.size(3) == 64, "Invalid q_bf16 shape");
  TORCH_CHECK(k_bf16.sizes() == q_bf16.sizes() && v_bf16.sizes() == q_bf16.sizes(), "k/v shape mismatch");
  TORCH_CHECK(q_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "q_fp8 shape mismatch");
  TORCH_CHECK(k_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "k_fp8 shape mismatch");
  TORCH_CHECK(vt_fp8.sizes() == torch::IntArrayRef({B, H, NT, 64, 64}), "vt_fp8 shape mismatch");
  TORCH_CHECK(scale_q.sizes() == torch::IntArrayRef({B * H, T}), "scale_q shape mismatch");
  TORCH_CHECK(scale_k.sizes() == torch::IntArrayRef({B * H, NT, 2}), "scale_k shape mismatch");
  TORCH_CHECK(scale_v.sizes() == torch::IntArrayRef({B * H, NT}), "scale_v shape mismatch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(scale_k.data_ptr()) & 7u) == 0u, "scale_k alignment");

  const bool has_remote =
      routes_opt.has_value() && routes_opt->defined() &&
      pk_fp8_opt.has_value() && pk_fp8_opt->defined();
  const uint8_t* pk_ptr = nullptr;
  const uint8_t* pv_ptr = nullptr;
  const float* spk_ptr = nullptr;
  const float* spv_ptr = nullptr;
  const int32_t* routes_ptr = nullptr;
  int64_t NP = 0;
  int64_t top_m = 0;

  if (has_remote) {
    TORCH_CHECK(
        pv_t_fp8_opt.has_value() && pv_t_fp8_opt->defined() &&
        scale_pk_opt.has_value() && scale_pk_opt->defined() &&
        scale_pv_opt.has_value() && scale_pv_opt->defined(),
        "Remote mode requires pk_fp8, pv_t_fp8, scale_pk, scale_pv, and routes");
    const torch::Tensor& pk = *pk_fp8_opt;
    const torch::Tensor& pv = *pv_t_fp8_opt;
    const torch::Tensor& spk = *scale_pk_opt;
    const torch::Tensor& spv = *scale_pv_opt;
    const torch::Tensor& rt = *routes_opt;
    check_u8_cuda_contig_aligned(pk, "pk_fp8");
    check_u8_cuda_contig_aligned(pv, "pv_t_fp8");
    check_f32_cuda_contig(spk, "scale_pk");
    check_f32_cuda_contig(spv, "scale_pv");
    TORCH_CHECK(rt.is_cuda() && rt.is_contiguous() && rt.scalar_type() == torch::kInt32, "routes must be int32 CUDA");
    NP = pk.size(2);
    const int64_t NR = NP / 64;
    TORCH_CHECK(NP > 0 && (NP % 64) == 0, "NP must be a positive multiple of 64");
    TORCH_CHECK(pk.sizes() == torch::IntArrayRef({B, H, NP, 64}), "pk_fp8 shape mismatch");
    TORCH_CHECK(pv.sizes() == torch::IntArrayRef({B, H, NR, 64, 64}), "pv_t_fp8 shape mismatch");
    TORCH_CHECK(spk.sizes() == torch::IntArrayRef({B * H, NR, 2}), "scale_pk shape mismatch");
    TORCH_CHECK(spv.sizes() == torch::IntArrayRef({B * H, NR}), "scale_pv shape mismatch");
    TORCH_CHECK(rt.dim() == 4 && rt.size(0) == B && rt.size(1) == H && rt.size(2) == NT, "routes shape mismatch");
    top_m = rt.size(3);
    TORCH_CHECK(top_m > 0, "top_m must be > 0");
    pk_ptr = reinterpret_cast<const uint8_t*>(pk.data_ptr());
    pv_ptr = reinterpret_cast<const uint8_t*>(pv.data_ptr());
    spk_ptr = spk.data_ptr<float>();
    spv_ptr = spv.data_ptr<float>();
    routes_ptr = rt.data_ptr<int32_t>();
  }

  const c10::cuda::CUDAGuard guard(q_bf16.device());
  auto out_bshd = torch::empty({B, T, H, 64}, q_bf16.options());
  auto lse_buf = torch::empty({B * H, T}, torch::TensorOptions().device(q_bf16.device()).dtype(torch::kFloat32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bf16.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_mola_landmark_fwd_fp8_sm120(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v_bf16.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(vt_fp8.data_ptr()),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      pk_ptr,
      pv_ptr,
      spk_ptr,
      spv_ptr,
      routes_ptr,
      reinterpret_cast<__nv_bfloat16*>(out_bshd.data_ptr()),
      lse_buf.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NP),
      static_cast<int>(H),
      static_cast<int>(top_m),
      static_cast<float>(scale),
      has_remote,
      strict_causal,
      use_f32_mma,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_mola_landmark_fwd_fp8_sm120 failed: ", cudaGetErrorString(err));
  return std::make_tuple(out_bshd, lse_buf);
}

torch::Tensor mola_landmark_bwd_dq_fp8_sm120_binding(
    const torch::Tensor& q_bf16,
    const torch::Tensor& k_bf16,
    const torch::Tensor& v_bf16,
    const torch::Tensor& do_bshd,
    const torch::Tensor& q_fp8,
    const torch::Tensor& k_fp8,
    const torch::Tensor& k_t_fp8,
    const torch::Tensor& v_fp8,
    const torch::Tensor& do_fp8,
    const torch::Tensor& scale_q,
    const torch::Tensor& scale_k,
    const torch::Tensor& scale_v,
    const torch::Tensor& scale_do,
    const c10::optional<torch::Tensor>& pk_fp8_opt,
    const c10::optional<torch::Tensor>& pk_t_fp8_opt,
    const c10::optional<torch::Tensor>& pv_fp8_opt,
    const c10::optional<torch::Tensor>& scale_pk_opt,
    const c10::optional<torch::Tensor>& scale_pv_opt,
    const c10::optional<torch::Tensor>& routes_opt,
    const torch::Tensor& lse_in,
    const torch::Tensor& delta_bf16,
    const c10::optional<torch::Tensor>& delta_fp8_opt,
    double scale,
    bool strict_causal,
    bool use_f32_mma) {
  check_bf16_cuda_contig(q_bf16, "q_bf16", 4);
  check_bf16_cuda_contig(k_bf16, "k_bf16", 4);
  check_bf16_cuda_contig(v_bf16, "v_bf16", 4);
  check_bf16_cuda_contig(do_bshd, "do_bshd", 4);
  check_u8_cuda_contig_aligned(q_fp8, "q_fp8");
  check_u8_cuda_contig_aligned(k_fp8, "k_fp8");
  check_u8_cuda_contig_aligned(k_t_fp8, "k_t_fp8");
  check_u8_cuda_contig_aligned(v_fp8, "v_fp8");
  check_u8_cuda_contig_aligned(do_fp8, "do_fp8");
  check_f32_cuda_contig(scale_q, "scale_q");
  check_f32_cuda_contig(scale_k, "scale_k");
  check_f32_cuda_contig(scale_v, "scale_v");
  check_f32_cuda_contig(scale_do, "scale_do");
  check_f32_cuda_contig(lse_in, "lse_in");
  check_f32_cuda_contig(delta_bf16, "delta_bf16");

  const int64_t B = q_bf16.size(0);
  const int64_t T = q_bf16.size(1);
  const int64_t H = q_bf16.size(2);
  const int64_t NT = T / 64;
  TORCH_CHECK(T > 0 && (T % 64) == 0 && q_bf16.size(3) == 64, "Invalid q_bf16 shape");
  TORCH_CHECK(k_bf16.sizes() == q_bf16.sizes() && v_bf16.sizes() == q_bf16.sizes() && do_bshd.sizes() == q_bf16.sizes(), "bwd dq input shape mismatch");
  TORCH_CHECK(q_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "q_fp8 shape mismatch");
  TORCH_CHECK(k_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "k_fp8 shape mismatch");
  TORCH_CHECK(k_t_fp8.sizes() == torch::IntArrayRef({B, H, NT, 64, 64}), "k_t_fp8 shape mismatch");
  TORCH_CHECK(v_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "v_fp8 shape mismatch");
  TORCH_CHECK(do_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "do_fp8 shape mismatch");
  TORCH_CHECK(scale_q.sizes() == torch::IntArrayRef({B * H, T}), "scale_q shape mismatch");
  TORCH_CHECK(scale_k.sizes() == torch::IntArrayRef({B * H, NT, 2}), "scale_k shape mismatch");
  TORCH_CHECK(scale_v.sizes() == torch::IntArrayRef({B * H, NT}), "scale_v shape mismatch");
  TORCH_CHECK(scale_do.sizes() == torch::IntArrayRef({B * H, T}), "scale_do shape mismatch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(scale_k.data_ptr()) & 7u) == 0u, "scale_k alignment");
  TORCH_CHECK(lse_in.sizes() == torch::IntArrayRef({B * H, T}), "lse_in shape mismatch");
  TORCH_CHECK(delta_bf16.sizes() == torch::IntArrayRef({B * H, T}), "delta_bf16 shape mismatch");

  const float* del_fp8_ptr = nullptr;
  if (delta_fp8_opt.has_value() && delta_fp8_opt->defined()) {
    check_f32_cuda_contig(*delta_fp8_opt, "delta_fp8");
    TORCH_CHECK(delta_fp8_opt->sizes() == torch::IntArrayRef({B * H, T}), "delta_fp8 shape mismatch");
    del_fp8_ptr = delta_fp8_opt->data_ptr<float>();
  }

  const bool has_remote =
      routes_opt.has_value() && routes_opt->defined() &&
      pk_fp8_opt.has_value() && pk_fp8_opt->defined();
  const uint8_t* pk_ptr = nullptr;
  const uint8_t* pkt_ptr = nullptr;
  const uint8_t* pv_ptr = nullptr;
  const float* spk_ptr = nullptr;
  const float* spv_ptr = nullptr;
  const int32_t* routes_ptr = nullptr;
  int64_t NP = 0;
  int64_t top_m = 0;
  if (has_remote) {
    TORCH_CHECK(
        pk_t_fp8_opt.has_value() && pk_t_fp8_opt->defined() &&
        pv_fp8_opt.has_value() && pv_fp8_opt->defined() &&
        scale_pk_opt.has_value() && scale_pk_opt->defined() &&
        scale_pv_opt.has_value() && scale_pv_opt->defined(),
        "Remote mola bwd_dq requires pk_fp8, pk_t_fp8, pv_fp8, scale_pk, scale_pv, routes");
    const torch::Tensor& pk = *pk_fp8_opt;
    const torch::Tensor& pkt = *pk_t_fp8_opt;
    const torch::Tensor& pv = *pv_fp8_opt;
    const torch::Tensor& spk = *scale_pk_opt;
    const torch::Tensor& spv = *scale_pv_opt;
    const torch::Tensor& rt = *routes_opt;
    check_u8_cuda_contig_aligned(pk, "pk_fp8");
    check_u8_cuda_contig_aligned(pkt, "pk_t_fp8");
    check_u8_cuda_contig_aligned(pv, "pv_fp8");
    check_f32_cuda_contig(spk, "scale_pk");
    check_f32_cuda_contig(spv, "scale_pv");
    TORCH_CHECK(rt.is_cuda() && rt.is_contiguous() && rt.scalar_type() == torch::kInt32, "routes must be int32 CUDA");
    NP = pk.size(2);
    const int64_t NR = NP / 64;
    TORCH_CHECK(NP > 0 && (NP % 64) == 0, "NP must be a positive multiple of 64");
    TORCH_CHECK(pk.sizes() == torch::IntArrayRef({B, H, NP, 64}), "pk_fp8 shape mismatch");
    TORCH_CHECK(pkt.sizes() == torch::IntArrayRef({B, H, NR, 64, 64}), "pk_t_fp8 shape mismatch");
    TORCH_CHECK(pv.sizes() == torch::IntArrayRef({B, H, NP, 64}), "pv_fp8 shape mismatch");
    TORCH_CHECK(spk.sizes() == torch::IntArrayRef({B * H, NR, 2}), "scale_pk shape mismatch");
    TORCH_CHECK(spv.sizes() == torch::IntArrayRef({B * H, NR}), "scale_pv shape mismatch");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(spk.data_ptr()) & 7u) == 0u, "scale_pk alignment");
    TORCH_CHECK(rt.dim() == 4 && rt.size(0) == B && rt.size(1) == H && rt.size(2) == NT, "routes shape mismatch");
    top_m = rt.size(3);
    TORCH_CHECK(top_m > 0, "top_m must be > 0");
    pk_ptr = reinterpret_cast<const uint8_t*>(pk.data_ptr());
    pkt_ptr = reinterpret_cast<const uint8_t*>(pkt.data_ptr());
    pv_ptr = reinterpret_cast<const uint8_t*>(pv.data_ptr());
    spk_ptr = spk.data_ptr<float>();
    spv_ptr = spv.data_ptr<float>();
    routes_ptr = rt.data_ptr<int32_t>();
  }

  const c10::cuda::CUDAGuard guard(q_bf16.device());
  auto dq_out = torch::empty({B, T, H, 64}, q_bf16.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bf16.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_mola_landmark_bwd_dq_fp8_sm120(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(do_bshd.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(k_t_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(v_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(do_fp8.data_ptr()),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      scale_do.data_ptr<float>(),
      pk_ptr,
      pkt_ptr,
      pv_ptr,
      spk_ptr,
      spv_ptr,
      routes_ptr,
      lse_in.data_ptr<float>(),
      delta_bf16.data_ptr<float>(),
      del_fp8_ptr,
      reinterpret_cast<__nv_bfloat16*>(dq_out.data_ptr()),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NP),
      static_cast<int>(H),
      static_cast<int>(top_m),
      static_cast<float>(scale),
      has_remote,
      strict_causal,
      use_f32_mma,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_mola_landmark_bwd_dq_fp8_sm120 failed: ", cudaGetErrorString(err));
  return dq_out;
}

std::tuple<torch::Tensor, torch::Tensor> mola_landmark_bwd_dkdv_fp8_sm120_binding(
    const torch::Tensor& q_bf16,
    const torch::Tensor& k_bf16,
    const torch::Tensor& v_bf16,
    const torch::Tensor& do_bshd,
    const torch::Tensor& q_fp8,
    const torch::Tensor& q_t_fp8,
    const torch::Tensor& k_fp8,
    const torch::Tensor& v_fp8,
    const torch::Tensor& do_fp8,
    const torch::Tensor& do_t_fp8,
    const torch::Tensor& scale_q,
    const torch::Tensor& scale_k,
    const torch::Tensor& scale_v,
    const torch::Tensor& scale_do,
    const torch::Tensor& lse_in,
    const torch::Tensor& delta_bf16,
    const c10::optional<torch::Tensor>& delta_fp8_opt,
    double scale,
    bool strict_causal,
    bool use_f32_mma) {
  check_bf16_cuda_contig(q_bf16, "q_bf16", 4);
  check_bf16_cuda_contig(k_bf16, "k_bf16", 4);
  check_bf16_cuda_contig(v_bf16, "v_bf16", 4);
  check_bf16_cuda_contig(do_bshd, "do_bshd", 4);
  check_u8_cuda_contig_aligned(q_fp8, "q_fp8");
  check_u8_cuda_contig_aligned(q_t_fp8, "q_t_fp8");
  check_u8_cuda_contig_aligned(k_fp8, "k_fp8");
  check_u8_cuda_contig_aligned(v_fp8, "v_fp8");
  check_u8_cuda_contig_aligned(do_fp8, "do_fp8");
  check_u8_cuda_contig_aligned(do_t_fp8, "do_t_fp8");
  check_f32_cuda_contig(scale_q, "scale_q");
  check_f32_cuda_contig(scale_k, "scale_k");
  check_f32_cuda_contig(scale_v, "scale_v");
  check_f32_cuda_contig(scale_do, "scale_do");
  check_f32_cuda_contig(lse_in, "lse_in");
  check_f32_cuda_contig(delta_bf16, "delta_bf16");

  const int64_t B = q_bf16.size(0);
  const int64_t T = q_bf16.size(1);
  const int64_t H = q_bf16.size(2);
  TORCH_CHECK(T > 0 && (T % 64) == 0 && q_bf16.size(3) == 64, "Invalid q_bf16 shape");
  TORCH_CHECK(k_bf16.sizes() == q_bf16.sizes() && v_bf16.sizes() == q_bf16.sizes() && do_bshd.sizes() == q_bf16.sizes(), "bwd dkdv input shape mismatch");

  const float* del_fp8_ptr = nullptr;
  if (delta_fp8_opt.has_value() && delta_fp8_opt->defined()) {
    check_f32_cuda_contig(*delta_fp8_opt, "delta_fp8");
    del_fp8_ptr = delta_fp8_opt->data_ptr<float>();
  }

  const c10::cuda::CUDAGuard guard(q_bf16.device());
  auto dk_out = torch::empty({B, T, H, 64}, q_bf16.options());
  auto dv_out = torch::empty({B, T, H, 64}, q_bf16.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bf16.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_mola_landmark_bwd_dkdv_fp8_sm120(
      reinterpret_cast<const __nv_bfloat16*>(q_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(do_bshd.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_t_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(v_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(do_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(do_t_fp8.data_ptr()),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      scale_do.data_ptr<float>(),
      lse_in.data_ptr<float>(),
      delta_bf16.data_ptr<float>(),
      del_fp8_ptr,
      reinterpret_cast<__nv_bfloat16*>(dk_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(dv_out.data_ptr()),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(H),
      static_cast<float>(scale),
      strict_causal,
      use_f32_mma,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_mola_landmark_bwd_dkdv_fp8_sm120 failed: ", cudaGetErrorString(err));
  return std::make_tuple(dk_out, dv_out);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "SM120a TMA FP8 MLA Landmark Attention kernels";
  m.def("pack_qkv_fp8", &pack_qkv_fp8_binding, "Fused Q/K/V^T per-64-block E4M3 packer");
  m.def("pack_prefix_fp8", &pack_prefix_fp8_binding, "Active-masked remote PrefixK/PrefixV^T E4M3 packer");
  m.def("landmark_fwd_fp8_sm120", &landmark_fwd_fp8_sm120_binding, "SM120a TMA FP8 Landmark Attention forward");
  m.def("pack_bwd_qkv_do_fp8", &pack_bwd_qkv_do_fp8_binding, "Fused backward Q/K/V/dO E4M3 packer & transposer");
  m.def("pack_prefix_bwd_fp8", &pack_prefix_bwd_fp8_binding, "Active-masked remote PrefixK/PrefixV backward E4M3 packer");
  m.def("landmark_bwd_dq_fp8_sm120", &landmark_bwd_dq_fp8_sm120_binding, "SM120a TMA FP8 Landmark Attention backward dQ");
  m.def("landmark_bwd_dkdv_fp8_sm120", &landmark_bwd_dkdv_fp8_sm120_binding, "SM120a TMA FP8 Landmark Attention backward dK/dV");
  m.def("pack_mola_qkv_fp8", &pack_mola_qkv_fp8_binding, "Fused MoLA BSHD Q/K/V^T per-64-block E4M3 packer");
  m.def("pack_bwd_mola_qkv_do_fp8", &pack_bwd_mola_qkv_do_fp8_binding, "Fused MoLA backward BSHD Q/K/V/dO/delta E4M3 packer");
  m.def("mola_landmark_fwd_fp8_sm120", &mola_landmark_fwd_fp8_sm120_binding, "SM120a TMA FP8 MoLA Landmark Attention forward");
  m.def("mola_landmark_bwd_dq_fp8_sm120", &mola_landmark_bwd_dq_fp8_sm120_binding, "SM120a TMA FP8 MoLA Landmark Attention backward dQ");
  m.def("mola_landmark_bwd_dkdv_fp8_sm120", &mola_landmark_bwd_dkdv_fp8_sm120_binding, "SM120a TMA FP8 MoLA Landmark Attention backward dK/dV");
}
