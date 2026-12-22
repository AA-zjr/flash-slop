#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <tuple>
#include <vector>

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
    double max_val,
    const c10::optional<torch::Tensor>& do_fp8_in_opt = c10::nullopt,
    const c10::optional<torch::Tensor>& scale_do_in_opt = c10::nullopt,
    const c10::optional<torch::Tensor>& delta_bf16_in_opt = c10::nullopt,
    const c10::optional<torch::Tensor>& delta_fp8_in_opt = c10::nullopt) {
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

  const bool has_prefused_do =
      do_fp8_in_opt.has_value() && do_fp8_in_opt->defined() &&
      scale_do_in_opt.has_value() && scale_do_in_opt->defined() &&
      delta_bf16_in_opt.has_value() && delta_bf16_in_opt->defined() &&
      delta_fp8_in_opt.has_value() && delta_fp8_in_opt->defined();

  auto q_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto q_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto k_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto k_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto v_fp8 = torch::empty({B, H, T, 64}, u8_opts);
  auto do_t_fp8 = torch::empty({B, H, NT, 64, 64}, u8_opts);
  auto scale_q = torch::empty({B * H, T}, f32_opts);
  auto scale_k = torch::empty({B * H, NT, 2}, f32_opts);
  auto scale_v = torch::empty({B * H, NT}, f32_opts);

  torch::Tensor do_fp8;
  torch::Tensor scale_do;
  torch::Tensor delta_bf16;
  torch::Tensor delta_fp8;
  const uint8_t* do_fp8_in_ptr = nullptr;
  if (has_prefused_do) {
    do_fp8 = *do_fp8_in_opt;
    scale_do = *scale_do_in_opt;
    delta_bf16 = *delta_bf16_in_opt;
    delta_fp8 = *delta_fp8_in_opt;
    check_u8_cuda_contig_aligned(do_fp8, "do_fp8_in");
    check_f32_cuda_contig(scale_do, "scale_do_in");
    check_f32_cuda_contig(delta_bf16, "delta_bf16_in");
    check_f32_cuda_contig(delta_fp8, "delta_fp8_in");
    TORCH_CHECK(do_fp8.sizes() == torch::IntArrayRef({B, H, T, 64}), "do_fp8_in shape mismatch");
    TORCH_CHECK(scale_do.sizes() == torch::IntArrayRef({B * H, T}), "scale_do_in shape mismatch");
    TORCH_CHECK(delta_bf16.sizes() == torch::IntArrayRef({B * H, T}), "delta_bf16_in shape mismatch");
    TORCH_CHECK(delta_fp8.sizes() == torch::IntArrayRef({B * H, T}), "delta_fp8_in shape mismatch");
    do_fp8_in_ptr = do_fp8.data_ptr<uint8_t>();
  } else {
    do_fp8 = torch::empty({B, H, T, 64}, u8_opts);
    scale_do = torch::empty({B * H, T}, f32_opts);
    delta_bf16 = torch::empty({B * H, T}, f32_opts);
    delta_fp8 = torch::empty({B * H, T}, f32_opts);
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bshd.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_pack_bwd_mola_qkv_do_fp8(
      reinterpret_cast<const __nv_bfloat16*>(q_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(do_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(out_bshd.data_ptr()),
      do_fp8_in_ptr,
      q_fp8.data_ptr<uint8_t>(),
      q_t_fp8.data_ptr<uint8_t>(),
      k_fp8.data_ptr<uint8_t>(),
      k_t_fp8.data_ptr<uint8_t>(),
      v_fp8.data_ptr<uint8_t>(),
      has_prefused_do ? nullptr : do_fp8.data_ptr<uint8_t>(),
      do_t_fp8.data_ptr<uint8_t>(),
      scale_q.data_ptr<float>(),
      scale_k.data_ptr<float>(),
      scale_v.data_ptr<float>(),
      has_prefused_do ? nullptr : scale_do.data_ptr<float>(),
      has_prefused_do ? nullptr : delta_bf16.data_ptr<float>(),
      has_prefused_do ? nullptr : delta_fp8.data_ptr<float>(),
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

// ============================================================================
// P1-B: U-MoLT Pack KV + QK-RMSNorm(64) & Fast D=64 QK-RMSNorm Bindings
// ============================================================================

inline void check_16b_aligned(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
      name,
      " data_ptr must be 16-byte aligned");
}

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>>
umolt_pack_kv_qknorm_fwd_binding(
    const torch::Tensor& kv_bshd,
    const torch::Tensor& k_rope,
    const c10::optional<torch::Tensor>& k_norm_w_opt,
    double eps,
    bool save_compact) {
  check_bf16_cuda_contig(kv_bshd, "kv_bshd", 4);
  check_bf16_cuda_contig(k_rope, "k_rope", 4);
  check_16b_aligned(kv_bshd, "kv_bshd");
  check_16b_aligned(k_rope, "k_rope");
  const int64_t B = kv_bshd.size(0);
  const int64_t T = kv_bshd.size(1);
  const int64_t H = kv_bshd.size(2);
  const int64_t M = B * T;
  TORCH_CHECK(kv_bshd.size(3) == 112 && M > 0 && H > 0, "kv_bshd must be [B, T, H, 112]");
  TORCH_CHECK(
      k_rope.size(0) == B && k_rope.size(1) == T && k_rope.size(2) == 1 && k_rope.size(3) == 16,
      "k_rope must be [B, T, 1, 16]");

  const bool has_norm = k_norm_w_opt.has_value() && k_norm_w_opt->defined();
  const void* w_ptr = nullptr;
  bool w_is_f32 = true;
  if (has_norm) {
    const torch::Tensor& w = *k_norm_w_opt;
    TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == 64, "k_norm_w must be contiguous CUDA numel==64");
    TORCH_CHECK(
        w.scalar_type() == torch::kFloat32 || w.scalar_type() == torch::kBFloat16,
        "k_norm_w must be float32 or bfloat16");
    w_is_f32 = (w.scalar_type() == torch::kFloat32);
    w_ptr = w.data_ptr();
  }

  const c10::cuda::CUDAGuard guard(kv_bshd.device());
  auto k_out = torch::empty({B, T, H, 64}, kv_bshd.options());
  auto v_out = torch::empty({B, T, H, 64}, kv_bshd.options());
  const bool eff_save = has_norm && save_compact;
  c10::optional<torch::Tensor> k_nope_save = c10::nullopt;
  c10::optional<torch::Tensor> rstd_out = c10::nullopt;
  __nv_bfloat16* kn_ptr = nullptr;
  float* rs_ptr = nullptr;
  if (eff_save) {
    k_nope_save = torch::empty({B, T, H, 48}, kv_bshd.options());
    rstd_out = torch::empty({M, H}, torch::TensorOptions().device(kv_bshd.device()).dtype(torch::kFloat32));
    kn_ptr = reinterpret_cast<__nv_bfloat16*>(k_nope_save->data_ptr());
    rs_ptr = rstd_out->data_ptr<float>();
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(kv_bshd.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_umolt_pack_kv_qknorm_fwd(
      reinterpret_cast<const __nv_bfloat16*>(kv_bshd.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_rope.data_ptr()),
      w_ptr,
      reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
      kn_ptr,
      rs_ptr,
      M,
      static_cast<int>(H),
      static_cast<float>(eps),
      has_norm,
      eff_save,
      w_is_f32,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_umolt_pack_kv_qknorm_fwd failed: ", cudaGetErrorString(err));
  return std::make_tuple(k_out, v_out, k_nope_save, rstd_out);
}

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>>
umolt_pack_kv_qknorm_bwd_binding(
    const torch::Tensor& dk_out,
    const torch::Tensor& dv_out,
    const c10::optional<torch::Tensor>& k_nope_save_opt,
    const torch::Tensor& k_rope,
    const c10::optional<torch::Tensor>& k_norm_w_opt,
    const c10::optional<torch::Tensor>& rstd_opt,
    const c10::optional<torch::Tensor>& dw_accum_f32_opt,
    bool need_dw) {
  check_bf16_cuda_contig(dk_out, "dk_out", 4);
  check_bf16_cuda_contig(dv_out, "dv_out", 4);
  check_bf16_cuda_contig(k_rope, "k_rope", 4);
  check_16b_aligned(dk_out, "dk_out");
  check_16b_aligned(dv_out, "dv_out");
  check_16b_aligned(k_rope, "k_rope");
  const int64_t B = dk_out.size(0);
  const int64_t T = dk_out.size(1);
  const int64_t H = dk_out.size(2);
  const int64_t M = B * T;
  TORCH_CHECK(dk_out.size(3) == 64 && dv_out.sizes() == dk_out.sizes(), "dk/dv must be [B, T, H, 64]");
  TORCH_CHECK(
      k_rope.size(0) == B && k_rope.size(1) == T && k_rope.size(2) == 1 && k_rope.size(3) == 16,
      "k_rope must be [B, T, 1, 16]");

  const bool has_norm = k_norm_w_opt.has_value() && k_norm_w_opt->defined();
  const __nv_bfloat16* kn_ptr = nullptr;
  const void* w_ptr = nullptr;
  const float* rs_ptr = nullptr;
  bool w_is_f32 = true;
  if (has_norm) {
    TORCH_CHECK(k_nope_save_opt.has_value() && k_nope_save_opt->defined(), "k_nope_save required when has_norm");
    TORCH_CHECK(rstd_opt.has_value() && rstd_opt->defined(), "rstd required when has_norm");
    check_bf16_cuda_contig(*k_nope_save_opt, "k_nope_save", 4);
    check_16b_aligned(*k_nope_save_opt, "k_nope_save");
    TORCH_CHECK(k_nope_save_opt->sizes() == torch::IntArrayRef({B, T, H, 48}), "k_nope_save shape mismatch");
    check_f32_cuda_contig(*rstd_opt, "rstd");
    TORCH_CHECK(rstd_opt->numel() == M * H, "rstd numel mismatch");
    const torch::Tensor& w = *k_norm_w_opt;
    TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == 64, "k_norm_w invalid");
    TORCH_CHECK(
        w.scalar_type() == torch::kFloat32 || w.scalar_type() == torch::kBFloat16,
        "k_norm_w must be float32 or bfloat16");
    w_is_f32 = (w.scalar_type() == torch::kFloat32);
    w_ptr = w.data_ptr();
    kn_ptr = reinterpret_cast<const __nv_bfloat16*>(k_nope_save_opt->data_ptr());
    rs_ptr = rstd_opt->data_ptr<float>();
  }

  const c10::cuda::CUDAGuard guard(dk_out.device());
  auto dkv_out = torch::empty({B, T, H, 112}, dk_out.options());
  auto dkr_out = torch::empty({B, T, 1, 16}, k_rope.options());
  c10::optional<torch::Tensor> dw_ret = c10::nullopt;
  float* dw_ptr = nullptr;
  if (has_norm && need_dw) {
    if (dw_accum_f32_opt.has_value() && dw_accum_f32_opt->defined()) {
      check_f32_cuda_contig(*dw_accum_f32_opt, "dw_accum_f32");
      TORCH_CHECK(dw_accum_f32_opt->numel() == 64, "dw_accum_f32 numel must be 64");
      dw_ptr = dw_accum_f32_opt->data_ptr<float>();
    } else {
      dw_ret = torch::zeros({64}, torch::TensorOptions().device(dk_out.device()).dtype(torch::kFloat32));
      dw_ptr = dw_ret->data_ptr<float>();
    }
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dk_out.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_umolt_pack_kv_qknorm_bwd(
      reinterpret_cast<const __nv_bfloat16*>(dk_out.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(dv_out.data_ptr()),
      kn_ptr,
      reinterpret_cast<const __nv_bfloat16*>(k_rope.data_ptr()),
      w_ptr,
      rs_ptr,
      reinterpret_cast<__nv_bfloat16*>(dkv_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(dkr_out.data_ptr()),
      dw_ptr,
      M,
      static_cast<int>(H),
      has_norm,
      w_is_f32,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_umolt_pack_kv_qknorm_bwd failed: ", cudaGetErrorString(err));
  return std::make_tuple(dkv_out, dkr_out, dw_ret);
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>>
umolt_rmsnorm64_fwd_binding(
    const torch::Tensor& x,
    const torch::Tensor& w,
    double eps,
    bool save_rstd) {
  TORCH_CHECK(
      x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.dim() >= 2 && x.size(-1) == 64,
      "x must be contiguous BF16 CUDA with last dim 64");
  check_16b_aligned(x, "x");
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == 64, "w must be contiguous CUDA numel==64");
  TORCH_CHECK(
      w.scalar_type() == torch::kFloat32 || w.scalar_type() == torch::kBFloat16,
      "w must be float32 or bfloat16");
  const int64_t N_rows = x.numel() / 64;
  TORCH_CHECK(N_rows > 0, "x must be non-empty");
  const bool w_is_f32 = (w.scalar_type() == torch::kFloat32);

  const c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty_like(x);
  c10::optional<torch::Tensor> rstd_out = c10::nullopt;
  float* rs_ptr = nullptr;
  if (save_rstd) {
    rstd_out = torch::empty({N_rows}, torch::TensorOptions().device(x.device()).dtype(torch::kFloat32));
    rs_ptr = rstd_out->data_ptr<float>();
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_umolt_rmsnorm64_fwd(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      w.data_ptr(),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
      rs_ptr,
      N_rows,
      static_cast<float>(eps),
      save_rstd,
      w_is_f32,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_umolt_rmsnorm64_fwd failed: ", cudaGetErrorString(err));
  return std::make_tuple(y, rstd_out);
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>>
umolt_rmsnorm64_bwd_binding(
    const torch::Tensor& dy,
    const torch::Tensor& x,
    const torch::Tensor& w,
    const torch::Tensor& rstd,
    const c10::optional<torch::Tensor>& dw_accum_f32_opt,
    bool need_dw) {
  TORCH_CHECK(
      dy.is_cuda() && dy.is_contiguous() && dy.scalar_type() == torch::kBFloat16 &&
      x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
      dy.sizes() == x.sizes() && x.dim() >= 2 && x.size(-1) == 64,
      "dy/x must be contiguous BF16 CUDA matching shape with last dim 64");
  check_16b_aligned(dy, "dy");
  check_16b_aligned(x, "x");
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == 64, "w invalid");
  TORCH_CHECK(
      w.scalar_type() == torch::kFloat32 || w.scalar_type() == torch::kBFloat16,
      "w must be float32 or bfloat16");
  check_f32_cuda_contig(rstd, "rstd");
  const int64_t N_rows = x.numel() / 64;
  TORCH_CHECK(N_rows > 0 && rstd.numel() == N_rows, "rstd numel mismatch");
  const bool w_is_f32 = (w.scalar_type() == torch::kFloat32);

  const c10::cuda::CUDAGuard guard(x.device());
  auto dx = torch::empty_like(x);
  c10::optional<torch::Tensor> dw_ret = c10::nullopt;
  float* dw_ptr = nullptr;
  if (need_dw) {
    if (dw_accum_f32_opt.has_value() && dw_accum_f32_opt->defined()) {
      check_f32_cuda_contig(*dw_accum_f32_opt, "dw_accum_f32");
      TORCH_CHECK(dw_accum_f32_opt->numel() == 64, "dw_accum_f32 numel must be 64");
      dw_ptr = dw_accum_f32_opt->data_ptr<float>();
    } else {
      dw_ret = torch::zeros({64}, torch::TensorOptions().device(x.device()).dtype(torch::kFloat32));
      dw_ptr = dw_ret->data_ptr<float>();
    }
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_umolt_rmsnorm64_bwd(
      reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      w.data_ptr(),
      rstd.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
      dw_ptr,
      N_rows,
      w_is_f32,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_umolt_rmsnorm64_bwd failed: ", cudaGetErrorString(err));
  return std::make_tuple(dx, dw_ret);
}

// ============================================================================
// P1-C: MoLA Direct Depth Merge Forward & Backward Bindings (D=64, G=1, 1..4)
// ============================================================================

std::tuple<torch::Tensor, torch::Tensor> mola_depth_merge_direct_fwd_binding(
    const torch::Tensor& q,
    const torch::Tensor& seq_out,
    const torch::Tensor& seq_lse,
    const std::vector<torch::Tensor>& ks,
    const std::vector<torch::Tensor>& vs,
    double scale,
    bool lse_is_log2) {
  check_bf16_cuda_contig(q, "q", 4);
  check_bf16_cuda_contig(seq_out, "seq_out", 4);
  check_f32_cuda_contig(seq_lse, "seq_lse");
  check_16b_aligned(q, "q");
  check_16b_aligned(seq_out, "seq_out");
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  TORCH_CHECK(q.size(3) == 64 && seq_out.sizes() == q.sizes(), "q/seq_out must be [B,T,H,64]");
  TORCH_CHECK(seq_lse.numel() == B * H * T, "seq_lse numel mismatch");
  const int num_slots = static_cast<int>(ks.size());
  TORCH_CHECK(num_slots >= 1 && num_slots <= 4 && static_cast<int>(vs.size()) == num_slots, "num_slots must be 1..4");

  const __nv_bfloat16* kp[4] = {nullptr, nullptr, nullptr, nullptr};
  const __nv_bfloat16* vp[4] = {nullptr, nullptr, nullptr, nullptr};
  for (int i = 0; i < num_slots; ++i) {
    check_bf16_cuda_contig(ks[i], "k_slot", 4);
    check_bf16_cuda_contig(vs[i], "v_slot", 4);
    check_16b_aligned(ks[i], "k_slot");
    check_16b_aligned(vs[i], "v_slot");
    TORCH_CHECK(ks[i].sizes() == q.sizes() && vs[i].sizes() == q.sizes(), "depth slot shape mismatch (requires G=1)");
    kp[i] = reinterpret_cast<const __nv_bfloat16*>(ks[i].data_ptr());
    vp[i] = reinterpret_cast<const __nv_bfloat16*>(vs[i].data_ptr());
  }

  const c10::cuda::CUDAGuard guard(q.device());
  auto out = torch::empty_like(q);
  auto joint_lse = torch::empty_like(seq_lse);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_mola_depth_merge_direct_fwd(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(seq_out.data_ptr()),
      seq_lse.data_ptr<float>(),
      kp[0], vp[0], kp[1], vp[1], kp[2], vp[2], kp[3], vp[3],
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      joint_lse.data_ptr<float>(),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(H),
      num_slots,
      static_cast<float>(scale),
      lse_is_log2,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_mola_depth_merge_direct_fwd failed: ", cudaGetErrorString(err));
  return std::make_tuple(out, joint_lse);
}

std::tuple<torch::Tensor, std::vector<c10::optional<torch::Tensor>>, std::vector<c10::optional<torch::Tensor>>>
mola_depth_merge_direct_bwd_binding(
    const torch::Tensor& q,
    const std::vector<torch::Tensor>& ks,
    const std::vector<torch::Tensor>& vs,
    const c10::optional<torch::Tensor>& out_opt,
    const torch::Tensor& grad_out,
    const torch::Tensor& joint_lse,
    const c10::optional<torch::Tensor>& delta_in_opt,
    const torch::Tensor& dq_seq,
    const std::vector<c10::optional<torch::Tensor>>& dk_acc_opt,
    const std::vector<c10::optional<torch::Tensor>>& dv_acc_opt,
    const std::vector<bool>& need_dk,
    const std::vector<bool>& need_dv,
    const c10::optional<torch::Tensor>& dk_last_inplace_target_opt,
    const c10::optional<torch::Tensor>& dv_last_inplace_target_opt,
    bool dq_inplace,
    double scale,
    bool lse_is_log2) {
  check_bf16_cuda_contig(q, "q", 4);
  check_bf16_cuda_contig(grad_out, "grad_out", 4);
  check_bf16_cuda_contig(dq_seq, "dq_seq", 4);
  check_f32_cuda_contig(joint_lse, "joint_lse");
  check_16b_aligned(q, "q");
  check_16b_aligned(grad_out, "grad_out");
  check_16b_aligned(dq_seq, "dq_seq");
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  TORCH_CHECK(q.size(3) == 64 && grad_out.sizes() == q.sizes() && dq_seq.sizes() == q.sizes(), "bwd shape mismatch");
  TORCH_CHECK(joint_lse.numel() == B * H * T, "joint_lse numel mismatch");

  const float* delta_ptr = nullptr;
  const __nv_bfloat16* out_ptr = nullptr;
  if (delta_in_opt.has_value() && delta_in_opt->defined()) {
    check_f32_cuda_contig(*delta_in_opt, "delta_in");
    TORCH_CHECK(delta_in_opt->numel() == B * H * T, "delta_in numel mismatch");
    delta_ptr = delta_in_opt->data_ptr<float>();
  } else {
    TORCH_CHECK(out_opt.has_value() && out_opt->defined(), "out required when delta_in is None");
    check_bf16_cuda_contig(*out_opt, "out", 4);
    check_16b_aligned(*out_opt, "out");
    TORCH_CHECK(out_opt->sizes() == q.sizes(), "out shape mismatch");
    out_ptr = reinterpret_cast<const __nv_bfloat16*>(out_opt->data_ptr());
  }

  const int num_slots = static_cast<int>(ks.size());
  TORCH_CHECK(
      num_slots >= 1 && num_slots <= 4 &&
      static_cast<int>(vs.size()) == num_slots &&
      static_cast<int>(dk_acc_opt.size()) == num_slots &&
      static_cast<int>(dv_acc_opt.size()) == num_slots &&
      static_cast<int>(need_dk.size()) == num_slots &&
      static_cast<int>(need_dv.size()) == num_slots,
      "depth merge bwd slot list mismatch");

  const c10::cuda::CUDAGuard guard(q.device());
  torch::Tensor dq_out = dq_inplace ? dq_seq : torch::empty_like(q);

  const __nv_bfloat16* kp[4] = {nullptr, nullptr, nullptr, nullptr};
  const __nv_bfloat16* vp[4] = {nullptr, nullptr, nullptr, nullptr};
  __nv_bfloat16* dko[4] = {nullptr, nullptr, nullptr, nullptr};
  __nv_bfloat16* dvo[4] = {nullptr, nullptr, nullptr, nullptr};
  const __nv_bfloat16* dka[4] = {nullptr, nullptr, nullptr, nullptr};
  const __nv_bfloat16* dva[4] = {nullptr, nullptr, nullptr, nullptr};
  const __nv_bfloat16* dk_last_acc2 = nullptr;
  const __nv_bfloat16* dv_last_acc2 = nullptr;

  std::vector<c10::optional<torch::Tensor>> ret_dks(num_slots, c10::nullopt);
  std::vector<c10::optional<torch::Tensor>> ret_dvs(num_slots, c10::nullopt);

  const bool has_dk_last_inplace = dk_last_inplace_target_opt.has_value() && dk_last_inplace_target_opt->defined();
  const bool has_dv_last_inplace = dv_last_inplace_target_opt.has_value() && dv_last_inplace_target_opt->defined();

  for (int i = 0; i < num_slots; ++i) {
    check_bf16_cuda_contig(ks[i], "k_slot", 4);
    check_bf16_cuda_contig(vs[i], "v_slot", 4);
    check_16b_aligned(ks[i], "k_slot");
    check_16b_aligned(vs[i], "v_slot");
    TORCH_CHECK(ks[i].sizes() == q.sizes() && vs[i].sizes() == q.sizes(), "depth slot shape mismatch");
    kp[i] = reinterpret_cast<const __nv_bfloat16*>(ks[i].data_ptr());
    vp[i] = reinterpret_cast<const __nv_bfloat16*>(vs[i].data_ptr());

    const bool is_last = (i == num_slots - 1);
    if (dk_acc_opt[i].has_value() && dk_acc_opt[i]->defined()) {
      check_bf16_cuda_contig(*dk_acc_opt[i], "dk_acc", 4);
      check_16b_aligned(*dk_acc_opt[i], "dk_acc");
      TORCH_CHECK(dk_acc_opt[i]->sizes() == q.sizes(), "dk_acc shape mismatch");
      dka[i] = reinterpret_cast<const __nv_bfloat16*>(dk_acc_opt[i]->data_ptr());
    }
    if (dv_acc_opt[i].has_value() && dv_acc_opt[i]->defined()) {
      check_bf16_cuda_contig(*dv_acc_opt[i], "dv_acc", 4);
      check_16b_aligned(*dv_acc_opt[i], "dv_acc");
      TORCH_CHECK(dv_acc_opt[i]->sizes() == q.sizes(), "dv_acc shape mismatch");
      dva[i] = reinterpret_cast<const __nv_bfloat16*>(dv_acc_opt[i]->data_ptr());
    }

    if (is_last && has_dk_last_inplace) {
      const torch::Tensor& tgt = *dk_last_inplace_target_opt;
      check_bf16_cuda_contig(tgt, "dk_last_inplace_target", 4);
      check_16b_aligned(tgt, "dk_last_inplace_target");
      TORCH_CHECK(tgt.sizes() == q.sizes(), "dk_last_inplace_target shape mismatch");
      dko[i] = reinterpret_cast<__nv_bfloat16*>(tgt.data_ptr());
      if (dka[i] == nullptr) {
        dka[i] = reinterpret_cast<const __nv_bfloat16*>(tgt.data_ptr());
      } else {
        dk_last_acc2 = reinterpret_cast<const __nv_bfloat16*>(tgt.data_ptr());
      }
    } else if (need_dk[i]) {
      auto t = torch::empty_like(q);
      dko[i] = reinterpret_cast<__nv_bfloat16*>(t.data_ptr());
      ret_dks[i] = std::move(t);
    }

    if (is_last && has_dv_last_inplace) {
      const torch::Tensor& tgt = *dv_last_inplace_target_opt;
      check_bf16_cuda_contig(tgt, "dv_last_inplace_target", 4);
      check_16b_aligned(tgt, "dv_last_inplace_target");
      TORCH_CHECK(tgt.sizes() == q.sizes(), "dv_last_inplace_target shape mismatch");
      dvo[i] = reinterpret_cast<__nv_bfloat16*>(tgt.data_ptr());
      if (dva[i] == nullptr) {
        dva[i] = reinterpret_cast<const __nv_bfloat16*>(tgt.data_ptr());
      } else {
        dv_last_acc2 = reinterpret_cast<const __nv_bfloat16*>(tgt.data_ptr());
      }
    } else if (need_dv[i]) {
      auto t = torch::empty_like(q);
      dvo[i] = reinterpret_cast<__nv_bfloat16*>(t.data_ptr());
      ret_dvs[i] = std::move(t);
    }
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
  const cudaError_t err = mla_landmark_sm120::launch_mola_depth_merge_direct_bwd(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      kp[0], vp[0], kp[1], vp[1], kp[2], vp[2], kp[3], vp[3],
      out_ptr,
      reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
      joint_lse.data_ptr<float>(),
      delta_ptr,
      reinterpret_cast<const __nv_bfloat16*>(dq_seq.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(dq_out.data_ptr()),
      dko[0], dvo[0], dko[1], dvo[1], dko[2], dvo[2], dko[3], dvo[3],
      dka[0], dva[0], dka[1], dva[1], dka[2], dva[2], dka[3], dva[3],
      dk_last_acc2, dv_last_acc2,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(H),
      num_slots,
      static_cast<float>(scale),
      lse_is_log2,
      stream);
  TORCH_CHECK(err == cudaSuccess, "launch_mola_depth_merge_direct_bwd failed: ", cudaGetErrorString(err));
  return std::make_tuple(dq_out, ret_dks, ret_dvs);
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
  m.def(
      "pack_bwd_mola_qkv_do_fp8",
      &pack_bwd_mola_qkv_do_fp8_binding,
      "Fused MoLA backward BSHD Q/K/V/dO/delta E4M3 packer",
      py::arg("q_bshd"),
      py::arg("k_bshd"),
      py::arg("v_bshd"),
      py::arg("do_bshd"),
      py::arg("out_bshd"),
      py::arg("max_val"),
      py::arg("do_fp8_in") = py::none(),
      py::arg("scale_do_in") = py::none(),
      py::arg("delta_bf16_in") = py::none(),
      py::arg("delta_fp8_in") = py::none());
  m.def("mola_landmark_fwd_fp8_sm120", &mola_landmark_fwd_fp8_sm120_binding, "SM120a TMA FP8 MoLA Landmark Attention forward");
  m.def("mola_landmark_bwd_dq_fp8_sm120", &mola_landmark_bwd_dq_fp8_sm120_binding, "SM120a TMA FP8 MoLA Landmark Attention backward dQ");
  m.def("mola_landmark_bwd_dkdv_fp8_sm120", &mola_landmark_bwd_dkdv_fp8_sm120_binding, "SM120a TMA FP8 MoLA Landmark Attention backward dK/dV");
  m.def("umolt_pack_kv_qknorm_fwd", &umolt_pack_kv_qknorm_fwd_binding, "SM120 CUDA U-MoLT pack KV + QK-RMSNorm(64) forward");
  m.def("umolt_pack_kv_qknorm_bwd", &umolt_pack_kv_qknorm_bwd_binding, "SM120 CUDA U-MoLT pack KV + QK-RMSNorm(64) backward");
  m.def("umolt_rmsnorm64_fwd", &umolt_rmsnorm64_fwd_binding, "SM120 CUDA fast D=64 QK-RMSNorm forward");
  m.def("umolt_rmsnorm64_bwd", &umolt_rmsnorm64_bwd_binding, "SM120 CUDA fast D=64 QK-RMSNorm backward");
  m.def("mola_depth_merge_direct_fwd", &mola_depth_merge_direct_fwd_binding, "SM120 CUDA MoLA 1..4-slot depth merge forward");
  m.def("mola_depth_merge_direct_bwd", &mola_depth_merge_direct_bwd_binding, "SM120 CUDA MoLA 1..4-slot depth merge backward");
}
