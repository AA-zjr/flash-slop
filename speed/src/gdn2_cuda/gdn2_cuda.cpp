#include "gdn2_cuda_common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <vector>

namespace {

void check_cuda_contiguous(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_same_device(const torch::Tensor& t, const torch::Device& dev, const char* name) {
  TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device");
}

void check_bf16_nd(const torch::Tensor& t, int64_t ndim, const char* name) {
  check_cuda_contiguous(t, name);
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must be bfloat16");
  TORCH_CHECK(t.dim() == ndim, name, " must be ", ndim, "D");
}

void check_bf16_3d_last_contig(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must be bfloat16");
  TORCH_CHECK(t.dim() == 3, name, " must be 3D");
  TORCH_CHECK(
      t.stride(2) == 1 && t.stride(1) >= 0 && t.stride(0) >= 0,
      name,
      " must have stride(2)==1 and non-negative strides");
}

bool check_f32_or_bf16_contig(const torch::Tensor& t, const torch::Device& dev, const char* name) {
  check_cuda_contiguous(t, name);
  check_same_device(t, dev, name);
  TORCH_CHECK(
      t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kBFloat16,
      name,
      " must be float32 or bfloat16");
  return t.scalar_type() == torch::kFloat32;
}

}  // namespace

std::vector<torch::Tensor> gdn2_conv_silu_l2norm_w4_fwd_cuda(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& prefix,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias,
    int64_t num_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double eps) {
  check_bf16_3d_last_contig(x, "x");
  const auto dev = x.device();
  const int64_t B = x.size(0);
  const int64_t T = x.size(1);
  const int64_t C = x.size(2);
  const int64_t qk_dim = num_heads * head_k_dim;
  const int64_t v_dim = num_v_heads * head_v_dim;

  TORCH_CHECK(B > 0 && T > 0, "B and T must be > 0");
  TORCH_CHECK(num_heads > 0 && num_v_heads > 0, "num_heads and num_v_heads must be > 0");
  TORCH_CHECK(head_k_dim == 64 || head_k_dim == 128, "head_k_dim must be 64 or 128");
  TORCH_CHECK(head_v_dim > 0, "head_v_dim must be > 0");
  TORCH_CHECK(qk_dim % 128 == 0 && v_dim % 128 == 0, "qk_dim and v_dim must be multiples of 128");
  TORCH_CHECK(C == 2 * qk_dim + v_dim, "C must equal 2*H*K + HV*V");
  TORCH_CHECK(std::isfinite(eps), "eps must be finite");

  const bool weight_is_fp32 = check_f32_or_bf16_contig(weight, dev, "weight");
  TORCH_CHECK(weight.sizes() == torch::IntArrayRef({C, 4}), "weight must have shape [C, 4]");

  const __nv_bfloat16* pre_ptr = nullptr;
  int64_t pre_stride_b = 0;
  int64_t pre_stride_t = 0;
  if (prefix.has_value() && prefix->defined()) {
    check_bf16_3d_last_contig(*prefix, "prefix");
    check_same_device(*prefix, dev, "prefix");
    TORCH_CHECK(prefix->sizes() == torch::IntArrayRef({B, 3, C}), "prefix must have shape [B, 3, C]");
    pre_ptr = reinterpret_cast<const __nv_bfloat16*>(prefix->data_ptr<at::BFloat16>());
    pre_stride_b = prefix->stride(0);
    pre_stride_t = prefix->stride(1);
  }

  const void* bias_ptr = nullptr;
  bool bias_is_fp32 = true;
  if (bias.has_value() && bias->defined()) {
    bias_is_fp32 = check_f32_or_bf16_contig(*bias, dev, "bias");
    TORCH_CHECK(bias->dim() == 1 && bias->numel() == C, "bias must have shape [C]");
    bias_ptr = bias->data_ptr();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

  torch::Tensor q_out = torch::empty({B, T, num_heads, head_k_dim}, x.options());
  torch::Tensor k_out = torch::empty({B, T, num_heads, head_k_dim}, x.options());
  torch::Tensor v_out = torch::empty({B, T, num_v_heads, head_v_dim}, x.options());

  gdn2_cuda::launch_conv_silu_l2norm_w4_fwd_bf16(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      pre_ptr,
      weight.data_ptr(),
      weight_is_fp32,
      bias_ptr,
      bias_is_fp32,
      reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr<at::BFloat16>()),
      x.stride(0),
      x.stride(1),
      pre_stride_b,
      pre_stride_t,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(C),
      static_cast<int>(num_heads),
      static_cast<int>(num_v_heads),
      static_cast<int>(head_k_dim),
      static_cast<int>(head_v_dim),
      static_cast<float>(eps),
      stream);

  return {q_out, k_out, v_out};
}

std::vector<torch::Tensor> gdn2_conv_silu_l2norm_w4_bwd_bf16_cuda(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& prefix,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias,
    const torch::Tensor& dq,
    const torch::Tensor& dk,
    const torch::Tensor& dv,
    int64_t num_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double eps,
    bool need_dx,
    bool need_dw,
    bool need_db) {
  check_bf16_3d_last_contig(x, "x");
  const auto dev = x.device();
  const int64_t B = x.size(0);
  const int64_t T = x.size(1);
  const int64_t C = x.size(2);
  const int64_t qk_dim = num_heads * head_k_dim;
  const int64_t v_dim = num_v_heads * head_v_dim;

  TORCH_CHECK(B > 0 && T > 0, "B and T must be > 0");
  TORCH_CHECK(head_k_dim == 64 || head_k_dim == 128, "head_k_dim must be 64 or 128");
  TORCH_CHECK(qk_dim % 128 == 0 && v_dim % 128 == 0, "qk_dim and v_dim must be multiples of 128");
  TORCH_CHECK(C == 2 * qk_dim + v_dim, "C must equal 2*H*K + HV*V");

  check_bf16_nd(dq, 4, "dq");
  check_bf16_nd(dk, 4, "dk");
  check_bf16_nd(dv, 4, "dv");
  check_same_device(dq, dev, "dq");
  check_same_device(dk, dev, "dk");
  check_same_device(dv, dev, "dv");
  TORCH_CHECK(dq.sizes() == torch::IntArrayRef({B, T, num_heads, head_k_dim}), "dq shape mismatch");
  TORCH_CHECK(dk.sizes() == torch::IntArrayRef({B, T, num_heads, head_k_dim}), "dk shape mismatch");
  TORCH_CHECK(dv.sizes() == torch::IntArrayRef({B, T, num_v_heads, head_v_dim}), "dv shape mismatch");

  const bool weight_is_fp32 = check_f32_or_bf16_contig(weight, dev, "weight");
  TORCH_CHECK(weight.sizes() == torch::IntArrayRef({C, 4}), "weight must have shape [C, 4]");

  const __nv_bfloat16* pre_ptr = nullptr;
  int64_t pre_stride_b = 0;
  int64_t pre_stride_t = 0;
  if (prefix.has_value() && prefix->defined()) {
    check_bf16_3d_last_contig(*prefix, "prefix");
    check_same_device(*prefix, dev, "prefix");
    TORCH_CHECK(prefix->sizes() == torch::IntArrayRef({B, 3, C}), "prefix must have shape [B, 3, C]");
    pre_ptr = reinterpret_cast<const __nv_bfloat16*>(prefix->data_ptr<at::BFloat16>());
    pre_stride_b = prefix->stride(0);
    pre_stride_t = prefix->stride(1);
  }

  const void* bias_ptr = nullptr;
  bool bias_is_fp32 = true;
  if (bias.has_value() && bias->defined()) {
    bias_is_fp32 = check_f32_or_bf16_contig(*bias, dev, "bias");
    TORCH_CHECK(bias->numel() == C, "bias must have C elements");
    bias_ptr = bias->data_ptr();
  } else {
    TORCH_CHECK(!need_db, "need_db=true requires bias tensor");
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

  torch::Tensor dx = need_dx ? torch::empty({B, T, C}, x.options()) : torch::empty({0}, x.options());
  torch::Tensor dw_f32 =
      need_dw ? torch::zeros({C, 4}, x.options().dtype(torch::kFloat32))
              : torch::empty({0}, x.options().dtype(torch::kFloat32));
  torch::Tensor db_f32 =
      need_db ? torch::zeros({C}, x.options().dtype(torch::kFloat32))
              : torch::empty({0}, x.options().dtype(torch::kFloat32));

  gdn2_cuda::launch_conv_silu_l2norm_w4_bwd_bf16(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      pre_ptr,
      weight.data_ptr(),
      weight_is_fp32,
      bias_ptr,
      bias_is_fp32,
      reinterpret_cast<const __nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
      need_dx ? reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()) : nullptr,
      need_dw ? dw_f32.data_ptr<float>() : nullptr,
      need_db ? db_f32.data_ptr<float>() : nullptr,
      x.stride(0),
      x.stride(1),
      pre_stride_b,
      pre_stride_t,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(C),
      static_cast<int>(num_heads),
      static_cast<int>(num_v_heads),
      static_cast<int>(head_k_dim),
      static_cast<int>(head_v_dim),
      static_cast<float>(eps),
      stream);

  return {dx, dw_f32, db_f32};
}

std::vector<torch::Tensor> gdn2_conv_silu_l2norm_w4_bwd_e5m2_cuda(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& prefix,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias,
    const torch::Tensor& dq,
    const torch::Tensor& dk,
    const torch::Tensor& dv,
    torch::Tensor& dx_row_u8,
    const c10::optional<torch::Tensor>& dx_col_u8,
    const torch::Tensor& fp8_scale,
    torch::Tensor& fp8_amax,
    int64_t num_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double eps,
    bool need_dw,
    bool need_db) {
  check_bf16_3d_last_contig(x, "x");
  const auto dev = x.device();
  const int64_t B = x.size(0);
  const int64_t T = x.size(1);
  const int64_t C = x.size(2);
  const int64_t M = B * T;
  const int64_t qk_dim = num_heads * head_k_dim;
  const int64_t v_dim = num_v_heads * head_v_dim;

  TORCH_CHECK(B > 0 && T > 0, "B and T must be > 0");
  TORCH_CHECK(head_k_dim == 64 || head_k_dim == 128, "head_k_dim must be 64 or 128");
  TORCH_CHECK(qk_dim % 128 == 0 && v_dim % 128 == 0, "qk_dim and v_dim must be multiples of 128");
  TORCH_CHECK(C == 2 * qk_dim + v_dim, "C must equal 2*H*K + HV*V");

  check_bf16_nd(dq, 4, "dq");
  check_bf16_nd(dk, 4, "dk");
  check_bf16_nd(dv, 4, "dv");
  check_same_device(dq, dev, "dq");
  check_same_device(dk, dev, "dk");
  check_same_device(dv, dev, "dv");
  TORCH_CHECK(dq.sizes() == torch::IntArrayRef({B, T, num_heads, head_k_dim}), "dq shape mismatch");
  TORCH_CHECK(dk.sizes() == torch::IntArrayRef({B, T, num_heads, head_k_dim}), "dk shape mismatch");
  TORCH_CHECK(dv.sizes() == torch::IntArrayRef({B, T, num_v_heads, head_v_dim}), "dv shape mismatch");

  check_cuda_contiguous(dx_row_u8, "dx_row_u8");
  check_same_device(dx_row_u8, dev, "dx_row_u8");
  TORCH_CHECK(dx_row_u8.element_size() == 1 && dx_row_u8.numel() == M * C, "dx_row_u8 shape/dtype mismatch");

  uint8_t* dx_col_ptr = nullptr;
  if (dx_col_u8.has_value() && dx_col_u8->defined()) {
    check_cuda_contiguous(*dx_col_u8, "dx_col_u8");
    check_same_device(*dx_col_u8, dev, "dx_col_u8");
    TORCH_CHECK(
        dx_col_u8->element_size() == 1 && dx_col_u8->numel() == C * M,
        "dx_col_u8 shape/dtype mismatch");
    dx_col_ptr = static_cast<uint8_t*>(dx_col_u8->data_ptr());
  }

  check_cuda_contiguous(fp8_scale, "fp8_scale");
  check_same_device(fp8_scale, dev, "fp8_scale");
  TORCH_CHECK(fp8_scale.scalar_type() == torch::kFloat32 && fp8_scale.numel() >= 1, "fp8_scale must be fp32");

  check_cuda_contiguous(fp8_amax, "fp8_amax");
  check_same_device(fp8_amax, dev, "fp8_amax");
  TORCH_CHECK(fp8_amax.scalar_type() == torch::kFloat32 && fp8_amax.numel() >= 1, "fp8_amax must be fp32");

  const bool weight_is_fp32 = check_f32_or_bf16_contig(weight, dev, "weight");
  TORCH_CHECK(weight.sizes() == torch::IntArrayRef({C, 4}), "weight must have shape [C, 4]");

  const __nv_bfloat16* pre_ptr = nullptr;
  int64_t pre_stride_b = 0;
  int64_t pre_stride_t = 0;
  if (prefix.has_value() && prefix->defined()) {
    check_bf16_3d_last_contig(*prefix, "prefix");
    check_same_device(*prefix, dev, "prefix");
    TORCH_CHECK(prefix->sizes() == torch::IntArrayRef({B, 3, C}), "prefix must have shape [B, 3, C]");
    pre_ptr = reinterpret_cast<const __nv_bfloat16*>(prefix->data_ptr<at::BFloat16>());
    pre_stride_b = prefix->stride(0);
    pre_stride_t = prefix->stride(1);
  }

  const void* bias_ptr = nullptr;
  bool bias_is_fp32 = true;
  if (bias.has_value() && bias->defined()) {
    bias_is_fp32 = check_f32_or_bf16_contig(*bias, dev, "bias");
    TORCH_CHECK(bias->numel() == C, "bias must have C elements");
    bias_ptr = bias->data_ptr();
  } else {
    TORCH_CHECK(!need_db, "need_db=true requires bias tensor");
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

  torch::Tensor dw_f32 =
      need_dw ? torch::zeros({C, 4}, x.options().dtype(torch::kFloat32))
              : torch::empty({0}, x.options().dtype(torch::kFloat32));
  torch::Tensor db_f32 =
      need_db ? torch::zeros({C}, x.options().dtype(torch::kFloat32))
              : torch::empty({0}, x.options().dtype(torch::kFloat32));

  gdn2_cuda::launch_conv_silu_l2norm_w4_bwd_e5m2(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      pre_ptr,
      weight.data_ptr(),
      weight_is_fp32,
      bias_ptr,
      bias_is_fp32,
      reinterpret_cast<const __nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
      static_cast<uint8_t*>(dx_row_u8.data_ptr()),
      dx_col_ptr,
      fp8_scale.data_ptr<float>(),
      fp8_amax.data_ptr<float>(),
      need_dw ? dw_f32.data_ptr<float>() : nullptr,
      need_db ? db_f32.data_ptr<float>() : nullptr,
      x.stride(0),
      x.stride(1),
      pre_stride_b,
      pre_stride_t,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(C),
      static_cast<int>(num_heads),
      static_cast<int>(num_v_heads),
      static_cast<int>(head_k_dim),
      static_cast<int>(head_v_dim),
      static_cast<float>(eps),
      stream);

  return {dw_f32, db_f32};
}

std::vector<torch::Tensor> gdn2_wy_intra_gate_bwd_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& w_gate,
    const torch::Tensor& g_org,
    const torch::Tensor& Akk,
    const torch::Tensor& h,
    const torch::Tensor& do_tensor,
    const torch::Tensor& dh,
    const torch::Tensor& dv,
    const torch::Tensor& A_log,
    const c10::optional<torch::Tensor>& dt_bias,
    double scale,
    bool use_lower_bound,
    double lower_bound,
    double b_scale,
    bool fuse_bw_sigmoid,
    bool fuse_w_sigmoid) {
  check_bf16_nd(q, 4, "q");
  const auto dev = q.device();
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t K = q.size(3);
  const int64_t V = v.size(3);
  const int64_t NT = (T + 63) / 64;

  TORCH_CHECK(B > 0 && T > 0 && H > 0, "B, T, H must be > 0");
  TORCH_CHECK(K == 64 || K == 32, "K must be 64 or 32, got ", K);
  TORCH_CHECK(V >= 32 && (V % 32 == 0), "V must be a positive multiple of 32, got ", V);

  check_bf16_nd(k, 4, "k");
  check_bf16_nd(v, 4, "v");
  check_bf16_nd(b, 4, "b");
  check_bf16_nd(w_gate, 4, "w_gate");
  check_bf16_nd(g_org, 4, "g_org");
  check_bf16_nd(Akk, 4, "Akk");
  check_bf16_nd(do_tensor, 4, "do");
  check_bf16_nd(dv, 4, "dv");
  check_cuda_contiguous(h, "h");
  check_cuda_contiguous(dh, "dh");
  TORCH_CHECK(h.scalar_type() == torch::kBFloat16 && dh.scalar_type() == torch::kBFloat16, "h/dh must be bf16");

  for (const auto& t : {k, v, b, w_gate, g_org, Akk, h, do_tensor, dh, dv}) {
    check_same_device(t, dev, "input");
  }
  TORCH_CHECK(k.sizes() == torch::IntArrayRef({B, T, H, K}), "k shape mismatch");
  TORCH_CHECK(b.sizes() == torch::IntArrayRef({B, T, H, K}), "b shape mismatch");
  TORCH_CHECK(g_org.sizes() == torch::IntArrayRef({B, T, H, K}), "g_org shape mismatch");
  TORCH_CHECK(Akk.sizes() == torch::IntArrayRef({B, T, H, 64}), "Akk shape mismatch");
  TORCH_CHECK(v.sizes() == torch::IntArrayRef({B, T, H, V}), "v shape mismatch");
  TORCH_CHECK(w_gate.sizes() == torch::IntArrayRef({B, T, H, V}), "w_gate shape mismatch");
  TORCH_CHECK(do_tensor.sizes() == torch::IntArrayRef({B, T, H, V}), "do shape mismatch");
  TORCH_CHECK(dv.sizes() == torch::IntArrayRef({B, T, H, V}), "dv shape mismatch");
  TORCH_CHECK(h.numel() == B * NT * H * K * V && dh.numel() == B * NT * H * K * V, "h/dh numel mismatch");

  const bool a_log_is_fp32 = check_f32_or_bf16_contig(A_log, dev, "A_log");
  TORCH_CHECK(A_log.numel() == H, "A_log numel mismatch");

  const void* bias_ptr = nullptr;
  bool dt_bias_is_fp32 = true;
  const bool has_bias = dt_bias.has_value() && dt_bias->defined();
  if (has_bias) {
    dt_bias_is_fp32 = check_f32_or_bf16_contig(*dt_bias, dev, "dt_bias");
    TORCH_CHECK(dt_bias->numel() == H * K, "dt_bias numel mismatch");
    bias_ptr = dt_bias->data_ptr();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();

  auto dv2 = torch::empty_like(v);
  auto dw = torch::empty_like(w_gate);
  auto dq2 = torch::empty_like(q);
  auto dk2 = torch::empty_like(k);
  auto db2 = torch::empty_like(b);
  auto dg_out = torch::empty_like(g_org);
  auto dA_log_f32 = torch::zeros({H}, q.options().dtype(torch::kFloat32));
  auto dt_bias_f32 =
      has_bias ? torch::zeros({H * K}, q.options().dtype(torch::kFloat32))
               : torch::empty({0}, q.options().dtype(torch::kFloat32));

  gdn2_cuda::launch_wy_intra_gate_bwd(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(g_org.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(Akk.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(do_tensor.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
      A_log.data_ptr(),
      a_log_is_fp32,
      bias_ptr,
      dt_bias_is_fp32,
      reinterpret_cast<__nv_bfloat16*>(dv2.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dq2.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dk2.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(db2.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dg_out.data_ptr<at::BFloat16>()),
      dA_log_f32.data_ptr<float>(),
      has_bias ? dt_bias_f32.data_ptr<float>() : nullptr,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(H),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<float>(scale),
      use_lower_bound,
      static_cast<float>(lower_bound),
      static_cast<float>(b_scale),
      fuse_bw_sigmoid,
      fuse_w_sigmoid,
      stream);

  return {dv2, dw, dq2, dk2, db2, dg_out, dA_log_f32, dt_bias_f32};
}

std::vector<torch::Tensor> gdn2_bwd_dhu_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& gk,
    const torch::Tensor& do_tensor,
    const c10::optional<torch::Tensor>& A,
    const c10::optional<torch::Tensor>& dv,
    const c10::optional<torch::Tensor>& h0,
    const c10::optional<torch::Tensor>& dht,
    double scale,
    bool gk_is_last_only) {
  check_bf16_nd(q, 4, "q");
  const auto dev = q.device();
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t K = q.size(3);

  check_bf16_nd(w, 4, "w");
  check_same_device(w, dev, "w");
  check_bf16_nd(do_tensor, 4, "do");
  check_same_device(do_tensor, dev, "do");
  const int64_t HV = w.size(2);
  const int64_t V = do_tensor.size(3);
  const int64_t NT = (T + 63) / 64;

  TORCH_CHECK(B > 0 && T > 0 && H > 0 && HV > 0, "B, T, H, HV must be > 0");
  TORCH_CHECK(HV >= H && (HV % H == 0), "HV must be a positive multiple of H");
  TORCH_CHECK(K == 64 || K == 32, "K must be 64 or 32, got ", K);
  TORCH_CHECK(V >= 16 && (V % 16 == 0), "V must be a positive multiple of 16, got ", V);
  TORCH_CHECK(std::isfinite(scale), "scale must be finite");

  check_bf16_nd(k, 4, "k");
  check_same_device(k, dev, "k");
  TORCH_CHECK(k.sizes() == torch::IntArrayRef({B, T, H, K}), "k shape mismatch");
  TORCH_CHECK(w.sizes() == torch::IntArrayRef({B, T, HV, K}), "w shape mismatch");
  TORCH_CHECK(do_tensor.sizes() == torch::IntArrayRef({B, T, HV, V}), "do shape mismatch");

  const bool gk_is_fp32 = check_f32_or_bf16_contig(gk, dev, "gk");
  TORCH_CHECK(gk.dim() == 4, "gk must be 4D");
  if (gk_is_last_only) {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, NT, HV, K}), "gk (last_only) shape mismatch");
  } else {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, T, HV, K}), "gk shape mismatch");
  }

  const bool has_A = A.has_value() && A->defined();
  const bool has_dv = dv.has_value() && dv->defined();
  TORCH_CHECK(has_A != has_dv, "bwd_dhu requires exactly one of A (with dv=None) or dv (with A=None)");
  const __nv_bfloat16* A_ptr = nullptr;
  const __nv_bfloat16* dv_ptr = nullptr;
  if (has_A) {
    check_bf16_nd(*A, 4, "A");
    check_same_device(*A, dev, "A");
    TORCH_CHECK(A->sizes() == torch::IntArrayRef({B, T, HV, 64}), "A shape mismatch");
    A_ptr = reinterpret_cast<const __nv_bfloat16*>(A->data_ptr<at::BFloat16>());
  } else {
    check_bf16_nd(*dv, 4, "dv");
    check_same_device(*dv, dev, "dv");
    TORCH_CHECK(dv->sizes() == torch::IntArrayRef({B, T, HV, V}), "dv shape mismatch");
    dv_ptr = reinterpret_cast<const __nv_bfloat16*>(dv->data_ptr<at::BFloat16>());
  }

  const void* dht_ptr = nullptr;
  bool dht_is_fp32 = true;
  if (dht.has_value() && dht->defined()) {
    dht_is_fp32 = check_f32_or_bf16_contig(*dht, dev, "dht");
    TORCH_CHECK(dht->sizes() == torch::IntArrayRef({B, HV, K, V}), "dht shape mismatch");
    dht_ptr = dht->data_ptr();
  }

  const bool has_h0 = h0.has_value() && h0->defined();
  if (has_h0) {
    check_f32_or_bf16_contig(*h0, dev, "h0");
    TORCH_CHECK(h0->sizes() == torch::IntArrayRef({B, HV, K, V}), "h0 shape mismatch");
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();

  auto dh = torch::empty({B, NT, HV, K, V}, q.options());
  auto dv2 = torch::empty({B, T, HV, V}, q.options());
  auto dh0 = has_h0
      ? torch::empty({B, HV, K, V}, q.options().dtype(torch::kFloat32))
      : torch::empty({0}, q.options().dtype(torch::kFloat32));

  gdn2_cuda::launch_bwd_dhu(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      gk.data_ptr(),
      gk_is_fp32,
      reinterpret_cast<const __nv_bfloat16*>(do_tensor.data_ptr<at::BFloat16>()),
      A_ptr,
      dv_ptr,
      dht_ptr,
      dht_is_fp32,
      reinterpret_cast<__nv_bfloat16*>(dh.data_ptr<at::BFloat16>()),
      has_h0 ? dh0.data_ptr<float>() : nullptr,
      reinterpret_cast<__nv_bfloat16*>(dv2.data_ptr<at::BFloat16>()),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(H),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<float>(scale),
      gk_is_last_only,
      stream);

  return {dh, dh0, dv2};
}

namespace {

void parse_3d_or_4d_hv_v(
    const torch::Tensor& t,
    const char* name,
    int64_t& M_out,
    int64_t& HV_out,
    int64_t& V_out,
    int64_t& sm_out,
    int64_t& sh_out) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must be bfloat16");
  TORCH_CHECK(t.dim() == 3 || t.dim() == 4, name, " must be 3D or 4D");
  if (t.dim() == 4) {
    const int64_t B = t.size(0);
    const int64_t T = t.size(1);
    HV_out = t.size(2);
    V_out = t.size(3);
    M_out = B * T;
    TORCH_CHECK(t.stride(3) == 1, name, " stride(-1) must be 1");
    TORCH_CHECK(t.stride(1) >= 0 && t.stride(2) >= 0, name, " strides must be non-negative");
    TORCH_CHECK(B == 1 || t.stride(0) == T * t.stride(1), name, " 4D tensor must have contiguous B*T");
    sm_out = t.stride(1);
    sh_out = t.stride(2);
  } else {
    M_out = t.size(0);
    HV_out = t.size(1);
    V_out = t.size(2);
    TORCH_CHECK(t.stride(2) == 1, name, " stride(-1) must be 1");
    TORCH_CHECK(t.stride(0) >= 0 && t.stride(1) >= 0, name, " strides must be non-negative");
    sm_out = t.stride(0);
    sh_out = t.stride(1);
  }
}

void parse_2d_or_3d_m_r(
    const torch::Tensor& t,
    const char* name,
    int64_t expected_M,
    int64_t& R_out,
    int64_t& sm_out) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must be bfloat16");
  TORCH_CHECK(t.dim() == 2 || t.dim() == 3, name, " must be 2D or 3D");
  if (t.dim() == 3) {
    const int64_t B = t.size(0);
    const int64_t T = t.size(1);
    R_out = t.size(2);
    TORCH_CHECK(B * T == expected_M, name, " B*T mismatch");
    TORCH_CHECK(t.stride(2) == 1 && t.stride(1) >= R_out, name, " invalid last/row stride");
    TORCH_CHECK(B == 1 || t.stride(0) == T * t.stride(1), name, " 3D tensor must have uniform B*T stride");
    sm_out = t.stride(1);
  } else {
    R_out = t.size(1);
    TORCH_CHECK(t.size(0) == expected_M, name, " M mismatch");
    TORCH_CHECK(t.stride(1) == 1 && t.stride(0) >= R_out, name, " invalid stride");
    sm_out = t.stride(0);
  }
}

}  // namespace

std::vector<torch::Tensor> gdn2_rmsnorm_gate_lowrank_bwd_cuda(
    const torch::Tensor& do_tensor,
    const torch::Tensor& o_pre,
    const torch::Tensor& g0,
    const torch::Tensor& gw,
    const c10::optional<torch::Tensor>& gb,
    const torch::Tensor& norm_weight,
    const torch::Tensor& rstd,
    const c10::optional<torch::Tensor>& dg0_out,
    const c10::optional<torch::Tensor>& d_norm_weight_out,
    const c10::optional<torch::Tensor>& dg_w_out,
    const c10::optional<torch::Tensor>& dg_b_out,
    bool need_dg0,
    bool need_nw,
    bool need_dgw,
    bool need_dgb,
    bool accum_wgrad_inplace,
    bool accum_bgrad_inplace,
    int64_t g_split) {
  int64_t M = 0, HV = 0, V = 0, sdo_m = 0, sdo_h = 0;
  parse_3d_or_4d_hv_v(do_tensor, "do_tensor", M, HV, V, sdo_m, sdo_h);
  const auto dev = do_tensor.device();

  int64_t Mo = 0, HVo = 0, Vo = 0, so_m = 0, so_h = 0;
  parse_3d_or_4d_hv_v(o_pre, "o_pre", Mo, HVo, Vo, so_m, so_h);
  check_same_device(o_pre, dev, "o_pre");
  TORCH_CHECK(Mo == M && HVo == HV && Vo == V, "o_pre shape mismatch");

  TORCH_CHECK(M > 0 && HV > 0, "M and HV must be > 0");
  TORCH_CHECK(V > 0 && V <= 128 && (V % 16) == 0, "V must be in (0, 128] and divisible by 16");

  int64_t R = 0, sg0_m = 0;
  parse_2d_or_3d_m_r(g0, "g0", M, R, sg0_m);
  check_same_device(g0, dev, "g0");
  TORCH_CHECK(R > 0 && R <= 256 && (R % 16) == 0, "R must be in (0, 256] and divisible by 16");

  TORCH_CHECK(gw.is_cuda(), "gw must be CUDA");
  check_same_device(gw, dev, "gw");
  TORCH_CHECK(gw.scalar_type() == torch::kBFloat16, "gw must be bfloat16");
  TORCH_CHECK(gw.dim() == 2 || gw.dim() == 3, "gw must be 2D or 3D");
  int64_t sgw_row = 0;
  if (gw.dim() == 2) {
    TORCH_CHECK(gw.size(0) == HV * V && gw.size(1) == R, "gw shape mismatch");
    TORCH_CHECK(gw.stride(1) == 1 && gw.stride(0) >= R, "gw stride invalid");
    sgw_row = gw.stride(0);
  } else {
    TORCH_CHECK(gw.size(0) == HV && gw.size(1) == V && gw.size(2) == R, "gw shape mismatch");
    TORCH_CHECK(gw.stride(2) == 1 && gw.stride(1) >= R && gw.stride(0) == V * gw.stride(1), "gw 3D stride invalid");
    sgw_row = gw.stride(1);
  }

  const __nv_bfloat16* gb_ptr = nullptr;
  const bool has_gb = gb.has_value() && gb->defined();
  if (has_gb) {
    check_cuda_contiguous(*gb, "gb");
    check_same_device(*gb, dev, "gb");
    TORCH_CHECK(gb->scalar_type() == torch::kBFloat16, "gb must be bfloat16");
    TORCH_CHECK(gb->numel() == HV * V, "gb numel mismatch");
    gb_ptr = reinterpret_cast<const __nv_bfloat16*>(gb->data_ptr<at::BFloat16>());
  } else {
    TORCH_CHECK(!need_dgb, "need_dgb=true requires gb");
  }

  const bool norm_w_is_fp32 = check_f32_or_bf16_contig(norm_weight, dev, "norm_weight");
  TORCH_CHECK(norm_weight.numel() == V, "norm_weight numel mismatch");

  TORCH_CHECK(rstd.is_cuda(), "rstd must be CUDA");
  check_same_device(rstd, dev, "rstd");
  TORCH_CHECK(rstd.scalar_type() == torch::kFloat32, "rstd must be float32");
  int64_t srstd_m = 0;
  if (rstd.dim() == 1) {
    TORCH_CHECK(rstd.is_contiguous() && rstd.numel() == M * HV, "rstd 1D mismatch");
    srstd_m = HV;
  } else if (rstd.dim() == 2) {
    TORCH_CHECK(rstd.size(0) == M && rstd.size(1) == HV && rstd.stride(1) == 1 && rstd.stride(0) >= HV, "rstd 2D mismatch");
    srstd_m = rstd.stride(0);
  } else {
    TORCH_CHECK(rstd.dim() == 3, "rstd must be 1D, 2D, or 3D");
    const int64_t Br = rstd.size(0);
    const int64_t Tr = rstd.size(1);
    TORCH_CHECK(Br * Tr == M && rstd.size(2) == HV && rstd.stride(2) == 1 && rstd.stride(1) >= HV, "rstd 3D mismatch");
    TORCH_CHECK(Br == 1 || rstd.stride(0) == Tr * rstd.stride(1), "rstd 3D stride invalid");
    srstd_m = rstd.stride(1);
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(do_tensor.get_device()).stream();

  torch::Tensor do_core = (do_tensor.dim() == 4)
      ? torch::empty({do_tensor.size(0), do_tensor.size(1), HV, V}, do_tensor.options())
      : torch::empty({M, HV, V}, do_tensor.options());
  const int64_t sdoc_m = HV * V;
  const int64_t sdoc_h = V;

  torch::Tensor dg0_res;
  __nv_bfloat16* dg0_ptr = nullptr;
  int64_t sdg0_m = R;
  if (need_dg0) {
    if (dg0_out.has_value() && dg0_out->defined()) {
      int64_t Rd = 0;
      parse_2d_or_3d_m_r(*dg0_out, "dg0_out", M, Rd, sdg0_m);
      check_same_device(*dg0_out, dev, "dg0_out");
      TORCH_CHECK(Rd == R, "dg0_out R mismatch");
      dg0_res = *dg0_out;
    } else {
      dg0_res = (g0.dim() == 3)
          ? torch::empty({g0.size(0), g0.size(1), R}, g0.options())
          : torch::empty({M, R}, g0.options());
      sdg0_m = R;
    }
    dg0_ptr = reinterpret_cast<__nv_bfloat16*>(dg0_res.data_ptr<at::BFloat16>());
  } else {
    dg0_res = torch::empty({0}, g0.options());
  }

  torch::Tensor d_nw_res;
  void* d_nw_ptr = nullptr;
  if (need_nw) {
    if (d_norm_weight_out.has_value() && d_norm_weight_out->defined()) {
      check_cuda_contiguous(*d_norm_weight_out, "d_norm_weight_out");
      check_same_device(*d_norm_weight_out, dev, "d_norm_weight_out");
      TORCH_CHECK(d_norm_weight_out->scalar_type() == norm_weight.scalar_type(), "d_norm_weight_out dtype mismatch");
      TORCH_CHECK(d_norm_weight_out->numel() == V, "d_norm_weight_out numel mismatch");
      d_nw_res = *d_norm_weight_out;
    } else {
      d_nw_res = torch::empty({V}, norm_weight.options());
    }
    d_nw_ptr = d_nw_res.data_ptr();
  } else {
    d_nw_res = torch::empty({0}, norm_weight.options());
  }

  torch::Tensor dg_w_res;
  void* dg_w_ptr = nullptr;
  bool dgw_is_fp32 = false;
  int64_t sdgw_row = R;
  if (need_dgw) {
    if (dg_w_out.has_value() && dg_w_out->defined()) {
      TORCH_CHECK(dg_w_out->is_cuda(), "dg_w_out must be CUDA");
      check_same_device(*dg_w_out, dev, "dg_w_out");
      TORCH_CHECK(
          dg_w_out->scalar_type() == torch::kFloat32 || dg_w_out->scalar_type() == torch::kBFloat16,
          "dg_w_out must be float32 or bfloat16");
      dgw_is_fp32 = (dg_w_out->scalar_type() == torch::kFloat32);
      if (dg_w_out->dim() == 2) {
        TORCH_CHECK(dg_w_out->size(0) == HV * V && dg_w_out->size(1) == R, "dg_w_out shape mismatch");
        TORCH_CHECK(dg_w_out->stride(1) == 1 && dg_w_out->stride(0) >= R, "dg_w_out stride invalid");
        sdgw_row = dg_w_out->stride(0);
      } else {
        TORCH_CHECK(dg_w_out->dim() == 3 && dg_w_out->size(0) == HV && dg_w_out->size(1) == V && dg_w_out->size(2) == R, "dg_w_out shape mismatch");
        TORCH_CHECK(dg_w_out->stride(2) == 1 && dg_w_out->stride(1) >= R && dg_w_out->stride(0) == V * dg_w_out->stride(1), "dg_w_out 3D stride invalid");
        sdgw_row = dg_w_out->stride(1);
      }
      dg_w_res = *dg_w_out;
    } else {
      TORCH_CHECK(!accum_wgrad_inplace, "accum_wgrad_inplace=true requires dg_w_out");
      dg_w_res = torch::empty({HV * V, R}, gw.options());
      dgw_is_fp32 = (dg_w_res.scalar_type() == torch::kFloat32);
      sdgw_row = R;
    }
    dg_w_ptr = dg_w_res.data_ptr();
  } else {
    dg_w_res = torch::empty({0}, gw.options());
  }

  torch::Tensor dg_b_res;
  void* dg_b_ptr = nullptr;
  bool dgb_is_fp32 = false;
  if (need_dgb) {
    if (dg_b_out.has_value() && dg_b_out->defined()) {
      dgb_is_fp32 = check_f32_or_bf16_contig(*dg_b_out, dev, "dg_b_out");
      TORCH_CHECK(dg_b_out->numel() == HV * V, "dg_b_out numel mismatch");
      dg_b_res = *dg_b_out;
    } else {
      TORCH_CHECK(!accum_bgrad_inplace, "accum_bgrad_inplace=true requires dg_b_out");
      dg_b_res = torch::empty({HV * V}, gb->options());
      dgb_is_fp32 = (dg_b_res.scalar_type() == torch::kFloat32);
    }
    dg_b_ptr = dg_b_res.data_ptr();
  } else {
    dg_b_res = torch::empty({0}, do_tensor.options());
  }

  const int64_t NT_m = (M + 31) / 32;
  const int eff_g_split = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(16, (g_split > 0) ? g_split : 16)));
  const int64_t nw_partial_rows = std::max<int64_t>(NT_m, static_cast<int64_t>(eff_g_split) * HV);
  torch::Tensor partial_nw = need_nw
      ? torch::empty({nw_partial_rows, V}, do_tensor.options().dtype(torch::kFloat32))
      : torch::empty({0}, do_tensor.options().dtype(torch::kFloat32));
  torch::Tensor partial_dgw = need_dgw
      ? torch::empty({eff_g_split, HV * V, R}, do_tensor.options().dtype(torch::kFloat32))
      : torch::empty({0}, do_tensor.options().dtype(torch::kFloat32));
  torch::Tensor partial_dgb = need_dgb
      ? torch::empty({eff_g_split, HV * V}, do_tensor.options().dtype(torch::kFloat32))
      : torch::empty({0}, do_tensor.options().dtype(torch::kFloat32));

  gdn2_cuda::launch_rmsnorm_gate_lowrank_bwd(
      reinterpret_cast<const __nv_bfloat16*>(do_tensor.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(o_pre.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(g0.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(gw.data_ptr<at::BFloat16>()),
      gb_ptr,
      norm_weight.data_ptr(),
      norm_w_is_fp32,
      rstd.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(do_core.data_ptr<at::BFloat16>()),
      dg0_ptr,
      d_nw_ptr,
      dg_w_ptr,
      dgw_is_fp32,
      dg_b_ptr,
      dgb_is_fp32,
      accum_wgrad_inplace,
      accum_bgrad_inplace,
      need_nw ? partial_nw.data_ptr<float>() : nullptr,
      need_dgw ? partial_dgw.data_ptr<float>() : nullptr,
      need_dgb ? partial_dgb.data_ptr<float>() : nullptr,
      sdo_m,
      sdo_h,
      so_m,
      so_h,
      sg0_m,
      sgw_row,
      srstd_m,
      sdoc_m,
      sdoc_h,
      sdg0_m,
      sdgw_row,
      static_cast<int>(M),
      static_cast<int>(HV),
      static_cast<int>(V),
      static_cast<int>(R),
      eff_g_split,
      stream);

  return {do_core, dg0_res, d_nw_res, dg_w_res, dg_b_res};
}

std::vector<torch::Tensor> gdn2_conv_lowrank_intra_wy_fwd_cuda(
    const torch::Tensor& qkv_raw,
    const c10::optional<torch::Tensor>& conv_prefix,
    const torch::Tensor& conv_weight,
    const c10::optional<torch::Tensor>& conv_bias,
    const torch::Tensor& f0,
    const torch::Tensor& fw,
    const torch::Tensor& b0,
    const torch::Tensor& bw,
    const torch::Tensor& w0,
    const torch::Tensor& ww,
    const torch::Tensor& A_log,
    const c10::optional<torch::Tensor>& dt_bias,
    int64_t num_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double eps,
    double scale,
    bool use_lower_bound,
    double lower_bound,
    double b_scale,
    bool use_bw_sigmoid,
    bool use_w_sigmoid,
    bool beta_guard,
    double beta_guard_margin,
    bool beta_guard_b_is_logits,
    bool save_qkv,
    bool store_akk,
    bool save_b_guarded) {
  check_bf16_3d_last_contig(qkv_raw, "qkv_raw");
  const auto dev = qkv_raw.device();
  const int64_t B = qkv_raw.size(0);
  const int64_t T = qkv_raw.size(1);
  const int64_t C = qkv_raw.size(2);
  const int64_t NT = (T + 63) / 64;
  const int64_t H = num_heads;
  const int64_t HV = num_v_heads;
  const int64_t K = head_k_dim;
  const int64_t V = head_v_dim;

  TORCH_CHECK(B > 0 && T > 0 && H > 0 && HV >= H && (HV % H) == 0, "Invalid B/T/H/HV");
  TORCH_CHECK(K > 0 && K <= 64 && (K % 8) == 0, "head_k_dim must be in (0, 64] and divisible by 8");
  TORCH_CHECK(V > 0 && (V % 8) == 0, "head_v_dim must be positive and divisible by 8");
  TORCH_CHECK(C == 2 * H * K + HV * V, "qkv_raw C must equal 2*H*K + HV*V");
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be positive and finite");
  TORCH_CHECK(std::isfinite(scale), "scale must be finite");

  const __nv_bfloat16* pre_ptr = nullptr;
  int64_t sp_b = 0, sp_t = 0;
  if (conv_prefix.has_value() && conv_prefix->defined()) {
    check_bf16_3d_last_contig(*conv_prefix, "conv_prefix");
    check_same_device(*conv_prefix, dev, "conv_prefix");
    TORCH_CHECK(conv_prefix->sizes() == torch::IntArrayRef({B, 3, C}), "conv_prefix must have shape [B, 3, C]");
    pre_ptr = reinterpret_cast<const __nv_bfloat16*>(conv_prefix->data_ptr<at::BFloat16>());
    sp_b = conv_prefix->stride(0);
    sp_t = conv_prefix->stride(1);
  }

  torch::Tensor cw_2d = (conv_weight.dim() == 3 && conv_weight.size(1) == 1) ? conv_weight.squeeze(1) : conv_weight;
  const bool conv_weight_is_fp32 = check_f32_or_bf16_contig(cw_2d, dev, "conv_weight");
  TORCH_CHECK(cw_2d.dim() == 2 && cw_2d.size(0) == C && cw_2d.size(1) == 4, "conv_weight must be [C, 4] or [C, 1, 4]");

  const void* cb_ptr = nullptr;
  bool conv_bias_is_fp32 = true;
  if (conv_bias.has_value() && conv_bias->defined()) {
    conv_bias_is_fp32 = check_f32_or_bf16_contig(*conv_bias, dev, "conv_bias");
    TORCH_CHECK(conv_bias->numel() == C, "conv_bias must have C elements");
    cb_ptr = conv_bias->data_ptr();
  }

  auto check_gate_lowrank = [&](const torch::Tensor& g_base, const torch::Tensor& g_w, int64_t expected_rows, const char* bname, const char* wname, int64_t& R_out, int64_t& sb_out, int64_t& st_out, int64_t& ws_out) {
    check_bf16_3d_last_contig(g_base, bname);
    check_same_device(g_base, dev, bname);
    TORCH_CHECK(g_base.size(0) == B && g_base.size(1) == T, bname, " B/T mismatch");
    R_out = g_base.size(2);
    TORCH_CHECK(R_out > 0 && R_out <= 256, bname, " rank must be in (0, 256]");
    sb_out = g_base.stride(0);
    st_out = g_base.stride(1);

    TORCH_CHECK(g_w.is_cuda() && g_w.scalar_type() == torch::kBFloat16 && g_w.dim() == 2, wname, " must be 2D CUDA bfloat16");
    check_same_device(g_w, dev, wname);
    TORCH_CHECK(g_w.size(0) == expected_rows && g_w.size(1) == R_out, wname, " shape mismatch");
    TORCH_CHECK(g_w.stride(1) == 1 && g_w.stride(0) >= R_out, wname, " stride invalid");
    ws_out = g_w.stride(0);
  };

  int64_t R_f = 0, sf_b = 0, sf_t = 0, fw_stride = 0;
  int64_t R_b = 0, sb_b = 0, sb_t = 0, bw_stride = 0;
  int64_t R_w = 0, sw_b = 0, sw_t = 0, ww_stride = 0;
  check_gate_lowrank(f0, fw, H * K, "f0", "fw", R_f, sf_b, sf_t, fw_stride);
  check_gate_lowrank(b0, bw, H * K, "b0", "bw", R_b, sb_b, sb_t, bw_stride);
  check_gate_lowrank(w0, ww, HV * V, "w0", "ww", R_w, sw_b, sw_t, ww_stride);

  const bool a_log_is_fp32 = check_f32_or_bf16_contig(A_log, dev, "A_log");
  TORCH_CHECK(A_log.numel() == H, "A_log numel mismatch");

  const void* dt_bias_ptr = nullptr;
  bool dt_bias_is_fp32 = true;
  if (dt_bias.has_value() && dt_bias->defined()) {
    dt_bias_is_fp32 = check_f32_or_bf16_contig(*dt_bias, dev, "dt_bias");
    TORCH_CHECK(dt_bias->numel() == H * K, "dt_bias numel mismatch");
    dt_bias_ptr = dt_bias->data_ptr();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(qkv_raw.get_device()).stream();

  auto Aqk_out = torch::empty({B, T, HV, 64}, qkv_raw.options());
  auto Akk_out = store_akk ? torch::empty({B, T, HV, 64}, qkv_raw.options()) : torch::empty({0}, qkv_raw.options());
  auto w_wy_out = torch::empty({B, T, HV, K}, qkv_raw.options());
  auto u_wy_out = torch::empty({B, T, HV, V}, qkv_raw.options());
  auto qg_out = torch::empty({B, T, HV, K}, qkv_raw.options());
  auto kg_out = torch::empty({B, T, HV, K}, qkv_raw.options());
  auto g_last_out = torch::empty({B, NT, HV, K}, qkv_raw.options().dtype(torch::kFloat32));
  auto q_out = save_qkv ? torch::empty({B, T, H, K}, qkv_raw.options()) : torch::empty({0}, qkv_raw.options());
  auto k_out = save_qkv ? torch::empty({B, T, H, K}, qkv_raw.options()) : torch::empty({0}, qkv_raw.options());
  auto v_out = save_qkv ? torch::empty({B, T, HV, V}, qkv_raw.options()) : torch::empty({0}, qkv_raw.options());
  const bool eff_save_bg = beta_guard && save_b_guarded;
  auto b_guarded_out = eff_save_bg ? torch::empty({B, T, H, K}, qkv_raw.options()) : torch::empty({0}, qkv_raw.options());

  gdn2_cuda::launch_conv_lowrank_intra_wy_fwd(
      reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
      pre_ptr,
      cw_2d.data_ptr(),
      conv_weight_is_fp32,
      cb_ptr,
      conv_bias_is_fp32,
      reinterpret_cast<const __nv_bfloat16*>(f0.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(fw.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(b0.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(bw.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w0.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(ww.data_ptr<at::BFloat16>()),
      A_log.data_ptr(),
      a_log_is_fp32,
      dt_bias_ptr,
      dt_bias_is_fp32,
      reinterpret_cast<__nv_bfloat16*>(Aqk_out.data_ptr<at::BFloat16>()),
      store_akk ? reinterpret_cast<__nv_bfloat16*>(Akk_out.data_ptr<at::BFloat16>()) : nullptr,
      reinterpret_cast<__nv_bfloat16*>(w_wy_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(u_wy_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(qg_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(kg_out.data_ptr<at::BFloat16>()),
      g_last_out.data_ptr<float>(),
      save_qkv ? reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>()) : nullptr,
      save_qkv ? reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>()) : nullptr,
      save_qkv ? reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr<at::BFloat16>()) : nullptr,
      eff_save_bg ? reinterpret_cast<__nv_bfloat16*>(b_guarded_out.data_ptr<at::BFloat16>()) : nullptr,
      qkv_raw.stride(0),
      qkv_raw.stride(1),
      sp_b,
      sp_t,
      sf_b,
      sf_t,
      sb_b,
      sb_t,
      sw_b,
      sw_t,
      fw_stride,
      bw_stride,
      ww_stride,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(H),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<int>(R_f),
      static_cast<int>(R_b),
      static_cast<int>(R_w),
      static_cast<float>(eps),
      static_cast<float>(scale),
      use_lower_bound,
      static_cast<float>(lower_bound),
      static_cast<float>(b_scale),
      use_bw_sigmoid,
      use_w_sigmoid,
      beta_guard,
      static_cast<float>(beta_guard_margin),
      beta_guard_b_is_logits,
      save_qkv,
      store_akk,
      eff_save_bg,
      stream);

  return {
      Aqk_out, Akk_out, w_wy_out, u_wy_out, qg_out, kg_out, g_last_out,
      q_out, k_out, v_out, b_guarded_out};
}

std::vector<torch::Tensor> gdn2_recompute_gate_wy_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& w_gate,
    const torch::Tensor& Akk,
    const torch::Tensor& g_org,
    const torch::Tensor& A_log,
    const c10::optional<torch::Tensor>& dt_bias,
    bool use_lower_bound,
    double lower_bound,
    double b_scale,
    bool use_bw_sigmoid,
    bool use_w_sigmoid) {
  check_bf16_nd(q, 4, "q");
  const auto dev = q.device();
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t K = q.size(3);
  const int64_t NT = (T + 63) / 64;

  check_bf16_nd(k, 4, "k");
  check_same_device(k, dev, "k");
  TORCH_CHECK(k.sizes() == torch::IntArrayRef({B, T, H, K}), "k shape mismatch");

  check_bf16_nd(v, 4, "v");
  check_same_device(v, dev, "v");
  TORCH_CHECK(v.size(0) == B && v.size(1) == T, "v B/T mismatch");
  const int64_t HV = v.size(2);
  const int64_t V = v.size(3);

  TORCH_CHECK(B > 0 && T > 0 && H > 0 && HV >= H && (HV % H) == 0, "Invalid B/T/H/HV");
  TORCH_CHECK(K > 0 && K <= 64 && (K % 8) == 0, "K must be in (0, 64] and divisible by 8");
  TORCH_CHECK(V > 0 && (V % 8) == 0, "V must be positive and divisible by 8");

  auto check_4d_head_contig = [&](const torch::Tensor& t, int64_t heads, int64_t dim, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == 4, name, " must be 4D CUDA bfloat16");
    check_same_device(t, dev, name);
    TORCH_CHECK(t.sizes() == torch::IntArrayRef({B, T, heads, dim}), name, " shape mismatch");
    TORCH_CHECK(t.stride(3) == 1 && t.stride(2) == dim && t.stride(1) >= heads * dim && t.stride(0) >= 0, name, " strides invalid");
  };
  check_4d_head_contig(b, H, K, "b");
  check_4d_head_contig(w_gate, HV, V, "w_gate");
  check_4d_head_contig(g_org, H, K, "g_org");

  check_bf16_nd(Akk, 4, "Akk");
  check_same_device(Akk, dev, "Akk");
  TORCH_CHECK(Akk.sizes() == torch::IntArrayRef({B, T, HV, 64}), "Akk shape mismatch");

  const bool a_log_is_fp32 = check_f32_or_bf16_contig(A_log, dev, "A_log");
  TORCH_CHECK(A_log.numel() == H, "A_log numel mismatch");

  const void* dt_bias_ptr = nullptr;
  bool dt_bias_is_fp32 = true;
  if (dt_bias.has_value() && dt_bias->defined()) {
    dt_bias_is_fp32 = check_f32_or_bf16_contig(*dt_bias, dev, "dt_bias");
    TORCH_CHECK(dt_bias->numel() == H * K, "dt_bias numel mismatch");
    dt_bias_ptr = dt_bias->data_ptr();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();

  auto w_wy_out = torch::empty({B, T, HV, K}, q.options());
  auto u_wy_out = torch::empty({B, T, HV, V}, q.options());
  auto qg_out = torch::empty({B, T, HV, K}, q.options());
  auto kg_out = torch::empty({B, T, HV, K}, q.options());
  auto g_last_out = torch::empty({B, NT, HV, K}, q.options().dtype(torch::kFloat32));

  gdn2_cuda::launch_recompute_gate_wy(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(Akk.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(g_org.data_ptr<at::BFloat16>()),
      A_log.data_ptr(),
      a_log_is_fp32,
      dt_bias_ptr,
      dt_bias_is_fp32,
      reinterpret_cast<__nv_bfloat16*>(w_wy_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(u_wy_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(qg_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(kg_out.data_ptr<at::BFloat16>()),
      g_last_out.data_ptr<float>(),
      b.stride(0),
      b.stride(1),
      w_gate.stride(0),
      w_gate.stride(1),
      g_org.stride(0),
      g_org.stride(1),
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(H),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      use_lower_bound,
      static_cast<float>(lower_bound),
      static_cast<float>(b_scale),
      use_bw_sigmoid,
      use_w_sigmoid,
      stream);

  return {w_wy_out, u_wy_out, qg_out, kg_out, g_last_out};
}

std::vector<torch::Tensor> gdn2_fwd_h_o_rmsnorm_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& w,
    const torch::Tensor& u,
    const torch::Tensor& gk,
    bool gk_is_last_only,
    const torch::Tensor& A,
    const c10::optional<torch::Tensor>& h0,
    const c10::optional<torch::Tensor>& h_init_cp,
    const c10::optional<torch::Tensor>& fwd_win_len,
    const c10::optional<torch::Tensor>& head_has_weak_fwd,
    const c10::optional<torch::Tensor>& norm_weight,
    double norm_eps,
    const c10::optional<torch::Tensor>& out_gate_full,
    const c10::optional<torch::Tensor>& g0,
    const c10::optional<torch::Tensor>& gw,
    const c10::optional<torch::Tensor>& gb,
    const c10::optional<torch::Tensor>& fp8_scale,
    const c10::optional<torch::Tensor>& fp8_amax_in,
    const c10::optional<torch::Tensor>& fp8_out_row_in,
    const c10::optional<torch::Tensor>& fp8_out_col_in,
    int64_t num_partitions,
    double scale,
    bool save_h,
    bool save_v_new,
    bool store_ht,
    bool ht_is_fp32,
    bool save_o_pre,
    bool store_rstd,
    bool store_bf16_y,
    bool store_fp8,
    bool store_fp8_col) {
  check_bf16_nd(q, 4, "q");
  const auto dev = q.device();
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t K = q.size(3);
  const int64_t NT = (T + 63) / 64;
  const int64_t M = B * T;

  check_bf16_nd(k, 4, "k");
  check_same_device(k, dev, "k");
  TORCH_CHECK(k.sizes() == torch::IntArrayRef({B, T, H, K}), "k shape mismatch");

  check_bf16_nd(w, 4, "w");
  check_same_device(w, dev, "w");
  check_bf16_nd(u, 4, "u");
  check_same_device(u, dev, "u");
  const int64_t HV = w.size(2);
  const int64_t V = u.size(3);
  TORCH_CHECK(w.sizes() == torch::IntArrayRef({B, T, HV, K}), "w shape mismatch");
  TORCH_CHECK(u.sizes() == torch::IntArrayRef({B, T, HV, V}), "u shape mismatch");

  TORCH_CHECK(B > 0 && T > 0 && H > 0 && HV >= H && (HV % H) == 0, "Invalid B/T/H/HV");
  TORCH_CHECK(K > 0 && K <= 64 && (K % 8) == 0, "K must be in (0, 64] and divisible by 8");
  TORCH_CHECK(V > 0 && V <= 128 && (V % 8) == 0, "V must be in (0, 128] and divisible by 8");
  TORCH_CHECK(num_partitions >= 1 && num_partitions <= NT, "num_partitions must be in [1, NT]");
  TORCH_CHECK(std::isfinite(scale), "scale must be finite");
  TORCH_CHECK(!(store_bf16_y && store_fp8), "Cannot store both BF16 y and FP8 y simultaneously");

  const bool gk_is_fp32 = check_f32_or_bf16_contig(gk, dev, "gk");
  TORCH_CHECK(gk.dim() == 4, "gk must be 4D");
  if (gk_is_last_only) {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, NT, HV, K}), "gk (last_only) shape mismatch");
  } else {
    TORCH_CHECK(gk.sizes() == torch::IntArrayRef({B, T, HV, K}), "gk shape mismatch");
  }

  check_bf16_nd(A, 4, "A");
  check_same_device(A, dev, "A");
  TORCH_CHECK(A.sizes() == torch::IntArrayRef({B, T, HV, 64}), "A shape mismatch");

  const void* h0_ptr = nullptr;
  bool h0_is_fp32 = true;
  if (h0.has_value() && h0->defined()) {
    h0_is_fp32 = check_f32_or_bf16_contig(*h0, dev, "h0");
    TORCH_CHECK(h0->sizes() == torch::IntArrayRef({B, HV, K, V}), "h0 shape mismatch");
    h0_ptr = h0->data_ptr();
  }

  const float* h_init_cp_ptr = nullptr;
  const int16_t* fwd_win_ptr = nullptr;
  const uint8_t* weak_fwd_ptr = nullptr;
  if (num_partitions >= 2) {
    TORCH_CHECK(h_init_cp.has_value() && h_init_cp->defined(), "CP mode (P>=2) requires h_init_cp");
    check_cuda_contiguous(*h_init_cp, "h_init_cp");
    check_same_device(*h_init_cp, dev, "h_init_cp");
    TORCH_CHECK(h_init_cp->scalar_type() == torch::kFloat32, "h_init_cp must be float32");
    TORCH_CHECK(h_init_cp->sizes() == torch::IntArrayRef({B, num_partitions, HV, K, V}), "h_init_cp shape mismatch");
    h_init_cp_ptr = h_init_cp->data_ptr<float>();

    TORCH_CHECK(fwd_win_len.has_value() && fwd_win_len->defined(), "CP mode requires fwd_win_len");
    check_cuda_contiguous(*fwd_win_len, "fwd_win_len");
    check_same_device(*fwd_win_len, dev, "fwd_win_len");
    TORCH_CHECK(fwd_win_len->scalar_type() == torch::kInt16, "fwd_win_len must be int16");
    TORCH_CHECK(
        fwd_win_len->sizes() == torch::IntArrayRef({B, HV, num_partitions})
            || fwd_win_len->sizes() == torch::IntArrayRef({B * HV, num_partitions}),
        "fwd_win_len shape mismatch");
    fwd_win_ptr = fwd_win_len->data_ptr<int16_t>();

    TORCH_CHECK(head_has_weak_fwd.has_value() && head_has_weak_fwd->defined(), "CP mode requires head_has_weak_fwd");
    check_cuda_contiguous(*head_has_weak_fwd, "head_has_weak_fwd");
    check_same_device(*head_has_weak_fwd, dev, "head_has_weak_fwd");
    TORCH_CHECK(head_has_weak_fwd->scalar_type() == torch::kUInt8, "head_has_weak_fwd must be uint8");
    TORCH_CHECK(
        head_has_weak_fwd->sizes() == torch::IntArrayRef({B, HV})
            || head_has_weak_fwd->sizes() == torch::IntArrayRef({B * HV}),
        "head_has_weak_fwd shape mismatch");
    weak_fwd_ptr = head_has_weak_fwd->data_ptr<uint8_t>();
  }

  const void* nw_ptr = nullptr;
  bool nw_is_fp32 = false;
  if (norm_weight.has_value() && norm_weight->defined()) {
    nw_is_fp32 = check_f32_or_bf16_contig(*norm_weight, dev, "norm_weight");
    TORCH_CHECK(norm_weight->numel() == V, "norm_weight numel mismatch");
    nw_ptr = norm_weight->data_ptr();
  }

  const __nv_bfloat16* og_ptr = nullptr;
  int64_t sog_b = 0, sog_t = 0, sog_h = 0;
  if (out_gate_full.has_value() && out_gate_full->defined()) {
    TORCH_CHECK(out_gate_full->is_cuda() && out_gate_full->scalar_type() == torch::kBFloat16 && out_gate_full->dim() == 4, "out_gate_full must be 4D CUDA bfloat16");
    check_same_device(*out_gate_full, dev, "out_gate_full");
    TORCH_CHECK(out_gate_full->sizes() == torch::IntArrayRef({B, T, HV, V}), "out_gate_full shape mismatch");
    TORCH_CHECK(out_gate_full->stride(3) == 1 && out_gate_full->stride(2) >= V && out_gate_full->stride(1) >= 0 && out_gate_full->stride(0) >= 0, "out_gate_full strides invalid");
    og_ptr = reinterpret_cast<const __nv_bfloat16*>(out_gate_full->data_ptr<at::BFloat16>());
    sog_b = out_gate_full->stride(0);
    sog_t = out_gate_full->stride(1);
    sog_h = out_gate_full->stride(2);
  }

  const __nv_bfloat16* g0_ptr = nullptr;
  const __nv_bfloat16* gw_ptr = nullptr;
  const void* gb_ptr = nullptr;
  bool gb_is_fp32 = false;
  int64_t sg0_m = 0, sgw_row = 0;
  int64_t R = 0;
  if (gw.has_value() && gw->defined()) {
    TORCH_CHECK(g0.has_value() && g0->defined(), "lowrank_gate requires both g0 and gw");
    check_same_device(*g0, dev, "g0");
    check_same_device(*gw, dev, "gw");
    parse_2d_or_3d_m_r(*g0, "g0", M, R, sg0_m);
    TORCH_CHECK(R > 0 && (R % 16) == 0, "lowrank_gate R must be positive and divisible by 16");
    TORCH_CHECK(gw->is_cuda() && gw->scalar_type() == torch::kBFloat16 && (gw->dim() == 2 || gw->dim() == 3), "gw must be 2D/3D CUDA bfloat16");
    if (gw->dim() == 2) {
      TORCH_CHECK(gw->size(0) == HV * V && gw->size(1) == R, "gw shape mismatch");
      TORCH_CHECK(gw->stride(1) == 1 && gw->stride(0) >= R, "gw stride invalid");
      sgw_row = gw->stride(0);
    } else {
      TORCH_CHECK(gw->size(0) == HV && gw->size(1) == V && gw->size(2) == R, "gw shape mismatch");
      TORCH_CHECK(gw->stride(2) == 1 && gw->stride(1) >= R && gw->stride(0) == V * gw->stride(1), "gw 3D stride invalid");
      sgw_row = gw->stride(1);
    }
    g0_ptr = reinterpret_cast<const __nv_bfloat16*>(g0->data_ptr<at::BFloat16>());
    gw_ptr = reinterpret_cast<const __nv_bfloat16*>(gw->data_ptr<at::BFloat16>());
    if (gb.has_value() && gb->defined()) {
      gb_is_fp32 = check_f32_or_bf16_contig(*gb, dev, "gb");
      TORCH_CHECK(gb->numel() == HV * V, "gb numel mismatch");
      gb_ptr = gb->data_ptr();
    }
  }

  const bool store_y = store_bf16_y || store_fp8;
  if (store_y) {
    TORCH_CHECK(nw_ptr != nullptr, "store_bf16_y/store_fp8 requires norm_weight");
    TORCH_CHECK(gw_ptr != nullptr || og_ptr != nullptr, "store_bf16_y/store_fp8 requires lowrank gate or out_gate_full");
  }
  if (store_rstd || store_y) {
    TORCH_CHECK(std::isfinite(norm_eps) && norm_eps > 0.0, "norm_eps must be positive finite");
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();

  auto h_out = save_h ? torch::empty({B, NT, HV, K, V}, q.options()) : torch::empty({0}, q.options());
  auto v_new_out = save_v_new ? torch::empty({B, T, HV, V}, q.options()) : torch::empty({0}, q.options());
  auto ht_out = store_ht
      ? torch::empty({B, HV, K, V}, q.options().dtype(ht_is_fp32 ? torch::kFloat32 : torch::kBFloat16))
      : torch::empty({0}, q.options().dtype(ht_is_fp32 ? torch::kFloat32 : torch::kBFloat16));
  auto o_pre_out = save_o_pre ? torch::empty({B, T, HV, V}, q.options()) : torch::empty({0}, q.options());
  auto rstd_out = store_rstd ? torch::empty({M, HV}, q.options().dtype(torch::kFloat32)) : torch::empty({0}, q.options().dtype(torch::kFloat32));
  auto bf16_y_out = store_bf16_y ? torch::empty({B, T, HV, V}, q.options()) : torch::empty({0}, q.options());

  torch::Tensor fp8_row_res;
  torch::Tensor fp8_col_res;
  torch::Tensor fp8_amax_res;
  const float* fp8_scale_ptr = nullptr;
  float* fp8_amax_ptr = nullptr;
  uint8_t* fp8_row_ptr = nullptr;
  uint8_t* fp8_col_ptr = nullptr;
  if (store_fp8) {
    TORCH_CHECK(fp8_scale.has_value() && fp8_scale->defined(), "store_fp8 requires fp8_scale");
    check_cuda_contiguous(*fp8_scale, "fp8_scale");
    check_same_device(*fp8_scale, dev, "fp8_scale");
    TORCH_CHECK(fp8_scale->scalar_type() == torch::kFloat32 && fp8_scale->numel() >= 1, "fp8_scale must be float32");
    fp8_scale_ptr = fp8_scale->data_ptr<float>();

    if (fp8_out_row_in.has_value() && fp8_out_row_in->defined()) {
      check_cuda_contiguous(*fp8_out_row_in, "fp8_out_row_in");
      check_same_device(*fp8_out_row_in, dev, "fp8_out_row_in");
      TORCH_CHECK(fp8_out_row_in->element_size() == 1 && fp8_out_row_in->numel() == M * HV * V, "fp8_out_row_in shape mismatch");
      fp8_row_res = *fp8_out_row_in;
    } else {
      fp8_row_res = torch::empty({M, HV * V}, q.options().dtype(torch::kUInt8));
    }
    fp8_row_ptr = reinterpret_cast<uint8_t*>(fp8_row_res.data_ptr());

    if (store_fp8_col) {
      if (fp8_out_col_in.has_value() && fp8_out_col_in->defined()) {
        check_cuda_contiguous(*fp8_out_col_in, "fp8_out_col_in");
        check_same_device(*fp8_out_col_in, dev, "fp8_out_col_in");
        TORCH_CHECK(fp8_out_col_in->element_size() == 1 && fp8_out_col_in->numel() == M * HV * V, "fp8_out_col_in shape mismatch");
        fp8_col_res = *fp8_out_col_in;
      } else {
        fp8_col_res = torch::empty({HV * V, M}, q.options().dtype(torch::kUInt8));
      }
      fp8_col_ptr = reinterpret_cast<uint8_t*>(fp8_col_res.data_ptr());
    } else {
      fp8_col_res = torch::empty({0}, q.options().dtype(torch::kUInt8));
    }

    if (fp8_amax_in.has_value() && fp8_amax_in->defined()) {
      check_cuda_contiguous(*fp8_amax_in, "fp8_amax_in");
      check_same_device(*fp8_amax_in, dev, "fp8_amax_in");
      TORCH_CHECK(fp8_amax_in->scalar_type() == torch::kFloat32 && fp8_amax_in->numel() >= 1, "fp8_amax_in must be float32");
      fp8_amax_res = *fp8_amax_in;
    } else {
      fp8_amax_res = torch::zeros({1}, q.options().dtype(torch::kFloat32));
    }
    fp8_amax_ptr = fp8_amax_res.data_ptr<float>();
  } else {
    fp8_row_res = torch::empty({0}, q.options().dtype(torch::kUInt8));
    fp8_col_res = torch::empty({0}, q.options().dtype(torch::kUInt8));
    fp8_amax_res = torch::empty({0}, q.options().dtype(torch::kFloat32));
  }

  gdn2_cuda::launch_fwd_h_o_rmsnorm(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(u.data_ptr<at::BFloat16>()),
      gk.data_ptr(),
      gk_is_fp32,
      gk_is_last_only,
      reinterpret_cast<const __nv_bfloat16*>(A.data_ptr<at::BFloat16>()),
      h0_ptr,
      h0_is_fp32,
      h_init_cp_ptr,
      fwd_win_ptr,
      weak_fwd_ptr,
      nw_ptr,
      nw_is_fp32,
      static_cast<float>(norm_eps),
      og_ptr,
      sog_b,
      sog_t,
      sog_h,
      g0_ptr,
      sg0_m,
      gw_ptr,
      sgw_row,
      gb_ptr,
      gb_is_fp32,
      save_h ? reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr<at::BFloat16>()) : nullptr,
      save_v_new ? reinterpret_cast<__nv_bfloat16*>(v_new_out.data_ptr<at::BFloat16>()) : nullptr,
      store_ht ? ht_out.data_ptr() : nullptr,
      ht_is_fp32,
      save_o_pre ? reinterpret_cast<__nv_bfloat16*>(o_pre_out.data_ptr<at::BFloat16>()) : nullptr,
      store_rstd ? rstd_out.data_ptr<float>() : nullptr,
      store_bf16_y ? reinterpret_cast<__nv_bfloat16*>(bf16_y_out.data_ptr<at::BFloat16>()) : nullptr,
      fp8_row_ptr,
      fp8_col_ptr,
      fp8_scale_ptr,
      fp8_amax_ptr,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(num_partitions),
      static_cast<int>(H),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<int>(R),
      static_cast<float>(scale),
      stream);

  return {
      h_out, v_new_out, ht_out, o_pre_out, rstd_out, bf16_y_out,
      fp8_row_res, fp8_col_res, fp8_amax_res};
}

std::vector<torch::Tensor> gdn2_bwd_cp_fused_cuda(
    const torch::Tensor& qg,
    const torch::Tensor& kg,
    const torch::Tensor& w_wy,
    const torch::Tensor& g_last,
    bool gk_is_last_only,
    const torch::Tensor& Aqk,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& b,
    const torch::Tensor& w_gate,
    const torch::Tensor& g_org,
    const torch::Tensor& Akk,
    const torch::Tensor& h,
    const torch::Tensor& do_tensor,
    const torch::Tensor& A_log,
    const c10::optional<torch::Tensor>& dt_bias,
    const c10::optional<torch::Tensor>& dh_init_cp,
    const c10::optional<torch::Tensor>& bwd_win_len,
    const c10::optional<torch::Tensor>& head_has_weak_bwd,
    int64_t num_partitions,
    double scale,
    bool use_lower_bound,
    double lower_bound,
    double b_scale,
    bool fuse_bw_sigmoid,
    bool fuse_w_sigmoid,
    bool need_dh0) {
  check_bf16_nd(q, 4, "q");
  const auto dev = q.device();
  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t K = q.size(3);
  const int64_t NT = (T + 63) / 64;

  check_bf16_nd(v, 4, "v");
  check_same_device(v, dev, "v");
  TORCH_CHECK(v.size(0) == B && v.size(1) == T, "v B/T mismatch");
  const int64_t HV = v.size(2);
  const int64_t V = v.size(3);

  TORCH_CHECK(B > 0 && T > 0 && H > 0 && HV >= H && (HV % H) == 0, "Invalid B/T/H/HV");
  TORCH_CHECK(K == 32 || K == 64, "bwd_cp_fused requires K in {32, 64}, got ", K);
  TORCH_CHECK(V >= 32 && V <= 128 && (V % 32) == 0, "bwd_cp_fused requires V in {32, 64, 96, 128}, got ", V);
  TORCH_CHECK(num_partitions >= 1 && num_partitions <= NT, "num_partitions must be in [1, NT]");
  TORCH_CHECK(std::isfinite(scale), "scale must be finite");

  check_bf16_nd(k, 4, "k");
  check_same_device(k, dev, "k");
  check_bf16_nd(qg, 4, "qg");
  check_same_device(qg, dev, "qg");
  check_bf16_nd(kg, 4, "kg");
  check_same_device(kg, dev, "kg");
  check_bf16_nd(g_org, 4, "g_org");
  check_same_device(g_org, dev, "g_org");
  TORCH_CHECK(k.sizes() == torch::IntArrayRef({B, T, H, K}), "k shape mismatch");
  TORCH_CHECK(qg.sizes() == torch::IntArrayRef({B, T, H, K}), "qg shape mismatch");
  TORCH_CHECK(kg.sizes() == torch::IntArrayRef({B, T, H, K}), "kg shape mismatch");
  TORCH_CHECK(g_org.sizes() == torch::IntArrayRef({B, T, H, K}), "g_org shape mismatch");

  check_bf16_nd(w_wy, 4, "w_wy");
  check_same_device(w_wy, dev, "w_wy");
  TORCH_CHECK(w_wy.sizes() == torch::IntArrayRef({B, T, HV, K}), "w_wy shape mismatch");

  TORCH_CHECK(b.is_cuda() && b.scalar_type() == torch::kBFloat16 && b.dim() == 4, "b must be 4D CUDA bfloat16");
  check_same_device(b, dev, "b");
  TORCH_CHECK(b.sizes() == torch::IntArrayRef({B, T, H, K}), "b shape mismatch");
  TORCH_CHECK(b.stride(3) == 1 && b.stride(2) == K && b.stride(1) >= H * K && b.stride(0) >= 0, "b strides invalid");

  TORCH_CHECK(w_gate.is_cuda() && w_gate.scalar_type() == torch::kBFloat16 && w_gate.dim() == 4, "w_gate must be 4D CUDA bfloat16");
  check_same_device(w_gate, dev, "w_gate");
  TORCH_CHECK(w_gate.sizes() == torch::IntArrayRef({B, T, HV, V}), "w_gate shape mismatch");
  TORCH_CHECK(w_gate.stride(3) == 1 && w_gate.stride(2) == V && w_gate.stride(1) >= HV * V && w_gate.stride(0) >= 0, "w_gate strides invalid");

  const bool g_last_is_fp32 = check_f32_or_bf16_contig(g_last, dev, "g_last");
  TORCH_CHECK(g_last.dim() == 4, "g_last must be 4D");
  const int64_t g_last_t = gk_is_last_only ? NT : T;
  TORCH_CHECK(g_last.size(0) == B && g_last.size(1) == g_last_t && g_last.size(3) == K, "g_last shape mismatch");
  TORCH_CHECK(g_last.size(2) == H || g_last.size(2) == HV, "g_last head count mismatch");
  const bool g_last_has_hv = (g_last.size(2) == HV);

  check_bf16_nd(Aqk, 4, "Aqk");
  check_same_device(Aqk, dev, "Aqk");
  TORCH_CHECK(Aqk.size(0) == B && Aqk.size(1) == T && (Aqk.size(2) == H || Aqk.size(2) == HV) && Aqk.size(3) == 64, "Aqk shape mismatch");
  const bool aqk_has_hv = (Aqk.size(2) == HV);

  check_bf16_nd(Akk, 4, "Akk");
  check_same_device(Akk, dev, "Akk");
  TORCH_CHECK(Akk.size(0) == B && Akk.size(1) == T && (Akk.size(2) == H || Akk.size(2) == HV) && Akk.size(3) == 64, "Akk shape mismatch");
  const bool akk_has_hv = (Akk.size(2) == HV);

  check_bf16_nd(h, 5, "h");
  check_same_device(h, dev, "h");
  TORCH_CHECK(h.sizes() == torch::IntArrayRef({B, NT, HV, K, V}), "h shape mismatch");

  check_bf16_nd(do_tensor, 4, "do_tensor");
  check_same_device(do_tensor, dev, "do_tensor");
  TORCH_CHECK(do_tensor.sizes() == torch::IntArrayRef({B, T, HV, V}), "do_tensor shape mismatch");

  const bool a_log_is_fp32 = check_f32_or_bf16_contig(A_log, dev, "A_log");
  TORCH_CHECK(A_log.numel() == H, "A_log numel mismatch");

  const void* bias_ptr = nullptr;
  bool dt_bias_is_fp32 = true;
  const bool has_bias = dt_bias.has_value() && dt_bias->defined();
  if (has_bias) {
    dt_bias_is_fp32 = check_f32_or_bf16_contig(*dt_bias, dev, "dt_bias");
    TORCH_CHECK(dt_bias->numel() == H * K, "dt_bias numel mismatch");
    bias_ptr = dt_bias->data_ptr();
  }

  const void* dh_init_ptr = nullptr;
  bool dh_init_is_fp32 = true;
  if (dh_init_cp.has_value() && dh_init_cp->defined()) {
    dh_init_is_fp32 = check_f32_or_bf16_contig(*dh_init_cp, dev, "dh_init_cp");
    TORCH_CHECK(dh_init_cp->sizes() == torch::IntArrayRef({B, num_partitions, HV, K, V}), "dh_init_cp shape mismatch");
    dh_init_ptr = dh_init_cp->data_ptr();
  }

  const int16_t* bwd_win_ptr = nullptr;
  const uint8_t* weak_bwd_ptr = nullptr;
  if (bwd_win_len.has_value() && bwd_win_len->defined()) {
    TORCH_CHECK(head_has_weak_bwd.has_value() && head_has_weak_bwd->defined(), "bwd_win_len requires head_has_weak_bwd");
    check_cuda_contiguous(*bwd_win_len, "bwd_win_len");
    check_same_device(*bwd_win_len, dev, "bwd_win_len");
    TORCH_CHECK(
        bwd_win_len->scalar_type() == torch::kInt16
            && (bwd_win_len->sizes() == torch::IntArrayRef({B, HV, num_partitions})
                || bwd_win_len->sizes() == torch::IntArrayRef({B * HV, num_partitions})),
        "bwd_win_len mismatch");
    check_cuda_contiguous(*head_has_weak_bwd, "head_has_weak_bwd");
    check_same_device(*head_has_weak_bwd, dev, "head_has_weak_bwd");
    TORCH_CHECK(
        head_has_weak_bwd->scalar_type() == torch::kUInt8
            && (head_has_weak_bwd->sizes() == torch::IntArrayRef({B, HV})
                || head_has_weak_bwd->sizes() == torch::IntArrayRef({B * HV})),
        "head_has_weak_bwd mismatch");
    bwd_win_ptr = bwd_win_len->data_ptr<int16_t>();
    weak_bwd_ptr = head_has_weak_bwd->data_ptr<uint8_t>();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();

  const int64_t out_k_heads = (HV > H) ? HV : H;
  auto dq_raw = torch::empty({B, T, out_k_heads, K}, q.options());
  auto dk_raw = torch::empty({B, T, out_k_heads, K}, q.options());
  auto db_raw = torch::empty({B, T, out_k_heads, K}, q.options());
  auto dg_raw = torch::empty({B, T, out_k_heads, K}, q.options());
  auto dv_out = torch::empty({B, T, HV, V}, q.options());
  auto dw_gate = torch::empty({B, T, HV, V}, q.options());
  auto dh0 = need_dh0
      ? torch::zeros({B, HV, K, V}, q.options().dtype(torch::kFloat32))
      : torch::empty({0}, q.options().dtype(torch::kFloat32));

  const int64_t num_ctas = num_partitions * B * HV;
  auto dA_partial = torch::empty({num_ctas}, q.options().dtype(torch::kFloat32));
  auto dbias_partial = has_bias
      ? torch::empty({num_ctas, K}, q.options().dtype(torch::kFloat32))
      : torch::empty({0}, q.options().dtype(torch::kFloat32));
  auto dA_log_f32 = torch::zeros({H}, q.options().dtype(torch::kFloat32));
  auto dt_bias_f32 = has_bias
      ? torch::zeros({H * K}, q.options().dtype(torch::kFloat32))
      : torch::empty({0}, q.options().dtype(torch::kFloat32));

  gdn2_cuda::launch_bwd_cp_fused(
      reinterpret_cast<const __nv_bfloat16*>(qg.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(kg.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w_wy.data_ptr<at::BFloat16>()),
      g_last.data_ptr(),
      g_last_is_fp32,
      gk_is_last_only,
      g_last_has_hv,
      reinterpret_cast<const __nv_bfloat16*>(Aqk.data_ptr<at::BFloat16>()),
      aqk_has_hv,
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
      b.stride(0),
      b.stride(1),
      reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr<at::BFloat16>()),
      w_gate.stride(0),
      w_gate.stride(1),
      reinterpret_cast<const __nv_bfloat16*>(g_org.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(Akk.data_ptr<at::BFloat16>()),
      akk_has_hv,
      reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(do_tensor.data_ptr<at::BFloat16>()),
      A_log.data_ptr(),
      a_log_is_fp32,
      bias_ptr,
      dt_bias_is_fp32,
      dh_init_ptr,
      dh_init_is_fp32,
      bwd_win_ptr,
      weak_bwd_ptr,
      reinterpret_cast<__nv_bfloat16*>(dq_raw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dk_raw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dv_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(db_raw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dw_gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(dg_raw.data_ptr<at::BFloat16>()),
      need_dh0 ? dh0.data_ptr<float>() : nullptr,
      dA_partial.data_ptr<float>(),
      has_bias ? dbias_partial.data_ptr<float>() : nullptr,
      dA_log_f32.data_ptr<float>(),
      has_bias ? dt_bias_f32.data_ptr<float>() : nullptr,
      static_cast<int>(B),
      static_cast<int>(T),
      static_cast<int>(NT),
      static_cast<int>(H),
      static_cast<int>(HV),
      static_cast<int>(K),
      static_cast<int>(V),
      static_cast<int>(num_partitions),
      static_cast<float>(scale),
      use_lower_bound,
      static_cast<float>(lower_bound),
      static_cast<float>(b_scale),
      fuse_bw_sigmoid,
      fuse_w_sigmoid,
      stream);

  auto reduce_gqa = [&](const torch::Tensor& t) -> torch::Tensor {
    if (HV == H) {
      return t;
    }
    const int64_t gqa = HV / H;
    return t.view({B, T, H, gqa, K}).sum(3, /*keepdim=*/false, c10::optional<at::ScalarType>(at::kFloat)).to(at::kBFloat16);
  };

  return {
      reduce_gqa(dq_raw),
      reduce_gqa(dk_raw),
      dv_out,
      reduce_gqa(db_raw),
      dw_gate,
      reduce_gqa(dg_raw),
      dA_log_f32,
      dt_bias_f32,
      dh0};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "conv_silu_l2norm_w4_fwd",
      &gdn2_conv_silu_l2norm_w4_fwd_cuda,
      "Pure CUDA QKV ShortConv1d(W=4) + SiLU + QK-L2Norm forward (8 warps, <=31.7 KiB SMEM, strided zero-copy)",
      py::arg("x"),
      py::arg("prefix"),
      py::arg("weight"),
      py::arg("bias"),
      py::arg("num_heads"),
      py::arg("num_v_heads"),
      py::arg("head_k_dim"),
      py::arg("head_v_dim"),
      py::arg("eps"));
  m.def(
      "conv_silu_l2norm_w4_bwd_bf16",
      &gdn2_conv_silu_l2norm_w4_bwd_bf16_cuda,
      "Pure CUDA QKV ShortConv1d(W=4) + SiLU + QK-L2Norm backward (BF16 dx, direct L2 dw/db)",
      py::arg("x"),
      py::arg("prefix"),
      py::arg("weight"),
      py::arg("bias"),
      py::arg("dq"),
      py::arg("dk"),
      py::arg("dv"),
      py::arg("num_heads"),
      py::arg("num_v_heads"),
      py::arg("head_k_dim"),
      py::arg("head_v_dim"),
      py::arg("eps"),
      py::arg("need_dx"),
      py::arg("need_dw"),
      py::arg("need_db"));
  m.def(
      "conv_silu_l2norm_w4_bwd_e5m2",
      &gdn2_conv_silu_l2norm_w4_bwd_e5m2_cuda,
      "Pure CUDA QKV ShortConv1d(W=4) + SiLU + QK-L2Norm backward (FP8 E5M2 row+col+amax, direct L2 dw/db)",
      py::arg("x"),
      py::arg("prefix"),
      py::arg("weight"),
      py::arg("bias"),
      py::arg("dq"),
      py::arg("dk"),
      py::arg("dv"),
      py::arg("dx_row_u8"),
      py::arg("dx_col_u8"),
      py::arg("fp8_scale"),
      py::arg("fp8_amax"),
      py::arg("num_heads"),
      py::arg("num_v_heads"),
      py::arg("head_k_dim"),
      py::arg("head_v_dim"),
      py::arg("eps"),
      py::arg("need_dw"),
      py::arg("need_db"));
  m.def(
      "wy_intra_gate_bwd",
      &gdn2_wy_intra_gate_bwd_cuda,
      "Pure CUDA fused WY + Intra-Gate backward (8 warps, <=45 KiB SMEM, 2 CTAs/SM, fused dA/dbias)",
      py::arg("q"),
      py::arg("k"),
      py::arg("v"),
      py::arg("b"),
      py::arg("w_gate"),
      py::arg("g_org"),
      py::arg("Akk"),
      py::arg("h"),
      py::arg("do_tensor"),
      py::arg("dh"),
      py::arg("dv"),
      py::arg("A_log"),
      py::arg("dt_bias"),
      py::arg("scale"),
      py::arg("use_lower_bound"),
      py::arg("lower_bound"),
      py::arg("b_scale"),
      py::arg("fuse_bw_sigmoid"),
      py::arg("fuse_w_sigmoid"));
  m.def(
      "bwd_dhu",
      &gdn2_bwd_dhu_cuda,
      "Pure CUDA chunk_gdn2_bwd_dhu (4-stage cp.async reverse recurrence, register dh, fused dv)",
      py::arg("q"),
      py::arg("k"),
      py::arg("w"),
      py::arg("gk"),
      py::arg("do_tensor"),
      py::arg("A"),
      py::arg("dv"),
      py::arg("h0"),
      py::arg("dht"),
      py::arg("scale"),
      py::arg("gk_is_last_only"));
  m.def(
      "rmsnorm_gate_lowrank_bwd",
      &gdn2_rmsnorm_gate_lowrank_bwd_cuda,
      "Pure CUDA 5-in-1 RMSNormGated lowrank backward (do_core, dg0, d_norm_w, d_gw, d_gb)",
      py::arg("do_tensor"),
      py::arg("o_pre"),
      py::arg("g0"),
      py::arg("gw"),
      py::arg("gb"),
      py::arg("norm_weight"),
      py::arg("rstd"),
      py::arg("dg0_out"),
      py::arg("d_norm_weight_out"),
      py::arg("dg_w_out"),
      py::arg("dg_b_out"),
      py::arg("need_dg0"),
      py::arg("need_nw"),
      py::arg("need_dgw"),
      py::arg("need_dgb"),
      py::arg("accum_wgrad_inplace"),
      py::arg("accum_bgrad_inplace"),
      py::arg("g_split"));
  m.def(
      "conv_lowrank_intra_wy_fwd",
      &gdn2_conv_lowrank_intra_wy_fwd_cuda,
      "Pure CUDA 4-in-1 ShortConv1d W=4 + Lowrank Gates + Intra-QK/KK + WY Forward",
      py::arg("qkv_raw"),
      py::arg("conv_prefix"),
      py::arg("conv_weight"),
      py::arg("conv_bias"),
      py::arg("f0"),
      py::arg("fw"),
      py::arg("b0"),
      py::arg("bw"),
      py::arg("w0"),
      py::arg("ww"),
      py::arg("A_log"),
      py::arg("dt_bias"),
      py::arg("num_heads"),
      py::arg("num_v_heads"),
      py::arg("head_k_dim"),
      py::arg("head_v_dim"),
      py::arg("eps"),
      py::arg("scale"),
      py::arg("use_lower_bound"),
      py::arg("lower_bound"),
      py::arg("b_scale"),
      py::arg("use_bw_sigmoid"),
      py::arg("use_w_sigmoid"),
      py::arg("beta_guard"),
      py::arg("beta_guard_margin"),
      py::arg("beta_guard_b_is_logits"),
      py::arg("save_qkv"),
      py::arg("store_akk"),
      py::arg("save_b_guarded"));
  m.def(
      "recompute_gate_wy",
      &gdn2_recompute_gate_wy_cuda,
      "Pure CUDA derived gate + WY recompute with Akk reuse",
      py::arg("q"),
      py::arg("k"),
      py::arg("v"),
      py::arg("b"),
      py::arg("w_gate"),
      py::arg("Akk"),
      py::arg("g_org"),
      py::arg("A_log"),
      py::arg("dt_bias"),
      py::arg("use_lower_bound"),
      py::arg("lower_bound"),
      py::arg("b_scale"),
      py::arg("use_bw_sigmoid"),
      py::arg("use_w_sigmoid"));
  m.def(
      "fwd_h_o_rmsnorm",
      &gdn2_fwd_h_o_rmsnorm_cuda,
      "Pure CUDA fused fwd_h + o + RMSNormGated + BF16/FP8 E4M3 output",
      py::arg("q"),
      py::arg("k"),
      py::arg("w"),
      py::arg("u"),
      py::arg("gk"),
      py::arg("gk_is_last_only"),
      py::arg("A"),
      py::arg("h0"),
      py::arg("h_init_cp"),
      py::arg("fwd_win_len"),
      py::arg("head_has_weak_fwd"),
      py::arg("norm_weight"),
      py::arg("norm_eps"),
      py::arg("out_gate_full"),
      py::arg("g0"),
      py::arg("gw"),
      py::arg("gb"),
      py::arg("fp8_scale"),
      py::arg("fp8_amax_in"),
      py::arg("fp8_out_row_in"),
      py::arg("fp8_out_col_in"),
      py::arg("num_partitions"),
      py::arg("scale"),
      py::arg("save_h"),
      py::arg("save_v_new"),
      py::arg("store_ht"),
      py::arg("ht_is_fp32"),
      py::arg("save_o_pre"),
      py::arg("store_rstd"),
      py::arg("store_bf16_y"),
      py::arg("store_fp8"),
      py::arg("store_fp8_col"));
  m.def(
      "bwd_cp_fused",
      &gdn2_bwd_cp_fused_cuda,
      "Pure CUDA Context-Parallel fused backward dhu + wy_intra_gate_bwd",
      py::arg("qg"),
      py::arg("kg"),
      py::arg("w_wy"),
      py::arg("g_last"),
      py::arg("gk_is_last_only"),
      py::arg("Aqk"),
      py::arg("q"),
      py::arg("k"),
      py::arg("v"),
      py::arg("b"),
      py::arg("w_gate"),
      py::arg("g_org"),
      py::arg("Akk"),
      py::arg("h"),
      py::arg("do_tensor"),
      py::arg("A_log"),
      py::arg("dt_bias"),
      py::arg("dh_init_cp"),
      py::arg("bwd_win_len"),
      py::arg("head_has_weak_bwd"),
      py::arg("num_partitions"),
      py::arg("scale"),
      py::arg("use_lower_bound"),
      py::arg("lower_bound"),
      py::arg("b_scale"),
      py::arg("fuse_bw_sigmoid"),
      py::arg("fuse_w_sigmoid"),
      py::arg("need_dh0"));
}
