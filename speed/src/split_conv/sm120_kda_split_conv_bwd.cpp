#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> sm120_kda_split_conv_backward_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    const torch::Tensor& dq,
    const torch::Tensor& dk,
    const torch::Tensor& dv);

namespace {

void require_cuda_bf16_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kBFloat16, name, " must be BF16");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

std::vector<torch::Tensor> backward(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    const torch::Tensor& dq,
    const torch::Tensor& dk,
    const torch::Tensor& dv) {
  require_cuda_bf16_contiguous(x, "x");
  require_cuda_bf16_contiguous(weight, "weight");
  require_cuda_bf16_contiguous(bias, "bias");
  require_cuda_bf16_contiguous(dq, "dq");
  require_cuda_bf16_contiguous(dk, "dk");
  require_cuda_bf16_contiguous(dv, "dv");

  TORCH_CHECK(x.dim() == 3 && x.size(0) == 1, "x must be [1, T, C]");
  const auto t = x.size(1);
  const auto c = x.size(2);
  TORCH_CHECK(t > 0 && c > 0 && c % 3 == 0, "x channel count must be positive and divisible by 3");
  TORCH_CHECK(weight.dim() == 2 && weight.size(0) == c && weight.size(1) == 4,
              "weight must be [C, 4]");
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == c, "bias must be [C]");

  const auto stream_channels = c / 3;
  const auto expected_grad_numel = t * stream_channels;
  TORCH_CHECK(dq.numel() == expected_grad_numel, "dq has the wrong number of elements");
  TORCH_CHECK(dk.numel() == expected_grad_numel, "dk has the wrong number of elements");
  TORCH_CHECK(dv.numel() == expected_grad_numel, "dv has the wrong number of elements");

  const auto device = x.device();
  TORCH_CHECK(weight.device() == device && bias.device() == device && dq.device() == device &&
                  dk.device() == device && dv.device() == device,
              "all tensors must be on the same CUDA device");

  return sm120_kda_split_conv_backward_cuda(x, weight, bias, dq, dk, dv);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("backward", &backward,
        "SM120 KDA split-gradient causal-conv+SiLU backward (CUDA)");
}
