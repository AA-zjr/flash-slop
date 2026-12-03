from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..rmsnorm import rmsnorm


def bf16_swiglu(x, norm_weight, fc1_weight, fc2_weight, eps=1e-5):
    normed = rmsnorm(x, norm_weight, eps)
    return F.linear(F.silu(F.linear(normed, fc1_weight)), fc2_weight)


class TorchRMSNormSiLUMLP(nn.Module):
    is_fused_mlp = True

    def __init__(self, hidden_size, intermediate_size, eps=1e-5, bias=False, fast: bool = False):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)
        self.fast = bool(fast)
        self.layer_norm_weight = nn.Parameter(torch.ones(self.hidden_size))
        self.fc1_weight = nn.Parameter(torch.empty(self.intermediate_size, self.hidden_size))
        self.fc2_weight = nn.Parameter(torch.empty(self.hidden_size, self.intermediate_size))
        if bias:
            self.fc1_bias = nn.Parameter(torch.zeros(self.intermediate_size))
            self.fc2_bias = nn.Parameter(torch.zeros(self.hidden_size))
        else:
            self.register_parameter("fc1_bias", None)
            self.register_parameter("fc2_bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.layer_norm_weight)
        for weight, fan_in in ((self.fc1_weight, self.hidden_size), (self.fc2_weight, self.intermediate_size)):
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(weight, -bound, bound)
        if self.fc1_bias is not None:
            nn.init.zeros_(self.fc1_bias)
        if self.fc2_bias is not None:
            nn.init.zeros_(self.fc2_bias)

    def forward(self, inp):
        if self.fast and inp.is_cuda:
            from .optimized.recompute_mlp import _run_recompute_mlp

            return _run_recompute_mlp(
                inp,
                self.layer_norm_weight,
                self.fc1_weight,
                self.fc1_bias,
                self.fc2_weight,
                self.fc2_bias,
                self.eps,
            )
        normed = rmsnorm(inp, self.layer_norm_weight, self.eps)
        hidden = F.linear(normed, self.fc1_weight, self.fc1_bias)
        return F.linear(F.silu(hidden), self.fc2_weight, self.fc2_bias)

    def norm_weight_parameter(self):
        return self.layer_norm_weight

    def fc1_weight_parameter(self):
        return self.fc1_weight

    def fc2_weight_parameter(self):
        return self.fc2_weight

    @torch.no_grad()
    def reset_fused_parameters(self, std):
        self.layer_norm_weight.fill_(1.0)
        nn.init.normal_(self.fc1_weight, mean=0.0, std=float(std))
        nn.init.normal_(self.fc2_weight, mean=0.0, std=float(std))
        if self.fc1_bias is not None:
            self.fc1_bias.zero_()
        if self.fc2_bias is not None:
            self.fc2_bias.zero_()

    @torch.no_grad()
    def copy_from_reference(self, norm, fc1, fc2):
        fc1_bias = getattr(fc1, "bias", None)
        fc2_bias = getattr(fc2, "bias", None)
        if (self.fc1_bias is None) != (fc1_bias is None) or (self.fc2_bias is None) != (fc2_bias is None):
            raise RuntimeError("TorchRMSNormSiLUMLP bias presence mismatch in copy_from_reference")
        self.layer_norm_weight.copy_(norm.weight)
        self.layer_norm_weight.requires_grad_(norm.weight.requires_grad)
        self.fc1_weight.copy_(fc1.weight)
        self.fc1_weight.requires_grad_(fc1.weight.requires_grad)
        self.fc2_weight.copy_(fc2.weight)
        self.fc2_weight.requires_grad_(fc2.weight.requires_grad)
        if self.fc1_bias is not None and fc1_bias is not None:
            self.fc1_bias.copy_(fc1_bias)
            self.fc1_bias.requires_grad_(fc1_bias.requires_grad)
        if self.fc2_bias is not None and fc2_bias is not None:
            self.fc2_bias.copy_(fc2_bias)
            self.fc2_bias.requires_grad_(fc2_bias.requires_grad)
        self.train(fc1.training)
