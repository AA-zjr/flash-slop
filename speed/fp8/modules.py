from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from speed.rmsnorm.native import rmsnorm_ref

from .runtime import USE_TE, get_te_first_microbatch, te


if USE_TE:

    class TEManagedLinear(te.Linear):
        """TE Linear that enables FP8 weight-cache reuse across microbatches."""

        def forward(self, inp):
            first_microbatch = get_te_first_microbatch() if self.training else None
            return super().forward(inp, is_first_microbatch=first_microbatch)


    class PaddedTEManagedLinear(TEManagedLinear):
        """TE Linear that pads out_features to a multiple of 16 for FP8 GEMM alignment."""

        def __init__(self, in_features, out_features, **kwargs):
            logical_out = int(out_features)
            padded_out = ((logical_out + 15) // 16) * 16
            super().__init__(int(in_features), padded_out, **kwargs)
            self.logical_out_features = logical_out
            self.padded_out_features = padded_out
            with torch.no_grad():
                if self.padded_out_features > self.logical_out_features:
                    self.weight[self.logical_out_features:].zero_()
                    if self.bias is not None and self.bias.numel() == self.padded_out_features:
                        self.bias[self.logical_out_features:].zero_()
            self._register_state_dict_hook(self._export_logical_state_dict)
            self._register_load_state_dict_pre_hook(self._pad_loaded_state_dict)

        @staticmethod
        def _export_logical_state_dict(module, state_dict, prefix, local_metadata):
            del local_metadata
            w_key = prefix + "weight"
            if w_key in state_dict and isinstance(state_dict[w_key], torch.Tensor):
                if state_dict[w_key].size(0) == module.padded_out_features:
                    state_dict[w_key] = state_dict[w_key][:module.logical_out_features].clone()
            b_key = prefix + "bias"
            if b_key in state_dict and isinstance(state_dict[b_key], torch.Tensor):
                if state_dict[b_key].size(0) == module.padded_out_features:
                    state_dict[b_key] = state_dict[b_key][:module.logical_out_features].clone()
            return state_dict

        def _pad_loaded_state_dict(
            self,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        ):
            del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            w_key = prefix + "weight"
            if w_key in state_dict and isinstance(state_dict[w_key], torch.Tensor):
                w = state_dict[w_key]
                if w.size(0) == self.logical_out_features:
                    padded = w.new_zeros((self.padded_out_features, w.size(1)))
                    padded[:self.logical_out_features].copy_(w)
                    state_dict[w_key] = padded
                elif (
                    w.size(0) == self.padded_out_features
                    and self.padded_out_features > self.logical_out_features
                ):
                    w = w.clone()
                    w[self.logical_out_features:].zero_()
                    state_dict[w_key] = w
            b_key = prefix + "bias"
            if b_key in state_dict and isinstance(state_dict[b_key], torch.Tensor):
                b = state_dict[b_key]
                if b.size(0) == self.logical_out_features:
                    padded_b = b.new_zeros((self.padded_out_features,))
                    padded_b[:self.logical_out_features].copy_(b)
                    state_dict[b_key] = padded_b
                elif (
                    b.size(0) == self.padded_out_features
                    and self.padded_out_features > self.logical_out_features
                ):
                    b = b.clone()
                    b[self.logical_out_features:].zero_()
                    state_dict[b_key] = b

        def forward(self, inp):
            return super().forward(inp)[..., :self.logical_out_features]


    class FusedRMSNormSiLUMLP(te.LayerNormMLP):
        """TE fused RMSNorm -> FC1 -> SiLU -> FC2 with legacy-weight helpers."""

        is_fused_mlp = True

        def __init__(self, hidden_size, intermediate_size, eps=1e-5, bias=False):
            super().__init__(
                int(hidden_size),
                int(intermediate_size),
                eps=float(eps),
                bias=bool(bias),
                normalization="RMSNorm",
                activation="silu",
                return_bias=False,
                return_layernorm_output=False,
                device="cpu",
                params_dtype=torch.float32,
            )
            self.hidden_size = int(hidden_size)
            self.intermediate_size = int(intermediate_size)
            self.eps = float(eps)

        def forward(self, inp):
            first_microbatch = get_te_first_microbatch() if self.training else None
            out = super().forward(inp, is_first_microbatch=first_microbatch)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out

        def _parameter_by_candidates(self, *names):
            for name in names:
                value = getattr(self, name, None)
                if isinstance(value, torch.nn.Parameter):
                    return value
            return None

        def norm_weight_parameter(self):
            return self._parameter_by_candidates(
                "layer_norm_weight", "layernorm_weight", "norm_weight"
            )

        def fc1_weight_parameter(self):
            return self._parameter_by_candidates("fc1_weight", "linear1_weight")

        def fc2_weight_parameter(self):
            return self._parameter_by_candidates("fc2_weight", "linear2_weight")

        @torch.no_grad()
        def reset_fused_parameters(self, std):
            norm = self.norm_weight_parameter()
            fc1 = self.fc1_weight_parameter()
            fc2 = self.fc2_weight_parameter()
            if norm is None or fc1 is None or fc2 is None:
                names = [name for name, _ in self.named_parameters(recurse=False)]
                raise RuntimeError(
                    "Transformer Engine LayerNormMLP parameter layout is unsupported; "
                    f"direct parameters={names}"
                )
            norm.fill_(1.0)
            torch.nn.init.normal_(fc1, mean=0.0, std=float(std))
            torch.nn.init.normal_(fc2, mean=0.0, std=float(std))
            for name, param in self.named_parameters():
                if "bias" in name and param is not None:
                    param.zero_()

        @torch.no_grad()
        def copy_from_reference(self, norm, fc1, fc2):
            nw = self.norm_weight_parameter()
            w1 = self.fc1_weight_parameter()
            w2 = self.fc2_weight_parameter()
            if nw is None or w1 is None or w2 is None:
                raise RuntimeError("Could not resolve TE LayerNormMLP parameters")
            nw.copy_(norm.weight)
            w1.copy_(fc1.weight)
            w2.copy_(fc2.weight)


    if hasattr(te, "LayerNormLinear"):

        class FusedRMSNormLinear(te.LayerNormLinear):
            """TE fused RMSNorm -> Linear (FP8-capable) with optional layernorm output."""

            is_fused_norm_linear = True

            def __init__(
                self,
                in_features: int,
                out_features: int,
                eps: float = 1e-5,
                bias: bool = False,
                return_layernorm_output: bool = False,
            ):
                super().__init__(
                    int(in_features),
                    int(out_features),
                    eps=float(eps),
                    bias=bool(bias),
                    normalization="RMSNorm",
                    return_bias=False,
                    return_layernorm_output=bool(return_layernorm_output),
                    device="cpu",
                    params_dtype=torch.float32,
                )
                self.eps = float(eps)
                self._return_layernorm_output = bool(return_layernorm_output)

            def _norm_weight_parameter(self) -> nn.Parameter:
                for name in ("layer_norm_weight", "layernorm_weight", "norm_weight"):
                    p = getattr(self, name, None)
                    if isinstance(p, nn.Parameter):
                        return p
                names = [name for name, _ in self.named_parameters(recurse=False)]
                raise RuntimeError(
                    f"Transformer Engine LayerNormLinear norm parameter not found; direct parameters={names}"
                )

            def forward(self, inp: torch.Tensor):
                if not inp.is_cuda:
                    w_norm = self._norm_weight_parameter()
                    normed = rmsnorm_ref(inp, w_norm, self.eps)
                    w = self.weight if self.weight.dtype == normed.dtype else self.weight.to(normed.dtype)
                    raw_bias = getattr(self, "bias", None)
                    b = raw_bias if isinstance(raw_bias, torch.Tensor) and raw_bias.numel() > 0 else None
                    if b is not None and b.dtype != normed.dtype:
                        b = b.to(normed.dtype)
                    out = F.linear(normed, w, b)
                    return (out, normed) if self._return_layernorm_output else out
                first_mb = get_te_first_microbatch() if self.training else None
                try:
                    out = super().forward(inp, is_first_microbatch=first_mb)
                except TypeError:
                    out = super().forward(inp)
                if self._return_layernorm_output:
                    if not isinstance(out, (tuple, list)) or len(out) < 2:
                        raise RuntimeError(
                            "TE LayerNormLinear(return_layernorm_output=True) did not return (out, normed)"
                        )
                    return out[0], out[1]
                return out[0] if isinstance(out, (tuple, list)) else out

            @torch.no_grad()
            def reset_fused_parameters(self, std: float) -> None:
                self._norm_weight_parameter().fill_(1.0)
                nn.init.normal_(self.weight, mean=0.0, std=float(std))
                b = getattr(self, "bias", None)
                if isinstance(b, torch.Tensor) and b.numel() > 0:
                    b.zero_()

            @torch.no_grad()
            def copy_from_reference(self, norm: nn.Module | None, linear: nn.Module) -> None:
                nw = self._norm_weight_parameter()
                if norm is not None and hasattr(norm, "weight"):
                    nw.copy_(norm.weight)
                    nw.requires_grad_(norm.weight.requires_grad)
                else:
                    nw.fill_(1.0)
                self.weight.copy_(linear.weight)
                self.weight.requires_grad_(linear.weight.requires_grad)
                src_b = getattr(linear, "bias", None)
                dst_b = getattr(self, "bias", None)
                if isinstance(src_b, torch.Tensor) and isinstance(dst_b, torch.Tensor) and dst_b.numel() > 0:
                    dst_b.copy_(src_b)
                    dst_b.requires_grad_(src_b.requires_grad)
                self.train(linear.training)

    else:
        FusedRMSNormLinear = None

else:
    TEManagedLinear = None
    PaddedTEManagedLinear = None
    FusedRMSNormSiLUMLP = None
    FusedRMSNormLinear = None


def build_fused_norm_linear(
    hidden_size: int,
    out_features: int,
    eps: float = 1e-5,
    *,
    return_layernorm_output: bool = False,
) -> nn.Module | None:
    """Construct TE FusedRMSNormLinear if TE is available and dims are 16-aligned."""
    if int(hidden_size) % 16 != 0 or int(out_features) % 16 != 0:
        return None
    if FusedRMSNormLinear is None:
        return None
    return FusedRMSNormLinear(
        int(hidden_size),
        int(out_features),
        eps=float(eps),
        bias=False,
        return_layernorm_output=bool(return_layernorm_output),
    )


def parent_module_for_fqn(root: Any, fqn: str) -> Any:
    """Resolve the direct parent module of a dotted fully-qualified child name."""
    cur = root
    for part in str(fqn).split(".")[:-1]:
        modules = getattr(cur, "_modules", {})
        if part in modules:
            cur = modules[part]
        else:
            cur = getattr(cur, part)
    return cur


def is_te_linear(module: Any) -> bool:
    """Return True for TE Linear or a subclass such as TEManagedLinear."""
    return bool(
        USE_TE and te is not None and hasattr(te, "Linear") and isinstance(module, te.Linear)
    )


def is_te_padded_linear(module: Any) -> bool:
    """Return True for PaddedTEManagedLinear instances."""
    return bool(
        PaddedTEManagedLinear is not None and isinstance(module, PaddedTEManagedLinear)
    )


def is_te_fused_mlp(module: Any) -> bool:
    """Return True for TE LayerNormMLP modules (excludes non-TE fused MLPs)."""
    return bool(
        USE_TE
        and te is not None
        and hasattr(te, "LayerNormMLP")
        and isinstance(module, te.LayerNormMLP)
    )


def is_te_fused_norm_linear(module: Any) -> bool:
    """Return True for TE LayerNormLinear modules (e.g., GDN2 _FusedRMSNormLinear)."""
    return bool(
        USE_TE
        and te is not None
        and hasattr(te, "LayerNormLinear")
        and isinstance(module, te.LayerNormLinear)
    )


def is_te_fp8_module(module: Any) -> bool:
    """Return True for any TE module participating in FP8 autocast and _extra_state."""
    return (
        is_te_linear(module)
        or is_te_fused_mlp(module)
        or is_te_fused_norm_linear(module)
    )
