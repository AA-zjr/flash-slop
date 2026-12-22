"""Transformer Engine managed Linear, LayerNormLinear, and LayerNormMLP modules."""

from __future__ import annotations

import contextlib
import os
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from speed.common_wgrad import (
    TRITON_AVAILABLE as _COMPRESSED_MLP_TRITON_OK,
    _fp8_fused_gdn2_frontend_norm_enabled,
    _fp8_te_linear_inplace_wgrad_enabled,
    bf16_mm_wgrad_inplace_or_return,
    can_accum_wgrad_inplace,
    record_wave19_hit,
    record_wave20_hit,
    record_wave23_fallback,
    record_wave23_hit,
)
from speed.rmsnorm.native import rmsnorm_ref

from .compressed_mlp import (
    can_use_compressed_fp8_mlp,
    compressed_fp8_mlp_apply,
    get_compressed_mlp_stats,
    record_compressed_mlp_fallback,
    record_wgrad_inplace_hit,
    te_gemm_wgrad_inplace_or_return,
)
from .runtime import (
    USE_TE,
    get_te_first_microbatch,
    is_fp8_runtime_enabled,
    te,
)
from .te_compat import (
    TE_HELPERS_IMPORT_ERROR as _FUSED_FRONTEND_IMPORT_ERROR,
    TE_HELPERS_OK as _FUSED_FRONTEND_HELPERS_OK,
    _get_te_quantized_weight,
    _quantize_te_grad,
    _te_FP8GlobalStateManager,
    _te_QuantizedTensor,
    _te_QuantizedTensorStorage,
    _te_acc_dgrad,
    _te_acc_fprop,
    _te_acc_wgrad,
    _te_apply_normalization,
    _te_cast_if_needed,
    _te_clear_tensor_data,
    _te_general_gemm,
    _te_in_recompute_phase,
    _te_is_cpu_offload_enabled,
    _te_is_custom,
    _te_is_graph_capturing,
    _te_is_recompute_enabled,
    _te_prepare_for_saving,
    _te_requires_grad,
    _te_restore_from_saved,
    _te_tex,
)


def _is_outer_ckpt_orig_fwd() -> bool:
    """Return True iff executing the discarded original forward pass of an outer checkpoint."""
    if (
        _te_is_recompute_enabled is not None
        and _te_in_recompute_phase is not None
        and bool(_te_is_recompute_enabled())
        and not bool(_te_in_recompute_phase())
    ):
        return True
    try:
        from fla.ops.kda import replay_cache

        active = getattr(replay_cache, "_ACTIVE_REPLAY", None)
        scope = active.get() if active is not None else None
        if scope is not None and getattr(scope, "replay", True) is False:
            return True
    except Exception:
        pass
    return False



def _can_use_te_linear_inplace(mod: Any, inp: torch.Tensor) -> tuple[bool, str | None]:
    """Return (eligible, reason_if_not) for TEManagedLinear in-place wgrad & dead-colwise skip."""
    if not _fp8_te_linear_inplace_wgrad_enabled():
        return False, "disabled_by_env"
    if not (USE_TE and _FUSED_FRONTEND_HELPERS_OK):
        return False, "te_helpers_unavailable"
    if not getattr(mod, "training", False) or not torch.is_grad_enabled():
        return False, "not_training_grad"
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False, "torch_compiling"
    if not is_fp8_runtime_enabled():
        return False, "fp8_runtime_disabled"
    if not _te_FP8GlobalStateManager.is_fp8_enabled():
        return False, "fp8_autocast_inactive"
    if _te_FP8GlobalStateManager.is_fp8_calibration():
        return False, "fp8_calibration_active"
    if _te_is_graph_capturing() or _te_FP8GlobalStateManager.fp8_graph_capturing():
        return False, "graph_capturing_unsupported"
    if _te_is_cpu_offload_enabled():
        return False, "cpu_offload_unsupported"

    recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
    if recipe is None or not recipe.delayed():
        return False, f"requires_delayed_scaling_recipe:{type(recipe).__name__}"

    raw_bias = getattr(mod, "bias", None)
    has_bias = bool(getattr(mod, "use_bias", False)) or (
        isinstance(raw_bias, torch.Tensor) and raw_bias.numel() > 0
    )
    if has_bias or bool(getattr(mod, "return_bias", False)):
        return False, "bias_unsupported"
    if bool(getattr(mod, "gemm_bias_unfused_add", False)):
        return False, "unfused_bias_add_unsupported"
    if int(getattr(mod, "tp_size", 1)) != 1 or bool(getattr(mod, "sequence_parallel", False)):
        return False, "tp_unsupported"
    if bool(getattr(mod, "fuse_wgrad_accumulation", False)):
        return False, "fuse_wgrad_accum_unsupported"
    wgrad_store = getattr(mod, "wgrad_store", None)
    if wgrad_store is not None and wgrad_store.delay_wgrad_compute():
        return False, "delay_wgrad_unsupported"

    if not inp.is_cuda or inp.ndim < 2:
        return False, "inp_non_cuda_or_ndim_lt_2"
    if torch.cuda.get_device_capability(inp.device) < (8, 9):
        return False, "cc_below_sm89"
    if isinstance(inp, _te_QuantizedTensor):
        return False, "prequantized_inp_unsupported"
    weight = getattr(mod, "weight", None)
    if weight is None or isinstance(weight, _te_QuantizedTensor):
        return False, "fp8_primary_weight_unsupported"

    in_features = int(getattr(mod, "in_features", 0))
    out_features = int(getattr(mod, "out_features", 0))
    if in_features <= 0 or (in_features % 16) != 0 or out_features <= 0 or (out_features % 16) != 0:
        return False, "unaligned_linear_dims"
    if int(inp.shape[-1]) != in_features:
        return False, "in_features_mismatch"
    M = int(inp.numel() // in_features)
    if M <= 0 or (M % 16) != 0:
        return False, f"unaligned_M:{M}"
    return True, None


def resolve_fused_o_proj_fp8_quantizer(
    o_proj_mod: Any,
    sample_v: torch.Tensor,
    *,
    is_outer_ckpt_orig_fwd: bool = False,
    is_grad_enabled: bool | None = None,
) -> tuple[Any | None, bool]:
    """Return ``(inp_q, need_colwise)`` when GDN-2 rmsnorm_gate can write E4M3 directly for ``o_proj``."""
    env_v = os.environ.get("GDN2_FUSED_O_PROJ_FP8_E4M3", "1").strip()
    if env_v not in ("0", "1"):
        raise ValueError(f"Invalid GDN2_FUSED_O_PROJ_FP8_E4M3={env_v!r}; expected '0' or '1'")
    if env_v != "1":
        return None, False
    if not (USE_TE and _FUSED_FRONTEND_HELPERS_OK):
        return None, False
    if o_proj_mod is None or not isinstance(o_proj_mod, TEManagedLinear) or isinstance(o_proj_mod, PaddedTEManagedLinear):
        return None, False
    grad_on = torch.is_grad_enabled() if is_grad_enabled is None else bool(is_grad_enabled)
    if not getattr(o_proj_mod, "training", False) or not grad_on:
        return None, False
    if not is_fp8_runtime_enabled() or not _te_FP8GlobalStateManager.is_fp8_enabled():
        return None, False
    if _te_FP8GlobalStateManager.is_fp8_calibration() or _te_is_cpu_offload_enabled():
        return None, False
    if _te_is_graph_capturing() or _te_FP8GlobalStateManager.fp8_graph_capturing():
        return None, False
    if not _fp8_te_linear_inplace_wgrad_enabled():
        return None, False
    recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
    if recipe is None or not recipe.delayed():
        return None, False
    if not sample_v.is_cuda or sample_v.ndim != 4:
        return None, False
    cc = torch.cuda.get_device_capability(sample_v.device)
    if cc < (8, 9) or cc[0] == 10:
        return None, False
    if not getattr(o_proj_mod, "fp8_initialized", False):
        return None, False
    try:
        inp_q = o_proj_mod._get_quantizers(False, False, True)[0]
    except Exception:
        return None, False
    if inp_q is None or _te_is_custom(inp_q):
        return None, False
    if getattr(inp_q, "scale", None) is None or getattr(inp_q, "amax", None) is None:
        return None, False
    M = int(sample_v.shape[0] * sample_v.shape[1])
    C = int(sample_v.shape[2] * sample_v.shape[3])
    if int(getattr(o_proj_mod, "in_features", 0)) != C or (M % 16) != 0 or (C % 16) != 0:
        return None, False
    weight = getattr(o_proj_mod, "weight", None)
    if weight is None or isinstance(weight, _te_QuantizedTensor):
        return None, False
    skip_col_env = os.environ.get("FP8_SKIP_DEAD_CKPT_COLWISE", "1").strip() == "1"
    skip_orig_col = bool(skip_col_env and is_outer_ckpt_orig_fwd)
    need_colwise = bool(weight.requires_grad and not skip_orig_col)
    return inp_q, need_colwise


if USE_TE:

    class TEManagedLinear(te.Linear):
        """TE Linear with FP8 weight-cache reuse, decoupled in-place wgrad, and dead-colwise skip."""

        def forward(self, inp):
            try:
                first_microbatch = get_te_first_microbatch() if self.training else None
                use_inplace, reason = _can_use_te_linear_inplace(self, inp)
                if use_inplace:
                    return _te_managed_linear_inplace_apply(self, inp, first_microbatch)
                if (
                    reason is not None
                    and reason != "disabled_by_env"
                    and self.training
                    and torch.is_grad_enabled()
                    and is_fp8_runtime_enabled()
                    and _te_FP8GlobalStateManager is not None
                    and _te_FP8GlobalStateManager.is_fp8_enabled()
                ):
                    record_wave23_fallback("te_linear_inplace_fallback_hits", reason)
                return super().forward(inp, is_first_microbatch=first_microbatch)
            finally:
                if getattr(self, "_pending_fused_fp8_inp", None) is not None:
                    self._pending_fused_fp8_inp = None


    class PaddedTEManagedLinear(TEManagedLinear):
        """TE Linear that pads out_features to a multiple of 16 (or 64 for SM120 TMA FP8)."""

        def __init__(self, in_features, out_features, *, pad_align: int = 16, **kwargs):
            logical_out = int(out_features)
            align = max(16, int(pad_align))
            padded_out = ((logical_out + align - 1) // align) * align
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
            try:
                first_microbatch = get_te_first_microbatch() if self.training else None
                use_inplace, reason = _can_use_te_linear_inplace(self, inp)
                if use_inplace:
                    return _te_managed_linear_inplace_apply(
                        self,
                        inp,
                        first_microbatch,
                        logical_out_features=self.logical_out_features,
                    )
                if (
                    reason is not None
                    and reason != "disabled_by_env"
                    and self.training
                    and torch.is_grad_enabled()
                    and is_fp8_runtime_enabled()
                    and _te_FP8GlobalStateManager is not None
                    and _te_FP8GlobalStateManager.is_fp8_enabled()
                ):
                    record_wave23_fallback("te_linear_inplace_fallback_hits", reason)
                return super(TEManagedLinear, self).forward(inp, is_first_microbatch=first_microbatch)[
                    ..., : self.logical_out_features
                ]
            finally:
                if getattr(self, "_pending_fused_fp8_inp", None) is not None:
                    self._pending_fused_fp8_inp = None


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

        def can_fuse_residual_add(self, inp: torch.Tensor, attn_delta: torch.Tensor | None = None) -> bool:
            if os.environ.get("FP8_MLP_FUSE_RESIDUAL_ADD", "1").strip().lower() != "1":
                return False
            ok, _ = can_use_compressed_fp8_mlp(self, inp, attn_delta)
            return ok

        def _forward_te_base(self, inp: torch.Tensor) -> torch.Tensor:
            first_microbatch = get_te_first_microbatch() if self.training else None
            out = super().forward(inp, is_first_microbatch=first_microbatch)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out

        def forward_residual(self, inp: torch.Tensor, attn_delta: torch.Tensor | None = None) -> torch.Tensor:
            fuse_add = os.environ.get("FP8_MLP_FUSE_RESIDUAL_ADD", "1").strip().lower() == "1"
            ok, reason = (
                can_use_compressed_fp8_mlp(self, inp, attn_delta)
                if fuse_add
                else (False, "disabled_by_env:FP8_MLP_FUSE_RESIDUAL_ADD")
            )
            if ok:
                return compressed_fp8_mlp_apply(self, inp, attn_delta, add_residual_out=True)
            req = os.environ.get("FP8_REQUIRE_COMPRESSED_MLP", "0").strip().lower() == "1"
            if req and self.training and torch.is_grad_enabled():
                raise RuntimeError(
                    f"FP8_REQUIRE_COMPRESSED_MLP=1 but compressed FP8 MLP cannot run ({reason})"
                )
            if (
                fuse_add
                and os.environ.get("FP8_MLP_COMPRESS_ACT", "1").strip().lower() == "1"
                and is_fp8_runtime_enabled()
                and reason is not None
            ):
                record_compressed_mlp_fallback(reason)
            x_sum = (inp + attn_delta) if attn_delta is not None else inp
            return x_sum + self._forward_te_base(x_sum)

        def forward(self, inp):
            ok, reason = can_use_compressed_fp8_mlp(self, inp, None)
            if ok:
                return compressed_fp8_mlp_apply(self, inp, None, add_residual_out=False)
            req = os.environ.get("FP8_REQUIRE_COMPRESSED_MLP", "0").strip().lower() == "1"
            if req and self.training and torch.is_grad_enabled():
                raise RuntimeError(
                    f"FP8_REQUIRE_COMPRESSED_MLP=1 but compressed FP8 MLP cannot run ({reason})"
                )
            if (
                os.environ.get("FP8_MLP_COMPRESS_ACT", "1").strip().lower() == "1"
                and is_fp8_runtime_enabled()
                and reason is not None
            ):
                record_compressed_mlp_fallback(reason)
            return self._forward_te_base(inp)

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



if USE_TE and _FUSED_FRONTEND_HELPERS_OK:

    class _TEManagedLinearInplaceFunc(torch.autograd.Function):
        """TE FP8 Linear autograd with decoupled in-place wgrad and dead-colwise skip."""

        @staticmethod
        def forward(
            ctx,
            inp: torch.Tensor,
            weight: torch.Tensor,
            non_tensor_args: tuple[Any, ...],
        ) -> torch.Tensor:
            (
                mod,
                is_first_microbatch,
                skip_fp8_weight_update,
                is_grad_enabled,
                activation_dtype,
                inp_q,
                w_q,
                go_q,
                recipe,
                logical_out_features,
            ) = non_tensor_args

            if ctx is not None:
                ctx.set_materialize_grads(False)

            in_features = int(mod.in_features)
            out_features = int(mod.out_features)
            eff_out_features = out_features if logical_out_features is None else int(logical_out_features)
            inp_shape = inp.shape
            inp_dtype = inp.dtype
            inp_requires_grad = bool(inp.requires_grad)
            w_requires_grad = bool(weight.requires_grad)
            M_inp = int(inp.numel() // in_features)

            _skip_ckpt_col_env = os.environ.get("FP8_SKIP_DEAD_CKPT_COLWISE", "1").strip()
            if _skip_ckpt_col_env not in ("0", "1"):
                raise ValueError(
                    f"Invalid FP8_SKIP_DEAD_CKPT_COLWISE={_skip_ckpt_col_env!r}; expected '0' or '1'"
                )
            _dev_cc = torch.cuda.get_device_capability(inp.device)
            _supports_col_skip = bool(_dev_cc[0] != 10 and _dev_cc >= (8, 9))
            _skip_orig_col = (
                _skip_ckpt_col_env == "1"
                and is_grad_enabled
                and _supports_col_skip
                and _is_outer_ckpt_orig_fwd()
            )
            need_inp_colwise = bool(is_grad_enabled and w_requires_grad and not _skip_orig_col)
            pre_pkg = getattr(mod, "_pending_fused_fp8_inp", None)
            if pre_pkg is not None:
                mod._pending_fused_fp8_inp = None
            inp_fp8 = None
            pre_col_save = None
            pre_sinv_save = None
            if pre_pkg is not None:
                pre_row, pre_col_t, pre_sinv, pre_s_ptr, pre_a_ptr, pre_m, pre_c, pre_col = pre_pkg
                pre_pkg = None
                if (
                    pre_s_ptr == int(inp_q.scale.data_ptr())
                    and pre_a_ptr == int(inp_q.amax.data_ptr())
                    and pre_m == M_inp
                    and pre_c == in_features
                    and bool(pre_col) == need_inp_colwise
                ):
                    from .compressed_mlp import _wrap_fp8_storage

                    inp_fp8 = _wrap_fp8_storage(pre_row, None, inp_q, pre_sinv, inp_q.dtype)
                    pre_col_save = pre_col_t
                    pre_sinv_save = pre_sinv
                    record_wave23_hit("gdn2_o_proj_fp8_e4m3_hits")
                else:
                    record_wave23_fallback(
                        "gdn2_o_proj_fp8_e4m3_fallback_hits",
                        f"pre_fp8_mismatch:m={pre_m}/{M_inp},c={pre_c}/{in_features},col={pre_col}/{need_inp_colwise}",
                    )
                del pre_row, pre_col_t, pre_sinv
            if inp_fp8 is None:
                inp_2d = _te_cast_if_needed(inp.reshape(-1, in_features), activation_dtype).contiguous()
                inp_q.set_usage(rowwise=True, columnwise=need_inp_colwise)
                inp_fp8 = inp_q(inp_2d)
            if _skip_orig_col and w_requires_grad:
                record_wave23_hit("te_linear_inplace_skip_col_hits")

            w_colwise = bool(
                (is_grad_enabled and inp_requires_grad)
                or (_te_is_recompute_enabled() and not _te_in_recompute_phase())
            )
            w_fp8 = _get_te_quantized_weight(
                mod,
                weight,
                w_q,
                is_first_microbatch=is_first_microbatch,
                skip_fp8_weight_update=skip_fp8_weight_update,
                columnwise_usage=w_colwise,
                activation_dtype=activation_dtype,
            )

            fprop_split_acc = _te_acc_fprop
            if hasattr(recipe, "fp8_gemm_fprop"):
                fprop_split_acc = recipe.fp8_gemm_fprop.use_split_accumulator

            out_2d, *_ = _te_general_gemm(
                w_fp8,
                inp_fp8,
                out_dtype=activation_dtype,
                use_split_accumulator=fprop_split_acc,
            )

            if is_grad_enabled and ctx is not None:
                if w_requires_grad and pre_sinv_save is not None:
                    # Fused E4M3 handoff: immediately release rowwise buffer (40 MiB @ T=16K)
                    # and wrap ONLY the pre-transposed columnwise tensor for backward wgrad.
                    if pre_col_save is not None:
                        _te_clear_tensor_data(inp_fp8)
                        from .compressed_mlp import _wrap_fp8_storage

                        inp_fp8 = _wrap_fp8_storage(None, pre_col_save, inp_q, pre_sinv_save, inp_q.dtype)
                    else:
                        raw_d = getattr(inp_fp8, "_data", None)
                        if raw_d is not None and raw_d.is_contiguous() and raw_d.ndim >= 2:
                            inp_fp8._transpose = raw_d.view(raw_d.shape[-1], -1)
                            inp_fp8._transpose_invalid = False
                            inp_fp8._data = None
                    pre_col_save = None
                    pre_sinv_save = None
                elif w_requires_grad and isinstance(inp_fp8, _te_QuantizedTensorStorage):
                    if need_inp_colwise:
                        inp_fp8.update_usage(rowwise_usage=False, columnwise_usage=True)
                    else:
                        raw_d = getattr(inp_fp8, "_data", None)
                        if raw_d is not None and raw_d.is_contiguous() and raw_d.ndim >= 2:
                            inp_fp8._transpose = raw_d.view(raw_d.shape[-1], -1)
                            inp_fp8._transpose_invalid = False
                            inp_fp8._data = None
                else:
                    if isinstance(inp_fp8, _te_QuantizedTensorStorage):
                        _te_clear_tensor_data(inp_fp8)
                    inp_fp8 = None
                    pre_col_save = None
                    pre_sinv_save = None

                saved_w = w_fp8 if inp_requires_grad else None
                tensors_to_save, tensor_objects = _te_prepare_for_saving(
                    inp_fp8,
                    saved_w,
                )
                ctx.save_for_backward(*tensors_to_save)
                ctx.tensor_objects = tensor_objects

                ctx.inp_shape = inp_shape
                ctx.inp_dtype = inp_dtype
                ctx.w_dtype = weight.dtype
                ctx.activation_dtype = activation_dtype
                ctx.fp8_recipe = recipe
                ctx.requires_dgrad = inp_requires_grad
                ctx.requires_wgrad = w_requires_grad
                ctx.weight_param = weight
                ctx.go_q = go_q
                ctx.padded_out_features = out_features
                ctx.logical_out_features = eff_out_features

                ctx.reduce_and_update_bwd_fp8_tensors = False
                if _te_requires_grad(inp, weight):
                    _first_fp8_module = _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE
                    ctx.reduce_and_update_bwd_fp8_tensors = (
                        _te_FP8GlobalStateManager.is_first_fp8_module()
                    )
                    if _te_in_recompute_phase():
                        _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE = _first_fp8_module

            record_wave23_hit("te_linear_inplace_fwd_hits")
            if eff_out_features < out_features:
                return out_2d[:, :eff_out_features].view(*inp_shape[:-1], eff_out_features)
            return out_2d.view(*inp_shape[:-1], out_features)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor | None):
            inp_fp8, w_fp8 = _te_restore_from_saved(ctx.tensor_objects, ctx.saved_tensors)
            ctx.tensor_objects = None

            if grad_out is None:
                if inp_fp8 is not None and isinstance(inp_fp8, _te_QuantizedTensorStorage):
                    _te_clear_tensor_data(inp_fp8)
                return (None, None, None)

            recipe = ctx.fp8_recipe
            dgrad_split_acc = (
                recipe.fp8_gemm_dgrad.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_dgrad")
                else _te_acc_dgrad
            )
            wgrad_split_acc = (
                recipe.fp8_gemm_wgrad.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_wgrad")
                else _te_acc_wgrad
            )

            dx = None
            dw_ret = None
            if ctx.requires_dgrad or ctx.requires_wgrad:
                grad_out_c = _te_cast_if_needed(grad_out, ctx.activation_dtype)
                if ctx.logical_out_features < ctx.padded_out_features:
                    m_go = int(grad_out_c.numel() // ctx.logical_out_features)
                    padded_go = grad_out_c.new_zeros((m_go, ctx.padded_out_features))
                    padded_go[:, : ctx.logical_out_features].copy_(
                        grad_out_c.reshape(m_go, ctx.logical_out_features)
                    )
                    grad_out_c = padded_go
                grad_fp8 = _quantize_te_grad(
                    grad_out_c, ctx.go_q, need_wgrad=ctx.requires_wgrad
                )

                if ctx.requires_dgrad:
                    if isinstance(grad_fp8, _te_QuantizedTensorStorage):
                        grad_fp8.update_usage(rowwise_usage=True)
                    if isinstance(w_fp8, _te_QuantizedTensorStorage):
                        w_fp8.update_usage(columnwise_usage=True)
                    dx_2d, *_ = _te_general_gemm(
                        w_fp8,
                        grad_fp8,
                        layout="NN",
                        grad=True,
                        out=None,
                        out_dtype=ctx.activation_dtype,
                        accumulate=False,
                        use_split_accumulator=dgrad_split_acc,
                    )
                    dx = _te_cast_if_needed(dx_2d, ctx.inp_dtype).view(ctx.inp_shape)

                if ctx.requires_wgrad:
                    if inp_fp8 is None:
                        raise RuntimeError(
                            "inp_fp8 columnwise storage missing in _TEManagedLinearInplaceFunc.backward; "
                            "unexpected backward on outer-ckpt orig_fwd"
                        )
                    if isinstance(inp_fp8, _te_QuantizedTensorStorage):
                        inp_fp8.update_usage(columnwise_usage=True)
                    if isinstance(grad_fp8, _te_QuantizedTensorStorage):
                        grad_fp8.update_usage(columnwise_usage=True)
                    dw_ret = te_gemm_wgrad_inplace_or_return(
                        inp_fp8,
                        grad_fp8,
                        ctx.weight_param,
                        act_dtype=ctx.activation_dtype,
                        w_dtype=ctx.w_dtype,
                        split_acc=wgrad_split_acc,
                    )
                    if dw_ret is None:
                        record_wave23_hit("te_linear_inplace_wgrad_hits")

            if inp_fp8 is not None and isinstance(inp_fp8, _te_QuantizedTensorStorage):
                _te_clear_tensor_data(inp_fp8)

            record_wave23_hit("te_linear_inplace_bwd_hits")

            if ctx.reduce_and_update_bwd_fp8_tensors and not _te_is_graph_capturing():
                _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)

            return (dx, dw_ret, None)

    def _te_managed_linear_inplace_apply(
        mod: Any,
        inp: torch.Tensor,
        is_first_microbatch: bool | None,
        *,
        logical_out_features: int | None = None,
    ) -> torch.Tensor:
        is_grad_enabled = torch.is_grad_enabled()
        allow_nc = getattr(mod, "_pending_fused_fp8_inp", None) is not None
        with mod.prepare_forward(inp, allow_non_contiguous=allow_nc) as inp_in:
            inp_q, w_q, _, _, _, go_q = mod._get_quantizers(False, False, is_grad_enabled)
            if (
                inp_q is None
                or w_q is None
                or (is_grad_enabled and go_q is None)
                or _te_is_custom(inp_q)
                or _te_is_custom(w_q)
                or (go_q is not None and _te_is_custom(go_q))
            ):
                raise RuntimeError(
                    "Custom or missing TE quantizer is not supported by _TEManagedLinearInplaceFunc"
                )
            recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
            non_tensor_args = (
                mod,
                is_first_microbatch,
                None,
                is_grad_enabled,
                mod.activation_dtype,
                inp_q,
                w_q,
                go_q,
                recipe,
                logical_out_features,
            )
            return _TEManagedLinearInplaceFunc.apply(inp_in, mod.weight, non_tensor_args)

    class _FusedRMSNormTELinearFunc(torch.autograd.Function):
        """Single-pass RMSNorm + SM89+ TE DelayedScaling FP8 Linear (supports padded out + residual_passthrough)."""

        @staticmethod
        def forward(
            ctx,
            inp: torch.Tensor,
            ln_weight: torch.Tensor,
            weight: torch.Tensor,
            non_tensor_args: tuple[Any, ...],
        ):
            from .norm_fp8 import gdn2_frontend_rmsnorm_fp8_fwd

            (
                mod,
                eps,
                is_first_microbatch,
                is_grad_enabled,
                activation_dtype,
                inp_q,
                w_q,
                go_q,
                recipe,
                logical_out_features,
                residual_passthrough,
                return_norm_bf16,
            ) = non_tensor_args

            if ctx is not None:
                ctx.set_materialize_grads(False)

            in_features = int(mod.in_features)
            out_features = int(mod.out_features)
            eff_out_features = out_features if logical_out_features is None else int(logical_out_features)
            inp_shape = inp.shape
            inp_dtype = inp.dtype
            inp_requires_grad = bool(inp.requires_grad)
            ln_w_requires_grad = bool(ln_weight.requires_grad)
            w_requires_grad = bool(weight.requires_grad)
            needs_dx_norm = bool(is_grad_enabled and (inp_requires_grad or ln_w_requires_grad))

            _skip_ckpt_col_env = os.environ.get("FP8_SKIP_DEAD_CKPT_COLWISE", "1").strip()
            _dev_cc = torch.cuda.get_device_capability(inp.device)
            _supports_col_skip = bool(_dev_cc[0] != 10 and _dev_cc >= (8, 9))
            _skip_orig_col = (
                _skip_ckpt_col_env == "1"
                and is_grad_enabled
                and _supports_col_skip
                and _is_outer_ckpt_orig_fwd()
            )
            need_inp_colwise = bool(is_grad_enabled and w_requires_grad and not _skip_orig_col)

            inp_cast = _te_cast_if_needed(inp, activation_dtype)
            x2d = _as_strided_2d_last_contig(inp_cast, in_features)
            ln_w_cast = _te_cast_if_needed(ln_weight, activation_dtype).contiguous()
            y_bf16, y_fp8, rstd = gdn2_frontend_rmsnorm_fp8_fwd(
                x2d,
                ln_w_cast,
                float(eps),
                inp_q,
                need_bf16=bool(return_norm_bf16),
                need_rstd=needs_dx_norm,
                need_colwise=need_inp_colwise,
            )

            w_colwise = bool(
                needs_dx_norm
                or (_te_is_recompute_enabled() and not _te_in_recompute_phase())
            )
            w_fp8 = _get_te_quantized_weight(
                mod,
                weight,
                w_q,
                is_first_microbatch=is_first_microbatch,
                skip_fp8_weight_update=None,
                columnwise_usage=w_colwise,
                activation_dtype=activation_dtype,
            )

            fprop_split_acc = (
                recipe.fp8_gemm_fprop.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_fprop")
                else _te_acc_fprop
            )
            out_2d, *_ = _te_general_gemm(
                w_fp8,
                y_fp8,
                out_dtype=activation_dtype,
                use_split_accumulator=fprop_split_acc,
            )

            if is_grad_enabled and ctx is not None:
                if w_requires_grad and isinstance(y_fp8, _te_QuantizedTensorStorage):
                    if need_inp_colwise:
                        y_fp8.update_usage(rowwise_usage=False, columnwise_usage=True)
                    else:
                        raw_d = getattr(y_fp8, "_data", None)
                        if raw_d is not None and raw_d.is_contiguous() and raw_d.ndim >= 2:
                            y_fp8._transpose = raw_d.view(raw_d.shape[-1], -1)
                            y_fp8._transpose_invalid = False
                            y_fp8._data = None
                else:
                    if isinstance(y_fp8, _te_QuantizedTensorStorage):
                        _te_clear_tensor_data(y_fp8)
                    y_fp8 = None

                saved_w = w_fp8 if needs_dx_norm else None
                tensors_to_save, tensor_objects = _te_prepare_for_saving(
                    x2d if needs_dx_norm else None,
                    ln_w_cast if needs_dx_norm else None,
                    rstd if needs_dx_norm else None,
                    y_fp8,
                    saved_w,
                )
                ctx.save_for_backward(*tensors_to_save)
                ctx.tensor_objects = tensor_objects
                ctx.inp_shape = inp_shape
                ctx.inp_dtype = inp_dtype
                ctx.ln_w_dtype = ln_weight.dtype
                ctx.w_dtype = weight.dtype
                ctx.activation_dtype = activation_dtype
                ctx.fp8_recipe = recipe
                ctx.requires_dgrad = inp_requires_grad
                ctx.requires_ln_wgrad = ln_w_requires_grad
                ctx.requires_wgrad = w_requires_grad
                ctx.ln_weight_param = ln_weight
                ctx.weight_param = weight
                ctx.go_q = go_q
                ctx.padded_out_features = out_features
                ctx.logical_out_features = eff_out_features
                ctx.residual_passthrough = bool(residual_passthrough)
                ctx.return_norm_bf16 = bool(return_norm_bf16)

                ctx.reduce_and_update_bwd_fp8_tensors = False
                if _te_requires_grad(inp, ln_weight, weight):
                    _first = _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE
                    ctx.reduce_and_update_bwd_fp8_tensors = _te_FP8GlobalStateManager.is_first_fp8_module()
                    if _te_in_recompute_phase():
                        _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE = _first

            out_view = (
                out_2d[:, :eff_out_features].view(*inp_shape[:-1], eff_out_features)
                if eff_out_features < out_features
                else out_2d.view(*inp_shape[:-1], out_features)
            )
            if return_norm_bf16:
                assert y_bf16 is not None
                y_norm_det = y_bf16.detach().view(*inp_shape)
                if ctx is not None:
                    ctx.mark_non_differentiable(y_norm_det)
                return out_view, y_norm_det
            if residual_passthrough:
                return out_view, inp.view_as(inp)
            return out_view

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor | None, grad_second: torch.Tensor | None = None):
            from speed.model.residual_passthrough import record_residual_bwd_fused

            from .norm_fp8 import gdn2_frontend_rmsnorm_bwd

            grad_x_res = grad_second if ctx.residual_passthrough else None

            x2d, ln_w_cast, rstd, y_fp8, w_fp8 = _te_restore_from_saved(
                ctx.tensor_objects, ctx.saved_tensors
            )
            ctx.tensor_objects = None

            if grad_out is None:
                if y_fp8 is not None and isinstance(y_fp8, _te_QuantizedTensorStorage):
                    _te_clear_tensor_data(y_fp8)
                dx_only = grad_x_res if (ctx.requires_dgrad and grad_x_res is not None) else None
                return (dx_only, None, None, None)

            recipe = ctx.fp8_recipe
            dgrad_split_acc = (
                recipe.fp8_gemm_dgrad.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_dgrad")
                else _te_acc_dgrad
            )
            wgrad_split_acc = (
                recipe.fp8_gemm_wgrad.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_wgrad")
                else _te_acc_wgrad
            )

            dx = None
            d_ln_w = None
            dw_ret = None
            needs_dx_norm = bool(ctx.requires_dgrad or ctx.requires_ln_wgrad)

            if needs_dx_norm or ctx.requires_wgrad:
                grad_out_c = _te_cast_if_needed(grad_out, ctx.activation_dtype)
                if ctx.logical_out_features < ctx.padded_out_features:
                    m_go = int(grad_out_c.numel() // ctx.logical_out_features)
                    padded_go = grad_out_c.new_zeros((m_go, ctx.padded_out_features))
                    padded_go[:, : ctx.logical_out_features].copy_(
                        grad_out_c.reshape(m_go, ctx.logical_out_features)
                    )
                    grad_out_c = padded_go
                grad_fp8 = _quantize_te_grad(
                    grad_out_c, ctx.go_q, need_wgrad=ctx.requires_wgrad
                )

                if needs_dx_norm:
                    if isinstance(grad_fp8, _te_QuantizedTensorStorage):
                        grad_fp8.update_usage(rowwise_usage=True)
                    if isinstance(w_fp8, _te_QuantizedTensorStorage):
                        w_fp8.update_usage(columnwise_usage=True)
                    dx_norm_2d, *_ = _te_general_gemm(
                        w_fp8,
                        grad_fp8,
                        layout="NN",
                        grad=True,
                        out=None,
                        out_dtype=ctx.activation_dtype,
                        accumulate=False,
                        use_split_accumulator=dgrad_split_acc,
                    )
                    dx_res_2d = (
                        _te_cast_if_needed(grad_x_res, ctx.activation_dtype).reshape_as(x2d)
                        if (ctx.residual_passthrough and grad_x_res is not None)
                        else None
                    )
                    dx_2d, d_ln_w = gdn2_frontend_rmsnorm_bwd(
                        dx_norm_2d,
                        x2d,
                        ln_w_cast,
                        rstd,
                        ln_weight_param=ctx.ln_weight_param,
                        ln_w_dtype=ctx.ln_w_dtype,
                        requires_dgrad=ctx.requires_dgrad,
                        requires_ln_wgrad=ctx.requires_ln_wgrad,
                        dx_residual=dx_res_2d,
                        record_stats=True,
                    )
                    if dx_res_2d is not None:
                        record_residual_bwd_fused()
                    if dx_2d is not None:
                        dx = _te_cast_if_needed(dx_2d, ctx.inp_dtype).view(ctx.inp_shape)

                if ctx.requires_wgrad:
                    if y_fp8 is None:
                        raise RuntimeError(
                            "y_fp8 columnwise storage missing in _FusedRMSNormTELinearFunc.backward"
                        )
                    if isinstance(y_fp8, _te_QuantizedTensorStorage):
                        y_fp8.update_usage(columnwise_usage=True)
                    if isinstance(grad_fp8, _te_QuantizedTensorStorage):
                        grad_fp8.update_usage(columnwise_usage=True)
                    dw_ret = te_gemm_wgrad_inplace_or_return(
                        y_fp8,
                        grad_fp8,
                        ctx.weight_param,
                        act_dtype=ctx.activation_dtype,
                        w_dtype=ctx.w_dtype,
                        split_acc=wgrad_split_acc,
                    )

            if y_fp8 is not None and isinstance(y_fp8, _te_QuantizedTensorStorage):
                _te_clear_tensor_data(y_fp8)

            if ctx.reduce_and_update_bwd_fp8_tensors and not _te_is_graph_capturing():
                _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)

            return (dx, d_ln_w, dw_ret, None)


class _FusedRMSNormPassthroughFunc(torch.autograd.Function):
    """Triton RMSNorm with fused block residual-stream gradient pass-through for BF16 linear frontends."""

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        ln_weight: torch.Tensor,
        eps: float,
        ln_weight_param: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from speed.rmsnorm.triton_kernel import _rmsnorm_fwd_kernel, _rmsnorm_num_warps

        ctx.set_materialize_grads(False)
        x_c = inp.contiguous()
        w_c = ln_weight.contiguous()
        n_cols = int(x_c.shape[-1])
        n_rows = int(x_c.numel() // n_cols)
        out = torch.empty_like(x_c)
        rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        block_size = max(128, 1 << (n_cols - 1).bit_length())
        nw = _rmsnorm_num_warps(block_size)
        _rmsnorm_fwd_kernel[(n_rows,)](
            x_c,
            w_c,
            out,
            rstd,
            n_cols,
            float(eps),
            BLOCK_SIZE=block_size,
            num_warps=nw,
        )
        ctx.save_for_backward(x_c, w_c, rstd)
        ctx.inp_shape = inp.shape
        ctx.inp_dtype = inp.dtype
        ctx.ln_w_dtype = ln_weight.dtype
        ctx.ln_weight_param = ln_weight_param
        return out, inp.view_as(inp)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_x_res: torch.Tensor | None):
        from speed.model.residual_passthrough import record_residual_bwd_fused
        from .norm_fp8 import gdn2_frontend_rmsnorm_bwd

        x_c, w_c, rstd = ctx.saved_tensors
        req_dx = bool(ctx.needs_input_grad[0])
        req_dw = bool(ctx.needs_input_grad[1])
        if grad_out is None:
            dx = grad_x_res.to(dtype=ctx.inp_dtype).view(ctx.inp_shape) if (req_dx and grad_x_res is not None) else None
            return (dx, None, None, None)

        n_cols = int(x_c.shape[-1])
        x2d = x_c.reshape(-1, n_cols)
        dy_2d = grad_out.to(dtype=x_c.dtype).reshape_as(x2d)
        dx_res_2d = (
            grad_x_res.to(dtype=x_c.dtype).reshape_as(x2d)
            if grad_x_res is not None
            else None
        )
        dx_2d, d_ln_w = gdn2_frontend_rmsnorm_bwd(
            dy_2d,
            x2d,
            w_c.to(dtype=x_c.dtype),
            rstd,
            ln_weight_param=ctx.ln_weight_param,
            ln_w_dtype=ctx.ln_w_dtype,
            requires_dgrad=req_dx,
            requires_ln_wgrad=req_dw,
            dx_residual=dx_res_2d,
            record_stats=True,
        )
        if dx_res_2d is not None:
            record_residual_bwd_fused()
        dx = dx_2d.to(dtype=ctx.inp_dtype).view(ctx.inp_shape) if dx_2d is not None else None
        return (dx, d_ln_w, None, None)


def _as_strided_2d_last_contig(x: torch.Tensor, in_features: int) -> torch.Tensor:
    """Return a zero-copy 2D view ``[M, in_features]`` with ``stride(1) == 1`` when possible."""
    if x.ndim == 2 and int(x.stride(1)) == 1 and int(x.shape[1]) == int(in_features):
        return x
    if (
        x.ndim == 3
        and int(x.shape[2]) == int(in_features)
        and int(x.stride(2)) == 1
        and (int(x.shape[0]) == 1 or int(x.stride(0)) == int(x.shape[1]) * int(x.stride(1)))
    ):
        return x.as_strided((int(x.shape[0]) * int(x.shape[1]), int(in_features)), (int(x.stride(1)), 1))
    return x.reshape(-1, int(in_features)).contiguous()


def parse_umolt_fused_mla_frontend_env() -> tuple[str, bool]:
    """Parse UMOLT_FUSED_MLA_FRONTEND / UMOLT_REQUIRE_FUSED_MLA_FRONTEND (fail-closed)."""
    mode = os.environ.get("UMOLT_FUSED_MLA_FRONTEND", "auto").strip().lower()
    if mode not in ("auto", "1", "0"):
        raise ValueError(f"Invalid UMOLT_FUSED_MLA_FRONTEND={mode!r}; expected auto|1|0")
    req_raw = os.environ.get("UMOLT_REQUIRE_FUSED_MLA_FRONTEND", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(
            f"Invalid UMOLT_REQUIRE_FUSED_MLA_FRONTEND={req_raw!r}; expected '0' or '1'"
        )
    req = req_raw == "1"
    if req and mode == "0":
        raise RuntimeError(
            "UMOLT_REQUIRE_FUSED_MLA_FRONTEND=1 conflicts with UMOLT_FUSED_MLA_FRONTEND=0"
        )
    return mode, req


def fused_rmsnorm_te_linear(
    x: torch.Tensor,
    norm_mod: nn.Module | None,
    linear_mod: nn.Module,
    *,
    owner: str = "umolt_mla",
    allow_residual_passthrough: bool = True,
    return_norm_bf16: bool = False,
) -> Any:
    """Run fused RMSNorm -> TE DelayedScaling FP8 Linear with optional strided input,
    detached BF16 norm return (for logical history), and residual pass-through.

    When ``return_norm_bf16=True``, returns ``(linear_out, norm_bf16_detached)``.
    When ``linear_mod`` is a plain BF16 ``nn.Linear`` (e.g. ``mla_qkv_a_precision='bf16'``),
    still fuses the block residual-stream gradient pass-through into Triton RMSNorm backward
    before calling ``linear_mod(y_norm)``.
    """
    if return_norm_bf16 and allow_residual_passthrough:
        raise RuntimeError("fused_rmsnorm_te_linear: return_norm_bf16 and allow_residual_passthrough are mutually exclusive")
    if norm_mod is None:
        out = linear_mod(x)
        return (out, x.detach()) if return_norm_bf16 else out

    is_umolt_owner = str(owner).startswith("umolt_")
    fe_mode, req_fe = parse_umolt_fused_mla_frontend_env() if is_umolt_owner else ("auto", False)
    want_fp8_fusion = (fe_mode != "0")

    bypass_reason: str | None = None
    if want_fp8_fusion:
        if (
            USE_TE
            and _FUSED_FRONTEND_HELPERS_OK
            and _COMPRESSED_MLP_TRITON_OK
            and TEManagedLinear is not None
            and isinstance(linear_mod, TEManagedLinear)
            and hasattr(norm_mod, "weight")
            and hasattr(norm_mod, "eps")
            and not bool(getattr(norm_mod, "zero_centered_gamma", False))
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and int(x.shape[-1]) <= 4096
        ):
            ok, reason = _can_use_te_linear_inplace(linear_mod, x)
            if ok:
                from speed.mla.kernels_bshd import _WAVE24_MLA_STATS
                from speed.model.residual_passthrough import claim_residual_passthrough

                is_grad_enabled = torch.is_grad_enabled()
                first_mb = get_te_first_microbatch() if linear_mod.training else None
                log_out = getattr(linear_mod, "logical_out_features", None)
                with linear_mod.prepare_forward(x, allow_non_contiguous=True) as x_in:
                    inp_q, w_q, _, _, _, go_q = linear_mod._get_quantizers(False, False, is_grad_enabled)
                    if not (
                        inp_q is None
                        or w_q is None
                        or (is_grad_enabled and go_q is None)
                        or _te_is_custom(inp_q)
                        or _te_is_custom(w_q)
                        or (go_q is not None and _te_is_custom(go_q))
                    ):
                        res_req = claim_residual_passthrough(x, owner) if allow_residual_passthrough else None
                        use_pt = res_req is not None
                        recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
                        non_tensor_args = (
                            linear_mod,
                            float(norm_mod.eps),
                            first_mb,
                            is_grad_enabled,
                            linear_mod.activation_dtype,
                            inp_q,
                            w_q,
                            go_q,
                            recipe,
                            log_out,
                            use_pt,
                            bool(return_norm_bf16),
                        )
                        res = _FusedRMSNormTELinearFunc.apply(
                            x_in, norm_mod.weight, linear_mod.weight, non_tensor_args
                        )
                        if is_umolt_owner:
                            _WAVE24_MLA_STATS["umolt_fp8_norm_linear_hits"] += 1
                            if not x.is_contiguous():
                                _WAVE24_MLA_STATS["umolt_fp8_norm_linear_strided_hits"] += 1
                        if return_norm_bf16:
                            return res
                        if use_pt:
                            out_t, x_res = res
                            res_req.publish(x_res)
                            return out_t
                        return res
                    bypass_reason = "unsupported_te_quantizer"
            else:
                bypass_reason = reason or "te_linear_inplace_ineligible"
        else:
            bypass_reason = "non_te_or_non_bf16_cuda"
    else:
        bypass_reason = "disabled_by_env"

    if (
        is_umolt_owner
        and want_fp8_fusion
        and TEManagedLinear is not None
        and isinstance(linear_mod, TEManagedLinear)
        and x.is_cuda
        and getattr(linear_mod, "training", False)
        and torch.is_grad_enabled()
        and is_fp8_runtime_enabled()
        and _te_FP8GlobalStateManager is not None
        and _te_FP8GlobalStateManager.is_fp8_enabled()
    ):
        from speed.mla.kernels_bshd import _WAVE24_MLA_STATS

        _WAVE24_MLA_STATS["umolt_fp8_norm_linear_fallback_hits"] += 1
        _WAVE24_MLA_STATS["last_fallback_reason"] = f"{owner}:{bypass_reason}"
        if req_fe:
            raise RuntimeError(
                f"UMOLT_REQUIRE_FUSED_MLA_FRONTEND=1 but {owner} bypassed fused FP8 norm+linear: {bypass_reason}"
            )

    if (
        allow_residual_passthrough
        and _COMPRESSED_MLP_TRITON_OK
        and torch.is_grad_enabled()
        and x.is_cuda
        and x.requires_grad
        and hasattr(norm_mod, "weight")
        and hasattr(norm_mod, "eps")
        and not bool(getattr(norm_mod, "zero_centered_gamma", False))
        and int(x.shape[-1]) <= 4096
    ):
        from speed.model.residual_passthrough import claim_residual_passthrough

        res_req = claim_residual_passthrough(x, owner)
        if res_req is not None:
            y_norm, x_res = _FusedRMSNormPassthroughFunc.apply(
                x, norm_mod.weight, float(norm_mod.eps), norm_mod.weight
            )
            res_req.publish(x_res)
            return linear_mod(y_norm)
    y_norm = norm_mod(x)
    out = linear_mod(y_norm)
    return (out, y_norm.detach()) if return_norm_bf16 else out



# Backward-compatible lazy re-exports for GDN-2 TE frontend moved to gdn2_frontend.py.
_GDN2_FRONTEND_EXPORTS = frozenset({
    "_FusedGDN2SplitTEFrontendFunc",
    "_check_te_fp8_gemm_linear",
    "_try_recover_contiguous_concat",
    "can_use_fused_gdn2_te_frontend",
    "te_fused_gdn2_frontend_apply",
})


def __getattr__(name: str) -> Any:
    if name in _GDN2_FRONTEND_EXPORTS:
        from . import gdn2_frontend as _gf

        return getattr(_gf, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
