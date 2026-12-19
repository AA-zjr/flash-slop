from __future__ import annotations

import contextlib
import os
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from speed.rmsnorm.native import rmsnorm_ref

from .compressed_mlp import (
    TRITON_AVAILABLE as _COMPRESSED_MLP_TRITON_OK,
    _fp8_fused_gdn2_frontend_norm_enabled,
    _fp8_te_linear_inplace_wgrad_enabled,
    bf16_mm_wgrad_inplace_or_return,
    can_accum_wgrad_inplace,
    can_use_compressed_fp8_mlp,
    compressed_fp8_mlp_apply,
    gdn2_frontend_rmsnorm_bwd,
    gdn2_frontend_rmsnorm_fp8_fwd,
    gdn2_rmsnorm_bf16_fp8_nograd_fwd,
    get_compressed_mlp_stats,
    record_compressed_mlp_fallback,
    record_wgrad_inplace_hit,
    record_wave19_hit,
    record_wave20_hit,
    record_wave23_fallback,
    record_wave23_hit,
    te_gemm_wgrad_inplace_or_return,
)
from .runtime import (
    USE_TE,
    get_te_first_microbatch,
    is_fp8_runtime_enabled,
    te,
)

_FUSED_FRONTEND_HELPERS_OK: bool = False
_FUSED_FRONTEND_IMPORT_ERROR: str | None = None
_te_tex: Any = None
_te_general_gemm: Any = None
_te_apply_normalization: Any = None
_te_FP8GlobalStateManager: Any = None
_te_QuantizedTensor: Any = None
_te_QuantizedTensorStorage: Any = None
_te_prepare_for_saving: Any = None
_te_restore_from_saved: Any = None
_te_is_recompute_enabled: Any = None
_te_in_recompute_phase: Any = None
_te_is_graph_capturing: Any = None
_te_cast_if_needed: Any = None
_te_clear_tensor_data: Any = None
_te_requires_grad: Any = None
_te_is_cpu_offload_enabled: Any = None
_te_is_custom: Any = None
_te_acc_fprop: bool = False
_te_acc_dgrad: bool = False
_te_acc_wgrad: bool = False

if USE_TE:
    try:
        import transformer_engine_torch as _te_tex
        from transformer_engine.pytorch.cpp_extensions import general_gemm as _te_general_gemm
        from transformer_engine.pytorch.module._common import (
            apply_normalization as _te_apply_normalization,
        )
        from transformer_engine.pytorch.module.base import (
            _2X_ACC_DGRAD as _te_acc_dgrad,
            _2X_ACC_FPROP as _te_acc_fprop,
            _2X_ACC_WGRAD as _te_acc_wgrad,
        )
        from transformer_engine.pytorch.quantization import (
            FP8GlobalStateManager as _te_FP8GlobalStateManager,
        )
        from transformer_engine.pytorch.quantized_tensor import (
            QuantizedTensor as _te_QuantizedTensor,
            QuantizedTensorStorage as _te_QuantizedTensorStorage,
            prepare_for_saving as _te_prepare_for_saving,
            restore_from_saved as _te_restore_from_saved,
        )
        from transformer_engine.pytorch.distributed import (
            in_fp8_activation_recompute_phase as _te_in_recompute_phase,
            is_fp8_activation_recompute_enabled as _te_is_recompute_enabled,
        )
        from transformer_engine.pytorch.graph import (
            is_graph_capturing as _te_is_graph_capturing,
        )
        from transformer_engine.pytorch.utils import (
            cast_if_needed as _te_cast_if_needed,
            clear_tensor_data as _te_clear_tensor_data,
            requires_grad as _te_requires_grad,
        )
        from transformer_engine.pytorch.cpu_offload import (
            is_cpu_offload_enabled as _te_is_cpu_offload_enabled,
        )
        from transformer_engine.pytorch.tensor.utils import is_custom as _te_is_custom

        _FUSED_FRONTEND_HELPERS_OK = True
    except Exception as _exc:
        _FUSED_FRONTEND_HELPERS_OK = False
        _FUSED_FRONTEND_IMPORT_ERROR = repr(_exc)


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


def _try_recover_contiguous_concat(
    slices_2d: tuple[torch.Tensor, ...],
    total_cols: int,
) -> tuple[torch.Tensor, bool]:
    """Recover a single [M, total_cols] view zero-copy when slices are consecutive columns."""
    s0 = slices_2d[0]
    m = int(s0.shape[0])
    dtype = s0.dtype
    device = s0.device
    base_ptr = s0.untyped_storage().data_ptr()
    base_off = int(s0.storage_offset())
    col_off = 0
    zero_copy_ok = True
    for s in slices_2d:
        if (
            s.ndim != 2
            or int(s.shape[0]) != m
            or s.dtype != dtype
            or s.device != device
            or int(s.stride(1)) != 1
            or int(s.stride(0)) != total_cols
            or s.untyped_storage().data_ptr() != base_ptr
            or int(s.storage_offset()) != base_off + col_off
        ):
            zero_copy_ok = False
            break
        col_off += int(s.shape[1])
    if zero_copy_ok and col_off == total_cols:
        return s0.as_strided((m, total_cols), (total_cols, 1), base_off), True
    return torch.cat(slices_2d, dim=-1), False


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


def _check_te_fp8_gemm_linear(mod: Any, name: str, *, allow_norm: bool) -> str | None:
    if mod is None:
        return f"{name}_missing"
    if is_te_padded_linear(mod):
        return f"{name}_padded_unsupported"
    if allow_norm and FusedRMSNormLinear is not None and isinstance(mod, FusedRMSNormLinear):
        if getattr(mod, "normalization", "") != "RMSNorm":
            return f"{name}_normalization_not_rmsnorm"
        if getattr(mod, "layer_norm_bias", None) is not None:
            return f"{name}_layer_norm_bias_unsupported"
    elif not (TEManagedLinear is not None and isinstance(mod, TEManagedLinear)):
        return f"{name}_type_{type(mod).__name__}"
    if getattr(mod, "use_bias", False) or getattr(mod, "return_bias", False):
        return f"{name}_bias_unsupported"
    if getattr(mod, "gemm_bias_unfused_add", False):
        return f"{name}_unfused_bias_add_unsupported"
    if int(getattr(mod, "tp_size", 1)) != 1 or bool(getattr(mod, "sequence_parallel", False)):
        return f"{name}_tp_unsupported"
    if bool(getattr(mod, "fuse_wgrad_accumulation", False)):
        return f"{name}_fuse_wgrad_accum_unsupported"
    wgrad_store = getattr(mod, "wgrad_store", None)
    if wgrad_store is not None and wgrad_store.delay_wgrad_compute():
        return f"{name}_delay_wgrad_unsupported"
    if int(getattr(mod, "in_features", 0)) % 16 != 0 or int(getattr(mod, "out_features", 0)) % 16 != 0:
        return f"{name}_unaligned_dims"
    return None


def can_use_fused_gdn2_te_frontend(
    in_proj: Any,
    b_proj: Any,
    w_proj: Any,
    *,
    fg_down: Any = None,
    f_down: Any = None,
    g_down: Any = None,
    fgbw_down: Any = None,
    bw_rank: int = 0,
) -> tuple[bool, str | None]:
    """Return (eligible, reason_if_not) for fused GDN-2 TE FP8 split frontend."""
    if not USE_TE:
        return False, "transformer_engine_unavailable"
    if not _FUSED_FRONTEND_HELPERS_OK:
        return False, f"te_helpers_unavailable:{_FUSED_FRONTEND_IMPORT_ERROR}"
    if not is_fp8_runtime_enabled():
        return False, "fp8_runtime_disabled"
    if not _te_FP8GlobalStateManager.is_fp8_enabled():
        return False, "fp8_autocast_inactive"
    if _te_FP8GlobalStateManager.is_fp8_calibration():
        return False, "fp8_calibration_active"
    if _te_is_cpu_offload_enabled():
        return False, "cpu_offload_unsupported"

    recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
    if recipe is None or not (recipe.delayed() or recipe.float8_current_scaling()):
        return False, f"unsupported_fp8_recipe:{type(recipe).__name__}"

    bw_rank_i = int(bw_rank)
    if bw_rank_i < 0:
        return False, f"invalid_bw_rank:{bw_rank_i}"

    if bw_rank_i > 0:
        if b_proj is not None or w_proj is not None:
            return False, "lowrank_bw_unexpected_fp8_b_or_w_proj"
        err = _check_te_fp8_gemm_linear(in_proj, "in_proj", allow_norm=True)
        if err is not None:
            return False, err
        if fgbw_down is None:
            return False, "missing_fgbw_down"
        if type(fgbw_down) is not nn.Linear or fgbw_down.bias is not None:
            return False, f"fgbw_down_unsupported:{type(fgbw_down).__name__}"
        if fg_down is not None or f_down is not None or g_down is not None:
            return False, "fgbw_down_with_other_down_proj"
        return True, None

    if fgbw_down is not None:
        return False, "unexpected_fgbw_down_with_bw_rank0"

    checks: list[tuple[Any, str, bool]] = [
        (in_proj, "in_proj", True),
        (b_proj, "b_proj", False),
        (w_proj, "w_proj", False),
    ]
    for mod, name, allow_norm in checks:
        err = _check_te_fp8_gemm_linear(mod, name, allow_norm=allow_norm)
        if err is not None:
            return False, err

    if fg_down is not None:
        if type(fg_down) is not nn.Linear or fg_down.bias is not None:
            return False, f"fg_down_unsupported:{type(fg_down).__name__}"
        if f_down is not None or g_down is not None:
            return False, "fg_down_with_f_or_g_down"
    elif f_down is not None or g_down is not None:
        if (
            type(f_down) is not nn.Linear
            or f_down.bias is not None
            or type(g_down) is not nn.Linear
            or g_down.bias is not None
        ):
            return False, "split_fg_down_unsupported"
    else:
        return False, "missing_fg_down"

    return True, None


def _get_te_quantized_weight(
    mod: Any,
    weight: torch.Tensor,
    weight_quantizer: Any,
    *,
    is_first_microbatch: bool | None,
    skip_fp8_weight_update: torch.Tensor | None,
    columnwise_usage: bool,
    activation_dtype: torch.dtype,
):
    is_weight_q = isinstance(weight, _te_QuantizedTensor)
    if is_weight_q:
        weight_quantizer = weight._quantizer
    elif weight_quantizer is not None:
        weight_quantizer.set_usage(rowwise=True, columnwise=columnwise_usage)
    update_ws = is_first_microbatch is None or bool(is_first_microbatch)
    weightmat = mod.get_weight_workspace(
        tensor=weight,
        quantizer=weight_quantizer,
        cache_name=(None if is_first_microbatch is None else "weight"),
        update_workspace=update_ws,
        skip_update_flag=skip_fp8_weight_update,
        fsdp_group=mod.fsdp_group,
        workspace_dtype=activation_dtype,
    )
    weightmat.update_usage(rowwise_usage=True)
    return weightmat


def _quantize_te_grad(grad: torch.Tensor, quantizer: Any, *, need_wgrad: bool):
    grad_2d = grad.reshape(-1, grad.shape[-1]).contiguous()
    # TE's quantize kernel requires rowwise=True whenever quantizing gradients.
    quantizer.set_usage(rowwise=True, columnwise=need_wgrad)
    return quantizer(grad_2d)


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
            ) = non_tensor_args

            if ctx is not None:
                ctx.set_materialize_grads(False)

            in_features = int(mod.in_features)
            out_features = int(mod.out_features)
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

                ctx.reduce_and_update_bwd_fp8_tensors = False
                if _te_requires_grad(inp, weight):
                    _first_fp8_module = _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE
                    ctx.reduce_and_update_bwd_fp8_tensors = (
                        _te_FP8GlobalStateManager.is_first_fp8_module()
                    )
                    if _te_in_recompute_phase():
                        _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE = _first_fp8_module

            record_wave23_hit("te_linear_inplace_fwd_hits")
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
            )
            return _TEManagedLinearInplaceFunc.apply(inp_in, mod.weight, non_tensor_args)

    class _FusedGDN2SplitTEFrontendFunc(torch.autograd.Function):
        """Fused TE FP8 split GDN-2 frontend: 1x x_norm quant + 0-add dx_norm accum."""

        @staticmethod
        def forward(
            ctx,
            inp: torch.Tensor,
            ln_weight: torch.Tensor | None,
            w_qkv: torch.Tensor,
            w_b: torch.Tensor | None,
            w_w: torch.Tensor | None,
            w_fg: torch.Tensor | None,
            w_f: torch.Tensor | None,
            w_g: torch.Tensor | None,
            non_tensor_args: tuple[Any, ...],
        ):
            (
                in_proj,
                b_proj,
                w_proj,
                hv,
                bw_rank,
                fuses_in_norm,
                is_first_microbatch,
                skip_fp8_weight_update,
                is_grad_enabled,
                activation_dtype,
                in_quantizers,
                b_quantizers,
                w_quantizers,
                on_bwd_cb,
                dqkv_fp8_box,
                expect_dqkv_fp8_box,
                residual_passthrough,
            ) = non_tensor_args

            if ctx is not None:
                ctx.set_materialize_grads(False)

            in_features = int(in_proj.in_features)
            inp_shape = inp.shape
            inp_dtype = inp.dtype
            inp_requires_grad = bool(inp.requires_grad)
            inp_2d = _te_cast_if_needed(inp.reshape(-1, in_features), activation_dtype)

            in_inp_q, in_w_q, _, _, _, in_go_q = in_quantizers
            if b_quantizers is not None:
                _, b_w_q, _, _, _, b_go_q = b_quantizers
            else:
                b_w_q = None
                b_go_q = None
            if w_quantizers is not None:
                _, w_w_q, _, _, _, w_go_q = w_quantizers
            else:
                w_w_q = None
                w_go_q = None

            ln_w_cast = None
            rsigma = None
            any_fp8_wgrad = bool(
                is_grad_enabled
                and (
                    w_qkv.requires_grad
                    or (w_b is not None and w_b.requires_grad)
                    or (w_w is not None and w_w.requires_grad)
                )
            )
            recipe = _te_FP8GlobalStateManager.get_fp8_recipe()

            _nograd_rmsnorm_env = os.environ.get("GDN2_FUSED_RMSNORM_FP8_NOG", "1").strip()
            if _nograd_rmsnorm_env not in ("0", "1"):
                raise ValueError(
                    f"Invalid GDN2_FUSED_RMSNORM_FP8_NOG={_nograd_rmsnorm_env!r}; expected '0' or '1'"
                )
            _skip_ckpt_col_env = os.environ.get("FP8_SKIP_DEAD_CKPT_COLWISE", "1").strip()
            if _skip_ckpt_col_env not in ("0", "1"):
                raise ValueError(
                    f"Invalid FP8_SKIP_DEAD_CKPT_COLWISE={_skip_ckpt_col_env!r}; expected '0' or '1'"
                )
            _fused_frontend_norm_on = _fp8_fused_gdn2_frontend_norm_enabled()

            needs_dx_norm = bool(
                inp_requires_grad
                or (fuses_in_norm and ln_weight is not None and ln_weight.requires_grad)
            )
            _dev_cc = (
                torch.cuda.get_device_capability(inp_2d.device)
                if inp_2d.is_cuda
                else (0, 0)
            )
            _supports_col_skip = bool(_dev_cc[0] != 10 and _dev_cc >= (8, 9))
            _skip_orig_col = (
                _skip_ckpt_col_env == "1"
                and is_grad_enabled
                and inp_2d.is_cuda
                and _supports_col_skip
                and _is_outer_ckpt_orig_fwd()
            )
            need_x_colwise = bool(any_fp8_wgrad and not _skip_orig_col)

            _used_fused_rmsnorm_fp8 = False
            if fuses_in_norm:
                assert ln_weight is not None
                ln_w_cast = _te_cast_if_needed(ln_weight, activation_dtype)
                _fused_norm_caps_ok = (
                    _COMPRESSED_MLP_TRITON_OK
                    and recipe is not None
                    and recipe.delayed()
                    and activation_dtype == torch.bfloat16
                    and inp_2d.is_cuda
                    and _dev_cc >= (8, 9)
                    and int(inp_2d.shape[-1]) <= 4096
                    and not bool(in_proj.zero_centered_gamma)
                    and hasattr(in_inp_q, "scale")
                    and hasattr(in_inp_q, "amax")
                    and getattr(in_inp_q, "dtype", None) == _te_tex.DType.kFloat8E4M3
                    and not _te_is_custom(in_inp_q)
                )
                if (
                    not is_grad_enabled
                    and not any_fp8_wgrad
                    and _nograd_rmsnorm_env == "1"
                    and _fused_norm_caps_ok
                ):
                    in_inp_q.set_usage(rowwise=True, columnwise=False)
                    x_norm_2d, x_norm_fp8 = gdn2_rmsnorm_bf16_fp8_nograd_fwd(
                        inp_2d,
                        ln_w_cast,
                        float(in_proj.eps),
                        in_inp_q,
                    )
                    rsigma = None
                    _used_fused_rmsnorm_fp8 = True
                elif is_grad_enabled and _fused_frontend_norm_on:
                    if _fused_norm_caps_ok:
                        in_inp_q.set_usage(rowwise=True, columnwise=need_x_colwise)
                        x_norm_2d, x_norm_fp8, rsigma = gdn2_frontend_rmsnorm_fp8_fwd(
                            inp_2d,
                            ln_w_cast,
                            float(in_proj.eps),
                            in_inp_q,
                            need_bf16=True,
                            need_rstd=needs_dx_norm,
                            need_colwise=need_x_colwise,
                        )
                        _used_fused_rmsnorm_fp8 = True
                        if _skip_orig_col and any_fp8_wgrad:
                            record_wave20_hit("gdn2_skip_ckpt_orig_colwise_hits")
                            record_wave23_hit("gdn2_frontend_fused_norm_fwd_skip_col_hits")
                    else:
                        if not _COMPRESSED_MLP_TRITON_OK:
                            _fb_reason = "triton_unavailable"
                        elif recipe is None or not recipe.delayed():
                            _fb_reason = f"non_delayed_recipe:{type(recipe).__name__}"
                        elif activation_dtype != torch.bfloat16:
                            _fb_reason = f"unsupported_act_dtype:{activation_dtype}"
                        elif bool(in_proj.zero_centered_gamma):
                            _fb_reason = "zero_centered_gamma_unsupported"
                        elif int(inp_2d.shape[-1]) > 4096:
                            _fb_reason = f"D_gt_4096:{int(inp_2d.shape[-1])}"
                        else:
                            _fb_reason = "unsupported_quantizer_or_device"
                        record_wave23_fallback(
                            "gdn2_frontend_fused_norm_fwd_fallback_hits", _fb_reason
                        )
                if not _used_fused_rmsnorm_fp8:
                    fwd_margin = (
                        in_proj.fwd_ln_sm_margin if is_grad_enabled else in_proj.inf_ln_sm_margin
                    )
                    x_norm_2d, _, rsigma = _te_apply_normalization(
                        inp_2d,
                        None,
                        ln_w_cast,
                        None,
                        float(in_proj.eps),
                        None,
                        activation_dtype,
                        "RMSNorm",
                        fwd_margin,
                        bool(in_proj.zero_centered_gamma),
                    )
            else:
                x_norm_2d = inp_2d

            if not _used_fused_rmsnorm_fp8:
                in_inp_q.set_usage(rowwise=True, columnwise=need_x_colwise)
                x_norm_fp8 = in_inp_q(x_norm_2d)
                if _skip_orig_col and any_fp8_wgrad:
                    record_wave20_hit("gdn2_skip_ckpt_orig_colwise_hits")
            w_colwise = bool(
                (is_grad_enabled and needs_dx_norm)
                or (
                    _te_is_recompute_enabled()
                    and not _te_in_recompute_phase()
                )
            )

            w_qkv_fp8 = _get_te_quantized_weight(
                in_proj,
                w_qkv,
                in_w_q,
                is_first_microbatch=is_first_microbatch,
                skip_fp8_weight_update=skip_fp8_weight_update,
                columnwise_usage=w_colwise,
                activation_dtype=activation_dtype,
            )

            fprop_split_acc = _te_acc_fprop
            if hasattr(recipe, "fp8_gemm_fprop"):
                fprop_split_acc = recipe.fp8_gemm_fprop.use_split_accumulator

            qkv_raw_2d, *_ = _te_general_gemm(
                w_qkv_fp8,
                x_norm_fp8,
                out_dtype=activation_dtype,
                use_split_accumulator=fprop_split_acc,
            )

            if bw_rank > 0:
                w_b_fp8 = None
                w_w_fp8 = None
                assert w_fg is not None
                w_fg_c = _te_cast_if_needed(w_fg, activation_dtype)
                w_f_c = None
                w_g_c = None
                fgbw_2d = torch.mm(x_norm_2d, w_fg_c.t())
                f0_2d, b_flat_2d, w_flat_2d, g0_2d = fgbw_2d.split(
                    (hv, bw_rank, bw_rank, hv), dim=-1
                )
            else:
                w_b_fp8 = _get_te_quantized_weight(
                    b_proj,
                    w_b,
                    b_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=w_colwise,
                    activation_dtype=activation_dtype,
                )
                w_w_fp8 = _get_te_quantized_weight(
                    w_proj,
                    w_w,
                    w_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=w_colwise,
                    activation_dtype=activation_dtype,
                )
                b_flat_2d, *_ = _te_general_gemm(
                    w_b_fp8,
                    x_norm_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                w_flat_2d, *_ = _te_general_gemm(
                    w_w_fp8,
                    x_norm_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )

                w_fg_c = None
                w_f_c = None
                w_g_c = None
                if w_fg is not None:
                    w_fg_c = _te_cast_if_needed(w_fg, activation_dtype)
                    fg_2d = torch.mm(x_norm_2d, w_fg_c.t())
                    f0_2d, g0_2d = fg_2d.split((hv, hv), dim=-1)
                else:
                    assert w_f is not None and w_g is not None
                    w_f_c = _te_cast_if_needed(w_f, activation_dtype)
                    w_g_c = _te_cast_if_needed(w_g, activation_dtype)
                    f0_2d = torch.mm(x_norm_2d, w_f_c.t())
                    g0_2d = torch.mm(x_norm_2d, w_g_c.t())

            if is_grad_enabled and ctx is not None:
                if any_fp8_wgrad and isinstance(x_norm_fp8, _te_QuantizedTensorStorage):
                    if need_x_colwise:
                        x_norm_fp8.update_usage(rowwise_usage=False, columnwise_usage=True)
                    else:
                        raw_d = getattr(x_norm_fp8, "_data", None)
                        if raw_d is not None and raw_d.is_contiguous() and raw_d.ndim >= 2:
                            x_norm_fp8._transpose = raw_d.view(raw_d.shape[-1], -1)
                            x_norm_fp8._transpose_invalid = False
                            x_norm_fp8._data = None
                else:
                    if isinstance(x_norm_fp8, _te_QuantizedTensorStorage):
                        _te_clear_tensor_data(x_norm_fp8)
                    x_norm_fp8 = None

                need_x_norm_bf16 = bool(
                    (w_fg is not None and w_fg.requires_grad)
                    or (w_f is not None and w_f.requires_grad)
                    or (w_g is not None and w_g.requires_grad)
                )
                saved_inp = inp_2d if (fuses_in_norm and needs_dx_norm) else None
                saved_ln_w = ln_w_cast if (fuses_in_norm and needs_dx_norm) else None
                saved_rsigma = rsigma if (fuses_in_norm and needs_dx_norm) else None
                saved_x_norm_bf16 = x_norm_2d if need_x_norm_bf16 else None

                tensors_to_save, tensor_objects = _te_prepare_for_saving(
                    saved_inp,
                    saved_x_norm_bf16,
                    x_norm_fp8,
                    w_qkv_fp8,
                    w_b_fp8,
                    w_w_fp8,
                    saved_ln_w,
                    saved_rsigma,
                    w_fg_c if needs_dx_norm else None,
                    w_f_c if needs_dx_norm else None,
                    w_g_c if needs_dx_norm else None,
                )
                ctx.save_for_backward(*tensors_to_save)
                ctx.tensor_objects = tensor_objects

                ctx.hv = hv
                ctx.bw_rank = int(bw_rank)
                ctx.fuses_in_norm = fuses_in_norm
                ctx.inp_shape = inp_shape
                ctx.inp_dtype = inp_dtype
                ctx.ln_w_dtype = ln_weight.dtype if ln_weight is not None else None
                ctx.w_qkv_dtype = w_qkv.dtype
                ctx.w_b_dtype = w_b.dtype if w_b is not None else None
                ctx.w_w_dtype = w_w.dtype if w_w is not None else None
                ctx.w_fg_dtype = w_fg.dtype if w_fg is not None else None
                ctx.w_f_dtype = w_f.dtype if w_f is not None else None
                ctx.w_g_dtype = w_g.dtype if w_g is not None else None
                ctx.activation_dtype = activation_dtype
                ctx.fp8_recipe = recipe
                ctx.bwd_ln_sm_margin = int(in_proj.bwd_ln_sm_margin) if fuses_in_norm else 0
                ctx.zero_centered_gamma = bool(in_proj.zero_centered_gamma) if fuses_in_norm else False
                ctx.requires_dgrad = inp_requires_grad
                ctx.requires_ln_wgrad = bool(
                    fuses_in_norm and ln_weight is not None and ln_weight.requires_grad
                )
                ctx.needs_dx_norm = needs_dx_norm
                ctx.req_wqkv = bool(w_qkv.requires_grad)
                ctx.req_wb = bool(w_b is not None and w_b.requires_grad)
                ctx.req_ww = bool(w_w is not None and w_w.requires_grad)
                ctx.req_wfg = bool(w_fg is not None and w_fg.requires_grad)
                ctx.req_wf = bool(w_f is not None and w_f.requires_grad)
                ctx.req_wg = bool(w_g is not None and w_g.requires_grad)
                ctx.ln_weight_param = ln_weight
                ctx.fused_frontend_norm_enabled = bool(_fused_frontend_norm_on)
                ctx.w_qkv_param = w_qkv
                ctx.w_b_param = w_b
                ctx.w_w_param = w_w
                ctx.w_fg_param = w_fg
                ctx.in_go_q = in_go_q
                ctx.b_go_q = b_go_q
                ctx.w_go_q = w_go_q
                ctx.on_bwd_cb = on_bwd_cb
                ctx.dqkv_fp8_box = dqkv_fp8_box
                ctx.expect_dqkv_fp8_box = bool(expect_dqkv_fp8_box)
                ctx.residual_passthrough = bool(residual_passthrough)

                ctx.reduce_and_update_bwd_fp8_tensors = False
                if _te_requires_grad(*(t for t in (inp, ln_weight, w_qkv, w_b, w_w) if t is not None)):
                    _first_fp8_module = _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE
                    ctx.reduce_and_update_bwd_fp8_tensors = (
                        _te_FP8GlobalStateManager.is_first_fp8_module()
                    )
                    if _te_in_recompute_phase():
                        _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE = _first_fp8_module

            out_prefix = inp_shape[:-1]
            b_out_dim = bw_rank if bw_rank > 0 else int(b_proj.out_features)
            w_out_dim = bw_rank if bw_rank > 0 else int(w_proj.out_features)
            out_tuple = (
                qkv_raw_2d.view(*out_prefix, int(in_proj.out_features)),
                b_flat_2d.view(*out_prefix, b_out_dim),
                w_flat_2d.view(*out_prefix, w_out_dim),
                f0_2d.view(*out_prefix, hv),
                g0_2d.view(*out_prefix, hv),
            )
            if residual_passthrough:
                return (*out_tuple, inp.view_as(inp))
            return out_tuple

        @staticmethod
        def backward(ctx, *grad_outputs):
            if ctx.residual_passthrough:
                dqkv, db, dw, df0, dg0, dres = grad_outputs
            else:
                dqkv, db, dw, df0, dg0 = grad_outputs
                dres = None
            if ctx.on_bwd_cb is not None:
                ctx.on_bwd_cb()

            (
                inp_2d,
                x_norm_2d,
                x_norm_fp8,
                w_qkv_fp8,
                w_b_fp8,
                w_w_fp8,
                ln_w_cast,
                rsigma,
                w_fg_c,
                w_f_c,
                w_g_c,
            ) = _te_restore_from_saved(ctx.tensor_objects, ctx.saved_tensors)
            ctx.tensor_objects = None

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

            dx_norm_2d: torch.Tensor | None = None
            fp8_wgrads: list[torch.Tensor | None] = [None, None, None]

            fp8_entries = (
                ((dqkv, ctx.in_go_q, w_qkv_fp8, ctx.req_wqkv, ctx.w_qkv_dtype, ctx.w_qkv_param),)
                if ctx.bw_rank > 0
                else (
                    (dqkv, ctx.in_go_q, w_qkv_fp8, ctx.req_wqkv, ctx.w_qkv_dtype, ctx.w_qkv_param),
                    (db, ctx.b_go_q, w_b_fp8, ctx.req_wb, ctx.w_b_dtype, ctx.w_b_param),
                    (dw, ctx.w_go_q, w_w_fp8, ctx.req_ww, ctx.w_w_dtype, ctx.w_w_param),
                )
            )
            for idx, (grad_out, grad_q, w_fp8, req_w, w_dtype, w_param) in enumerate(fp8_entries):
                if grad_out is None:
                    continue
                if not (ctx.needs_dx_norm or req_w):
                    continue
                grad_fp8 = None
                if idx == 0 and getattr(ctx, "dqkv_fp8_box", None) is not None:
                    grad_fp8 = ctx.dqkv_fp8_box.pop("quantized_grad", None)
                    if grad_fp8 is not None:
                        record_wave23_hit("gdn2_dqkv_fp8_e5m2_hits")
                if idx == 0 and grad_fp8 is None and getattr(ctx, "expect_dqkv_fp8_box", False):
                    _fb_reason = (
                        "dqkv_fp8_box_empty"
                        if getattr(ctx, "dqkv_fp8_box", None) is not None
                        else "dqkv_fp8_box_not_armed"
                    )
                    record_wave23_fallback("gdn2_dqkv_fp8_e5m2_fallback_hits", _fb_reason)
                    if os.environ.get("GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2", "0").strip() == "1":
                        raise RuntimeError(
                            f"GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2=1 failed: {_fb_reason}"
                        )
                if grad_fp8 is None:
                    grad_fp8 = _quantize_te_grad(grad_out, grad_q, need_wgrad=req_w)

                if ctx.needs_dx_norm:
                    if isinstance(grad_fp8, _te_QuantizedTensorStorage):
                        grad_fp8.update_usage(rowwise_usage=True)
                    if isinstance(w_fp8, _te_QuantizedTensorStorage):
                        w_fp8.update_usage(columnwise_usage=True)
                    if dx_norm_2d is None:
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
                    else:
                        _te_general_gemm(
                            w_fp8,
                            grad_fp8,
                            layout="NN",
                            grad=True,
                            out=dx_norm_2d,
                            out_dtype=ctx.activation_dtype,
                            accumulate=True,
                            alpha=1.0,
                            beta=1.0,
                            use_split_accumulator=dgrad_split_acc,
                        )

                if req_w:
                    if x_norm_fp8 is None:
                        raise RuntimeError(
                            "x_norm_fp8 columnwise storage missing in backward; "
                            "unexpected backward on outer-ckpt orig_fwd"
                        )
                    if isinstance(x_norm_fp8, _te_QuantizedTensorStorage):
                        x_norm_fp8.update_usage(columnwise_usage=True)
                    if isinstance(grad_fp8, _te_QuantizedTensorStorage):
                        grad_fp8.update_usage(columnwise_usage=True)
                    fp8_wgrads[idx] = te_gemm_wgrad_inplace_or_return(
                        x_norm_fp8,
                        grad_fp8,
                        w_param,
                        act_dtype=ctx.activation_dtype,
                        w_dtype=w_dtype,
                        split_acc=wgrad_split_acc,
                    )

            if x_norm_fp8 is not None and isinstance(x_norm_fp8, _te_QuantizedTensorStorage):
                _te_clear_tensor_data(x_norm_fp8)

            dW_qkv, dW_b, dW_w = fp8_wgrads

            hv = ctx.hv
            act_dtype = ctx.activation_dtype
            df0_2d = (
                df0.reshape(-1, hv)
                if df0 is None
                else _te_cast_if_needed(df0.reshape(-1, hv), act_dtype)
            )
            dg0_2d = (
                dg0.reshape(-1, hv)
                if dg0 is None
                else _te_cast_if_needed(dg0.reshape(-1, hv), act_dtype)
            )

            dW_fg = None
            dW_f = None
            dW_g = None
            if ctx.w_fg_dtype is not None:
                br = ctx.bw_rank
                if br > 0:
                    db0_2d = (
                        db.reshape(-1, br)
                        if db is None
                        else _te_cast_if_needed(db.reshape(-1, br), act_dtype)
                    )
                    dw0_2d = (
                        dw.reshape(-1, br)
                        if dw is None
                        else _te_cast_if_needed(dw.reshape(-1, br), act_dtype)
                    )
                    fg_slices = (
                        (df0_2d, 0, hv),
                        (db0_2d, hv, hv + br),
                        (dw0_2d, hv + br, hv + 2 * br),
                        (dg0_2d, hv + 2 * br, 2 * hv + 2 * br),
                    )
                    fg_total_rows = 2 * hv + 2 * br
                else:
                    fg_slices = (
                        (df0_2d, 0, hv),
                        (dg0_2d, hv, 2 * hv),
                    )
                    fg_total_rows = 2 * hv

                _all_fg_present = all(dy_2d is not None for dy_2d, _, _ in fg_slices)
                if _all_fg_present and (br > 0 and len(fg_slices) >= 2):
                    dfgbw_2d, _is_zc = _try_recover_contiguous_concat(
                        tuple(dy_2d for dy_2d, _, _ in fg_slices),
                        fg_total_rows,
                    )
                    record_wave19_hit("fgbw_bwd_concat_hits")
                    if _is_zc:
                        record_wave19_hit("fgbw_bwd_zerocopy_hits")
                    if ctx.needs_dx_norm and w_fg_c is not None:
                        if dx_norm_2d is None:
                            dx_norm_2d = torch.mm(dfgbw_2d, w_fg_c)
                        else:
                            dx_norm_2d.addmm_(dfgbw_2d, w_fg_c, beta=1.0, alpha=1.0)
                    if ctx.req_wfg:
                        assert x_norm_2d is not None
                        dW_fg = bf16_mm_wgrad_inplace_or_return(
                            dfgbw_2d.t(),
                            x_norm_2d,
                            ctx.w_fg_param,
                            out_dtype=ctx.w_fg_dtype,
                        )
                        if dW_fg is None:
                            record_wgrad_inplace_hit()
                else:
                    if ctx.needs_dx_norm and w_fg_c is not None:
                        for dy_2d, s_idx, e_idx in fg_slices:
                            if dy_2d is None:
                                continue
                            w_slice = w_fg_c[s_idx:e_idx]
                            if dx_norm_2d is None:
                                dx_norm_2d = torch.mm(dy_2d, w_slice)
                            else:
                                dx_norm_2d.addmm_(dy_2d, w_slice, beta=1.0, alpha=1.0)
                    if ctx.req_wfg and any(dy_2d is not None for dy_2d, _, _ in fg_slices):
                        assert x_norm_2d is not None
                        w_fg_p = ctx.w_fg_param
                        in_dim = x_norm_2d.shape[-1]
                        if can_accum_wgrad_inplace(w_fg_p, ctx.w_fg_dtype) and w_fg_p.dtype == act_dtype:
                            existing_fg = w_fg_p.grad
                            if existing_fg is None:
                                fg_buf = torch.empty(
                                    (fg_total_rows, in_dim), device=x_norm_2d.device, dtype=act_dtype
                                )
                                for dy_2d, s_idx, e_idx in fg_slices:
                                    if dy_2d is not None:
                                        torch.mm(dy_2d.t(), x_norm_2d, out=fg_buf[s_idx:e_idx])
                                    else:
                                        fg_buf[s_idx:e_idx].zero_()
                                w_fg_p.grad = fg_buf
                                record_wgrad_inplace_hit()
                                dW_fg = None
                            elif (
                                existing_fg.dtype == act_dtype
                                and existing_fg.device == w_fg_p.device
                                and existing_fg.shape == w_fg_p.shape
                                and existing_fg.is_contiguous()
                            ):
                                for dy_2d, s_idx, e_idx in fg_slices:
                                    if dy_2d is not None:
                                        existing_fg[s_idx:e_idx].addmm_(dy_2d.t(), x_norm_2d, beta=1.0, alpha=1.0)
                                record_wgrad_inplace_hit()
                                dW_fg = None
                            else:
                                dW_fg_buf = torch.empty(
                                    (fg_total_rows, in_dim), device=x_norm_2d.device, dtype=act_dtype
                                )
                                for dy_2d, s_idx, e_idx in fg_slices:
                                    if dy_2d is not None:
                                        torch.mm(dy_2d.t(), x_norm_2d, out=dW_fg_buf[s_idx:e_idx])
                                    else:
                                        dW_fg_buf[s_idx:e_idx].zero_()
                                dW_fg = _te_cast_if_needed(dW_fg_buf, ctx.w_fg_dtype)
                        else:
                            dW_fg_buf = torch.empty(
                                (fg_total_rows, in_dim), device=x_norm_2d.device, dtype=act_dtype
                            )
                            for dy_2d, s_idx, e_idx in fg_slices:
                                if dy_2d is not None:
                                    torch.mm(dy_2d.t(), x_norm_2d, out=dW_fg_buf[s_idx:e_idx])
                                else:
                                    dW_fg_buf[s_idx:e_idx].zero_()
                            dW_fg = _te_cast_if_needed(dW_fg_buf, ctx.w_fg_dtype)
            else:
                if ctx.needs_dx_norm:
                    for dy_2d, w_slice in ((df0_2d, w_f_c), (dg0_2d, w_g_c)):
                        if dy_2d is None or w_slice is None:
                            continue
                        if dx_norm_2d is None:
                            dx_norm_2d = torch.mm(dy_2d, w_slice)
                        else:
                            dx_norm_2d.addmm_(dy_2d, w_slice, beta=1.0, alpha=1.0)
                if ctx.req_wf and df0_2d is not None:
                    assert x_norm_2d is not None
                    dW_f = _te_cast_if_needed(torch.mm(df0_2d.t(), x_norm_2d), ctx.w_f_dtype)
                if ctx.req_wg and dg0_2d is not None:
                    assert x_norm_2d is not None
                    dW_g = _te_cast_if_needed(torch.mm(dg0_2d.t(), x_norm_2d), ctx.w_g_dtype)

            dx = None
            d_ln_w = None
            dres_used = False
            if ctx.fuses_in_norm:
                if (ctx.requires_dgrad or ctx.requires_ln_wgrad) and dx_norm_2d is not None:
                    if (
                        ctx.fused_frontend_norm_enabled
                        and _COMPRESSED_MLP_TRITON_OK
                        and not ctx.zero_centered_gamma
                        and dx_norm_2d.is_cuda
                        and int(dx_norm_2d.shape[-1]) <= 4096
                    ):
                        dres_2d = (
                            _te_cast_if_needed(dres.reshape(-1, int(ctx.inp_shape[-1])), act_dtype)
                            if (dres is not None and ctx.requires_dgrad)
                            else None
                        )
                        dx_2d, d_ln_w = gdn2_frontend_rmsnorm_bwd(
                            dx_norm_2d,
                            inp_2d,
                            ln_w_cast,
                            rsigma,
                            ln_weight_param=ctx.ln_weight_param,
                            ln_w_dtype=ctx.ln_w_dtype,
                            requires_dgrad=ctx.requires_dgrad,
                            requires_ln_wgrad=ctx.requires_ln_wgrad,
                            dx_residual=dres_2d,
                        )
                        if dres_2d is not None:
                            dres_used = True
                            from speed.model.residual_passthrough import record_residual_bwd_fused

                            record_residual_bwd_fused()
                        if ctx.requires_dgrad and dx_2d is not None:
                            dx = _te_cast_if_needed(dx_2d, ctx.inp_dtype).view(ctx.inp_shape)
                    else:
                        dx_2d, d_ln_w_raw = _te_tex.rmsnorm_bwd(
                            dx_norm_2d,
                            inp_2d,
                            rsigma,
                            ln_w_cast,
                            ctx.bwd_ln_sm_margin,
                            ctx.zero_centered_gamma,
                        )
                        if ctx.requires_dgrad:
                            dx = _te_cast_if_needed(dx_2d, ctx.inp_dtype).view(ctx.inp_shape)
                        if ctx.requires_ln_wgrad and ctx.ln_w_dtype is not None:
                            d_ln_w = _te_cast_if_needed(d_ln_w_raw, ctx.ln_w_dtype)
                if rsigma is not None:
                    _te_clear_tensor_data(rsigma)
            elif ctx.requires_dgrad and dx_norm_2d is not None:
                dx = _te_cast_if_needed(dx_norm_2d, ctx.inp_dtype).view(ctx.inp_shape)

            if dres is not None and not dres_used and ctx.requires_dgrad:
                dres_cast = _te_cast_if_needed(dres, ctx.inp_dtype).view(ctx.inp_shape)
                dx = dres_cast if dx is None else (dx + dres_cast)

            if ctx.reduce_and_update_bwd_fp8_tensors and not _te_is_graph_capturing():
                _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)

            return (dx, d_ln_w, dW_qkv, dW_b, dW_w, dW_fg, dW_f, dW_g, None)


def te_fused_gdn2_frontend_apply(
    x: torch.Tensor,
    in_proj: Any,
    b_proj: Any | None,
    w_proj: Any | None,
    *,
    fg_down_weight: torch.Tensor | None = None,
    f_down_weight: torch.Tensor | None = None,
    g_down_weight: torch.Tensor | None = None,
    fgbw_down_weight: torch.Tensor | None = None,
    hv: int,
    bw_rank: int = 0,
    fuses_in_norm: bool,
    on_bwd_cb: Callable[[], None] | None = None,
    dqkv_fp8_box_out: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run GDN-2 split TE FP8 frontend with single x_norm quant & zero-add dx_norm accum."""
    if not (USE_TE and _FUSED_FRONTEND_HELPERS_OK):
        raise RuntimeError(
            "te_fused_gdn2_frontend_apply requires Transformer Engine 2.10+ helpers"
        )
    if _te_FP8GlobalStateManager.fp8_graph_capturing():
        skip_fp8_weight_update = _te_FP8GlobalStateManager.get_skip_fp8_weight_update_tensor()
    else:
        skip_fp8_weight_update = None

    is_first_microbatch = get_te_first_microbatch() if in_proj.training else None
    if skip_fp8_weight_update is not None:
        is_first_microbatch = False

    is_grad_enabled = torch.is_grad_enabled()
    bw_rank_i = int(bw_rank)
    down_fg_weight = fgbw_down_weight if bw_rank_i > 0 else fg_down_weight

    res_req = None
    if fuses_in_norm and is_grad_enabled and x.requires_grad:
        from speed.model.residual_passthrough import claim_residual_passthrough

        res_req = claim_residual_passthrough(x, "gdn2_te_frontend")

    with (
        in_proj.prepare_forward(
            x,
            allow_non_contiguous=isinstance(x, _te_QuantizedTensor) if not fuses_in_norm else False,
        ) as x_in,
        (
            b_proj.prepare_forward(x_in, allow_non_contiguous=True)
            if (bw_rank_i == 0 and b_proj is not None)
            else contextlib.nullcontext()
        ),
        (
            w_proj.prepare_forward(x_in, allow_non_contiguous=True)
            if (bw_rank_i == 0 and w_proj is not None)
            else contextlib.nullcontext()
        ),
    ):
        in_quantizers = in_proj._get_quantizers(False, False, is_grad_enabled)
        b_quantizers = (
            b_proj._get_quantizers(False, False, is_grad_enabled)
            if (bw_rank_i == 0 and b_proj is not None)
            else None
        )
        w_quantizers = (
            w_proj._get_quantizers(False, False, is_grad_enabled)
            if (bw_rank_i == 0 and w_proj is not None)
            else None
        )
        if _te_is_custom(in_quantizers[0]) or _te_is_custom(in_quantizers[1]):
            raise RuntimeError("Custom TE quantizer is not supported by fused GDN-2 TE frontend")

        ln_weight = in_proj._norm_weight_parameter() if fuses_in_norm else None
        w_b_tensor = b_proj.weight if (bw_rank_i == 0 and b_proj is not None) else None
        w_w_tensor = w_proj.weight if (bw_rank_i == 0 and w_proj is not None) else None
        dqkv_fp8_box: dict[str, Any] | None = None
        _want_dqkv_fp8 = (
            dqkv_fp8_box_out is not None
            and is_grad_enabled
            and bw_rank_i > 0
            and os.environ.get("GDN2_FUSED_DQKV_FP8_E5M2", "1").strip() == "1"
            and x_in.is_cuda
        )
        # Note: Do NOT skip arming under _is_outer_ckpt_orig_fwd()! Under non-reentrant
        # checkpointing (te.checkpoint(..., use_reentrant=False)), backward runs on the
        # original forward's autograd ctx (replay ctx is discarded). dqkv_fp8_box holds
        # zero activation tensors until backward populates quantized_grad.
        if (
            _want_dqkv_fp8
            and in_quantizers[5] is not None
            and not _te_is_custom(in_quantizers[5])
        ):
            _rcp = _te_FP8GlobalStateManager.get_fp8_recipe()
            _cc = torch.cuda.get_device_capability(x_in.device)
            if _rcp is not None and _rcp.delayed() and _cc >= (8, 9) and _cc[0] != 10:
                dqkv_fp8_box = dqkv_fp8_box_out
                dqkv_fp8_box["quantizer"] = in_quantizers[5]
                dqkv_fp8_box["need_wgrad"] = bool(in_proj.weight.requires_grad)
                dqkv_fp8_box["quantized_grad"] = None
        expect_dqkv_fp8_box = bool(
            _want_dqkv_fp8
            and _te_FP8GlobalStateManager.get_fp8_recipe() is not None
            and _te_FP8GlobalStateManager.get_fp8_recipe().delayed()
            and torch.cuda.get_device_capability(x_in.device) >= (8, 9)
            and torch.cuda.get_device_capability(x_in.device)[0] != 10
        )

        non_tensor_args = (
            in_proj,
            b_proj,
            w_proj,
            int(hv),
            bw_rank_i,
            bool(fuses_in_norm),
            is_first_microbatch,
            skip_fp8_weight_update,
            is_grad_enabled,
            in_proj.activation_dtype,
            in_quantizers,
            b_quantizers,
            w_quantizers,
            on_bwd_cb,
            dqkv_fp8_box,
            expect_dqkv_fp8_box,
            res_req is not None,
        )
        if is_grad_enabled:
            res = _FusedGDN2SplitTEFrontendFunc.apply(
                x_in,
                ln_weight,
                in_proj.weight,
                w_b_tensor,
                w_w_tensor,
                down_fg_weight,
                f_down_weight,
                g_down_weight,
                non_tensor_args,
            )
            if res_req is not None:
                res_req.publish(res[5])
                return res[:5]
            return res
        return _FusedGDN2SplitTEFrontendFunc.forward(
            None,
            x_in,
            ln_weight,
            in_proj.weight,
            w_b_tensor,
            w_w_tensor,
            down_fg_weight,
            f_down_weight,
            g_down_weight,
            non_tensor_args,
        )
