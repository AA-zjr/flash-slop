"""Fused GDN-2 TE FP8 split-projection frontend autograd."""

from __future__ import annotations

import contextlib
import os
from typing import Any, Callable

import torch
import torch.nn as nn

from speed.common_wgrad import (
    TRITON_AVAILABLE as _COMPRESSED_MLP_TRITON_OK,
    _fp8_fused_gdn2_frontend_norm_enabled,
    bf16_mm_wgrad_inplace_or_return,
    can_accum_wgrad_inplace,
    record_wave19_hit,
    record_wave20_hit,
    record_wave23_fallback,
    record_wave23_hit,
)

from .compressed_mlp import record_wgrad_inplace_hit, te_gemm_wgrad_inplace_or_return
from .modules import (
    FusedRMSNormLinear,
    TEManagedLinear,
    _is_outer_ckpt_orig_fwd,
    is_te_padded_linear,
)
from .norm_fp8 import (
    gdn2_frontend_rmsnorm_bwd,
    gdn2_frontend_rmsnorm_fp8_fwd,
    gdn2_rmsnorm_bf16_fp8_nograd_fwd,
)
from .runtime import USE_TE, get_te_first_microbatch, is_fp8_runtime_enabled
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
        if TEManagedLinear is not None and isinstance(fgbw_down, TEManagedLinear):
            err_fg = _check_te_fp8_gemm_linear(fgbw_down, "fgbw_down", allow_norm=False)
            if err_fg is not None:
                return False, err_fg
        elif type(fgbw_down) is not nn.Linear or fgbw_down.bias is not None:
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




if USE_TE and _FUSED_FRONTEND_HELPERS_OK:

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
                fgbw_down_mod,
                fgbw_quantizers,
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
            fgbw_is_fp8 = bool(
                bw_rank > 0 and fgbw_down_mod is not None and fgbw_quantizers is not None
            )
            if fgbw_is_fp8:
                _, fgbw_w_q, _, _, _, fgbw_go_q = fgbw_quantizers
            else:
                fgbw_w_q = None
                fgbw_go_q = None

            ln_w_cast = None
            rsigma = None
            any_fp8_wgrad = bool(
                is_grad_enabled
                and (
                    w_qkv.requires_grad
                    or (w_b is not None and w_b.requires_grad)
                    or (w_w is not None and w_w.requires_grad)
                    or (fgbw_is_fp8 and w_fg is not None and w_fg.requires_grad)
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
                            need_bf16=not (bw_rank > 0 and fgbw_is_fp8),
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
                w_f_c = None
                w_g_c = None
                if fgbw_is_fp8:
                    w_fg_c = _get_te_quantized_weight(
                        fgbw_down_mod,
                        w_fg,
                        fgbw_w_q,
                        is_first_microbatch=is_first_microbatch,
                        skip_fp8_weight_update=skip_fp8_weight_update,
                        columnwise_usage=w_colwise,
                        activation_dtype=activation_dtype,
                    )
                    fgbw_2d, *_ = _te_general_gemm(
                        w_fg_c,
                        x_norm_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                else:
                    w_fg_c = _te_cast_if_needed(w_fg, activation_dtype)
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
                    ((not fgbw_is_fp8) and w_fg is not None and w_fg.requires_grad)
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
                ctx.fgbw_is_fp8 = fgbw_is_fp8
                ctx.fgbw_go_q = fgbw_go_q
                ctx.on_bwd_cb = on_bwd_cb
                ctx.dqkv_fp8_box = dqkv_fp8_box
                ctx.expect_dqkv_fp8_box = bool(expect_dqkv_fp8_box)
                ctx.residual_passthrough = bool(residual_passthrough)

                ctx.reduce_and_update_bwd_fp8_tensors = False
                if _te_requires_grad(
                    *(
                        t
                        for t in (inp, ln_weight, w_qkv, w_b, w_w, w_fg if fgbw_is_fp8 else None)
                        if t is not None
                    )
                ):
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

            if (not getattr(ctx, "fgbw_is_fp8", False)) and x_norm_fp8 is not None and isinstance(x_norm_fp8, _te_QuantizedTensorStorage):
                _te_clear_tensor_data(x_norm_fp8)
                x_norm_fp8 = None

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
                if getattr(ctx, "fgbw_is_fp8", False):
                    if _all_fg_present:
                        dfgbw_2d, _is_zc = _try_recover_contiguous_concat(
                            tuple(dy_2d for dy_2d, _, _ in fg_slices),
                            fg_total_rows,
                        )
                        record_wave19_hit("fgbw_bwd_concat_hits")
                        if _is_zc:
                            record_wave19_hit("fgbw_bwd_zerocopy_hits")
                    elif any(dy_2d is not None for dy_2d, _, _ in fg_slices):
                        first_dy = next(dy_2d for dy_2d, _, _ in fg_slices if dy_2d is not None)
                        dfgbw_2d = first_dy.new_zeros((first_dy.shape[0], fg_total_rows))
                        for dy_2d, s_idx, e_idx in fg_slices:
                            if dy_2d is not None:
                                dfgbw_2d[:, s_idx:e_idx].copy_(dy_2d)
                    else:
                        dfgbw_2d = None

                    if dfgbw_2d is not None and (ctx.needs_dx_norm or ctx.req_wfg):
                        dfgbw_fp8 = _quantize_te_grad(
                            dfgbw_2d, ctx.fgbw_go_q, need_wgrad=ctx.req_wfg
                        )
                        if ctx.needs_dx_norm and w_fg_c is not None:
                            if isinstance(dfgbw_fp8, _te_QuantizedTensorStorage):
                                dfgbw_fp8.update_usage(rowwise_usage=True)
                            if isinstance(w_fg_c, _te_QuantizedTensorStorage):
                                w_fg_c.update_usage(columnwise_usage=True)
                            if dx_norm_2d is None:
                                dx_norm_2d, *_ = _te_general_gemm(
                                    w_fg_c,
                                    dfgbw_fp8,
                                    layout="NN",
                                    grad=True,
                                    out=None,
                                    out_dtype=act_dtype,
                                    accumulate=False,
                                    use_split_accumulator=dgrad_split_acc,
                                )
                            else:
                                _te_general_gemm(
                                    w_fg_c,
                                    dfgbw_fp8,
                                    layout="NN",
                                    grad=True,
                                    out=dx_norm_2d,
                                    out_dtype=act_dtype,
                                    accumulate=True,
                                    alpha=1.0,
                                    beta=1.0,
                                    use_split_accumulator=dgrad_split_acc,
                                )
                        if ctx.req_wfg:
                            if x_norm_fp8 is None:
                                raise RuntimeError(
                                    "x_norm_fp8 columnwise storage missing for FP8 fgbw_down wgrad"
                                )
                            if isinstance(x_norm_fp8, _te_QuantizedTensorStorage):
                                x_norm_fp8.update_usage(columnwise_usage=True)
                            if isinstance(dfgbw_fp8, _te_QuantizedTensorStorage):
                                dfgbw_fp8.update_usage(columnwise_usage=True)
                            dW_fg = te_gemm_wgrad_inplace_or_return(
                                x_norm_fp8,
                                dfgbw_fp8,
                                ctx.w_fg_param,
                                act_dtype=act_dtype,
                                w_dtype=ctx.w_fg_dtype,
                                split_acc=wgrad_split_acc,
                            )
                        del dfgbw_fp8
                    if x_norm_fp8 is not None and isinstance(x_norm_fp8, _te_QuantizedTensorStorage):
                        _te_clear_tensor_data(x_norm_fp8)
                        x_norm_fp8 = None
                elif _all_fg_present and (br > 0 and len(fg_slices) >= 2):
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
    fgbw_down_mod: Any | None = None,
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
    fgbw_is_te = bool(
        bw_rank_i > 0
        and fgbw_down_mod is not None
        and TEManagedLinear is not None
        and isinstance(fgbw_down_mod, TEManagedLinear)
    )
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
        (
            fgbw_down_mod.prepare_forward(x_in, allow_non_contiguous=True)
            if fgbw_is_te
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
        fgbw_quantizers = (
            fgbw_down_mod._get_quantizers(False, False, is_grad_enabled)
            if fgbw_is_te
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
        _in_go_q = in_quantizers[5]
        _in_go_dt = getattr(_in_go_q, "dtype", None) if _in_go_q is not None else None
        _in_go_is_e5m2 = (_in_go_dt == _te_tex.DType.kFloat8E5M2)
        _cuda_conv_bwd_on = os.environ.get("GDN2_CUDA_CONV_NORM_BWD", "auto").strip().lower() != "0"
        _in_go_supported_fp8 = bool(
            _in_go_is_e5m2
            or (_in_go_dt == _te_tex.DType.kFloat8E4M3 and _cuda_conv_bwd_on)
        )
        # Note: Do NOT skip arming under _is_outer_ckpt_orig_fwd()! Under non-reentrant
        # checkpointing (te.checkpoint(..., use_reentrant=False)), backward runs on the
        # original forward's autograd ctx (replay ctx is discarded). dqkv_fp8_box holds
        # zero activation tensors until backward populates quantized_grad.
        if (
            _want_dqkv_fp8
            and _in_go_supported_fp8
            and not _te_is_custom(_in_go_q)
        ):
            _rcp = _te_FP8GlobalStateManager.get_fp8_recipe()
            _cc = torch.cuda.get_device_capability(x_in.device)
            if _rcp is not None and _rcp.delayed() and _cc >= (8, 9) and _cc[0] != 10:
                dqkv_fp8_box = dqkv_fp8_box_out
                dqkv_fp8_box["quantizer"] = _in_go_q
                dqkv_fp8_box["need_wgrad"] = bool(in_proj.weight.requires_grad)
                dqkv_fp8_box["quantized_grad"] = None
        expect_dqkv_fp8_box = bool(
            _want_dqkv_fp8
            and _in_go_supported_fp8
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
            fgbw_down_mod if fgbw_is_te else None,
            fgbw_quantizers,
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
