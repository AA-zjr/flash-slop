"""Compressed FP8 Add+RMSNorm+SiLU+MLP with in-place wgrad accumulation."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from speed.common_wgrad import (
    TRITON_AVAILABLE,
    TRITON_IMPORT_ERROR,
    _WAVE19_DEFRAG_STATS,
    _WAVE20_BW_STATS,
    _WAVE23_FP8_STATS,
    _compressed_mlp_add_rmsnorm_bwd_kernel,
    _e4m3_transpose_2d_kernel,
    _fp8_fused_gdn2_frontend_norm_enabled,
    _fp8_mlp_bw_v2_enabled,
    _fp8_te_linear_inplace_wgrad_enabled,
    _reduce_2d_cols_inplace_kernel,
    bf16_bias_wgrad_inplace_or_return,
    bf16_mm_wgrad_inplace_or_return,
    can_accum_wgrad_inplace,
    get_wave19_defrag_stats,
    get_wave20_bw_stats,
    get_wave23_fp8_stats,
    record_wave19_hit,
    record_wave20_hit,
    record_wave23_fallback,
    record_wave23_hit,
    rmsnorm_dw_inplace_or_return,
    tl,
    transpose_e4m3_2d,
    triton,
)

from .runtime import USE_TE, get_te_first_microbatch, is_fp8_runtime_enabled
from .scale_inv_cache import get_cached_fp8_scale_inv
from .sm120_gemm import (
    MODE_F32_CTRL,
    TILE_96x128_4W_CPASYNC,
    TILE_96x128_4W_TMA,
    fp8_sm120_mlp_fc1_silu_quant,
    fp8_sm120_mlp_fc2_dgrad_dsilu_quant,
    is_sm120_fp8_margin_settling,
    parse_sm120_fp8_mlp_epilogue_env,
    record_sm120_fp8_gemm_hit,
    required_fp8_margin_for_mode,
    resolve_sm120_fp8_effective_mode,
    select_sm120_fp8_tile,
)
from .te_compat import (
    TE_HELPERS_IMPORT_ERROR as _COMPRESSED_MLP_IMPORT_ERROR,
    TE_HELPERS_OK as _COMPRESSED_MLP_HELPERS_OK,
    _te_FP8GlobalStateManager,
    _te_Float8TensorStorage,
    _te_QuantizedTensor,
    _te_QuantizedTensorStorage,
    _te_acc_dgrad,
    _te_acc_fprop,
    _te_acc_wgrad,
    _te_cast_if_needed,
    _te_clear_tensor_data,
    _te_general_gemm,
    _te_in_recompute_phase,
    _te_is_cpu_offload_enabled,
    _te_is_custom,
    _te_is_graph_capturing,
    _te_prepare_for_saving,
    _te_requires_grad,
    _te_restore_from_saved,
    _te_tex,
    _wrap_fp8_storage,
)


_COMPRESSED_MLP_STATS: dict[str, Any] = {
    "fwd_hits": 0,
    "fwd_fused_add_hits": 0,
    "bwd_hits": 0,
    "wgrad_inplace_hits": 0,
    "wgrad_fallback_hits": 0,
    "sm120_fc1_fused_hits": 0,
    "sm120_fc2_dgrad_fused_hits": 0,
    "sm120_epilogue_fallback_hits": 0,
    "sm120_epilogue_last_fallback_reason": None,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_compressed_mlp_stats(reset: bool = False) -> dict[str, Any]:
    """Return hit/fallback counters for compressed FP8 MLP & in-place wgrad accumulators."""
    stats = dict(_COMPRESSED_MLP_STATS)
    if reset:
        for k in list(_COMPRESSED_MLP_STATS):
            _COMPRESSED_MLP_STATS[k] = (
                None if k in ("last_fallback_reason", "sm120_epilogue_last_fallback_reason") else 0
            )
    return stats


def _record_sm120_mlp_epilogue_fallback(reason: str, *, require: bool = False) -> None:
    _COMPRESSED_MLP_STATS["sm120_epilogue_fallback_hits"] += 1
    _COMPRESSED_MLP_STATS["sm120_epilogue_last_fallback_reason"] = str(reason)
    if require:
        raise RuntimeError(
            f"SM120_REQUIRE_FP8_MLP_EPILOGUE=1 but SM120 fused MLP epilogue was bypassed: {reason}"
        )


def _try_sm120_fc1_silu_quant(
    ln_out_row: torch.Tensor,
    ln_scale_inv: torch.Tensor,
    fc1_w_fp8: Any,
    fc1_in_dtype: Any,
    fc2_in_q: Any,
    recipe: Any,
    *,
    act_fp8_row: torch.Tensor,
    fc1_out_fp8: torch.Tensor | None,
    fc1_scale: torch.Tensor | None,
    need_fc1_comp: bool,
    _tex_mod: Any = None,
    _device_cc_fn: Any = None,
    _kernel_fn: Any = None,
) -> bool:
    """Attempt fused SM120 FC1 FP8 GEMM + SiLU + quant + block-128 compression (fail-closed)."""
    if (
        os.environ.get("SM120_FP8_MLP_EPILOGUE", "0").strip() == "0"
        and os.environ.get("SM120_REQUIRE_FP8_MLP_EPILOGUE", "0").strip() == "0"
    ):
        return False
    cfg = parse_sm120_fp8_mlp_epilogue_env()
    if not cfg.enabled:
        return False

    tex_mod = _te_tex if _tex_mod is None else _tex_mod
    e4m3_dt = getattr(getattr(tex_mod, "DType", None), "kFloat8E4M3", None)
    if e4m3_dt is None:
        _record_sm120_mlp_epilogue_fallback("missing_te_e4m3_dtype", require=cfg.require)
        return False
    w_data = getattr(fc1_w_fp8, "_data", None)
    w_scale_inv = getattr(fc1_w_fp8, "_scale_inv", None)
    w_dt = getattr(fc1_w_fp8, "_fp8_dtype", None)
    if (
        fc1_in_dtype != e4m3_dt
        or w_dt != e4m3_dt
        or getattr(fc2_in_q, "dtype", None) != e4m3_dt
    ):
        _record_sm120_mlp_epilogue_fallback("fc1_non_e4m3_operand", require=cfg.require)
        return False
    if not isinstance(w_data, torch.Tensor) or not isinstance(w_scale_inv, torch.Tensor):
        _record_sm120_mlp_epilogue_fallback("fc1_missing_weight_storage", require=cfg.require)
        return False

    M, C = int(ln_out_row.shape[0]), int(ln_out_row.shape[1])
    H_mlp, C_w = int(w_data.shape[0]), int(w_data.shape[1])
    if C != C_w or (C % 64) != 0 or (H_mlp % 128) != 0:
        _record_sm120_mlp_epilogue_fallback(
            f"fc1_unaligned_shape(M={M},H={H_mlp},C={C})", require=cfg.require
        )
        return False
    if (
        not ln_out_row.is_contiguous()
        or not w_data.is_contiguous()
        or (ln_out_row.data_ptr() & 15) != 0
        or (w_data.data_ptr() & 15) != 0
    ):
        _record_sm120_mlp_epilogue_fallback("fc1_unaligned_or_noncontig_ptr", require=cfg.require)
        return False

    cc = (
        torch.cuda.get_device_capability(ln_out_row.device)
        if _device_cc_fn is None
        else _device_cc_fn(ln_out_row.device)
    )
    if cc < (12, 0):
        _record_sm120_mlp_epilogue_fallback(f"fc1_requires_sm120_got_sm{cc[0]}{cc[1]}", require=cfg.require)
        return False

    eff_mode, mode_src = resolve_sm120_fp8_effective_mode(
        "TN",
        base_mode=cfg.mode_for_layout("TN"),
    )
    if eff_mode != MODE_F32_CTRL:
        if is_sm120_fp8_margin_settling():
            _record_sm120_mlp_epilogue_fallback("fc1_margin_settling_blocks_fp16acc", require=cfg.require)
            return False
        req_margin = required_fp8_margin_for_mode(eff_mode)
        is_delayed = bool(recipe is not None and callable(getattr(recipe, "delayed", None)) and recipe.delayed())
        obs_margin = int(getattr(recipe, "margin", 0)) if recipe is not None else -1
        if not is_delayed or obs_margin < req_margin:
            _record_sm120_mlp_epilogue_fallback(
                f"fc1_insufficient_fp8_margin(margin={obs_margin},req={req_margin})",
                require=cfg.require,
            )
            return False

    tile_id = select_sm120_fp8_tile(M, H_mlp, C, tile_pref=cfg.tile_pref)
    if tile_id == TILE_96x128_4W_CPASYNC or (tile_id in (1, 2) and (C % 128) != 0):
        if cfg.tile_pref == "auto":
            tile_id = TILE_96x128_4W_TMA
        else:
            _record_sm120_mlp_epilogue_fallback(
                f"fc1_unsupported_tile(tile={tile_id},C={C})", require=cfg.require
            )
            return False

    kernel_fn = fp8_sm120_mlp_fc1_silu_quant if _kernel_fn is None else _kernel_fn
    try:
        kernel_fn(
            ln_out_row,
            w_data,
            ln_scale_inv,
            w_scale_inv,
            fc2_in_q.scale,
            fc2_in_q.amax,
            act_e4m3_out=act_fp8_row,
            fc1_e4m3_out=fc1_out_fp8 if need_fc1_comp else None,
            fc1_scale_out=fc1_scale if need_fc1_comp else None,
            mode=eff_mode,
            tile=tile_id,
            save_fc1_comp=bool(need_fc1_comp),
        )
    except Exception as exc:
        _record_sm120_mlp_epilogue_fallback(
            f"fc1_kernel_exec_failed:{type(exc).__name__}:{exc}", require=cfg.require
        )
        return False

    _COMPRESSED_MLP_STATS["sm120_fc1_fused_hits"] += 1
    record_sm120_fp8_gemm_hit("TN", tile_id, tag="mlp_fc1_silu_hits", mode=eff_mode, recovery_src=mode_src)
    return True


def _try_sm120_fc2_dgrad_dsilu_quant(
    dy_fp8: Any,
    fc2_w_fp8: Any,
    fc1_out_fp8: torch.Tensor | None,
    fc1_scale: torch.Tensor | None,
    fc2_in_scale: torch.Tensor,
    fc1_go_scale: torch.Tensor,
    fc1_go_amax: torch.Tensor,
    recipe: Any,
    *,
    act_col: torch.Tensor | None,
    dfc1_row: torch.Tensor | None,
    dfc1_col: torch.Tensor | None,
    dfc1_is_e5m2: bool,
    _tex_mod: Any = None,
    _device_cc_fn: Any = None,
    _kernel_fn: Any = None,
) -> bool:
    """Attempt fused SM120 FC2 dgrad FP8 GEMM + block-128 dSiLU + act_col + dfc1 row/col."""
    if (
        os.environ.get("SM120_FP8_MLP_EPILOGUE", "0").strip() == "0"
        and os.environ.get("SM120_REQUIRE_FP8_MLP_EPILOGUE", "0").strip() == "0"
    ):
        return False
    cfg = parse_sm120_fp8_mlp_epilogue_env()
    if not cfg.enabled:
        return False

    tex_mod = _te_tex if _tex_mod is None else _tex_mod
    e4m3_dt = getattr(getattr(tex_mod, "DType", None), "kFloat8E4M3", None)
    e5m2_dt = getattr(getattr(tex_mod, "DType", None), "kFloat8E5M2", None)
    if e4m3_dt is None:
        _record_sm120_mlp_epilogue_fallback("missing_te_e4m3_dtype", require=cfg.require)
        return False
    if fc1_out_fp8 is None or fc1_scale is None:
        _record_sm120_mlp_epilogue_fallback("fc2_missing_saved_fc1_comp", require=cfg.require)
        return False
    if bool(getattr(fc2_w_fp8, "_transpose_invalid", False)):
        _record_sm120_mlp_epilogue_fallback("fc2_weight_transpose_invalid", require=cfg.require)
        return False

    dy_data = getattr(dy_fp8, "_data", None)
    dy_scale_inv = getattr(dy_fp8, "_scale_inv", None)
    dy_dt = getattr(dy_fp8, "_fp8_dtype", None)
    w_t_data = getattr(fc2_w_fp8, "_transpose", None)
    w_scale_inv = getattr(fc2_w_fp8, "_scale_inv", None)
    w_dt = getattr(fc2_w_fp8, "_fp8_dtype", None)

    if w_dt != e4m3_dt or dy_dt not in (e4m3_dt, e5m2_dt):
        _record_sm120_mlp_epilogue_fallback("fc2_unsupported_fp8_dtype", require=cfg.require)
        return False
    if (
        not isinstance(dy_data, torch.Tensor)
        or not isinstance(w_t_data, torch.Tensor)
        or not isinstance(dy_scale_inv, torch.Tensor)
        or not isinstance(w_scale_inv, torch.Tensor)
    ):
        _record_sm120_mlp_epilogue_fallback("fc2_missing_fp8_storage", require=cfg.require)
        return False

    if dy_data.ndim > 2 and dy_data.is_contiguous():
        dy_data = dy_data.view(-1, dy_data.shape[-1])
    M, C = int(dy_data.shape[0]), int(dy_data.shape[1])
    H_mlp, C_w = int(w_t_data.shape[0]), int(w_t_data.shape[1])
    if C != C_w or (C % 64) != 0 or (H_mlp % 128) != 0:
        _record_sm120_mlp_epilogue_fallback(
            f"fc2_unaligned_shape(M={M},H={H_mlp},C={C})", require=cfg.require
        )
        return False
    if (
        not dy_data.is_contiguous()
        or not w_t_data.is_contiguous()
        or (dy_data.data_ptr() & 15) != 0
        or (w_t_data.data_ptr() & 15) != 0
    ):
        _record_sm120_mlp_epilogue_fallback("fc2_unaligned_or_noncontig_ptr", require=cfg.require)
        return False

    cc = (
        torch.cuda.get_device_capability(dy_data.device)
        if _device_cc_fn is None
        else _device_cc_fn(dy_data.device)
    )
    if cc < (12, 0):
        _record_sm120_mlp_epilogue_fallback(f"fc2_requires_sm120_got_sm{cc[0]}{cc[1]}", require=cfg.require)
        return False

    a_e5m2 = bool(e5m2_dt is not None and dy_dt == e5m2_dt)
    # Under TE HYBRID (E5M2 dy), force FP32 MMA accumulation so high-magnitude E5M2 grads never overflow FP16.
    dy_q = getattr(dy_fp8, "_quantizer", None)
    w_q = getattr(fc2_w_fp8, "_quantizer", None)
    qids = tuple(id(q) for q in (dy_q, w_q) if q is not None)
    if a_e5m2:
        eff_mode, mode_src = MODE_F32_CTRL, "base"
    else:
        eff_mode, mode_src = resolve_sm120_fp8_effective_mode(
            "NN",
            base_mode=cfg.mode_for_layout("NN"),
            quantizer_ids=qids,
        )
    if eff_mode != MODE_F32_CTRL:
        if is_sm120_fp8_margin_settling():
            _record_sm120_mlp_epilogue_fallback("fc2_margin_settling_blocks_fp16acc", require=cfg.require)
            return False
        req_margin = required_fp8_margin_for_mode(eff_mode)
        is_delayed = bool(recipe is not None and callable(getattr(recipe, "delayed", None)) and recipe.delayed())
        obs_margin = int(getattr(recipe, "margin", 0)) if recipe is not None else -1
        if not is_delayed or obs_margin < req_margin:
            _record_sm120_mlp_epilogue_fallback(
                f"fc2_insufficient_fp8_margin(margin={obs_margin},req={req_margin})",
                require=cfg.require,
            )
            return False

    tile_id = select_sm120_fp8_tile(M, H_mlp, C, tile_pref=cfg.tile_pref)
    if tile_id == TILE_96x128_4W_CPASYNC or (tile_id in (1, 2) and (C % 128) != 0):
        if cfg.tile_pref == "auto":
            tile_id = TILE_96x128_4W_TMA
        else:
            _record_sm120_mlp_epilogue_fallback(
                f"fc2_unsupported_tile(tile={tile_id},C={C})", require=cfg.require
            )
            return False

    kernel_fn = fp8_sm120_mlp_fc2_dgrad_dsilu_quant if _kernel_fn is None else _kernel_fn
    try:
        kernel_fn(
            dy_data,
            w_t_data,
            dy_scale_inv,
            w_scale_inv,
            fc1_out_fp8,
            fc1_scale,
            fc2_in_scale=fc2_in_scale if act_col is not None else None,
            fc1_go_scale=fc1_go_scale if (dfc1_row is not None or dfc1_col is not None) else None,
            fc1_go_amax=fc1_go_amax if (dfc1_row is not None or dfc1_col is not None) else None,
            act_col_out=act_col,
            dfc1_row_out=dfc1_row,
            dfc1_col_out=dfc1_col,
            mode=eff_mode,
            tile=tile_id,
            a_e5m2=a_e5m2,
            dfc1_is_e5m2=bool(dfc1_is_e5m2),
        )
    except Exception as exc:
        _record_sm120_mlp_epilogue_fallback(
            f"fc2_kernel_exec_failed:{type(exc).__name__}:{exc}", require=cfg.require
        )
        return False

    _COMPRESSED_MLP_STATS["sm120_fc2_dgrad_fused_hits"] += 1
    record_sm120_fp8_gemm_hit(
        "NN", tile_id, e5m2=a_e5m2, tag="mlp_fc2_dsilu_hits", mode=eff_mode, recovery_src=mode_src
    )
    return True


def record_compressed_mlp_fallback(reason: str) -> None:
    """Record a fallback from compressed FP8 MLP."""
    _COMPRESSED_MLP_STATS["fallback_hits"] += 1
    _COMPRESSED_MLP_STATS["last_fallback_reason"] = str(reason)


def record_wgrad_inplace_hit(n: int = 1) -> None:
    """Record in-place param.grad accumulation hits outside te_gemm_wgrad_inplace_or_return."""
    _COMPRESSED_MLP_STATS["wgrad_inplace_hits"] += int(n)




def te_gemm_wgrad_inplace_or_return(
    a: Any,
    b: Any,
    param: Any,
    *,
    act_dtype: torch.dtype,
    w_dtype: torch.dtype,
    split_acc: bool,
    stats_dict: dict[str, Any] | None = None,
) -> torch.Tensor | None:
    """Run TE wgrad NT GEMM, accumulating into ``param.grad`` when safe or returning dW.

    Unlike TE's built-in ``fuse_wgrad_accumulation``, this checks ``param.grad is None``
    instead of ``is_first_microbatch`` so reverse backward pass ordering in Loop-2
    never overwrites prior passes.
    """
    if _te_general_gemm is None or _te_cast_if_needed is None:
        raise RuntimeError("TE general_gemm helpers are unavailable")
    sdict = _COMPRESSED_MLP_STATS if stats_dict is None else stats_dict
    if can_accum_wgrad_inplace(param, act_dtype):
        existing = param.grad
        can_use_existing = (
            existing is not None
            and existing.dtype == act_dtype
            and existing.device == param.device
            and existing.shape == param.shape
            and existing.is_contiguous()
        )
        if existing is None:
            out_buf = torch.empty_like(param)
            param.grad = out_buf
            acc = False
        elif can_use_existing:
            out_buf = existing
            acc = True
        else:
            sdict["wgrad_fallback_hits"] = int(sdict.get("wgrad_fallback_hits", 0)) + 1
            dw_t, *_ = _te_general_gemm(
                a,
                b,
                layout="NT",
                grad=True,
                out=None,
                out_dtype=act_dtype,
                accumulate=False,
                use_split_accumulator=split_acc,
            )
            return _te_cast_if_needed(dw_t, w_dtype)

        _te_general_gemm(
            a,
            b,
            layout="NT",
            grad=True,
            out=out_buf,
            out_dtype=act_dtype,
            accumulate=acc,
            alpha=1.0,
            beta=(1.0 if acc else None),
            use_split_accumulator=split_acc,
        )
        sdict["wgrad_inplace_hits"] = int(sdict.get("wgrad_inplace_hits", 0)) + 1
        return None

    dw_t, *_ = _te_general_gemm(
        a,
        b,
        layout="NT",
        grad=True,
        out=None,
        out_dtype=act_dtype,
        accumulate=False,
        use_split_accumulator=split_acc,
    )
    return _te_cast_if_needed(dw_t, w_dtype)



if TRITON_AVAILABLE:

    @triton.jit
    def _compressed_mlp_add_rmsnorm_fwd_kernel(
        res_ptr,
        delta_ptr,
        ln_w_ptr,
        scale_ptr,
        amax_i32_ptr,
        x_sum_ptr,
        y_out_ptr,
        y_e4m3_ptr,
        rstd_ptr,
        n_rows,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_DELTA: tl.constexpr,
        SAVE_X_SUM: tl.constexpr,
        SAVE_Y_OUT: tl.constexpr,
        USE_CG_AMAX: tl.constexpr,
    ):
        """Fused optional residual add + RMSNorm + E4M3 quantization with amax update."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr).to(tl.float32)
        cta_amax = 0.0

        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < n_rows:
                base = row * n_cols
                if HAS_DELTA:
                    res = tl.load(res_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                    dlt = tl.load(delta_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                    x_sum = (res + dlt).to(res_ptr.dtype.element_ty)
                    if SAVE_X_SUM:
                        tl.store(x_sum_ptr + base + offs, x_sum, mask=mask)
                else:
                    x_sum = tl.load(res_ptr + base + offs, mask=mask, other=0.0)
                if SAVE_Y_OUT:
                    tl.store(y_out_ptr + base + offs, x_sum, mask=mask)

                xf = x_sum.to(tl.float32)
                rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / n_cols + eps)
                tl.store(rstd_ptr + row, rstd)

                y_f = xf * rstd * w
                row_amax = tl.max(tl.where(mask, tl.abs(y_f), 0.0), axis=0)
                cta_amax = tl.maximum(cta_amax, row_amax)

                yq = tl.clamp(y_f * scale, -448.0, 448.0).to(y_e4m3_ptr.dtype.element_ty)
                tl.store(y_e4m3_ptr + base + offs, yq, mask=mask)

        amax_i32 = cta_amax.to(tl.int32, bitcast=True)
        if USE_CG_AMAX:
            if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
                tl.atomic_max(amax_i32_ptr, amax_i32)
        else:
            tl.atomic_max(amax_i32_ptr, amax_i32)

    @triton.jit
    def _compressed_mlp_silu_quant_fwd_kernel(
        fc1_ptr,
        fc2_in_scale_ptr,
        fc2_in_amax_i32_ptr,
        fc1_e4m3_ptr,
        fc1_scale_ptr,
        act_e4m3_ptr,
        M,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        GROUP_M: tl.constexpr,
        SAVE_FC1_COMP: tl.constexpr,
        USE_CG_AMAX: tl.constexpr,
    ):
        """Fused SiLU + E4M3 quantization and optional block-128 E4M3 fc1 compression."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        cols = pid_n * BN + tl.arange(0, BN)
        n_mask = cols < N
        fc2_scale = tl.load(fc2_in_scale_ptr).to(tl.float32)
        cta_amax = 0.0

        for g in range(0, GROUP_M):
            row_start = (pid_m * GROUP_M + g) * BM
            if row_start < M:
                rows = row_start + tl.arange(0, BM)
                m_mask = rows < M
                mask = m_mask[:, None] & n_mask[None, :]

                offs = rows[:, None] * N + cols[None, :]
                x = tl.load(fc1_ptr + offs, mask=mask, other=0.0).to(tl.float32)

                if SAVE_FC1_COMP:
                    row_amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
                    blk_scale = row_amax / 448.0
                    # Coalesced [N_BLK, M] scale layout across rows
                    tl.store(fc1_scale_ptr + pid_n * M + rows, blk_scale, mask=m_mask)
                    x_comp = tl.clamp(x / blk_scale[:, None], -448.0, 448.0).to(fc1_e4m3_ptr.dtype.element_ty)
                    tl.store(fc1_e4m3_ptr + offs, x_comp, mask=mask)

                sig = tl.sigmoid(x)
                act = x * sig
                tile_amax = tl.max(tl.where(mask, tl.abs(act), 0.0))
                cta_amax = tl.maximum(cta_amax, tile_amax)

                act_q = tl.clamp(act * fc2_scale, -448.0, 448.0).to(act_e4m3_ptr.dtype.element_ty)
                tl.store(act_e4m3_ptr + offs, act_q, mask=mask)

        amax_i32 = cta_amax.to(tl.int32, bitcast=True)
        if USE_CG_AMAX:
            if amax_i32 > tl.load(fc2_in_amax_i32_ptr, cache_modifier=".cg"):
                tl.atomic_max(fc2_in_amax_i32_ptr, amax_i32)
        else:
            tl.atomic_max(fc2_in_amax_i32_ptr, amax_i32)

    @triton.jit
    def _compressed_mlp_dsilu_recomp_bwd_kernel(
        dact_ptr,
        fc1_e4m3_ptr,
        fc1_scale_ptr,
        fc2_in_scale_ptr,
        fc1_go_scale_ptr,
        fc1_go_amax_i32_ptr,
        act_col_ptr,
        dfc1_row_ptr,
        dfc1_col_ptr,
        M,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        DFC1_MAX_VAL: tl.constexpr,
        COMPUTE_ACT_COL: tl.constexpr,
        COMPUTE_DFC1_ROW: tl.constexpr,
        COMPUTE_DFC1_COL: tl.constexpr,
        USE_CG_AMAX: tl.constexpr,
    ):
        """Fused block-128 fc1 dequant + dSiLU + act_col E4M3 + dfc1 row/col quantization."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        m_mask = rows < M
        n_mask = cols < N
        mask = m_mask[:, None] & n_mask[None, :]
        tmask = n_mask[:, None] & m_mask[None, :]

        row_offs = rows[:, None] * N + cols[None, :]
        col_offs = cols[:, None] * M + rows[None, :]

        blk_idx = (pid_n * BN) // 128
        blk_scale = tl.load(fc1_scale_ptr + blk_idx * M + rows, mask=m_mask, other=1.0).to(tl.float32)

        fc1_q = tl.load(fc1_e4m3_ptr + row_offs, mask=mask, other=0.0).to(tl.float32)
        x = fc1_q * blk_scale[:, None]
        dact = tl.load(dact_ptr + row_offs, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(x)
        if COMPUTE_ACT_COL:
            act = x * sig
            fc2_in_scale = tl.load(fc2_in_scale_ptr).to(tl.float32)
            act_q = tl.clamp(act * fc2_in_scale, -448.0, 448.0).to(
                act_col_ptr.dtype.element_ty
            )
            tl.store(act_col_ptr + col_offs, tl.trans(act_q), mask=tmask)

        if COMPUTE_DFC1_ROW or COMPUTE_DFC1_COL:
            dfc1 = dact * sig * (1.0 + x * (1.0 - sig))
            tile_amax = tl.max(tl.where(mask, tl.abs(dfc1), 0.0))
            amax_i32 = tile_amax.to(tl.int32, bitcast=True)
            if USE_CG_AMAX:
                if amax_i32 > tl.load(fc1_go_amax_i32_ptr, cache_modifier=".cg"):
                    tl.atomic_max(fc1_go_amax_i32_ptr, amax_i32)
            else:
                tl.atomic_max(fc1_go_amax_i32_ptr, amax_i32)

            fc1_go_scale = tl.load(fc1_go_scale_ptr).to(tl.float32)
            dfc1_q = tl.clamp(dfc1 * fc1_go_scale, -DFC1_MAX_VAL, DFC1_MAX_VAL).to(
                dfc1_row_ptr.dtype.element_ty
            )
            if COMPUTE_DFC1_ROW:
                tl.store(dfc1_row_ptr + row_offs, dfc1_q, mask=mask)
            if COMPUTE_DFC1_COL:
                tl.store(dfc1_col_ptr + col_offs, tl.trans(dfc1_q), mask=tmask)



def can_use_compressed_fp8_mlp(
    mod: Any,
    x: torch.Tensor,
    delta: torch.Tensor | None = None,
) -> tuple[bool, str | None]:
    """Return (eligible, reason_if_not) for FP8-compressed FusedAddRMSNormSiLUMLP."""
    if os.environ.get("FP8_MLP_COMPRESS_ACT", "1").strip().lower() != "1":
        return False, "disabled_by_env:FP8_MLP_COMPRESS_ACT"
    if not USE_TE:
        return False, "transformer_engine_unavailable"
    if not _COMPRESSED_MLP_HELPERS_OK:
        return False, f"te_helpers_unavailable:{_COMPRESSED_MLP_IMPORT_ERROR}"
    if not TRITON_AVAILABLE:
        return False, f"triton_unavailable:{TRITON_IMPORT_ERROR}"
    if not is_fp8_runtime_enabled():
        return False, "fp8_runtime_disabled"
    if not _te_FP8GlobalStateManager.is_fp8_enabled():
        return False, "fp8_autocast_inactive"
    if _te_FP8GlobalStateManager.is_fp8_calibration():
        return False, "fp8_calibration_active"
    if _te_is_cpu_offload_enabled():
        return False, "cpu_offload_unsupported"

    recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
    if recipe is None or not recipe.delayed():
        return False, f"requires_delayed_scaling_recipe:{type(recipe).__name__}"

    if not x.is_cuda:
        return False, f"non_cuda_device:{x.device}"
    if torch.cuda.get_device_capability(x.device) < (8, 9):
        return False, f"cc_below_sm89:{torch.cuda.get_device_capability(x.device)}"
    if x.dtype != torch.bfloat16:
        return False, f"unsupported_dtype:{x.dtype}"
    if x.ndim < 2:
        return False, f"ndim_lt_2:{x.ndim}"

    if getattr(mod, "normalization", "") != "RMSNorm":
        return False, f"normalization_not_rmsnorm:{getattr(mod, 'normalization', None)}"
    if getattr(mod, "activation", "") != "silu":
        return False, f"activation_not_silu:{getattr(mod, 'activation', None)}"
    if getattr(mod, "use_bias", False) or getattr(mod, "return_bias", False):
        return False, "bias_unsupported"
    if getattr(mod, "return_layernorm_output", False) or getattr(mod, "return_layernorm_output_gathered", False):
        return False, "return_layernorm_output_unsupported"
    if getattr(mod, "layer_norm_bias", None) is not None:
        return False, "layer_norm_bias_unsupported"
    if int(getattr(mod, "tp_size", 1)) != 1 or bool(getattr(mod, "sequence_parallel", False)):
        return False, "tp_unsupported"
    if bool(getattr(mod, "zero_centered_gamma", False)):
        return False, "zero_centered_gamma_unsupported"
    if bool(getattr(mod, "fuse_wgrad_accumulation", False)):
        return False, "fuse_wgrad_accumulation_unsupported"

    wgrad_store = getattr(mod, "wgrad_store", None)
    if wgrad_store is not None and wgrad_store.delay_wgrad_compute():
        return False, "delay_wgrad_unsupported"

    fc1_w = mod.fc1_weight_parameter() if hasattr(mod, "fc1_weight_parameter") else getattr(mod, "fc1_weight", None)
    fc2_w = mod.fc2_weight_parameter() if hasattr(mod, "fc2_weight_parameter") else getattr(mod, "fc2_weight", None)
    ln_w = mod.norm_weight_parameter() if hasattr(mod, "norm_weight_parameter") else getattr(mod, "layer_norm_weight", None)
    if ln_w is None or fc1_w is None or fc2_w is None:
        return False, "missing_parameters"
    if isinstance(fc1_w, _te_QuantizedTensor) or isinstance(fc2_w, _te_QuantizedTensor):
        return False, "fp8_primary_weights_unsupported"

    C = int(x.shape[-1])
    M = int(x.numel() // max(1, C))
    H = int(fc1_w.shape[0])
    if M <= 0 or (M % 16) != 0:
        return False, f"unaligned_M:{M}"
    if C <= 0 or (C % 16) != 0 or C > 4096:
        return False, f"unsupported_C:{C}"
    if H <= 0 or (H % 128) != 0:
        return False, f"unaligned_H:{H}"

    if delta is not None:
        if delta.shape != x.shape or delta.device != x.device or delta.dtype != x.dtype:
            return False, "delta_shape_device_dtype_mismatch"

    return True, None



if USE_TE and _COMPRESSED_MLP_HELPERS_OK and TRITON_AVAILABLE:

    class _CompressedAddRMSNormSiLUMLPFunc(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            delta: torch.Tensor | None,
            ln_weight: torch.Tensor,
            fc1_weight: torch.Tensor,
            fc2_weight: torch.Tensor,
            non_tensor_args: tuple[Any, ...],
        ) -> torch.Tensor:
            (
                mod,
                eps,
                add_residual_out,
                is_first_microbatch,
                skip_fp8_weight_update,
                is_grad_enabled,
                activation_dtype,
                fc1_in_q,
                fc1_w_q,
                fc1_go_q,
                fc2_in_q,
                fc2_w_q,
                fc2_go_q,
                recipe,
            ) = non_tensor_args

            if ctx is not None:
                ctx.set_materialize_grads(False)

            orig_shape = x.shape
            C = int(x.shape[-1])
            M = int(x.numel() // C)
            H_mlp = int(fc1_weight.shape[0])
            N_BLK = H_mlp // 128
            block_c = max(128, 1 << (C - 1).bit_length())
            norm_warps = 4 if block_c <= 2048 else 8

            fprop_split_acc = _te_acc_fprop
            if hasattr(recipe, "fp8_gemm_fprop"):
                fprop_split_acc = recipe.fp8_gemm_fprop.use_split_accumulator

            needs_dgrad_input = bool(
                is_grad_enabled
                and (
                    x.requires_grad
                    or (delta is not None and delta.requires_grad)
                    or ln_weight.requires_grad
                )
            )
            w_colwise = bool(is_grad_enabled and (needs_dgrad_input or fc1_weight.requires_grad or fc2_weight.requires_grad))
            fc1_w_q.set_usage(rowwise=True, columnwise=w_colwise)
            fc2_w_q.set_usage(rowwise=True, columnwise=w_colwise)
            update_ws = (is_first_microbatch is None or bool(is_first_microbatch))
            cache_suffix1 = None if is_first_microbatch is None else "fc1_weight"
            cache_suffix2 = None if is_first_microbatch is None else "fc2_weight"
            fc1_w_fp8 = mod.get_weight_workspace(
                tensor=fc1_weight,
                quantizer=fc1_w_q,
                cache_name=cache_suffix1,
                update_workspace=update_ws,
                skip_update_flag=skip_fp8_weight_update,
                fsdp_group=mod.fsdp_group,
                workspace_dtype=activation_dtype,
            )
            fc2_w_fp8 = mod.get_weight_workspace(
                tensor=fc2_weight,
                quantizer=fc2_w_q,
                cache_name=cache_suffix2,
                update_workspace=update_ws,
                skip_update_flag=skip_fp8_weight_update,
                fsdp_group=mod.fsdp_group,
                workspace_dtype=activation_dtype,
            )
            fc1_w_fp8.update_usage(rowwise_usage=True)
            fc2_w_fp8.update_usage(rowwise_usage=True)

            x2d = _te_cast_if_needed(x.reshape(M, C), activation_dtype).contiguous()
            ln_w_cast = _te_cast_if_needed(ln_weight, activation_dtype).contiguous()

            ln_scale_inv = get_cached_fp8_scale_inv(fc1_in_q.scale, phase="fwd")
            ln_out_row = torch.empty((M, C), device=x.device, dtype=torch.float8_e4m3fn)
            rstd = torch.empty((M,), device=x.device, dtype=torch.float32)

            has_delta = delta is not None
            save_x_sum = bool(is_grad_enabled and needs_dgrad_input)
            _fuse_res_out_env = os.environ.get("FP8_MLP_FUSE_RESIDUAL_OUT", "1").strip()
            if _fuse_res_out_env not in ("0", "1"):
                raise RuntimeError(
                    f"FP8_MLP_FUSE_RESIDUAL_OUT must be 0|1, got {_fuse_res_out_env!r}"
                )
            fuse_res_out = bool(add_residual_out and _fuse_res_out_env == "1")
            if has_delta:
                assert delta is not None
                d2d = _te_cast_if_needed(delta.reshape(M, C), activation_dtype).contiguous()
                need_x_sum_buf = bool(save_x_sum or (add_residual_out and not fuse_res_out))
                x_sum = (
                    torch.empty((M, C), device=x.device, dtype=activation_dtype)
                    if need_x_sum_buf
                    else x2d
                )
            else:
                d2d = x2d
                x_sum = x2d

            y_out = (
                torch.empty((M, C), device=x.device, dtype=activation_dtype)
                if fuse_res_out
                else x_sum
            )

            v2_on = _fp8_mlp_bw_v2_enabled()
            k1_group_m = 8 if (v2_on and M >= 128) else 1
            k1_warps = 8 if (v2_on and block_c >= 2048) else norm_warps
            _compressed_mlp_add_rmsnorm_fwd_kernel[(triton.cdiv(M, k1_group_m),)](
                x2d,
                d2d,
                ln_w_cast,
                fc1_in_q.scale,
                fc1_in_q.amax.view(torch.int32),
                x_sum,
                y_out,
                ln_out_row,
                rstd,
                M,
                n_cols=C,
                eps=float(eps),
                GROUP_M=k1_group_m,
                BLOCK_C=block_c,
                HAS_DELTA=has_delta,
                SAVE_X_SUM=bool(has_delta and (save_x_sum or (add_residual_out and not fuse_res_out))),
                SAVE_Y_OUT=fuse_res_out,
                USE_CG_AMAX=v2_on,
                num_warps=k1_warps,
            )
            if v2_on:
                _WAVE20_BW_STATS["mlp_k1_grouped_hits"] += 1
            need_fc1_comp = bool(is_grad_enabled and (needs_dgrad_input or fc1_weight.requires_grad or fc2_weight.requires_grad))
            if need_fc1_comp:
                fc1_out_fp8 = torch.empty((M, H_mlp), device=x.device, dtype=torch.float8_e4m3fn)
                fc1_scale = torch.empty((N_BLK, M), device=x.device, dtype=torch.float32)
            else:
                fc1_out_fp8 = torch.empty((1,), device=x.device, dtype=torch.float8_e4m3fn)
                fc1_scale = torch.empty((1,), device=x.device, dtype=torch.float32)
            act_fp8_row = torch.empty((M, H_mlp), device=x.device, dtype=torch.float8_e4m3fn)
            fc2_in_scale_inv = get_cached_fp8_scale_inv(fc2_in_q.scale, phase="fwd")

            fused_fc1_done = _try_sm120_fc1_silu_quant(
                ln_out_row,
                ln_scale_inv,
                fc1_w_fp8,
                fc1_in_q.dtype,
                fc2_in_q,
                recipe,
                act_fp8_row=act_fp8_row,
                fc1_out_fp8=fc1_out_fp8,
                fc1_scale=fc1_scale,
                need_fc1_comp=need_fc1_comp,
            )
            if not fused_fc1_done:
                ln_out_fp8 = _wrap_fp8_storage(ln_out_row, None, fc1_in_q, ln_scale_inv, fc1_in_q.dtype)
                fc1_out, *_ = _te_general_gemm(
                    fc1_w_fp8,
                    ln_out_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                BM2 = 16
                k2_group_m = 1
                _compressed_mlp_silu_quant_fwd_kernel[(triton.cdiv(M, BM2 * k2_group_m), N_BLK)](
                    fc1_out,
                    fc2_in_q.scale,
                    fc2_in_q.amax.view(torch.int32),
                    fc1_out_fp8,
                    fc1_scale,
                    act_fp8_row,
                    M,
                    N=H_mlp,
                    BM=BM2,
                    BN=128,
                    GROUP_M=k2_group_m,
                    SAVE_FC1_COMP=need_fc1_comp,
                    USE_CG_AMAX=v2_on,
                    num_warps=4,
                )
                if v2_on:
                    _WAVE20_BW_STATS["mlp_k2_grouped_hits"] += 1
                del fc1_out

            act_fp8_wrap = _wrap_fp8_storage(act_fp8_row, None, fc2_in_q, fc2_in_scale_inv, fc2_in_q.dtype)
            if fuse_res_out:
                _te_general_gemm(
                    fc2_w_fp8,
                    act_fp8_wrap,
                    out_dtype=activation_dtype,
                    out=y_out,
                    accumulate=True,
                    use_split_accumulator=fprop_split_acc,
                )
                del act_fp8_wrap, act_fp8_row
                _COMPRESSED_MLP_STATS["fwd_fc2_accum_res_hits"] = (
                    int(_COMPRESSED_MLP_STATS.get("fwd_fc2_accum_res_hits", 0)) + 1
                )
            else:
                fc2_out, *_ = _te_general_gemm(
                    fc2_w_fp8,
                    act_fp8_wrap,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                del act_fp8_wrap, act_fp8_row
                y_out = (x_sum + fc2_out) if add_residual_out else fc2_out

            _COMPRESSED_MLP_STATS["fwd_hits"] += 1
            if has_delta and add_residual_out:
                _COMPRESSED_MLP_STATS["fwd_fused_add_hits"] += 1

            if is_grad_enabled and ctx is not None:
                need_ln_w = bool(ln_weight.requires_grad)
                need_fc1_w = bool(fc1_weight.requires_grad)
                need_fc2_w = bool(fc2_weight.requires_grad)
                # Mark genuinely private activation buffers eligible for fine-grained async
                # PCIe offload (no-op unless an outer offload_scope is active). Never mark
                # shared cached TE weights (fc1_w_fp8 / fc2_w_fp8) or aliased residual outputs.
                from speed.runtime.act_offload import mark_offloadable_activation

                if need_fc1_comp:
                    mark_offloadable_activation(fc1_out_fp8)
                if need_fc1_w:
                    mark_offloadable_activation(ln_out_row)
                if (
                    needs_dgrad_input
                    and has_delta
                    and save_x_sum
                    and fuse_res_out
                    and (x_sum is not x2d)
                    and (x_sum is not y_out)
                ):
                    mark_offloadable_activation(x_sum)
                tensors_to_save, tensor_objects = _te_prepare_for_saving(
                    x_sum if needs_dgrad_input else None,
                    rstd if needs_dgrad_input else None,
                    ln_w_cast if needs_dgrad_input else None,
                    fc1_out_fp8 if need_fc1_comp else None,
                    fc1_scale if need_fc1_comp else None,
                    ln_out_row.view(torch.uint8) if need_fc1_w else None,
                    ln_scale_inv if need_fc1_w else None,
                    fc1_w_fp8 if (needs_dgrad_input or need_fc1_w) else None,
                    fc2_w_fp8 if (need_fc1_comp) else None,
                )
                ctx.save_for_backward(*tensors_to_save)
                ctx.tensor_objects = tensor_objects

                ctx.orig_shape = orig_shape
                ctx.M = M
                ctx.C = C
                ctx.H_mlp = H_mlp
                ctx.has_delta = has_delta
                ctx.add_residual_out = bool(add_residual_out)
                ctx.activation_dtype = activation_dtype
                ctx.x_dtype = x.dtype
                ctx.delta_dtype = delta.dtype if delta is not None else x.dtype
                ctx.ln_w_dtype = ln_weight.dtype
                ctx.fc1_w_dtype = fc1_weight.dtype
                ctx.fc2_w_dtype = fc2_weight.dtype
                ctx.ln_weight_param = ln_weight
                ctx.fc1_weight_param = fc1_weight
                ctx.fc2_weight_param = fc2_weight
                ctx.req_dx = bool(x.requires_grad)
                ctx.req_ddelta = bool(delta is not None and delta.requires_grad)
                ctx.req_ln_w = need_ln_w
                ctx.req_fc1_w = need_fc1_w
                ctx.req_fc2_w = need_fc2_w
                ctx.needs_dgrad_input = needs_dgrad_input
                ctx.fc1_in_q = fc1_in_q
                ctx.fc1_go_q = fc1_go_q
                ctx.fc2_in_q = fc2_in_q
                ctx.fc2_go_q = fc2_go_q
                ctx.recipe = recipe

                ctx.reduce_and_update_bwd_fp8_tensors = False
                if _te_requires_grad(
                    *(t for t in (x, delta, ln_weight, fc1_weight, fc2_weight) if t is not None)
                ):
                    _first_fp8_module = _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE
                    ctx.reduce_and_update_bwd_fp8_tensors = (
                        _te_FP8GlobalStateManager.is_first_fp8_module()
                    )
                    if _te_in_recompute_phase():
                        _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE = _first_fp8_module

            return y_out.view(orig_shape)

        @staticmethod
        def backward(ctx, dy: torch.Tensor | None):
            (
                x_sum,
                rstd,
                ln_w_cast,
                fc1_out_fp8,
                fc1_scale,
                ln_data,
                ln_scale_inv,
                fc1_w_fp8,
                fc2_w_fp8,
            ) = _te_restore_from_saved(ctx.tensor_objects, ctx.saved_tensors)
            ctx.tensor_objects = None

            if dy is None:
                return (None, None, None, None, None, None)

            M = ctx.M
            C = ctx.C
            H_mlp = ctx.H_mlp
            act_dtype = ctx.activation_dtype
            recipe = ctx.recipe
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

            dy_2d = _te_cast_if_needed(dy.reshape(M, C), act_dtype).contiguous()
            ctx.fc2_go_q.set_usage(rowwise=True, columnwise=ctx.req_fc2_w)
            dy_fp8 = ctx.fc2_go_q(dy_2d)

            # 1+2) FC2 dgrad + K3 (dequant fc1_e4m3 + recompute SiLU & dSiLU -> act_col + dfc1 row/col)
            need_dact = bool(ctx.needs_dgrad_input or ctx.req_fc1_w or ctx.req_fc2_w)
            dfc1_is_e5m2 = (ctx.fc1_go_q.dtype == _te_tex.DType.kFloat8E5M2)
            dfc1_torch_dt = torch.float8_e5m2 if dfc1_is_e5m2 else torch.float8_e4m3fn
            dfc1_max = 57344.0 if dfc1_is_e5m2 else 448.0

            need_dfc1_row = bool(ctx.needs_dgrad_input)
            need_dfc1_col = bool(ctx.req_fc1_w)
            act_col = (
                torch.empty((H_mlp, M), device=dy.device, dtype=torch.float8_e4m3fn)
                if ctx.req_fc2_w
                else torch.empty((1,), device=dy.device, dtype=torch.float8_e4m3fn)
            )
            dfc1_row = (
                torch.empty((M, H_mlp), device=dy.device, dtype=dfc1_torch_dt)
                if need_dfc1_row
                else torch.empty((1,), device=dy.device, dtype=dfc1_torch_dt)
            )
            dfc1_col = (
                torch.empty((H_mlp, M), device=dy.device, dtype=dfc1_torch_dt)
                if need_dfc1_col
                else torch.empty((1,), device=dy.device, dtype=dfc1_torch_dt)
            )

            fc2_in_scale = ctx.fc2_in_q.scale
            fc1_go_scale = ctx.fc1_go_q.scale
            fc2_in_scale_inv = get_cached_fp8_scale_inv(fc2_in_scale, phase="fwd")
            fc1_go_scale_inv = get_cached_fp8_scale_inv(fc1_go_scale, phase="bwd")

            v2_on = _fp8_mlp_bw_v2_enabled()
            if need_dact and (ctx.req_fc2_w or need_dfc1_row or need_dfc1_col):
                dy_fp8.update_usage(rowwise_usage=True)
                fc2_w_fp8.update_usage(columnwise_usage=True)
                fused_fc2_done = _try_sm120_fc2_dgrad_dsilu_quant(
                    dy_fp8,
                    fc2_w_fp8,
                    fc1_out_fp8,
                    fc1_scale,
                    fc2_in_scale,
                    fc1_go_scale,
                    ctx.fc1_go_q.amax,
                    recipe,
                    act_col=act_col if ctx.req_fc2_w else None,
                    dfc1_row=dfc1_row if need_dfc1_row else None,
                    dfc1_col=dfc1_col if need_dfc1_col else None,
                    dfc1_is_e5m2=dfc1_is_e5m2,
                )
                if not fused_fc2_done:
                    dact, *_ = _te_general_gemm(
                        fc2_w_fp8,
                        dy_fp8,
                        layout="NN",
                        grad=True,
                        out_dtype=act_dtype,
                        use_split_accumulator=dgrad_split_acc,
                    )
                    if v2_on:
                        k3_bm, k3_bn, k3_warps = 32, 128, 8
                    else:
                        k3_bm, k3_bn, k3_warps = 32, 128, 4
                    _compressed_mlp_dsilu_recomp_bwd_kernel[
                        (triton.cdiv(M, k3_bm), triton.cdiv(H_mlp, k3_bn))
                    ](
                        dact,
                        fc1_out_fp8,
                        fc1_scale,
                        fc2_in_scale,
                        fc1_go_scale,
                        ctx.fc1_go_q.amax.view(torch.int32),
                        act_col,
                        dfc1_row,
                        dfc1_col,
                        M,
                        N=H_mlp,
                        BM=k3_bm,
                        BN=k3_bn,
                        DFC1_MAX_VAL=dfc1_max,
                        COMPUTE_ACT_COL=ctx.req_fc2_w,
                        COMPUTE_DFC1_ROW=need_dfc1_row,
                        COMPUTE_DFC1_COL=need_dfc1_col,
                        USE_CG_AMAX=v2_on,
                        num_warps=k3_warps,
                        num_stages=1,
                    )
                    if v2_on:
                        _WAVE20_BW_STATS["mlp_k3_coalesced64_hits"] += 1
                    del dact

            # 3) FC2 wgrad (NT) - direct in-place accumulation into fc2_weight.grad when safe
            dw2_ret = None
            if ctx.req_fc2_w:
                act_col_wrap = _wrap_fp8_storage(
                    None, act_col, ctx.fc2_in_q, fc2_in_scale_inv, ctx.fc2_in_q.dtype
                )
                dy_fp8.update_usage(columnwise_usage=True)
                dw2_ret = te_gemm_wgrad_inplace_or_return(
                    act_col_wrap,
                    dy_fp8,
                    ctx.fc2_weight_param,
                    act_dtype=act_dtype,
                    w_dtype=ctx.fc2_w_dtype,
                    split_acc=wgrad_split_acc,
                )
                del act_col_wrap
            del act_col, dy_fp8

            # 4) FC1 dgrad (NN) + FC1 wgrad (NT)
            dfc1_wrap = (
                _wrap_fp8_storage(
                    dfc1_row if need_dfc1_row else None,
                    dfc1_col if need_dfc1_col else None,
                    ctx.fc1_go_q,
                    fc1_go_scale_inv,
                    ctx.fc1_go_q.dtype,
                )
                if (need_dfc1_row or need_dfc1_col)
                else None
            )

            dx_norm = None
            if need_dfc1_row and dfc1_wrap is not None:
                fc1_w_fp8.update_usage(columnwise_usage=True)
                dx_norm, *_ = _te_general_gemm(
                    fc1_w_fp8,
                    dfc1_wrap,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )

            dw1_ret = None
            if ctx.req_fc1_w and dfc1_wrap is not None and ln_data is not None:
                ln_col = transpose_e4m3_2d(ln_data)
                ln_wrap = _te_Float8TensorStorage(
                    data=ln_data,
                    fp8_scale_inv=ln_scale_inv,
                    fp8_dtype=ctx.fc1_in_q.dtype,
                    data_transpose=ln_col.view(torch.uint8),
                    quantizer=ctx.fc1_in_q,
                )
                dw1_ret = te_gemm_wgrad_inplace_or_return(
                    ln_wrap,
                    dfc1_wrap,
                    ctx.fc1_weight_param,
                    act_dtype=act_dtype,
                    w_dtype=ctx.fc1_w_dtype,
                    split_acc=wgrad_split_acc,
                )
                _te_clear_tensor_data(ln_wrap)
                del ln_wrap
            del dfc1_row, dfc1_col, dfc1_wrap

            # 5) K4: Fused Add + RMSNorm backward (adds dy into dx when add_residual_out=True)
            dx_out = None
            ddelta_out = None
            d_ln_w = None
            if ctx.needs_dgrad_input and dx_norm is not None:
                group_m = 32
                n_prog = triton.cdiv(M, group_m)
                block_c = max(128, 1 << (C - 1).bit_length())
                norm_warps = 8 if (v2_on and block_c >= 2048) else (4 if block_c <= 2048 else 8)
                dx_total = torch.empty((M, C), device=dy.device, dtype=act_dtype)
                dw_part = torch.empty((n_prog, C), device=dy.device, dtype=torch.float32)
                _compressed_mlp_add_rmsnorm_bwd_kernel[(n_prog,)](
                    dy_2d,
                    dx_norm,
                    x_sum,
                    ln_w_cast,
                    rstd,
                    dx_total,
                    dw_part,
                    M,
                    n_cols=C,
                    GROUP_M=group_m,
                    BLOCK_C=block_c,
                    HAS_DX_SUM=ctx.add_residual_out,
                    num_warps=norm_warps,
                )
                if v2_on:
                    _WAVE20_BW_STATS["mlp_k4_w8_hits"] += 1
                if ctx.req_dx:
                    dx_out = _te_cast_if_needed(dx_total, ctx.x_dtype).view(ctx.orig_shape)
                if ctx.has_delta and ctx.req_ddelta:
                    ddelta_out = (
                        dx_out
                        if (dx_out is not None and ctx.delta_dtype == ctx.x_dtype)
                        else _te_cast_if_needed(dx_total, ctx.delta_dtype).view(ctx.orig_shape)
                    )
                if ctx.req_ln_w:
                    d_ln_w = rmsnorm_dw_inplace_or_return(
                        dw_part,
                        ctx.ln_weight_param,
                        out_dtype=ctx.ln_w_dtype,
                    )
                del dx_total, dw_part, dx_norm
            elif ctx.add_residual_out and (ctx.req_dx or (ctx.has_delta and ctx.req_ddelta)):
                if ctx.req_dx:
                    dx_out = _te_cast_if_needed(dy_2d, ctx.x_dtype).view(ctx.orig_shape)
                if ctx.has_delta and ctx.req_ddelta:
                    ddelta_out = (
                        dx_out
                        if (dx_out is not None and ctx.delta_dtype == ctx.x_dtype)
                        else _te_cast_if_needed(dy_2d, ctx.delta_dtype).view(ctx.orig_shape)
                    )

            _COMPRESSED_MLP_STATS["bwd_hits"] += 1

            if ctx.reduce_and_update_bwd_fp8_tensors and not _te_is_graph_capturing():
                _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)

            return (dx_out, ddelta_out, d_ln_w, dw1_ret, dw2_ret, None)


def compressed_fp8_mlp_apply(
    mod: Any,
    x: torch.Tensor,
    delta: torch.Tensor | None = None,
    *,
    add_residual_out: bool = False,
) -> torch.Tensor:
    """Execute FP8-compressed FusedAddRMSNormSiLUMLP inside TE forward preparation."""
    if not (USE_TE and _COMPRESSED_MLP_HELPERS_OK and TRITON_AVAILABLE):
        raise RuntimeError(
            "compressed_fp8_mlp_apply requires TE 2.10+ and Triton: "
            f"TE={_COMPRESSED_MLP_IMPORT_ERROR}, Triton={TRITON_IMPORT_ERROR}"
        )
    if _te_FP8GlobalStateManager.fp8_graph_capturing():
        skip_fp8_weight_update = _te_FP8GlobalStateManager.get_skip_fp8_weight_update_tensor()
    else:
        skip_fp8_weight_update = None

    is_first_microbatch = get_te_first_microbatch() if mod.training else None
    if skip_fp8_weight_update is not None:
        is_first_microbatch = False

    is_grad_enabled = torch.is_grad_enabled()

    with mod.prepare_forward(x, num_gemms=2, allow_non_contiguous=False) as x_in:
        quantizers = mod._get_quantizers(False, is_grad_enabled)
        fc1_in_q = quantizers[0]
        fc1_w_q = quantizers[1]
        fc1_go_q = quantizers[5]
        fc2_in_q = quantizers[6]
        fc2_w_q = quantizers[7]
        fc2_go_q = quantizers[11]

        if any(_te_is_custom(q) for q in (fc1_in_q, fc1_w_q, fc2_in_q, fc2_w_q) if q is not None):
            raise RuntimeError("Custom TE quantizers are not supported by compressed FP8 MLP")
        if fc1_in_q is None or fc2_in_q is None or not (hasattr(fc1_in_q, "scale") and hasattr(fc1_in_q, "amax")):
            raise RuntimeError("Compressed FP8 MLP requires DelayedScaling Float8Quantizer scale/amax tensors")
        if not (hasattr(fc2_in_q, "scale") and hasattr(fc2_in_q, "amax")):
            raise RuntimeError("Compressed FP8 MLP requires FC2 Float8Quantizer scale/amax tensors")
        if is_grad_enabled and (
            fc1_go_q is None or fc2_go_q is None or not (hasattr(fc1_go_q, "scale") and hasattr(fc1_go_q, "amax"))
        ):
            raise RuntimeError("Compressed FP8 MLP requires backward Float8Quantizer scale/amax tensors")

        ln_weight = mod.norm_weight_parameter()
        fc1_weight = mod.fc1_weight_parameter()
        fc2_weight = mod.fc2_weight_parameter()
        recipe = _te_FP8GlobalStateManager.get_fp8_recipe()

        non_tensor_args = (
            mod,
            float(mod.eps),
            bool(add_residual_out),
            is_first_microbatch,
            skip_fp8_weight_update,
            is_grad_enabled,
            mod.activation_dtype,
            fc1_in_q,
            fc1_w_q,
            fc1_go_q,
            fc2_in_q,
            fc2_w_q,
            fc2_go_q,
            recipe,
        )
        if is_grad_enabled:
            return _CompressedAddRMSNormSiLUMLPFunc.apply(
                x_in,
                delta,
                ln_weight,
                fc1_weight,
                fc2_weight,
                non_tensor_args,
            )
        return _CompressedAddRMSNormSiLUMLPFunc.forward(
            None,
            x_in,
            delta,
            ln_weight,
            fc1_weight,
            fc2_weight,
            non_tensor_args,
        )


# Backward-compatible re-exports for fused norm/FP8 helpers moved to norm_fp8.py.
from .norm_fp8 import (  # noqa: E402,F401
    gdn2_frontend_rmsnorm_bwd,
    gdn2_frontend_rmsnorm_fp8_fwd,
    gdn2_rmsnorm_bf16_fp8_nograd_fwd,
)
