"""FP8-compressed FusedAddRMSNormSiLUMLP and shared decoupled in-place wgrad accumulation.

Wave 18 Priority 1:
  1. Replaces TE LayerNormMLP's 332.6 MiB/call BF16-heavy activation storage with
     142.6 MiB/call (-190.0 MiB/call across 65 instances = -12.06 GiB on 32L Loop-2)
     by compressing fc1_out to block-128 E4M3 ([M, H] + [H//128, M] scales),
     recomputing SiLU & dSiLU in backward, and keeping only rowwise ln_out_e4m3
     (transposing lazily in backward).
  2. Fuses residual addition (x + attn_delta) into forward RMSNorm + FP8 quant
     and adds downstream dy into dx_total inside backward RMSNorm.
  3. Decouples GEMM weight-gradient accumulation from TE's is_first_microbatch
     flag by accumulating directly into param.grad via checking `param.grad is None`
     (immune to Loop-2 pass-order reversal and eliminating AccumulateGrad add_).
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from .runtime import USE_TE, get_te_first_microbatch, is_fp8_runtime_enabled

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
    TRITON_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - CPU-only hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False
    TRITON_IMPORT_ERROR = repr(_exc)

_COMPRESSED_MLP_HELPERS_OK: bool = False
_COMPRESSED_MLP_IMPORT_ERROR: str | None = None
_te_tex: Any = None
_te_general_gemm: Any = None
_te_FP8GlobalStateManager: Any = None
_te_Float8TensorStorage: Any = None
_te_QuantizedTensor: Any = None
_te_QuantizedTensorStorage: Any = None
_te_prepare_for_saving: Any = None
_te_restore_from_saved: Any = None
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
        from transformer_engine.pytorch.distributed import (
            in_fp8_activation_recompute_phase as _te_in_recompute_phase,
        )
        from transformer_engine.pytorch.cpu_offload import (
            is_cpu_offload_enabled as _te_is_cpu_offload_enabled,
        )
        from transformer_engine.pytorch.graph import (
            is_graph_capturing as _te_is_graph_capturing,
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
        try:
            from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
                Float8TensorStorage as _te_Float8TensorStorage,
            )
        except ImportError:
            from transformer_engine.pytorch.tensor.float8_tensor import (
                Float8TensorStorage as _te_Float8TensorStorage,
            )
        from transformer_engine.pytorch.tensor.utils import is_custom as _te_is_custom
        from transformer_engine.pytorch.utils import (
            cast_if_needed as _te_cast_if_needed,
            clear_tensor_data as _te_clear_tensor_data,
            requires_grad as _te_requires_grad,
        )

        _COMPRESSED_MLP_HELPERS_OK = True
    except Exception as _exc:
        _COMPRESSED_MLP_HELPERS_OK = False
        _COMPRESSED_MLP_IMPORT_ERROR = repr(_exc)


_COMPRESSED_MLP_STATS: dict[str, Any] = {
    "fwd_hits": 0,
    "fwd_fused_add_hits": 0,
    "bwd_hits": 0,
    "wgrad_inplace_hits": 0,
    "wgrad_fallback_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_compressed_mlp_stats(reset: bool = False) -> dict[str, Any]:
    """Return hit/fallback counters for compressed FP8 MLP & in-place wgrad accumulators."""
    stats = dict(_COMPRESSED_MLP_STATS)
    if reset:
        for k in list(_COMPRESSED_MLP_STATS):
            _COMPRESSED_MLP_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def record_compressed_mlp_fallback(reason: str) -> None:
    """Record a fallback from compressed FP8 MLP."""
    _COMPRESSED_MLP_STATS["fallback_hits"] += 1
    _COMPRESSED_MLP_STATS["last_fallback_reason"] = str(reason)


def record_wgrad_inplace_hit(n: int = 1) -> None:
    """Record in-place param.grad accumulation hits outside te_gemm_wgrad_inplace_or_return."""
    _COMPRESSED_MLP_STATS["wgrad_inplace_hits"] += int(n)


_WAVE19_DEFRAG_STATS: dict[str, int] = {
    "bf16_mm_wgrad_inplace_hits": 0,
    "bf16_bias_wgrad_inplace_hits": 0,
    "rmsnorm_dw_inplace_hits": 0,
    "gdn2_nograd_rmsnorm_fp8_hits": 0,
    "fgbw_bwd_concat_hits": 0,
    "fgbw_bwd_zerocopy_hits": 0,
    "lowrank_up_fused_hits": 0,
}


def get_wave19_defrag_stats(reset: bool = False) -> dict[str, int]:
    """Return Wave 19 defragmentation hit counters."""
    stats = dict(_WAVE19_DEFRAG_STATS)
    if reset:
        for k in list(_WAVE19_DEFRAG_STATS):
            _WAVE19_DEFRAG_STATS[k] = 0
    return stats


def record_wave19_hit(key: str, n: int = 1) -> None:
    """Increment a Wave 19 defragmentation counter (fail-closed on unknown key)."""
    if key not in _WAVE19_DEFRAG_STATS:
        raise KeyError(f"Unknown Wave 19 counter: {key!r}")
    _WAVE19_DEFRAG_STATS[key] += int(n)


_WAVE20_BW_STATS: dict[str, int] = {
    "bias_wgrad_aten_fast_hits": 0,
    "mlp_k1_grouped_hits": 0,
    "mlp_k2_grouped_hits": 0,
    "mlp_k3_coalesced64_hits": 0,
    "mlp_k4_w8_hits": 0,
    "conv_pack_qk2_fwd_hits": 0,
    "conv_pack_qk2_bwd_hits": 0,
    "norm_gate_bwd_subtile_hits": 0,
    "gdn2_skip_ckpt_orig_colwise_hits": 0,
}


def get_wave20_bw_stats(reset: bool = False) -> dict[str, int]:
    """Return Wave 20 bandwidth & COPY_MEM optimization hit counters."""
    stats = dict(_WAVE20_BW_STATS)
    if reset:
        for k in list(_WAVE20_BW_STATS):
            _WAVE20_BW_STATS[k] = 0
    return stats


def record_wave20_hit(key: str, n: int = 1) -> None:
    """Increment a Wave 20 counter (fail-closed on unknown key)."""
    if key not in _WAVE20_BW_STATS:
        raise KeyError(f"Unknown Wave 20 counter: {key!r}")
    _WAVE20_BW_STATS[key] += int(n)


def _fp8_mlp_bw_v2_enabled() -> bool:
    val = os.environ.get("FP8_MLP_BW_V2", "1").strip()
    if val not in ("0", "1"):
        raise ValueError(f"Invalid FP8_MLP_BW_V2={val!r}; expected '0' or '1'")
    return val == "1"


_WAVE23_FP8_STATS: dict[str, Any] = {
    "gdn2_frontend_fused_norm_fwd_hits": 0,
    "gdn2_frontend_fused_norm_fwd_colwise_hits": 0,
    "gdn2_frontend_fused_norm_fwd_skip_col_hits": 0,
    "gdn2_frontend_fused_norm_fwd_fallback_hits": 0,
    "gdn2_frontend_fused_norm_bwd_hits": 0,
    "gdn2_frontend_fused_norm_bwd_dw_inplace_hits": 0,
    "te_linear_inplace_fwd_hits": 0,
    "te_linear_inplace_skip_col_hits": 0,
    "te_linear_inplace_bwd_hits": 0,
    "te_linear_inplace_wgrad_hits": 0,
    "te_linear_inplace_fallback_hits": 0,
    "mlp_k3_grouped_hits": 0,
    "gdn2_o_proj_fp8_e4m3_hits": 0,
    "gdn2_o_proj_fp8_e4m3_fallback_hits": 0,
    "gdn2_dqkv_fp8_e5m2_hits": 0,
    "gdn2_dqkv_fp8_e5m2_fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_wave23_fp8_stats(reset: bool = False) -> dict[str, Any]:
    """Return Wave 23 FP8 frontend norm, TEManagedLinear in-place wgrad, and K3 stats."""
    stats = dict(_WAVE23_FP8_STATS)
    if reset:
        for k in list(_WAVE23_FP8_STATS):
            _WAVE23_FP8_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def record_wave23_hit(key: str, n: int = 1) -> None:
    """Increment a Wave 23 integer counter (fail-closed on unknown/non-counter key)."""
    if key not in _WAVE23_FP8_STATS or key == "last_fallback_reason":
        raise KeyError(f"Unknown Wave 23 counter: {key!r}")
    _WAVE23_FP8_STATS[key] += int(n)


def record_wave23_fallback(key: str, reason: str) -> None:
    """Increment a Wave 23 fallback counter and store the reason string."""
    if key not in _WAVE23_FP8_STATS or key == "last_fallback_reason":
        raise KeyError(f"Unknown Wave 23 fallback counter: {key!r}")
    _WAVE23_FP8_STATS[key] += 1
    _WAVE23_FP8_STATS["last_fallback_reason"] = str(reason)


def _fp8_fused_gdn2_frontend_norm_enabled() -> bool:
    val = os.environ.get("FP8_FUSED_GDN2_FRONTEND_NORM", "1").strip()
    if val not in ("0", "1"):
        raise ValueError(
            f"Invalid FP8_FUSED_GDN2_FRONTEND_NORM={val!r}; expected '0' or '1'"
        )
    return val == "1"


def _fp8_te_linear_inplace_wgrad_enabled() -> bool:
    val = os.environ.get("FP8_TE_LINEAR_INPLACE_WGRAD", "1").strip()
    if val not in ("0", "1"):
        raise ValueError(
            f"Invalid FP8_TE_LINEAR_INPLACE_WGRAD={val!r}; expected '0' or '1'"
        )
    return val == "1"


def bf16_mm_wgrad_inplace_or_return(
    lhs_2d: torch.Tensor,
    rhs_2d: torch.Tensor,
    param: Any,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Compute ``lhs_2d @ rhs_2d`` directly into ``param.grad`` when safe, else return dW."""
    target_dtype = param.dtype if isinstance(param, nn.Parameter) else (out_dtype or lhs_2d.dtype)
    if (
        can_accum_wgrad_inplace(param, target_dtype)
        and lhs_2d.dtype == target_dtype
        and rhs_2d.dtype == target_dtype
        and lhs_2d.device == param.device
        and rhs_2d.device == param.device
        and tuple(param.shape) == (int(lhs_2d.shape[0]), int(rhs_2d.shape[1]))
    ):
        existing = param.grad
        if existing is None:
            out_buf = torch.empty_like(param)
            torch.mm(lhs_2d, rhs_2d, out=out_buf)
            param.grad = out_buf
            _WAVE19_DEFRAG_STATS["bf16_mm_wgrad_inplace_hits"] += 1
            return None
        if (
            existing.dtype == target_dtype
            and existing.device == param.device
            and existing.shape == param.shape
            and existing.is_contiguous()
        ):
            existing.addmm_(lhs_2d, rhs_2d, beta=1.0, alpha=1.0)
            _WAVE19_DEFRAG_STATS["bf16_mm_wgrad_inplace_hits"] += 1
            return None

    res = torch.mm(lhs_2d, rhs_2d)
    if out_dtype is not None and res.dtype != out_dtype:
        res = res.to(out_dtype)
    return res


def bf16_bias_wgrad_inplace_or_return(
    grad_2d: torch.Tensor,
    param: Any,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Reduce ``grad_2d`` along dim 0 directly into ``param.grad`` when safe, else return dbias."""
    target_dtype = param.dtype if isinstance(param, nn.Parameter) else (out_dtype or grad_2d.dtype)
    n_rows = int(grad_2d.shape[0])
    n_cols = int(grad_2d.shape[1])
    if (
        can_accum_wgrad_inplace(param, target_dtype)
        and grad_2d.device == param.device
        and tuple(param.shape) == (n_cols,)
    ):
        existing = param.grad
        can_use_existing = (
            existing is not None
            and existing.dtype == target_dtype
            and existing.device == param.device
            and existing.shape == param.shape
            and existing.is_contiguous()
        )
        if TRITON_AVAILABLE and grad_2d.is_contiguous() and n_rows <= 256:
            if existing is None:
                out_buf = torch.empty_like(param)
                _reduce_2d_cols_inplace_kernel[(triton.cdiv(n_cols, 32),)](
                    grad_2d,
                    out_buf,
                    n_rows,
                    n_cols=n_cols,
                    BLOCK_R=32,
                    BLOCK_C=32,
                    ACCUM=False,
                    num_warps=4,
                )
                param.grad = out_buf
                _WAVE19_DEFRAG_STATS["bf16_bias_wgrad_inplace_hits"] += 1
                return None
            if can_use_existing:
                _reduce_2d_cols_inplace_kernel[(triton.cdiv(n_cols, 32),)](
                    grad_2d,
                    existing,
                    n_rows,
                    n_cols=n_cols,
                    BLOCK_R=32,
                    BLOCK_C=32,
                    ACCUM=True,
                    num_warps=4,
                )
                _WAVE19_DEFRAG_STATS["bf16_bias_wgrad_inplace_hits"] += 1
                return None
        else:
            if existing is None:
                out_buf = grad_2d.sum(dim=0, dtype=torch.float32).to(target_dtype)
                param.grad = out_buf
                _WAVE19_DEFRAG_STATS["bf16_bias_wgrad_inplace_hits"] += 1
                _WAVE20_BW_STATS["bias_wgrad_aten_fast_hits"] += 1
                return None
            if can_use_existing:
                existing.add_(grad_2d.sum(dim=0, dtype=torch.float32).to(target_dtype))
                _WAVE19_DEFRAG_STATS["bf16_bias_wgrad_inplace_hits"] += 1
                _WAVE20_BW_STATS["bias_wgrad_aten_fast_hits"] += 1
                return None

    res = grad_2d.sum(dim=0, dtype=torch.float32)
    dst_dtype = out_dtype if out_dtype is not None else target_dtype
    return res.to(dst_dtype) if res.dtype != dst_dtype else res


def rmsnorm_dw_inplace_or_return(
    dw_part: torch.Tensor,
    param: Any,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Reduce K4 RMSNorm partial ``dw_part`` [n_prog, C] directly into ``param.grad`` when safe."""
    target_dtype = param.dtype if isinstance(param, nn.Parameter) else (out_dtype or dw_part.dtype)
    n_rows = int(dw_part.shape[0])
    n_cols = int(dw_part.shape[1])
    if (
        TRITON_AVAILABLE
        and dw_part.is_contiguous()
        and can_accum_wgrad_inplace(param, target_dtype)
        and dw_part.device == param.device
        and tuple(param.shape) == (n_cols,)
    ):
        existing = param.grad
        if existing is None:
            out_buf = torch.empty_like(param)
            _reduce_2d_cols_inplace_kernel[(triton.cdiv(n_cols, 32),)](
                dw_part,
                out_buf,
                n_rows,
                n_cols=n_cols,
                BLOCK_R=32,
                BLOCK_C=32,
                ACCUM=False,
                num_warps=4,
            )
            param.grad = out_buf
            _WAVE19_DEFRAG_STATS["rmsnorm_dw_inplace_hits"] += 1
            return None
        if (
            existing.dtype == target_dtype
            and existing.device == param.device
            and existing.shape == param.shape
            and existing.is_contiguous()
        ):
            _reduce_2d_cols_inplace_kernel[(triton.cdiv(n_cols, 32),)](
                dw_part,
                existing,
                n_rows,
                n_cols=n_cols,
                BLOCK_R=32,
                BLOCK_C=32,
                ACCUM=True,
                num_warps=4,
            )
            _WAVE19_DEFRAG_STATS["rmsnorm_dw_inplace_hits"] += 1
            return None

    res = dw_part.sum(dim=0)
    dst_dtype = out_dtype if out_dtype is not None else target_dtype
    return res.to(dst_dtype) if res.dtype != dst_dtype else res


def can_accum_wgrad_inplace(param: Any, expected_dtype: torch.dtype) -> bool:
    """Return True iff TE wgrad GEMM may accumulate directly into ``param.grad``."""
    if os.environ.get("FP8_WGRAD_ACCUM_INPLACE", "1").strip().lower() != "1":
        return False
    if not isinstance(param, nn.Parameter):
        return False
    if not (param.is_leaf and param.requires_grad and param.is_cuda):
        return False
    if param.dtype != expected_dtype or not param.is_contiguous():
        return False
    if getattr(param, "_backward_hooks", None) or getattr(param, "_post_accumulate_grad_hooks", None):
        return False
    return True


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

    @triton.jit
    def _compressed_mlp_add_rmsnorm_bwd_kernel(
        dx_sum_ptr,
        dy_norm_ptr,
        x_sum_ptr,
        w_ptr,
        rstd_ptr,
        dx_total_ptr,
        dw_partial_ptr,
        n_rows,
        n_cols: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_DX_SUM: tl.constexpr,
    ):
        """Fused RMSNorm backward + optional downstream residual gradient addition."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < n_rows:
                base = row * n_cols
                dy = tl.load(dy_norm_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(x_sum_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row).to(tl.float32)

                gnorm = dy * w
                dot = tl.sum(gnorm * x, axis=0)
                rstd3 = rstd * rstd * rstd
                dx = rstd * gnorm - x * rstd3 * dot / n_cols
                if HAS_DX_SUM:
                    dx = dx + tl.load(dx_sum_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(dx_total_ptr + base + offs, dx.to(dx_total_ptr.dtype.element_ty), mask=mask)
                dw_acc += dy * x * rstd

        tl.store(dw_partial_ptr + pid * n_cols + offs, dw_acc, mask=mask)

    @triton.jit
    def _reduce_2d_cols_inplace_kernel(
        src_ptr,
        out_ptr,
        n_rows,
        n_cols: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ACCUM: tl.constexpr,
    ):
        """Reduce [n_rows, n_cols] along dim 0 into [n_cols] with optional in-place accumulation."""
        pid_c = tl.program_id(0).to(tl.int64)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = cols < n_cols
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for r_start in range(0, n_rows, BLOCK_R):
            rows = r_start + tl.arange(0, BLOCK_R)
            r_mask = rows < n_rows
            mask = r_mask[:, None] & c_mask[None, :]
            vals = tl.load(
                src_ptr + rows[:, None] * n_cols + cols[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(vals, axis=0)

        if ACCUM:
            prev = tl.load(out_ptr + cols, mask=c_mask, other=0.0).to(tl.float32)
            acc = acc + prev
        tl.store(out_ptr + cols, acc.to(out_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _gdn2_rmsnorm_bf16_fp8_nograd_kernel(
        x_ptr,
        ln_w_ptr,
        scale_ptr,
        amax_i32_ptr,
        y_bf16_ptr,
        y_e4m3_ptr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-pass no_grad RMSNorm -> (BF16, rowwise E4M3) with delayed-scaling amax update."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        base = row * n_cols

        xf = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / n_cols + eps)

        y_bf16 = (xf * rstd * w).to(y_bf16_ptr.dtype.element_ty)
        tl.store(y_bf16_ptr + base + offs, y_bf16, mask=mask)
        y_b = y_bf16.to(tl.float32)

        row_amax = tl.max(tl.where(mask, tl.abs(y_b), 0.0), axis=0)
        amax_i32 = row_amax.to(tl.int32, bitcast=True)
        if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
            tl.atomic_max(amax_i32_ptr, amax_i32)

        scale = tl.load(scale_ptr).to(tl.float32)
        yq = tl.clamp(y_b * scale, -448.0, 448.0).to(y_e4m3_ptr.dtype.element_ty)
        tl.store(y_e4m3_ptr + base + offs, yq, mask=mask)

    @triton.jit
    def _gdn2_frontend_rmsnorm_fp8_fwd_kernel(
        x_ptr,
        ln_w_ptr,
        scale_ptr,
        amax_i32_ptr,
        y_bf16_ptr,
        y_e4m3_ptr,
        rstd_ptr,
        n_rows,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SAVE_BF16: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
    ):
        """Grouped single-pass RMSNorm -> optional BF16 + optional rstd + Delayed-FP8 E4M3 rowwise."""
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
                xf = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / n_cols + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row, rstd)

                y_bf16 = (xf * rstd * w).to(y_bf16_ptr.dtype.element_ty)
                if SAVE_BF16:
                    tl.store(y_bf16_ptr + base + offs, y_bf16, mask=mask)
                y_b = y_bf16.to(tl.float32)

                row_amax = tl.max(tl.where(mask, tl.abs(y_b), 0.0), axis=0)
                cta_amax = tl.maximum(cta_amax, row_amax)

                yq_u32 = tl.inline_asm_elementwise(
                    asm="{ .reg .b16 tmp; cvt.rn.satfinite.e4m3x2.f32 tmp, $1, $1; cvt.u32.u16 $0, tmp; }",
                    constraints="=r,f",
                    args=[y_b * scale],
                    dtype=tl.int32,
                    is_pure=True,
                    pack=1,
                )
                tl.store(y_e4m3_ptr + base + offs, yq_u32.to(tl.uint8), mask=mask)

        amax_i32 = cta_amax.to(tl.int32, bitcast=True)
        if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
            tl.atomic_max(amax_i32_ptr, amax_i32)

    @triton.jit
    def _e4m3_transpose_2d_kernel(
        src_ptr,
        dst_ptr,
        M,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Coalesced 2D [BM, BN] 1-byte E4M3 transpose [M, N] -> [N, M]."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        m_mask = rows < M
        n_mask = cols < N
        mask = m_mask[:, None] & n_mask[None, :]
        tmask = n_mask[:, None] & m_mask[None, :]
        tile = tl.load(src_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0)
        tl.store(dst_ptr + cols[:, None] * M + rows[None, :], tl.trans(tile), mask=tmask)


def gdn2_frontend_rmsnorm_fp8_fwd(
    x2d: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    in_inp_q: Any,
    *,
    need_bf16: bool = True,
    need_rstd: bool = True,
    need_colwise: bool = False,
) -> tuple[torch.Tensor | None, Any, torch.Tensor | None]:
    """Single-pass GDN-2 frontend RMSNorm -> (y_bf16, TE Float8TensorStorage, rstd).

    Reads ``x2d`` once to compute ``rstd``, optional BF16 ``y_bf16``, delayed-scaling
    ``in_inp_q.amax`` update, and coalesced rowwise E4M3 ``y_e4m3``. When
    ``need_colwise=True``, produces the columnwise E4M3 transpose via the coalesced
    2D 1-byte Triton kernel ``_e4m3_transpose_2d_kernel`` (half the read traffic of
    BF16 ``cast_transpose`` and immune to TE 2.10's ``fp8_transpose`` GIL bug);
    when ``need_colwise=False``, performs zero transpose pass.
    """
    if not (USE_TE and _COMPRESSED_MLP_HELPERS_OK and TRITON_AVAILABLE):
        raise RuntimeError("gdn2_frontend_rmsnorm_fp8_fwd requires TE and Triton")
    x_c = x2d.contiguous()
    w_c = ln_w.contiguous()
    M, C = int(x_c.shape[0]), int(x_c.shape[1])
    block_c = max(128, 1 << (C - 1).bit_length())
    group_m = 8 if M >= 128 else 1
    norm_warps = 8 if block_c >= 2048 else 4

    y_bf16 = (
        torch.empty((M, C), device=x_c.device, dtype=x_c.dtype)
        if need_bf16
        else torch.empty((1,), device=x_c.device, dtype=x_c.dtype)
    )
    rstd = (
        torch.empty((M,), device=x_c.device, dtype=torch.float32)
        if need_rstd
        else torch.empty((1,), device=x_c.device, dtype=torch.float32)
    )
    y_e4m3 = torch.empty((M, C), device=x_c.device, dtype=torch.float8_e4m3fn)
    scale_inv = torch.reciprocal(in_inp_q.scale)

    _gdn2_frontend_rmsnorm_fp8_fwd_kernel[(triton.cdiv(M, group_m),)](
        x_c,
        w_c,
        in_inp_q.scale,
        in_inp_q.amax.view(torch.int32),
        y_bf16,
        y_e4m3.view(torch.uint8),
        rstd,
        M,
        n_cols=C,
        eps=float(eps),
        GROUP_M=group_m,
        BLOCK_C=block_c,
        SAVE_BF16=bool(need_bf16),
        SAVE_RSTD=bool(need_rstd),
        num_warps=norm_warps,
    )
    y_e4m3_col: torch.Tensor | None = None
    if need_colwise:
        y_e4m3_col = torch.empty((C, M), device=x_c.device, dtype=torch.float8_e4m3fn)
        _e4m3_transpose_2d_kernel[(triton.cdiv(M, 64), triton.cdiv(C, 64))](
            y_e4m3.view(torch.uint8),
            y_e4m3_col.view(torch.uint8),
            M,
            N=C,
            BM=64,
            BN=64,
            num_warps=4,
            num_stages=1,
        )
        _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_fwd_colwise_hits"] += 1
    y_fp8 = _wrap_fp8_storage(y_e4m3, y_e4m3_col, in_inp_q, scale_inv, in_inp_q.dtype)
    _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_fwd_hits"] += 1
    return (y_bf16 if need_bf16 else None), y_fp8, (rstd if need_rstd else None)


def gdn2_frontend_rmsnorm_bwd(
    dx_norm_2d: torch.Tensor,
    inp_2d: torch.Tensor,
    ln_w_cast: torch.Tensor,
    rstd: torch.Tensor,
    *,
    ln_weight_param: Any,
    ln_w_dtype: torch.dtype | None,
    requires_dgrad: bool,
    requires_ln_wgrad: bool,
    dx_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Spill-free Triton RMSNorm backward with in-place ``ln_weight.grad`` accumulation.

    ``dx_residual`` (same ``[M, C]`` shape) is the block residual-stream gradient delivered by
    the residual pass-through (speed.model.residual_passthrough); it is added inside the kernel
    (``HAS_DX_SUM``) so the autograd fan-out ``CUDAFunctor_add`` pass disappears.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("gdn2_frontend_rmsnorm_bwd requires Triton")
    dy_c = dx_norm_2d.contiguous()
    x_c = inp_2d.contiguous()
    has_res = dx_residual is not None
    if has_res:
        if not requires_dgrad:
            raise RuntimeError("gdn2_frontend_rmsnorm_bwd: dx_residual given but requires_dgrad=False")
        if tuple(dx_residual.shape) != tuple(x_c.shape):
            raise RuntimeError(
                f"gdn2_frontend_rmsnorm_bwd: dx_residual shape {tuple(dx_residual.shape)} != {tuple(x_c.shape)}"
            )
        res_c = dx_residual.contiguous()
    else:
        res_c = dy_c
    w_c = ln_w_cast.contiguous()
    rstd_c = rstd.contiguous()
    M, C = int(x_c.shape[0]), int(x_c.shape[1])
    group_m = 32
    n_prog = triton.cdiv(M, group_m)
    block_c = max(128, 1 << (C - 1).bit_length())
    norm_warps = 8 if block_c >= 2048 else 4

    dx_2d = torch.empty((M, C), device=x_c.device, dtype=x_c.dtype)
    dw_part = torch.empty((n_prog, C), device=x_c.device, dtype=torch.float32)
    _compressed_mlp_add_rmsnorm_bwd_kernel[(n_prog,)](
        res_c,
        dy_c,
        x_c,
        w_c,
        rstd_c,
        dx_2d,
        dw_part,
        M,
        n_cols=C,
        GROUP_M=group_m,
        BLOCK_C=block_c,
        HAS_DX_SUM=has_res,
        num_warps=norm_warps,
    )
    _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_bwd_hits"] += 1
    if has_res:
        _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_bwd_residual_hits"] = (
            int(_WAVE23_FP8_STATS.get("gdn2_frontend_fused_norm_bwd_residual_hits", 0)) + 1
        )
    d_ln_w = None
    if requires_ln_wgrad and ln_w_dtype is not None:
        d_ln_w = rmsnorm_dw_inplace_or_return(
            dw_part,
            ln_weight_param,
            out_dtype=ln_w_dtype,
        )
        if d_ln_w is None:
            _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_bwd_dw_inplace_hits"] += 1
    return (dx_2d if requires_dgrad else None), d_ln_w


def gdn2_rmsnorm_bf16_fp8_nograd_fwd(
    x2d: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    in_inp_q: Any,
) -> tuple[torch.Tensor, Any]:
    """Single-pass no_grad RMSNorm returning (y_bf16, rowwise TE Float8TensorStorage)."""
    if not (USE_TE and _COMPRESSED_MLP_HELPERS_OK and TRITON_AVAILABLE):
        raise RuntimeError("gdn2_rmsnorm_bf16_fp8_nograd_fwd requires TE and Triton")
    x_c = x2d.contiguous()
    w_c = ln_w.contiguous()
    M, C = int(x_c.shape[0]), int(x_c.shape[1])
    block_c = max(128, 1 << (C - 1).bit_length())
    norm_warps = 4 if block_c <= 2048 else 8

    y_bf16 = torch.empty((M, C), device=x_c.device, dtype=x_c.dtype)
    y_e4m3 = torch.empty((M, C), device=x_c.device, dtype=torch.float8_e4m3fn)
    scale_inv = torch.reciprocal(in_inp_q.scale)

    _gdn2_rmsnorm_bf16_fp8_nograd_kernel[(M,)](
        x_c,
        w_c,
        in_inp_q.scale,
        in_inp_q.amax.view(torch.int32),
        y_bf16,
        y_e4m3,
        n_cols=C,
        eps=float(eps),
        BLOCK_C=block_c,
        num_warps=norm_warps,
    )
    y_fp8 = _wrap_fp8_storage(y_e4m3, None, in_inp_q, scale_inv, in_inp_q.dtype)
    _WAVE19_DEFRAG_STATS["gdn2_nograd_rmsnorm_fp8_hits"] += 1
    return y_bf16, y_fp8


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


def _wrap_fp8_storage(
    row_fp8: torch.Tensor | None,
    col_fp8: torch.Tensor | None,
    quantizer: Any,
    scale_inv: torch.Tensor,
    fp8_dtype: Any,
) -> Any:
    return _te_Float8TensorStorage(
        data=row_fp8.view(torch.uint8) if row_fp8 is not None else None,
        fp8_scale_inv=scale_inv,
        fp8_dtype=fp8_dtype,
        data_transpose=col_fp8.view(torch.uint8) if col_fp8 is not None else None,
        quantizer=quantizer,
    )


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

            ln_scale_inv = torch.reciprocal(fc1_in_q.scale)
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
            ln_out_fp8 = _wrap_fp8_storage(ln_out_row, None, fc1_in_q, ln_scale_inv, fc1_in_q.dtype)

            fc1_out, *_ = _te_general_gemm(
                fc1_w_fp8,
                ln_out_fp8,
                out_dtype=activation_dtype,
                use_split_accumulator=fprop_split_acc,
            )

            need_fc1_comp = bool(is_grad_enabled and (needs_dgrad_input or fc1_weight.requires_grad or fc2_weight.requires_grad))
            if need_fc1_comp:
                fc1_out_fp8 = torch.empty((M, H_mlp), device=x.device, dtype=torch.float8_e4m3fn)
                fc1_scale = torch.empty((N_BLK, M), device=x.device, dtype=torch.float32)
            else:
                fc1_out_fp8 = torch.empty((1,), device=x.device, dtype=torch.float8_e4m3fn)
                fc1_scale = torch.empty((1,), device=x.device, dtype=torch.float32)
            act_fp8_row = torch.empty((M, H_mlp), device=x.device, dtype=torch.float8_e4m3fn)
            fc2_in_scale_inv = torch.reciprocal(fc2_in_q.scale)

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

            # 1) FC2 dgrad -> dact
            need_dact = bool(ctx.needs_dgrad_input or ctx.req_fc1_w or ctx.req_fc2_w)
            dact = None
            if need_dact:
                dy_fp8.update_usage(rowwise_usage=True)
                fc2_w_fp8.update_usage(columnwise_usage=True)
                dact, *_ = _te_general_gemm(
                    fc2_w_fp8,
                    dy_fp8,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )

            # 2) K3: dequant fc1_e4m3 + recompute SiLU & dSiLU -> act_col + dfc1 row/col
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
            fc2_in_scale_inv = torch.reciprocal(fc2_in_scale)
            fc1_go_scale_inv = torch.reciprocal(fc1_go_scale)

            v2_on = _fp8_mlp_bw_v2_enabled()
            if need_dact and (ctx.req_fc2_w or need_dfc1_row or need_dfc1_col):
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
            if dact is not None:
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
                ln_wrap = _te_Float8TensorStorage(
                    data=ln_data,
                    fp8_scale_inv=ln_scale_inv,
                    fp8_dtype=ctx.fc1_in_q.dtype,
                    data_transpose=None,
                    quantizer=ctx.fc1_in_q,
                )
                ln_wrap.update_usage(columnwise_usage=True)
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
