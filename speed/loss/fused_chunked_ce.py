"""Zero-atomic, in-place Chunked Fused Linear Cross Entropy (cuBLAS + Triton).

Architecture:
  - Chunks only along the token dimension ``N`` (default ``chunk_size=1024``),
    so the transient ``[chunk_size, V]`` logits scratchpad is only 128 MiB at
    ``V=65536, BF16`` (smaller than CutCE's 464 MiB ``de_fp32 + dc_fp32 + BlockMax``).
  - Uses cuBLAS BF16/FP16/FP32 GEMMs (``torch.mm`` / ``torch.addmm``) for all
    projections and weight gradients — zero ``tl.atomic_add``, zero spin-locks,
    zero register spills, 100% occupancy on Ada (L4), Hopper (H100/H200/H20),
    and Blackwell GeForce (RTX 5090 ``sm_120``).
  - For ``reduction in ("mean", "sum")`` with grad enabled, computes ``d_hidden``
    and accumulates ``d_weight`` chunk-by-chunk during forward while the
    ``[chunk, V]`` logits buffer is live, freeing the scratchpad immediately:
    only **3 GEMMs total** (no logits recomputation).
  - For ``reduction == "none"``, saves per-row FP32 ``lse`` (tiny ``[N]`` vector)
    and runs a 1-pass in-place backward softmax kernel using arbitrary ``grad_out``.
  - Completely host-sync-free (no ``.item()`` / ``.cpu()``), safe inside CUDA Graphs.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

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

_TE_FP8_CE_OK: bool = False
_TE_FP8_CE_ERROR: str | None = None
_te_tex: Any = None
_te_general_gemm: Any = None
_te_Float8CurrentScalingQuantizer: Any = None
_te_Float8TensorStorage: Any = None
_te_clear_tensor_data: Any = None

try:
    import transformer_engine.pytorch as _te_pytorch_mod  # noqa: F401 - loads transformer_engine_torch
    import transformer_engine_torch as _te_tex
    from transformer_engine.pytorch.cpp_extensions import general_gemm as _te_general_gemm
    from transformer_engine.pytorch.tensor.float8_tensor import (
        Float8CurrentScalingQuantizer as _te_Float8CurrentScalingQuantizer,
    )
    try:
        from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
            Float8TensorStorage as _te_Float8TensorStorage,
        )
    except ImportError:
        from transformer_engine.pytorch.tensor.float8_tensor import (
            Float8TensorStorage as _te_Float8TensorStorage,
        )
    from transformer_engine.pytorch.utils import (
        clear_tensor_data as _te_clear_tensor_data,
    )

    _TE_FP8_CE_OK = True
except Exception as _exc:  # pragma: no cover - TE not installed
    try:
        import transformer_engine.pytorch as _te_pytorch_mod  # noqa: F401
        import transformer_engine_torch as _te_tex
        from transformer_engine.pytorch.cpp_extensions import general_gemm as _te_general_gemm
        from transformer_engine.pytorch.quantized_tensor import (
            Float8CurrentScalingQuantizer as _te_Float8CurrentScalingQuantizer,
        )
        from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
            Float8TensorStorage as _te_Float8TensorStorage,
        )
        from transformer_engine.pytorch.utils import (
            clear_tensor_data as _te_clear_tensor_data,
        )

        _TE_FP8_CE_OK = True
    except Exception as _exc2:
        _TE_FP8_CE_OK = False
        _TE_FP8_CE_ERROR = f"{_exc!r}; fallback={_exc2!r}"


_FUSED_CHUNKED_CE_STATS: dict[str, Any] = {
    "triton_fwd_hits": 0,
    "triton_fwd_bwd_hits": 0,
    "triton_bwd_lse_hits": 0,
    "main_mtp_fused_hits": 0,
    "main_mtp_shared_dw_hits": 0,
    "fp8_hybrid_hits": 0,
    "fp8_full_hits": 0,
    "fp8_fallback_hits": 0,
    "torch_fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_fused_chunked_ce_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_FUSED_CHUNKED_CE_STATS)
    if reset:
        for k in list(_FUSED_CHUNKED_CE_STATS):
            _FUSED_CHUNKED_CE_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


if TRITON_AVAILABLE:

    @triton.jit
    def _combine_scaled_dw_inplace_kernel(
        dw1_ptr,
        dw2_ptr,
        s1_ptr,
        s2_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        """In-place dw1 = s1 * dw1 + s2 * dw2 in FP32 with zero host sync."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        s1 = tl.load(s1_ptr).to(tl.float32)
        s2 = tl.load(s2_ptr).to(tl.float32)
        v1 = tl.load(dw1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(dw2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = v1 * s1 + v2 * s2
        tl.store(dw1_ptr + offs, out, mask=mask)

    @triton.jit
    def _fused_ce_inplace_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        lse_ptr,
        grad_scale_ptr,
        stride_m,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        STORE_LSE: tl.constexpr,
        USE_GRAD_SCALE: tl.constexpr,
    ):
        """Row-parallel online-softmax CE; optionally overwrites logits with g_scale * (p - 1_y)."""
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_m
        target = tl.load(targets_ptr + row).to(tl.int64)
        is_valid = (target != ignore_index) & (target >= 0) & (target < V)

        if not is_valid:
            tl.store(loss_ptr + row, 0.0)
            if STORE_LSE:
                tl.store(lse_ptr + row, 0.0)
            if COMPUTE_GRAD:
                if SINGLE_TILE:
                    v_offs = tl.arange(0, BLOCK_V)
                    v_mask = v_offs < V
                    tl.store(
                        row_ptr + v_offs,
                        tl.zeros([BLOCK_V], dtype=row_ptr.dtype.element_ty),
                        mask=v_mask,
                    )
                else:
                    zeros = tl.zeros([BLOCK_V], dtype=row_ptr.dtype.element_ty)
                    for v_start in range(0, V, BLOCK_V):
                        v_offs = v_start + tl.arange(0, BLOCK_V)
                        v_mask = v_offs < V
                        tl.store(row_ptr + v_offs, zeros, mask=v_mask)
            return

        target_logit = tl.load(row_ptr + target).to(tl.float32)
        g_scale = tl.load(grad_scale_ptr).to(tl.float32) if (COMPUTE_GRAD and USE_GRAD_SCALE) else 1.0

        if SINGLE_TILE:
            v_offs = tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            x = tl.load(row_ptr + v_offs, mask=v_mask, other=-float("inf")).to(tl.float32)
            m_i = tl.max(x, axis=0)
            exp_x = tl.exp(x - m_i)
            d_i = tl.sum(exp_x, axis=0)
            lse = m_i + tl.log(d_i)
            tl.store(loss_ptr + row, lse - target_logit)
            if STORE_LSE:
                tl.store(lse_ptr + row, lse)
            if COMPUTE_GRAD:
                p = exp_x / d_i
                grad = tl.where(v_offs == target, p - 1.0, p)
                if USE_GRAD_SCALE:
                    grad = grad * g_scale
                tl.store(row_ptr + v_offs, grad.to(row_ptr.dtype.element_ty), mask=v_mask)
            return

        # Pass 1: streaming online max + sum_exp in FP32
        m_i = -float("inf")
        d_i = 0.0
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            x = tl.load(row_ptr + v_offs, mask=v_mask, other=-float("inf")).to(tl.float32)
            block_m = tl.max(x, axis=0)
            new_m = tl.maximum(m_i, block_m)
            # Avoid -inf - (-inf) = NaN when leading blocks are -inf
            old_scale = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
            cur_sum = tl.where(
                new_m == -float("inf"), 0.0, tl.sum(tl.exp(x - new_m), axis=0)
            )
            d_i = d_i * old_scale + cur_sum
            m_i = new_m

        lse = m_i + tl.log(d_i)
        tl.store(loss_ptr + row, lse - target_logit)
        if STORE_LSE:
            tl.store(lse_ptr + row, lse)

        # Pass 2: in-place overwrite logits[row, :] <- g_scale * (softmax(x) - 1_y)
        if COMPUTE_GRAD:
            for v_start in range(0, V, BLOCK_V):
                v_offs = v_start + tl.arange(0, BLOCK_V)
                v_mask = v_offs < V
                x = tl.load(row_ptr + v_offs, mask=v_mask, other=-float("inf")).to(
                    tl.float32
                )
                p = tl.exp(x - lse)
                grad = tl.where(v_offs == target, p - 1.0, p)
                if USE_GRAD_SCALE:
                    grad = grad * g_scale
                tl.store(
                    row_ptr + v_offs, grad.to(row_ptr.dtype.element_ty), mask=v_mask
                )

    @triton.jit
    def _fused_ce_bwd_from_lse_inplace_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        grad_out_ptr,
        stride_m,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        """1-pass in-place backward for reduction='none' using precomputed FP32 LSE."""
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_m
        target = tl.load(targets_ptr + row).to(tl.int64)
        g_out = tl.load(grad_out_ptr + row).to(tl.float32)
        is_valid = (target != ignore_index) & (target >= 0) & (target < V) & (g_out != 0.0)

        if not is_valid:
            zeros = tl.zeros([BLOCK_V], dtype=row_ptr.dtype.element_ty)
            for v_start in range(0, V, BLOCK_V):
                v_offs = v_start + tl.arange(0, BLOCK_V)
                v_mask = v_offs < V
                tl.store(row_ptr + v_offs, zeros, mask=v_mask)
            return

        lse = tl.load(lse_ptr + row).to(tl.float32)
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            x = tl.load(row_ptr + v_offs, mask=v_mask, other=-float("inf")).to(tl.float32)
            p = tl.exp(x - lse)
            grad = tl.where(v_offs == target, p - 1.0, p) * g_out
            tl.store(row_ptr + v_offs, grad.to(row_ptr.dtype.element_ty), mask=v_mask)

    @triton.jit
    def _fused_ce_lse_loss_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        lse_ptr,
        stride_m,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
    ):
        """Row-parallel streaming LSE + CE loss in FP32 without mutating logits."""
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_m
        target = tl.load(targets_ptr + row).to(tl.int64)
        valid = (target != ignore_index) & (target >= 0) & (target < V)
        if not valid:
            tl.store(loss_ptr + row, 0.0)
            tl.store(lse_ptr + row, 0.0)
            return

        tgt_logit = tl.load(row_ptr + target).to(tl.float32)
        if SINGLE_TILE:
            vo = tl.arange(0, BLOCK_V)
            vm = vo < V
            x = tl.load(row_ptr + vo, mask=vm, other=-float("inf")).to(tl.float32)
            m_i = tl.max(x, axis=0)
            d_i = tl.sum(tl.exp(x - m_i), axis=0)
            lse = m_i + tl.log(d_i)
            tl.store(loss_ptr + row, lse - tgt_logit)
            tl.store(lse_ptr + row, lse)
            return

        m_i = -float("inf")
        d_i = 0.0
        for v_start in range(0, V, BLOCK_V):
            vo = v_start + tl.arange(0, BLOCK_V)
            vm = vo < V
            x = tl.load(row_ptr + vo, mask=vm, other=-float("inf")).to(tl.float32)
            bm = tl.max(x, axis=0)
            nm = tl.maximum(m_i, bm)
            os_v = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - nm))
            cs_v = tl.where(nm == -float("inf"), 0.0, tl.sum(tl.exp(x - nm), axis=0))
            d_i = d_i * os_v + cs_v
            m_i = nm
        lse = m_i + tl.log(d_i)
        tl.store(loss_ptr + row, lse - tgt_logit)
        tl.store(lse_ptr + row, lse)

    @triton.jit
    def _fused_ce_dlogits_e5m2_col_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        d_row_ptr,
        d_col_ptr,
        M_valid,
        M_pad,
        V,
        ignore_index,
        Q_SCALE: tl.constexpr,
        BM: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Fused CE gradient -> E5M2 row + col layouts using analytical Q_SCALE."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_v * BV + tl.arange(0, BV)
        m_valid_mask = rows < M_valid
        m_pad_mask = rows < M_pad
        v_mask = cols < V
        valid_mask = m_valid_mask[:, None] & v_mask[None, :]
        pad_mask = m_pad_mask[:, None] & v_mask[None, :]
        t_pad_mask = v_mask[:, None] & m_pad_mask[None, :]

        row_offs = rows[:, None] * V + cols[None, :]
        col_offs = cols[:, None] * M_pad + rows[None, :]

        t = tl.load(targets_ptr + rows, mask=m_valid_mask, other=ignore_index).to(tl.int64)
        valid = m_valid_mask & (t != ignore_index) & (t >= 0) & (t < V)
        lse = tl.load(lse_ptr + rows, mask=m_valid_mask, other=0.0).to(tl.float32)
        x = tl.load(logits_ptr + row_offs, mask=valid_mask, other=-float("inf")).to(tl.float32)

        p = tl.exp(x - lse[:, None])
        is_tgt = cols[None, :] == t[:, None]
        grad = tl.where(is_tgt, p - 1.0, p)
        grad = tl.where(valid[:, None], grad, 0.0) * Q_SCALE

        dq = tl.clamp(grad, -57344.0, 57344.0).to(d_row_ptr.dtype.element_ty)
        tl.store(d_row_ptr + row_offs, dq, mask=pad_mask)
        tl.store(d_col_ptr + col_offs, tl.trans(dq), mask=t_pad_mask)

    @triton.jit
    def _fused_ce_mask_quant_e4m3_kernel(
        h_ptr,
        valid_ptr,
        scale_ptr,
        h_row_ptr,
        h_col_ptr,
        M_valid,
        M_pad,
        D: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
        WRITE_ROW: tl.constexpr,
    ):
        """Mask ignored/padded hidden rows to 0 and quantize to E4M3 col (+ optional row)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_d * BD + tl.arange(0, BD)
        m_valid_mask = rows < M_valid
        m_pad_mask = rows < M_pad
        d_mask = cols < D
        valid_mask = m_valid_mask[:, None] & d_mask[None, :]
        pad_mask = m_pad_mask[:, None] & d_mask[None, :]
        t_pad_mask = d_mask[:, None] & m_pad_mask[None, :]

        row_offs = rows[:, None] * D + cols[None, :]
        col_offs = cols[:, None] * M_pad + rows[None, :]
        h = tl.load(h_ptr + row_offs, mask=valid_mask, other=0.0).to(tl.float32)
        v = tl.load(valid_ptr + rows, mask=m_valid_mask, other=0).to(tl.int32) != 0
        h = tl.where(v[:, None], h, 0.0)
        sc = tl.load(scale_ptr).to(tl.float32)
        hq = tl.clamp(h * sc, -448.0, 448.0).to(h_col_ptr.dtype.element_ty)
        if WRITE_ROW:
            tl.store(h_row_ptr + row_offs, hq, mask=pad_mask)
        tl.store(h_col_ptr + col_offs, tl.trans(hq), mask=t_pad_mask)


def resolve_fp8_ce_mode(
    raw: str | None = None,
    *,
    fp8_runtime_active: bool | None = None,
) -> str:
    """Normalize ``FUSED_CHUNKED_CE_FP8`` (``auto|0|hybrid|full`` -> ``0|hybrid|full``)."""
    val = (
        os.environ.get("FUSED_CHUNKED_CE_FP8", "auto")
        if raw is None
        else str(raw)
    ).strip().lower()
    if val in ("", "auto"):
        if fp8_runtime_active is None:
            try:
                from speed.fp8.runtime import is_fp8_runtime_enabled

                fp8_runtime_active = is_fp8_runtime_enabled()
            except Exception:
                fp8_runtime_active = False
        return "hybrid" if fp8_runtime_active else "0"
    if val in ("0", "off", "false", "no", "none"):
        return "0"
    if val in ("hybrid", "full"):
        return val
    raise RuntimeError(
        f"FUSED_CHUNKED_CE_FP8 must be auto|0|hybrid|full, got {raw!r}"
    )


def _check_fp8_ce_eligibility(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    reduction: str,
    *,
    fp8_mode: str,
) -> tuple[bool, str | None]:
    if fp8_mode not in ("hybrid", "full"):
        return False, "disabled"
    if not TRITON_AVAILABLE:
        return False, f"triton_unavailable:{TRITON_IMPORT_ERROR}"
    if not _TE_FP8_CE_OK:
        return False, f"te_fp8_ce_unavailable:{_TE_FP8_CE_ERROR}"
    if not hidden.is_cuda:
        return False, f"non_cuda_device:{hidden.device}"
    if torch.cuda.get_device_capability(hidden.device) < (8, 9):
        return False, f"cc_below_sm89:{torch.cuda.get_device_capability(hidden.device)}"
    if hidden.dtype != torch.bfloat16:
        return False, f"unsupported_hidden_dtype:{hidden.dtype}"
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False, f"unsupported_weight_dtype:{weight.dtype}"
    if reduction not in ("mean", "sum"):
        return False, f"unsupported_reduction:{reduction}"
    D = int(hidden.shape[-1])
    V = int(weight.shape[0])
    if D <= 0 or (D % 16) != 0 or V <= 0 or (V % 16) != 0:
        return False, f"unaligned_dims:D={D},V={V}"
    return True, None


def _get_fp8_ce_gemm_accum_flags() -> tuple[bool, bool]:
    """Return ``(dgrad_split_acc, wgrad_split_acc)`` aligned with TE FP8 config."""
    try:
        from speed.fp8.runtime import get_fp8_gemm_accum_config

        cfg = get_fp8_gemm_accum_config()
        return (not bool(cfg["dgrad_fast_accum"])), (not bool(cfg["wgrad_fast_accum"]))
    except Exception:
        return False, True


def _wrap_fp8_ce_storage(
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


def _prepare_fp8_ce_workspace(
    w_mat: torch.Tensor,
    *,
    max_n: int,
    chunk_size: int,
    fp8_fwd: bool,
    need_dh: bool,
    need_dw: bool,
    need_dh_pad: bool,
) -> dict[str, Any]:
    """Allocate shared TE FP8 weight/quantizers and chunked scratchpads for CE."""
    V, D = w_mat.shape
    chunk_cap = min(
        ((max(max_n, 1) + 15) // 16) * 16,
        max(16, ((int(chunk_size) + 15) // 16) * 16),
    )
    inline_bwd = bool(need_dh or need_dw)
    if fp8_fwd or need_dh:
        w_q = _te_Float8CurrentScalingQuantizer(
            _te_tex.DType.kFloat8E4M3,
            w_mat.device,
            rowwise=True,
            columnwise=bool(need_dh),
        )
        w_fp8 = w_q(w_mat)
        if not fp8_fwd:
            w_fp8.update_usage(rowwise_usage=False, columnwise_usage=bool(need_dh))
    else:
        w_fp8 = None
    h_q = (
        _te_Float8CurrentScalingQuantizer(
            _te_tex.DType.kFloat8E4M3,
            w_mat.device,
            rowwise=fp8_fwd,
            columnwise=bool(need_dw),
        )
        if (fp8_fwd or inline_bwd)
        else None
    )
    g_q = (
        _te_Float8CurrentScalingQuantizer(
            _te_tex.DType.kFloat8E5M2,
            w_mat.device,
            rowwise=True,
            columnwise=bool(need_dw),
        )
        if inline_bwd
        else None
    )
    dgrad_sacc, wgrad_sacc = _get_fp8_ce_gemm_accum_flags()
    return {
        "chunk_cap": chunk_cap,
        "w_fp8": w_fp8,
        "h_q": h_q,
        "g_q": g_q,
        "logits_buf": torch.empty((chunk_cap, V), device=w_mat.device, dtype=torch.bfloat16),
        "lse_buf": torch.empty((chunk_cap,), device=w_mat.device, dtype=torch.float32),
        "loss_chunk_buf": torch.empty((chunk_cap,), device=w_mat.device, dtype=torch.float32),
        "h_safe_buf": torch.empty((chunk_cap, D), device=w_mat.device, dtype=torch.bfloat16),
        "zero_scalar": torch.zeros((), device=w_mat.device, dtype=torch.bfloat16),
        "drow_buf": torch.empty((chunk_cap, V), device=w_mat.device, dtype=torch.float8_e5m2) if inline_bwd else None,
        "dcol_flat": torch.empty((V * chunk_cap,), device=w_mat.device, dtype=torch.float8_e5m2) if inline_bwd else None,
        "hrow_buf": torch.empty((chunk_cap, D), device=w_mat.device, dtype=torch.float8_e4m3fn) if fp8_fwd else None,
        "hcol_flat": torch.empty((D * chunk_cap,), device=w_mat.device, dtype=torch.float8_e4m3fn) if (fp8_fwd or inline_bwd) else None,
        "dh_pad_buf": torch.empty((chunk_cap, D), device=w_mat.device, dtype=torch.bfloat16) if (inline_bwd and need_dh and need_dh_pad) else None,
        "dgrad_sacc": dgrad_sacc,
        "wgrad_sacc": wgrad_sacc,
    }


def _release_fp8_ce_workspace(ws: dict[str, Any]) -> None:
    if ws.get("w_fp8") is not None:
        _te_clear_tensor_data(ws["w_fp8"])
    ws.clear()


def _fp8_run_head_inline(
    h_flat: torch.Tensor,
    t_flat: torch.Tensor,
    valid_all: torch.Tensor,
    w_fp8: Any,
    w_t: torch.Tensor,
    *,
    h_q: Any,
    g_q: Any,
    logits_buf: torch.Tensor,
    lse_buf: torch.Tensor,
    loss_chunk_buf: torch.Tensor,
    h_safe_buf: torch.Tensor | None,
    zero_scalar: torch.Tensor | None,
    drow_buf: torch.Tensor | None,
    dcol_flat: torch.Tensor | None,
    hrow_buf: torch.Tensor | None,
    hcol_flat: torch.Tensor | None,
    dh_pad_buf: torch.Tensor | None,
    ignore_index: int,
    chunk_cap: int,
    fp8_fwd: bool,
    need_dh: bool,
    need_dw: bool,
    dgrad_split_acc: bool,
    wgrad_split_acc: bool,
    head_scale: float | torch.Tensor = 1.0,
    d_weight_out: torch.Tensor | None = None,
    d_weight_accum_into_existing: bool = False,
    reduction: str = "mean",
):
    N, D = h_flat.shape
    V = w_t.shape[1]
    Q_E5M2_CONST = 16384.0
    inv_q_const = 1.0 / Q_E5M2_CONST
    inline_bwd = need_dh or need_dw
    block_v, lse_warps, single_tile = _select_block_v_and_warps(V)

    d_hidden = torch.empty((N, D), device=h_flat.device, dtype=torch.bfloat16) if need_dh else None
    if need_dw:
        d_weight = (
            d_weight_out
            if d_weight_out is not None
            else torch.empty((V, D), device=h_flat.device, dtype=torch.bfloat16)
        )
    else:
        d_weight = None
    tot_loss = torch.zeros((), device=h_flat.device, dtype=torch.float32)

    if isinstance(head_scale, torch.Tensor):
        d_sc_inv = (head_scale * inv_q_const).view(1).to(torch.float32)
    else:
        d_sc_inv = torch.full((1,), float(head_scale) * inv_q_const, device=h_flat.device, dtype=torch.float32)

    for start in range(0, N, chunk_cap):
        end = min(start + chunk_cap, N)
        m = end - start
        m_pad = ((m + 15) // 16) * 16
        h_c = h_flat[start:end]
        t_c = t_flat[start:end]
        v_c = valid_all[start:end]
        lse_c = lse_buf[:m]
        loss_c = loss_chunk_buf[:m]

        if h_safe_buf is not None and zero_scalar is not None:
            h_safe_c = h_safe_buf[:m]
            torch.where(v_c[:, None], h_c, zero_scalar, out=h_safe_c)
        else:
            h_safe_c = h_c

        if fp8_fwd or inline_bwd:
            assert h_q is not None and hcol_flat is not None
            h_amax = h_safe_c.abs().amax().clamp_min(1e-12).to(torch.float32)
            h_sc = (448.0 / h_amax).view(1)
            h_sc_inv = (h_amax / 448.0).view(1)
            hrow_c = hrow_buf[:m_pad] if (fp8_fwd and hrow_buf is not None) else None
            hcol_c = hcol_flat[: D * m_pad].view(D, m_pad)
            _fused_ce_mask_quant_e4m3_kernel[(triton.cdiv(m_pad, 32), triton.cdiv(D, 64))](
                h_safe_c,
                v_c,
                h_sc,
                hrow_c if hrow_c is not None else hcol_c,
                hcol_c,
                m,
                m_pad,
                D=D,
                BM=32,
                BD=64,
                WRITE_ROW=bool(hrow_c is not None),
                num_warps=4,
                num_stages=1,
            )
            h_fp8 = _wrap_fp8_ce_storage(
                hrow_c, hcol_c, h_q, h_sc_inv, _te_tex.DType.kFloat8E4M3
            )
        else:
            h_fp8 = None

        if fp8_fwd:
            logits_pad = logits_buf[:m_pad]
            w_fp8.update_usage(rowwise_usage=True)
            _te_general_gemm(
                w_fp8,
                h_fp8,
                layout="TN",
                out=logits_pad,
                out_dtype=torch.bfloat16,
                use_split_accumulator=False,
            )
            logits_c = logits_pad[:m]
        else:
            logits_c = logits_buf[:m]
            torch.mm(h_safe_c, w_t, out=logits_c)

        _fused_ce_lse_loss_kernel[(m,)](
            logits_c,
            t_c,
            loss_c,
            lse_c,
            logits_c.stride(0),
            V,
            int(ignore_index),
            BLOCK_V=block_v,
            SINGLE_TILE=single_tile,
            num_warps=lse_warps,
        )
        tot_loss.add_(loss_c.sum())

        if inline_bwd:
            assert drow_buf is not None and dcol_flat is not None and g_q is not None
            drow_c = drow_buf[:m_pad]
            dcol_c = dcol_flat[: V * m_pad].view(V, m_pad)
            _fused_ce_dlogits_e5m2_col_kernel[(triton.cdiv(m_pad, 64), triton.cdiv(V, 64))](
                logits_c,
                t_c,
                lse_c,
                drow_c,
                dcol_c,
                m,
                m_pad,
                V,
                int(ignore_index),
                Q_SCALE=Q_E5M2_CONST,
                BM=64,
                BV=64,
                num_warps=4,
                num_stages=1,
            )
            d_fp8 = _wrap_fp8_ce_storage(
                drow_c, dcol_c, g_q, d_sc_inv, _te_tex.DType.kFloat8E5M2
            )

            if d_hidden is not None:
                w_fp8.update_usage(columnwise_usage=True)
                if m == m_pad:
                    _te_general_gemm(
                        w_fp8,
                        d_fp8,
                        layout="NN",
                        grad=True,
                        out=d_hidden[start:end],
                        out_dtype=torch.bfloat16,
                        use_split_accumulator=dgrad_split_acc,
                    )
                else:
                    assert dh_pad_buf is not None
                    out_pad = dh_pad_buf[:m_pad]
                    _te_general_gemm(
                        w_fp8,
                        d_fp8,
                        layout="NN",
                        grad=True,
                        out=out_pad,
                        out_dtype=torch.bfloat16,
                        use_split_accumulator=dgrad_split_acc,
                    )
                    d_hidden[start:end].copy_(out_pad[:m])

            if d_weight is not None:
                acc = bool(d_weight_accum_into_existing or start > 0)
                _te_general_gemm(
                    h_fp8,
                    d_fp8,
                    layout="NT",
                    grad=True,
                    out=d_weight,
                    accumulate=acc,
                    alpha=1.0,
                    beta=(1.0 if acc else None),
                    out_dtype=torch.bfloat16,
                    use_split_accumulator=wgrad_split_acc,
                )

    if reduction == "mean":
        valid_count = valid_all.sum().clamp_min(1).to(torch.float32)
        inv_denom = torch.reciprocal(valid_count)
        loss_out = tot_loss * inv_denom
    else:
        inv_denom = torch.ones((), device=h_flat.device, dtype=torch.float32)
        loss_out = tot_loss
    return loss_out, d_hidden, d_weight, inv_denom, 1.0


def _select_block_v_and_warps(vocab_size: int) -> tuple[int, int, bool]:
    """Select power-of-2 tile width and warp count for 100% SM occupancy."""
    if vocab_size <= 4096:
        block_v = max(128, 1 << (vocab_size - 1).bit_length())
        num_warps = 4 if block_v <= 1024 else 8
        return block_v, num_warps, True
    return 4096, 8, False


def _ce_inplace_torch_fallback(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    *,
    compute_grad: bool,
    store_lse: bool,
    reason: str,
    grad_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact FP32 pure-PyTorch reference path for CPU or non-Triton hosts."""
    _FUSED_CHUNKED_CE_STATS["torch_fallback_hits"] += 1
    _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = reason

    M, V = logits.shape
    valid = (targets != ignore_index) & (targets >= 0) & (targets < V)
    safe_t = torch.where(valid, targets.to(torch.long), torch.zeros_like(targets, dtype=torch.long))
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    tgt_logit = lf.gather(1, safe_t.unsqueeze(1)).squeeze(1)
    row_loss = torch.where(valid, lse - tgt_logit, torch.zeros_like(lse))
    lse_out = torch.where(valid, lse, torch.zeros_like(lse)) if store_lse else None

    if compute_grad:
        p = torch.exp(lf - lse.unsqueeze(1))
        p.scatter_add_(
            1,
            safe_t.unsqueeze(1),
            torch.where(valid, -1.0, 0.0).to(p.dtype).unsqueeze(1),
        )
        grad = torch.where(valid.unsqueeze(1), p, torch.zeros_like(p))
        if grad_scale is not None:
            grad = grad * grad_scale.to(torch.float32)
        logits.copy_(grad.to(logits.dtype))

    return row_loss, lse_out


def _ce_bwd_lse_inplace_torch_fallback(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    ignore_index: int,
    *,
    reason: str,
) -> None:
    _FUSED_CHUNKED_CE_STATS["torch_fallback_hits"] += 1
    _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = reason

    _, V = logits.shape
    g_f = grad_out.float()
    valid = (targets != ignore_index) & (targets >= 0) & (targets < V) & (g_f != 0.0)
    safe_t = torch.where(valid, targets.to(torch.long), torch.zeros_like(targets, dtype=torch.long))
    lf = logits.float()
    p = torch.exp(lf - lse.float().unsqueeze(1))
    p.scatter_add_(
        1,
        safe_t.unsqueeze(1),
        torch.where(valid, -1.0, 0.0).to(p.dtype).unsqueeze(1),
    )
    grad = torch.where(valid.unsqueeze(1), p * g_f.unsqueeze(1), torch.zeros_like(p))
    logits.copy_(grad.to(logits.dtype))


def _run_ce_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_buf: torch.Tensor,
    lse_buf: torch.Tensor | None,
    ignore_index: int,
    *,
    compute_grad: bool,
    store_lse: bool,
    require_triton: bool,
    grad_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    M, V = logits.shape
    use_grad_scale = bool(compute_grad and grad_scale is not None)
    if logits.is_cuda and TRITON_AVAILABLE:
        block_v, num_warps, single_tile = _select_block_v_and_warps(V)
        lse_arg = lse_buf if (store_lse and lse_buf is not None) else loss_buf
        scale_arg = grad_scale if use_grad_scale else loss_buf
        _fused_ce_inplace_kernel[(M,)](
            logits,
            targets,
            loss_buf,
            lse_arg,
            scale_arg,
            logits.stride(0),
            V,
            int(ignore_index),
            BLOCK_V=block_v,
            SINGLE_TILE=single_tile,
            COMPUTE_GRAD=compute_grad,
            STORE_LSE=store_lse,
            USE_GRAD_SCALE=use_grad_scale,
            num_warps=num_warps,
        )
        if compute_grad:
            _FUSED_CHUNKED_CE_STATS["triton_fwd_bwd_hits"] += 1
        else:
            _FUSED_CHUNKED_CE_STATS["triton_fwd_hits"] += 1
        return loss_buf, (lse_buf if store_lse else None)

    reason = (
        f"triton_unavailable:{TRITON_IMPORT_ERROR}"
        if not TRITON_AVAILABLE
        else f"non_cuda_device:{logits.device}"
    )
    if require_triton:
        raise RuntimeError(
            f"FUSED_CHUNKED_CE_REQUIRE_TRITON=1 but Triton fast path cannot run ({reason})"
        )
    row_loss, lse_out = _ce_inplace_torch_fallback(
        logits,
        targets,
        ignore_index,
        compute_grad=compute_grad,
        store_lse=store_lse,
        reason=reason,
        grad_scale=grad_scale,
    )
    loss_buf.copy_(row_loss)
    if store_lse and lse_buf is not None and lse_out is not None:
        lse_buf.copy_(lse_out)
    return loss_buf, (lse_buf if store_lse else None)


def _run_ce_bwd_from_lse_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    ignore_index: int,
    *,
    require_triton: bool,
) -> None:
    M, V = logits.shape
    if logits.is_cuda and TRITON_AVAILABLE:
        block_v, num_warps, _ = _select_block_v_and_warps(V)
        _fused_ce_bwd_from_lse_inplace_kernel[(M,)](
            logits,
            targets,
            lse,
            grad_out,
            logits.stride(0),
            V,
            int(ignore_index),
            BLOCK_V=block_v,
            num_warps=num_warps,
        )
        _FUSED_CHUNKED_CE_STATS["triton_bwd_lse_hits"] += 1
        return

    reason = (
        f"triton_unavailable:{TRITON_IMPORT_ERROR}"
        if not TRITON_AVAILABLE
        else f"non_cuda_device:{logits.device}"
    )
    if require_triton:
        raise RuntimeError(
            f"FUSED_CHUNKED_CE_REQUIRE_TRITON=1 but Triton backward fast path cannot run ({reason})"
        )
    _ce_bwd_lse_inplace_torch_fallback(
        logits, targets, lse, grad_out, ignore_index, reason=reason
    )


def _accumulate_dw_chunk(
    d_weight: torch.Tensor,
    d_logits: torch.Tensor,
    h_chunk: torch.Tensor,
    *,
    is_first: bool,
    dw_alpha: float,
) -> None:
    """Accumulate dw_alpha * (d_logits^T @ h_chunk) into d_weight with zero atomics."""
    if is_first:
        if dw_alpha == 1.0:
            torch.mm(d_logits.t(), h_chunk, out=d_weight)
        elif d_weight.is_cuda:
            torch.addmm(d_weight, d_logits.t(), h_chunk, beta=0.0, alpha=dw_alpha, out=d_weight)
        else:
            torch.mm(d_logits.t(), h_chunk, out=d_weight)
            d_weight.mul_(dw_alpha)
    else:
        torch.addmm(d_weight, d_logits.t(), h_chunk, beta=1.0, alpha=dw_alpha, out=d_weight)


def _scale_fp16_striped(
    src: torch.Tensor,
    scale_fp32: torch.Tensor,
    out_dtype: torch.dtype,
    strip_rows: int = 8192,
) -> torch.Tensor:
    """Scale a large FP16 tensor by an FP32 scalar in small strips (avoids 640 MiB FP32 spike and FP16 subnormal underflow)."""
    out = torch.empty(src.shape, device=src.device, dtype=out_dtype)
    rows = src.size(0)
    for start in range(0, rows, strip_rows):
        end = min(start + strip_rows, rows)
        out[start:end].copy_(src[start:end].float() * scale_fp32)
    return out


def _scale_grad_inplace_or_cast(
    grad: torch.Tensor,
    scale_fp32: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Scale private saved grad tensor in-place when safe (eliminates 160 MiB temp alloc)."""
    if grad.dtype == torch.float16:
        return _scale_fp16_striped(grad, scale_fp32, out_dtype)
    if grad.dtype == out_dtype:
        grad.mul_(scale_fp32.to(grad.dtype))
        return grad
    return (grad * scale_fp32.to(grad.dtype)).to(out_dtype)


def _combine_scaled_dw_inplace(
    dw1: torch.Tensor,
    dw2: torch.Tensor,
    s1_fp32: torch.Tensor,
    s2_fp32: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Combine s1 * dw1 + s2 * dw2 in a single pass (eliminates 2 muls + 1 add_ + 320 MiB temp)."""
    s1_f = s1_fp32.to(device=dw1.device, dtype=torch.float32)
    s2_f = s2_fp32.to(device=dw1.device, dtype=torch.float32)
    if TRITON_AVAILABLE and dw1.is_cuda and dw1.dtype == out_dtype and dw1.is_contiguous() and dw2.is_contiguous():
        n_elem = dw1.numel()
        _combine_scaled_dw_inplace_kernel[(triton.cdiv(n_elem, 1024),)](
            dw1,
            dw2,
            s1_f,
            s2_f,
            n_elem,
            BLOCK_SIZE=1024,
            num_warps=4,
        )
        return dw1
    out = torch.empty(dw1.shape, device=dw1.device, dtype=out_dtype)
    rows = dw1.size(0)
    for start in range(0, rows, 8192):
        end = min(start + 8192, rows)
        out[start:end].copy_(dw1[start:end].float() * s1_f + dw2[start:end].float() * s2_f)
    return out


class _FusedChunkedLinearCEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        reduction: str,
        chunk_size: int,
        require_triton: bool,
        fp8_mode: str | None = None,
        require_fp8: bool = False,
    ) -> torch.Tensor:
        if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
            raise ValueError(
                f"Expected hidden[N,D], weight[V,D], targets[N]; got "
                f"{tuple(hidden.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
            )
        N, D = hidden.shape
        V, Dw = weight.shape
        if D != Dw or targets.numel() != N:
            raise ValueError(
                f"Shape mismatch: hidden={tuple(hidden.shape)}, "
                f"weight={tuple(weight.shape)}, targets={tuple(targets.shape)}"
            )
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction={reduction!r}")
        if N == 0 or V == 0:
            raise ValueError(f"Non-empty N and V required; got N={N}, V={V}")

        compute_dtype = hidden.dtype
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported hidden dtype={compute_dtype}")

        h_flat = hidden.contiguous()
        w_mat = (
            weight.contiguous()
            if weight.dtype == compute_dtype
            else weight.to(compute_dtype).contiguous()
        )
        t_flat = targets.contiguous()
        if t_flat.dtype not in (torch.int64, torch.int32):
            t_flat = t_flat.to(torch.int64)

        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_any_grad = need_dh or need_dw
        # For scalar reductions ("mean"/"sum"), compute gradients inline while the
        # [chunk_size, V] logits scratchpad is hot (3 GEMMs total, zero recompute).
        inline_bwd = need_any_grad and reduction in ("mean", "sum")

        eff_fp8_mode = resolve_fp8_ce_mode(fp8_mode)
        if eff_fp8_mode != "0":
            fp8_ok, fp8_reason = _check_fp8_ce_eligibility(
                h_flat, w_mat, reduction, fp8_mode=eff_fp8_mode
            )
            if fp8_ok:
                fp8_fwd = (eff_fp8_mode == "full")
                if inline_bwd or fp8_fwd:
                    ws = _prepare_fp8_ce_workspace(
                        w_mat,
                        max_n=N,
                        chunk_size=chunk_size,
                        fp8_fwd=fp8_fwd,
                        need_dh=bool(inline_bwd and need_dh),
                        need_dw=bool(inline_bwd and need_dw),
                        need_dh_pad=(N % 16 != 0 or N > int(chunk_size)),
                    )
                    chunk_cap = ws["chunk_cap"]
                    valid_all = (t_flat != ignore_index) & (t_flat >= 0) & (t_flat < V)
                    loss_out, d_hidden, d_weight, inv_denom, _ = _fp8_run_head_inline(
                        h_flat, t_flat, valid_all, ws["w_fp8"], w_mat.t(),
                        h_q=ws["h_q"], g_q=ws["g_q"],
                        logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                        h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                        drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                        hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                        ignore_index=ignore_index, chunk_cap=chunk_cap, fp8_fwd=fp8_fwd,
                        need_dh=(inline_bwd and need_dh), need_dw=(inline_bwd and need_dw),
                        dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                        reduction=reduction,
                    )
                    _release_fp8_ce_workspace(ws)
                    del ws

                    _FUSED_CHUNKED_CE_STATS["fp8_full_hits" if fp8_fwd else "fp8_hybrid_hits"] += 1
                    ctx.reduction = reduction
                    ctx.ignore_index = int(ignore_index)
                    ctx.chunk_size = chunk_cap
                    ctx.require_triton = bool(require_triton)
                    ctx.hidden_dtype = hidden.dtype
                    ctx.weight_dtype = weight.dtype
                    ctx.inline_bwd = inline_bwd
                    ctx.dw_unscale = 1.0
                    if inline_bwd:
                        ctx.save_for_backward(d_hidden, d_weight, inv_denom)
                    return loss_out
            else:
                if require_fp8:
                    raise RuntimeError(
                        f"FUSED_CHUNKED_CE_REQUIRE_FP8=1 but FP8 chunked CE cannot run ({fp8_reason})"
                    )
                _FUSED_CHUNKED_CE_STATS["fp8_fallback_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = str(fp8_reason)

        chunk_cap = min(N, max(1, int(chunk_size)))
        logits_buf = torch.empty((chunk_cap, V), device=h_flat.device, dtype=compute_dtype)
        loss_chunk_buf = torch.empty((chunk_cap,), device=h_flat.device, dtype=torch.float32)

        # Mask ignored hidden rows into a tiny L2-resident buffer to guarantee zero
        # NaN*0 contamination in d_weight if an ignored hidden row contains non-finite values.
        valid_all = (t_flat != ignore_index) & (t_flat >= 0) & (t_flat < V)
        h_safe_buf = (
            torch.empty((chunk_cap, D), device=h_flat.device, dtype=compute_dtype)
            if (inline_bwd and need_dw)
            else None
        )
        zero_scalar = (
            torch.zeros((), device=h_flat.device, dtype=compute_dtype)
            if h_safe_buf is not None
            else None
        )

        d_hidden = (
            torch.empty((N, D), device=h_flat.device, dtype=compute_dtype)
            if (inline_bwd and need_dh)
            else None
        )
        # Keep d_weight in compute_dtype (160 MiB at V=65536, zero extra dw_tmp buffer
        # and zero extra FP32 add_ kernel). On FP16, scale each addmm chunk by 1/n_chunks
        # in the cuBLAS epilogue so multi-chunk sums never overflow FP16 (max 65504),
        # then unscale by n_chunks in backward().
        n_chunks = (N + chunk_cap - 1) // chunk_cap
        dw_alpha = (1.0 / n_chunks) if compute_dtype == torch.float16 else 1.0
        d_weight = (
            torch.empty((V, D), device=h_flat.device, dtype=compute_dtype)
            if (inline_bwd and need_dw)
            else None
        )

        all_losses = (
            torch.empty((N,), device=h_flat.device, dtype=torch.float32)
            if reduction == "none"
            else None
        )
        all_lse = (
            torch.empty((N,), device=h_flat.device, dtype=torch.float32)
            if (reduction == "none" and need_any_grad)
            else None
        )
        total_loss = (
            torch.zeros((), device=h_flat.device, dtype=torch.float32)
            if reduction != "none"
            else None
        )

        w_t = w_mat.t()
        for start in range(0, N, chunk_cap):
            end = min(start + chunk_cap, N)
            m = end - start
            h_c = h_flat[start:end]
            t_c = t_flat[start:end]
            logits_c = logits_buf[:m]
            loss_c = loss_chunk_buf[:m]
            lse_c = all_lse[start:end] if all_lse is not None else None

            if h_safe_buf is not None and zero_scalar is not None:
                h_gemm = h_safe_buf[:m]
                torch.where(valid_all[start:end, None], h_c, zero_scalar, out=h_gemm)
            else:
                h_gemm = h_c

            # 1) Forward projection GEMM: [m, D] @ [D, V] -> [m, V]
            torch.mm(h_gemm, w_t, out=logits_c)

            # 2) In-place Triton CE (+ optional in-place overwrite logits_c <- p - 1_y)
            _run_ce_inplace(
                logits_c,
                t_c,
                loss_c,
                lse_c,
                ignore_index,
                compute_grad=inline_bwd,
                store_lse=(all_lse is not None),
                require_triton=require_triton,
            )

            if all_losses is not None:
                all_losses[start:end].copy_(loss_c)
            else:
                assert total_loss is not None
                total_loss.add_(loss_c.sum())

            # 3) Inline backward GEMMs while logits_c (now d_logits) is hot
            if inline_bwd:
                if d_hidden is not None:
                    torch.mm(logits_c, w_mat, out=d_hidden[start:end])
                if d_weight is not None:
                    _accumulate_dw_chunk(
                        d_weight,
                        logits_c,
                        h_gemm,
                        is_first=(start == 0),
                        dw_alpha=dw_alpha,
                    )

        # Free transient [chunk_cap, V] scratchpad immediately before saving ctx
        del logits_buf, loss_chunk_buf, h_safe_buf

        ctx.reduction = reduction
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_size = chunk_cap
        ctx.require_triton = bool(require_triton)
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.inline_bwd = inline_bwd
        ctx.dw_unscale = float(n_chunks) if compute_dtype == torch.float16 else 1.0

        if reduction == "none":
            assert all_losses is not None
            if need_any_grad:
                ctx.save_for_backward(h_flat, w_mat, t_flat, all_lse, valid_all)
            return all_losses

        assert total_loss is not None
        if reduction == "mean":
            valid_count = valid_all.sum().clamp_min(1).to(torch.float32)
            inv_denom = torch.reciprocal(valid_count)
            loss_out = total_loss * inv_denom
        else:
            inv_denom = torch.ones((), device=h_flat.device, dtype=torch.float32)
            loss_out = total_loss

        if inline_bwd:
            ctx.save_for_backward(d_hidden, d_weight, inv_denom)
        return loss_out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dh or need_dw):
            return (None,) * 9

        if ctx.inline_bwd:
            d_hidden, d_weight, inv_denom = ctx.saved_tensors
            eff_scale = grad_out.to(torch.float32) * inv_denom
            dh_out = None
            if need_dh and d_hidden is not None:
                dh_out = _scale_grad_inplace_or_cast(d_hidden, eff_scale, ctx.hidden_dtype)
            dw_out = None
            if need_dw and d_weight is not None:
                dw_scale = eff_scale * ctx.dw_unscale
                dw_out = _scale_grad_inplace_or_cast(d_weight, dw_scale, ctx.weight_dtype)
            return dh_out, dw_out, None, None, None, None, None, None, None

        # reduction == "none": 1-pass chunked backward using saved FP32 LSE
        h_flat, w_mat, t_flat, all_lse, valid_all = ctx.saved_tensors
        N, D = h_flat.shape
        V = w_mat.shape[0]
        compute_dtype = h_flat.dtype
        g_flat = grad_out.reshape(-1).contiguous()
        chunk_cap = min(N, int(ctx.chunk_size))

        logits_buf = torch.empty((chunk_cap, V), device=h_flat.device, dtype=compute_dtype)
        h_safe_buf = (
            torch.empty((chunk_cap, D), device=h_flat.device, dtype=compute_dtype)
            if need_dw
            else None
        )
        zero_scalar = (
            torch.zeros((), device=h_flat.device, dtype=compute_dtype)
            if h_safe_buf is not None
            else None
        )
        d_hidden = (
            torch.empty((N, D), device=h_flat.device, dtype=compute_dtype)
            if need_dh
            else None
        )
        n_chunks = (N + chunk_cap - 1) // chunk_cap
        dw_alpha = (1.0 / n_chunks) if compute_dtype == torch.float16 else 1.0
        d_weight = (
            torch.empty((V, D), device=h_flat.device, dtype=compute_dtype)
            if need_dw
            else None
        )

        w_t = w_mat.t()
        for start in range(0, N, chunk_cap):
            end = min(start + chunk_cap, N)
            m = end - start
            h_c = h_flat[start:end]
            t_c = t_flat[start:end]
            lse_c = all_lse[start:end]
            g_c = g_flat[start:end]
            logits_c = logits_buf[:m]

            if h_safe_buf is not None and zero_scalar is not None:
                h_gemm = h_safe_buf[:m]
                torch.where(valid_all[start:end, None], h_c, zero_scalar, out=h_gemm)
            else:
                h_gemm = h_c

            torch.mm(h_gemm, w_t, out=logits_c)
            _run_ce_bwd_from_lse_inplace(
                logits_c,
                t_c,
                lse_c,
                g_c,
                ctx.ignore_index,
                require_triton=ctx.require_triton,
            )
            if d_hidden is not None:
                torch.mm(logits_c, w_mat, out=d_hidden[start:end])
            if d_weight is not None:
                _accumulate_dw_chunk(
                    d_weight,
                    logits_c,
                    h_gemm,
                    is_first=(start == 0),
                    dw_alpha=dw_alpha,
                )

        dh_out = d_hidden.to(ctx.hidden_dtype) if d_hidden is not None else None
        if d_weight is not None:
            if dw_alpha != 1.0:
                unscale = torch.tensor(float(n_chunks), device=d_weight.device, dtype=torch.float32)
                dw_out = _scale_fp16_striped(d_weight, unscale, ctx.weight_dtype)
            else:
                dw_out = d_weight.to(ctx.weight_dtype)
        else:
            dw_out = None
        return dh_out, dw_out, None, None, None, None, None, None, None


def fused_chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -1,
    reduction: str = "mean",
    chunk_size: int = 1024,
    require_triton: bool = False,
    fp8_mode: str | None = None,
    require_fp8: bool = False,
) -> torch.Tensor:
    """Compute fused chunked linear cross entropy with zero atomics (BF16 or hybrid/full FP8).

    Args:
        hidden: Hidden states of shape ``[..., D]`` (BF16/FP16/FP32).
        weight: Classifier weight ``[V, D]`` (BF16/FP16/FP32).
        targets: Target token indices of shape ``[...]``.
        ignore_index: Label index ignored in loss and gradients.
        reduction: ``"mean"``, ``"sum"``, or ``"none"``.
        chunk_size: Token chunk size (1024 => 128 MiB scratchpad at V=65536 BF16).
        require_triton: Fail closed if Triton CUDA kernel cannot execute.
        fp8_mode: ``auto|0|hybrid|full`` (defaults to ``FUSED_CHUNKED_CE_FP8`` env).
        require_fp8: Fail closed if FP8 path cannot execute when requested.
    """
    orig_shape = targets.shape
    D = hidden.size(-1)
    if hidden.shape[:-1] != orig_shape:
        raise ValueError(
            f"hidden leading dims {tuple(hidden.shape[:-1])} != targets shape {tuple(orig_shape)}"
        )
    hidden_2d = hidden.reshape(-1, D)
    targets_1d = targets.reshape(-1)
    out = _FusedChunkedLinearCEFunction.apply(
        hidden_2d,
        weight,
        targets_1d,
        int(ignore_index),
        str(reduction),
        int(chunk_size),
        bool(require_triton),
        fp8_mode,
        bool(require_fp8),
    )
    if reduction == "none":
        return out.reshape(orig_shape)
    return out


def _run_inline_mean_head(
    h_flat: torch.Tensor,
    t_flat: torch.Tensor,
    w_mat: torch.Tensor,
    w_t: torch.Tensor,
    logits_buf: torch.Tensor,
    loss_chunk_buf: torch.Tensor,
    h_safe_buf: torch.Tensor | None,
    zero_scalar: torch.Tensor | None,
    *,
    ignore_index: int,
    chunk_cap: int,
    need_dh: bool,
    need_dw: bool,
    require_triton: bool,
    grad_scale: torch.Tensor | None = None,
    d_weight_out: torch.Tensor | None = None,
    d_weight_accum_into_existing: bool = False,
):
    N, D = h_flat.shape
    V = w_mat.shape[0]
    compute_dtype = h_flat.dtype
    inline_bwd = need_dh or need_dw
    valid_all = (t_flat != ignore_index) & (t_flat >= 0) & (t_flat < V)
    d_hidden = (
        torch.empty((N, D), device=h_flat.device, dtype=compute_dtype)
        if need_dh
        else None
    )
    n_chunks = (N + chunk_cap - 1) // chunk_cap
    dw_alpha = (1.0 / n_chunks) if compute_dtype == torch.float16 else 1.0
    if need_dw:
        d_weight = (
            d_weight_out
            if d_weight_out is not None
            else torch.empty((V, D), device=h_flat.device, dtype=compute_dtype)
        )
    else:
        d_weight = None
    total_loss = torch.zeros((), device=h_flat.device, dtype=torch.float32)

    for start in range(0, N, chunk_cap):
        end = min(start + chunk_cap, N)
        m = end - start
        h_c = h_flat[start:end]
        t_c = t_flat[start:end]
        logits_c = logits_buf[:m]
        loss_c = loss_chunk_buf[:m]
        if h_safe_buf is not None and zero_scalar is not None and need_dw:
            h_gemm = h_safe_buf[:m]
            torch.where(valid_all[start:end, None], h_c, zero_scalar, out=h_gemm)
        else:
            h_gemm = h_c

        torch.mm(h_gemm, w_t, out=logits_c)
        _run_ce_inplace(
            logits_c,
            t_c,
            loss_c,
            None,
            ignore_index,
            compute_grad=inline_bwd,
            store_lse=False,
            require_triton=require_triton,
            grad_scale=grad_scale,
        )
        total_loss.add_(loss_c.sum())
        if inline_bwd:
            if d_hidden is not None:
                torch.mm(logits_c, w_mat, out=d_hidden[start:end])
            if d_weight is not None:
                _accumulate_dw_chunk(
                    d_weight,
                    logits_c,
                    h_gemm,
                    is_first=(start == 0 and not d_weight_accum_into_existing),
                    dw_alpha=dw_alpha,
                )

    valid_count = valid_all.sum().clamp_min(1).to(torch.float32)
    inv_denom = torch.reciprocal(valid_count)
    loss_out = total_loss * inv_denom
    dw_unscale = float(n_chunks) if compute_dtype == torch.float16 else 1.0
    return loss_out, d_hidden, d_weight, inv_denom, dw_unscale


class _FusedChunkedMainMTPCEFunction(torch.autograd.Function):
    """Joint Main + MTP fused chunked linear CE sharing one logits scratchpad and
    combining dw_main/dw_mtp in a single in-place Triton pass during backward.

    Preserves the exact `(main_loss, mtp_loss)` return contract while eliminating
    two 160 MiB temporary dw allocations and one 480 MiB AccumulateGrad add_ pass.
    """

    @staticmethod
    def forward(
        ctx,
        main_hidden: torch.Tensor,
        mtp_hidden: torch.Tensor,
        weight: torch.Tensor,
        main_targets: torch.Tensor,
        mtp_targets: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
        require_triton: bool,
        fp8_mode: str | None = None,
        require_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        compute_dtype = main_hidden.dtype
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported hidden dtype={compute_dtype}")
        N1, D = main_hidden.shape
        N2, D2 = mtp_hidden.shape
        V, Dw = weight.shape
        if D != Dw or D2 != Dw or main_targets.numel() != N1 or mtp_targets.numel() != N2:
            raise ValueError("Main/MTP shape mismatch in fused_chunked_main_mtp_linear_cross_entropy")

        h1 = main_hidden.contiguous()
        h2 = (
            mtp_hidden.contiguous()
            if mtp_hidden.dtype == compute_dtype
            else mtp_hidden.to(compute_dtype).contiguous()
        )
        w_mat = (
            weight.contiguous()
            if weight.dtype == compute_dtype
            else weight.to(compute_dtype).contiguous()
        )
        t1 = main_targets.contiguous()
        t2 = mtp_targets.contiguous()
        if t1.dtype not in (torch.int64, torch.int32):
            t1 = t1.to(torch.int64)
        if t2.dtype not in (torch.int64, torch.int32):
            t2 = t2.to(torch.int64)

        need_dh1 = bool(ctx.needs_input_grad[0])
        need_dh2 = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        eff_fp8_mode = resolve_fp8_ce_mode(fp8_mode)
        if eff_fp8_mode != "0":
            fp8_ok, fp8_reason = _check_fp8_ce_eligibility(
                h1, w_mat, "mean", fp8_mode=eff_fp8_mode
            )
            if fp8_ok and (need_dh1 or need_dh2 or need_dw or eff_fp8_mode == "full"):
                fp8_fwd = (eff_fp8_mode == "full")
                ws = _prepare_fp8_ce_workspace(
                    w_mat,
                    max_n=max(N1, N2),
                    chunk_size=chunk_size,
                    fp8_fwd=fp8_fwd,
                    need_dh=bool(need_dh1 or need_dh2),
                    need_dw=bool(need_dw),
                    need_dh_pad=True,
                )
                w_t = w_mat.t()
                v1_mask = (t1 != ignore_index) & (t1 >= 0) & (t1 < V)
                v2_mask = (t2 != ignore_index) & (t2 >= 0) & (t2 < V)
                l1, dh1, dw1, inv1, unscale1 = _fp8_run_head_inline(
                    h1, t1, v1_mask, ws["w_fp8"], w_t,
                    h_q=ws["h_q"], g_q=ws["g_q"],
                    logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                    h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                    drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                    hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                    ignore_index=ignore_index, chunk_cap=ws["chunk_cap"], fp8_fwd=fp8_fwd,
                    need_dh=need_dh1, need_dw=need_dw,
                    dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                )
                l2, dh2, dw2, inv2, unscale2 = _fp8_run_head_inline(
                    h2, t2, v2_mask, ws["w_fp8"], w_t,
                    h_q=ws["h_q"], g_q=ws["g_q"],
                    logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                    h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                    drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                    hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                    ignore_index=ignore_index, chunk_cap=ws["chunk_cap"], fp8_fwd=fp8_fwd,
                    need_dh=need_dh2, need_dw=need_dw,
                    dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                )
                _release_fp8_ce_workspace(ws)
                del ws
                ctx.save_for_backward(dh1, dw1, inv1, dh2, dw2, inv2)
                ctx.h1_dtype = main_hidden.dtype
                ctx.h2_dtype = mtp_hidden.dtype
                ctx.w_dtype = weight.dtype
                ctx.unscale1 = unscale1
                ctx.unscale2 = unscale2
                _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["fp8_full_hits" if fp8_fwd else "fp8_hybrid_hits"] += 1
                return l1, l2
            elif not fp8_ok:
                if require_fp8:
                    raise RuntimeError(
                        f"FUSED_CHUNKED_CE_REQUIRE_FP8=1 but FP8 Main+MTP CE cannot run ({fp8_reason})"
                    )
                _FUSED_CHUNKED_CE_STATS["fp8_fallback_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = str(fp8_reason)

        chunk_cap = min(max(N1, N2), max(1, int(chunk_size)))
        logits_buf = torch.empty((chunk_cap, V), device=h1.device, dtype=compute_dtype)
        loss_chunk_buf = torch.empty((chunk_cap,), device=h1.device, dtype=torch.float32)
        h_safe_buf = (
            torch.empty((chunk_cap, D), device=h1.device, dtype=compute_dtype)
            if need_dw
            else None
        )
        zero_scalar = (
            torch.zeros((), device=h1.device, dtype=compute_dtype)
            if h_safe_buf is not None
            else None
        )
        w_t = w_mat.t()

        l1, dh1, dw1, inv1, unscale1 = _run_inline_mean_head(
            h1, t1, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
            ignore_index=ignore_index, chunk_cap=min(N1, chunk_cap),
            need_dh=need_dh1, need_dw=need_dw, require_triton=require_triton,
        )
        l2, dh2, dw2, inv2, unscale2 = _run_inline_mean_head(
            h2, t2, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
            ignore_index=ignore_index, chunk_cap=min(N2, chunk_cap),
            need_dh=need_dh2, need_dw=need_dw, require_triton=require_triton,
        )
        del logits_buf, loss_chunk_buf, h_safe_buf

        ctx.save_for_backward(dh1, dw1, inv1, dh2, dw2, inv2)
        ctx.h1_dtype = main_hidden.dtype
        ctx.h2_dtype = mtp_hidden.dtype
        ctx.w_dtype = weight.dtype
        ctx.unscale1 = unscale1
        ctx.unscale2 = unscale2
        _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1
        return l1, l2

    @staticmethod
    def backward(ctx, grad_main: torch.Tensor | None, grad_mtp: torch.Tensor | None):
        dh1, dw1, inv1, dh2, dw2, inv2 = ctx.saved_tensors
        need_dh1 = bool(ctx.needs_input_grad[0])
        need_dh2 = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        eff1 = None if grad_main is None else (grad_main.to(torch.float32) * inv1)
        eff2 = None if grad_mtp is None else (grad_mtp.to(torch.float32) * inv2)

        dh1_out = (
            _scale_grad_inplace_or_cast(dh1, eff1, ctx.h1_dtype)
            if (need_dh1 and dh1 is not None and eff1 is not None)
            else None
        )
        dh2_out = (
            _scale_grad_inplace_or_cast(dh2, eff2, ctx.h2_dtype)
            if (need_dh2 and dh2 is not None and eff2 is not None)
            else None
        )

        dw_out = None
        if need_dw:
            if eff1 is not None and eff2 is not None and dw1 is not None and dw2 is not None:
                dw_out = _combine_scaled_dw_inplace(
                    dw1, dw2, eff1 * ctx.unscale1, eff2 * ctx.unscale2, ctx.w_dtype
                )
            elif eff1 is not None and dw1 is not None:
                dw_out = _scale_grad_inplace_or_cast(dw1, eff1 * ctx.unscale1, ctx.w_dtype)
            elif eff2 is not None and dw2 is not None:
                dw_out = _scale_grad_inplace_or_cast(dw2, eff2 * ctx.unscale2, ctx.w_dtype)

        return dh1_out, dh2_out, dw_out, None, None, None, None, None, None, None


def fused_chunked_main_mtp_linear_cross_entropy(
    main_hidden: torch.Tensor,
    main_targets: torch.Tensor,
    mtp_hidden: torch.Tensor,
    mtp_targets: torch.Tensor,
    weight: torch.Tensor,
    *,
    ignore_index: int = -1,
    chunk_size: int = 1024,
    require_triton: bool = False,
    fp8_mode: str | None = None,
    require_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = main_hidden.size(-1)
    return _FusedChunkedMainMTPCEFunction.apply(
        main_hidden.reshape(-1, D),
        mtp_hidden.reshape(-1, D),
        weight,
        main_targets.reshape(-1),
        mtp_targets.reshape(-1),
        int(ignore_index),
        int(chunk_size),
        bool(require_triton),
        fp8_mode,
        bool(require_fp8),
    )


class _FusedChunkedMainMTPCombinedCEFunction(torch.autograd.Function):
    """Joint Main + MTP fused chunked linear CE with a single shared ``dw_shared`` buffer.

    For BF16/FP32 when ``combined_loss = main_loss + mtp_loss_weight * mtp_loss``:
      - Head 1 accumulates ``dw_shared = dw1`` at O(1) magnitude (no extra scale).
      - Head 2 scales ``(p - 1_y)`` in-register inside ``_fused_ce_inplace_kernel`` by
        ``scale2 = mtp_loss_weight * (valid_1 / valid_2)`` (GPU scalar, zero host sync)
        and accumulates directly into the SAME ``dw_shared`` via cuBLAS ``addmm(beta=1)``.
      - Backward multiplies ``dh1``, ``dh2_scaled``, and ``dw_shared`` by one shared
        ``eff = grad_combined * (1 / valid_1)``, eliminating the second 160 MiB ``dw2``
        allocation and the 480 MiB ``_combine_scaled_dw_inplace_kernel`` HBM round-trip.
    """

    @staticmethod
    def forward(
        ctx,
        main_hidden: torch.Tensor,
        mtp_hidden: torch.Tensor,
        weight: torch.Tensor,
        main_targets: torch.Tensor,
        mtp_targets: torch.Tensor,
        mtp_loss_weight: float,
        ignore_index: int,
        chunk_size: int,
        require_triton: bool,
        fp8_mode: str | None = None,
        require_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        compute_dtype = main_hidden.dtype
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported hidden dtype={compute_dtype}")
        N1, D = main_hidden.shape
        N2, D2 = mtp_hidden.shape
        V, Dw = weight.shape
        if D != Dw or D2 != Dw or main_targets.numel() != N1 or mtp_targets.numel() != N2:
            raise ValueError(
                "Main/MTP shape mismatch in fused_chunked_main_mtp_combined_linear_cross_entropy"
            )

        h1 = main_hidden.contiguous()
        h2 = (
            mtp_hidden.contiguous()
            if mtp_hidden.dtype == compute_dtype
            else mtp_hidden.to(compute_dtype).contiguous()
        )
        w_mat = (
            weight.contiguous()
            if weight.dtype == compute_dtype
            else weight.to(compute_dtype).contiguous()
        )
        t1 = main_targets.contiguous()
        t2 = mtp_targets.contiguous()
        if t1.dtype not in (torch.int64, torch.int32):
            t1 = t1.to(torch.int64)
        if t2.dtype not in (torch.int64, torch.int32):
            t2 = t2.to(torch.int64)

        need_dh1 = bool(ctx.needs_input_grad[0])
        need_dh2 = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        eff_fp8_mode = resolve_fp8_ce_mode(fp8_mode)
        if eff_fp8_mode != "0":
            fp8_ok, fp8_reason = _check_fp8_ce_eligibility(
                h1, w_mat, "mean", fp8_mode=eff_fp8_mode
            )
            if fp8_ok and (need_dh1 or need_dh2 or need_dw or eff_fp8_mode == "full"):
                fp8_fwd = (eff_fp8_mode == "full")
                ws = _prepare_fp8_ce_workspace(
                    w_mat,
                    max_n=max(N1, N2),
                    chunk_size=chunk_size,
                    fp8_fwd=fp8_fwd,
                    need_dh=bool(need_dh1 or need_dh2),
                    need_dw=bool(need_dw),
                    need_dh_pad=True,
                )
                w_t = w_mat.t()
                v1_mask = (t1 != ignore_index) & (t1 >= 0) & (t1 < V)
                v2_mask = (t2 != ignore_index) & (t2 >= 0) & (t2 < V)
                v1_cnt = v1_mask.sum().clamp_min(1).to(torch.float32)
                v2_cnt = v2_mask.sum().clamp_min(1).to(torch.float32)
                scale2 = (v1_cnt / v2_cnt) * float(mtp_loss_weight)

                l1, dh1, dw_shared, inv1, _ = _fp8_run_head_inline(
                    h1, t1, v1_mask, ws["w_fp8"], w_t,
                    h_q=ws["h_q"], g_q=ws["g_q"],
                    logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                    h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                    drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                    hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                    ignore_index=ignore_index, chunk_cap=ws["chunk_cap"], fp8_fwd=fp8_fwd,
                    need_dh=need_dh1, need_dw=need_dw,
                    dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                    head_scale=1.0, d_weight_out=None, d_weight_accum_into_existing=False,
                )
                l2, dh2, dw_shared, _inv2, _ = _fp8_run_head_inline(
                    h2, t2, v2_mask, ws["w_fp8"], w_t,
                    h_q=ws["h_q"], g_q=ws["g_q"],
                    logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                    h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                    drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                    hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                    ignore_index=ignore_index, chunk_cap=ws["chunk_cap"], fp8_fwd=fp8_fwd,
                    need_dh=need_dh2, need_dw=need_dw,
                    dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                    head_scale=scale2, d_weight_out=dw_shared, d_weight_accum_into_existing=(dw_shared is not None),
                )
                _release_fp8_ce_workspace(ws)
                del ws
                ctx.save_for_backward(dh1, dh2, dw_shared, inv1)
                ctx.use_shared_dw = True
                ctx.h1_dtype = main_hidden.dtype
                ctx.h2_dtype = mtp_hidden.dtype
                ctx.w_dtype = weight.dtype
                ctx.mtp_loss_weight = float(mtp_loss_weight)
                _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["main_mtp_shared_dw_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["fp8_full_hits" if fp8_fwd else "fp8_hybrid_hits"] += 1
                combined = l1 + float(mtp_loss_weight) * l2
                ctx.mark_non_differentiable(l1, l2)
                return combined, l1.detach(), l2.detach()
            elif not fp8_ok:
                if require_fp8:
                    raise RuntimeError(
                        f"FUSED_CHUNKED_CE_REQUIRE_FP8=1 but FP8 Main+MTP Combined CE cannot run ({fp8_reason})"
                    )
                _FUSED_CHUNKED_CE_STATS["fp8_fallback_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = str(fp8_reason)

        chunk_cap = min(max(N1, N2), max(1, int(chunk_size)))
        logits_buf = torch.empty((chunk_cap, V), device=h1.device, dtype=compute_dtype)
        loss_chunk_buf = torch.empty((chunk_cap,), device=h1.device, dtype=torch.float32)
        h_safe_buf = (
            torch.empty((chunk_cap, D), device=h1.device, dtype=compute_dtype)
            if need_dw
            else None
        )
        zero_scalar = (
            torch.zeros((), device=h1.device, dtype=compute_dtype)
            if h_safe_buf is not None
            else None
        )
        w_t = w_mat.t()

        # Single shared dw path for BF16/FP32 (full 8-bit exponent prevents any underflow/overflow).
        # FP16 stays on the 2-buffer path to avoid subnormal/overflow risk when valid_1 != valid_2.
        use_shared_dw = compute_dtype in (torch.bfloat16, torch.float32)
        if use_shared_dw:
            v1_cnt = (
                ((t1 != ignore_index) & (t1 >= 0) & (t1 < V))
                .sum()
                .clamp_min(1)
                .to(torch.float32)
            )
            v2_cnt = (
                ((t2 != ignore_index) & (t2 >= 0) & (t2 < V))
                .sum()
                .clamp_min(1)
                .to(torch.float32)
            )
            scale2 = (v1_cnt / v2_cnt) * float(mtp_loss_weight)

            l1, dh1, dw_shared, inv1, _ = _run_inline_mean_head(
                h1, t1, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
                ignore_index=ignore_index, chunk_cap=min(N1, chunk_cap),
                need_dh=need_dh1, need_dw=need_dw, require_triton=require_triton,
                grad_scale=None,
                d_weight_out=None,
                d_weight_accum_into_existing=False,
            )
            l2, dh2, dw_shared, _inv2, _ = _run_inline_mean_head(
                h2, t2, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
                ignore_index=ignore_index, chunk_cap=min(N2, chunk_cap),
                need_dh=need_dh2, need_dw=need_dw, require_triton=require_triton,
                grad_scale=scale2,
                d_weight_out=dw_shared,
                d_weight_accum_into_existing=(dw_shared is not None),
            )
            del logits_buf, loss_chunk_buf, h_safe_buf
            ctx.save_for_backward(dh1, dh2, dw_shared, inv1)
            ctx.use_shared_dw = True
            ctx.h1_dtype = main_hidden.dtype
            ctx.h2_dtype = mtp_hidden.dtype
            ctx.w_dtype = weight.dtype
            ctx.mtp_loss_weight = float(mtp_loss_weight)
            _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1
            _FUSED_CHUNKED_CE_STATS["main_mtp_shared_dw_hits"] += 1
        else:
            l1, dh1, dw1, inv1, unscale1 = _run_inline_mean_head(
                h1, t1, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
                ignore_index=ignore_index, chunk_cap=min(N1, chunk_cap),
                need_dh=need_dh1, need_dw=need_dw, require_triton=require_triton,
            )
            l2, dh2, dw2, inv2, unscale2 = _run_inline_mean_head(
                h2, t2, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
                ignore_index=ignore_index, chunk_cap=min(N2, chunk_cap),
                need_dh=need_dh2, need_dw=need_dw, require_triton=require_triton,
            )
            del logits_buf, loss_chunk_buf, h_safe_buf
            ctx.save_for_backward(dh1, dw1, inv1, dh2, dw2, inv2)
            ctx.use_shared_dw = False
            ctx.h1_dtype = main_hidden.dtype
            ctx.h2_dtype = mtp_hidden.dtype
            ctx.w_dtype = weight.dtype
            ctx.mtp_loss_weight = float(mtp_loss_weight)
            ctx.unscale1 = unscale1
            ctx.unscale2 = unscale2
            _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1

        combined = l1 + float(mtp_loss_weight) * l2
        ctx.mark_non_differentiable(l1, l2)
        return combined, l1.detach(), l2.detach()

    @staticmethod
    def backward(ctx, grad_combined: torch.Tensor | None, _grad_l1=None, _grad_l2=None):
        if grad_combined is None:
            return (None,) * 11
        need_dh1 = bool(ctx.needs_input_grad[0])
        need_dh2 = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        if ctx.use_shared_dw:
            dh1, dh2, dw_shared, inv1 = ctx.saved_tensors
            eff = grad_combined.to(torch.float32) * inv1
            dh1_out = (
                _scale_grad_inplace_or_cast(dh1, eff, ctx.h1_dtype)
                if (need_dh1 and dh1 is not None)
                else None
            )
            dh2_out = (
                _scale_grad_inplace_or_cast(dh2, eff, ctx.h2_dtype)
                if (need_dh2 and dh2 is not None)
                else None
            )
            dw_out = (
                _scale_grad_inplace_or_cast(dw_shared, eff, ctx.w_dtype)
                if (need_dw and dw_shared is not None)
                else None
            )
            return dh1_out, dh2_out, dw_out, None, None, None, None, None, None, None, None

        dh1, dw1, inv1, dh2, dw2, inv2 = ctx.saved_tensors
        eff1 = grad_combined.to(torch.float32) * inv1
        eff2 = (grad_combined.to(torch.float32) * ctx.mtp_loss_weight) * inv2
        dh1_out = (
            _scale_grad_inplace_or_cast(dh1, eff1, ctx.h1_dtype)
            if (need_dh1 and dh1 is not None)
            else None
        )
        dh2_out = (
            _scale_grad_inplace_or_cast(dh2, eff2, ctx.h2_dtype)
            if (need_dh2 and dh2 is not None)
            else None
        )
        dw_out = None
        if need_dw:
            if dw1 is not None and dw2 is not None:
                dw_out = _combine_scaled_dw_inplace(
                    dw1, dw2, eff1 * ctx.unscale1, eff2 * ctx.unscale2, ctx.w_dtype
                )
            elif dw1 is not None:
                dw_out = _scale_grad_inplace_or_cast(dw1, eff1 * ctx.unscale1, ctx.w_dtype)
            elif dw2 is not None:
                dw_out = _scale_grad_inplace_or_cast(dw2, eff2 * ctx.unscale2, ctx.w_dtype)
        return dh1_out, dh2_out, dw_out, None, None, None, None, None, None, None, None


def fused_chunked_main_mtp_combined_linear_cross_entropy(
    main_hidden: torch.Tensor,
    main_targets: torch.Tensor,
    mtp_hidden: torch.Tensor,
    mtp_targets: torch.Tensor,
    weight: torch.Tensor,
    *,
    mtp_loss_weight: float = 0.1,
    ignore_index: int = -1,
    chunk_size: int = 1024,
    require_triton: bool = False,
    fp8_mode: str | None = None,
    require_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(combined_loss, main_loss_detached, mtp_loss_detached)`` using one shared ``dw`` buffer."""
    D = main_hidden.size(-1)
    return _FusedChunkedMainMTPCombinedCEFunction.apply(
        main_hidden.reshape(-1, D),
        mtp_hidden.reshape(-1, D),
        weight,
        main_targets.reshape(-1),
        mtp_targets.reshape(-1),
        float(mtp_loss_weight),
        int(ignore_index),
        int(chunk_size),
        bool(require_triton),
        fp8_mode,
        bool(require_fp8),
    )
