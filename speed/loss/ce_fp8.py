"""Transformer Engine FP8 workspace and inline chunk runner for Fused Chunked Linear CE."""

from __future__ import annotations

import os
from typing import Any

import torch

from speed.fp8.te_compat import (
    TE_FP8_CE_HELPERS_OK as _TE_FP8_CE_OK,
    TE_FP8_CE_IMPORT_ERROR as _TE_FP8_CE_ERROR,
    _te_Float8CurrentScalingQuantizer,
    _te_Float8TensorStorage,
    _te_clear_tensor_data,
    _te_general_gemm,
    _te_tex,
)

from .ce_kernels import (
    TRITON_AVAILABLE,
    TRITON_IMPORT_ERROR,
    _FUSED_CHUNKED_CE_STATS,
    _fused_ce_dlogits_e5m2_col_kernel,
    _fused_ce_inplace_kernel,
    _fused_ce_lse_loss_kernel,
    _fused_ce_mask_quant_e4m3_kernel,
    _select_block_v_and_warps,
    triton,
)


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


