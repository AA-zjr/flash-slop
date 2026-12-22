"""Transformer Engine FP8 workspace and inline chunk runner for Fused Chunked Linear CE."""

from __future__ import annotations

import os
from typing import Any

import torch

from speed.fp8.sm120_gemm import (
    MODE_F32_CTRL,
    MODE_P2_K64,
    TILE_128x128_BK128_S2_TMA,
    TILE_96x128_4W_CPASYNC,
    TILE_96x128_4W_TMA,
    fp8_sm120_gemm_tn_devscale,
    parse_sm120_fp8_ce_env,
    parse_sm120_fp8_ce_fwd_env,
    record_sm120_fp8_gemm_hit,
    resolve_sm120_fp8_effective_mode,
    select_sm120_fp8_tile,
)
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
    _fused_ce_quant_w_col_e4m3_kernel,
    _fused_ce_quant_w_row_e4m3_kernel,
    _select_block_v_and_warps,
    triton,
)

# Strictly overflow-free SM120 E5M2 x E4M3 FP16-acc bounds for CE backward:
#   - E5M2 dlogits scaled by 16.0 (2^4): exact power-of-2 mantissa preservation,
#     p=1/65536 -> 2^-12 (4x above E5M2 normal floor 2^-14), |d| <= 16.0, sum|d| <= 32.0.
#   - E4M3 w_col & h_col capped at 14.0 (margin=5: 448/32).
#   - dgrad max sum <= 14.0 * 32.0 = 448 << 65504 (146x headroom!).
#   - wgrad worst-case K=256 window <= 256 * 16.0 * 14.0 = 57344 < 65504 (strictly overflow-free!).
SM120_CE_E5M2_Q_SCALE: float = 16.0
SM120_CE_E4M3_MAX_VAL: float = 14.0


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


def _select_sm120_ce_tile(M: int, N: int, K: int, *, tile_pref: str = "auto") -> int:
    """Select optimal SM120 TMA tile for CE E5M2xE4M3 GEMMs (dgrad huge-K / wgrad huge-M)."""
    tid = select_sm120_fp8_tile(M, N, K, tile_pref=tile_pref)
    if tile_pref == "auto":
        # For CE dgrad (e.g. [2048, 1280] x K=65536), BK=128 s2 cuts K-barriers in half
        # whenever 128x128 grid still saturates >= 128 CTAs (e.g. 160 CTAs on 170 SMs).
        if (K % 128) == 0 and K >= 4096:
            ctas_128 = ((M + 127) // 128) * ((N + 127) // 128)
            if ctas_128 >= 128:
                return TILE_128x128_BK128_S2_TMA
    if tid == TILE_96x128_4W_CPASYNC or (tid in (1, 2) and (K % 128) != 0):
        return TILE_96x128_4W_TMA
    return tid


def _check_sm120_ce_eligibility(
    device: torch.device,
    V: int,
    D: int,
    *,
    fp8_fwd: bool,
    _device_cc_fn: Any = None,
) -> tuple[bool, str | None, Any]:
    """Check whether SM120 E5M2xE4M3 CE backward can run (fail-closed under SM120_REQUIRE_FP8_CE=1)."""
    if (
        os.environ.get("SM120_FP8_CE", "0").strip() == "0"
        and os.environ.get("SM120_REQUIRE_FP8_CE", "0").strip() == "0"
    ):
        return False, "disabled", None
    cfg = parse_sm120_fp8_ce_env()
    if not cfg.enabled:
        return False, "disabled", cfg

    def _reject(reason: str) -> tuple[bool, str, Any]:
        _FUSED_CHUNKED_CE_STATS["sm120_fp8_fallback_hits"] += 1
        _FUSED_CHUNKED_CE_STATS["sm120_fp8_last_fallback_reason"] = reason
        if cfg.require:
            raise RuntimeError(
                f"SM120_REQUIRE_FP8_CE=1 but SM120 FP8 CE backward cannot run: {reason}"
            )
        return False, reason, cfg

    if fp8_fwd:
        return _reject("sm120_ce_requires_hybrid_bf16_fwd")
    if not TRITON_AVAILABLE:
        return _reject(f"triton_unavailable:{TRITON_IMPORT_ERROR}")
    if device.type != "cuda":
        return _reject(f"non_cuda_device:{device}")
    cc = torch.cuda.get_device_capability(device) if _device_cc_fn is None else _device_cc_fn(device)
    if cc < (12, 0):
        return _reject(f"requires_sm120_got_sm{cc[0]}{cc[1]}")
    if V <= 0 or (V % 64) != 0 or D <= 0 or (D % 16) != 0:
        return _reject(f"unaligned_dims:V={V},D={D}")
    return True, None, cfg


def _check_sm120_ce_fwd_eligibility(
    device: torch.device,
    V: int,
    D: int,
    *,
    fp8_fwd: bool,
    _device_cc_fn: Any = None,
) -> tuple[bool, str | None, Any]:
    """Check whether SM120 E4M3xE4M3 CE forward (LM Head) can run (fail-closed under SM120_REQUIRE_FP8_CE_FWD=1)."""
    if (
        os.environ.get("SM120_FP8_CE_FWD", "0").strip() == "0"
        and os.environ.get("SM120_REQUIRE_FP8_CE_FWD", "0").strip() == "0"
    ):
        return False, "disabled", None
    cfg = parse_sm120_fp8_ce_fwd_env()
    if not cfg.enabled:
        return False, "disabled", cfg

    def _reject(reason: str) -> tuple[bool, str, Any]:
        _FUSED_CHUNKED_CE_STATS["sm120_fp8_fwd_fallback_hits"] += 1
        _FUSED_CHUNKED_CE_STATS["sm120_fp8_fwd_last_fallback_reason"] = reason
        if cfg.require:
            raise RuntimeError(
                f"SM120_REQUIRE_FP8_CE_FWD=1 but SM120 FP8 CE forward cannot run: {reason}"
            )
        return False, reason, cfg

    if fp8_fwd:
        return _reject("sm120_ce_fwd_conflicts_with_te_full_fp8_fwd")
    if not TRITON_AVAILABLE:
        return _reject(f"triton_unavailable:{TRITON_IMPORT_ERROR}")
    if device.type != "cuda":
        return _reject(f"non_cuda_device:{device}")
    cc = torch.cuda.get_device_capability(device) if _device_cc_fn is None else _device_cc_fn(device)
    if cc < (12, 0):
        return _reject(f"requires_sm120_got_sm{cc[0]}{cc[1]}")
    if V <= 0 or (V % 64) != 0 or D <= 0 or (D % 64) != 0:
        return _reject(f"unaligned_dims:V={V},D={D}")
    return True, None, cfg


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
    if not _TE_FP8_CE_OK:
        sm120_ok, _, _ = _check_sm120_ce_eligibility(
            hidden.device, V, D, fp8_fwd=(fp8_mode == "full")
        )
        if not sm120_ok:
            return False, f"te_fp8_ce_unavailable:{_TE_FP8_CE_ERROR}"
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
    """Allocate shared FP8 weight/quantizers and chunked scratchpads for CE."""
    V, D = w_mat.shape
    inline_bwd = bool(need_dh or need_dw)
    sm120_ok, _, sm120_cfg = _check_sm120_ce_eligibility(w_mat.device, V, D, fp8_fwd=fp8_fwd)
    use_sm120_ce = bool(sm120_ok and inline_bwd and not fp8_fwd)
    sm120_fwd_ok, _, sm120_fwd_cfg = _check_sm120_ce_fwd_eligibility(
        w_mat.device, V, D, fp8_fwd=fp8_fwd
    )
    use_sm120_ce_fwd = bool(sm120_fwd_ok and not fp8_fwd)

    pad_align = 64 if (use_sm120_ce or use_sm120_ce_fwd) else 16
    chunk_cap = min(
        ((max(max_n, 1) + pad_align - 1) // pad_align) * pad_align,
        max(pad_align, ((int(chunk_size) + pad_align - 1) // pad_align) * pad_align),
    )

    sm120_ce: dict[str, Any] | None = None
    if use_sm120_ce:
        w_fp8 = None
        h_q = None
        g_q = None
        w_col = None
        w_scale_inv = None
        if need_dh:
            w_amax = w_mat.abs().amax().clamp_min(1e-12).to(torch.float32)
            w_sc = (SM120_CE_E4M3_MAX_VAL / w_amax).view(1).contiguous()
            w_scale_inv = (w_amax / SM120_CE_E4M3_MAX_VAL).view(1).contiguous()
            w_col = torch.empty((D, V), device=w_mat.device, dtype=torch.float8_e4m3fn)
            _fused_ce_quant_w_col_e4m3_kernel[(triton.cdiv(V, 64), triton.cdiv(D, 64))](
                w_mat,
                w_sc,
                w_col,
                V,
                D,
                w_mat.stride(0),
                w_mat.stride(1),
                BV=64,
                BD=64,
                MAX_VAL=SM120_CE_E4M3_MAX_VAL,
                num_warps=4,
                num_stages=1,
            )
        sm120_ce = {
            "bwd_enabled": True,
            "cfg": sm120_cfg,
            "w_col": w_col,
            "w_scale_inv": w_scale_inv,
        }
    else:
        if fp8_fwd or need_dh:
            w_q = _te_Float8CurrentScalingQuantizer(
                _te_tex.DType.kFloat8E4M3,
                w_mat.device,
                rowwise=True,
                columnwise=bool(need_dh),
            )
            w_fp8 = w_q(w_mat)
            if not fp8_fwd and not (
                use_sm120_ce_fwd and sm120_fwd_cfg is not None and sm120_fwd_cfg.mode == MODE_F32_CTRL
            ):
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

    if use_sm120_ce_fwd:
        assert sm120_fwd_cfg is not None
        fwd_eff_mode, fwd_mode_src = resolve_sm120_fp8_effective_mode(
            "TN", base_mode=sm120_fwd_cfg.mode
        )
        fwd_max_val = (
            448.0
            if fwd_eff_mode == MODE_F32_CTRL
            else (28.0 if fwd_eff_mode == MODE_P2_K64 else SM120_CE_E4M3_MAX_VAL)
        )
        w_row = None
        w_row_scale_inv = None
        if w_fp8 is not None and fwd_max_val == 448.0:
            raw_d = getattr(w_fp8, "_data", None)
            raw_sc = getattr(w_fp8, "_scale_inv", None)
            if (
                isinstance(raw_d, torch.Tensor)
                and isinstance(raw_sc, torch.Tensor)
                and raw_d.ndim == 2
                and tuple(raw_d.shape) == (V, D)
                and raw_d.is_contiguous()
                and (raw_d.data_ptr() & 15) == 0
                and raw_sc.numel() == 1
            ):
                w_row = raw_d.view(torch.float8_e4m3fn)
                w_row_scale_inv = raw_sc.reshape(1).to(torch.float32).contiguous()
        if w_row is None or w_row_scale_inv is None:
            w_amax_f = w_mat.abs().amax().clamp_min(1e-12).to(torch.float32)
            w_sc_f = (fwd_max_val / w_amax_f).view(1).contiguous()
            w_row_scale_inv = (w_amax_f / fwd_max_val).view(1).contiguous()
            w_row = torch.empty((V, D), device=w_mat.device, dtype=torch.float8_e4m3fn)
            _fused_ce_quant_w_row_e4m3_kernel[(triton.cdiv(V, 64), triton.cdiv(D, 64))](
                w_mat,
                w_sc_f,
                w_row,
                V,
                D,
                w_mat.stride(0),
                w_mat.stride(1),
                BV=64,
                BD=64,
                MAX_VAL=fwd_max_val,
                num_warps=4,
                num_stages=1,
            )
        if sm120_ce is None:
            sm120_ce = {"bwd_enabled": False}
        sm120_ce["fwd_enabled"] = True
        sm120_ce["fwd_cfg"] = sm120_fwd_cfg
        sm120_ce["fwd_eff_mode"] = fwd_eff_mode
        sm120_ce["fwd_mode_src"] = fwd_mode_src
        sm120_ce["fwd_max_val"] = fwd_max_val
        sm120_ce["w_row"] = w_row
        sm120_ce["w_row_scale_inv"] = w_row_scale_inv

    dgrad_sacc, wgrad_sacc = _get_fp8_ce_gemm_accum_flags()
    alloc_dh_pad = bool(inline_bwd and need_dh and (need_dh_pad or (max_n % pad_align != 0)))
    return {
        "chunk_cap": chunk_cap,
        "w_fp8": w_fp8,
        "h_q": h_q,
        "g_q": g_q,
        "sm120_ce": sm120_ce,
        "logits_buf": torch.empty((chunk_cap, V), device=w_mat.device, dtype=torch.bfloat16),
        "lse_buf": torch.empty((chunk_cap,), device=w_mat.device, dtype=torch.float32),
        "loss_chunk_buf": torch.empty((chunk_cap,), device=w_mat.device, dtype=torch.float32),
        "h_safe_buf": torch.empty((chunk_cap, D), device=w_mat.device, dtype=torch.bfloat16),
        "zero_scalar": torch.zeros((), device=w_mat.device, dtype=torch.bfloat16),
        "drow_buf": torch.empty((chunk_cap, V), device=w_mat.device, dtype=torch.float8_e5m2) if inline_bwd else None,
        "dcol_flat": torch.empty((V * chunk_cap,), device=w_mat.device, dtype=torch.float8_e5m2) if inline_bwd else None,
        "hrow_buf": torch.empty((chunk_cap, D), device=w_mat.device, dtype=torch.float8_e4m3fn) if (fp8_fwd or use_sm120_ce_fwd) else None,
        "hcol_flat": torch.empty((D * chunk_cap,), device=w_mat.device, dtype=torch.float8_e4m3fn) if (fp8_fwd or use_sm120_ce_fwd or (inline_bwd and (not use_sm120_ce or need_dw))) else None,
        "dh_pad_buf": torch.empty((chunk_cap, D), device=w_mat.device, dtype=torch.bfloat16) if alloc_dh_pad else None,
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
    sm120_ce: dict[str, Any] | None = None,
):
    N, D = h_flat.shape
    V = w_t.shape[1]
    use_sm120_ce = bool(sm120_ce is not None and sm120_ce.get("bwd_enabled", False) and not fp8_fwd)
    use_sm120_ce_fwd = bool(sm120_ce is not None and sm120_ce.get("fwd_enabled", False) and not fp8_fwd)
    Q_E5M2_CONST = SM120_CE_E5M2_Q_SCALE if use_sm120_ce else 16384.0
    H_E4M3_MAX = SM120_CE_E4M3_MAX_VAL if use_sm120_ce else 448.0
    if use_sm120_ce_fwd:
        assert sm120_ce is not None
        H_E4M3_MAX = min(H_E4M3_MAX, float(sm120_ce["fwd_max_val"]))
    pad_align = 64 if (use_sm120_ce or use_sm120_ce_fwd) else 16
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
        d_sc_inv = (head_scale * inv_q_const).view(1).to(torch.float32).contiguous()
    else:
        d_sc_inv = torch.full((1,), float(head_scale) * inv_q_const, device=h_flat.device, dtype=torch.float32)

    for start in range(0, N, chunk_cap):
        end = min(start + chunk_cap, N)
        m = end - start
        m_pad = ((m + pad_align - 1) // pad_align) * pad_align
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

        need_h_quant = bool(
            fp8_fwd or use_sm120_ce_fwd or (inline_bwd and (not use_sm120_ce or need_dw))
        )
        hrow_c = None
        hcol_c = None
        h_sc_inv = None
        if need_h_quant:
            assert hcol_flat is not None
            h_amax = h_safe_c.abs().amax().clamp_min(1e-12).to(torch.float32)
            h_sc = (H_E4M3_MAX / h_amax).view(1).contiguous()
            h_sc_inv = (h_amax / H_E4M3_MAX).view(1).contiguous()
            hrow_c = hrow_buf[:m_pad] if ((fp8_fwd or use_sm120_ce_fwd) and hrow_buf is not None) else None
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
                MAX_VAL=H_E4M3_MAX,
                num_warps=4,
                num_stages=1,
            )
            if not use_sm120_ce and h_q is not None:
                h_fp8 = _wrap_fp8_ce_storage(
                    hrow_c if fp8_fwd else None,
                    hcol_c,
                    h_q,
                    h_sc_inv,
                    _te_tex.DType.kFloat8E4M3,
                )
            else:
                h_fp8 = None
        else:
            h_fp8 = None

        if use_sm120_ce_fwd:
            assert sm120_ce is not None and hrow_c is not None and h_sc_inv is not None
            fwd_cfg = sm120_ce["fwd_cfg"]
            fwd_eff_mode = int(sm120_ce.get("fwd_eff_mode", fwd_cfg.mode))
            fwd_mode_src = str(sm120_ce.get("fwd_mode_src", "base"))
            w_row = sm120_ce["w_row"]
            w_row_sc_inv = sm120_ce["w_row_scale_inv"]
            logits_pad = logits_buf[:m_pad]
            tile_fwd = _select_sm120_ce_tile(m_pad, V, D, tile_pref=fwd_cfg.tile_pref)
            fp8_sm120_gemm_tn_devscale(
                hrow_c,
                w_row,
                h_sc_inv,
                w_row_sc_inv,
                out=logits_pad,
                mode=fwd_eff_mode,
                tile=tile_fwd,
                out_dtype=torch.bfloat16,
                accumulate=False,
                a_e5m2=False,
                b_e5m2=False,
            )
            logits_c = logits_pad[:m]
            _FUSED_CHUNKED_CE_STATS["sm120_fp8_fwd_hits"] += 1
            record_sm120_fp8_gemm_hit(
                "TN", tile_fwd, e5m2=False, tag="ce_fwd_hits", mode=fwd_eff_mode, recovery_src=fwd_mode_src
            )
        elif fp8_fwd:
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
            assert drow_buf is not None and dcol_flat is not None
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

            if use_sm120_ce:
                assert sm120_ce is not None
                sm_cfg = sm120_ce["cfg"]
                ce_dg_mode, ce_dg_src = resolve_sm120_fp8_effective_mode(
                    "NN", base_mode=sm_cfg.mode_for_layout("NN")
                )
                ce_wg_mode, ce_wg_src = resolve_sm120_fp8_effective_mode(
                    "NT", base_mode=sm_cfg.mode_for_layout("NT")
                )
                if d_hidden is not None:
                    w_col = sm120_ce["w_col"]
                    w_sc_inv = sm120_ce["w_scale_inv"]
                    assert w_col is not None and w_sc_inv is not None
                    tile_dg = _select_sm120_ce_tile(m_pad, D, V, tile_pref=sm_cfg.tile_pref)
                    if m == m_pad:
                        fp8_sm120_gemm_tn_devscale(
                            drow_c,
                            w_col,
                            d_sc_inv,
                            w_sc_inv,
                            out=d_hidden[start:end],
                            mode=ce_dg_mode,
                            tile=tile_dg,
                            out_dtype=torch.bfloat16,
                            accumulate=False,
                            a_e5m2=True,
                            b_e5m2=False,
                        )
                    else:
                        assert dh_pad_buf is not None
                        out_pad = dh_pad_buf[:m_pad]
                        fp8_sm120_gemm_tn_devscale(
                            drow_c,
                            w_col,
                            d_sc_inv,
                            w_sc_inv,
                            out=out_pad,
                            mode=ce_dg_mode,
                            tile=tile_dg,
                            out_dtype=torch.bfloat16,
                            accumulate=False,
                            a_e5m2=True,
                            b_e5m2=False,
                        )
                        d_hidden[start:end].copy_(out_pad[:m])
                    _FUSED_CHUNKED_CE_STATS["sm120_fp8_dgrad_hits"] += 1
                    record_sm120_fp8_gemm_hit(
                        "NN", tile_dg, e5m2=True, tag="ce_dgrad_hits", mode=ce_dg_mode, recovery_src=ce_dg_src
                    )

                if d_weight is not None:
                    assert hcol_c is not None and h_sc_inv is not None
                    acc = bool(d_weight_accum_into_existing or start > 0)
                    tile_wg = _select_sm120_ce_tile(V, D, m_pad, tile_pref=sm_cfg.tile_pref)
                    fp8_sm120_gemm_tn_devscale(
                        dcol_c,
                        hcol_c,
                        d_sc_inv,
                        h_sc_inv,
                        out=d_weight,
                        mode=ce_wg_mode,
                        tile=tile_wg,
                        out_dtype=torch.bfloat16,
                        accumulate=acc,
                        a_e5m2=True,
                        b_e5m2=False,
                    )
                    _FUSED_CHUNKED_CE_STATS["sm120_fp8_wgrad_hits"] += 1
                    record_sm120_fp8_gemm_hit(
                        "NT", tile_wg, e5m2=True, tag="ce_wgrad_hits", mode=ce_wg_mode, recovery_src=ce_wg_src
                    )
            else:
                assert g_q is not None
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


