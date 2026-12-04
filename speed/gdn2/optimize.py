"""GDN-2 optimization installer: imports native parameters/functions and applies Triton/FLA/TE."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from .native import GDN2Attention
from .triton.chunk_gdn2 import FLA_GDN2_IMPORT_ERROR, USE_FLA_GDN2
from .triton.frontend_fusion import fuse_gdn2_frontend
from .triton.gdn2_core import get_gdn2_core_stats, install_chunk_gdn2_core
from .triton.output_fusion import FUSION_AVAILABLE as _GDN2_OUT_NORM_AVAILABLE
from .triton.output_fusion import install_fused_gdn2_output_norm


def get_gdn2_runtime_stats(reset: bool = False) -> dict[str, int]:
    return get_gdn2_core_stats(reset=reset)


def _resolve_gdn2_disable_internal_recompute(
    policy: str,
    *,
    is_mtp: bool,
    outer_checkpoint_active: bool,
    device: torch.device | None,
) -> bool:
    p = str(policy or "auto").strip().lower()
    if p in ("1", "true", "yes"):
        return True
    if p in ("0", "false", "no"):
        return False
    if p != "auto":
        raise RuntimeError(f"GDN2_DISABLE_INTERNAL_RECOMPUTE must be auto|0|1, got {policy!r}")
    if is_mtp and not outer_checkpoint_active:
        return True
    if outer_checkpoint_active:
        return False
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_properties(device).total_memory >= (64 << 30)
    return False


def _validate_gdn2_precision_policies(config: Any) -> tuple[bool, str, str, str]:
    fp8_enabled = bool(getattr(config, "fp8_enabled", False))
    decay = str(getattr(config, "gdn2_decay_precision", "bf16")).lower()
    bw = str(getattr(config, "gdn2_bw_precision", "fp8")).lower()
    out_gate = str(getattr(config, "gdn2_out_gate_precision", "fp8")).lower()
    if decay not in ("bf16", "fp8"):
        raise RuntimeError(f"GDN2_DECAY_PRECISION must be bf16|fp8, got {decay!r}")
    if bw not in ("bf16", "fp8"):
        raise RuntimeError(f"GDN2_BW_PRECISION must be bf16|fp8, got {bw!r}")
    if out_gate not in ("bf16", "fp8"):
        raise RuntimeError(f"GDN2_OUT_GATE_PRECISION must be bf16|fp8, got {out_gate!r}")
    return fp8_enabled, decay, bw, out_gate


def _iter_gdn2_with_blocks(root: nn.Module) -> list[tuple[nn.Module | None, GDN2Attention]]:
    if isinstance(root, GDN2Attention):
        return [(None, root)]
    found: list[tuple[nn.Module | None, GDN2Attention]] = []
    seen: set[int] = set()
    for _, mod in root.named_modules():
        attn = getattr(mod, "attn", None)
        if isinstance(attn, GDN2Attention) and id(attn) not in seen:
            seen.add(id(attn))
            found.append((mod, attn))
    for _, mod in root.named_modules():
        if isinstance(mod, GDN2Attention) and id(mod) not in seen:
            seen.add(id(mod))
            found.append((None, mod))
    return found


def install_gdn2_optimizations(root: nn.Module, config: Any) -> dict[str, Any]:
    """Install GDN-2 frontend fusion, FLA chunk core, Triton gated norm, and recompute policy."""
    fp8_enabled, decay_prec, bw_prec, out_gate_prec = _validate_gdn2_precision_policies(config)
    want_fused = bool(getattr(config, "gdn2_fused", False))
    want_fuse_in_norm = bool(getattr(config, "gdn2_fuse_in_norm", False))
    n_layer = int(getattr(config, "n_layer", 0))
    internal_recompute_policy = str(getattr(config, "gdn2_disable_internal_recompute", "auto")).lower()

    pairs = _iter_gdn2_with_blocks(root)
    if not pairs:
        return {"gdn2_layers": 0, "fused_frontends": 0, "fused_in_norm": 0, "fla_core": 0, "fused_out_norm": 0}

    fused_frontends = 0
    fused_in_norm = 0
    for block, attn in pairs:
        attn.fp8_enabled = fp8_enabled
        attn.decay_precision = decay_prec
        attn.bw_precision = bw_prec
        attn.out_gate_precision = out_gate_prec
        is_mtp = n_layer > 0 and attn.layer_idx >= n_layer

        if want_fused and not attn.fused:
            split_decay = bool(fp8_enabled and decay_prec == "bf16")
            split_bw = bool(fp8_enabled and bw_prec == "bf16")
            in_norm = getattr(block, "ln_1", None) if block is not None else None
            do_fuse_in_norm = bool(want_fuse_in_norm and not is_mtp and in_norm is not None)
            fuse_gdn2_frontend(
                attn,
                split_decay=split_decay,
                split_bw=split_bw,
                fuse_in_norm=do_fuse_in_norm,
                in_norm=in_norm,
            )
            fused_frontends += 1
            if attn.fuses_in_norm and block is not None:
                block.ln_1 = nn.Identity()
                block.attn_fuses_norm = True
                fused_in_norm += 1

        outer_ckpt = (
            bool(getattr(config, "mtp_checkpoint_block", False))
            if is_mtp
            else (
                str(getattr(config, "activation_checkpoint_mode", "block")).lower() != "off"
                and bool(getattr(config, "kda_block_checkpoint", True))
            )
        )
        attn_device = attn.o_proj.weight.device
        attn.disable_internal_recompute = _resolve_gdn2_disable_internal_recompute(
            internal_recompute_policy,
            is_mtp=is_mtp,
            outer_checkpoint_active=outer_ckpt,
            device=attn_device,
        )

    fla_core_installed = 0
    if USE_FLA_GDN2:
        fla_core_installed = install_chunk_gdn2_core(root, fuse_gate=True, inference_only=False)
    elif os.environ.get("GDN2_REQUIRE_FLA", "0") == "1":
        raise RuntimeError(
            f"GDN2_REQUIRE_FLA=1 but fla-core GDN-2 kernels are unavailable: {FLA_GDN2_IMPORT_ERROR}"
        )

    fused_out_norm = 0
    if _GDN2_OUT_NORM_AVAILABLE:
        fused_out_norm = install_fused_gdn2_output_norm(root)

    return {
        "gdn2_layers": len(pairs),
        "fused_frontends": fused_frontends,
        "fused_in_norm": fused_in_norm,
        "fla_core": fla_core_installed,
        "fused_out_norm": fused_out_norm,
    }
