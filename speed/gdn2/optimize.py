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


def _gdn2_internal_retain_bytes_per_layer(
    *,
    seq_len: int = 8192,
    num_heads: int = 20,
    head_dim: int = 128,
) -> int:
    """Estimated extra VRAM per uncheckpointed GDN-2 layer to retain internal intermediates.

    Covers g_cumsum (FP32) + w_wy, u_wy, qg, kg, v_new (BF16) + chunk states h (BF16)
    ~= 360 MiB/layer at T=8192, H=20, D=128.
    """
    nt = max(1, (int(seq_len) + 63) // 64)
    return (
        14 * int(seq_len) * int(num_heads) * int(head_dim)
        + 2 * nt * int(num_heads) * int(head_dim) * int(head_dim)
    )


def _resolve_gdn2_disable_internal_recompute(
    policy: str,
    *,
    is_mtp: bool,
    outer_checkpoint_active: bool,
    device: torch.device | None,
    unckpt_trunk_layers: int = 0,
    unckpt_trunk_rank: int = 0,
    seq_len: int = 8192,
    num_heads: int = 20,
    head_dim: int = 128,
    total_vram_bytes: int | None = None,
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
    total_mem = total_vram_bytes
    if total_mem is None and device is not None and device.type == "cuda" and torch.cuda.is_available():
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    if total_mem is not None:
        total_mem = int(total_mem)
        if total_mem >= (64 << 30):
            return True
        # Retain GDN-2 internal intermediates (~360 MiB/layer at T=8192, H=20, D=128)
        # on uncheckpointed trunk layers within a conservative 15% device VRAM cap
        # (<=3.30 GiB on L4 22G covering all 6 unckpt 8L layers; <=4.80 GiB on RTX 5090
        # 32G covering all 12 stride=2 32L layers). If more uncheckpointed layers exist
        # than fit the cap, greedily retain the first `max_retain` layers rather than
        # dropping all of them to internal recompute.
        if total_mem >= (20 << 30) and unckpt_trunk_layers > 0:
            bytes_per_layer = _gdn2_internal_retain_bytes_per_layer(
                seq_len=seq_len, num_heads=num_heads, head_dim=head_dim
            )
            budget = int(0.15 * total_mem)
            max_retain = budget // max(1, bytes_per_layer)
            if int(unckpt_trunk_rank) < max_retain:
                return True
    return False


def _validate_gdn2_precision_policies(config: Any) -> tuple[bool, str, str, str]:
    fp8_enabled = bool(getattr(config, "fp8_enabled", False))
    decay = str(getattr(config, "gdn2_decay_precision", "bf16")).lower()
    bw = str(getattr(config, "gdn2_bw_precision", "fp8")).lower()
    out_gate = str(getattr(config, "gdn2_out_gate_precision", "bf16")).lower()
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

    # First determine per-layer outer checkpoint topology so VRAM-aware
    # internal-recompute policy knows the exact number of uncheckpointed trunk layers.
    # A bare standalone GDN2Attention (block is None) has no outer Block checkpoint wrapper.
    def _layer_outer_ckpt(block: nn.Module | None, is_mtp: bool) -> bool:
        if block is None and isinstance(root, GDN2Attention):
            return False
        if is_mtp:
            return bool(getattr(config, "mtp_checkpoint_block", False))
        if block is not None and hasattr(block, "is_linear_attn_checkpointed"):
            return bool(block.is_linear_attn_checkpointed())
        return (
            str(getattr(config, "activation_checkpoint_mode", "block")).lower() not in ("off", "none", "false", "0")
            and bool(getattr(config, "kda_block_checkpoint", True))
        )

    layer_outer_flags = [
        _layer_outer_ckpt(block, n_layer > 0 and attn.layer_idx >= n_layer)
        for block, attn in pairs
    ]
    unckpt_trunk_layers = sum(
        1
        for (block, attn), is_ckpt in zip(pairs, layer_outer_flags)
        if not (n_layer > 0 and attn.layer_idx >= n_layer) and not is_ckpt
    )
    seq_len_est = int(getattr(config, "block_size", 8192))

    fused_frontends = 0
    fused_in_norm = 0
    ckpt_layers = 0
    unckpt_layers = 0
    direct_retain_layers = 0
    lowrank_gate_recompute_layers = 0
    unckpt_trunk_rank = 0
    trunk_ordinal = 0
    tier_counts: dict[str, int] = {"none": 0, "h_only": 0, "core": 0, "outer_ckpt": 0}
    total_trunk_gdn2 = sum(1 for _, a in pairs if not (n_layer > 0 and a.layer_idx >= n_layer))
    per_layer_modes = getattr(config, "gdn2_internal_recompute_modes", None)
    if per_layer_modes is not None and len(per_layer_modes) != total_trunk_gdn2:
        per_layer_modes = None
    mtp_mode_cfg = getattr(config, "mtp_gdn2_internal_recompute_mode", None)
    lr_policy = str(getattr(config, "gdn2_recompute_lowrank_gates", "auto") or "auto").strip().lower()
    if lr_policy not in ("auto", "0", "1", "false", "true", "no", "yes"):
        raise RuntimeError(
            f"GDN2_RECOMPUTE_LOWRANK_GATES must be auto|0|1, got {lr_policy!r}"
        )
    plan_lr = bool(getattr(config, "gdn2_recompute_lowrank_gates_active", False))
    global_int_mode = str(getattr(config, "gdn2_internal_recompute_mode", "auto") or "auto").strip().lower()
    if global_int_mode not in ("auto", "none", "h_only", "core"):
        raise RuntimeError(
            f"GDN2_INTERNAL_RECOMPUTE_MODE must be auto|none|h_only|core, got {global_int_mode!r}"
        )

    for (block, attn), outer_ckpt in zip(pairs, layer_outer_flags):
        attn.fp8_enabled = fp8_enabled
        attn.decay_precision = decay_prec
        attn.bw_precision = bw_prec
        attn.out_gate_precision = out_gate_prec
        is_mtp = n_layer > 0 and attn.layer_idx >= n_layer

        if want_fused and not attn.fused:
            split_decay = bool(fp8_enabled and decay_prec == "bf16")
            split_bw = bool(fp8_enabled and bw_prec == "bf16")
            split_te_outputs = bool(
                fp8_enabled and os.environ.get("GDN2_FP8_SPLIT_IN_PROJ", "1") == "1"
            )
            if split_te_outputs and int(getattr(attn, "bw_rank", 0) or 0) > 0:
                split_bw = False
            in_norm = getattr(block, "ln_1", None) if block is not None else None
            do_fuse_in_norm = bool(want_fuse_in_norm and not is_mtp and in_norm is not None)
            fuse_gdn2_frontend(
                attn,
                split_decay=split_decay,
                split_bw=split_bw,
                split_te_outputs=split_te_outputs,
                fuse_in_norm=do_fuse_in_norm,
                in_norm=in_norm,
            )
            fused_frontends += 1
            if attn.fuses_in_norm and block is not None:
                block.ln_1 = nn.Identity()
                block.attn_fuses_norm = True
                fused_in_norm += 1

        attn_device = attn.o_proj.weight.device
        cur_rank = unckpt_trunk_rank if (not is_mtp and not outer_ckpt) else 0
        if outer_ckpt:
            resolved_mode = "core"
        elif global_int_mode != "auto":
            resolved_mode = global_int_mode
        elif internal_recompute_policy in ("1", "true", "yes"):
            resolved_mode = "none"
        elif internal_recompute_policy in ("0", "false", "no"):
            resolved_mode = "core"
        elif is_mtp and mtp_mode_cfg in ("none", "h_only", "core"):
            resolved_mode = str(mtp_mode_cfg)
        elif not is_mtp and per_layer_modes is not None and trunk_ordinal < len(per_layer_modes):
            resolved_mode = str(per_layer_modes[trunk_ordinal])
        else:
            dis_int = _resolve_gdn2_disable_internal_recompute(
                internal_recompute_policy,
                is_mtp=is_mtp,
                outer_checkpoint_active=outer_ckpt,
                device=attn_device,
                unckpt_trunk_layers=unckpt_trunk_layers,
                unckpt_trunk_rank=cur_rank,
                seq_len=seq_len_est,
                num_heads=int(getattr(attn, "num_v_heads", getattr(attn, "num_heads", 20))),
                head_dim=int(getattr(attn, "head_k_dim", 128)),
            )
            resolved_mode = "none" if dis_int else "core"

        attn.internal_recompute_mode = resolved_mode
        attn.disable_internal_recompute = (resolved_mode == "none")
        lr_eligible = (not outer_ckpt) and int(getattr(attn, "bw_rank", 0) or 0) > 0
        if lr_policy in ("1", "true", "yes"):
            attn.recompute_lowrank_gates = bool(lr_eligible)
        elif lr_policy in ("0", "false", "no"):
            attn.recompute_lowrank_gates = False
        else:
            attn.recompute_lowrank_gates = bool(lr_eligible and plan_lr and not is_mtp)
        if attn.recompute_lowrank_gates:
            lowrank_gate_recompute_layers += 1
        if not is_mtp:
            trunk_ordinal += 1
            if outer_ckpt:
                ckpt_layers += 1
                tier_counts["outer_ckpt"] += 1
            else:
                unckpt_layers += 1
                unckpt_trunk_rank += 1
                tier_counts[resolved_mode] = tier_counts.get(resolved_mode, 0) + 1
        if attn.disable_internal_recompute:
            direct_retain_layers += 1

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
        "ckpt_trunk_layers": ckpt_layers,
        "unckpt_trunk_layers": unckpt_layers,
        "direct_retain_layers": direct_retain_layers,
        "lowrank_gate_recompute_layers": lowrank_gate_recompute_layers,
        "internal_recompute_tiers": tier_counts,
    }
