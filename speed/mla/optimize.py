"""MLA optimization installer: wires the fused BSHD NoPE Landmark pipeline + in_norm fusion."""

from __future__ import annotations

import os
import types
from typing import Any

import torch
import torch.nn as nn

from speed.rmsnorm import install_rmsnorm_optimizations

from .config import validate_hisa_config
from .fused_pipeline import (
    run_fused_mla_forward,
    run_fused_mla_logical_chunk,
)
from .gating import project_gated_output
from .native import NativeMLASelfAttention


def resolve_mla_recompute_prefix(
    policy: str = "auto",
    device: torch.device | None = None,
    *,
    prefix_bytes: int | None = None,
    n_mla_layers: int = 1,
) -> bool:
    """Resolve whether backward should recompute detached MLA prefix expansion."""
    p = str(policy or "auto").strip().lower()
    if p in ("1", "true", "yes"):
        return True
    if p in ("0", "false", "no"):
        return False
    if p != "auto":
        raise RuntimeError(f"MLA_RECOMPUTE_PREFIX must be auto|0|1, got {policy!r}")
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
        if total_mem >= (40 << 30):
            return False
        if prefix_bytes is not None and total_mem >= (20 << 30):
            total_prefix = max(1, int(n_mla_layers)) * int(prefix_bytes)
            return total_prefix > int(0.05 * total_mem)
    return True


def _opt_project_gated_output(self: NativeMLASelfAttention, y, gate_score, *, do_handoff=None):
    return project_gated_output(
        y,
        gate_score if self.gated_attention_enabled else None,
        self.o_proj,
        granularity=self.gated_attention_granularity,
        head_specific=self.gated_attention_head_specific,
        activation=self.gated_attention_activation,
        n_head=self.n_head,
        v_head_dim=self.v_head_dim,
        fuse_gate_o_proj=self.fuse_gate_o_proj,
        do_handoff=do_handoff,
    )


def _opt_fused_pipeline_forward(self: NativeMLASelfAttention, x):
    return run_fused_mla_forward(self, x)


def _opt_fused_pipeline_logical(self: NativeMLASelfAttention, x, memory=None, max_history_tokens=0):
    return run_fused_mla_logical_chunk(self, x, memory=memory, max_history_tokens=max_history_tokens)


def _iter_mla_with_blocks(root: nn.Module) -> list[tuple[nn.Module | None, NativeMLASelfAttention]]:
    if isinstance(root, NativeMLASelfAttention):
        return [(None, root)]
    found: list[tuple[nn.Module | None, NativeMLASelfAttention]] = []
    seen: set[int] = set()
    for _, mod in root.named_modules():
        attn = getattr(mod, "attn", None)
        if isinstance(attn, NativeMLASelfAttention) and id(attn) not in seen:
            seen.add(id(attn))
            found.append((mod, attn))
    for _, mod in root.named_modules():
        if isinstance(mod, NativeMLASelfAttention) and id(mod) not in seen:
            seen.add(id(mod))
            found.append((None, mod))
    return found


def _resolve_mla_fuse_in_norm() -> bool:
    raw = os.environ.get("MLA_FUSE_IN_NORM", "auto").strip().lower()
    if raw in ("auto", "1"):
        return True
    if raw == "0":
        return False
    raise RuntimeError(f"MLA_FUSE_IN_NORM must be auto|0|1, got {raw!r}")


def install_mla_optimizations(root: nn.Module, config: Any) -> dict[str, Any]:
    """Install RMSNorm, gated output projection, and fused BSHD Landmark MLA pipeline."""
    pairs = _iter_mla_with_blocks(root)
    if not pairs:
        return {
            "mla_layers": 0,
            "rmsnorm_upgraded": 0,
            "unified": False,
            "fused_pipeline": False,
            "fused_in_norm": 0,
        }

    if bool(getattr(config, "hisa_enabled", False)):
        validate_hisa_config(config)

    if os.environ.get("LANDMARK_MLA_UNIFIED", "0") == "1":
        raise RuntimeError(
            "LANDMARK_MLA_UNIFIED=1 is removed from main (preserved on git branch 'archive' under archive/landmark_mla_legacy/; "
            "use MLA_FUSED_PIPELINE=1."
        )

    fuse_rmsnorm = bool(getattr(config, "fuse_rmsnorm", True))
    recompute_policy = str(getattr(config, "mla_recompute_prefix", "auto")).lower()
    use_fused_pipeline = os.environ.get("MLA_FUSED_PIPELINE", "1") == "1"
    want_fuse_in_norm = use_fused_pipeline and _resolve_mla_fuse_in_norm()

    rmsnorm_upgraded = 0
    fused_in_norm = 0
    fused_pipeline_layers = 0
    umolt_mla_layers = 0
    for block, attn in pairs:
        rmsnorm_upgraded += install_rmsnorm_optimizations(attn, fuse_rmsnorm=fuse_rmsnorm)
        attn.recompute_prefix_policy = recompute_policy
        attn._total_mla_layers = len(pairs)
        attn._project_gated_output = types.MethodType(_opt_project_gated_output, attn)
        is_umolt_mla = getattr(attn, "umolt_role", "none") != "none"
        if is_umolt_mla:
            umolt_mla_layers += 1
        elif use_fused_pipeline:
            attn.forward = types.MethodType(_opt_fused_pipeline_forward, attn)
            attn.forward_logical_chunk = types.MethodType(_opt_fused_pipeline_logical, attn)
            fused_pipeline_layers += 1

        if (
            want_fuse_in_norm
            and block is not None
            and not bool(getattr(block, "is_mtp_block", False))
        ):
            ln_1 = getattr(block, "ln_1", None)
            base_norm_ok = (
                attn.q_rank > 0
                and ln_1 is not None
                and not isinstance(ln_1, nn.Identity)
                and hasattr(ln_1, "weight")
                and hasattr(ln_1, "eps")
                and not bool(getattr(ln_1, "zero_centered_gamma", False))
            )
            can_fuse_norm = (
                base_norm_ok
                if is_umolt_mla
                else (base_norm_ok and attn.landmark_enabled and attn.use_nope)
            )
            if can_fuse_norm:
                # 1-tuple holder avoids registering block.ln_1 as a duplicate submodule (state_dict invariant!)
                attn._in_norm_holder = (ln_1,)
                block.attn_fuses_norm = True
                fused_in_norm += 1
        elif block is not None and getattr(attn, "_in_norm_holder", None) is not None:
            attn._in_norm_holder = None
            block.attn_fuses_norm = False

    return {
        "mla_layers": len(pairs),
        "rmsnorm_upgraded": rmsnorm_upgraded,
        "unified": False,
        "fused_pipeline": bool(fused_pipeline_layers > 0),
        "fused_pipeline_layers": fused_pipeline_layers,
        "umolt_mla_layers": umolt_mla_layers,
        "recompute_prefix_policy": recompute_policy,
        "fused_in_norm": fused_in_norm,
    }
