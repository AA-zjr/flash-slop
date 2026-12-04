"""Unified cross-package model optimization installer.

Transforms a canonical pure-PyTorch model (constructed exclusively from native
parameters and function pools) into the configured accelerated training model:
  1. RMSNorm fusion (TE / Triton) via ``speed.rmsnorm``
  2. Trunk/MTP MLP fusion (SM120 NVFP4 or TE LayerNormMLP) via ``speed.nvfp4`` / ``speed.fp8``
  3. Linear attention optimizations (GDN-2 via ``speed.gdn2`` or KDA via ``speed.kda``)
  4. MLA optimizations (Triton RoPE/Pack/Gate, FlashAttn/Landmark/HISA/Unified) via ``speed.mla``
  5. TE FP8 linear conversion + precision contract verification via ``speed.fp8``
  6. Loop2 runtime & checkpoint hooks via ``speed.loop2``
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from speed.fp8 import (
    FusedRMSNormSiLUMLP,
    TE_IMPORT_ERROR,
    USE_TE,
    install_fp8_optimizations,
)
from speed.gdn2 import install_gdn2_optimizations
from speed.kda import install_kda_optimizations, verify_kda_optimizations
from speed.loop2 import _loop_install_runtime, ensure_logical_kda_checkpoint_hooks
from speed.mla import install_mla_optimizations
from speed.nvfp4 import (
    build_sm120_trunk_fp4_mlp,
    verify_sm120_kda_o_fp4_model,
    verify_sm120_kda_qkv_fp4_model,
    verify_sm120_trunk_fp4_model,
)
from speed.rmsnorm import install_rmsnorm_optimizations

OPTIMIZE_SOURCE_FILES: tuple[str, ...] = ("speed/optimize.py",)


def _iter_blocks(model: nn.Module) -> list[nn.Module]:
    blocks: list[nn.Module] = []
    transformer = getattr(model, "transformer", None)
    if transformer is not None and hasattr(transformer, "h"):
        blocks.extend(list(transformer.h))
    mtp_modules = getattr(model, "mtp_modules", None)
    if mtp_modules is not None:
        for mtp in mtp_modules:
            blk = getattr(mtp, "block", None)
            if blk is not None:
                blocks.append(blk)
    return blocks


def install_fused_mlp_optimizations(model: nn.Module, config: Any) -> int:
    """Upgrade canonical (ln_2, Sequential(fc1, SiLU, fc2)) blocks to fused TE / NVFP4 MLP."""
    if not bool(getattr(config, "fused_mlp_enabled", True)):
        return 0
    backend = str(getattr(config, "fused_mlp_backend", "te")).lower()
    if backend != "te":
        raise RuntimeError("FUSED_MLP_BACKEND currently supports only 'te'")
    if not USE_TE or FusedRMSNormSiLUMLP is None:
        raise RuntimeError(
            f"FUSED_MLP=1 requires Transformer Engine LayerNormMLP: {TE_IMPORT_ERROR}"
        )

    include_mtp = bool(getattr(config, "fp8_include_mtp", False))
    upgraded = 0
    for block in _iter_blocks(model):
        is_mtp = bool(getattr(block, "is_mtp_block", False))
        if is_mtp and not include_mtp:
            continue
        if bool(getattr(block, "mlp_fuses_norm", False)):
            continue
        mlp = getattr(block, "mlp", None)
        ln_2 = getattr(block, "ln_2", None)
        if not isinstance(mlp, nn.Sequential) or len(mlp) != 3:
            continue
        fc1, fc2 = mlp[0], mlp[2]
        if not (isinstance(fc1, nn.Linear) and isinstance(fc2, nn.Linear)):
            continue
        ref_w = fc1.weight
        fused_mlp = build_sm120_trunk_fp4_mlp(
            config=config,
            layer_idx=int(block.layer_idx),
            fallback_cls=FusedRMSNormSiLUMLP,
        )
        fused_mlp = fused_mlp.to(device=ref_w.device, dtype=ref_w.dtype)
        with torch.no_grad():
            fused_mlp.copy_from_reference(ln_2, fc1, fc2)
        fused_mlp.train(mlp.training)
        block.ln_2 = nn.Identity()
        block.mlp = fused_mlp
        block.mlp_fuses_norm = True
        upgraded += 1
    return upgraded


def install_model_optimizations(
    model: nn.Module,
    config: Any,
    *,
    post_kda_hook: Callable[[nn.Module, Any], Any] | None = None,
) -> dict[str, Any]:
    """Install all configured cross-package optimizations onto a pure-native model."""
    use_gdn2 = str(getattr(config, "kda_mixer", "kda")).lower() == "gdn2"
    ensure_logical_kda_checkpoint_hooks()

    # 1. RMSNorm fusion (TE / Triton) across trunk, MTP, and MLA norms.
    rmsnorm_upgraded = install_rmsnorm_optimizations(
        model, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True))
    )

    # 2. Fused MLP upgrade (SM120 NVFP4 or TE LayerNormMLP), copying native weights.
    mlp_upgraded = install_fused_mlp_optimizations(model, config)

    # 3. Linear attention optimizations (GDN-2 or KDA + NVFP4 precision adapter).
    if use_gdn2:
        linear_attn_summary = install_gdn2_optimizations(model, config)
    else:
        linear_attn_summary = install_kda_optimizations(model, config, apply_precision=True)
        if callable(post_kda_hook):
            post_kda_hook(model, config)

    verify_sm120_trunk_fp4_model(model, config)
    if not use_gdn2:
        verify_sm120_kda_qkv_fp4_model(model, config)
        verify_sm120_kda_o_fp4_model(model, config)

    # 4. MLA optimizations (Triton RoPE/Pack/Gate, FlashAttn/Landmark/HISA/Unified).
    mla_summary = install_mla_optimizations(model, config)

    # 5. TE FP8 conversion + precision contract verification.
    fp8_summary = install_fp8_optimizations(model, config)

    # 6. Post-FP8 KDA verification & R20 observer re-check when KDA is active.
    kda_precision_summary = None
    if not use_gdn2:
        if callable(post_kda_hook):
            post_kda_hook(model, config)
        kda_precision_summary = verify_kda_optimizations(model, config)

    # 7. Loop2 runtime installation (no-op when loop_steps == 1).
    _loop_install_runtime(model)

    return {
        "rmsnorm_upgraded": rmsnorm_upgraded,
        "mlp_upgraded": mlp_upgraded,
        "linear_attn": linear_attn_summary,
        "mla": mla_summary,
        "fp8": fp8_summary,
        "kda_precision": kda_precision_summary,
    }


__all__ = [
    "OPTIMIZE_SOURCE_FILES",
    "install_fused_mlp_optimizations",
    "install_model_optimizations",
]
