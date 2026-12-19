"""Active MLA Landmark configuration resolvers and detached compressed-history helpers.

Extracted from legacy ``speed/landmark/triton_split.py``, ``speed/landmark/hisa_training.py``,
and ``speed/mla/sparse_landmark.py`` when those superseded stacks removed from main (preserved on git branch ``archive``).
"""

from __future__ import annotations

import os
import re
from typing import Any

import torch

try:
    import triton
except ImportError:
    triton = None  # type: ignore[assignment]


def _parse_dkdv_override(spec: str) -> tuple[int, int, int] | None:
    s = (spec or "").strip().lower()
    if s in ("", "auto"):
        return None
    parts = s.split("_")
    if len(parts) != 3:
        raise ValueError(f"MLA_DKDV_CONFIG must be auto or QT_WARPS_STAGES (e.g. 32_4_2), got {spec!r}")
    qt, warps, stages = int(parts[0]), int(parts[1]), int(parts[2])
    if qt not in (32, 64) or warps not in (4, 8) or stages not in (1, 2, 3):
        raise ValueError(f"Invalid MLA_DKDV_CONFIG tuple: {(qt, warps, stages)}")
    return (qt, warps, stages)


def _triton_version_tuple() -> tuple[int, int]:
    """Return runtime (major, minor) Triton version tuple, failing safe to (99, 0)."""
    if triton is None:
        return (99, 0)
    try:
        m = re.match(r"^\s*(\d+)\.(\d+)", str(getattr(triton, "__version__", "")))
        if not m:
            return (99, 0)
        return (int(m.group(1)), int(m.group(2)))
    except Exception:
        return (99, 0)


def _cuda_major(device: torch.device | None) -> int:
    if device is None or getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.get_device_capability(device)[0])


def _resolve_dkdv_default_cfg(
    device: torch.device | None,
    *,
    cc_major: int | None = None,
    triton_version: tuple[int, int] | None = None,
) -> tuple[int, int, int]:
    override = _parse_dkdv_override(os.environ.get("MLA_DKDV_CONFIG", "auto"))
    if override is not None:
        cfg = override
    else:
        major = _cuda_major(device) if cc_major is None else int(cc_major)
        tver = _triton_version_tuple() if triton_version is None else (int(triton_version[0]), int(triton_version[1]))
        # On pinned Triton 3.6.0 (and <=3.6), QT=64 W=4 S=2 eliminates the 2x
        # warp-replicated HMMA bug on QT=32 (paired with HOIST_DP=True -> REG=220 / STACK=0B / 0 spills).
        if major >= 8 and tver <= (3, 6):
            cfg = (64, 4, 2)
        else:
            cfg = (32, 4, 2)
    req_raw = os.environ.get("MLA_REQUIRE_DKDV_QT64", "0").strip().lower()
    if req_raw not in ("0", "1"):
        raise ValueError(f"MLA_REQUIRE_DKDV_QT64 must be 0|1, got {req_raw!r}")
    if req_raw == "1" and cfg[0] != 64:
        raise RuntimeError(
            f"MLA_REQUIRE_DKDV_QT64=1 but resolved dKdV config is QT={cfg[0]} W={cfg[1]} S={cfg[2]} "
            f"(MLA_DKDV_CONFIG={os.environ.get('MLA_DKDV_CONFIG', 'auto')!r}, triton={triton_version or _triton_version_tuple()})"
        )
    return cfg


def _resolve_dkdv_hoist_dp(
    device: torch.device | None,
    qt: int,
    *,
    cc_major: int | None = None,
    triton_version: tuple[int, int] | None = None,
) -> bool:
    raw = os.environ.get("MLA_DKDV_HOIST_DP", "auto").strip().lower()
    if raw in ("1", "true"):
        return int(qt) == 64
    if raw in ("0", "false"):
        return False
    if raw != "auto":
        raise ValueError(f"MLA_DKDV_HOIST_DP must be auto|0|1, got {raw!r}")
    major = _cuda_major(device) if cc_major is None else int(cc_major)
    tver = _triton_version_tuple() if triton_version is None else (int(triton_version[0]), int(triton_version[1]))
    # Empirical RTX 5090 (sm_120a, pinned Triton 3.6.0) cuobjdump + isolated probe:
    # HOIST_DP=True gives REG=220, STACK=0B, 0 spills (~4.7% faster dKdV, ~9.7 ms/step E2E),
    # whereas HOIST_DP=False hits REG=255, STACK=16B, 4 spills.
    return int(qt) == 64 and major >= 8 and tver <= (3, 6)


def _retain_detached_compressed_mla_tail(
    prefix_compressed_kv,
    prefix_k_rope,
    current_compressed_kv,
    current_k_rope,
    *,
    max_history_tokens: int,
):
    """Retain compressed detached MLA history for the next logical chunk."""
    max_history_tokens = int(max_history_tokens)
    if max_history_tokens < 0:
        raise ValueError("max_history_tokens must be non-negative")
    current_compressed_kv = current_compressed_kv.detach()
    current_k_rope = current_k_rope.detach()
    if prefix_compressed_kv is not None:
        if prefix_k_rope is None:
            raise ValueError("compressed MLA history requires k_rope")
        if prefix_compressed_kv.shape[:1] != current_compressed_kv.shape[:1]:
            raise ValueError("compressed MLA history batch geometry changed")
        if prefix_compressed_kv.shape[-1] != current_compressed_kv.shape[-1]:
            raise ValueError("compressed MLA latent rank changed")
        if (
            prefix_k_rope.shape[0] != current_k_rope.shape[0]
            or prefix_k_rope.shape[-2:] != current_k_rope.shape[-2:]
        ):
            raise ValueError("compressed MLA RoPE geometry changed")
    if max_history_tokens == 0:
        return {
            "compressed_kv": current_compressed_kv[:, :0].detach(),
            "k_rope": current_k_rope[:, :0].detach(),
        }
    cur_len = current_compressed_kv.size(1)
    if cur_len >= max_history_tokens:
        return {
            "compressed_kv": current_compressed_kv[:, -max_history_tokens:].contiguous().detach(),
            "k_rope": current_k_rope[:, -max_history_tokens:].contiguous().detach(),
        }
    if prefix_compressed_kv is None:
        combined_c = current_compressed_kv
        combined_r = current_k_rope
    else:
        keep_prefix = max_history_tokens - cur_len
        if prefix_compressed_kv.size(1) > keep_prefix:
            prefix_c = prefix_compressed_kv[:, -keep_prefix:].detach()
            prefix_r = prefix_k_rope[:, -keep_prefix:].detach()
        else:
            prefix_c = prefix_compressed_kv.detach()
            prefix_r = prefix_k_rope.detach()
        combined_c = torch.cat((prefix_c, current_compressed_kv), dim=1)
        combined_r = torch.cat((prefix_r, current_k_rope), dim=1)
    return {
        "compressed_kv": combined_c.contiguous().detach(),
        "k_rope": combined_r.contiguous().detach(),
    }


def _hisa_token_prune_active(
    hisa_enabled: bool,
    hisa_block_top_m: int,
    hisa_token_top_k: int,
    landmark_block_size: int,
) -> bool:
    """True only when HISA fine-grained token pruning is requested."""
    return bool(hisa_enabled) and (
        0 < int(hisa_token_top_k) < int(hisa_block_top_m) * (int(landmark_block_size) - 1)
    )


hisa_token_prune_active = _hisa_token_prune_active


def _effective_remote_top_m(
    hisa_enabled: bool,
    hisa_block_top_m: int,
    remote_top_m: int,
) -> int:
    return int(hisa_block_top_m) if bool(hisa_enabled) else int(remote_top_m)


effective_remote_top_m = _effective_remote_top_m


def validate_hisa_config(config: Any) -> None:
    """Validate coarse-block remote routing constraints (fine token pruning is archived)."""
    if not bool(getattr(config, "hisa_enabled", False)):
        return
    if not config.landmark_enabled or config.landmark_backend != "triton" or not config.mla_use_nope:
        raise RuntimeError("HISA requires Triton NoPE Landmark attention")
    if config.logical_context_size <= config.block_size or config.landmark_remote_top_m <= 0:
        raise RuntimeError("HISA requires detached logical history and sparse remote mode")
    if (
        config.landmark_block_size != 64
        or config.mla_qk_nope_head_dim + config.mla_qk_rope_head_dim != 64
        or config.mla_v_head_dim != 64
    ):
        raise RuntimeError("HISA supports block64 and Q/K/V head dimension64")
    if config.landmark_remote_route_tile not in (16, 32, 64) or config.block_size % config.landmark_remote_route_tile:
        raise RuntimeError("HISA route tile must be 16,32,64 and divide physical length")
    if config.hisa_block_top_m not in (16, 32, 64) or config.hisa_block_top_m > config.block_size // 64:
        raise RuntimeError("HISA coarse block budget must be 16,32,64 and fit first prefix")
    if int(config.hisa_token_top_k) != 0:
        raise RuntimeError(
            "Fine-grained HISA token pruning (HISA_TOKEN_TOP_K > 0) is archived under "
            "archive/landmark_mla_legacy/; set HISA_TOKEN_TOP_K=0 for coarse block routing"
        )
    if os.environ.get("LANDMARK_BWD_IMPL", "split").lower() != "split":
        raise RuntimeError("HISA requires split backward")
    if os.environ.get("USE_TORCH_COMPILE", "0") == "1" or os.environ.get("CUDA_GRAPH_MODEL", "0") == "1":
        raise RuntimeError("HISA logical state requires eager execution")


__all__ = [
    "_cuda_major",
    "_effective_remote_top_m",
    "_hisa_token_prune_active",
    "_parse_dkdv_override",
    "_resolve_dkdv_default_cfg",
    "_resolve_dkdv_hoist_dp",
    "_retain_detached_compressed_mla_tail",
    "_triton_version_tuple",
    "effective_remote_top_m",
    "hisa_token_prune_active",
    "validate_hisa_config",
]
