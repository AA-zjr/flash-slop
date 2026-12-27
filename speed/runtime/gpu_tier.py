"""Canonical GPU hardware-tier detection shared by train.py, grad_accum, AutoCP, and bench.py."""

from __future__ import annotations

from dataclasses import dataclass


TIER_RTX_PRO_6000_BLACKWELL = "rtx_pro_6000_blackwell"
TIER_RTX_5090_BLACKWELL = "rtx_5090_blackwell"
TIER_HOPPER_DATACENTER = "hopper_datacenter"
TIER_AMPERE_DATACENTER = "ampere_datacenter"
TIER_ADA_WORKSTATION = "ada_workstation"
TIER_CONSUMER_24G = "consumer_24g"
TIER_ENTRY_16G = "entry_16g"
TIER_GENERIC = "generic"


@dataclass(frozen=True)
class GpuTierProfile:
    """Resolved performance tier and safe hardware-aware defaults for an active GPU."""

    tier: str
    variant: str
    is_sm120: bool
    is_rtx_pro_6000: bool
    is_rtx_5090: bool
    e2e_layers: int
    e2e_seq_len: int
    e2e_logical_chunks: int
    e2e_checkpoint_mode: str
    e2e_prefix_len: int
    recommended_4k_micro_batch: int
    prefer_gpu_fp32_grad_accum: bool


def detect_rtx_pro_6000_variant(
    name: str,
    cc_major: int,
    cc_minor: int,
    sm_count: int,
    vram_gib: float,
) -> str | None:
    """Return ``'workstation' | 'server' | 'max_q'`` for RTX PRO 6000 Blackwell, else ``None``.

    Matches either explicit product strings (``PRO 6000`` / ``6000`` on SM120) or hardware
    fingerprint (``cc == (12, 0)`` with ``vram_gib >= 80.0`` or ``sm_count >= 180``) so
    virtualized/abbreviated PCI names still land in the dedicated 96 GiB SM120 tier.
    """
    u = str(name or "").upper()
    is_cc120 = (int(cc_major) == 12 and int(cc_minor) == 0)
    by_name = ("PRO 6000" in u and int(cc_major) >= 12) or (
        "6000" in u and is_cc120 and "ADA" not in u
    )
    by_hw = is_cc120 and (float(vram_gib) >= 80.0 or int(sm_count) >= 180)
    if not (by_name or by_hw):
        return None
    if "MAX-Q" in u or "MAXQ" in u:
        return "max_q"
    if "SERVER" in u:
        return "server"
    return "workstation"


def is_rtx_pro_6000_blackwell(
    name: str,
    cc_major: int,
    cc_minor: int,
    sm_count: int,
    vram_gib: float,
) -> bool:
    return detect_rtx_pro_6000_variant(name, cc_major, cc_minor, sm_count, vram_gib) is not None


def classify_gpu_tier(
    *,
    name: str,
    cc_major: int,
    cc_minor: int,
    sm_count: int,
    vram_gib: float,
) -> GpuTierProfile:
    """Classify a GPU into its canonical performance tier using architecture + VRAM capabilities."""
    u = str(name or "").upper()
    cc = (int(cc_major), int(cc_minor))
    v = float(vram_gib)
    sm = int(sm_count)

    pro6000_var = detect_rtx_pro_6000_variant(u, cc[0], cc[1], sm, v)
    if pro6000_var is not None:
        return GpuTierProfile(
            tier=TIER_RTX_PRO_6000_BLACKWELL,
            variant=pro6000_var,
            is_sm120=True,
            is_rtx_pro_6000=True,
            is_rtx_5090=False,
            e2e_layers=32,
            e2e_seq_len=16384,
            e2e_logical_chunks=8,
            e2e_checkpoint_mode="block",
            e2e_prefix_len=49152,
            recommended_4k_micro_batch=4,
            prefer_gpu_fp32_grad_accum=True,
        )

    if "5090" in u or cc == (12, 0):
        return GpuTierProfile(
            tier=TIER_RTX_5090_BLACKWELL,
            variant="geforce",
            is_sm120=True,
            is_rtx_pro_6000=False,
            is_rtx_5090=True,
            e2e_layers=16,
            e2e_seq_len=16384,
            e2e_logical_chunks=2,
            e2e_checkpoint_mode="block",
            e2e_prefix_len=49152,
            recommended_4k_micro_batch=2,
            prefer_gpu_fp32_grad_accum=False,
        )

    if "H200" in u or "H100" in u or cc == (9, 0):
        var = "h200" if "H200" in u else ("sxm" if ("SXM" in u or (v >= 78.0 and sm >= 128)) else "pcie")
        return GpuTierProfile(
            tier=TIER_HOPPER_DATACENTER,
            variant=var,
            is_sm120=False,
            is_rtx_pro_6000=False,
            is_rtx_5090=False,
            e2e_layers=32 if v >= 70.0 else 16,
            e2e_seq_len=16384,
            e2e_logical_chunks=4 if v >= 70.0 else 2,
            e2e_checkpoint_mode="block",
            e2e_prefix_len=49152,
            recommended_4k_micro_batch=4 if v >= 70.0 else 2,
            prefer_gpu_fp32_grad_accum=(v >= 70.0),
        )

    if "A100" in u or cc == (8, 0):
        is_80g = v >= 70.0
        return GpuTierProfile(
            tier=TIER_AMPERE_DATACENTER,
            variant="80g" if is_80g else "40g",
            is_sm120=False,
            is_rtx_pro_6000=False,
            is_rtx_5090=False,
            e2e_layers=32 if is_80g else 16,
            e2e_seq_len=16384,
            e2e_logical_chunks=4 if is_80g else 2,
            e2e_checkpoint_mode="block",
            e2e_prefix_len=49152,
            recommended_4k_micro_batch=4 if is_80g else 2,
            prefer_gpu_fp32_grad_accum=is_80g,
        )

    if "L40" in u or (cc == (8, 9) and v >= 38.0):
        return GpuTierProfile(
            tier=TIER_ADA_WORKSTATION,
            variant="l40s" if "L40S" in u else "ada_48g",
            is_sm120=False,
            is_rtx_pro_6000=False,
            is_rtx_5090=False,
            e2e_layers=16,
            e2e_seq_len=16384,
            e2e_logical_chunks=2,
            e2e_checkpoint_mode="block",
            e2e_prefix_len=49152,
            recommended_4k_micro_batch=2,
            prefer_gpu_fp32_grad_accum=False,
        )

    if v >= 20.0:
        return GpuTierProfile(
            tier=TIER_CONSUMER_24G,
            variant="4090" if "4090" in u else ("l4" if "L4" in u else "24g"),
            is_sm120=False,
            is_rtx_pro_6000=False,
            is_rtx_5090=False,
            e2e_layers=8,
            e2e_seq_len=8192,
            e2e_logical_chunks=2,
            e2e_checkpoint_mode="block",
            e2e_prefix_len=24576,
            recommended_4k_micro_batch=1,
            prefer_gpu_fp32_grad_accum=False,
        )

    return GpuTierProfile(
        tier=TIER_ENTRY_16G if v > 0.0 else TIER_GENERIC,
        variant="t4" if "T4" in u else ("v100" if "V100" in u else "entry"),
        is_sm120=False,
        is_rtx_pro_6000=False,
        is_rtx_5090=False,
        e2e_layers=4,
        e2e_seq_len=4096,
        e2e_logical_chunks=2,
        e2e_checkpoint_mode="block",
        e2e_prefix_len=12288,
        recommended_4k_micro_batch=1,
        prefer_gpu_fp32_grad_accum=False,
    )


def detect_active_gpu_tier(device: int | str = 0) -> tuple[GpuTierProfile, dict[str, object]] | None:
    """Probe the active CUDA device and return ``(GpuTierProfile, raw_props_dict)`` or ``None``."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        dev_idx = torch.cuda.current_device() if isinstance(device, str) else int(device)
        props = torch.cuda.get_device_properties(dev_idx)
        vram_gib = float(props.total_memory) / float(1 << 30)
        profile = classify_gpu_tier(
            name=str(props.name),
            cc_major=int(props.major),
            cc_minor=int(props.minor),
            sm_count=int(props.multi_processor_count),
            vram_gib=vram_gib,
        )
        info: dict[str, object] = {
            "name": str(props.name),
            "cc_major": int(props.major),
            "cc_minor": int(props.minor),
            "sm_count": int(props.multi_processor_count),
            "vram_gib": round(vram_gib, 2),
            "total_vram_bytes": int(props.total_memory),
        }
        return profile, info
    except (ImportError, RuntimeError):
        return None


__all__ = [
    "GpuTierProfile",
    "TIER_ADA_WORKSTATION",
    "TIER_AMPERE_DATACENTER",
    "TIER_CONSUMER_24G",
    "TIER_ENTRY_16G",
    "TIER_GENERIC",
    "TIER_HOPPER_DATACENTER",
    "TIER_RTX_5090_BLACKWELL",
    "TIER_RTX_PRO_6000_BLACKWELL",
    "classify_gpu_tier",
    "detect_active_gpu_tier",
    "detect_rtx_pro_6000_variant",
    "is_rtx_pro_6000_blackwell",
]
