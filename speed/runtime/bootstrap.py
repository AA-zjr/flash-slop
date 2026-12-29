"""Stdlib-only production runtime bootstrap (MUST run before importing torch/speed.*).

Populates fixed production environment defaults, optionally verifies bundled
runtime files, prepends local overlay paths onto ``sys.path``, acquires the
exclusive local GPU lock, and resolves short-run vs long-train controls.
"""

from __future__ import annotations

import atexit
import fcntl
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import sys
import warnings
from pathlib import Path

LONG_TRAIN: bool = os.environ.get("LONG_TRAIN", "0") == "1"
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PINNED_TRITON_VERSION: str = "3.6.0"
PINNED_TE_VERSION: str = "2.10.0"
PINNED_TE_TAG: str = "v2.10"
PINNED_TE_COMMIT: str = "769ed778341a32c8c593fda391700c0a80f65f1f"


def validate_triton_version(
    expected_version: str | None = None,
    *,
    actual_version: str | None = None,
) -> str | None:
    """Fail closed when TRITON_REQUIRE_VERSION is set and does not match installed Triton."""
    expected = (
        os.environ.get("TRITON_REQUIRE_VERSION", "").strip()
        if expected_version is None
        else str(expected_version).strip()
    )
    if not expected:
        return None
    if actual_version is None:
        try:
            import triton as _triton  # type: ignore[import-not-found]
            actual = str(getattr(_triton, "__version__", "")).strip()
        except Exception as exc:
            raise RuntimeError(
                f"TRITON_REQUIRE_VERSION={expected!r}, but triton import failed: {exc!r}. "
                f"Install triton=={expected} or set TRITON_REQUIRE_VERSION='' to bypass."
            ) from exc
    else:
        actual = str(actual_version).strip()
    actual_norm = actual.split("+", 1)[0].strip()
    expected_norm = expected.split("+", 1)[0].strip()
    if not actual_norm or actual_norm != expected_norm:
        raise RuntimeError(
            f"TRITON_REQUIRE_VERSION={expected!r}, but installed triton={actual!r}. "
            f"Pin triton=={expected} or explicitly pass TRITON_REQUIRE_VERSION='' to bypass."
        )
    return actual


def validate_te_version(
    expected_version: str | None = None,
    *,
    actual_version: str | None = None,
) -> str | None:
    """Fail closed when TE_REQUIRE_VERSION is set and does not match installed Transformer Engine."""
    expected = (
        os.environ.get("TE_REQUIRE_VERSION", "").strip()
        if expected_version is None
        else str(expected_version).strip()
    )
    if not expected:
        return None
    if actual_version is None:
        actual = ""
        for dist_name in (
            "transformer-engine",
            "transformer-engine-cu12",
            "transformer-engine-torch",
        ):
            try:
                actual = str(importlib_metadata.version(dist_name)).strip()
                if actual:
                    break
            except importlib_metadata.PackageNotFoundError:
                continue
        if not actual:
            try:
                import transformer_engine as _te_pkg  # type: ignore[import-not-found]
                actual = str(getattr(_te_pkg, "__version__", "")).strip()
            except Exception as exc:
                raise RuntimeError(
                    f"TE_REQUIRE_VERSION={expected!r}, but transformer_engine import failed: {exc!r}. "
                    f"Build/install TransformerEngine {PINNED_TE_TAG} ({PINNED_TE_COMMIT[:8]}) "
                    "or set TE_REQUIRE_VERSION='' to bypass."
                ) from exc
    else:
        actual = str(actual_version).strip()
    actual_norm = actual.split("+", 1)[0].strip()
    expected_norm = expected.split("+", 1)[0].strip()
    if not actual_norm or actual_norm != expected_norm:
        raise RuntimeError(
            f"TE_REQUIRE_VERSION={expected!r}, but installed transformer_engine={actual!r}. "
            f"Pin TransformerEngine {PINNED_TE_TAG} ({PINNED_TE_COMMIT[:8]}) "
            "or explicitly pass TE_REQUIRE_VERSION='' to bypass."
        )
    return actual


def _search_roots(repo_root: Path | None = None) -> list[Path]:
    """Return deduplicated [cwd, repo_root] search roots."""
    roots: list[Path] = []
    for base in (Path.cwd(), repo_root or REPO_ROOT):
        try:
            resolved = base.expanduser().resolve()
        except OSError:
            resolved = base
        if resolved not in roots:
            roots.append(resolved)
    return roots


def resolve_default_tokenizer_path(repo_root: Path | None = None) -> str:
    """Resolve TOKENIZER env var or discover tokenizer_64k/tokenizer.json in cwd / repo root."""
    env_val = os.environ.get("TOKENIZER", "").strip()
    if env_val:
        return env_val
    rel_candidates = (
        Path("tokenizer_64k/tokenizer.json"),
        Path("data/tokenizer_64k/tokenizer.json"),
        Path("tokenizer.json"),
        Path("data/tokenizer.json"),
        Path("tokenizer_64k"),
        Path("data/tokenizer_64k"),
    )
    for root in _search_roots(repo_root):
        for rel in rel_candidates:
            cand = root / rel
            if cand.is_file() or (cand.is_dir() and (cand / "tokenizer.json").is_file()):
                return str(cand)
    return str((Path.cwd() / "data" / "tokenizer_64k" / "tokenizer.json").resolve())


def resolve_default_structured_data_path(repo_root: Path | None = None) -> str:
    """Resolve STRUCTURED_DATA_PATH env var or discover SBSTRUCT1 dataset in cwd / repo root."""
    env_val = os.environ.get("STRUCTURED_DATA_PATH", "").strip()
    if env_val:
        return env_val
    rel_candidates = (
        Path("pretrain_semantic_structured_1b"),
        Path("data/pretrain_semantic_structured_1b"),
        Path("data/sbstruct"),
        Path("sbstruct"),
        Path("data/250b-clean-pretrain"),
        Path("250b-clean-pretrain"),
        Path("data"),
    )
    # First pass: prefer directories that already contain a validated SBSTRUCT1 report or .trainpack
    for root in _search_roots(repo_root):
        for rel in rel_candidates:
            cand = root / rel
            if not cand.is_dir():
                continue
            if (cand / "processing_report.json").is_file() or any(cand.glob("*.trainpack")):
                return str(cand)
    # Second pass: accept any existing named SBSTRUCT1 directory (excluding generic ./data)
    for root in _search_roots(repo_root):
        for rel in rel_candidates[:-1]:
            cand = root / rel
            if cand.is_dir():
                return str(cand)
    return str((Path.cwd() / "data" / "pretrain_semantic_structured_1b").resolve())

LOCKED_OPTIMIZER_ENV: dict[str, str] = {
    "MUON_COMPILE": "0",
    "MUON_NS_DTYPE": "bf16",
    "MUON_LR": "0.01",
    "MUON_MOMENTUM": "0.95",
    "MUON_NS_STEPS": "5",
    "MUON_NESTEROV": "1",
    "MUON_WEIGHT_DECAY": "0.0",
    "MUON_AUX_WEIGHT_DECAY": "0.0",
    "LEARNING_RATE": "1e-4",
    "MIN_LR": "1e-5",
    "WARMUP_STEPS": "10",
    "LR_SCHEDULE": "cosine",
    "LR_DECAY_FRAC": "0.20",
    "LR_DECAY_STEPS": "0",
    "LR_DECAY_SHAPE": "cosine",
    "GRAD_CLIP_NORM": "1.0",
    "LION_BETA1": "0.9",
    "LION_BETA2": "0.99",
    "BNB_MIN_8BIT_SIZE": "4096",
}

LOCKED_MTP_ENV: dict[str, str] = {
    "FP8_INCLUDE_MTP": "1",
    "MTP_PAD_TO_MULTIPLE": "16384",
}

# Verified 250B-token production training presets (applied via TRAIN_PRESET / --preset).
# Explicit caller env vars or CLI flags always take precedence over preset values.
TRAIN_PRESETS: dict[str, dict[str, str]] = {
    "250b_2m": {
        "GRAD_ACCUM_STEPS": "128",
        "MAX_STEPS": "121100",
        "LONG_TRAIN_TOTAL_STEPS": "121100",
        "MUON_LR": "0.015",
        "LEARNING_RATE": "1.5e-4",
        "MIN_LR": "1.5e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "1000",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.15",
        "LR_DECAY_SHAPE": "cosine",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "16",
    },
    "250b_4m": {
        "GRAD_ACCUM_STEPS": "256",
        "MAX_STEPS": "60550",
        "LONG_TRAIN_TOTAL_STEPS": "60550",
        "MUON_LR": "0.020",
        "LEARNING_RATE": "2.0e-4",
        "MIN_LR": "2.0e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "500",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.15",
        "LR_DECAY_SHAPE": "cosine",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "16",
    },
    # Progressive sequence-length 250B presets (Stage 1: 0-85% @ 4K fast throughput,
    # Stage 2: 85-100% @ 16K/64K long-context extension + WSD cosine annealing).
    "250b_2m_s1_4k": {
        "BLOCK_SIZE": "4096",
        "LOGICAL_CONTEXT_SIZE": "4096",
        "MTP_PAD_TO_MULTIPLE": "4096",
        "HISA_ENABLED": "0",
        "MICRO_BATCH_SIZE": "2",
        "GRAD_ACCUM_STEPS": "256",
        "MAX_STEPS": "102935",
        "LONG_TRAIN_TOTAL_STEPS": "102935",
        "CURRICULUM_TOTAL_STEPS": "121100",
        "MUON_LR": "0.015",
        "LEARNING_RATE": "1.5e-4",
        "MIN_LR": "1.5e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "1000",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.0",
        "LR_DECAY_SHAPE": "cosine",
        "SM120_FP8_RECOVERY_ANNEAL_FRAC": "0.0",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "16",
    },
    "250b_2m_s2_64k": {
        "BLOCK_SIZE": "16384",
        "LOGICAL_CONTEXT_SIZE": "65536",
        "MTP_PAD_TO_MULTIPLE": "16384",
        "HISA_ENABLED": "1",
        "MICRO_BATCH_SIZE": "1",
        "GRAD_ACCUM_STEPS": "128",
        "MAX_STEPS": "121100",
        "LONG_TRAIN_TOTAL_STEPS": "121100",
        "CURRICULUM_TOTAL_STEPS": "121100",
        "MUON_LR": "0.015",
        "LEARNING_RATE": "1.5e-4",
        "MIN_LR": "1.5e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "1000",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.15",
        "LR_DECAY_SHAPE": "cosine",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "auto",
        "LONG_TRAIN_ALLOW_CONTEXT_EXTENSION": "1",
    },
    "250b_4m_s1_4k": {
        "BLOCK_SIZE": "4096",
        "LOGICAL_CONTEXT_SIZE": "4096",
        "MTP_PAD_TO_MULTIPLE": "4096",
        "HISA_ENABLED": "0",
        "MICRO_BATCH_SIZE": "2",
        "GRAD_ACCUM_STEPS": "512",
        "MAX_STEPS": "51468",
        "LONG_TRAIN_TOTAL_STEPS": "51468",
        "CURRICULUM_TOTAL_STEPS": "60550",
        "MUON_LR": "0.020",
        "LEARNING_RATE": "2.0e-4",
        "MIN_LR": "2.0e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "500",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.0",
        "LR_DECAY_SHAPE": "cosine",
        "SM120_FP8_RECOVERY_ANNEAL_FRAC": "0.0",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "16",
    },
    "250b_4m_s2_64k": {
        "BLOCK_SIZE": "16384",
        "LOGICAL_CONTEXT_SIZE": "65536",
        "MTP_PAD_TO_MULTIPLE": "16384",
        "HISA_ENABLED": "1",
        "MICRO_BATCH_SIZE": "1",
        "GRAD_ACCUM_STEPS": "256",
        "MAX_STEPS": "60550",
        "LONG_TRAIN_TOTAL_STEPS": "60550",
        "CURRICULUM_TOTAL_STEPS": "60550",
        "MUON_LR": "0.020",
        "LEARNING_RATE": "2.0e-4",
        "MIN_LR": "2.0e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "500",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.15",
        "LR_DECAY_SHAPE": "cosine",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "auto",
        "LONG_TRAIN_ALLOW_CONTEXT_EXTENSION": "1",
    },
    # 1.96B (32L, d=2048, H=32) Stage-1 linear preset (4K + loop=1, 32 eff layers);
    # legacy Sandwich Loop-2 presets (2b_s2_4k_loop2 / 2b_s3_64k_loop2) are archived on
    # git branch 'archive' under archive/loop2_legacy/ — use 2b_s2_4k_umolt / 2b_s3_64k_umolt.
    "2b_s1_4k_loop1": {
        "N_LAYER": "32",
        "N_EMBD": "2048",
        "N_HEAD": "32",
        "LOOP_STEPS": "1",
        "BLOCK_SIZE": "4096",
        "LOGICAL_CONTEXT_SIZE": "4096",
        "MTP_PAD_TO_MULTIPLE": "4096",
        "HISA_ENABLED": "0",
        "MICRO_BATCH_SIZE": "2",
        "GRAD_ACCUM_STEPS": "256",
        "MAX_STEPS": "33000",
        "LONG_TRAIN_TOTAL_STEPS": "33000",
        "CURRICULUM_TOTAL_STEPS": "40000",
        "MUON_LR": "0.012",
        "LEARNING_RATE": "1.2e-4",
        "MIN_LR": "1.2e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "800",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.0",
        "LR_DECAY_SHAPE": "cosine",
        "SM120_FP8_RECOVERY_ANNEAL_FRAC": "0.0",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "auto",
    },
    # U-MoLT-CT1 (arXiv:2611.34923) presets:
    # Half-Encoder (12 GDN-2 + 4 MoLA MLA) + Half-Decoder (12 GDN-2 self + 4 MLA re-proj Cross-Attn),
    # Loop Forcing with detach_loop_feedback=1 (1x peak VRAM = 32L) and 1x single-traversal MoL decode.
    "1b_4k_umolt_scratch": {
        "N_LAYER": "32",
        "N_EMBD": "1280",
        "N_HEAD": "20",
        "LOOP_STEPS": "1",
        "UMOLT_ENABLED": "1",
        "UMOLT_ENCODER_LAYERS": "16",
        "UMOLT_NUM_LOOPS": "2",
        "UMOLT_LOOP_LOSS_WEIGHTS": "1,2",
        "UMOLT_DETACH_LOOP_FEEDBACK": "1",
        "UMOLT_QK_NORM": "1",
        "UMOLT_DEPTH_SOURCES": "all",
        "UMOLT_DECODER_GDN2_MODE": "ct1",
        "BLOCK_SIZE": "4096",
        "LOGICAL_CONTEXT_SIZE": "4096",
        "MTP_PAD_TO_MULTIPLE": "4096",
        "HISA_ENABLED": "0",
        "MICRO_BATCH_SIZE": "2",
        "GRAD_ACCUM_STEPS": "256",
        "MUON_LR": "0.015",
        "LEARNING_RATE": "1.5e-4",
        "MIN_LR": "1.5e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "1000",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.15",
        "LR_DECAY_SHAPE": "cosine",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "16",
    },
    "2b_s2_4k_umolt": {
        "N_LAYER": "32",
        "N_EMBD": "2048",
        "N_HEAD": "32",
        "LOOP_STEPS": "1",
        "UMOLT_ENABLED": "1",
        "UMOLT_ENCODER_LAYERS": "16",
        "UMOLT_NUM_LOOPS": "2",
        "UMOLT_LOOP_LOSS_WEIGHTS": "1,2",
        "UMOLT_DETACH_LOOP_FEEDBACK": "1",
        "UMOLT_QK_NORM": "1",
        "UMOLT_DEPTH_SOURCES": "all",
        "UMOLT_DECODER_GDN2_MODE": "ct1",
        "BLOCK_SIZE": "4096",
        "LOGICAL_CONTEXT_SIZE": "4096",
        "MTP_PAD_TO_MULTIPLE": "4096",
        "HISA_ENABLED": "0",
        "MICRO_BATCH_SIZE": "2",
        "GRAD_ACCUM_STEPS": "256",
        "MAX_STEPS": "37000",
        "LONG_TRAIN_TOTAL_STEPS": "37000",
        "CURRICULUM_TOTAL_STEPS": "40000",
        "MUON_LR": "0.012",
        "LEARNING_RATE": "1.2e-4",
        "MIN_LR": "1.2e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "800",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.0",
        "LR_DECAY_SHAPE": "cosine",
        "SM120_FP8_RECOVERY_ANNEAL_FRAC": "0.0",
        "LR_REWARMUP_START_STEP": "33000",
        "LR_REWARMUP_STEPS": "300",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "auto",
        "LONG_TRAIN_ALLOW_UMOLT_ADAPTATION": "1",
    },
    "2b_s3_64k_umolt": {
        "N_LAYER": "32",
        "N_EMBD": "2048",
        "N_HEAD": "32",
        "LOOP_STEPS": "1",
        "UMOLT_ENABLED": "1",
        "UMOLT_ENCODER_LAYERS": "16",
        "UMOLT_NUM_LOOPS": "2",
        "UMOLT_LOOP_LOSS_WEIGHTS": "1,2",
        "UMOLT_DETACH_LOOP_FEEDBACK": "1",
        "UMOLT_QK_NORM": "1",
        "UMOLT_DEPTH_SOURCES": "all",
        "UMOLT_DECODER_GDN2_MODE": "ct1",
        "BLOCK_SIZE": "16384",
        "LOGICAL_CONTEXT_SIZE": "65536",
        "MTP_PAD_TO_MULTIPLE": "16384",
        "HISA_ENABLED": "1",
        "MICRO_BATCH_SIZE": "1",
        "GRAD_ACCUM_STEPS": "128",
        "MAX_STEPS": "40000",
        "LONG_TRAIN_TOTAL_STEPS": "40000",
        "CURRICULUM_TOTAL_STEPS": "40000",
        "MUON_LR": "0.012",
        "LEARNING_RATE": "1.2e-4",
        "MIN_LR": "1.2e-5",
        "MUON_WEIGHT_DECAY": "0.05",
        "MUON_AUX_WEIGHT_DECAY": "0.02",
        "WARMUP_STEPS": "800",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_STEPS": "3000",
        "LR_DECAY_FRAC": "0.08",
        "LR_DECAY_SHAPE": "cosine",
        "GRAD_CLIP_NORM": "1.0",
        "FP32_GRAD_FLUSH_INTERVAL": "auto",
        "LONG_TRAIN_ALLOW_CONTEXT_EXTENSION": "1",
        "LONG_TRAIN_ALLOW_UMOLT_ADAPTATION": "1",
    },
}

FORBIDDEN_RUNTIME_ENV: set[str] = {
    "PYTORCH_NO_CUDA_MEMORY_CACHING",
    "CUDA_LAUNCH_BLOCKING",
    "CUDA_DEVICE_MAX_CONNECTIONS",
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "CUBLAS_WORKSPACE_CONFIG",
}

_GPU_LOCK_FD: int | None = None


def is_long_train() -> bool:
    """Return whether the process is running in LONG_TRAIN=1 mode."""
    return bool(LONG_TRAIN)


from .logging import is_rank0, log_rank0, log_verbose


def suppress_pynvml_deprecation_warning() -> None:
    """Suppress PyTorch's legacy pynvml FutureWarning to keep production logs clean."""
    warnings.filterwarnings(
        "ignore",
        message=r"The pynvml package is deprecated\..*",
        category=FutureWarning,
        module=r"torch\.cuda.*",
    )


def apply_production_defaults(root: Path | None = None) -> None:
    """Apply fixed production recipe defaults before any GPU/operator package imports."""
    resolved_root = Path(root).resolve() if root is not None else REPO_ROOT
    speed = resolved_root / "speed"

    if os.environ.get("TRAIN_CONFIG", "").strip() or os.environ.get("CURRICULUM_CONFIG", "").strip():
        from .config_loader import apply_config_files_to_env

        applied_cfg = apply_config_files_to_env(os.environ, repo_root=resolved_root)
        if applied_cfg:
            cfg_tag = os.environ.get("TRAIN_CONFIG", "").strip() or "(standalone)"
            cur_tag = os.environ.get("CURRICULUM_CONFIG", "").strip()
            stage_tag = os.environ.get("TRAIN_STAGE", "").strip()
            log_rank0(
                f"🧩 Applied config={cfg_tag}"
                + (f" stage={stage_tag}" if stage_tag else "")
                + (f" curriculum={cur_tag}" if cur_tag else "")
                + f" ({len(applied_cfg)} keys, caller overrides preserved)"
            )

    preset_name = os.environ.get("TRAIN_PRESET", "").strip().lower()
    if preset_name:
        if preset_name not in TRAIN_PRESETS:
            raise RuntimeError(
                f"Invalid TRAIN_PRESET={preset_name!r}; expected one of {tuple(TRAIN_PRESETS)}"
            )
        for p_key, p_val in TRAIN_PRESETS[preset_name].items():
            os.environ.setdefault(p_key, p_val)
        log_rank0(f"🎛️  Applied TRAIN_PRESET={preset_name} (caller overrides preserved)")

    mode = os.environ.get("KDA_MODE", "r29_fused")
    os.environ["KDA_MODE"] = mode
    _mode_muon_profiles: dict[str, tuple[str, str]] = {
        "baseline": ("production", "1"),
        "wgrad2": ("production", "1"),
        "wgrad2_muon": ("ns_cost_desc", "1"),
        "r27_positive": ("ns_cost_desc", "1"),
        "r28_positive": ("ns_cost_desc", "1"),
        "r29_fused": ("ns_cost_desc", "4"),
        "r29_ab_legacy_conv": ("ns_cost_desc", "1"),
        "r29_ab_legacy_fc1": ("ns_cost_desc", "1"),
        "memory_perf": ("ns_cost_desc", "1"),
        "extreme": ("ns_cost_desc", "4"),
        "extreme_accum": ("ns_cost_desc", "4"),
    }
    if mode not in _mode_muon_profiles:
        raise RuntimeError(
            "KDA_MODE must be one of "
            + "|".join(_mode_muon_profiles)
            + f"; got {mode!r}"
        )
    muon_schedule_default, muon_group_default = _mode_muon_profiles[mode]

    fp8_env_raw = os.environ.get("FP8_ENABLED")
    sm120_env_raw = os.environ.get("SM120_FP4_ENABLED")
    if fp8_env_raw is not None:
        fp8_default_on = fp8_env_raw == "1"
    elif sm120_env_raw is not None:
        fp8_default_on = sm120_env_raw != "1"
    else:
        fp8_default_on = True
    fp8_scope_eff = os.environ.get("FP8_SCOPE", "mlp_mla_kda_qkv_o").strip().lower()
    mla_in_fp8_default = fp8_default_on and fp8_scope_eff in (
        "mla_proj", "mlp_mla", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear"
    )
    is_gdn2_mixer = os.environ.get("KDA_MIXER", "gdn2").strip().lower() == "gdn2"
    sm120_gemm_raw = os.environ.get("SM120_FP8_GEMM")
    if sm120_gemm_raw is not None:
        sm120_gemm_default = sm120_gemm_raw.strip().lower()
    else:
        sm120_gemm_default = "all" if fp8_default_on else "0"
    sm120_gemm_on = fp8_default_on and sm120_gemm_default != "0"

    # Keep version pinning opt-in via env vars so external environments are not blocked by default.
    fla_req_ver_default = ""

    is_multi_gpu = int(os.environ.get("WORLD_SIZE", "1")) > 1
    fixed: dict[str, str] = {
        **({} if is_multi_gpu else {"CUDA_VISIBLE_DEVICES": "0"}),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_GRAPH_MODEL": "0",
        "MICRO_BATCH_SIZE": "1",
        "GRAD_ACCUM_STEPS": "64",
        "LOG_INTERVAL": "10",
        "LOG_VERBOSE": "0",
        "BLOCK_SIZE": "16384",
        "LOGICAL_CONTEXT_SIZE": "65536",
        "N_LAYER": "32",
        "LOOP_STEPS": "1",
        "UMOLT_ENABLED": "0",
        "UMOLT_ENCODER_LAYERS": "0",
        "UMOLT_NUM_LOOPS": "2",
        "UMOLT_LOOP_LOSS_WEIGHTS": "1,2",
        "UMOLT_DETACH_LOOP_FEEDBACK": "1",
        "UMOLT_QK_NORM": "1",
        "UMOLT_DEPTH_SOURCES": "all",
        "UMOLT_DECODER_GDN2_MODE": "ct1",
        "MOLA_BACKEND": "auto",
        "MOLA_REQUIRE_TRITON": "0",
        "MOLA_CUDA_GLUE": "auto",
        "MOLA_REQUIRE_CUDA_GLUE": "0",
        "UMOLT_FUSED_MLA_FRONTEND": "auto",
        "UMOLT_REQUIRE_FUSED_MLA_FRONTEND": "0",
        "N_EMBD": "1280",
        "N_HEAD": "20",
        "KDA_HEAD_DIM": "128",
        "VOCAB_SIZE": "65536",
        "CHECKPOINT_USE_REENTRANT": "0",
        "CHECKPOINT_PRESERVE_RNG_STATE": "0",
        "CHECKPOINT_DETERMINISM_CHECK": "none",
        "KDA_CHECKPOINT_SCOPE": "attention",
        "KDA_BLOCK_CHECKPOINT": "auto" if fp8_default_on else "1",
        "KDA_BLOCK_CHECKPOINT_STRIDE": "auto" if fp8_default_on else "1",
        "KDA_BLOCK_CHECKPOINT_OFFSET": "0",
        "KDA_STRIDED_UNCHECKPOINTED": "1",
        "MTP_CHECKPOINT_BLOCK": "0",
        "MTP_ENABLED": "1",
        "MTP_DEPTH": "1",
        "MTP_LOSS_WEIGHT": "0.1",
        "FP8_INCLUDE_MTP": "1",
        "MTP_PAD_TO_MULTIPLE": "16384",
        "MTP_COMPILE": "0",
        "INIT_STD": "0.02",
        "VOCAB_SIZE_MULTIPLE": "128",
        "MTP_CHAIN_MASK": "1",
        "MTP_BOUNDARY_MASK": "1",
        "MLA_USE_NOPE": "1",
        "MLA_KV_RANK": "256",
        "MLA_Q_RANK": "256",
        "MLA_QK_NOPE_HEAD_DIM": "48",
        "MLA_QK_ROPE_HEAD_DIM": "16",
        "MLA_V_HEAD_DIM": "64",
        "MLA_BLOCK_CHECKPOINT": "0",
        "MLA_ATTENTION_BACKEND": "flash",
        "LANDMARK_ATTENTION": "1",
        "LANDMARK_BACKEND": "triton",
        "LANDMARK_BWD_IMPL": "split",
        "LANDMARK_BLOCK_SIZE": "64",
        "LANDMARK_REMOTE_ROUTE_TILE": "64",
        "HISA_ENABLED": "1",
        "HISA_BLOCK_TOP_M": "32",
        "HISA_TOKEN_TOP_K": "0",
        "RAW_DATA_SOURCES": "0",
        "KIMI_LINEAR": "1",
        "KDA_TO_MLA_RATIO": "3",
        "FIM_MIN_TOKENS": "512",
        "FIM_MIDDLE_MIN_FRAC": "0.10",
        "FIM_MIDDLE_MAX_FRAC": "0.40",
        "FIM_PREFIX_TOKEN": "<|fim_prefix|>",
        "FIM_SUFFIX_TOKEN": "<|fim_suffix|>",
        "FIM_MIDDLE_TOKEN": "<|fim_middle|>",
        "FIM_LOSS_MODE": "full",
        "FIM_DEBUG_SAMPLES": "0",
        "DATALOADER_NUM_WORKERS": "4",
        "DATALOADER_PREFETCH_FACTOR": "4",
        "DATALOADER_PERSISTENT_WORKERS": "1",
        "PIN_MEMORY": "1",
        "NON_BLOCKING_TRANSFER": "1",
        "DEVICE": "cuda",
        "TOKENIZER": resolve_default_tokenizer_path(resolved_root),
        "TOKENIZER_USE_FAST": "1",
        "KDA_SHORT_CONV_KERNEL": "4",
        "KDA_USE_CAUSAL_CONV1D": "1",
        "KDA_USE_FLA": "1",
        "KDA_CONV_BACKEND": "dao",
        "KDA_CHUNK_SIZE": "64",
        "KDA_FUSE_GATE_BETA": "1",
        "KDA_SAFE_GATE": "1",
        "KDA_GATE_LOWER_BOUND": "-5",
        "KDA_PRECISION": "auto",
        "KDA_QKV_PRECISION": "",
        "KDA_O_PRECISION": "",
        "KDA_GATE_PROJ_PRECISION": "bf16",
        "KDA_COMPUTE_DTYPE": "bf16",
        "KDA_GATE_DTYPE": "fp32",
        "KDA_STATE_DTYPE": "fp32",
        "KDA_NORM_DTYPE": "fp32",
        "KDA_MIXER": "gdn2",
        "GDN2_FUSED": "1",
        "GDN2_FUSE_IN_NORM": "1",
        "GDN2_SAFE_GATE": "1",
        "GDN2_GATE_LOWER_BOUND": "-5",
        "GDN2_BETA_GUARD": "0",
        "GDN2_BETA_GUARD_MARGIN": "1.0",
        "GDN2_REQUIRE_FLA": "1",
        "GDN2_DECAY_PRECISION": "bf16",
        "GDN2_BW_PRECISION": "fp8",
        "GDN2_OUT_GATE_PRECISION": "bf16",
        "GDN2_FGBW_DOWN_PRECISION": "fp8" if sm120_gemm_on else "bf16",
        "GDN2_HEAD_DIM": "64",
        "GDN2_EXPAND_V": "2.0",
        "GDN2_NUM_V_HEADS": "0",
        "GDN2_BW_RANK": "128",
        "GDN2_CHECKPOINT_EXCLUDE_O_PROJ": "auto",
        "GDN2_DISABLE_INTERNAL_RECOMPUTE": "auto",
        "GDN2_INTERNAL_RECOMPUTE_MODE": "auto",
        "GDN2_OUTER_CKPT_LAYERS": "auto",
        "MLP_RECOMPUTE_FC1": "auto",
        "MLP_RECOMPUTE_FC1_LAYERS": "auto",
        "RECOMPUTE_VRAM_BUDGET_FRAC": "auto",
        "GDN2_FUSED_FWD_INTRA": "1",
        "GDN2_FUSED_FWD_INTRA_WY": "1",
        "GDN2_FUSED_BW_IN_KERNEL": "1",
        "GDN2_FUSED_FWD_O_NORM": "1",
        "GDN2_FUSED_O_PROJ_FP8_E4M3": "1",
        "GDN2_FUSED_DQKV_FP8_E5M2": "1",
        "GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2": "0",
        "GDN2_FUSED_BWD_INTRA_GATE": "1",
        "GDN2_FWD_INTRA_BK": "auto",
        "GDN2_FWD_INTRA_WARPS": "auto",
        "GDN2_FWD_INTRA_STAGES": "auto",
        "GDN2_OUTER_SAVE_O_FOR_REPLAY": "auto",
        "GDN2_O_NORM_DEAD_STORE_ELIM": "1",
        "GDN2_RECOMPUTE_LOWRANK_GATES": "auto",
        "GDN2_BWD_INTRA_BK": "auto",
        "GDN2_BWD_INTRA_WARPS": "auto",
        "GDN2_BWD_INTRA_STAGES": "auto",
        "GDN2_SAFE_GATE_PRECISION": "auto",
        "GDN2_FWD_SAFE_GATE_PRECISION": "auto",
        "GDN2_BWD_SAFE_GATE_PRECISION": "auto",
        "GDN2_FP8_SPLIT_IN_PROJ": "1",
        "GDN2_FP8_FUSE_FG_DOWN": "1",
        "GDN2_FP8_FUSED_SPLIT_FRONTEND": "1",
        "GDN2_REQUIRE_FP8_FUSED_FRONTEND": "0",
        "TE_FP8_DGRAD_FAST_ACCUM": "1",
        "TE_FP8_WGRAD_FAST_ACCUM": "0",
        "GDN2_FUSED_CONV_BWD": "1",
        "GDN2_CONV_BWD_WARPS": "4",
        "GDN2_INTRA_BF16_DOT": "1",
        "GDN2_BWD_DA_BF16": "0",
        "GDN2_BWD_INTERMEDIATE_BF16": "0",
        "GDN2_BWD_FACTORED_WY": "1",
        "GDN2_REQUIRE_BWD_FACTORED_WY": "0",
        "GDN2_BWD_WY_TILE": "auto",
        "GDN2_BWD_FUSE_DAV": "1",
        "GDN2_REQUIRE_BWD_FUSE_DAV": "0",
        "GDN2_FWD_FUSE_H_O_PRE": "1",
        "GDN2_FWD_INTRA_PERSISTENT_G": "1",
        "GDN2_FWD_INTRA_PERS_CTAS_PER_SM": "auto",
        "GDN2_FWD_INTRA_PERS_WARPS": "auto",
        "GDN2_FWD_INTRA_PERS_MAXNREG": "auto",
        "GDN2_BWD_INTRA_PERSISTENT_G": "1",
        "GDN2_REQUIRE_WAVE17_FUSIONS": "0",
        "GDN2_RECOMPUTE_SKIP_CORE": "auto",
        "GDN2_PERSISTENT_BK64": "1",
        "GDN2_FUSED_LOWRANK_UP": "1",
        "GDN2_FUSED_LOWRANK_OUT_GATE": "1",
        "GDN2_SAVE_B_GUARDED_H_ONLY": "1",
        "GDN2_FUSED_RMSNORM_FP8_NOG": "1",
        "GDN2_CONV_PACK_QK2": "1",
        "GDN2_CUDA_CONV_NORM_BWD": "auto",
        "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "0",
        "GDN2_CUDA_PTXAS_VERBOSE": "0",
        "GDN2_CUDA_BUILD_VERBOSE": "0",
        "GDN2_CUDA_BUILD_DIR": "",
        "FP8_SM120_GEMM_BUILD_DIR": "",
        "SM120_FP8_GEMM": sm120_gemm_default,
        "SM120_FP8_GEMM_MODE": "p8_k256",
        "SM120_FP8_FPROP_MODE": "auto",
        "SM120_FP8_DGRAD_MODE": "auto",
        "SM120_FP8_WGRAD_MODE": "auto",
        "SM120_FP8_GEMM_TILE": "auto",
        "SM120_FP8_SPLIT_K": "1",
        "SM120_REQUIRE_FP8_GEMM": "0",
        "SM120_FP8_PRECISION_RECOVERY": "auto",
        "SM120_FP8_RECOVERY_REQUIRE": "0",
        "SM120_FP8_RECOVERY_COOLDOWN_STEPS": "50",
        "SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS": "2",
        "SM120_FP8_RECOVERY_ANNEAL_FRAC": "0.15",
        "SM120_FP8_RECOVERY_GRAD_SPIKE_RATIO": "3.0",
        "SM120_FP8_RECOVERY_UNDERFLOW_THRESH": "0.35",
        "SM120_FP8_RECOVERY_CHECK_INTERVAL": "8",
        "SM120_FP8_RECOVERY_SKIP_NONFINITE": "1",
        "SM120_FP8_RECOVERY_PROBE_INTERVAL": "0",
        "SM120_FP8_MLP_EPILOGUE": "1" if sm120_gemm_on else "0",
        "SM120_REQUIRE_FP8_MLP_EPILOGUE": "0",
        "SM120_FP8_CE": "0",
        "SM120_REQUIRE_FP8_CE": "0",
        "SM120_FP8_CE_FWD": "1" if sm120_gemm_on else "0",
        "SM120_FP8_CE_FWD_MODE": "f32_ctrl",
        "SM120_REQUIRE_FP8_CE_FWD": "0",
        "LOCAL_COMPILE_GLUE": "1",
        "LOCAL_COMPILE_REQUIRE": "0",
        "LONG_TRAIN_ALLOW_CONTEXT_EXTENSION": "0",
        "LONG_TRAIN_ALLOW_UMOLT_ADAPTATION": "0",
        "LR_REWARMUP_START_STEP": "-1",
        "LR_REWARMUP_STEPS": "0",
        "DDP_BUCKET_MB": "64",
        "DDP_CPU_THREADS_PER_RANK": "auto",
        "GDN2_CUDA_RMSNORM_GATE_BWD": "auto",
        "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "0",
        "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "auto",
        "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "0",
        "GDN2_CUDA_RECOMPUTE_GATE_WY": "auto",
        "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": "0",
        "GDN2_CUDA_FWD_H_O_RMSNORM": "auto",
        "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0",
        "GDN2_CUDA_BWD_CP_FUSED": "auto",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "0",
        "GDN2_FUSED_LOWRANK_GEMM": "auto",
        "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "0",
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
        "GDN2_INTRACARD_CP_BUILD_DIR": "",
        "GDN2_INTRACARD_CP_PARTITIONS": "auto",
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-14.426950",
        "GDN2_INTRACARD_CP_CACHE": "1",
        "GDN2_INTRACARD_CP_REUSE_REPLAY": "1",
        "GDN2_INTRACARD_CP_AUTOCP_MARGIN": "0.05",
        "GDN2_INTRACARD_CP_FORCE": "0",
        "GDN2_INTRACARD_CP_STAGE3_WARPS": "4",
        "GDN2_INTRACARD_CP_STAGE3_STAGES": "2",
        "GDN2_INTRACARD_CP_PTXAS_VERBOSE": "0",
        "GDN2_INTRACARD_CP_BUILD_VERBOSE": "0",
        "GDN2_REQUIRE_FUSED": "0",
        "MLA_QKV_A_PRECISION": "fp8" if sm120_gemm_on else "bf16",
        "MLA_RECOMPUTE_PREFIX": "auto",
        "MLA_FUSED_PIPELINE": "1",
        "MLA_GATE_O_MODE": "auto",
        "MLA_DKDV_CONFIG": "auto",
        "MLA_DKDV_HOIST_DP": "auto",
        "MLA_REQUIRE_DKDV_QT64": "0",
        "MLA_REQUIRE_FUSED": "0",
        "MLA_FUSED_REMOTE_ROUTER": "auto",
        "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "0",
        "MLA_FP8_FUSED_PIPELINE": "auto",
        "MLA_REQUIRE_FP8_FUSED_PIPELINE": "0",
        "MLA_FUSE_IN_NORM": "auto",
        "MLA_SLIM_SAVED_ACT": "auto",
        "MLA_SM120_FP8_ATTN": "all" if sm120_gemm_on else "0",
        "MLA_SM120_FP8_ACCUM": "f32",
        "MLA_REQUIRE_SM120_FP8_ATTN": "0",
        "MLA_SM120_ATTN_BUILD_DIR": "",
        "FP8_REQUIRE_FULL_COVERAGE": "0",
        "KDA_REPLAY_REUSE": "1",
        "KDA_FUSE_NORM_GATE": "1",
        "KDA_NORM_GATE_BWD_SPLIT_REDUCTION": "1",
        "KDA_NORM_GATE_BWD_HIERARCHICAL": "1",
        "KDA_DISABLE_INTERNAL_RECOMPUTE": "0",
        "KDA_REQUIRE_DISABLE_RECOMPUTE": "0",
        "KDA_DELTA_FORCE_BV": "0" if is_gdn2_mixer else "16",
        "KDA_RTX5090_STATIC": "0" if is_gdn2_mixer else "1",
        "KDA_DELTA_BWD_D128_STAGES": "0" if is_gdn2_mixer else "2",
        "KDA_GLA_FWD_D128_EMPTY_OUTPUT": "0" if is_gdn2_mixer else "1",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128": "0" if is_gdn2_mixer else "1",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128_BS": "32",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128_WARPS": "4",
        "KDA_DELTA_FWD_D128_WARPS": "0" if is_gdn2_mixer else "4",
        "KDA_FUSED_CONV_L2NORM_D128": "1",
        "KDA_REQUIRE_FUSED_CONV_L2NORM_D128": "1",
        "FLA_USE_TMA": "0",
        "FLA_BACKEND_LOG": "1",
        "KDA_REQUIRE_FLA": "1",
        "KDA_REQUIRE_GATE_BETA_FUSION": "1",
        "FLA_REQUIRE_VERSION": fla_req_ver_default,
        "TRITON_REQUIRE_VERSION": "",
        "TE_REQUIRE_VERSION": "",
        "CUTCE_REQUIRE_SM120_STATIC": "0",
        "CUTCE_ALLOW_LEGACY_OVERLAY": "0",
        "CUTCE_REQUIRED_SM120_TUNING_ID": "",
        "CUTCE_FUSE_MAIN_MTP": "1",
        "CUTCE_ZERO_SPILL": "1",
        "CUTCE_REQUIRE_ZERO_SPILL": "0",
        "CUTCE_DENSE_IGNORE": "auto",
        "CUTCE_IMPL": "cce",
        "CUTCE_FILTER_EPS": "auto",
        "LOSS_BACKEND": "fused_chunked",
        "FUSED_CHUNKED_CE_CHUNK_SIZE": "auto",
        "FUSED_CHUNKED_CE_REQUIRE_TRITON": "1",
        "FUSED_CHUNKED_CE_FP8": "auto",
        "FUSED_CHUNKED_CE_REQUIRE_FP8": "0",
        "LOSS_REQUIRE_BACKEND": "1",
        "LOSS_VALIDATION_ATOL": "0.05",
        "LOSS_VALIDATION_RTOL": "0.01",
        "LOSS_SANITY_MAX": "50.0",
        "FP8_ENABLED": "1" if fp8_default_on else "0",
        "SM120_FP4_ENABLED": "0",
        "FP8_MLP_CHECKPOINT": "auto",
        "FP8_MLP_COMPRESS_ACT": "1",
        "ACT_OFFLOAD_MLP": "auto",
        "ACT_OFFLOAD_PREFETCH_HORIZON": "2",
        "ACT_OFFLOAD_MIN_MIB": "8",
        "ACT_OFFLOAD_MAX_GIB": "auto",
        "ACT_OFFLOAD_REQUIRE": "0",
        "FP8_MLP_FUSE_RESIDUAL_ADD": "1",
        "FP8_MLP_FUSE_RESIDUAL_OUT": "1",
        "RESIDUAL_GRAD_PASSTHROUGH": "1",
        "REQUIRE_RESIDUAL_GRAD_PASSTHROUGH": "0",
        "FP8_WGRAD_ACCUM_INPLACE": "1",
        "FP8_MLP_BW_V2": "1",
        "FP8_SKIP_DEAD_CKPT_COLWISE": "1",
        "FP8_FUSED_GDN2_FRONTEND_NORM": "1",
        "FP8_TE_LINEAR_INPLACE_WGRAD": "1",
        "FP8_REQUIRE_COMPRESSED_MLP": "0",
        "FP8_BATCH_SCALE_INV": "1",
        "FP8_REQUIRE_BATCH_SCALE_INV": "0",
        "TE_FP8_RECIPE": "delayed",
        "TE_FP8_FORMAT": "e4m3" if sm120_gemm_on else "hybrid",
        "TE_FP8_MARGIN": "5" if sm120_gemm_on else "0",
        "TE_FP8_AMAX_HISTORY_LEN": "16",
        "TE_FP8_AMAX_COMPUTE_ALGO": "max",
        "TE_FP8_REDUCE_AMAX": "auto",
        "TE_FP8_CACHE_WEIGHTS": "1",
        "STEP_BOUNDARY_GC": "1",
        "STEP_BOUNDARY_GC_INTERVAL": "50",
        "FP8_SCOPE": "mlp_mla_kda_qkv_o",
        "RMSNORM_BACKEND": "te",
        "FUSE_RMSNORM": "1",
        "FUSED_MLP": "1",
        "FUSED_MLP_BACKEND": "te",
        "GATED_ATTENTION": "1",
        "GATED_ATTENTION_GRANULARITY": "headwise",
        "GATED_ATTENTION_HEAD_SPECIFIC": "1",
        "GATED_ATTENTION_ACTIVATION": "sigmoid",
        "MLA_FUSE_QKV_ROPE_PACK": "1",
        "MLA_FUSE_GATE_O_PROJ": "0" if mla_in_fp8_default else "1",
        "USE_TORCH_COMPILE": "0",
        "COMPILE_DENSE_MLP": "0",
        "COMPILE_TE_ATTENTION_LINEARS": "0",
        "NVTE_TORCH_COMPILE": "0",
        "R22_MUON_GROUP_SIZE": muon_group_default,
        "R22_MUON_GROUP_MAX_MIN_DIM": "640",
        "MUON_TRITON_FUSED": "1",
        "MUON_REQUIRE_TRITON_FUSED": "0",
        "MUON_NS_ALGO": "turbo_aol",
        "MUON_TURBO_STEPS": "auto",
        "MUON_MATRIX_SCHEDULE": muon_schedule_default,
        "MUON_OFFLOAD_CPU": "auto",
        "GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE": "0",
        "KDA_STRICT_AUDIT": "0",
        "KDA_RUNTIME_FILE_VERIFY": "0",
        "R22_STEP_WALL_SYNC": "0",
        "NSYS_CAPTURE": "0",
        "NSYS_NVTX": "0",
        "TORCH_PROFILE": "0",
        "TRAIN_NCU_MLA_DEBUG": "0",
        "TRAIN_NCU_MLA_LAYER": "auto",
        "TRAIN_NCU_MLA_WARMUP": "2",
        "TRAIN_NCU_MLA_CAPTURE_ITERS": "1",
        "TRAIN_NCU_MLA_TORCH_PROFILE": "0",
        "MTP_DEBUG_VALIDATE_IDX": "0",
        "MODEL_DTYPE": "bf16",
        "SEED": "1234",
        "SWANLAB_ENABLED": "0",
        "SWANLAB_PROJECT": "llm-pretrain-gdn2",
        "SWANLAB_EXPERIMENT_NAME": "",
        "SWANLAB_MODE": "cloud",
        "SWANLAB_LOGDIR": "",
        "SWANLAB_GROUP": "",
        "SWANLAB_TAGS": "",
        "SWANLAB_WORKSPACE": "",
        "SWANLAB_LOG_INTERVAL": "1",
        "LONG_TRAIN_SAVE_FINAL_CHECKPOINT": "1",
        "LONG_TRAIN_SAVE_ON_STOP": "1",
        "SAVE_ON_STOP": "0",
        "TRAIN_PRESET": "",
        "TRAIN_CONFIG": "",
        "TRAIN_STAGE": "",
        "CURRICULUM_CONFIG": "",
        "FP32_GRAD_FLUSH_INTERVAL": "auto",
        "FP32_GRAD_ACCUM_STORAGE": "auto",
        "EXTERNAL_VAL_DIR": "",
        "EVAL_INTERVAL": "0",
        "EVAL_MAX_GROUPS": "0",
        "SAVE_BEST_CHECKPOINT": "1",
        "BEST_CHECKPOINT_PATH": "",
        "CURRICULUM_TOTAL_STEPS": "0",
        "CURRICULUM_SOURCE_SAMPLING": "weighted",
        "CURRICULUM_BOUNDARY_FRACS": "0.75",
        "CURRICULUM_TRANSITION_FRAC": "0.05",
        "CURRICULUM_STRUCTURAL_MARGIN_FRAC": "0.02",
        "CURRICULUM_PHASE0_WEIGHTS": "38,40,22",
        "CURRICULUM_PHASE1_WEIGHTS": "41,26,33",
        "CURRICULUM_PHASE2_WEIGHTS": "41,26,33",
        "CURRICULUM_PHASE3_WEIGHTS": "41,26,33",
        "CURRICULUM_PHASE0_FIM": "0.55,0.00,0.45",
        "CURRICULUM_PHASE1_FIM": "0.75,0.00,0.70",
        "CURRICULUM_PHASE2_FIM": "0.75,0.00,0.70",
        "CURRICULUM_PHASE3_FIM": "0.75,0.00,0.70",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    fixed.update(LOCKED_OPTIMIZER_ENV)
    fixed.update(LOCKED_MTP_ENV)
    try:
        _eff_block_size = int(os.environ.get("BLOCK_SIZE", fixed["BLOCK_SIZE"]))
    except ValueError:
        _eff_block_size = 16384
    try:
        _eff_logical_ctx = int(os.environ.get("LOGICAL_CONTEXT_SIZE", fixed["LOGICAL_CONTEXT_SIZE"]))
    except ValueError:
        _eff_logical_ctx = _eff_block_size
    fixed["MTP_PAD_TO_MULTIPLE"] = str(min(16384, max(16, _eff_block_size)))
    if _eff_logical_ctx <= _eff_block_size:
        fixed["HISA_ENABLED"] = "0"

    fixed.setdefault("STRUCTURED_DATA_PATH", resolve_default_structured_data_path(resolved_root))

    caller_overrides = {
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_CUDA_ALLOC_CONF",
        "STRUCTURED_DATA_PATH", "TOKENIZER",
        "RAW_DATA_SOURCES", "DATALOADER_NUM_WORKERS", "DATALOADER_PREFETCH_FACTOR",
        "KDA_STRICT_AUDIT", "KDA_RUNTIME_FILE_VERIFY",
        "N_LAYER", "N_EMBD", "N_HEAD",
        "LOOP_STEPS",
        "UMOLT_ENABLED", "UMOLT_ENCODER_LAYERS", "UMOLT_NUM_LOOPS",
        "UMOLT_LOOP_LOSS_WEIGHTS", "UMOLT_DETACH_LOOP_FEEDBACK",
        "UMOLT_QK_NORM", "UMOLT_DEPTH_SOURCES", "UMOLT_DECODER_GDN2_MODE",
        "MOLA_BACKEND", "MOLA_REQUIRE_TRITON",
        "MOLA_CUDA_GLUE", "MOLA_REQUIRE_CUDA_GLUE",
        "UMOLT_FUSED_MLA_FRONTEND", "UMOLT_REQUIRE_FUSED_MLA_FRONTEND",
        "LOG_INTERVAL", "LOG_VERBOSE",
        "MUON_LR", "MUON_MOMENTUM", "MUON_NS_STEPS", "MUON_NESTEROV",
        "MUON_WEIGHT_DECAY", "MUON_AUX_WEIGHT_DECAY",
        "LEARNING_RATE", "MIN_LR", "WARMUP_STEPS",
        "LR_SCHEDULE", "LR_DECAY_FRAC", "LR_DECAY_STEPS", "LR_DECAY_SHAPE",
        "LR_REWARMUP_START_STEP", "LR_REWARMUP_STEPS", "DDP_BUCKET_MB", "DDP_CPU_THREADS_PER_RANK",
        "GRAD_CLIP_NORM", "LION_BETA1", "LION_BETA2", "BNB_MIN_8BIT_SIZE",
        "MICRO_BATCH_SIZE", "GRAD_ACCUM_STEPS", "MTP_LOSS_WEIGHT", "INIT_STD", "SEED",
        "SWANLAB_ENABLED", "SWANLAB_PROJECT", "SWANLAB_EXPERIMENT_NAME",
        "SWANLAB_MODE", "SWANLAB_LOGDIR", "SWANLAB_GROUP",
        "SWANLAB_TAGS", "SWANLAB_WORKSPACE", "SWANLAB_LOG_INTERVAL",
        "LONG_TRAIN_SAVE_FINAL_CHECKPOINT", "LONG_TRAIN_SAVE_ON_STOP",
        "SAVE_ON_STOP",
        "TRAIN_PRESET", "TRAIN_CONFIG", "TRAIN_STAGE", "CURRICULUM_CONFIG",
        "FP32_GRAD_FLUSH_INTERVAL", "FP32_GRAD_ACCUM_STORAGE",
        "EXTERNAL_VAL_DIR", "EVAL_INTERVAL", "EVAL_MAX_GROUPS",
        "SAVE_BEST_CHECKPOINT", "BEST_CHECKPOINT_PATH",
        "CURRICULUM_TOTAL_STEPS",
        "CURRICULUM_SOURCE_SAMPLING", "CURRICULUM_BOUNDARY_FRACS",
        "CURRICULUM_TRANSITION_FRAC", "CURRICULUM_STRUCTURAL_MARGIN_FRAC",
        "CURRICULUM_PHASE0_WEIGHTS", "CURRICULUM_PHASE1_WEIGHTS",
        "CURRICULUM_PHASE2_WEIGHTS", "CURRICULUM_PHASE3_WEIGHTS",
        "CURRICULUM_PHASE0_FIM", "CURRICULUM_PHASE1_FIM",
        "CURRICULUM_PHASE2_FIM", "CURRICULUM_PHASE3_FIM",
        "NSYS_CAPTURE", "NSYS_NVTX", "TORCH_PROFILE",
        "TRAIN_NCU_MLA_DEBUG", "TRAIN_NCU_MLA_LAYER", "TRAIN_NCU_MLA_WARMUP", "TRAIN_NCU_MLA_CAPTURE_ITERS",
        "TRAIN_NCU_MLA_TORCH_PROFILE",
        "LANDMARK_BWD_IMPL", "LANDMARK_REMOTE_ROUTE_TILE", "CUTCE_DENSE_IGNORE",
        "BLOCK_SIZE", "LOGICAL_CONTEXT_SIZE", "MTP_PAD_TO_MULTIPLE",
        "LONG_TRAIN_ALLOW_CONTEXT_EXTENSION",
        "LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "LOCAL_COMPILE_GLUE", "LOCAL_COMPILE_REQUIRE",
        "LOSS_BACKEND", "FUSED_CHUNKED_CE_CHUNK_SIZE", "FUSED_CHUNKED_CE_REQUIRE_TRITON",
        "FUSED_CHUNKED_CE_FP8", "FUSED_CHUNKED_CE_REQUIRE_FP8", "CUTCE_FUSE_MAIN_MTP",
        "CUTCE_ZERO_SPILL", "CUTCE_REQUIRE_ZERO_SPILL",
        "CUTCE_FILTER_EPS", "CUTCE_REQUIRE_SM120_STATIC",
        "CUTCE_DISABLE_OVERLAY", "CUTCE_USE_OVERLAY",
        "CUTCE_ALLOW_LEGACY_OVERLAY",
        "HISA_ENABLED", "HISA_BLOCK_TOP_M", "HISA_TOKEN_TOP_K",
        "GDN2_SAFE_GATE", "GDN2_GATE_LOWER_BOUND", "GDN2_BETA_GUARD", "GDN2_BETA_GUARD_MARGIN", "GDN2_REQUIRE_FLA",
        "R22_MUON_GROUP_SIZE", "R22_MUON_GROUP_MAX_MIN_DIM",
        "MUON_TRITON_FUSED", "MUON_REQUIRE_TRITON_FUSED",
        "MUON_NS_ALGO", "MUON_TURBO_STEPS", "MUON_MATRIX_SCHEDULE", "MUON_OFFLOAD_CPU",
        "GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE", "MTP_CHECKPOINT_BLOCK",
        "FLA_REQUIRE_VERSION", "TRITON_REQUIRE_VERSION", "RMSNORM_BACKEND",
        "FUSED_MLP",
        "CUDA_GRAPH_MODEL",
        "FP8_ENABLED", "FP8_SCOPE", "FP8_INCLUDE_MTP", "FP8_MLP_CHECKPOINT",
        "FP8_MLP_COMPRESS_ACT", "FP8_MLP_FUSE_RESIDUAL_ADD", "FP8_MLP_FUSE_RESIDUAL_OUT",
        "ACT_OFFLOAD_MLP", "ACT_OFFLOAD_PREFETCH_HORIZON", "ACT_OFFLOAD_MIN_MIB",
        "ACT_OFFLOAD_MAX_GIB", "ACT_OFFLOAD_REQUIRE",
        "RESIDUAL_GRAD_PASSTHROUGH", "REQUIRE_RESIDUAL_GRAD_PASSTHROUGH",
        "FP8_WGRAD_ACCUM_INPLACE", "FP8_MLP_BW_V2", "FP8_SKIP_DEAD_CKPT_COLWISE",
        "FP8_FUSED_GDN2_FRONTEND_NORM", "FP8_TE_LINEAR_INPLACE_WGRAD", "FP8_REQUIRE_COMPRESSED_MLP",
        "FP8_BATCH_SCALE_INV", "FP8_REQUIRE_BATCH_SCALE_INV",
        "FP8_REQUIRE_FULL_COVERAGE", "MLA_QKV_A_PRECISION", "MLA_RECOMPUTE_PREFIX",
        "MLA_FUSED_PIPELINE", "MLA_GATE_O_MODE", "MLA_DKDV_CONFIG", "MLA_DKDV_HOIST_DP", "MLA_REQUIRE_DKDV_QT64", "MLA_REQUIRE_FUSED",
        "MLA_FUSED_REMOTE_ROUTER", "MLA_REQUIRE_FUSED_REMOTE_ROUTER",
        "MLA_FP8_FUSED_PIPELINE", "MLA_REQUIRE_FP8_FUSED_PIPELINE",
        "MLA_FUSE_IN_NORM", "MLA_SLIM_SAVED_ACT",
        "MLA_SM120_FP8_ATTN", "MLA_SM120_FP8_ACCUM", "MLA_REQUIRE_SM120_FP8_ATTN", "MLA_SM120_ATTN_BUILD_DIR",
        "TE_REQUIRE_VERSION",
        "TE_FP8_RECIPE", "TE_FP8_FORMAT", "TE_FP8_MARGIN", "TE_FP8_AMAX_HISTORY_LEN",
        "TE_FP8_AMAX_COMPUTE_ALGO", "TE_FP8_REDUCE_AMAX", "TE_FP8_CACHE_WEIGHTS", "SM120_FP4_ENABLED",
        "STEP_BOUNDARY_GC", "STEP_BOUNDARY_GC_INTERVAL",
        "MLA_FUSE_GATE_O_PROJ", "MUON_COMPILE",
        "KDA_MIXER", "GDN2_FUSED", "GDN2_FUSE_IN_NORM",
        "GDN2_HEAD_DIM", "GDN2_EXPAND_V", "GDN2_NUM_V_HEADS", "GDN2_BW_RANK",
        "GDN2_DECAY_PRECISION", "GDN2_BW_PRECISION", "GDN2_OUT_GATE_PRECISION", "GDN2_FGBW_DOWN_PRECISION",
        "GDN2_CHECKPOINT_EXCLUDE_O_PROJ", "GDN2_DISABLE_INTERNAL_RECOMPUTE",
        "GDN2_INTERNAL_RECOMPUTE_MODE", "GDN2_OUTER_CKPT_LAYERS",
        "MLP_RECOMPUTE_FC1", "MLP_RECOMPUTE_FC1_LAYERS", "RECOMPUTE_VRAM_BUDGET_FRAC",
        "GDN2_FUSED_FWD_INTRA", "GDN2_FUSED_FWD_INTRA_WY", "GDN2_FUSED_BW_IN_KERNEL",
        "GDN2_FUSED_FWD_O_NORM", "GDN2_FUSED_O_PROJ_FP8_E4M3", "GDN2_FUSED_DQKV_FP8_E5M2",
        "GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2",
        "GDN2_FUSED_BWD_INTRA_GATE",
        "GDN2_FWD_INTRA_BK", "GDN2_FWD_INTRA_WARPS", "GDN2_FWD_INTRA_STAGES",
        "GDN2_OUTER_SAVE_O_FOR_REPLAY", "GDN2_O_NORM_DEAD_STORE_ELIM", "GDN2_RECOMPUTE_LOWRANK_GATES",
        "GDN2_BWD_INTRA_BK", "GDN2_BWD_INTRA_WARPS", "GDN2_BWD_INTRA_STAGES",
        "GDN2_SAFE_GATE_PRECISION", "GDN2_FWD_SAFE_GATE_PRECISION", "GDN2_BWD_SAFE_GATE_PRECISION",
        "GDN2_FP8_SPLIT_IN_PROJ", "GDN2_FP8_FUSE_FG_DOWN",
        "GDN2_FP8_FUSED_SPLIT_FRONTEND", "GDN2_REQUIRE_FP8_FUSED_FRONTEND",
        "TE_FP8_DGRAD_FAST_ACCUM", "TE_FP8_WGRAD_FAST_ACCUM",
        "GDN2_FUSED_CONV_BWD", "GDN2_CONV_BWD_WARPS",
        "GDN2_INTRA_BF16_DOT", "GDN2_BWD_DA_BF16", "GDN2_BWD_INTERMEDIATE_BF16",
        "GDN2_BWD_FACTORED_WY", "GDN2_REQUIRE_BWD_FACTORED_WY", "GDN2_BWD_WY_TILE",
        "GDN2_BWD_FUSE_DAV", "GDN2_REQUIRE_BWD_FUSE_DAV", "GDN2_FWD_FUSE_H_O_PRE",
        "GDN2_FWD_INTRA_PERSISTENT_G", "GDN2_BWD_INTRA_PERSISTENT_G", "GDN2_REQUIRE_WAVE17_FUSIONS",
        "GDN2_FWD_INTRA_PERS_CTAS_PER_SM", "GDN2_FWD_INTRA_PERS_WARPS", "GDN2_FWD_INTRA_PERS_MAXNREG",
        "GDN2_RECOMPUTE_SKIP_CORE", "GDN2_PERSISTENT_BK64",
        "GDN2_FUSED_LOWRANK_UP", "GDN2_FUSED_LOWRANK_OUT_GATE", "GDN2_SAVE_B_GUARDED_H_ONLY", "GDN2_FUSED_RMSNORM_FP8_NOG",
        "GDN2_CONV_PACK_QK2",
        "GDN2_CUDA_CONV_NORM_BWD", "GDN2_REQUIRE_CUDA_CONV_NORM_BWD",
        "GDN2_CUDA_PTXAS_VERBOSE", "GDN2_CUDA_BUILD_VERBOSE",
        "GDN2_CUDA_BUILD_DIR",
        "FP8_SM120_GEMM_BUILD_DIR",
        "SM120_FP8_GEMM",
        "SM120_FP8_GEMM_MODE",
        "SM120_FP8_FPROP_MODE",
        "SM120_FP8_DGRAD_MODE",
        "SM120_FP8_WGRAD_MODE",
        "SM120_FP8_GEMM_TILE",
        "SM120_FP8_SPLIT_K",
        "SM120_REQUIRE_FP8_GEMM",
        "SM120_FP8_PRECISION_RECOVERY",
        "SM120_FP8_RECOVERY_REQUIRE",
        "SM120_FP8_RECOVERY_COOLDOWN_STEPS",
        "SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS",
        "SM120_FP8_RECOVERY_ANNEAL_FRAC",
        "SM120_FP8_RECOVERY_GRAD_SPIKE_RATIO",
        "SM120_FP8_RECOVERY_UNDERFLOW_THRESH",
        "SM120_FP8_RECOVERY_CHECK_INTERVAL",
        "SM120_FP8_RECOVERY_SKIP_NONFINITE",
        "SM120_FP8_RECOVERY_PROBE_INTERVAL",
        "SM120_FP8_MLP_EPILOGUE",
        "SM120_REQUIRE_FP8_MLP_EPILOGUE",
        "SM120_FP8_CE",
        "SM120_REQUIRE_FP8_CE",
        "SM120_FP8_CE_FWD",
        "SM120_FP8_CE_FWD_MODE",
        "SM120_REQUIRE_FP8_CE_FWD",
        "GDN2_CUDA_RMSNORM_GATE_BWD", "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD",
        "GDN2_CUDA_CONV_LOWRANK_INTRA_WY", "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY",
        "GDN2_CUDA_RECOMPUTE_GATE_WY", "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY",
        "GDN2_CUDA_FWD_H_O_RMSNORM", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM",
        "GDN2_CUDA_BWD_CP_FUSED", "GDN2_REQUIRE_CUDA_BWD_CP_FUSED",
        "GDN2_FUSED_LOWRANK_GEMM", "GDN2_REQUIRE_FUSED_LOWRANK_GEMM",
        "GDN2_INTRACARD_CP", "GDN2_REQUIRE_INTRACARD_CP",
        "GDN2_INTRACARD_CP_BUILD_DIR",
        "GDN2_INTRACARD_CP_PARTITIONS", "GDN2_INTRACARD_CP_DECAY_TOL_LOG2",
        "GDN2_INTRACARD_CP_CACHE", "GDN2_INTRACARD_CP_REUSE_REPLAY", "GDN2_INTRACARD_CP_AUTOCP_MARGIN",
        "GDN2_INTRACARD_CP_FORCE", "GDN2_INTRACARD_CP_STAGE3_WARPS",
        "GDN2_INTRACARD_CP_STAGE3_STAGES", "GDN2_INTRACARD_CP_PTXAS_VERBOSE",
        "GDN2_INTRACARD_CP_BUILD_VERBOSE",
        "GDN2_REQUIRE_FUSED",
        "KDA_BLOCK_CHECKPOINT", "KDA_BLOCK_CHECKPOINT_STRIDE", "KDA_BLOCK_CHECKPOINT_OFFSET",
        "KDA_PRECISION", "KDA_QKV_PRECISION", "KDA_O_PRECISION", "KDA_GATE_PROJ_PRECISION",
        "KDA_COMPUTE_DTYPE", "KDA_GATE_DTYPE", "KDA_STATE_DTYPE", "KDA_NORM_DTYPE",
    }
    for name, value in fixed.items():
        if name == "PYTORCH_CUDA_ALLOC_CONF" and os.environ.get("PYTORCH_ALLOC_CONF"):
            continue
        if name in caller_overrides:
            os.environ.setdefault(name, str(value))
        else:
            os.environ[name] = str(value)

    persist_root_raw = os.environ.get("SPEED_PERSIST_DIR", "").strip()
    if persist_root_raw:
        persist_root = Path(persist_root_raw)
        if persist_root.is_dir():
            if not os.environ.get("TRITON_CACHE_DIR", "").strip():
                triton_cache = persist_root / ".triton_cache"
                os.environ["TRITON_CACHE_DIR"] = str(triton_cache)
                triton_cache.mkdir(parents=True, exist_ok=True)
            build_dir = persist_root / "speed" / "build"
            build_dir.mkdir(parents=True, exist_ok=True)
            for bvar in (
                "GDN2_CUDA_BUILD_DIR",
                "GDN2_INTRACARD_CP_BUILD_DIR",
                "FP8_SM120_GEMM_BUILD_DIR",
                "MLA_SM120_ATTN_BUILD_DIR",
            ):
                if not os.environ.get(bvar, "").strip():
                    os.environ[bvar] = str(build_dir)

    if LONG_TRAIN:
        os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "1")
    else:
        os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "0")
    configure_ddp_cpu_threads()


def _visible_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, int(os.cpu_count() or 1))


def configure_ddp_cpu_threads() -> int | None:
    """Cap per-rank OpenMP/BLAS threads under multi-GPU DDP before torch/numpy import.

    Container environments often export ``OMP_NUM_THREADS=<all_cpus>`` (e.g. 64). Under
    multi-rank DDP (e.g. 4 ranks x 64 threads = 256 threads on 64 vCPUs), CPU grad flushes
    and host-offloaded Muon steps suffer severe OpenMP spin-lock thrashing.
    """
    local_ws_raw = os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1")).strip()
    try:
        local_ws = max(1, int(local_ws_raw or "1"))
    except ValueError:
        local_ws = 1
    if local_ws <= 1:
        return None

    policy = os.environ.get("DDP_CPU_THREADS_PER_RANK", "auto").strip().lower()
    if policy in ("0", "off", "false", "none"):
        return None

    thread_vars = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    avail_cpus = _visible_cpu_count()
    if policy in ("", "auto"):
        # Reserve half of visible CPUs for DataLoader workers, NCCL proxy threads, and OS.
        max_safe = max(1, min(16, avail_cpus // (2 * local_ws)))
        clamped_from: int | None = None
        eff_target = max_safe
        for var in thread_vars:
            raw = os.environ.get(var, "").strip()
            try:
                cur = int(raw) if raw else 0
            except ValueError:
                cur = 0
            if cur <= 0 or cur > max_safe:
                if cur > max_safe and (clamped_from is None or cur > clamped_from):
                    clamped_from = cur
                os.environ[var] = str(max_safe)
            elif var == "OMP_NUM_THREADS":
                eff_target = cur
        if clamped_from is not None and is_rank0():
            log_rank0(
                f"⚙️ Capped multi-GPU CPU threads/rank: {clamped_from} -> {max_safe} "
                f"(local_world_size={local_ws}, cpus={avail_cpus})"
            )
        return eff_target

    try:
        explicit = int(policy)
    except ValueError as exc:
        raise RuntimeError(
            f"DDP_CPU_THREADS_PER_RANK must be 'auto', '0'/'off', or a positive int, got {policy!r}"
        ) from exc
    if explicit < 1:
        raise RuntimeError(
            f"DDP_CPU_THREADS_PER_RANK must be >= 1 when numeric, got {explicit}"
        )
    for var in thread_vars:
        os.environ[var] = str(explicit)
    return explicit


def apply_gdn2_runtime_defaults(*, is_sm120: bool, use_fp8: bool) -> None:
    """Apply canonical GDN-2 + SM120 FP8 runtime defaults without overriding caller env vars."""
    base_defaults = {
        "GDN2_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_CACHE": "1",
        "GDN2_INTRACARD_CP_PARTITIONS": "auto",
        "GDN2_INTRACARD_CP_REUSE_REPLAY": "1",
        "LOCAL_COMPILE_GLUE": "1",
        "FP8_BATCH_SCALE_INV": "1",
        "TE_FP8_REDUCE_AMAX": "auto",
        "STEP_BOUNDARY_GC": "1",
        "STEP_BOUNDARY_GC_INTERVAL": "50",
        "ACT_OFFLOAD_MLP": "auto",
        "ACT_OFFLOAD_PREFETCH_HORIZON": "2",
        "ACT_OFFLOAD_MIN_MIB": "8",
        "ACT_OFFLOAD_MAX_GIB": "auto",
        "ACT_OFFLOAD_REQUIRE": "0",
        "FP32_GRAD_FLUSH_INTERVAL": "auto",
        "FP32_GRAD_ACCUM_STORAGE": "auto",
    }
    for k, v in base_defaults.items():
        os.environ.setdefault(k, v)
    if is_sm120 and use_fp8:
        os.environ.setdefault("SM120_FP8_GEMM", "all")
        if os.environ.get("SM120_FP8_GEMM", "0").strip().lower() != "0":
            for k, v in (
                ("SM120_FP8_GEMM_MODE", "p8_k256"),
                ("TE_FP8_FORMAT", "e4m3"),
                ("TE_FP8_MARGIN", "5"),
                ("SM120_FP8_MLP_EPILOGUE", "1"),
                ("MLA_SM120_FP8_ATTN", "all"),
                ("MLA_SM120_FP8_ACCUM", "f32"),
                ("SM120_FP8_CE_FWD", "1"),
                ("SM120_FP8_CE_FWD_MODE", "f32_ctrl"),
            ):
                os.environ.setdefault(k, v)


def verify_local_runtime_files(root: Path | None = None) -> None:
    """Fail closed if a bundled kernel/overlay changed after packaging."""
    resolved_root = Path(root).resolve() if root is not None else REPO_ROOT
    manifest_path = resolved_root / "runtime_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Runtime manifest is missing: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = payload.get("files", {})
    if not isinstance(files, dict) or not files:
        raise RuntimeError("Runtime manifest contains no files")
    failures = []
    for relative, expected in sorted(files.items()):
        path = resolved_root / relative
        if not path.is_file():
            failures.append(f"missing:{relative}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            failures.append(f"sha256:{relative}:{digest}!={expected}")
    if failures:
        raise RuntimeError("Bundled runtime integrity failed: " + "; ".join(failures))


def bootstrap_package_paths(root: Path | None = None) -> None:
    """Install package-local overlays without requiring PYTHONPATH shell plumbing."""
    resolved_root = Path(root).resolve() if root is not None else REPO_ROOT
    speed = resolved_root / "speed"
    source_site = os.environ.get("SOURCE_SITE", "").strip()
    if not source_site:
        try:
            source_site = str(Path(importlib_metadata.distribution("fla-core").locate_file("")).resolve())
            os.environ["SOURCE_SITE"] = source_site
        except importlib_metadata.PackageNotFoundError:
            source_site = ""

    desired = [
        speed / "overlays" / "fla",
    ]
    bundled_fla = resolved_root / "fla"
    if bundled_fla.is_dir():
        desired.append(bundled_fla)
    if source_site:
        desired.append(Path(source_site))
    for path in reversed(desired):
        raw = str(path)
        while raw in sys.path:
            sys.path.remove(raw)
        sys.path.insert(0, raw)


def acquire_gpu_lock() -> None:
    """Acquire an exclusive per-GPU flock for this process."""
    global _GPU_LOCK_FD
    if os.environ.get("KDA_DISABLE_GPU_LOCK", "0") == "1":
        log_verbose("GPU lock disabled by KDA_DISABLE_GPU_LOCK=1")
        return

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    lock_path = os.environ.get("KDA_GPU_LOCK_FILE", f"/tmp/kda-sm120-exclusive-gpu{local_rank}.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise RuntimeError(
            f"GPU lock is already held: {lock_path}. "
            "Use KDA_DISABLE_GPU_LOCK=1 only when exclusivity is managed externally."
        ) from exc

    _GPU_LOCK_FD = fd

    def _release() -> None:
        global _GPU_LOCK_FD
        if _GPU_LOCK_FD is None:
            return
        try:
            fcntl.flock(_GPU_LOCK_FD, fcntl.LOCK_UN)
        finally:
            os.close(_GPU_LOCK_FD)
            _GPU_LOCK_FD = None

    atexit.register(_release)
    log_verbose(f"GPU lock acquired | {lock_path}")


def prepare_run_controls() -> None:
    """Resolve current run controls and strip conflicting CUDA debug overrides."""
    removed = []
    for name in FORBIDDEN_RUNTIME_ENV:
        if name in os.environ:
            removed.append(name)
            os.environ.pop(name, None)
    if removed:
        log_rank0("Ignored stale CUDA debug overrides: " + ", ".join(sorted(removed)))

    if LONG_TRAIN:
        total_steps = int(os.environ.get("LONG_TRAIN_TOTAL_STEPS", "500"))
        if total_steps <= 0:
            raise RuntimeError("LONG_TRAIN_TOTAL_STEPS must be > 0")
        checkpoint_interval = int(
            os.environ.get("LONG_TRAIN_CHECKPOINT_INTERVAL", "50")
        )
        if checkpoint_interval <= 0:
            raise RuntimeError("LONG_TRAIN_CHECKPOINT_INTERVAL must be > 0")
        checkpoint_path = os.environ.get("LONG_TRAIN_CHECKPOINT_PATH", "").strip()
        if not checkpoint_path:
            raise RuntimeError("LONG_TRAIN_CHECKPOINT_PATH must be set for long training")

        os.environ["MAX_STEPS"] = str(total_steps)
        os.environ["CHECKPOINT_INTERVAL"] = str(checkpoint_interval)
        save_final = os.environ.get("LONG_TRAIN_SAVE_FINAL_CHECKPOINT", "1") == "1"
        os.environ["SAVE_FINAL_CHECKPOINT"] = "1" if save_final else "0"
        os.environ["CHECKPOINT_PATH"] = checkpoint_path
        os.environ["FINAL_CHECKPOINT_PATH"] = os.environ.get(
            "LONG_TRAIN_FINAL_CHECKPOINT_PATH", checkpoint_path + ".final"
        )
        warmstart = os.environ.get("LONG_TRAIN_MODEL_WARMSTART", "").strip()
        if warmstart:
            os.environ["MODEL_WARMSTART"] = warmstart
        log_rank0(
            "Long-train mode | "
            f"steps={total_steps} checkpoint_interval={checkpoint_interval} "
            f"checkpoint={checkpoint_path}"
        )
    else:
        max_steps = int(os.environ.get("MAX_STEPS", "6"))
        if max_steps <= 0:
            raise RuntimeError("MAX_STEPS must be > 0")
        os.environ["MAX_STEPS"] = str(max_steps)
        os.environ.setdefault("CHECKPOINT_INTERVAL", "1000000")
        os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "0")
        log_rank0(f"Short run | steps={max_steps}")


def prepare_runtime(entry_file: Path | str | None = None) -> Path:
    """Execute full production startup bootstrap before importing torch/speed.*."""
    global LONG_TRAIN, REPO_ROOT
    suppress_pynvml_deprecation_warning()
    LONG_TRAIN = os.environ.get("LONG_TRAIN", "0") == "1"
    if entry_file is not None:
        entry_path = Path(entry_file).resolve()
        REPO_ROOT = entry_path.parent
    else:
        entry_path = None
        REPO_ROOT = Path(__file__).resolve().parents[2]

    apply_production_defaults(REPO_ROOT)
    if os.environ.get("KDA_RUNTIME_FILE_VERIFY", "0") == "1":
        verify_local_runtime_files(REPO_ROOT)
    bootstrap_package_paths(REPO_ROOT)
    acquire_gpu_lock()
    prepare_run_controls()
    if entry_path is not None:
        log_verbose(f"Entrypoint | {entry_path}")
    return REPO_ROOT
