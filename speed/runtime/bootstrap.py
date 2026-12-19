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
    legacy = Path("/home/zjr1236/data/tokenizer_64k/tokenizer.json")
    if legacy.is_file():
        return str(legacy)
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
    legacy = Path("/home/zjr1236/data/pretrain_semantic_structured_1b")
    if legacy.is_dir():
        return str(legacy)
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
    "BNB_MIN_8BIT_SIZE": "4096",
}

LOCKED_MTP_ENV: dict[str, str] = {
    "MTP_FP8_AB_MODE": "0",
    "FP8_INCLUDE_MTP": "1",
    "MTP_PAD_TO_MULTIPLE": "16384",
}

FORBIDDEN_RUNTIME_ENV: set[str] = {
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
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

    mode = os.environ.get("KDA_MODE", "r29_fused")
    os.environ["KDA_MODE"] = mode
    if mode == "wgrad2_muon":
        print(
            "⚠️ R29.1 train.py is running under legacy KDA_MODE=wgrad2_muon; "
            "the R29 split-conv and fused-FC1 kernels are disabled in this mode. "
            "Use the full R29.1 train.sh (KDA_MODE=r29_fused) for the new operators."
        )

    mode_profiles: dict[str, dict[str, str]] = {
        "baseline": {
            "SM120_FP4_WGRAD_LANES": "1",
            "MUON_MATRIX_SCHEDULE": "production",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
        "wgrad2": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "production",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
        "wgrad2_muon": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
        "r27_positive": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
        "r28_positive": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
        "r29_fused": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "4",
            "KDA_FUSED_CONV_PACK_BT": "32",
            "KDA_FUSED_CONV_PACK_WARPS": "4",
            "R22_FP4_WEIGHT_PREFETCH": "1",
            "R22_FP4_WGRAD_GEMM_ACCUM": "1",
            "R29_SPLIT_CONV_BWD": "1",
            "R29_FUSED_FC1_SILU_FP4": "1",
        },
        "r29_ab_legacy_conv": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "1",
        },
        "r29_ab_legacy_fc1": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "1",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
        "memory_perf": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
        "extreme": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "4",
            "KDA_FUSED_CONV_PACK_BT": "32",
            "KDA_FUSED_CONV_PACK_WARPS": "4",
            "R22_FP4_WEIGHT_PREFETCH": "1",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
        "extreme_accum": {
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "4",
            "KDA_FUSED_CONV_PACK_BT": "32",
            "KDA_FUSED_CONV_PACK_WARPS": "4",
            "R22_FP4_WEIGHT_PREFETCH": "1",
            "R22_FP4_WGRAD_GEMM_ACCUM": "1",
            "R29_SPLIT_CONV_BWD": "0",
            "R29_FUSED_FC1_SILU_FP4": "0",
        },
    }
    if mode not in mode_profiles:
        raise RuntimeError(
            "KDA_MODE must be baseline|wgrad2|wgrad2_muon|r27_positive|r28_positive|r29_fused|r29_ab_legacy_conv|r29_ab_legacy_fc1|memory_perf|extreme|extreme_accum; "
            f"got {mode!r}"
        )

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

    fixed: dict[str, str] = {
        "KDA_GPU_IS_EXCLUSIVE": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "CUDA_GRAPH_MODEL": "0",
        "MICRO_BATCH_SIZE": "1",
        "GRAD_ACCUM_STEPS": "64",
        "BLOCK_SIZE": "16384",
        "LOGICAL_CONTEXT_SIZE": "65536",
        "N_LAYER": "32",
        "LOOP_STEPS": "2",
        "N_EMBD": "1280",
        "N_HEAD": "20",
        "KDA_HEAD_DIM": "128",
        "VOCAB_SIZE": "65536",
        "SM120_FP4_SHARED_GRAD_SCRATCH": "1",
        "SM120_FP4_SHARED_RECOMPUTE_FC2": "1",
        "SM120_FP4_MANUAL_GRAD_ACCUMULATION": "1",
        "SM120_FP4_PARALLEL_WGRAD": "1",
        "SM120_FP4_KDA_QKV": "1",
        "SM120_FP4_KDA_O": "1",
        "R26_EPHEMERAL_MLP_Q_LN": "1",
        "R26_EPHEMERAL_MLP_FC2_INPUT": "1",
        "R26_RECOMPUTE_KDA_O_INPUT": "0",
        "R28_KDA_O_WGRAD_ONLY": "1",
        "R28_MLA_MLP_OUTER_CHECKPOINT": "0",
        "R29_SPLIT_CONV_BWD": "0",
        "R29_FUSED_FC1_SILU_FP4": "0",
        "SM120_SPLIT_CONV_EXTENSION_DIR": str(speed / "lib"),
        "R26_KDA_MEMO_RECOMPUTE_LAYERS": "",
        "R27_PACK_KDA_TRI_MEMO": "1",
        "CHECKPOINT_USE_REENTRANT": "0",
        "CHECKPOINT_PRESERVE_RNG_STATE": "0",
        "CHECKPOINT_DETERMINISM_CHECK": "none",
        "KDA_CHECKPOINT_SCOPE_EXPERIMENT": "attention",
        "KDA_CHECKPOINT_SCOPE": "attention",
        "KDA_BLOCK_CHECKPOINT": "auto" if fp8_default_on else "1",
        "KDA_BLOCK_CHECKPOINT_STRIDE": "auto" if fp8_default_on else "1",
        "KDA_BLOCK_CHECKPOINT_OFFSET": "0",
        "KDA_STRIDED_UNCHECKPOINTED": "1",
        "SM120_FP4_MTP_CHECKPOINT_SCOPE": "off",
        "MTP_CHECKPOINT_SCOPE_EXPERIMENT": "off",
        "MTP_CHECKPOINT_BLOCK": "0",
        "MTP_ENABLED": "1",
        "MTP_DEPTH": "1",
        "MTP_LOSS_WEIGHT": "0.1",
        "MTP_FP8_AB_MODE": "0",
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
        "GDN2_BWD_DA_BF16": "1",
        "GDN2_BWD_INTERMEDIATE_BF16": "1",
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
        "GDN2_TILELANG_WY_INTRA_FUSED": "auto",
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_TILELANG_CONV_NORM": "auto",
        "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        "GDN2_CUDA_WY_INTRA_BWD": "auto",
        "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "0",
        "GDN2_CUDA_CONV_NORM_FWD": "auto",
        "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "0",
        "GDN2_CUDA_CONV_NORM_BWD": "auto",
        "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "0",
        "GDN2_CUDA_BWD_DHU": "auto",
        "GDN2_REQUIRE_CUDA_BWD_DHU": "0",
        "GDN2_CUDA_PTXAS_VERBOSE": "0",
        "GDN2_CUDA_BUILD_VERBOSE": "0",
        "GDN2_CUDA_BUILD_DIR": "",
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
        "MLA_QKV_A_PRECISION": "bf16",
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
        "FP8_REQUIRE_FULL_COVERAGE": "0",
        "KDA_REPLAY_REUSE": "1",
        "KDA_FUSE_NORM_GATE": "1",
        "KDA_NORM_GATE_BWD_SPLIT_REDUCTION": "1",
        "KDA_NORM_GATE_BWD_HIERARCHICAL": "1",
        "KDA_DISABLE_INTERNAL_RECOMPUTE": "1",
        "KDA_REQUIRE_DISABLE_RECOMPUTE": "1",
        "KDA_DELTA_FORCE_BV": "0" if is_gdn2_mixer else "16",
        "KDA_REQUIRE_DELTA_BV16": "0" if is_gdn2_mixer else "1",
        "KDA_RTX5090_STATIC": "0" if is_gdn2_mixer else "1",
        "KDA_REQUIRE_RTX5090_POLICY": "0" if is_gdn2_mixer else "1",
        "KDA_REQUIRE_RTX5090_STATIC": "0",
        "KDA_D128_OPERATOR_AB_MODE": "0" if is_gdn2_mixer else "1",
        "KDA_DELTA_BWD_D128_STAGES": "0" if is_gdn2_mixer else "2",
        "KDA_GLA_FWD_D128_EMPTY_OUTPUT": "0" if is_gdn2_mixer else "1",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128": "0" if is_gdn2_mixer else "1",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128_BS": "32",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128_WARPS": "4",
        "KDA_INTRA_BWD_D128_BK": "0" if is_gdn2_mixer else "64",
        "KDA_TILELANG_WY_D128_BK": "32",
        "KDA_TILELANG_WY_D128_BV": "64",
        "KDA_TILELANG_WY_D128_WARPS": "8",
        "KDA_DELTA_FWD_D128_WARPS": "0" if is_gdn2_mixer else "4",
        "KDA_FUSED_CONV_L2NORM_D128": "1",
        "KDA_REQUIRE_FUSED_CONV_L2NORM_D128": "1",
        "KDA_LOGICAL_FUSED_CONV": "1",
        "KDA_LOGICAL_A_MEMO": "0",
        "KDA_D128_HISTORICAL_SOURCE_AB_MODE": "0",
        "FLA_TILELANG": "1",
        "FLA_REQUIRE_TILELANG": "1",
        "FLA_USE_TMA": "0",
        "FLA_DISABLE_BACKEND_DISPATCH": "0",
        "FLA_BACKEND_AB_MODE": "0",
        "FLA_BACKEND_LOG": "1",
        "KDA_REQUIRE_FLA": "1",
        "KDA_REQUIRE_GATE_BETA_FUSION": "1",
        "FLA_REQUIRE_VERSION": "0.5.1",
        "TRITON_REQUIRE_VERSION": PINNED_TRITON_VERSION,
        "CUTCE_BLOCKMAX_AB_MODE": "1",
        "CUTCE_SM120_BLOCKMAX_PREFILTER": "1",
        "CUTCE_FUSION_AB_MODE": "0",
        "CUTCE_REQUIRE_SM120_STATIC": "0",
        "CUTCE_ALLOW_LEGACY_OVERLAY": "0",
        "CUTCE_REQUIRED_SM120_TUNING_ID": "rtx5090-b16384-v128256-d1280-bf16-v2",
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
        "FLASH_ATTN_SM120_AB_MODE": "1",
        "FLASH_ATTN_REQUIRE_SM120_TUNE": "1",
        "FP8_ENABLED": "1" if fp8_default_on else "0",
        "SM120_FP4_ENABLED": "0" if fp8_default_on else "1",
        "FP8_MLP_CHECKPOINT": "auto",
        "FP8_MLP_COMPRESS_ACT": "1",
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
        "TE_FP8_RECIPE": "delayed",
        "TE_FP8_FORMAT": "hybrid",
        "TE_FP8_MARGIN": "0",
        "TE_FP8_AMAX_HISTORY_LEN": "16",
        "TE_FP8_AMAX_COMPUTE_ALGO": "max",
        "TE_FP8_CACHE_WEIGHTS": "1",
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
        "BNB_MIN_8BIT_SIZE": "4096",
        "R22_MUON_GROUP_MAX_MIN_DIM": "640",
        "MUON_TRITON_FUSED": "1",
        "MUON_REQUIRE_TRITON_FUSED": "0",
        "MUON_NS_ALGO": "turbo_aol",
        "MUON_TURBO_STEPS": "auto",
        "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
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
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SM120_NVFP4_EXTENSION_DIR": str(speed / "lib"),
        "KDA_D128_OVERLAY": str(speed / "overlays" / "fla"),
        "CUTCE_BLOCKMAX_OVERLAY": str(speed / "overlays" / "cutce"),
        "FLASH_ATTN_SM120_OVERLAY": str(speed / "overlays" / "flash"),
    }
    fixed.update(LOCKED_OPTIMIZER_ENV)
    fixed.update(LOCKED_MTP_ENV)
    fixed.update(mode_profiles[mode])

    fixed.setdefault("CODE_DATA_PATH", str((Path.cwd() / "data" / "code").resolve()))
    fixed.setdefault("WEB_DATA_PATH", str((Path.cwd() / "data" / "web").resolve()))
    fixed.setdefault("MATH_DATA_PATH", str((Path.cwd() / "data" / "math").resolve()))
    fixed.setdefault("STRUCTURED_DATA_PATH", resolve_default_structured_data_path(resolved_root))

    caller_overrides = {
        "CODE_DATA_PATH", "WEB_DATA_PATH", "MATH_DATA_PATH", "STRUCTURED_DATA_PATH", "TOKENIZER",
        "RAW_DATA_SOURCES", "DATALOADER_NUM_WORKERS", "DATALOADER_PREFETCH_FACTOR",
        "KDA_STRICT_AUDIT", "KDA_RUNTIME_FILE_VERIFY", "LOOP_STEPS",
        "NSYS_CAPTURE", "NSYS_NVTX", "TORCH_PROFILE",
        "TRAIN_NCU_MLA_DEBUG", "TRAIN_NCU_MLA_LAYER", "TRAIN_NCU_MLA_WARMUP", "TRAIN_NCU_MLA_CAPTURE_ITERS",
        "TRAIN_NCU_MLA_TORCH_PROFILE",
        "LANDMARK_BWD_IMPL", "LANDMARK_REMOTE_ROUTE_TILE", "CUTCE_DENSE_IGNORE", "LOGICAL_CONTEXT_SIZE",
        "LOSS_BACKEND", "FUSED_CHUNKED_CE_CHUNK_SIZE", "FUSED_CHUNKED_CE_REQUIRE_TRITON",
        "FUSED_CHUNKED_CE_FP8", "FUSED_CHUNKED_CE_REQUIRE_FP8", "CUTCE_FUSE_MAIN_MTP",
        "CUTCE_ZERO_SPILL", "CUTCE_REQUIRE_ZERO_SPILL",
        "CUTCE_FILTER_EPS", "CUTCE_REQUIRE_SM120_STATIC", "CUTCE_SM120_BLOCKMAX_PREFILTER",
        "CUTCE_BLOCKMAX_AB_MODE", "CUTCE_DISABLE_OVERLAY", "CUTCE_USE_OVERLAY",
        "CUTCE_ALLOW_LEGACY_OVERLAY",
        "HISA_ENABLED", "HISA_BLOCK_TOP_M", "HISA_TOKEN_TOP_K",
        "GDN2_SAFE_GATE", "GDN2_GATE_LOWER_BOUND", "GDN2_BETA_GUARD", "GDN2_BETA_GUARD_MARGIN", "GDN2_REQUIRE_FLA",
        "KDA_LOGICAL_FUSED_CONV", "KDA_LOGICAL_A_MEMO",
        "R22_MUON_GROUP_SIZE", "R22_MUON_GROUP_MAX_MIN_DIM",
        "MUON_TRITON_FUSED", "MUON_REQUIRE_TRITON_FUSED",
        "MUON_NS_ALGO", "MUON_TURBO_STEPS", "MUON_MATRIX_SCHEDULE",
        "GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE", "MTP_CHECKPOINT_BLOCK",
        "FLA_TILELANG", "FLA_REQUIRE_TILELANG", "FLA_REQUIRE_VERSION", "TRITON_REQUIRE_VERSION", "FLA_DISABLE_BACKEND_DISPATCH", "FLA_BACKEND_AB_MODE",
        "FUSED_MLP",
        "SM120_FP4_PARALLEL_WGRAD", "CUDA_GRAPH_MODEL",
        "FP8_ENABLED", "FP8_SCOPE", "FP8_INCLUDE_MTP", "FP8_MLP_CHECKPOINT",
        "FP8_MLP_COMPRESS_ACT", "FP8_MLP_FUSE_RESIDUAL_ADD", "FP8_MLP_FUSE_RESIDUAL_OUT",
        "RESIDUAL_GRAD_PASSTHROUGH", "REQUIRE_RESIDUAL_GRAD_PASSTHROUGH",
        "FP8_WGRAD_ACCUM_INPLACE", "FP8_MLP_BW_V2", "FP8_SKIP_DEAD_CKPT_COLWISE",
        "FP8_FUSED_GDN2_FRONTEND_NORM", "FP8_TE_LINEAR_INPLACE_WGRAD", "FP8_REQUIRE_COMPRESSED_MLP",
        "FP8_REQUIRE_FULL_COVERAGE", "MLA_QKV_A_PRECISION", "MLA_RECOMPUTE_PREFIX",
        "MLA_FUSED_PIPELINE", "MLA_GATE_O_MODE", "MLA_DKDV_CONFIG", "MLA_DKDV_HOIST_DP", "MLA_REQUIRE_DKDV_QT64", "MLA_REQUIRE_FUSED",
        "MLA_FUSED_REMOTE_ROUTER", "MLA_REQUIRE_FUSED_REMOTE_ROUTER",
        "MLA_FP8_FUSED_PIPELINE", "MLA_REQUIRE_FP8_FUSED_PIPELINE",
        "MLA_FUSE_IN_NORM", "MLA_SLIM_SAVED_ACT",
        "TE_FP8_RECIPE", "TE_FP8_FORMAT", "TE_FP8_MARGIN", "TE_FP8_AMAX_HISTORY_LEN",
        "TE_FP8_AMAX_COMPUTE_ALGO", "TE_FP8_CACHE_WEIGHTS", "SM120_FP4_ENABLED",
        "MLA_FUSE_GATE_O_PROJ", "R22_FP4_WEIGHT_PREFETCH", "R22_FP4_WGRAD_GEMM_ACCUM",
        "KDA_FUSED_CONV_PACK_BT", "KDA_FUSED_CONV_PACK_WARPS", "MUON_COMPILE",
        "KDA_MIXER", "GDN2_FUSED", "GDN2_FUSE_IN_NORM",
        "GDN2_HEAD_DIM", "GDN2_EXPAND_V", "GDN2_NUM_V_HEADS", "GDN2_BW_RANK",
        "GDN2_DECAY_PRECISION", "GDN2_BW_PRECISION", "GDN2_OUT_GATE_PRECISION",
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
        "GDN2_TILELANG_WY_INTRA_FUSED", "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED",
        "GDN2_TILELANG_CONV_NORM", "GDN2_REQUIRE_TILELANG_CONV_NORM",
        "GDN2_CUDA_WY_INTRA_BWD", "GDN2_REQUIRE_CUDA_WY_INTRA_BWD",
        "GDN2_CUDA_CONV_NORM_FWD", "GDN2_REQUIRE_CUDA_CONV_NORM_FWD",
        "GDN2_CUDA_CONV_NORM_BWD", "GDN2_REQUIRE_CUDA_CONV_NORM_BWD",
        "GDN2_CUDA_BWD_DHU", "GDN2_REQUIRE_CUDA_BWD_DHU",
        "GDN2_CUDA_PTXAS_VERBOSE", "GDN2_CUDA_BUILD_VERBOSE",
        "GDN2_CUDA_BUILD_DIR",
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
        "SM120_FP4_KDA_QKV", "SM120_FP4_KDA_O",
    }
    for name, value in fixed.items():
        if name in caller_overrides:
            os.environ.setdefault(name, str(value))
        else:
            os.environ[name] = str(value)

    if Path("/output/train").is_dir():
        cur_triton_cache = os.environ.get("TRITON_CACHE_DIR", "").strip()
        if not cur_triton_cache or cur_triton_cache == "/root/.triton" or cur_triton_cache.startswith("/root/.triton/"):
            target_triton_cache = "/output/train/.triton_cache"
            os.environ["TRITON_CACHE_DIR"] = target_triton_cache
            try:
                Path(target_triton_cache).mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

    if LONG_TRAIN:
        os.environ.setdefault("FRESH_RUN", "0")
        os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "1")
    else:
        os.environ.setdefault("FRESH_RUN", "1")
        os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "0")


def verify_local_runtime_files(root: Path | None = None) -> None:
    """Fail closed if a bundled kernel/overlay changed after packaging."""
    resolved_root = Path(root).resolve() if root is not None else REPO_ROOT
    manifest_path = resolved_root / "runtime_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"R24 runtime manifest is missing: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = payload.get("files", {})
    if not isinstance(files, dict) or not files:
        raise RuntimeError("R24 runtime manifest contains no files")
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
        raise RuntimeError("R24 bundled runtime integrity failed: " + "; ".join(failures))


def bootstrap_package_paths(root: Path | None = None) -> None:
    """Install package-local overlays without requiring PYTHONPATH shell plumbing."""
    resolved_root = Path(root).resolve() if root is not None else REPO_ROOT
    speed = resolved_root / "speed"
    source_site = os.environ.get("SOURCE_SITE", "").strip()
    if not source_site:
        try:
            source_site = str(Path(importlib_metadata.distribution("fla-core").locate_file("")).resolve())
            os.environ["SOURCE_SITE"] = source_site
        except Exception:
            source_site = ""

    prefer_cutce_overlay = (
        os.environ.get("CUTCE_DISABLE_OVERLAY", "0") != "1"
        and (
            os.environ.get("CUTCE_USE_OVERLAY", "auto").strip().lower() == "1"
            or os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0") == "1"
        )
    )
    desired = [
        speed / "overlays" / "fla",
        speed / "overlays" / "flash",
        speed / "lib",
    ]
    if prefer_cutce_overlay:
        desired.insert(1, speed / "overlays" / "cutce")
    if source_site:
        desired.append(Path(source_site))
    for path in reversed(desired):
        raw = str(path)
        if raw not in sys.path:
            sys.path.insert(0, raw)
    if (not prefer_cutce_overlay) and os.environ.get("CUTCE_DISABLE_OVERLAY", "0") != "1":
        raw_cutce = str(speed / "overlays" / "cutce")
        if raw_cutce not in sys.path:
            sys.path.append(raw_cutce)

    os.environ.setdefault(
        "FLASH_ATTN_SM120_REQUIRED_MARKER", str(speed / "overlays" / "flash")
    )
    os.environ.setdefault("FLASH_ATTN_SM120_FWD64_CONFIG", "m64n64")
    os.environ.setdefault("FLASH_ATTN_SM120_BWD64_CONFIG", "m128n64_qreg")


def acquire_gpu_lock() -> None:
    """Acquire one local process lock; no inherited fd/watchdog/provenance handoff."""
    global _GPU_LOCK_FD
    if os.environ.get("KDA_DISABLE_GPU_LOCK", "0") == "1":
        print("R24 GPU lock disabled by KDA_DISABLE_GPU_LOCK=1")
        return

    lock_path = os.environ.get("KDA_GPU_LOCK_FILE", "/tmp/kda-sm120-exclusive-gpu0.lock")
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
    print(f"R24 GPU lock acquired | {lock_path}")


def prepare_run_controls() -> None:
    """Resolve current run controls without any legacy launcher contract."""
    for name in ("CODE_DATA_PATH", "WEB_DATA_PATH", "MATH_DATA_PATH"):
        value = os.environ.get(name, "").strip()
        if not value:
            raise RuntimeError(f"Training requires {name}")

    removed = []
    for name in FORBIDDEN_RUNTIME_ENV:
        if name in os.environ:
            removed.append(name)
            os.environ.pop(name, None)
    if removed:
        print("R24 ignored stale CUDA debug overrides: " + ", ".join(sorted(removed)))

    os.environ["KDA_DISABLE_INTERNAL_RECOMPUTE"] = "0"
    os.environ["KDA_REQUIRE_DISABLE_RECOMPUTE"] = "0"
    os.environ["MTP_CHECKPOINT_BLOCK"] = "0"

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
        os.environ["SAVE_FINAL_CHECKPOINT"] = "1"
        os.environ["FRESH_RUN"] = "0"
        os.environ["CHECKPOINT_PATH"] = checkpoint_path
        os.environ["FINAL_CHECKPOINT_PATH"] = os.environ.get(
            "LONG_TRAIN_FINAL_CHECKPOINT_PATH", checkpoint_path + ".final"
        )
        warmstart = os.environ.get("LONG_TRAIN_MODEL_WARMSTART", "").strip()
        if warmstart:
            os.environ["MODEL_WARMSTART"] = warmstart
        print(
            "R28 no-replay long-train | "
            f"steps={total_steps} checkpoint_interval={checkpoint_interval} "
            f"checkpoint={checkpoint_path}"
        )
    else:
        max_steps = int(os.environ.get("MAX_STEPS", "6"))
        if max_steps <= 0:
            raise RuntimeError("MAX_STEPS must be > 0")
        os.environ["MAX_STEPS"] = str(max_steps)
        os.environ.setdefault("CHECKPOINT_INTERVAL", "1000000")
        os.environ.setdefault("FRESH_RUN", "1")
        os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "0")
        print(f"R28 short run | steps={max_steps}")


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
        print(f"R28 source | {entry_path}")
    return REPO_ROOT
