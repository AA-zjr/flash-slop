#!/usr/bin/env python3
from __future__ import annotations

# =============================================================================
# Loop2-Score v1: R29 + Sparse64K + two-pass KKKM weight-bank recurrence
# =============================================================================
# Operator implementations are retained from the qualified R22/R23 codebase.
# R24 makes the FLA/CutCE/Flash/native overlay chain self-contained relative to
# the installed FLA 0.5.1 baseline; no patched external Conda source tree is used.
# Python owns the fixed production recipe; shell scripts only provide run paths/steps.

import os as _integrated_os
import warnings as _integrated_warnings
from pathlib import Path as _IntegratedPath

# PyTorch emits this when the legacy ``pynvml`` distribution is present even though
# the supported replacement exports the same ``pynvml`` module name.  It is not a
# training failure; keep production logs clean while validate_env.py reports it.
_integrated_warnings.filterwarnings(
    "ignore",
    message=r"The pynvml package is deprecated\..*",
    category=FutureWarning,
    module=r"torch\.cuda.*",
)

_INTEGRATED_LONG_TRAIN = _integrated_os.environ.get("LONG_TRAIN", "0") == "1"

# When run as a script, sys.path[0] is this file's directory and the name
# ``train`` would resolve to this very file; put the repository parent first
# so ``train`` resolves to the extracted package whose modules replace the
# duplicated sections below.
if __package__ in (None, ""):
    import sys as _integrated_sys

    _repo_parent = str(_IntegratedPath(__file__).resolve().parent.parent)
    if _repo_parent not in _integrated_sys.path:
        _integrated_sys.path.insert(0, _repo_parent)

_INTEGRATED_LOCKED_OPTIMIZER_ENV = {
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
_INTEGRATED_LOCKED_MTP_ENV = {
    "MTP_FP8_AB_MODE": "0",
    "FP8_INCLUDE_MTP": "0",
    "MTP_PAD_TO_MULTIPLE": "16384",
}
_INTEGRATED_FORBIDDEN_RUNTIME_ENV = {
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_NO_CUDA_MEMORY_CACHING",
    "CUDA_LAUNCH_BLOCKING",
    "CUDA_DEVICE_MAX_CONNECTIONS",
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "CUBLAS_WORKSPACE_CONFIG",
}


# R22.1: fixed production recipe belongs to Python, not a thousand-line shell.
# The shell now supplies only run-specific values (steps/run dir/checkpoint paths)
# and optional environment-location overrides.  All operator/model invariants stay
# close to the code that validates and consumes them.
def _integrated_apply_production_defaults() -> None:
    root = _IntegratedPath(__file__).resolve().parent
    speed = root / "speed"

    mode = _integrated_os.environ.get("KDA_MODE", "r29_fused")
    _integrated_os.environ["KDA_MODE"] = mode
    if mode == "wgrad2_muon":
        print(
            "⚠️ R29.1 train.py is running under legacy KDA_MODE=wgrad2_muon; "
            "the R29 split-conv and fused-FC1 kernels are disabled in this mode. "
            "Use the full R29.1 train.sh (KDA_MODE=r29_fused) for the new operators."
        )
    mode_profiles = {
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
            # R27 production default: only the scheduling settings already used
            # by the qualified wgrad2_muon path.  Unmeasured prefetch/BT32/grouped
            # candidates remain explicit A/B modes and cannot enter production.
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
            # R28 keeps only the already-qualified wgrad2_muon scheduling knobs.
            # The performance changes in R28 come from deleting replayed work, not
            # from speculative prefetch/grouping/tile changes.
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
            # R29 changes dataflow, not scheduling: split-gradient conv backward
            # deletes dconv packing, and FC1 emits the rowwise FC2 NVFP4 payload
            # directly from its Tensor-Core producer epilogue.
            "SM120_FP4_WGRAD_LANES": "2",
            "MUON_MATRIX_SCHEDULE": "ns_cost_desc",
            "R22_MUON_GROUP_SIZE": "1",
            "KDA_FUSED_CONV_PACK_BT": "16",
            "KDA_FUSED_CONV_PACK_WARPS": "1",
            "R22_FP4_WEIGHT_PREFETCH": "0",
            "R22_FP4_WGRAD_GEMM_ACCUM": "0",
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
            # Legacy R26 launcher compatibility.  Deliberately resolves to the
            # same conservative production schedule as r27_positive.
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

    fixed = {
        # Safe fixed topology / optimizer recipe.
        "KDA_GPU_IS_EXCLUSIVE": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "CUDA_GRAPH_MODEL": "0",
        "MICRO_BATCH_SIZE": "1",
        "GRAD_ACCUM_STEPS": "64",
        "BLOCK_SIZE": "16384",
        # Total logical context. The physical CUDA-hot chunk stays BLOCK_SIZE.
        # 65536 therefore means four 16K model chunks (64,512 real tokens with landmarks).
        "LOGICAL_CONTEXT_SIZE": "65536",
        "N_LAYER": "32",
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
        # R26: packed activations are scratch, not per-layer retained state.
        "R26_EPHEMERAL_MLP_Q_LN": "1",
        "R26_EPHEMERAL_MLP_FC2_INPUT": "1",
        # R28: keep KDA O out of attention checkpoint replay.  Its forward uses
        # one shared rowwise FP4 scratch while retaining only the per-layer
        # columnwise payload required by Wgrad.
        "R26_RECOMPUTE_KDA_O_INPUT": "0",
        "R28_KDA_O_WGRAD_ONLY": "1",
        # R28 also removes the obsolete eight-MLA outer MLP checkpoints.
        # All 32 custom FP4 MLPs use the same internal FC1 recompute path.
        "R28_MLA_MLP_OUTER_CHECKPOINT": "0",
        # R29 pure dataflow optimizations. KDA_MODE A/B profiles can disable
        # one switch without changing any scheduling knob.
        "R29_SPLIT_CONV_BWD": "0",
        "R29_FUSED_FC1_SILU_FP4": "0",
        "SM120_SPLIT_CONV_EXTENSION_DIR": str(speed / "lib"),
        # R27 restores all 24 exact KDA memos.  Aqk/Akk are stored as lossless
        # packed lower triangles instead of replaying the expensive KDA core.
        "R26_KDA_MEMO_RECOMPUTE_LAYERS": "",
        "R27_PACK_KDA_TRI_MEMO": "1",
        "CHECKPOINT_USE_REENTRANT": "0",
        "CHECKPOINT_PRESERVE_RNG_STATE": "0",
        "CHECKPOINT_DETERMINISM_CHECK": "none",
        "KDA_CHECKPOINT_SCOPE_EXPERIMENT": "attention",
        "KDA_CHECKPOINT_SCOPE": "attention",
        "KDA_BLOCK_CHECKPOINT": "1",
        "KDA_BLOCK_CHECKPOINT_STRIDE": "1",
        "KDA_BLOCK_CHECKPOINT_OFFSET": "0",
        "KDA_STRIDED_UNCHECKPOINTED": "1",
        "SM120_FP4_MTP_CHECKPOINT_SCOPE": "off",
        "MTP_CHECKPOINT_SCOPE_EXPERIMENT": "off",
        "MTP_CHECKPOINT_BLOCK": "0",
        "MTP_ENABLED": "1",
        "MTP_DEPTH": "1",
        "MTP_LOSS_WEIGHT": "0.1",
        "MTP_FP8_AB_MODE": "0",
        "FP8_INCLUDE_MTP": "0",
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
        "HISA_ENABLED": "1",
        "HISA_BLOCK_TOP_M": "32",
        "HISA_TOKEN_TOP_K": "1024",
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
        "TOKENIZER": "/home/zjr1236/data/tokenizer_64k/tokenizer.json",
        "TOKENIZER_USE_FAST": "1",
        "KDA_SHORT_CONV_KERNEL": "4",
        "KDA_USE_CAUSAL_CONV1D": "1",
        "KDA_USE_FLA": "1",
        "KDA_CONV_BACKEND": "dao",
        "KDA_CHUNK_SIZE": "64",
        "KDA_FUSE_GATE_BETA": "1",
        "KDA_SAFE_GATE": "1",
        "KDA_GATE_LOWER_BOUND": "-5",
        "KDA_FUSE_NORM_GATE": "1",
        "KDA_NORM_GATE_BWD_SPLIT_REDUCTION": "1",
        "KDA_NORM_GATE_BWD_HIERARCHICAL": "1",
        "KDA_DISABLE_INTERNAL_RECOMPUTE": "1",
        "KDA_REQUIRE_DISABLE_RECOMPUTE": "1",
        "KDA_DELTA_FORCE_BV": "16",
        "KDA_REQUIRE_DELTA_BV16": "1",
        "KDA_RTX5090_STATIC": "1",
        "KDA_REQUIRE_RTX5090_POLICY": "1",
        "KDA_REQUIRE_RTX5090_STATIC": "0",
        "KDA_D128_OPERATOR_AB_MODE": "1",
        "KDA_DELTA_BWD_D128_STAGES": "2",
        "KDA_GLA_FWD_D128_EMPTY_OUTPUT": "1",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128": "1",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128_BS": "32",
        "KDA_FUSED_GATE_CUMSUM_BWD_D128_WARPS": "4",
        "KDA_INTRA_BWD_D128_BK": "64",
        "KDA_TILELANG_WY_D128_BK": "32",
        "KDA_TILELANG_WY_D128_BV": "64",
        "KDA_TILELANG_WY_D128_WARPS": "8",
        "KDA_DELTA_FWD_D128_WARPS": "4",
        "KDA_FUSED_CONV_L2NORM_D128": "1",
        "KDA_REQUIRE_FUSED_CONV_L2NORM_D128": "1",
        # Logical-context KDA (all Loop2/logical chunks): stateful fused
        # conv+L2Norm with split Dao backward.  The packed Aqk/Akk replay memo
        # is exact but opt-in: +~2 GB resident for no measured step-time gain
        # in the 2026-09-26 run.sh A/B (see README_LOGICAL_CONTEXT.md).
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
        # R24 ports the project-local overlay against the official v0.5.1 API.
        # Keep both distributions aligned; future FLA upgrades require an explicit
        # overlay qualification instead of silently mixing source generations.
        "FLA_REQUIRE_VERSION": "0.5.1",
        "CUTCE_BLOCKMAX_AB_MODE": "1",
        "CUTCE_SM120_BLOCKMAX_PREFILTER": "1",
        "CUTCE_FUSION_AB_MODE": "0",
        "CUTCE_REQUIRE_SM120_STATIC": "1",
        "CUTCE_REQUIRED_SM120_TUNING_ID": "rtx5090-b16384-v128256-d1280-bf16-v2",
        "CUTCE_FUSE_MAIN_MTP": "1",
        "CUTCE_DENSE_IGNORE": "1",
        "CUTCE_IMPL": "cce",
        "CUTCE_FILTER_EPS": "high",
        "LOSS_BACKEND": "cut",
        "LOSS_REQUIRE_BACKEND": "1",
        "LOSS_VALIDATION_ATOL": "0.05",
        "LOSS_VALIDATION_RTOL": "0.01",
        "LOSS_SANITY_MAX": "50.0",
        "FLASH_ATTN_SM120_AB_MODE": "1",
        "FLASH_ATTN_REQUIRE_SM120_TUNE": "1",
        "FP8_ENABLED": "0",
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
        "MLA_FUSE_GATE_O_PROJ": "0",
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
        "R22_MUON_GROUP_MAX_MIN_DIM": "1280",
        # Production default: qualification/debug audits are opt-in.
        "KDA_STRICT_AUDIT": "0",
        "KDA_RUNTIME_FILE_VERIFY": "0",
        "R22_STEP_WALL_SYNC": "0",
        "NSYS_CAPTURE": "0",
        "NSYS_NVTX": "0",
        "TORCH_PROFILE": "0",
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
    fixed.update(_INTEGRATED_LOCKED_OPTIMIZER_ENV)
    fixed.update(_INTEGRATED_LOCKED_MTP_ENV)
    fixed.update(mode_profiles[mode])

    # Private fixed dataset locations remain overridable without turning them
    # into hundreds of shell exports.
    fixed.setdefault("CODE_DATA_PATH", "/mnt/e/DATA/the-stack/train/python")
    fixed.setdefault("WEB_DATA_PATH", "/mnt/d/data/fineweb/data/CC-MAIN-2025-13")
    fixed.setdefault("MATH_DATA_PATH", "/mnt/d/data/Nemotron-CC-Math-v1/4plus_MIND")
    fixed.setdefault("STRUCTURED_DATA_PATH", "/home/zjr1236/data/pretrain_semantic_structured_1b")

    # The production recipe is authoritative here.  Stale exports from old launchers
    # must not silently change model/operator math.  Only run/data location knobs stay
    # caller-overridable.
    caller_overrides = {
        "CODE_DATA_PATH", "WEB_DATA_PATH", "MATH_DATA_PATH", "STRUCTURED_DATA_PATH", "TOKENIZER",
        "DATALOADER_NUM_WORKERS", "DATALOADER_PREFETCH_FACTOR",
        "KDA_STRICT_AUDIT", "KDA_RUNTIME_FILE_VERIFY",
        "NSYS_CAPTURE", "NSYS_NVTX", "TORCH_PROFILE",
        "LANDMARK_BWD_IMPL", "CUTCE_DENSE_IGNORE", "LOGICAL_CONTEXT_SIZE",
        "HISA_ENABLED", "HISA_BLOCK_TOP_M", "HISA_TOKEN_TOP_K",
        "KDA_LOGICAL_FUSED_CONV", "KDA_LOGICAL_A_MEMO",
        # FLA backend A/B knobs (TileLang vs Triton KDA dispatch)
        "FLA_TILELANG", "FLA_REQUIRE_TILELANG", "FLA_DISABLE_BACKEND_DISPATCH", "FLA_BACKEND_AB_MODE",
        # CUDA-graph experiments: side-stream wgrad lanes are incompatible with
        # single-stream graph capture (unjoined-work errors).
        "SM120_FP4_PARALLEL_WGRAD", "CUDA_GRAPH_MODEL",
    }
    for name, value in fixed.items():
        if name in caller_overrides:
            _integrated_os.environ.setdefault(name, str(value))
        else:
            _integrated_os.environ[name] = str(value)

    if _INTEGRATED_LONG_TRAIN:
        _integrated_os.environ.setdefault("FRESH_RUN", "0")
        _integrated_os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "1")
    else:
        _integrated_os.environ.setdefault("FRESH_RUN", "1")
        _integrated_os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "0")


def _integrated_verify_local_runtime_files() -> None:
    """Fail closed if a bundled kernel/overlay changed after packaging."""
    import hashlib as _hashlib
    import json as _json

    root = _IntegratedPath(__file__).resolve().parent
    manifest_path = root / "runtime_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"R24 runtime manifest is missing: {manifest_path}")
    payload = _json.loads(manifest_path.read_text(encoding="utf-8"))
    files = payload.get("files", {})
    if not isinstance(files, dict) or not files:
        raise RuntimeError("R24 runtime manifest contains no files")
    failures = []
    for relative, expected in sorted(files.items()):
        path = root / relative
        if not path.is_file():
            failures.append(f"missing:{relative}")
            continue
        digest = _hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            failures.append(f"sha256:{relative}:{digest}!={expected}")
    if failures:
        raise RuntimeError("R24 bundled runtime integrity failed: " + "; ".join(failures))


def _integrated_bootstrap_package_paths() -> None:
    """Install package-local overlays without requiring PYTHONPATH shell plumbing."""
    import importlib.metadata as _md
    import sys as _sys

    root = _IntegratedPath(__file__).resolve().parent
    speed = root / "speed"
    source_site = _integrated_os.environ.get("SOURCE_SITE", "").strip()
    if not source_site:
        try:
            source_site = str(_IntegratedPath(_md.distribution("fla-core").locate_file("")).resolve())
            _integrated_os.environ["SOURCE_SITE"] = source_site
        except Exception:
            # If FLA is supplied from another environment, SOURCE_SITE can still
            # be explicitly provided by the caller.  The later import/API checks
            # will give the actionable error.
            source_site = ""

    desired = [
        speed / "overlays" / "fla",
        speed / "overlays" / "cutce",
        speed / "overlays" / "flash",
        speed / "lib",
    ]
    if source_site:
        desired.append(_IntegratedPath(source_site))
    # Preserve this exact priority while inserting at sys.path[0].
    for path in reversed(desired):
        raw = str(path)
        if raw not in _sys.path:
            _sys.path.insert(0, raw)

    _integrated_os.environ.setdefault(
        "FLASH_ATTN_SM120_REQUIRED_MARKER", str(speed / "overlays" / "flash")
    )
    _integrated_os.environ.setdefault("FLASH_ATTN_SM120_FWD64_CONFIG", "m64n64")
    _integrated_os.environ.setdefault("FLASH_ATTN_SM120_BWD64_CONFIG", "m128n64_qreg")


_INTEGRATED_GPU_LOCK_FD: int | None = None


def _integrated_acquire_gpu_lock() -> None:
    """Acquire one local process lock; no inherited fd/watchdog/provenance handoff."""
    global _INTEGRATED_GPU_LOCK_FD
    if _integrated_os.environ.get("KDA_DISABLE_GPU_LOCK", "0") == "1":
        print("R24 GPU lock disabled by KDA_DISABLE_GPU_LOCK=1")
        return

    import atexit as _atexit
    import fcntl as _fcntl

    lock_path = _integrated_os.environ.get(
        "KDA_GPU_LOCK_FILE", "/tmp/kda-sm120-exclusive-gpu0.lock"
    )
    fd = _integrated_os.open(lock_path, _integrated_os.O_CREAT | _integrated_os.O_RDWR, 0o600)
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    except OSError as exc:
        _integrated_os.close(fd)
        raise RuntimeError(
            f"GPU lock is already held: {lock_path}. "
            "Use KDA_DISABLE_GPU_LOCK=1 only when exclusivity is managed externally."
        ) from exc

    _INTEGRATED_GPU_LOCK_FD = fd

    def _release() -> None:
        global _INTEGRATED_GPU_LOCK_FD
        if _INTEGRATED_GPU_LOCK_FD is None:
            return
        try:
            _fcntl.flock(_INTEGRATED_GPU_LOCK_FD, _fcntl.LOCK_UN)
        finally:
            _integrated_os.close(_INTEGRATED_GPU_LOCK_FD)
            _INTEGRATED_GPU_LOCK_FD = None

    _atexit.register(_release)
    print(f"R24 GPU lock acquired | {lock_path}")


def _integrated_prepare_runtime() -> None:
    """Resolve current run controls without any legacy launcher contract."""
    # Dataset paths are run-local inputs; operator/model math is already fixed above.
    for name in ("CODE_DATA_PATH", "WEB_DATA_PATH", "MATH_DATA_PATH"):
        value = _integrated_os.environ.get(name, "").strip()
        if not value:
            raise RuntimeError(f"Training requires {name}")

    # These variables are common sources of accidental benchmark/debug drift.  The
    # production process owns its CUDA behavior, so stale parent-shell values are
    # removed rather than turned into another compatibility contract.
    removed = []
    for name in _INTEGRATED_FORBIDDEN_RUNTIME_ENV:
        if name in _integrated_os.environ:
            removed.append(name)
            _integrated_os.environ.pop(name, None)
    if removed:
        print("R24 ignored stale CUDA debug overrides: " + ", ".join(sorted(removed)))

    # Exact KDA backward uses FLA's internal state reconstruction.  Older launchers
    # entered Python with this disabled and then flipped it; the clean entrypoint
    # simply sets the state the operator actually needs.
    _integrated_os.environ["KDA_DISABLE_INTERNAL_RECOMPUTE"] = "0"
    _integrated_os.environ["KDA_REQUIRE_DISABLE_RECOMPUTE"] = "0"
    _integrated_os.environ["MTP_CHECKPOINT_BLOCK"] = "0"

    if _INTEGRATED_LONG_TRAIN:
        total_steps = int(_integrated_os.environ.get("LONG_TRAIN_TOTAL_STEPS", "500"))
        if total_steps <= 0:
            raise RuntimeError("LONG_TRAIN_TOTAL_STEPS must be > 0")
        checkpoint_interval = int(
            _integrated_os.environ.get("LONG_TRAIN_CHECKPOINT_INTERVAL", "50")
        )
        if checkpoint_interval <= 0:
            raise RuntimeError("LONG_TRAIN_CHECKPOINT_INTERVAL must be > 0")
        checkpoint_path = _integrated_os.environ.get("LONG_TRAIN_CHECKPOINT_PATH", "").strip()
        if not checkpoint_path:
            raise RuntimeError("LONG_TRAIN_CHECKPOINT_PATH must be set for long training")

        _integrated_os.environ["MAX_STEPS"] = str(total_steps)
        _integrated_os.environ["CHECKPOINT_INTERVAL"] = str(checkpoint_interval)
        _integrated_os.environ["SAVE_FINAL_CHECKPOINT"] = "1"
        _integrated_os.environ["FRESH_RUN"] = "0"
        _integrated_os.environ["CHECKPOINT_PATH"] = checkpoint_path
        _integrated_os.environ["FINAL_CHECKPOINT_PATH"] = _integrated_os.environ.get(
            "LONG_TRAIN_FINAL_CHECKPOINT_PATH", checkpoint_path + ".final"
        )
        warmstart = _integrated_os.environ.get("LONG_TRAIN_MODEL_WARMSTART", "").strip()
        if warmstart:
            _integrated_os.environ["MODEL_WARMSTART"] = warmstart
        print(
            "R28 no-replay long-train | "
            f"steps={total_steps} checkpoint_interval={checkpoint_interval} "
            f"checkpoint={checkpoint_path}"
        )
    else:
        max_steps = int(_integrated_os.environ.get("MAX_STEPS", "6"))
        if max_steps <= 0:
            raise RuntimeError("MAX_STEPS must be > 0")
        _integrated_os.environ["MAX_STEPS"] = str(max_steps)
        _integrated_os.environ.setdefault("CHECKPOINT_INTERVAL", "1000000")
        _integrated_os.environ.setdefault("FRESH_RUN", "1")
        _integrated_os.environ.setdefault("SAVE_FINAL_CHECKPOINT", "0")
        print(f"R28 short run | steps={max_steps}")


_integrated_apply_production_defaults()
if _integrated_os.environ.get("KDA_RUNTIME_FILE_VERIFY", "0") == "1":
    _integrated_verify_local_runtime_files()
_integrated_bootstrap_package_paths()
_integrated_acquire_gpu_lock()
_integrated_prepare_runtime()
print(f"R28 source | {_IntegratedPath(__file__).resolve()}")



# =============================================================================
# Inlined module: production_muon_inventory
# =============================================================================

"""Frozen production-order Muon tensor inventory for the 1B KDA run.

The names and shapes were read from the optimizer/model metadata in the
baseline50 ``final.pt`` under ``FakeTensorMode``.  No tensor storage was loaded.
The generated sequence is deliberately self-contained so the CUDA latency gate
does not need a multi-gigabyte checkpoint in order to reproduce parameter-group
order.
"""


import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


EXPECTED_TENSOR_COUNT = 225
EXPECTED_PARAMETER_NUMEL = 814_638_080
EXPECTED_INVENTORY_SHA256 = (
    "41ed28788909cd6e281357963006269d8d3acb35638fe3f7ee69baecd2c00248"
)


@dataclass(frozen=True)
class MuonTensorSpec:
    ordinal: int
    name: str
    shape: tuple[int, int]

    @property
    def numel(self) -> int:
        return self.shape[0] * self.shape[1]


def _append(
    rows: list[tuple[str, tuple[int, int]]],
    prefix: str,
    entries: Iterable[tuple[str, tuple[int, int]]],
) -> None:
    rows.extend((prefix + suffix, shape) for suffix, shape in entries)


def _build_inventory() -> tuple[MuonTensorSpec, ...]:
    rows: list[tuple[str, tuple[int, int]]] = []
    kda_attention = (
        ("attn.qkv_proj.weight", (7680, 1280)),
        ("attn.fgb_proj.weight", (276, 1280)),
        ("attn.f_b_proj.weight", (2560, 128)),
        ("attn.g_b_proj.weight", (2560, 128)),
        ("attn.o_proj.weight", (1280, 2560)),
    )
    mla_attention = (
        ("attn.qkv_a_proj.weight", (548, 1280)),
        ("attn.q_b_proj.weight", (1280, 256)),
        ("attn.kv_b_proj.weight", (2240, 256)),
        ("attn.o_proj.weight", (1280, 1280)),
    )
    trunk_mlp = (
        ("mlp.fc1_weight", (5120, 1280)),
        ("mlp.fc2_weight", (1280, 5120)),
    )

    # Exact named_parameters()/Muon param-group order: 3 KDA then 1 MLA,
    # repeated through 32 trunk blocks.  Layer 31 is the final MLA block.
    for layer_index in range(32):
        prefix = f"transformer.h.{layer_index}."
        attention = mla_attention if (layer_index + 1) % 4 == 0 else kda_attention
        _append(rows, prefix, attention)
        _append(rows, prefix, trunk_mlp)

    # MTP depth 1 owns two input projections followed by one KDA block.  FP8 is
    # disabled for MTP in the production launcher, hence Sequential MLP names.
    rows.extend(
        (
            ("mtp_modules.0.h_proj.weight", (1280, 1280)),
            ("mtp_modules.0.e_proj.weight", (1280, 1280)),
        )
    )
    _append(rows, "mtp_modules.0.block.", kda_attention)
    _append(
        rows,
        "mtp_modules.0.block.",
        (
            ("mlp.0.weight", (5120, 1280)),
            ("mlp.2.weight", (1280, 5120)),
        ),
    )
    return tuple(
        MuonTensorSpec(ordinal=index, name=name, shape=shape)
        for index, (name, shape) in enumerate(rows)
    )


PRODUCTION_MUON_TENSORS = _build_inventory()


def inventory_payload(specs: Iterable[MuonTensorSpec] = PRODUCTION_MUON_TENSORS) -> bytes:
    return "".join(
        f"{spec.ordinal}\t{spec.name}\t{spec.shape[0]}\t{spec.shape[1]}\n"
        for spec in specs
    ).encode("utf-8")


def inventory_sha256(
    specs: Iterable[MuonTensorSpec] = PRODUCTION_MUON_TENSORS,
) -> str:
    return hashlib.sha256(inventory_payload(specs)).hexdigest()


def validate_inventory() -> None:
    specs = PRODUCTION_MUON_TENSORS
    if len(specs) != EXPECTED_TENSOR_COUNT:
        raise RuntimeError(f"Muon tensor count drifted: {len(specs)}")
    if tuple(spec.ordinal for spec in specs) != tuple(range(len(specs))):
        raise RuntimeError("Muon tensor ordinals are not contiguous and ordered")
    if len({spec.name for spec in specs}) != len(specs):
        raise RuntimeError("Muon tensor names are not unique")
    total = sum(spec.numel for spec in specs)
    if total != EXPECTED_PARAMETER_NUMEL:
        raise RuntimeError(f"Muon parameter count drifted: {total}")
    digest = inventory_sha256(specs)
    if digest != EXPECTED_INVENTORY_SHA256:
        raise RuntimeError(f"Muon inventory digest drifted: {digest}")
    if max(spec.numel for spec in specs) != 7680 * 1280:
        raise RuntimeError("largest Muon tensor is no longer [7680,1280]")


# =============================================================================
# Inlined module: sm120_nvfp4_quant
# =============================================================================

"""Python storage adapter for the ordinary-CUDA SM120 NVFP4 quantizer."""


import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage


_DEFAULT_EXTENSION_DIR = Path(__file__).resolve().parent / "lib"
_extension_dir = Path(os.environ.get("SM120_NVFP4_EXTENSION_DIR", _DEFAULT_EXTENSION_DIR))
if str(_extension_dir) not in sys.path:
    sys.path.insert(0, str(_extension_dir))

try:
    import sm120_nvfp4_quant_ext as _ext
except ImportError as exc:  # pragma: no cover - fail-closed runtime guard
    raise RuntimeError(
        f"SM120 NVFP4 extension is not available in {_extension_dir}; run the isolated build first"
    ) from exc


_MODES = {"identity": 0, "silu": 1, "dsilu": 2}


@dataclass
class SM120NVFP4Buffers:
    """Persistent raw output buffers for one quantization call site."""

    row_data: torch.Tensor
    row_scale: torch.Tensor
    column_data: torch.Tensor
    column_scale: torch.Tensor
    row_amax: torch.Tensor
    column_amax: torch.Tensor
    row_amax_next: torch.Tensor
    column_amax_next: torch.Tensor
    storage: NVFP4TensorStorage


def swap_sm120_nvfp4_delayed_amax(buffers: SM120NVFP4Buffers) -> None:
    """Advance delayed scaling by exchanging the two scalar buffer pairs.

    The quantizer and every consumer GEMM are enqueued on the current CUDA
    stream.  Once the consumers have been enqueued, the next invocation may
    use the just-produced amax tensors as its active pair and recycle the old
    pair as its output.  This is a host-side descriptor update: it preserves
    the exact scalar values while avoiding six tiny device copies per MLP.

    Pointer exchange is intentionally an eager-only optimization.  A CUDA
    Graph requires stable argument addresses and is outside this backend's
    supported scope.
    """

    buffers.row_amax, buffers.row_amax_next = (
        buffers.row_amax_next,
        buffers.row_amax,
    )
    buffers.column_amax, buffers.column_amax_next = (
        buffers.column_amax_next,
        buffers.column_amax,
    )
    buffers.storage._amax_rowwise = buffers.row_amax
    buffers.storage._amax_columnwise = buffers.column_amax


def allocate_sm120_nvfp4_buffers(
    tensor: torch.Tensor,
    *,
    shared_storage: Optional[SM120NVFP4Buffers] = None,
    shared_rowwise_storage: Optional[SM120NVFP4Buffers] = None,
    shared_columnwise_storage: Optional[SM120NVFP4Buffers] = None,
) -> SM120NVFP4Buffers:
    """Allocate one graph-stable NVFP4 workspace.

    ``shared_storage`` aliases both packed orientations.  R28 additionally allows
    aliasing just one orientation.  This is useful for forward/Wgrad tensors: the
    rowwise payload is consumed by fprop immediately and can be one global scratch,
    while only the columnwise payload must survive until Wgrad.  Delayed-amax
    tensors and the storage descriptor always remain private to the caller.
    """

    if tensor.ndim != 2:
        raise ValueError("SM120 NVFP4 buffers require a 2D tensor")
    rows, cols = map(int, tensor.shape)
    if rows <= 0 or rows % 128 or cols not in (1280, 2560, 5120, 7680):
        raise ValueError(f"Unsupported SM120 NVFP4 workspace shape: {(rows, cols)}")
    if shared_storage is not None and (
        shared_rowwise_storage is not None or shared_columnwise_storage is not None
    ):
        raise RuntimeError(
            "shared_storage cannot be combined with orientation-specific sharing"
        )
    if shared_storage is not None:
        shared_rowwise_storage = shared_storage
        shared_columnwise_storage = shared_storage

    byte_options = {"device": tensor.device, "dtype": torch.uint8}
    row_shape = (rows, cols // 2)
    row_scale_shape = (rows, ((cols // 16 + 3) // 4) * 4)
    column_shape = (cols, rows // 2)
    column_scale_shape = (cols, ((rows // 16 + 3) // 4) * 4)

    def _shared_tensor(
        owner: Optional[SM120NVFP4Buffers],
        name: str,
        shape: tuple[int, ...],
    ) -> Optional[torch.Tensor]:
        if owner is None:
            return None
        value = getattr(owner, name)
        if value is None:
            raise RuntimeError(f"Shared NVFP4 {name} is None")
        if tuple(value.shape) != tuple(shape) or value.dtype != torch.uint8:
            raise RuntimeError(
                f"Shared NVFP4 {name} mismatch: got={tuple(value.shape)}/{value.dtype}, "
                f"expected={shape}/{torch.uint8}"
            )
        if value.device != tensor.device:
            raise RuntimeError(
                f"Shared NVFP4 {name} is on {value.device}, expected {tensor.device}"
            )
        return value

    row_data = _shared_tensor(shared_rowwise_storage, "row_data", row_shape)
    row_scale = _shared_tensor(shared_rowwise_storage, "row_scale", row_scale_shape)
    column_data = _shared_tensor(shared_columnwise_storage, "column_data", column_shape)
    column_scale = _shared_tensor(
        shared_columnwise_storage, "column_scale", column_scale_shape
    )
    if row_data is None:
        row_data = torch.empty(row_shape, **byte_options)
    if row_scale is None:
        row_scale = torch.empty(row_scale_shape, **byte_options)
    if column_data is None:
        column_data = torch.empty(column_shape, **byte_options)
    if column_scale is None:
        column_scale = torch.empty(column_scale_shape, **byte_options)

    # Delayed scaling remains layer-local even when one or both packed directions
    # are shared.  These scalars are tiny and must not inherit another layer's
    # history.
    row_amax = torch.empty((1,), device=tensor.device, dtype=torch.float32)
    column_amax = torch.empty((1,), device=tensor.device, dtype=torch.float32)
    row_amax_next = torch.empty((1,), device=tensor.device, dtype=torch.float32)
    column_amax_next = torch.empty((1,), device=tensor.device, dtype=torch.float32)
    storage = NVFP4TensorStorage(
        rowwise_data=row_data,
        rowwise_scale_inv=row_scale.view(torch.float8_e4m3fn),
        columnwise_data=column_data,
        columnwise_scale_inv=column_scale.view(torch.float8_e4m3fn),
        amax_rowwise=row_amax,
        amax_columnwise=column_amax,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=False,
        nvfp4_e4m3_max=448,
        fake_dtype=tensor.dtype,
    )
    return SM120NVFP4Buffers(
        row_data=row_data,
        row_scale=row_scale,
        column_data=column_data,
        column_scale=column_scale,
        row_amax=row_amax,
        column_amax=column_amax,
        row_amax_next=row_amax_next,
        column_amax_next=column_amax_next,
        storage=storage,
    )


def quantize_sm120_nvfp4(
    tensor: torch.Tensor,
    *,
    quantizer: object,
    mode: str = "identity",
    auxiliary: Optional[torch.Tensor] = None,
    stochastic_rounding: bool = False,
    seed: int = 20260809,
    offset: int = 0,
    buffers: Optional[SM120NVFP4Buffers] = None,
    delayed: bool = False,
    initialize_delayed: bool = False,
    rng_offset_tensor: Optional[torch.Tensor] = None,
) -> NVFP4TensorStorage:
    if mode not in _MODES:
        raise ValueError(f"Unsupported quantization mode: {mode}")
    if buffers is None:
        raw_buffers = _ext.quantize(
            tensor,
            auxiliary,
            _MODES[mode],
            bool(stochastic_rounding),
            int(seed),
            int(offset),
        )
        row_data, row_scale, column_data, column_scale, row_amax, column_amax = raw_buffers
    else:
        if delayed:
            _ext.quantize_out_delayed(
                tensor,
                auxiliary,
                _MODES[mode],
                bool(stochastic_rounding),
                int(seed),
                int(offset),
                bool(initialize_delayed),
                buffers.row_data,
                buffers.row_scale,
                buffers.column_data,
                buffers.column_scale,
                buffers.row_amax,
                buffers.column_amax,
                buffers.row_amax_next,
                buffers.column_amax_next,
                rng_offset_tensor,
            )
            return buffers.storage
        _ext.quantize_out(
            tensor,
            auxiliary,
            _MODES[mode],
            bool(stochastic_rounding),
            int(seed),
            int(offset),
            buffers.row_data,
            buffers.row_scale,
            buffers.column_data,
            buffers.column_scale,
            buffers.row_amax,
            buffers.column_amax,
            rng_offset_tensor,
        )
        return buffers.storage
    # The CUDA kernel writes raw E4M3 bits.  Expose the buffers with the same
    # dtype metadata as TE without copying or converting those bits.
    row_scale = row_scale.view(torch.float8_e4m3fn)
    column_scale = column_scale.view(torch.float8_e4m3fn)
    return NVFP4TensorStorage(
        rowwise_data=row_data,
        rowwise_scale_inv=row_scale,
        columnwise_data=column_data,
        columnwise_scale_inv=column_scale,
        amax_rowwise=row_amax,
        amax_columnwise=column_amax,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=quantizer,
        with_gemm_swizzled_scales=False,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=False,
        nvfp4_e4m3_max=448,
        fake_dtype=tensor.dtype,
    )


# =============================================================================
# Inlined module: sm120_trunk_fp4_mlp
# =============================================================================

"""RTX 5090 / SM120 low-level NVFP4 trunk MLP research operator.

This module deliberately does not enter Transformer Engine autocast or recipe
contexts.  It owns the exact quantizers needed by the 1280 <-> 5120 trunk MLP
and calls the low-level TE normalization, activation, quantization, and GEMM
interfaces directly.

The production FP8 release does not import this file.
"""


from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import os
import torch
from torch import nn

# Import the package loader before its wheel-local pybind module.  The TE wheel
# keeps transformer_engine_torch inside transformer_engine/wheel_lib rather
# than at the site-packages root.
import transformer_engine  # noqa: F401
import transformer_engine_torch as tex
import triton
import triton.language as tl
from transformer_engine.pytorch.constants import DType, TE_DType
from transformer_engine.pytorch.cpp_extensions.gemm import get_cublas_workspace
from transformer_engine.pytorch.tensor import NVFP4Quantizer



@dataclass(frozen=True)
class SM120FP4Policy:
    """Numerical policy fixed to the TE NVFP4 training defaults."""

    with_rht: bool = True
    with_2d_weight_quantization: bool = True
    gradient_stochastic_rounding: bool = True
    row_scaled_activation: bool = False
    delayed_activation_scaling: bool = True
    require_fused_norm_quant: bool = True
    require_fused_silu_quant: bool = True
    require_fused_dsilu_quant: bool = True
    parallel_wgrad: bool = True


def _mark_internal(quantizer: NVFP4Quantizer, *, internal: bool) -> NVFP4Quantizer:
    quantizer.internal = bool(internal)
    quantizer.optimize_for_gemm = True
    return quantizer


def _weight_quantizer(policy: SM120FP4Policy) -> NVFP4Quantizer:
    return _mark_internal(
        NVFP4Quantizer(
            fp4_dtype=DType.kFloat4E2M1,
            rowwise=True,
            columnwise=True,
            with_rht=False,
            with_post_rht_amax=False,
            with_2d_quantization=policy.with_2d_weight_quantization,
            stochastic_rounding=False,
            row_scaled_nvfp4=False,
        ),
        # Weight tensors survive all 64 microbatches in an optimizer step.
        internal=False,
    )


def _activation_quantizer(
    policy: SM120FP4Policy,
) -> NVFP4Quantizer:
    if policy.row_scaled_activation:
        raise RuntimeError(
            "row-scaled NVFP4 is unsupported by the SM120 cuBLAS GEMM path"
        )
    return _mark_internal(
        NVFP4Quantizer(
            fp4_dtype=DType.kFloat4E2M1,
            rowwise=True,
            columnwise=True,
            with_rht=policy.with_rht,
            with_post_rht_amax=policy.with_rht,
            with_2d_quantization=False,
            stochastic_rounding=False,
            row_scaled_nvfp4=False,
        ),
        internal=True,
    )


def _gradient_quantizer(policy: SM120FP4Policy) -> NVFP4Quantizer:
    return _mark_internal(
        NVFP4Quantizer(
            fp4_dtype=DType.kFloat4E2M1,
            rowwise=True,
            columnwise=True,
            with_rht=policy.with_rht,
            with_post_rht_amax=policy.with_rht,
            with_2d_quantization=False,
            stochastic_rounding=policy.gradient_stochastic_rounding,
            row_scaled_nvfp4=False,
        ),
        internal=True,
    )


def _is_nvfp4(value: Any) -> bool:
    return "NVFP4" in type(value).__name__ and hasattr(value, "_fp4_dtype")


def _nvfp4_columnwise_only_alias(value: Any) -> NVFP4TensorStorage:
    """Return a zero-copy NVFP4 alias retaining only Wgrad-oriented data.

    Transformer Engine configures linear inputs as columnwise-only for Wgrad.
    Keeping a storage alias instead of the full forward descriptor prevents an
    autograd context from retaining the shared rowwise fprop scratch.
    """
    if not isinstance(value, NVFP4TensorStorage):
        raise TypeError(f"Expected NVFP4TensorStorage, got {type(value)!r}")
    meta = value.get_metadata()
    if meta.get("columnwise_data") is None or meta.get("columnwise_scale_inv") is None:
        raise RuntimeError("NVFP4 Wgrad alias requires columnwise payload")
    meta["rowwise_data"] = None
    meta["rowwise_scale_inv"] = None
    # The scalar amax metadata is tiny.  Keep it so delayed-scaling bookkeeping
    # remains self-contained even though the rowwise packed payload is absent.
    return NVFP4TensorStorage(**meta)


def _nvfp4_rowwise_only_alias(value: Any) -> NVFP4TensorStorage:
    """Return a zero-copy NVFP4 alias exposing only fprop-oriented data."""
    if not isinstance(value, NVFP4TensorStorage):
        raise TypeError(f"Expected NVFP4TensorStorage, got {type(value)!r}")
    meta = value.get_metadata()
    if meta.get("rowwise_data") is None or meta.get("rowwise_scale_inv") is None:
        raise RuntimeError("NVFP4 fprop alias requires rowwise payload")
    meta["columnwise_data"] = None
    meta["columnwise_scale_inv"] = None
    return NVFP4TensorStorage(**meta)


_GEMM_WORKSPACES: Dict[int, torch.Tensor] = {}
_R22_FP4_WEIGHT_PREFETCH = os.environ.get("R22_FP4_WEIGHT_PREFETCH", "1") == "1"
_R22_FP4_WGRAD_GEMM_ACCUM = os.environ.get("R22_FP4_WGRAD_GEMM_ACCUM", "0") == "1"
_R22_FP4_PREFETCH_STREAMS: Dict[int, torch.cuda.Stream] = {}

def _r22_fp4_prefetch_stream(device_index: int) -> torch.cuda.Stream:
    stream = _R22_FP4_PREFETCH_STREAMS.get(int(device_index))
    if stream is None:
        stream = torch.cuda.Stream(device=int(device_index))
        _R22_FP4_PREFETCH_STREAMS[int(device_index)] = stream
    return stream
# Concurrent Wgrad lanes need disjoint cuBLASLt scratch.  The R20 baseline used
# one auxiliary lane; R21 can split FC2 and FC1 Wgrad onto two independent
# lanes without changing the mathematical dependency graph.
_AUX_GEMM_WORKSPACES: Dict[Tuple[int, int], torch.Tensor] = {}
_WGRAD_STREAMS: Dict[Tuple[int, int], torch.cuda.Stream] = {}
_WGRAD_LANES = int(os.environ.get("SM120_FP4_WGRAD_LANES", "1"))
if _WGRAD_LANES not in (1, 2):
    raise RuntimeError("SM120_FP4_WGRAD_LANES must be 1 or 2")


def _wgrad_stream(device_index: int, lane: int = 0) -> torch.cuda.Stream:
    lane = int(lane)
    if lane < 0 or lane >= _WGRAD_LANES:
        raise RuntimeError(
            f"Wgrad lane {lane} is outside configured lane count {_WGRAD_LANES}"
        )
    key = (int(device_index), lane)
    stream = _WGRAD_STREAMS.get(key)
    if stream is None:
        stream = torch.cuda.Stream(device=device_index)
        _WGRAD_STREAMS[key] = stream
    return stream


def _mlp_wgrad_lanes() -> Tuple[int, int]:
    # lane0 owns FC2 Wgrad.  With two lanes, FC1 Wgrad can start as soon as the
    # dSiLU quantization is ready instead of waiting behind a still-running FC2
    # Wgrad.  One-lane mode is bit-for-bit the original R20 enqueue topology.
    return (0, 1 if _WGRAD_LANES >= 2 else 0)

# The two backward quantization products are scratch: each one is consumed by
# its Dgrad/Wgrad GEMMs before the autograd engine can move to the next trunk
# MLP on the same CUDA stream.  Sharing only their packed data/scale storage
# removes ~3.4 GiB at the production 32-layer/16K shape while preserving a
# private delayed-amax history and RNG counter per layer.
_SHARED_GRAD_SCRATCH_ENABLED = os.environ.get(
    "SM120_FP4_SHARED_GRAD_SCRATCH", "1"
) == "1"
_SHARED_GRAD_PACKED_STORAGE: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}

# R20's eight MLA MLP-residual checkpoints never consume the original forward's
# FP4 fc2 input during backward: TE non-reentrant checkpointing triggers one
# complete MLP replay when ctx.saved_tensors are unpacked.  They reuse one
# packed fc2-input workspace while keeping private delayed-amax metadata.  The
# 24 KDA MLPs remain private and recompute only their BF16 FC1 output in custom
# backward.
_SHARED_RECOMPUTE_FC2_ENABLED = os.environ.get(
    "SM120_FP4_SHARED_RECOMPUTE_FC2", "1"
) == "1"
_SHARED_RECOMPUTE_FC2_PACKED_STORAGE: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}

# R26 production memory mode.  These switches deliberately shorten activation
# lifetime without changing the canonical BF16 parameter/gradient state.
_R26_EPHEMERAL_MLP_Q_LN = os.environ.get("R26_EPHEMERAL_MLP_Q_LN", "1") == "1"
_R26_EPHEMERAL_MLP_FC2_INPUT = os.environ.get("R26_EPHEMERAL_MLP_FC2_INPUT", "1") == "1"
_R29_FUSED_FC1_SILU_FP4 = os.environ.get("R29_FUSED_FC1_SILU_FP4", "1") == "1"


def _allocate_shared_grad_buffers(tensor: torch.Tensor) -> SM120NVFP4Buffers:
    if not _SHARED_GRAD_SCRATCH_ENABLED:
        return allocate_sm120_nvfp4_buffers(tensor)
    device_index = int(tensor.device.index or 0)
    key = (device_index, int(tensor.shape[0]), int(tensor.shape[1]))
    shared = _SHARED_GRAD_PACKED_STORAGE.get(key)
    if shared is None:
        shared = allocate_sm120_nvfp4_buffers(tensor)
        _SHARED_GRAD_PACKED_STORAGE[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(tensor, shared_storage=shared)


def _allocate_shared_recompute_fc2_buffers(tensor: torch.Tensor) -> SM120NVFP4Buffers:
    if not _SHARED_RECOMPUTE_FC2_ENABLED:
        return allocate_sm120_nvfp4_buffers(tensor)
    device_index = int(tensor.device.index or 0)
    key = (device_index, int(tensor.shape[0]), int(tensor.shape[1]))
    shared = _SHARED_RECOMPUTE_FC2_PACKED_STORAGE.get(key)
    if shared is None:
        shared = allocate_sm120_nvfp4_buffers(tensor)
        _SHARED_RECOMPUTE_FC2_PACKED_STORAGE[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(tensor, shared_storage=shared)


def _gemm(
    a: Any,
    b: Any,
    *,
    layout: str = "TN",
    out_dtype: torch.dtype = torch.bfloat16,
    grad: bool = False,
    auxiliary_workspace: bool = False,
    auxiliary_workspace_lane: int = 0,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
) -> torch.Tensor:
    transa = layout[0] == "T"
    transb = layout[1] == "T"
    device_index = int(a.device.index or 0)
    primary_workspace = _GEMM_WORKSPACES.get(device_index)
    if primary_workspace is None:
        primary_workspace = get_cublas_workspace(device_index, False, False)
        _GEMM_WORKSPACES[device_index] = primary_workspace
    if auxiliary_workspace:
        lane = int(auxiliary_workspace_lane)
        if lane < 0 or lane >= _WGRAD_LANES:
            raise RuntimeError(
                f"auxiliary GEMM workspace lane {lane} exceeds {_WGRAD_LANES}"
            )
        key = (device_index, lane)
        workspace = _AUX_GEMM_WORKSPACES.get(key)
        if workspace is None:
            # Concurrent cuBLASLt calls must never alias their scratch space.
            workspace = torch.empty_like(primary_workspace)
            _AUX_GEMM_WORKSPACES[key] = workspace
    else:
        workspace = primary_workspace
    if out is not None:
        if not out.is_contiguous():
            raise RuntimeError("R22 GEMM accumulation output must be contiguous")
        if out.dtype != out_dtype:
            raise RuntimeError(
                f"R22 GEMM output dtype mismatch: tensor={out.dtype} requested={out_dtype}"
            )
    out, _, _, _ = tex.generic_gemm(
        a,
        transa,
        b,
        transb,
        out,
        None,
        TE_DType[out_dtype],
        None,
        TE_DType[torch.bfloat16],
        False,
        None,
        grad,
        workspace,
        workspace.shape[0],
        bool(accumulate),
        False,
        comm_overlap=None,
        comm_type=None,
        extra_output=None,
        bulk_overlap=False,
        alpha=1.0,
        beta=1.0 if accumulate else 0.0,
    )
    return out


# R29 fixed-shape FC1 producer fusion. The Tensor-Core dot consumes the same
# NVFP4 rowwise data/scales as cuBLASLt, preserves the old BF16 FC1 boundary,
# applies SiLU in-register, and emits only the rowwise NVFP4 payload required by
# FC2 fprop. Backward still rebuilds its own columnwise Wgrad representation.
_R29_FC1_M = 16384
_R29_FC1_K = 1280
_R29_FC1_N = 5120
_R29_FC1_BM = 128
_R29_FC1_BN = 128
_R29_FC1_BK = 256
_R29_FC1_VEC = 16
_R29_FC1_GLOBAL_DENOM = 448.0 * 6.0


@triton.jit
def _r29_load_nvfp4_scale_block(
    scale_ptr,
    nonk_block,
    k_iter,
    SCALE_GROUPS_TOTAL: tl.constexpr,
    SWIZZLED: tl.constexpr,
):
    """Return logical [128,16] E4M3 scales for one [128,256] tile."""
    if SWIZZLED:
        offs = tl.arange(0, 2048)
        base = (nonk_block * SCALE_GROUPS_TOTAL + k_iter * 4) * 512
        raw = tl.load(scale_ptr + base + offs)
        return raw.reshape(4, 32, 4, 4).trans(2, 1, 0, 3).reshape(128, 16)
    row = tl.arange(0, 128)[:, None]
    sk = tl.arange(0, 16)[None, :]
    return tl.load(
        scale_ptr
        + (nonk_block * 128 + row) * (SCALE_GROUPS_TOTAL * 4)
        + k_iter * 16
        + sk
    )


@triton.jit
def _r29_pack_e2m1x2_rn_satfinite(values):
    pairs = values.reshape(values.shape[0], values.shape[1] // 2, 2)
    lo_f, hi_f = tl.split(pairs)
    lo_f32 = lo_f.to(tl.float32)
    hi_f32 = hi_f.to(tl.float32)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b8 r;
            cvt.rn.satfinite.e2m1x2.f32 r, $1, $2;
            mov.b32 $0, {r, r, r, r};
        }
        """,
        constraints="=r,f,f",
        args=[hi_f32, lo_f32],
        dtype=tl.uint8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _r29_fc1_producer_kernel(
    x_data, x_scale, x_amax,
    w_data, w_scale, w_amax,
    out_data, out_scale, out_active_amax, bf16_out,
    X_SWIZZLED: tl.constexpr,
    W_SWIZZLED: tl.constexpr,
    EMIT_FP4: tl.constexpr,
    STORE_BF16: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    VEC: tl.constexpr,
    GLOBAL_DENOM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k_bytes = tl.arange(0, BK // 2)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(K // BK):
        x_tile = tl.load(
            x_data
            + offs_m[:, None] * (K // 2)
            + kk * (BK // 2)
            + offs_k_bytes[None, :]
        )
        w_tile = tl.load(
            w_data
            + offs_n[:, None] * (K // 2)
            + kk * (BK // 2)
            + offs_k_bytes[None, :]
        )
        sx = _r29_load_nvfp4_scale_block(
            x_scale, pid_m, kk, K // VEC // 4, X_SWIZZLED
        )
        sw = _r29_load_nvfp4_scale_block(
            w_scale, pid_n, kk, K // VEC // 4, W_SWIZZLED
        )
        acc = tl.dot_scaled(x_tile, sx, "e2m1", w_tile.T, sw, "e2m1", acc)

    gx = tl.load(x_amax).to(tl.float32) / GLOBAL_DENOM
    gw = tl.load(w_amax).to(tl.float32) / GLOBAL_DENOM
    fc1_bf16 = (acc * gx * gw).to(tl.bfloat16)
    fc1 = fc1_bf16.to(tl.float32)
    if STORE_BF16:
        tl.store(
            bf16_out
            + offs_m[:, None] * N
            + offs_n[None, :],
            fc1_bf16,
        )

    if EMIT_FP4:
        silu = fc1 * (1.0 / (1.0 + tl.exp(-fc1)))
        active_amax = tl.load(out_active_amax).to(tl.float32)
        silu3 = silu.reshape(BM, BN // VEC, VEC)
        vec_max = tl.max(tl.abs(silu3), axis=2, keep_dims=True)
        global_encode = GLOBAL_DENOM / active_amax
        decode = vec_max * (global_encode / 6.0)
        decode = tl.minimum(decode, 448.0).to(tl.float8e4nv)
        decode_f32 = decode.to(tl.float32)
        global_decode = active_amax / GLOBAL_DENOM
        denom = decode_f32 * global_decode
        encode = tl.where(denom == 0.0, 0.0, 1.0 / denom)
        scaled = silu3 * encode
        scaled = tl.maximum(tl.minimum(scaled, 6.0), -6.0)
        packed = _r29_pack_e2m1x2_rn_satfinite(scaled.reshape(BM, BN))

        packed_cols = tl.arange(0, BN // 2)
        tl.store(
            out_data
            + offs_m[:, None] * (N // 2)
            + pid_n * (BN // 2)
            + packed_cols[None, :],
            packed,
        )
        scale_cols = tl.arange(0, BN // VEC)
        tl.store(
            out_scale
            + offs_m[:, None] * (N // VEC)
            + pid_n * (BN // VEC)
            + scale_cols[None, :],
            decode.reshape(BM, BN // VEC),
        )


def _r29_ensure_fc2_input_buffers(
    owner: "SM120TrunkFP4MLP", x: torch.Tensor
) -> SM120NVFP4Buffers:
    slot = "fc2_input"
    shape_key = (_R29_FC1_M, _R29_FC1_N, x.device)
    if owner._quant_buffer_shapes.get(slot) != shape_key:
        shape_only = torch.empty((), device=x.device, dtype=x.dtype).expand(
            _R29_FC1_M, _R29_FC1_N
        )
        owner._quant_buffers[slot] = _allocate_shared_recompute_fc2_buffers(shape_only)
        owner._quant_buffer_shapes[slot] = shape_key
        owner._delayed_initialized[slot] = False
        _longtrain_restore_fp4_slot_if_pending(owner, slot)
    return owner._quant_buffers[slot]


def _r29_fc1_custom_nvfp4_view(
    value: Any, nonk: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Expose TE NVFP4 raw buffers only when the R29 producer can consume them."""
    if not _is_nvfp4(value):
        return None
    row = getattr(value, "_rowwise_data", None)
    scale = getattr(value, "_rowwise_scale_inv", None)
    amax = getattr(value, "_amax_rowwise", None)
    if row is None or scale is None or amax is None:
        return None
    if row.device != device or scale.device != device or amax.device != device:
        return None
    if row.dtype != torch.uint8 or not row.is_contiguous():
        return None
    if int(row.numel()) != int(nonk) * (_R29_FC1_K // 2):
        return None
    if not scale.is_contiguous():
        return None
    if int(scale.numel()) != int(nonk) * (_R29_FC1_K // _R29_FC1_VEC):
        return None
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e4m3fn)
    elif scale.dtype != torch.float8_e4m3fn:
        return None
    if amax.dtype != torch.float32 or int(amax.numel()) != 1:
        return None
    return row, scale, amax


def _r29_fc1_silu_fp4_forward(
    owner: "SM120TrunkFP4MLP", q_w1: Any, q_ln: Any, x: torch.Tensor
) -> Any | None:
    if not _R29_FUSED_FC1_SILU_FP4 or not owner.training:
        # Evaluation/no-grad keeps the qualified legacy quantizer so delayed-amax
        # next-state is produced before SM120TrunkFP4MLP.forward() commits it.
        return None
    if tuple(x.shape) != (_R29_FC1_M, _R29_FC1_K):
        raise RuntimeError(
            f"R29 fused FC1 requires x={(_R29_FC1_M, _R29_FC1_K)}, got {tuple(x.shape)}"
        )
    buffers = _r29_ensure_fc2_input_buffers(owner, x)
    if not owner._delayed_initialized.get("fc2_input", False):
        return None

    x_raw = _r29_fc1_custom_nvfp4_view(q_ln, _R29_FC1_M, x.device)
    w_raw = _r29_fc1_custom_nvfp4_view(q_w1, _R29_FC1_N, x.device)
    if x_raw is None or w_raw is None:
        # Keep the original qualified FC1 path for a TE storage representation
        # that cannot be consumed directly by this optimization.
        return None
    x_data, x_scale, x_amax = x_raw
    w_data, w_scale, w_amax = w_raw

    if buffers.row_scale.shape != (
        _R29_FC1_M,
        _R29_FC1_N // _R29_FC1_VEC,
    ):
        raise RuntimeError(
            f"R29 FC2 row-scale shape drift: {tuple(buffers.row_scale.shape)}"
        )
    if buffers.row_data.shape != (_R29_FC1_M, _R29_FC1_N // 2):
        raise RuntimeError(
            f"R29 FC2 row-data shape drift: {tuple(buffers.row_data.shape)}"
        )

    x_swizzled = bool(getattr(q_ln, "_with_gemm_swizzled_scales", False))
    w_swizzled = bool(getattr(q_w1, "_with_gemm_swizzled_scales", False))
    grid = (_R29_FC1_M // _R29_FC1_BM, _R29_FC1_N // _R29_FC1_BN)
    _r29_fc1_producer_kernel[grid](
        x_data,
        x_scale,
        x_amax,
        w_data,
        w_scale,
        w_amax,
        buffers.row_data,
        buffers.row_scale.view(torch.float8_e4m3fn),
        buffers.row_amax,
        x,  # ignored when STORE_BF16=False; valid CUDA pointer keeps ABI simple.
        X_SWIZZLED=x_swizzled,
        W_SWIZZLED=w_swizzled,
        EMIT_FP4=True,
        STORE_BF16=False,
        BM=_R29_FC1_BM,
        BN=_R29_FC1_BN,
        BK=_R29_FC1_BK,
        K=_R29_FC1_K,
        N=_R29_FC1_N,
        VEC=_R29_FC1_VEC,
        GLOBAL_DENOM=_R29_FC1_GLOBAL_DENOM,
        num_warps=8,
        num_stages=3,
    )
    owner._r20_quantize_counts["fc2_input"] = (
        owner._r20_quantize_counts.get("fc2_input", 0) + 1
    )
    return _nvfp4_rowwise_only_alias(buffers.storage)


def _r29_fc1_bf16_recompute(q_w1: Any, q_ln: Any, x: torch.Tensor) -> torch.Tensor:
    """Run the same R29 FC1 dot as forward, but materialize BF16 for backward."""
    if not _R29_FUSED_FC1_SILU_FP4:
        return _gemm(q_w1, q_ln, out_dtype=torch.bfloat16)
    if tuple(x.shape) != (_R29_FC1_M, _R29_FC1_K) or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise RuntimeError(
            f"R29 FC1 BF16 recompute requires CUDA BF16 {(_R29_FC1_M, _R29_FC1_K)}, "
            f"got shape={tuple(x.shape)} dtype={x.dtype} device={x.device}"
        )
    x_raw = _r29_fc1_custom_nvfp4_view(q_ln, _R29_FC1_M, x.device)
    w_raw = _r29_fc1_custom_nvfp4_view(q_w1, _R29_FC1_N, x.device)
    if x_raw is None or w_raw is None:
        return _gemm(q_w1, q_ln, out_dtype=torch.bfloat16)
    x_data, x_scale, x_amax = x_raw
    w_data, w_scale, w_amax = w_raw
    out = torch.empty((_R29_FC1_M, _R29_FC1_N), device=x.device, dtype=torch.bfloat16)
    x_swizzled = bool(getattr(q_ln, "_with_gemm_swizzled_scales", False))
    w_swizzled = bool(getattr(q_w1, "_with_gemm_swizzled_scales", False))
    grid = (_R29_FC1_M // _R29_FC1_BM, _R29_FC1_N // _R29_FC1_BN)
    _r29_fc1_producer_kernel[grid](
        x_data,
        x_scale,
        x_amax,
        w_data,
        w_scale,
        w_amax,
        x_data,  # ignored when EMIT_FP4=False
        x_scale,  # ignored when EMIT_FP4=False
        x_amax,  # ignored output amax
        out,
        X_SWIZZLED=x_swizzled,
        W_SWIZZLED=w_swizzled,
        EMIT_FP4=False,
        STORE_BF16=True,
        BM=_R29_FC1_BM,
        BN=_R29_FC1_BN,
        BK=_R29_FC1_BK,
        K=_R29_FC1_K,
        N=_R29_FC1_N,
        VEC=_R29_FC1_VEC,
        GLOBAL_DENOM=_R29_FC1_GLOBAL_DENOM,
        num_warps=8,
        num_stages=3,
    )
    return out


class _SM120TrunkMLPFunction(torch.autograd.Function):
    """Autograd glue for six real NVFP4 GEMMs (Fprop/Dgrad/Wgrad)."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        norm_weight: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc2_weight: torch.Tensor,
        owner: "SM120TrunkFP4MLP",
    ) -> torch.Tensor:
        if inp.device.type != "cuda" or inp.dtype != torch.bfloat16:
            raise RuntimeError("SM120 FP4 MLP requires a CUDA BF16 activation tensor")
        if inp.shape[-1] != owner.hidden_size:
            raise RuntimeError(
                f"Expected hidden size {owner.hidden_size}, got {inp.shape[-1]}"
            )

        input_shape = tuple(inp.shape)
        x = inp.reshape(-1, owner.hidden_size).contiguous()
        if x.shape[0] % 32:
            raise RuntimeError("Flattened token rows must be divisible by 32 for NVFP4")

        gamma_bf16 = norm_weight.to(dtype=torch.bfloat16)
        q_w1, q_w2 = owner._get_quantized_weights(fc1_weight, fc2_weight)

        # TE's RMSNorm CUDA entry point writes the normalized output directly
        # into NVFP4 rowwise+columnwise storage. No BF16 norm output is emitted.
        q_ln, _, rsigma = tex.rmsnorm_fwd(
            x,
            gamma_bf16,
            owner.eps,
            None,
            owner._q_norm_input,
            TE_DType[torch.bfloat16],
            0,
            False,
        )
        if owner.policy.require_fused_norm_quant and not _is_nvfp4(q_ln):
            raise RuntimeError("RMSNorm did not emit an NVFP4 tensor")

        # R29: after delayed scaling has been initialized once, FC1 no longer
        # materializes the 160MiB BF16 [16384,5120] output in forward.
        q_fc2_in = _r29_fc1_silu_fp4_forward(owner, q_w1, q_ln, x)
        fc1_out = None
        if q_fc2_in is None:
            fc1_out = _gemm(q_w1, q_ln, out_dtype=torch.bfloat16)
            q_fc2_in = owner._quantize_activation(
                "fc2_input",
                fc1_out,
                quantizer=owner._q_fc2_input,
                mode="silu",
                stochastic_rounding=False,
                defer_delayed_commit=True,
            )
        if owner.policy.require_fused_silu_quant and not _is_nvfp4(q_fc2_in):
            raise RuntimeError("SiLU did not emit an NVFP4 tensor")

        out = _gemm(q_w2, q_fc2_in, out_dtype=torch.bfloat16)

        ctx.owner = owner
        ctx.input_shape = input_shape
        # R26: q_ln is a compute representation, not training state.  Rebuild it
        # from x/gamma in backward so 32 packed copies do not survive the forward.
        ctx.q_ln = None if _R26_EPHEMERAL_MLP_Q_LN else q_ln
        ctx.recompute_fc1_for_backward = owner.recompute_fc1_for_backward
        # An R20-checkpointed MLA MLP intentionally does not retain a direct
        # reference to the shared packed fc2-input buffer. During backward,
        # unpacking ctx.saved_tensors triggers the MLP residual replay first;
        # replay refreshes the shared buffer immediately before Wgrad consumes
        # it. R26 uses one packed payload group across both MLA and KDA layers;
        # per-layer descriptors/amax history remain private.
        ctx.q_fc2_in = (
            None
            if (_R26_EPHEMERAL_MLP_FC2_INPUT or owner.checkpoint_recomputed_fc2_input)
            else q_fc2_in
        )
        ctx.q_w1 = q_w1
        ctx.q_w2 = q_w2
        if owner.recompute_fc1_for_backward:
            ctx.save_for_backward(x, norm_weight, gamma_bf16, rsigma)
        else:
            ctx.save_for_backward(x, norm_weight, gamma_bf16, fc1_out, rsigma)
        return out.reshape(*input_shape[:-1], owner.hidden_size)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        owner: SM120TrunkFP4MLP = ctx.owner
        _loop_record_fp4_backward(owner)
        backward_observer = getattr(owner, "_r20_mlp_backward_observer", None)
        if not callable(backward_observer):
            raise RuntimeError("R20 MLP backward observer was not installed")
        backward_observer()
        # For checkpointed MLA MLPs, this unpack is the ordering point that
        # forces the MLP replay.  The replay rewrites the
        # shared fc2-input packed storage before any Wgrad below can read it.
        if ctx.recompute_fc1_for_backward:
            x, norm_weight, gamma_bf16, rsigma = ctx.saved_tensors
            fc1_out = None
        else:
            x, norm_weight, gamma_bf16, fc1_out, rsigma = ctx.saved_tensors
        # Rebuild q_ln on demand.  The TE RMSNorm+NVFP4 entry point is
        # deterministic for this activation path and avoids keeping one packed
        # [16384,1280] tensor per trunk layer alive across the forward.
        q_ln = ctx.q_ln
        if q_ln is None:
            q_ln, _, _ = tex.rmsnorm_fwd(
                x,
                gamma_bf16,
                owner.eps,
                None,
                owner._q_norm_input,
                TE_DType[torch.bfloat16],
                0,
                False,
            )
            if owner.policy.require_fused_norm_quant and not _is_nvfp4(q_ln):
                raise RuntimeError("R26 RMSNorm recompute did not emit NVFP4")

        if owner.checkpoint_recomputed_fc2_input:
            # MLA residual checkpoint replay has just regenerated this shared
            # scratch before the original custom backward resumes.
            buffers = owner._quant_buffers.get("fc2_input")
            if buffers is None:
                raise RuntimeError("Checkpoint recompute did not materialize fc2_input storage")
            q_fc2_in = buffers.storage
        elif _R26_EPHEMERAL_MLP_FC2_INPUT:
            q_fc2_in = None
        else:
            q_fc2_in = ctx.q_fc2_in
            if q_fc2_in is None:
                raise RuntimeError("Non-checkpointed FP4 MLP lost its private fc2_input")
        if q_fc2_in is None:
            # KDA path: regenerate the deterministic FC2 input before its Wgrad.
            # FC1 was already a backward recompute in R25, so the new cost is the
            # q_ln rebuild plus one SiLU->NVFP4 conversion, not another retained
            # 160MiB activation.
            if fc1_out is None:
                fc1_out = _r29_fc1_bf16_recompute(ctx.q_w1, q_ln, x)
            q_fc2_in = owner._quantize_activation(
                "fc2_input",
                fc1_out,
                quantizer=owner._q_fc2_input,
                mode="silu",
                stochastic_rounding=False,
                defer_delayed_commit=True,
            )
            if owner.policy.require_fused_silu_quant and not _is_nvfp4(q_fc2_in):
                raise RuntimeError("R26 SiLU recompute did not emit NVFP4")

        dy2 = grad_output.reshape(-1, owner.hidden_size).contiguous().to(torch.bfloat16)

        # Gradients use the default NVFP4 training policy: RHT plus stochastic
        # rounding. The wheel must provide a real SM120-capable conversion path.
        q_dy2 = owner._quantize_activation(
            "fc2_grad",
            dy2,
            quantizer=owner._q_fc2_grad,
            mode="identity",
            stochastic_rounding=owner.policy.gradient_stochastic_rounding,
            seed=owner._sr_seed + 17,
            defer_delayed_commit=True,
        )

        # FC2 Dgrad and Wgrad are independent once q_dy2 is ready.  In the
        # eager-only candidate, enqueue Wgrad on a private stream/workspace so
        # its tensor-core work can overlap the Dgrad -> dSiLU/quant path.
        main_stream = torch.cuda.current_stream(dy2.device)
        # Parallel wgrad forks side streams; CUDA graph capture requires every
        # forked stream to rejoin before capture_end and TE's backward capture
        # cannot guarantee it.  Serialize wgrad onto the capturing stream there.
        _pw = bool(owner.policy.parallel_wgrad) and not torch.cuda.is_current_stream_capturing()
        wgrad_stream_fc2 = None
        wgrad_stream_fc1 = None
        wgrad_lane_fc2, wgrad_lane_fc1 = _mlp_wgrad_lanes()
        direct_wgrad_accum = bool(
            owner.manual_grad_accumulation and _R22_FP4_WGRAD_GEMM_ACCUM
        )
        wgrad_overwrite = bool(_loop_parameter_bank(owner)._grad_accumulators_need_overwrite)
        wgrad_out2 = (
            owner._get_parameter_grad_accumulator("fc2_weight", owner.fc2_weight)
            if direct_wgrad_accum else None
        )
        wgrad_out1 = (
            owner._get_parameter_grad_accumulator("fc1_weight", owner.fc1_weight)
            if direct_wgrad_accum else None
        )
        wgrad_dtype = owner.fc1_weight.dtype if direct_wgrad_accum else torch.float32
        side_accum_w = bool(_pw and owner.manual_grad_accumulation and not direct_wgrad_accum)
        if _pw:
            wgrad_stream_fc2 = _wgrad_stream(
                int(dy2.device.index or 0), wgrad_lane_fc2
            )
            wgrad_stream_fc2.wait_stream(main_stream)
            with torch.cuda.stream(wgrad_stream_fc2):
                d_w2 = _gemm(
                    q_fc2_in,
                    q_dy2,
                    layout="NT",
                    out_dtype=wgrad_dtype,
                    grad=True,
                    auxiliary_workspace=True,
                    auxiliary_workspace_lane=wgrad_lane_fc2,
                    out=wgrad_out2,
                    accumulate=direct_wgrad_accum and not wgrad_overwrite,
                )
                if side_accum_w:
                    acc_w2 = owner._get_parameter_grad_accumulator("fc2_weight", owner.fc2_weight)
                    if wgrad_overwrite:
                        acc_w2.copy_(d_w2)
                    else:
                        acc_w2.add_(d_w2)

        d_fc1_out = _gemm(
            ctx.q_w2,
            q_dy2,
            layout="NN",
            out_dtype=torch.bfloat16,
            grad=True,
        )
        if not _pw:
            d_w2 = _gemm(
                q_fc2_in,
                q_dy2,
                layout="NT",
                out_dtype=wgrad_dtype,
                grad=True,
                out=wgrad_out2,
                accumulate=direct_wgrad_accum and not wgrad_overwrite,
            )

        if fc1_out is None:
            # KDA MLPs already recompute FC1 instead of retaining 160MiB BF16
            # outputs.  R26 also rebuilds q_ln, so neither packed input survives
            # the forward.
            fc1_out = _r29_fc1_bf16_recompute(ctx.q_w1, q_ln, x)

        # Fuse dSiLU and quantization of the FC1 gradient consumed by both the
        # FC1 Dgrad and Wgrad GEMMs.
        q_d_fc1 = owner._quantize_activation(
            "fc1_grad",
            d_fc1_out,
            quantizer=owner._q_fc1_grad,
            mode="dsilu",
            auxiliary=fc1_out,
            stochastic_rounding=owner.policy.gradient_stochastic_rounding,
            seed=owner._sr_seed + 31,
            defer_delayed_commit=True,
        )
        if owner.policy.require_fused_dsilu_quant and not _is_nvfp4(q_d_fc1):
            raise RuntimeError("dSiLU did not emit an NVFP4 tensor")

        if _pw:
            wgrad_stream_fc1 = _wgrad_stream(
                int(dy2.device.index or 0), wgrad_lane_fc1
            )
            # The FC1 Wgrad only depends on q_ln/q_d_fc1.  A second lane lets
            # it overlap the tail of FC2 Wgrad while the main stream proceeds
            # through Dgrad and RMSNorm backward.
            wgrad_stream_fc1.wait_stream(main_stream)
            with torch.cuda.stream(wgrad_stream_fc1):
                d_w1 = _gemm(
                    q_ln,
                    q_d_fc1,
                    layout="NT",
                    out_dtype=wgrad_dtype,
                    grad=True,
                    auxiliary_workspace=True,
                    auxiliary_workspace_lane=wgrad_lane_fc1,
                    out=wgrad_out1,
                    accumulate=direct_wgrad_accum and not wgrad_overwrite,
                )
                if side_accum_w:
                    acc_w1 = owner._get_parameter_grad_accumulator("fc1_weight", owner.fc1_weight)
                    if wgrad_overwrite:
                        acc_w1.copy_(d_w1)
                    else:
                        acc_w1.add_(d_w1)

        d_ln = _gemm(
            ctx.q_w1,
            q_d_fc1,
            layout="NN",
            out_dtype=torch.bfloat16,
            grad=True,
        )
        if not _pw:
            d_w1 = _gemm(
                q_ln,
                q_d_fc1,
                layout="NT",
                out_dtype=wgrad_dtype,
                grad=True,
                out=wgrad_out1,
                accumulate=direct_wgrad_accum and not wgrad_overwrite,
            )

        d_x, d_gamma = tex.rmsnorm_bwd(
            d_ln,
            x,
            rsigma,
            gamma_bf16,
            0,
            False,
        )

        if _pw:
            assert wgrad_stream_fc2 is not None and wgrad_stream_fc1 is not None
            # Join both matrix lanes only at the autograd boundary.  In one-lane
            # mode these are the same stream and this reduces to the R20 order.
            main_stream.wait_stream(wgrad_stream_fc2)
            if wgrad_stream_fc1 is not wgrad_stream_fc2:
                main_stream.wait_stream(wgrad_stream_fc1)
            d_w1.record_stream(main_stream)
            d_w2.record_stream(main_stream)

        # Commit only after both streams have consumed the scale metadata.
        # R9+ advances the exact delayed-amax values by eager pointer exchange.
        owner._commit_delayed_activation("fc2_input")
        owner._commit_delayed_activation("fc2_grad")
        owner._commit_delayed_activation("fc1_grad")

        d_gamma = d_gamma.to(dtype=norm_weight.dtype)
        if owner.manual_grad_accumulation:
            if direct_wgrad_accum or side_accum_w:
                # Wgrad GEMMs (and side-stream accumulation) already updated the
                # persistent BF16 buffers. Only RMSNorm grad accumulates here.
                owner._accumulate_parameter_grads(
                    d_gamma, None, None, overwrite=wgrad_overwrite
                )
            else:
                owner._accumulate_parameter_grads(d_gamma, d_w1, d_w2)
            return d_x.reshape(ctx.input_shape), None, None, None, None
        # Native autograd accumulation requires gradient dtype to match the BF16
        # formal parameters.  The GEMM itself still accumulates Wgrad in FP32;
        # cast only at the autograd boundary, matching the manual path.
        return (
            d_x.reshape(ctx.input_shape),
            d_gamma,
            d_w1.to(dtype=owner.fc1_weight.dtype),
            d_w2.to(dtype=owner.fc2_weight.dtype),
            None,
        )


class SM120TrunkFP4MLP(nn.Module):
    """Exact 1280 -> 5120 -> 1280 bias-free RMSNorm-SiLU MLP."""

    _instance_counter = 0

    def __init__(
        self,
        hidden_size: int = 1280,
        intermediate_size: int = 5120,
        *,
        eps: float = 1e-5,
        device: str | torch.device = "cuda",
        params_dtype: torch.dtype = torch.float32,
        policy: Optional[SM120FP4Policy] = None,
        manual_grad_accumulation: bool = False,
        checkpoint_recomputed_fc2_input: bool = False,
        recompute_fc1_for_backward: bool = False,
    ) -> None:
        super().__init__()
        if int(hidden_size) != 1280 or int(intermediate_size) != 5120:
            raise RuntimeError(
                "This research operator is intentionally restricted to 1280 <-> 5120"
            )
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("SM120TrunkFP4MLP is restricted to RTX 5090 / SM120")

        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)
        self.policy = policy or SM120FP4Policy()
        self.manual_grad_accumulation = bool(manual_grad_accumulation)
        self.checkpoint_recomputed_fc2_input = bool(checkpoint_recomputed_fc2_input)
        self.recompute_fc1_for_backward = bool(recompute_fc1_for_backward)
        if self.checkpoint_recomputed_fc2_input and self.recompute_fc1_for_backward:
            raise RuntimeError(
                "Full-block checkpointing already recomputes FC1; nested FC1 recompute is invalid"
            )
        instance_index = SM120TrunkFP4MLP._instance_counter
        SM120TrunkFP4MLP._instance_counter += 1
        self._sr_seed = int(20260809 + instance_index * 1_000_003)

        # Keep the formal TE LayerNormMLP state-dict key exactly unchanged.
        self.layer_norm_weight = nn.Parameter(
            torch.ones(self.hidden_size, device=device, dtype=params_dtype)
        )
        self.fc1_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size,
                self.hidden_size,
                device=device,
                dtype=params_dtype,
            )
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(
                self.hidden_size,
                self.intermediate_size,
                device=device,
                dtype=params_dtype,
            )
        )
        nn.init.normal_(self.fc1_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2_weight, mean=0.0, std=0.02)

        self._q_w1 = _weight_quantizer(self.policy)
        self._q_w2 = _weight_quantizer(self.policy)
        self._q_norm_input = _activation_quantizer(self.policy)
        self._q_fc2_input = _activation_quantizer(self.policy)
        self._q_fc2_grad = _gradient_quantizer(self.policy)
        self._q_fc1_grad = _gradient_quantizer(self.policy)

        self._cached_w1: Any = None
        self._cached_w2: Any = None
        self._cached_versions: Optional[Tuple[int, int, int, int]] = None
        self._quant_buffers: Dict[str, SM120NVFP4Buffers] = {}
        self._quant_buffer_shapes: Dict[str, Tuple[int, int, torch.device]] = {}
        self._delayed_initialized: Dict[str, bool] = {}
        self._sr_offset_tensors: Dict[str, torch.Tensor] = {}
        self._parameter_grad_accumulators: Dict[str, torch.Tensor] = {}
        # R22: avoid zeroing ~all FP4 parameter-gradient buffers at every step.
        # The first microbatch after reset overwrites each accumulator; later
        # microbatches add normally.  This is exactly equivalent to 0 + grad.
        self._grad_accumulators_need_overwrite = True
        self._r20_quantize_counts: Dict[str, int] = {}
        self._r20_commit_counts: Dict[str, int] = {}
        self._r20_last_audited_quantize_counts: Dict[str, int] = {}
        self._r20_last_audited_commit_counts: Dict[str, int] = {}
        self._r20_last_audited_sr_offsets: Dict[str, int] = {}
        self.weight_cache_builds = 0
        self._r22_cache_ready_event: Optional[torch.cuda.Event] = None

    @torch.no_grad()
    def copy_from_te(self, module: nn.Module) -> None:
        self.layer_norm_weight.copy_(module.layer_norm_weight)
        self.fc1_weight.copy_(module.fc1_weight)
        self.fc2_weight.copy_(module.fc2_weight)
        self.invalidate_weight_cache()

    @property
    def norm_weight(self) -> nn.Parameter:
        """Compatibility alias without registering a duplicate parameter."""

        return self.layer_norm_weight

    @torch.no_grad()
    def _get_quantized_weights(
        self,
        fc1_weight: torch.Tensor,
        fc2_weight: torch.Tensor,
    ) -> Tuple[Any, Any]:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_quantized_weights(fc1_weight, fc2_weight)
        versions = (
            int(fc1_weight.data_ptr()),
            int(fc1_weight._version),
            int(fc2_weight.data_ptr()),
            int(fc2_weight._version),
        )
        if self._cached_versions != versions:
            if self._cached_w1 is None or self._cached_w2 is None:
                self._cached_w1 = self._q_w1(fc1_weight)
                self._cached_w2 = self._q_w2(fc2_weight)
            else:
                # TE's NVFP4Tensor.quantize_ keeps packed data in place but
                # replaces its GEMM-swizzled scale tensors. CUDA Graph would
                # therefore retain stale scale addresses after optimizer.step.
                # Quantize once into staging storage, then copy every GEMM
                # descriptor buffer into the graph-owned fixed addresses.
                staged_w1 = self._q_w1(fc1_weight)
                staged_w2 = self._q_w2(fc2_weight)
                self._cached_w1.copy_from_storage(staged_w1)
                self._cached_w2.copy_from_storage(staged_w2)
            if not _is_nvfp4(self._cached_w1) or not _is_nvfp4(self._cached_w2):
                raise RuntimeError("Weight quantization did not produce NVFP4 storage")
            self._cached_versions = versions
            self.weight_cache_builds += 1
        ready = self._r22_cache_ready_event
        if ready is not None:
            torch.cuda.current_stream(fc1_weight.device).wait_event(ready)
            self._r22_cache_ready_event = None
        return self._cached_w1, self._cached_w2

    @torch.no_grad()
    def prefetch_weight_cache(self, stream: torch.cuda.Stream) -> None:
        if not _R22_FP4_WEIGHT_PREFETCH:
            return
        with torch.cuda.stream(stream):
            self._get_quantized_weights(self.fc1_weight, self.fc2_weight)
            event = torch.cuda.Event()
            event.record(stream)
        self._r22_cache_ready_event = event

    def invalidate_weight_cache(self) -> None:
        """Call immediately after optimizer.step()."""

        # Retain allocated NVFP4 storage so a captured graph never observes a
        # different pointer.  Clearing the version forces one in-place refresh.
        self._cached_versions = None
        self._r22_cache_ready_event = None

    def _sr_offset_tensor(self, slot: str, device: torch.device) -> torch.Tensor:
        """Return a graph-stable device RNG counter for one quantization slot."""

        value = self._sr_offset_tensors.get(slot)
        if value is None or value.device != device:
            value = torch.zeros((1,), device=device, dtype=torch.int64)
            self._sr_offset_tensors[slot] = value
        return value

    def _quantize_activation(
        self,
        slot: str,
        tensor: torch.Tensor,
        **kwargs: Any,
    ) -> Any:
        """Quantize into a call-site workspace reused on the current stream."""

        shape_key = (int(tensor.shape[0]), int(tensor.shape[1]), tensor.device)
        if self._quant_buffer_shapes.get(slot) != shape_key:
            if slot in ("fc1_grad", "fc2_grad"):
                self._quant_buffers[slot] = _allocate_shared_grad_buffers(tensor)
            elif slot == "fc2_input" and (
                _R26_EPHEMERAL_MLP_FC2_INPUT or self.checkpoint_recomputed_fc2_input
            ):
                # R26 makes FC2 input a single global packed scratch.  Every
                # layer still owns private delayed-amax metadata; KDA backward
                # regenerates the packed payload from its already-required FC1
                # recompute, while MLA checkpoint replay refreshes it normally.
                self._quant_buffers[slot] = _allocate_shared_recompute_fc2_buffers(tensor)
            else:
                self._quant_buffers[slot] = allocate_sm120_nvfp4_buffers(tensor)
            self._quant_buffer_shapes[slot] = shape_key
            self._delayed_initialized[slot] = False
            _longtrain_restore_fp4_slot_if_pending(self, slot)
        defer_delayed_commit = bool(kwargs.pop("defer_delayed_commit", False))
        stochastic_rounding = bool(kwargs.get("stochastic_rounding", False))
        rng_offset_tensor = None
        if stochastic_rounding:
            rng_offset_tensor = self._sr_offset_tensor(slot, tensor.device)
        result = quantize_sm120_nvfp4(
            tensor,
            buffers=self._quant_buffers[slot],
            delayed=self.policy.delayed_activation_scaling,
            initialize_delayed=not self._delayed_initialized.get(slot, False),
            rng_offset_tensor=rng_offset_tensor,
            **kwargs,
        )
        self._r20_quantize_counts[slot] = self._r20_quantize_counts.get(slot, 0) + 1
        if rng_offset_tensor is not None:
            # Enqueued after quantization on the same stream.  CUDA Graph records
            # this increment, so stochastic-rounding samples do not freeze.
            rng_offset_tensor.add_(int(tensor.numel()))
        if self.policy.delayed_activation_scaling:
            self._delayed_initialized[slot] = True
            if not defer_delayed_commit:
                self._commit_delayed_activation(slot)
        return result

    def _commit_delayed_activation(self, slot: str) -> None:
        """Advance a deferred delayed-amax slot once its tensor is consumed."""

        if not self.policy.delayed_activation_scaling:
            return
        if not self._delayed_initialized.get(slot, False):
            raise RuntimeError(f"Delayed activation slot was not initialized: {slot}")
        buffers = self._quant_buffers[slot]
        swap_sm120_nvfp4_delayed_amax(buffers)
        self._r20_commit_counts[slot] = self._r20_commit_counts.get(slot, 0) + 1

    def _get_parameter_grad_accumulator(
        self, name: str, parameter: torch.Tensor
    ) -> torch.Tensor:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_parameter_grad_accumulator(name, parameter)
        accumulator = self._parameter_grad_accumulators.get(name)
        if accumulator is None:
            accumulator = torch.empty_like(parameter)
            self._parameter_grad_accumulators[name] = accumulator
        return accumulator

    def _accumulate_parameter_grads(
        self,
        d_gamma: torch.Tensor,
        d_w1: torch.Tensor | None,
        d_w2: torch.Tensor | None,
        *,
        overwrite: bool | None = None,
    ) -> None:
        """Accumulate graph-replayed parameter grads in persistent BF16 storage."""
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._accumulate_parameter_grads(d_gamma, d_w1, d_w2, overwrite=overwrite)

        values = [
            ("layer_norm_weight", self.layer_norm_weight, d_gamma),
            ("fc1_weight", self.fc1_weight, d_w1),
            ("fc2_weight", self.fc2_weight, d_w2),
        ]
        overwrite_now = (
            bool(self._grad_accumulators_need_overwrite)
            if overwrite is None else bool(overwrite)
        )
        for name, parameter, grad in values:
            if grad is None:
                continue
            accumulator = self._get_parameter_grad_accumulator(name, parameter)
            if overwrite_now:
                accumulator.copy_(grad)
            else:
                accumulator.add_(grad)
        self._grad_accumulators_need_overwrite = False

    def materialize_accumulated_parameter_grads(self) -> None:
        """Bind persistent accumulators to Parameter.grad before clipping/update."""

        if not self.manual_grad_accumulation:
            return
        parameters = {
            "layer_norm_weight": self.layer_norm_weight,
            "fc1_weight": self.fc1_weight,
            "fc2_weight": self.fc2_weight,
        }
        missing = [
            name for name in parameters if name not in self._parameter_grad_accumulators
        ]
        if missing:
            raise RuntimeError(f"Missing SM120 FP4 accumulated gradients: {missing}")
        if self._grad_accumulators_need_overwrite:
            raise RuntimeError("SM120 FP4 gradient accumulators contain no current-step gradients")
        for name, parameter in parameters.items():
            parameter.grad = self._parameter_grad_accumulators[name]

    @torch.no_grad()
    def reset_accumulated_parameter_grads(self) -> None:
        """Logically clear accumulators without launching full-buffer zero kernels."""

        self._grad_accumulators_need_overwrite = True

    @torch.no_grad()
    def snapshot_capture_state(self) -> Dict[str, Any]:
        """Snapshot mutable non-parameter state before CUDA Graph warmup/capture.

        TE's graph builder executes real forward/backward warmups.  Without an
        explicit rollback those warmups would advance delayed amax, stochastic
        rounding counters and the manual parameter-grad accumulators before the
        first real replay.  Weight-cache storage is intentionally *not* rolled
        back: capture is allowed to populate its fixed-address FP4 descriptors.
        """

        quant_state: Dict[str, Dict[str, torch.Tensor]] = {}
        for slot, buffers in self._quant_buffers.items():
            quant_state[slot] = {
                "row_amax": buffers.row_amax.clone(),
                "column_amax": buffers.column_amax.clone(),
                "row_amax_next": buffers.row_amax_next.clone(),
                "column_amax_next": buffers.column_amax_next.clone(),
            }
        return {
            "delayed_initialized": dict(self._delayed_initialized),
            "quant_state": quant_state,
            "sr_offsets": {name: value.clone() for name, value in self._sr_offset_tensors.items()},
            "grad_accumulators": {
                name: value.clone() for name, value in self._parameter_grad_accumulators.items()
            },
            "grad_accumulators_need_overwrite": bool(self._grad_accumulators_need_overwrite),
        }

    @torch.no_grad()
    def restore_capture_state(self, state: Dict[str, Any]) -> None:
        """Restore the state saved by :meth:`snapshot_capture_state`."""

        saved_quant = state.get("quant_state", {})
        for slot, buffers in self._quant_buffers.items():
            saved = saved_quant.get(slot)
            if saved is None:
                # A buffer first created during capture has no pre-capture
                # history.  Reset it to an uninitialized delayed-scale state.
                buffers.row_amax.zero_()
                buffers.column_amax.zero_()
                buffers.row_amax_next.zero_()
                buffers.column_amax_next.zero_()
                self._delayed_initialized[slot] = False
                continue
            buffers.row_amax.copy_(saved["row_amax"])
            buffers.column_amax.copy_(saved["column_amax"])
            buffers.row_amax_next.copy_(saved["row_amax_next"])
            buffers.column_amax_next.copy_(saved["column_amax_next"])

        self._delayed_initialized = dict(state.get("delayed_initialized", {}))

        saved_offsets = state.get("sr_offsets", {})
        for slot, value in self._sr_offset_tensors.items():
            saved = saved_offsets.get(slot)
            if saved is None:
                value.zero_()
            else:
                value.copy_(saved)

        saved_grads = state.get("grad_accumulators", {})
        for name, value in self._parameter_grad_accumulators.items():
            saved = saved_grads.get(name)
            if saved is not None:
                value.copy_(saved)
        self._grad_accumulators_need_overwrite = bool(
            state.get("grad_accumulators_need_overwrite", not bool(saved_grads))
        )

    def shared_grad_scratch_diagnostics(self) -> Dict[str, Any]:
        details: Dict[str, Any] = {
            "enabled": bool(_SHARED_GRAD_SCRATCH_ENABLED),
            "slots": {},
        }
        for slot in ("fc1_grad", "fc2_grad"):
            buffers = self._quant_buffers.get(slot)
            if buffers is None:
                continue
            details["slots"][slot] = {
                "row_data_ptr": int(buffers.row_data.data_ptr()),
                "row_scale_ptr": int(buffers.row_scale.data_ptr()),
                "column_data_ptr": int(buffers.column_data.data_ptr()),
                "column_scale_ptr": int(buffers.column_scale.data_ptr()),
                "row_amax_ptr": int(buffers.row_amax.data_ptr()),
                "column_amax_ptr": int(buffers.column_amax.data_ptr()),
            }
        return details

    def cache_diagnostics(self) -> Dict[str, Any]:
        return {
            "builds": int(self.weight_cache_builds),
            "valid": self._cached_versions is not None,
            "w1_type": type(self._cached_w1).__name__ if self._cached_w1 is not None else None,
            "w2_type": type(self._cached_w2).__name__ if self._cached_w2 is not None else None,
            "quant_workspaces": sorted(self._quant_buffers),
            "device_sr_counters": sorted(self._sr_offset_tensors),
            "manual_grad_accumulation": self.manual_grad_accumulation,
            "checkpoint_recomputed_fc2_input": self.checkpoint_recomputed_fc2_input,
            "shared_recompute_fc2_enabled": bool(_SHARED_RECOMPUTE_FC2_ENABLED),
            "grad_accumulators": sorted(self._parameter_grad_accumulators),
            "shared_grad_scratch": self.shared_grad_scratch_diagnostics(),
            "policy": self.policy.__dict__.copy(),
        }

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        self = _loop_resolve_fp4_owner(self)
        grad_enabled = torch.is_grad_enabled()
        out = _SM120TrunkMLPFunction.apply(
            inp,
            self.norm_weight,
            self.fc1_weight,
            self.fc2_weight,
            self,
        )
        # Evaluation/no-grad has no backward at which to commit the scale.
        if not grad_enabled:
            self._commit_delayed_activation("fc2_input")
        return out


# =============================================================================
# Inlined module: sm120_kda_qkv_fp4
# =============================================================================

"""RTX 5090 / SM120 training-only NVFP4 KDA qkv projection.

The operator is intentionally restricted to the production 1280 -> 7680,
bias-free KDA projection.  It reuses the verified R10 quantization policy and
low-level GEMM path, but owns separate packed scratch for checkpoint-recomputed
inputs and output gradients.
"""


from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn



_QKV_EXPECTED_IN_FEATURES = 1280
_QKV_EXPECTED_OUT_FEATURES = 7680

# A checkpointed KDA block recomputes qkv_proj immediately before its backward.
# The 24 layers therefore need private delayed-amax histories/descriptors but
# can reuse one set of large packed input buffers. Output-gradient scratch is
# also consumed completely before the next qkv backward begins.
_SHARED_RECOMPUTE_INPUT: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}
_SHARED_OUTPUT_GRAD: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}


def _allocate_shared(
    table: Dict[Tuple[int, int, int], SM120NVFP4Buffers],
    tensor: torch.Tensor,
) -> SM120NVFP4Buffers:
    key = (
        int(tensor.device.index or 0),
        int(tensor.shape[0]),
        int(tensor.shape[1]),
    )
    shared = table.get(key)
    if shared is None:
        shared = allocate_sm120_nvfp4_buffers(tensor)
        table[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(tensor, shared_storage=shared)


class _SM120KDAQKVFP4Function(torch.autograd.Function):
    """Three real NVFP4 GEMMs: Fprop, Dgrad, and Wgrad."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        weight: torch.Tensor,
        owner: "SM120KDAQKVFP4Linear",
    ) -> torch.Tensor:
        if inp.device.type != "cuda" or inp.dtype != torch.bfloat16:
            raise RuntimeError("SM120 FP4 qkv_proj requires CUDA BF16 activations")
        if int(inp.shape[-1]) != owner.in_features:
            raise RuntimeError(
                f"SM120 FP4 qkv_proj expected K={owner.in_features}, got {inp.shape[-1]}"
            )
        input_shape = tuple(inp.shape)
        x = inp.reshape(-1, owner.in_features).contiguous()
        if int(x.shape[0]) != 16384:
            raise RuntimeError(
                "SM120 FP4 qkv_proj is restricted to the production 16K token rows"
            )

        q_weight = owner._get_quantized_weight(weight)
        q_input = owner._quantize_activation(
            "input",
            x,
            quantizer=owner._q_input,
            stochastic_rounding=False,
            seed=owner._sr_seed + 3,
            defer_delayed_commit=True,
        )
        if not _is_nvfp4(q_input):
            raise RuntimeError("qkv_proj input quantization did not produce NVFP4")
        out = _gemm(q_weight, q_input, out_dtype=torch.bfloat16)

        ctx.owner = owner
        ctx.input_shape = input_shape
        ctx.q_weight = q_weight
        ctx.q_input = None if owner.checkpoint_recomputed_input else q_input
        # Unpacking this tensor is the ordering point that triggers the
        # non-reentrant KDA block checkpoint recompute.
        ctx.save_for_backward(x)
        return out.reshape(*input_shape[:-1], owner.out_features)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], None]:
        owner: SM120KDAQKVFP4Linear = ctx.owner
        _loop_record_fp4_backward(owner)
        (x,) = ctx.saved_tensors
        if owner.checkpoint_recomputed_input:
            buffers = owner._quant_buffers.get("input")
            if buffers is None:
                raise RuntimeError("KDA checkpoint recompute did not rebuild qkv input")
            q_input = buffers.storage
        else:
            q_input = ctx.q_input
            if q_input is None:
                raise RuntimeError("Non-checkpointed qkv_proj lost its private input")

        dy = grad_output.reshape(-1, owner.out_features).contiguous().to(torch.bfloat16)
        q_dy = owner._quantize_activation(
            "output_grad",
            dy,
            quantizer=owner._q_output_grad,
            stochastic_rounding=owner.policy.gradient_stochastic_rounding,
            seed=owner._sr_seed + 11,
            defer_delayed_commit=True,
        )
        if not _is_nvfp4(q_dy):
            raise RuntimeError("qkv_proj output-gradient quantization did not produce NVFP4")

        main_stream = torch.cuda.current_stream(dy.device)
        _pw = bool(owner.policy.parallel_wgrad) and not torch.cuda.is_current_stream_capturing()
        wgrad_stream = None
        direct_wgrad_accum = bool(
            owner.manual_grad_accumulation and _R22_FP4_WGRAD_GEMM_ACCUM
        )
        wgrad_overwrite = bool(_loop_parameter_bank(owner)._weight_grad_accumulator_need_overwrite)
        wgrad_out = owner._get_weight_grad_accumulator() if direct_wgrad_accum else None
        wgrad_dtype = owner.weight.dtype if direct_wgrad_accum else torch.float32
        side_accum_w = bool(_pw and owner.manual_grad_accumulation and not direct_wgrad_accum)
        if _pw:
            wgrad_stream = _wgrad_stream(int(dy.device.index or 0))
            wgrad_stream.wait_stream(main_stream)
            with torch.cuda.stream(wgrad_stream):
                d_weight = _gemm(
                    q_input,
                    q_dy,
                    layout="NT",
                    out_dtype=wgrad_dtype,
                    grad=True,
                    auxiliary_workspace=True,
                    out=wgrad_out,
                    accumulate=direct_wgrad_accum and not wgrad_overwrite,
                )
                if side_accum_w:
                    owner._accumulate_weight_grad(d_weight)

        d_input = _gemm(
            ctx.q_weight,
            q_dy,
            layout="NN",
            out_dtype=torch.bfloat16,
            grad=True,
        )
        if not _pw:
            d_weight = _gemm(
                q_input,
                q_dy,
                layout="NT",
                out_dtype=wgrad_dtype,
                grad=True,
                out=wgrad_out,
                accumulate=direct_wgrad_accum and not wgrad_overwrite,
            )
        else:
            assert wgrad_stream is not None
            main_stream.wait_stream(wgrad_stream)
            d_weight.record_stream(main_stream)

        # Both streams have consumed packed data and scale metadata.
        owner._commit_delayed_activation("input")
        owner._commit_delayed_activation("output_grad")

        if owner.manual_grad_accumulation:
            if direct_wgrad_accum:
                _loop_parameter_bank(owner)._weight_grad_accumulator_need_overwrite = False
            elif not side_accum_w:
                owner._accumulate_weight_grad(d_weight)
            d_weight_result: Optional[torch.Tensor] = None
        else:
            d_weight_result = d_weight.to(dtype=weight_dtype(owner.weight))
        return d_input.reshape(ctx.input_shape), d_weight_result, None


def weight_dtype(weight: torch.Tensor) -> torch.dtype:
    """Small named helper to keep the autograd boundary explicit."""

    return weight.dtype


class SM120KDAQKVFP4Linear(nn.Module):
    """Exact production KDA qkv projection with cached NVFP4 weights."""

    _instance_counter = 0

    def __init__(
        self,
        in_features: int = _QKV_EXPECTED_IN_FEATURES,
        out_features: int = _QKV_EXPECTED_OUT_FEATURES,
        *,
        bias: bool = False,
        device: str | torch.device = "cuda",
        params_dtype: torch.dtype = torch.bfloat16,
        policy: Optional[SM120FP4Policy] = None,
        manual_grad_accumulation: bool = False,
        checkpoint_recomputed_input: bool = False,
    ) -> None:
        super().__init__()
        if (int(in_features), int(out_features)) != (
            _QKV_EXPECTED_IN_FEATURES,
            _QKV_EXPECTED_OUT_FEATURES,
        ):
            raise RuntimeError(
                "SM120 FP4 qkv_proj is restricted to 1280 -> 7680"
            )
        if bias:
            raise RuntimeError("Production KDA qkv_proj is bias-free")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("SM120 FP4 qkv_proj requires RTX 5090 / SM120")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bias = None
        self.policy = policy or SM120FP4Policy()
        self.manual_grad_accumulation = bool(manual_grad_accumulation)
        self.checkpoint_recomputed_input = bool(checkpoint_recomputed_input)

        instance_index = SM120KDAQKVFP4Linear._instance_counter
        SM120KDAQKVFP4Linear._instance_counter += 1
        self._sr_seed = int(20260809 + 17_000_003 + instance_index * 1_000_003)

        self.weight = nn.Parameter(
            torch.empty(
                self.out_features,
                self.in_features,
                device=device,
                dtype=params_dtype,
            )
        )
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        self._q_weight = _weight_quantizer(self.policy)
        self._q_input = _activation_quantizer(self.policy)
        self._q_output_grad = _gradient_quantizer(self.policy)
        self._cached_weight: Any = None
        self._cached_version: Optional[Tuple[int, int]] = None
        self._quant_buffers: Dict[str, SM120NVFP4Buffers] = {}
        self._quant_shapes: Dict[str, Tuple[int, int, torch.device]] = {}
        self._delayed_initialized: Dict[str, bool] = {}
        self._sr_offset_tensors: Dict[str, torch.Tensor] = {}
        self._weight_grad_accumulator: Optional[torch.Tensor] = None
        self._weight_grad_accumulator_need_overwrite = True
        self.weight_cache_builds = 0
        self._r22_cache_ready_event: Optional[torch.cuda.Event] = None

    @torch.no_grad()
    def copy_from(self, module: nn.Module) -> None:
        source_bias = getattr(module, "bias", None)
        if source_bias is not None and int(source_bias.numel()) != 0:
            raise RuntimeError("Cannot copy a biased module into KDA qkv_proj")
        if tuple(module.weight.shape) != (self.out_features, self.in_features):
            raise RuntimeError(f"Unexpected qkv weight shape: {tuple(module.weight.shape)}")
        self.weight.copy_(module.weight)
        self.weight.requires_grad_(module.weight.requires_grad)
        self.train(module.training)
        self.invalidate_weight_cache()

    @torch.no_grad()
    def _get_quantized_weight(self, weight: torch.Tensor) -> Any:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_quantized_weight(weight)
        version = (int(weight.data_ptr()), int(weight._version))
        if self._cached_version != version:
            if self._cached_weight is None:
                self._cached_weight = self._q_weight(weight)
            else:
                staged = self._q_weight(weight)
                self._cached_weight.copy_from_storage(staged)
            if not _is_nvfp4(self._cached_weight):
                raise RuntimeError("qkv_proj weight quantization did not produce NVFP4")
            self._cached_version = version
            self.weight_cache_builds += 1
        ready = self._r22_cache_ready_event
        if ready is not None:
            torch.cuda.current_stream(weight.device).wait_event(ready)
            self._r22_cache_ready_event = None
        return self._cached_weight

    @torch.no_grad()
    def prefetch_weight_cache(self, stream: torch.cuda.Stream) -> None:
        if not _R22_FP4_WEIGHT_PREFETCH:
            return
        with torch.cuda.stream(stream):
            self._get_quantized_weight(self.weight)
            event = torch.cuda.Event()
            event.record(stream)
        self._r22_cache_ready_event = event

    def invalidate_weight_cache(self) -> None:
        self._cached_version = None
        self._r22_cache_ready_event = None

    def _sr_offset_tensor(self, slot: str, device: torch.device) -> torch.Tensor:
        value = self._sr_offset_tensors.get(slot)
        if value is None or value.device != device:
            value = torch.zeros((1,), device=device, dtype=torch.int64)
            self._sr_offset_tensors[slot] = value
        return value

    def _quantize_activation(
        self,
        slot: str,
        tensor: torch.Tensor,
        **kwargs: Any,
    ) -> Any:
        shape_key = (int(tensor.shape[0]), int(tensor.shape[1]), tensor.device)
        if self._quant_shapes.get(slot) != shape_key:
            if slot == "input" and self.checkpoint_recomputed_input:
                buffers = _allocate_shared(_SHARED_RECOMPUTE_INPUT, tensor)
            elif slot == "output_grad":
                buffers = _allocate_shared(_SHARED_OUTPUT_GRAD, tensor)
            else:
                buffers = allocate_sm120_nvfp4_buffers(tensor)
            self._quant_buffers[slot] = buffers
            self._quant_shapes[slot] = shape_key
            self._delayed_initialized[slot] = False
            _longtrain_restore_fp4_slot_if_pending(self, slot)

        defer_delayed_commit = bool(kwargs.pop("defer_delayed_commit", False))
        stochastic_rounding = bool(kwargs.get("stochastic_rounding", False))
        rng_offset_tensor = None
        if stochastic_rounding:
            rng_offset_tensor = self._sr_offset_tensor(slot, tensor.device)
        result = quantize_sm120_nvfp4(
            tensor,
            buffers=self._quant_buffers[slot],
            delayed=self.policy.delayed_activation_scaling,
            initialize_delayed=not self._delayed_initialized.get(slot, False),
            rng_offset_tensor=rng_offset_tensor,
            **kwargs,
        )
        if rng_offset_tensor is not None:
            rng_offset_tensor.add_(int(tensor.numel()))
        if self.policy.delayed_activation_scaling:
            self._delayed_initialized[slot] = True
            if not defer_delayed_commit:
                self._commit_delayed_activation(slot)
        return result

    def _commit_delayed_activation(self, slot: str) -> None:
        if not self.policy.delayed_activation_scaling:
            return
        if not self._delayed_initialized.get(slot, False):
            raise RuntimeError(f"Delayed qkv activation slot was not initialized: {slot}")
        swap_sm120_nvfp4_delayed_amax(self._quant_buffers[slot])

    def _get_weight_grad_accumulator(self) -> torch.Tensor:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_weight_grad_accumulator()
        if self._weight_grad_accumulator is None:
            self._weight_grad_accumulator = torch.empty_like(self.weight)
        return self._weight_grad_accumulator

    def _accumulate_weight_grad(self, d_weight: torch.Tensor) -> None:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._accumulate_weight_grad(d_weight)
        if self._weight_grad_accumulator is None:
            self._weight_grad_accumulator = torch.empty_like(self.weight)
        if self._weight_grad_accumulator_need_overwrite:
            self._weight_grad_accumulator.copy_(d_weight)
            self._weight_grad_accumulator_need_overwrite = False
        else:
            self._weight_grad_accumulator.add_(d_weight)

    def materialize_accumulated_weight_grad(self) -> None:
        if not self.manual_grad_accumulation:
            return
        if self._weight_grad_accumulator is None:
            raise RuntimeError("qkv_proj accumulated weight gradient is missing")
        if self._weight_grad_accumulator_need_overwrite:
            raise RuntimeError("qkv_proj accumulated weight gradient is stale")
        self.weight.grad = self._weight_grad_accumulator

    @torch.no_grad()
    def reset_accumulated_weight_grad(self) -> None:
        self._weight_grad_accumulator_need_overwrite = True

    def cache_diagnostics(self) -> Dict[str, Any]:
        return {
            "builds": int(self.weight_cache_builds),
            "valid": self._cached_version is not None,
            "weight_type": type(self._cached_weight).__name__
            if self._cached_weight is not None
            else None,
            "quant_workspaces": sorted(self._quant_buffers),
            "manual_grad_accumulation": self.manual_grad_accumulation,
            "checkpoint_recomputed_input": self.checkpoint_recomputed_input,
            "parallel_wgrad": self.policy.parallel_wgrad,
        }

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        self = _loop_resolve_fp4_owner(self)
        grad_enabled = torch.is_grad_enabled()
        out = _SM120KDAQKVFP4Function.apply(inp, self.weight, self)
        if not grad_enabled:
            self._commit_delayed_activation("input")
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            "bias=False, fp4=nvfp4, sm=120"
        )


# =============================================================================
# Inlined module: sm120_kda_o_fp4
# =============================================================================

"""RTX 5090 / SM120 training-only NVFP4 KDA output projection.

This operator is deliberately isolated from the already-qualified QKV class.
It accepts only the production bias-free ``2560 -> 1280`` KDA ``o_proj`` and
owns separate packed scratch for checkpoint-recomputed inputs and output
gradients.  In particular, its ``[16384, 1280]`` output-gradient scratch must
never alias the same-shaped QKV recomputed-input scratch.
"""


import os
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn



_O_EXPECTED_IN_FEATURES = 2560
_O_EXPECTED_OUT_FEATURES = 1280

# These tables intentionally do not reuse either shared table from
# sm120_kda_qkv_fp4.  O backward executes before QKV backward, so sharing the
# equal-shaped O output-gradient and QKV input buffers would corrupt QKV Wgrad.
_SHARED_RECOMPUTE_INPUT_O: Dict[
    Tuple[int, int, int], SM120NVFP4Buffers
] = {}
_SHARED_OUTPUT_GRAD_O: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}
# R28 forward-only rowwise scratch for KDA O.  Each layer owns its columnwise
# payload until Wgrad; the rowwise payload is consumed immediately by fprop and
# can therefore be overwritten by the next layer on the same stream.
_SHARED_FPROP_ROWWISE_INPUT_O: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}
_R26_RECOMPUTE_KDA_O_INPUT = os.environ.get("R26_RECOMPUTE_KDA_O_INPUT", "0") == "1"
_R28_KDA_O_WGRAD_ONLY = os.environ.get("R28_KDA_O_WGRAD_ONLY", "1") == "1"
if _R26_RECOMPUTE_KDA_O_INPUT and _R28_KDA_O_WGRAD_ONLY:
    raise RuntimeError("R28 KDA O cannot enable replay-input and Wgrad-only retention together")


def _allocate_shared_o(
    table: Dict[Tuple[int, int, int], SM120NVFP4Buffers],
    tensor: torch.Tensor,
) -> SM120NVFP4Buffers:
    key = (
        int(tensor.device.index or 0),
        int(tensor.shape[0]),
        int(tensor.shape[1]),
    )
    shared = table.get(key)
    if shared is None:
        shared = allocate_sm120_nvfp4_buffers(tensor)
        table[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(tensor, shared_storage=shared)


def _allocate_o_wgrad_retained(tensor: torch.Tensor) -> SM120NVFP4Buffers:
    """Share only O-input rowwise storage; retain columnwise data per layer."""
    key = (
        int(tensor.device.index or 0),
        int(tensor.shape[0]),
        int(tensor.shape[1]),
    )
    shared = _SHARED_FPROP_ROWWISE_INPUT_O.get(key)
    if shared is None:
        # First layer becomes both the rowwise scratch owner and one ordinary
        # private columnwise owner.  Later layers alias only its rowwise pair.
        shared = allocate_sm120_nvfp4_buffers(tensor)
        _SHARED_FPROP_ROWWISE_INPUT_O[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(
        tensor, shared_rowwise_storage=shared
    )


class _SM120KDAOFP4Function(torch.autograd.Function):
    """Three real NVFP4 GEMMs: Fprop, Dgrad, and Wgrad."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        weight: torch.Tensor,
        owner: "SM120KDAOFP4Linear",
    ) -> torch.Tensor:
        if inp.device.type != "cuda" or inp.dtype != torch.bfloat16:
            raise RuntimeError("SM120 FP4 KDA o_proj requires CUDA BF16 activations")
        if int(inp.shape[-1]) != owner.in_features:
            raise RuntimeError(
                f"SM120 FP4 KDA o_proj expected K={owner.in_features}, "
                f"got {inp.shape[-1]}"
            )
        input_shape = tuple(inp.shape)
        x = inp.reshape(-1, owner.in_features).contiguous()
        if int(x.shape[0]) != 16384:
            raise RuntimeError(
                "SM120 FP4 KDA o_proj is restricted to the production 16K token rows"
            )

        q_weight = owner._get_quantized_weight(weight)
        q_input = owner._quantize_activation(
            "input",
            x,
            quantizer=owner._q_input,
            stochastic_rounding=False,
            seed=owner._sr_seed + 3,
            defer_delayed_commit=True,
        )
        if not _is_nvfp4(q_input):
            raise RuntimeError("KDA o_proj input quantization did not produce NVFP4")
        out = _gemm(q_weight, q_input, out_dtype=torch.bfloat16)

        ctx.owner = owner
        ctx.input_shape = input_shape
        ctx.q_weight = q_weight
        if owner.checkpoint_recomputed_input:
            ctx.q_input = None
        elif _R28_KDA_O_WGRAD_ONLY:
            # Fprop has already consumed the rowwise payload on the current stream.
            # O Wgrad needs only the columnwise NVFP4 orientation; keep that private
            # per layer and do not retain the shared rowwise fprop scratch in ctx.
            ctx.q_input = _nvfp4_columnwise_only_alias(q_input)
        else:
            ctx.q_input = q_input
        if owner.checkpoint_recomputed_input:
            # Unpacking x is the ordering point that triggers ordinary R12
            # non-reentrant replay before this backward consumes it.
            ctx.save_for_backward(x)
        else:
            # R17 owns the original packed O input.  Saving the BF16 ordering
            # tensor would force checkpoint replay through O fprop and destroy
            # the qualified O=1 early-stop contract.
            ctx.save_for_backward()
        return out.reshape(*input_shape[:-1], owner.out_features)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], None]:
        owner: SM120KDAOFP4Linear = ctx.owner
        _loop_record_fp4_backward(owner)
        if owner.checkpoint_recomputed_input:
            (x,) = ctx.saved_tensors
            buffers = owner._quant_buffers.get("input")
            if buffers is None:
                raise RuntimeError("KDA checkpoint recompute did not rebuild o_proj input")
            q_input = buffers.storage
        else:
            q_input = ctx.q_input
            if q_input is None:
                raise RuntimeError("Non-checkpointed KDA o_proj lost its private input")

        dy = grad_output.reshape(-1, owner.out_features).contiguous().to(torch.bfloat16)
        q_dy = owner._quantize_activation(
            "output_grad",
            dy,
            quantizer=owner._q_output_grad,
            stochastic_rounding=owner.policy.gradient_stochastic_rounding,
            seed=owner._sr_seed + 11,
            defer_delayed_commit=True,
        )
        if not _is_nvfp4(q_dy):
            raise RuntimeError(
                "KDA o_proj output-gradient quantization did not produce NVFP4"
            )

        main_stream = torch.cuda.current_stream(dy.device)
        _pw = bool(owner.policy.parallel_wgrad) and not torch.cuda.is_current_stream_capturing()
        wgrad_stream = None
        direct_wgrad_accum = bool(
            owner.manual_grad_accumulation and _R22_FP4_WGRAD_GEMM_ACCUM
        )
        wgrad_overwrite = bool(_loop_parameter_bank(owner)._weight_grad_accumulator_need_overwrite)
        wgrad_out = owner._get_weight_grad_accumulator() if direct_wgrad_accum else None
        wgrad_dtype = owner.weight.dtype if direct_wgrad_accum else torch.float32
        side_accum_w = bool(_pw and owner.manual_grad_accumulation and not direct_wgrad_accum)
        if _pw:
            wgrad_stream = _wgrad_stream(int(dy.device.index or 0))
            wgrad_stream.wait_stream(main_stream)
            with torch.cuda.stream(wgrad_stream):
                d_weight = _gemm(
                    q_input,
                    q_dy,
                    layout="NT",
                    out_dtype=wgrad_dtype,
                    grad=True,
                    auxiliary_workspace=True,
                    out=wgrad_out,
                    accumulate=direct_wgrad_accum and not wgrad_overwrite,
                )
                if side_accum_w:
                    owner._accumulate_weight_grad(d_weight)

        d_input = _gemm(
            ctx.q_weight,
            q_dy,
            layout="NN",
            out_dtype=torch.bfloat16,
            grad=True,
        )
        if not _pw:
            d_weight = _gemm(
                q_input,
                q_dy,
                layout="NT",
                out_dtype=wgrad_dtype,
                grad=True,
                out=wgrad_out,
                accumulate=direct_wgrad_accum and not wgrad_overwrite,
            )
        else:
            assert wgrad_stream is not None
            main_stream.wait_stream(wgrad_stream)
            # d_weight was allocated on the private Wgrad stream but is
            # consumed below on the main stream.  Keep its caching-allocator
            # storage alive until that main-stream add/cast has completed.
            d_weight.record_stream(main_stream)

        # Both streams have consumed packed data and scale metadata.
        owner._commit_delayed_activation("input")
        owner._commit_delayed_activation("output_grad")

        if owner.manual_grad_accumulation:
            if direct_wgrad_accum:
                _loop_parameter_bank(owner)._weight_grad_accumulator_need_overwrite = False
            elif not side_accum_w:
                owner._accumulate_weight_grad(d_weight)
            d_weight_result: Optional[torch.Tensor] = None
        else:
            d_weight_result = d_weight.to(dtype=_weight_dtype(owner.weight))
        return d_input.reshape(ctx.input_shape), d_weight_result, None


def _weight_dtype(weight: torch.Tensor) -> torch.dtype:
    """Keep the autograd boundary explicit without coupling to the QKV file."""

    return weight.dtype


class SM120KDAOFP4Linear(nn.Module):
    """Exact production KDA output projection with cached NVFP4 weights."""

    _instance_counter = 0

    def __init__(
        self,
        in_features: int = _O_EXPECTED_IN_FEATURES,
        out_features: int = _O_EXPECTED_OUT_FEATURES,
        *,
        bias: bool = False,
        device: str | torch.device = "cuda",
        params_dtype: torch.dtype = torch.bfloat16,
        policy: Optional[SM120FP4Policy] = None,
        manual_grad_accumulation: bool = False,
        checkpoint_recomputed_input: bool = False,
    ) -> None:
        super().__init__()
        if (int(in_features), int(out_features)) != (
            _O_EXPECTED_IN_FEATURES,
            _O_EXPECTED_OUT_FEATURES,
        ):
            raise RuntimeError("SM120 FP4 KDA o_proj is restricted to 2560 -> 1280")
        if bias:
            raise RuntimeError("Production KDA o_proj is bias-free")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("SM120 FP4 KDA o_proj requires RTX 5090 / SM120")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bias = None
        self.policy = policy or SM120FP4Policy()
        self.manual_grad_accumulation = bool(manual_grad_accumulation)
        self.checkpoint_recomputed_input = bool(checkpoint_recomputed_input)
        # R28 may retain only the columnwise Wgrad payload while sharing rowwise
        # fprop storage across all 24 KDA layers.

        instance_index = SM120KDAOFP4Linear._instance_counter
        SM120KDAOFP4Linear._instance_counter += 1
        self._sr_seed = int(20260810 + 19_000_033 + instance_index * 1_000_003)

        self.weight = nn.Parameter(
            torch.empty(
                self.out_features,
                self.in_features,
                device=device,
                dtype=params_dtype,
            )
        )
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        self._q_weight = _weight_quantizer(self.policy)
        self._q_input = _activation_quantizer(self.policy)
        self._q_output_grad = _gradient_quantizer(self.policy)
        self._cached_weight: Any = None
        self._cached_version: Optional[Tuple[int, int]] = None
        self._quant_buffers: Dict[str, SM120NVFP4Buffers] = {}
        self._quant_shapes: Dict[str, Tuple[int, int, torch.device]] = {}
        self._delayed_initialized: Dict[str, bool] = {}
        self._sr_offset_tensors: Dict[str, torch.Tensor] = {}
        self._weight_grad_accumulator: Optional[torch.Tensor] = None
        self._weight_grad_accumulator_need_overwrite = True
        self.weight_cache_builds = 0
        self._r22_cache_ready_event: Optional[torch.cuda.Event] = None

    @torch.no_grad()
    def copy_from(self, module: nn.Module) -> None:
        source_bias = getattr(module, "bias", None)
        if source_bias is not None and int(source_bias.numel()) != 0:
            raise RuntimeError("Cannot copy a biased module into KDA o_proj")
        if tuple(module.weight.shape) != (self.out_features, self.in_features):
            raise RuntimeError(
                f"Unexpected KDA o_proj weight shape: {tuple(module.weight.shape)}"
            )
        self.weight.copy_(module.weight)
        self.weight.requires_grad_(module.weight.requires_grad)
        self.train(module.training)
        self.invalidate_weight_cache()

    @torch.no_grad()
    def _get_quantized_weight(self, weight: torch.Tensor) -> Any:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_quantized_weight(weight)
        version = (int(weight.data_ptr()), int(weight._version))
        if self._cached_version != version:
            if self._cached_weight is None:
                self._cached_weight = self._q_weight(weight)
            else:
                staged = self._q_weight(weight)
                self._cached_weight.copy_from_storage(staged)
            if not _is_nvfp4(self._cached_weight):
                raise RuntimeError("KDA o_proj weight quantization did not produce NVFP4")
            self._cached_version = version
            self.weight_cache_builds += 1
        ready = self._r22_cache_ready_event
        if ready is not None:
            torch.cuda.current_stream(weight.device).wait_event(ready)
            self._r22_cache_ready_event = None
        return self._cached_weight

    @torch.no_grad()
    def prefetch_weight_cache(self, stream: torch.cuda.Stream) -> None:
        if not _R22_FP4_WEIGHT_PREFETCH:
            return
        with torch.cuda.stream(stream):
            self._get_quantized_weight(self.weight)
            event = torch.cuda.Event()
            event.record(stream)
        self._r22_cache_ready_event = event

    def invalidate_weight_cache(self) -> None:
        self._cached_version = None
        self._r22_cache_ready_event = None

    def _sr_offset_tensor(self, slot: str, device: torch.device) -> torch.Tensor:
        value = self._sr_offset_tensors.get(slot)
        if value is None or value.device != device:
            value = torch.zeros((1,), device=device, dtype=torch.int64)
            self._sr_offset_tensors[slot] = value
        return value

    def _quantize_activation(
        self,
        slot: str,
        tensor: torch.Tensor,
        **kwargs: Any,
    ) -> Any:
        shape_key = (int(tensor.shape[0]), int(tensor.shape[1]), tensor.device)
        if self._quant_shapes.get(slot) != shape_key:
            if slot == "input" and self.checkpoint_recomputed_input:
                buffers = _allocate_shared_o(_SHARED_RECOMPUTE_INPUT_O, tensor)
            elif slot == "input" and _R28_KDA_O_WGRAD_ONLY:
                buffers = _allocate_o_wgrad_retained(tensor)
            elif slot == "output_grad":
                buffers = _allocate_shared_o(_SHARED_OUTPUT_GRAD_O, tensor)
            else:
                buffers = allocate_sm120_nvfp4_buffers(tensor)
            self._quant_buffers[slot] = buffers
            self._quant_shapes[slot] = shape_key
            self._delayed_initialized[slot] = False
            _longtrain_restore_fp4_slot_if_pending(self, slot)

        defer_delayed_commit = bool(kwargs.pop("defer_delayed_commit", False))
        stochastic_rounding = bool(kwargs.get("stochastic_rounding", False))
        rng_offset_tensor = None
        if stochastic_rounding:
            rng_offset_tensor = self._sr_offset_tensor(slot, tensor.device)
        result = quantize_sm120_nvfp4(
            tensor,
            buffers=self._quant_buffers[slot],
            delayed=self.policy.delayed_activation_scaling,
            initialize_delayed=not self._delayed_initialized.get(slot, False),
            rng_offset_tensor=rng_offset_tensor,
            **kwargs,
        )
        if rng_offset_tensor is not None:
            rng_offset_tensor.add_(int(tensor.numel()))
        if self.policy.delayed_activation_scaling:
            self._delayed_initialized[slot] = True
            if not defer_delayed_commit:
                self._commit_delayed_activation(slot)
        return result

    def _commit_delayed_activation(self, slot: str) -> None:
        if not self.policy.delayed_activation_scaling:
            return
        if not self._delayed_initialized.get(slot, False):
            raise RuntimeError(f"Delayed KDA o_proj slot was not initialized: {slot}")
        swap_sm120_nvfp4_delayed_amax(self._quant_buffers[slot])

    def _get_weight_grad_accumulator(self) -> torch.Tensor:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_weight_grad_accumulator()
        if self._weight_grad_accumulator is None:
            self._weight_grad_accumulator = torch.empty_like(self.weight)
        return self._weight_grad_accumulator

    def _accumulate_weight_grad(self, d_weight: torch.Tensor) -> None:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._accumulate_weight_grad(d_weight)
        if self._weight_grad_accumulator is None:
            self._weight_grad_accumulator = torch.empty_like(self.weight)
        if self._weight_grad_accumulator_need_overwrite:
            self._weight_grad_accumulator.copy_(d_weight)
            self._weight_grad_accumulator_need_overwrite = False
        else:
            self._weight_grad_accumulator.add_(d_weight)

    def materialize_accumulated_weight_grad(self) -> None:
        if not self.manual_grad_accumulation:
            return
        if self._weight_grad_accumulator is None:
            raise RuntimeError("KDA o_proj accumulated weight gradient is missing")
        if self._weight_grad_accumulator_need_overwrite:
            raise RuntimeError("KDA o_proj accumulated weight gradient is stale")
        self.weight.grad = self._weight_grad_accumulator

    @torch.no_grad()
    def reset_accumulated_weight_grad(self) -> None:
        self._weight_grad_accumulator_need_overwrite = True

    def cache_diagnostics(self) -> Dict[str, Any]:
        return {
            "builds": int(self.weight_cache_builds),
            "valid": self._cached_version is not None,
            "weight_type": type(self._cached_weight).__name__
            if self._cached_weight is not None
            else None,
            "quant_workspaces": sorted(self._quant_buffers),
            "manual_grad_accumulation": self.manual_grad_accumulation,
            "checkpoint_recomputed_input": self.checkpoint_recomputed_input,
            "parallel_wgrad": self.policy.parallel_wgrad,
        }

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        self = _loop_resolve_fp4_owner(self)
        grad_enabled = torch.is_grad_enabled()
        out = _SM120KDAOFP4Function.apply(inp, self.weight, self)
        if not grad_enabled:
            self._commit_delayed_activation("input")
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            "bias=False, fp4=nvfp4, sm=120"
        )


# =============================================================================
# Inlined module: sm120_release_adapter
# =============================================================================

"""Fail-closed adapter from the frozen FP8 model to the SM120 trunk FP4 MLP.

Only the 32 production trunk blocks are eligible.  The formal release imports
neither this module nor the research operator; the runtime overlay opts in by
replacing one constructor expression in memory.
"""


from typing import Any

import os
import torch
from torch import nn



_EXPECTED_TRUNK_LAYERS = 32
_EXPECTED_KDA_QKV_LAYERS = 24
_EXPECTED_KDA_O_LAYERS = 24
_EXPECTED_HIDDEN = 1280
_EXPECTED_KDA_O_IN = 2560
_EXPECTED_INTERMEDIATE = 5120
_EXPECTED_QKV_OUT = 7680
_R20_MLA_MLP_CHECKPOINT_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
_R28_MLA_MLP_OUTER_CHECKPOINT = os.environ.get("R28_MLA_MLP_OUTER_CHECKPOINT", "0") == "1"
_WORKSPACE_TOPOLOGY_VERIFIED = False
_R20_MLP_AUDIT_STEP = 0
_R22_MLP_SR_DEVICE_AUDIT_STEP = 0


class SM120ReleaseTrunkFP4MLP(SM120TrunkFP4MLP):
    """State-compatible replacement for the formal TE LayerNormMLP."""

    is_fused_mlp = True

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        eps: float = 1e-5,
        bias: bool = False,
        checkpoint_recomputed_fc2_input: bool = False,
        recompute_fc1_for_backward: bool = False,
    ) -> None:
        if bias:
            raise RuntimeError("The formal trunk MLP is bias-free")
        super().__init__(
            hidden_size,
            intermediate_size,
            eps=eps,
            device="cpu",
            params_dtype=torch.float32,
            manual_grad_accumulation=(
                os.environ.get("SM120_FP4_MANUAL_GRAD_ACCUMULATION", "1") == "1"
            ),
            checkpoint_recomputed_fc2_input=checkpoint_recomputed_fc2_input,
            recompute_fc1_for_backward=recompute_fc1_for_backward,
            policy=SM120FP4Policy(
                with_rht=True,
                with_2d_weight_quantization=True,
                gradient_stochastic_rounding=True,
                row_scaled_activation=False,
                delayed_activation_scaling=True,
                parallel_wgrad=(
                    os.environ.get("SM120_FP4_PARALLEL_WGRAD", "1") == "1"
                ),
            ),
        )
        self._sm120_last_audited_weight_cache_builds = 0

    def norm_weight_parameter(self) -> nn.Parameter:
        return self.layer_norm_weight

    def fc1_weight_parameter(self) -> nn.Parameter:
        return self.fc1_weight

    def fc2_weight_parameter(self) -> nn.Parameter:
        return self.fc2_weight

    @torch.no_grad()
    def reset_fused_parameters(self, std: float) -> None:
        self.layer_norm_weight.fill_(1.0)
        torch.nn.init.normal_(self.fc1_weight, mean=0.0, std=float(std))
        torch.nn.init.normal_(self.fc2_weight, mean=0.0, std=float(std))
        self.invalidate_weight_cache()

    @torch.no_grad()
    def copy_from_reference(
        self,
        norm: nn.Module,
        fc1: nn.Module,
        fc2: nn.Module,
    ) -> None:
        self.layer_norm_weight.copy_(norm.weight)
        self.fc1_weight.copy_(fc1.weight)
        self.fc2_weight.copy_(fc2.weight)
        self.invalidate_weight_cache()


class SM120ReleaseKDAQKVFP4Linear(SM120KDAQKVFP4Linear):
    """State-compatible replacement for one trunk KDA qkv_proj."""

    def __init__(self, *, device: torch.device, params_dtype: torch.dtype) -> None:
        super().__init__(
            _EXPECTED_HIDDEN,
            _EXPECTED_QKV_OUT,
            bias=False,
            device=device,
            params_dtype=params_dtype,
            manual_grad_accumulation=(
                os.environ.get("SM120_FP4_MANUAL_GRAD_ACCUMULATION", "1") == "1"
            ),
            # QKV is replayed and continues to use the shared packed input.
            checkpoint_recomputed_input=True,
            policy=SM120FP4Policy(
                with_rht=True,
                with_2d_weight_quantization=True,
                gradient_stochastic_rounding=True,
                row_scaled_activation=False,
                delayed_activation_scaling=True,
                parallel_wgrad=(
                    os.environ.get("SM120_FP4_PARALLEL_WGRAD", "1") == "1"
                ),
            ),
        )
        self._sm120_last_audited_weight_cache_builds = 0
        self._sm120_workspace_verified = False


class SM120ReleaseKDAOFP4Linear(SM120KDAOFP4Linear):
    """State-compatible replacement for one trunk KDA o_proj."""

    def __init__(self, *, device: torch.device, params_dtype: torch.dtype) -> None:
        super().__init__(
            _EXPECTED_KDA_O_IN,
            _EXPECTED_HIDDEN,
            bias=False,
            device=device,
            params_dtype=params_dtype,
            manual_grad_accumulation=(
                os.environ.get("SM120_FP4_MANUAL_GRAD_ACCUMULATION", "1") == "1"
            ),
            # R28 keeps O outside checkpoint replay.  Its rowwise fprop payload
            # is shared globally and only the columnwise Wgrad payload persists.
            checkpoint_recomputed_input=_R26_RECOMPUTE_KDA_O_INPUT,
            policy=SM120FP4Policy(
                with_rht=True,
                with_2d_weight_quantization=True,
                gradient_stochastic_rounding=True,
                row_scaled_activation=False,
                delayed_activation_scaling=True,
                parallel_wgrad=(
                    os.environ.get("SM120_FP4_PARALLEL_WGRAD", "1") == "1"
                ),
            ),
        )
        self._sm120_last_audited_weight_cache_builds = 0
        self._sm120_workspace_verified = False


def _is_production_kda_layer(config: Any, layer_idx: int) -> bool:
    ratio = max(1, int(getattr(config, "kda_to_mla_ratio", 3)))
    layer_no = int(layer_idx) + 1
    n_layer = int(getattr(config, "n_layer", -1))
    if layer_no == n_layer:
        return False
    return (layer_no % (ratio + 1)) != 0


def _r20_mlp_is_checkpoint_recomputed(config: Any, layer_idx: int) -> bool:
    """Return whether the legacy eight-MLA outer MLP replay is active."""

    if int(getattr(config, "n_layer", -1)) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError("R28 MLA MLP topology requires exactly 32 trunk layers")
    layer_idx = int(layer_idx)
    expected_mla = not _is_production_kda_layer(config, layer_idx)
    selected = layer_idx in _R20_MLA_MLP_CHECKPOINT_LAYERS
    if selected != expected_mla:
        raise RuntimeError(
            f"R28 MLA MLP selection drifted at layer={layer_idx}: "
            f"selected={selected} expected_mla={expected_mla}"
        )
    return bool(selected and _R28_MLA_MLP_OUTER_CHECKPOINT)


def _validate_checkpoint_workspace_contract(config: Any) -> None:
    """Fail closed outside the two workspace topologies validated by this A/B."""

    observed = {
        "activation_checkpoint_mode": str(getattr(config, "activation_checkpoint_mode", "")).lower(),
        "kda_block_checkpoint": bool(getattr(config, "kda_block_checkpoint", False)),
        "kda_checkpoint_scope": str(getattr(config, "kda_checkpoint_scope", "")).lower(),
        "kda_block_checkpoint_stride": int(getattr(config, "kda_block_checkpoint_stride", -1)),
        "kda_block_checkpoint_offset": int(getattr(config, "kda_block_checkpoint_offset", -1)),
        "mla_block_checkpoint": bool(getattr(config, "mla_block_checkpoint", True)),
    }
    expected_common = {
        "activation_checkpoint_mode": "block",
        "kda_block_checkpoint": True,
        "kda_block_checkpoint_stride": 1,
        "kda_block_checkpoint_offset": 0,
        "mla_block_checkpoint": False,
    }
    observed_common = dict(observed)
    checkpoint_scope = observed_common.pop("kda_checkpoint_scope")
    if observed_common != expected_common or checkpoint_scope not in ("block", "attention"):
        raise RuntimeError(
            "SM120 FP4 A/B supports only full-block or attention-only KDA "
            f"checkpointing; observed={observed}, expected_common={expected_common}"
        )
    if os.environ.get("CHECKPOINT_USE_REENTRANT", "0") == "1":
        raise RuntimeError(
            "SM120 FP4 shared fc2-input workspace is validated only for "
            "non-reentrant checkpointing"
        )


def build_sm120_trunk_fp4_mlp(
    *,
    config: Any,
    layer_idx: int,
    fallback_cls: type[nn.Module],
) -> nn.Module:
    """Build one exact-shape trunk replacement and reject every other scope."""

    del fallback_cls  # Deliberately no fallback: an unsupported scope must fail.
    layer_idx = int(layer_idx)
    n_layer = int(getattr(config, "n_layer", -1))
    hidden = int(getattr(config, "n_embd", -1))
    if n_layer != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"SM120 FP4 requires exactly 32 trunk layers, got {n_layer}")
    if not 0 <= layer_idx < n_layer:
        raise RuntimeError(f"SM120 FP4 must not replace MTP/non-trunk layer {layer_idx}")
    if hidden != _EXPECTED_HIDDEN:
        raise RuntimeError(f"SM120 FP4 requires hidden=1280, got {hidden}")
    _validate_checkpoint_workspace_contract(config)
    checkpoint_recomputed = _r20_mlp_is_checkpoint_recomputed(config, layer_idx)
    # R28 uses one custom-backward topology for all 32 trunk MLPs.  When the
    # obsolete MLA outer checkpoint is disabled, every layer reconstructs FC1
    # internally and never replays the second FC2 GEMM.
    recompute_fc1_for_backward = not checkpoint_recomputed
    return SM120ReleaseTrunkFP4MLP(
        hidden,
        4 * hidden,
        eps=1e-5,
        bias=False,
        checkpoint_recomputed_fc2_input=checkpoint_recomputed,
        recompute_fc1_for_backward=recompute_fc1_for_backward,
    )


@torch.no_grad()
def install_sm120_kda_qkv_fp4(model: nn.Module, config: Any) -> int:
    """Replace exactly the 24 trunk KDA qkv_proj modules before FP8 conversion."""

    if os.environ.get("SM120_FP4_KDA_QKV", "0") != "1":
        raise RuntimeError("R11 requires SM120_FP4_KDA_QKV=1")
    if int(getattr(config, "n_layer", -1)) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError("R11 qkv overlay requires exactly 32 trunk layers")
    if int(getattr(config, "n_embd", -1)) != _EXPECTED_HIDDEN:
        raise RuntimeError("R11 qkv overlay requires hidden=1280")
    if int(getattr(config, "n_head", -1)) != 20:
        raise RuntimeError("R11 qkv overlay requires 20 KDA heads")
    if int(getattr(config, "kda_head_dim", -1)) != 128:
        raise RuntimeError("R11 qkv overlay requires KDA head_dim=128")
    _validate_checkpoint_workspace_contract(config)

    blocks = list(model.transformer.h)
    expected_indices = [
        index
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if _is_production_kda_layer(config, index)
    ]
    if len(expected_indices) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Expected 24 KDA indices, got {expected_indices}")

    installed = []
    for index, block in enumerate(blocks):
        attention_kind = getattr(block.attn, "attention_kind", "")
        should_replace = index in expected_indices
        if should_replace and attention_kind != "kda":
            raise RuntimeError(f"Layer {index} is expected KDA, got {attention_kind!r}")
        if not should_replace:
            if attention_kind == "kda":
                raise RuntimeError(f"Unexpected extra KDA layer at {index}")
            continue
        old = block.attn.qkv_proj
        if isinstance(old, SM120KDAQKVFP4Linear):
            raise RuntimeError(f"qkv_proj was already replaced at layer {index}")
        if tuple(old.weight.shape) != (_EXPECTED_QKV_OUT, _EXPECTED_HIDDEN):
            raise RuntimeError(
                f"Unexpected qkv_proj weight at layer {index}: {tuple(old.weight.shape)}"
            )
        old_bias = getattr(old, "bias", None)
        if old_bias is not None and int(old_bias.numel()) != 0:
            raise RuntimeError(f"KDA qkv_proj unexpectedly has bias at layer {index}")
        new = SM120ReleaseKDAQKVFP4Linear(
            device=old.weight.device,
            params_dtype=old.weight.dtype,
        )
        new.copy_from(old)
        block.attn.qkv_proj = new
        installed.append(f"transformer.h.{index}.attn.qkv_proj")

    if len(installed) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Installed {len(installed)} FP4 qkv_proj modules, expected 24")
    print(
        "SM120 KDA qkv FP4 installed before TE conversion | layers=24 | "
        "shape=1280->7680 | MTP/MLA=unchanged"
    )
    return len(installed)


def verify_sm120_kda_qkv_fp4_model(model: nn.Module, config: Any) -> int:
    """Reject any scope drift after the remaining linears are converted to FP8."""

    expected_names = [
        f"transformer.h.{index}.attn.qkv_proj"
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if _is_production_kda_layer(config, index)
    ]
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    actual_names = [name for name, _ in found]
    if actual_names != expected_names:
        raise RuntimeError(
            f"R11 qkv FP4 scope mismatch: expected={expected_names}, actual={actual_names}"
        )
    if len(found) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Expected 24 FP4 qkv_proj modules, got {len(found)}")
    for name, module in found:
        if (module.in_features, module.out_features) != (
            _EXPECTED_HIDDEN,
            _EXPECTED_QKV_OUT,
        ):
            raise RuntimeError(f"Unexpected FP4 qkv shape at {name}")
        if not module.checkpoint_recomputed_input:
            raise RuntimeError(f"qkv checkpoint-recompute contract is disabled at {name}")
        if not module.policy.parallel_wgrad:
            raise RuntimeError(f"parallel Wgrad is required at {name}")
        if module.policy.row_scaled_activation:
            raise RuntimeError(f"row-scaled activation must remain disabled at {name}")
        if not module.manual_grad_accumulation:
            raise RuntimeError(f"manual qkv gradient accumulation is required at {name}")
    for name, module in model.named_modules():
        if name.startswith("mtp_modules") and isinstance(module, SM120KDAQKVFP4Linear):
            raise RuntimeError(f"MTP qkv was incorrectly converted to FP4: {name}")
    print(
        "SM120 KDA qkv FP4 verified after TE conversion | layers=24 | "
        "checkpoint_recompute=1 | parallel_wgrad=1 | MTP/MLA=unchanged"
    )
    return len(found)


@torch.no_grad()
def install_sm120_kda_o_fp4(model: nn.Module, config: Any) -> int:
    """Replace exactly 24 trunk KDA o_proj modules before FP8 conversion."""

    if os.environ.get("SM120_FP4_KDA_O", "0") != "1":
        raise RuntimeError("R12 requires SM120_FP4_KDA_O=1")
    if int(getattr(config, "n_layer", -1)) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError("R12 KDA o_proj overlay requires exactly 32 trunk layers")
    if int(getattr(config, "n_embd", -1)) != _EXPECTED_HIDDEN:
        raise RuntimeError("R12 KDA o_proj overlay requires hidden=1280")
    if int(getattr(config, "n_head", -1)) != 20:
        raise RuntimeError("R12 KDA o_proj overlay requires 20 KDA heads")
    if int(getattr(config, "kda_head_dim", -1)) != 128:
        raise RuntimeError("R12 KDA o_proj overlay requires KDA head_dim=128")
    _validate_checkpoint_workspace_contract(config)

    blocks = list(model.transformer.h)
    if len(blocks) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(
            f"R12 KDA o_proj installer found {len(blocks)} trunk blocks, expected 32"
        )
    expected_indices = [
        index
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if _is_production_kda_layer(config, index)
    ]
    if len(expected_indices) != _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(f"Expected 24 KDA o_proj indices, got {expected_indices}")
    expected_names = [
        f"transformer.h.{index}.attn.o_proj" for index in expected_indices
    ]

    installed = []
    for index, block in enumerate(blocks):
        attention_kind = getattr(block.attn, "attention_kind", "")
        should_replace = index in expected_indices
        if should_replace and attention_kind != "kda":
            raise RuntimeError(f"Layer {index} is expected KDA, got {attention_kind!r}")
        if not should_replace:
            if attention_kind == "kda":
                raise RuntimeError(f"Unexpected extra KDA layer at {index}")
            continue

        old = block.attn.o_proj
        if isinstance(old, SM120KDAOFP4Linear):
            raise RuntimeError(f"KDA o_proj was already replaced at layer {index}")
        if tuple(old.weight.shape) != (_EXPECTED_HIDDEN, _EXPECTED_KDA_O_IN):
            raise RuntimeError(
                f"Unexpected KDA o_proj weight at layer {index}: "
                f"{tuple(old.weight.shape)}"
            )
        old_bias = getattr(old, "bias", None)
        if old_bias is not None and int(old_bias.numel()) != 0:
            raise RuntimeError(f"KDA o_proj unexpectedly has bias at layer {index}")
        new = SM120ReleaseKDAOFP4Linear(
            device=old.weight.device,
            params_dtype=old.weight.dtype,
        )
        new.copy_from(old)
        block.attn.o_proj = new
        installed.append(f"transformer.h.{index}.attn.o_proj")

    if installed != expected_names:
        raise RuntimeError(
            f"R12 KDA o_proj install scope mismatch: "
            f"expected={expected_names}, actual={installed}"
        )
    base_found_names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, SM120KDAOFP4Linear)
    ]
    if base_found_names != expected_names:
        raise RuntimeError(
            "R12 KDA o_proj installer touched MLA/MTP or missed a trunk KDA module: "
            f"expected={expected_names}, actual={base_found_names}"
        )
    print(
        "SM120 KDA o_proj FP4 installed before TE conversion | layers=24 | "
        "shape=2560->1280 | MTP/MLA=unchanged"
    )
    return len(installed)


def verify_sm120_kda_o_fp4_model(model: nn.Module, config: Any) -> int:
    """Reject KDA o_proj scope drift before or after TE FP8 conversion."""

    expected_names = [
        f"transformer.h.{index}.attn.o_proj"
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if _is_production_kda_layer(config, index)
    ]
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120KDAOFP4Linear)
    ]
    actual_names = [name for name, _ in found]
    if actual_names != expected_names:
        raise RuntimeError(
            f"R12 KDA o_proj FP4 scope mismatch: "
            f"expected={expected_names}, actual={actual_names}"
        )
    if len(found) != _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(f"Expected 24 FP4 KDA o_proj modules, got {len(found)}")
    for name, module in found:
        if not isinstance(module, SM120ReleaseKDAOFP4Linear):
            raise RuntimeError(f"Unexpected non-release KDA o_proj module at {name}")
        if (module.in_features, module.out_features) != (
            _EXPECTED_KDA_O_IN,
            _EXPECTED_HIDDEN,
        ):
            raise RuntimeError(f"Unexpected FP4 KDA o_proj shape at {name}")
        if tuple(module.weight.shape) != (_EXPECTED_HIDDEN, _EXPECTED_KDA_O_IN):
            raise RuntimeError(f"Unexpected FP4 KDA o_proj weight shape at {name}")
        if module.bias is not None:
            raise RuntimeError(f"FP4 KDA o_proj unexpectedly has bias at {name}")
        if module.checkpoint_recomputed_input != _R26_RECOMPUTE_KDA_O_INPUT:
            raise RuntimeError(
                f"R26 KDA o_proj replay-input policy drifted at {name}: "
                f"got={module.checkpoint_recomputed_input} expected={_R26_RECOMPUTE_KDA_O_INPUT}"
            )
        if not module.policy.parallel_wgrad:
            raise RuntimeError(f"parallel Wgrad is required at {name}")
        if module.policy.row_scaled_activation:
            raise RuntimeError(f"row-scaled activation must remain disabled at {name}")
        if not module.manual_grad_accumulation:
            raise RuntimeError(f"manual KDA o_proj gradient accumulation is required at {name}")
        parent = model
        for part in name.split(".")[:-1]:
            parent = parent._modules[part]
        if getattr(parent, "attention_kind", "") != "kda":
            raise RuntimeError(f"FP4 KDA o_proj parent is not KDA at {name}")
        if name.startswith("mtp_modules"):
            raise RuntimeError(f"MTP o_proj was incorrectly converted to FP4: {name}")
    o_mode = (
        "shared-replay" if _R26_RECOMPUTE_KDA_O_INPUT
        else ("wgrad-column-retained" if _R28_KDA_O_WGRAD_ONLY else "private-packed")
    )
    print(
        "SM120 KDA o_proj FP4 verified after TE conversion | layers=24 | "
        f"checkpoint_recompute={int(_R26_RECOMPUTE_KDA_O_INPUT)}/{o_mode} | "
        "parallel_wgrad=1 | MTP/MLA=unchanged"
    )
    return len(found)


def verify_sm120_trunk_fp4_model(model: nn.Module, config: Any) -> int:
    """Verify the overlay changed exactly transformer.h.[0:32].mlp."""

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    expected_names = [f"transformer.h.{i}.mlp" for i in range(_EXPECTED_TRUNK_LAYERS)]
    actual_names = [name for name, _ in found]
    if actual_names != expected_names:
        raise RuntimeError(
            "SM120 FP4 scope mismatch: "
            f"expected={expected_names}, actual={actual_names}"
        )
    if int(getattr(config, "n_layer", -1)) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError("Formal trunk layer count changed under the FP4 overlay")
    checkpointed_names = []
    private_names = []
    fc1_recompute_names = []
    for name, module in found:
        if (module.hidden_size, module.intermediate_size) != (
            _EXPECTED_HIDDEN,
            _EXPECTED_INTERMEDIATE,
        ):
            raise RuntimeError(f"Unexpected FP4 shape at {name}")
        if not module.policy.delayed_activation_scaling:
            raise RuntimeError(f"Delayed activation scaling is required at {name}")
        if module.policy.row_scaled_activation:
            raise RuntimeError(f"row_scaled_activation must remain disabled at {name}")
        layer_idx = int(name.split(".")[2])
        expected_recompute = _r20_mlp_is_checkpoint_recomputed(config, layer_idx)
        if module.checkpoint_recomputed_fc2_input != expected_recompute:
            raise RuntimeError(
                f"Checkpoint-aware fc2-input scope mismatch at {name}: "
                f"got={module.checkpoint_recomputed_fc2_input}, expected={expected_recompute}"
            )
        expected_fc1_recompute = not expected_recompute
        if module.recompute_fc1_for_backward != expected_fc1_recompute:
            raise RuntimeError(
                f"Retained-MLP FC1 recompute mismatch at {name}: "
                f"got={module.recompute_fc1_for_backward}, expected={expected_fc1_recompute}"
            )
        if expected_fc1_recompute:
            fc1_recompute_names.append(name)
        (checkpointed_names if expected_recompute else private_names).append(name)
    expected_checkpointed_names = (
        [f"transformer.h.{index}.mlp" for index in _R20_MLA_MLP_CHECKPOINT_LAYERS]
        if _R28_MLA_MLP_OUTER_CHECKPOINT else []
    )
    expected_checkpointed = len(expected_checkpointed_names)
    expected_private = _EXPECTED_TRUNK_LAYERS - expected_checkpointed
    expected_private_names = [
        f"transformer.h.{index}.mlp"
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if f"transformer.h.{index}.mlp" not in set(expected_checkpointed_names)
    ]
    if checkpointed_names != expected_checkpointed_names:
        raise RuntimeError(
            "R28 MLA outer-checkpoint scope drifted: "
            f"expected={expected_checkpointed_names}, actual={checkpointed_names}"
        )
    if private_names != expected_private_names:
        raise RuntimeError(
            "R28 private MLP scope drifted: "
            f"expected={expected_private_names}, actual={private_names}"
        )
    if len(checkpointed_names) != expected_checkpointed or len(private_names) != expected_private:
        raise RuntimeError(
            "Unexpected checkpoint-aware fc2-input topology: "
            f"got {len(checkpointed_names)} + {len(private_names)}"
        )
    for name, module in model.named_modules():
        if name.startswith("mtp_modules") and isinstance(module, SM120TrunkFP4MLP):
            raise RuntimeError(f"MTP was incorrectly converted to FP4: {name}")
    print(
        "SM120 trunk FP4 overlay verified | layers=32 | shape=1280<->5120 | "
        "MTP=unchanged | delayed_amax=1 | row_scaled_activation=0 | "
        f"fc2_input={'global-ephemeral' if _R26_EPHEMERAL_MLP_FC2_INPUT else 'mla-shared/kda-private'}:"
        f"{len(checkpointed_names)}/{len(private_names)} | "
        f"retained_fc1_recompute={len(fc1_recompute_names)} | "
        f"manual_grad_accum={int(found[0][1].manual_grad_accumulation)}"
    )
    return len(found)


@torch.no_grad()
def _verify_sm120_kda_qkv_workspace(model: nn.Module) -> int:
    model = _loop_bank_view(model)
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    if len(found) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Expected 24 qkv workspace owners, found {len(found)}")
    if all(module._sm120_workspace_verified for _, module in found):
        return len(found)

    def packed_ptrs(buffers):
        return (
            int(buffers.row_data.data_ptr()),
            int(buffers.row_scale.data_ptr()),
            int(buffers.column_data.data_ptr()),
            int(buffers.column_scale.data_ptr()),
        )

    for slot in ("input", "output_grad"):
        packed = []
        amax = set()
        for name, module in found:
            buffers = module._quant_buffers.get(slot)
            if buffers is None:
                raise RuntimeError(f"{name} has not allocated qkv {slot}")
            packed.append(packed_ptrs(buffers))
            amax.add(int(buffers.row_amax.data_ptr()))
            amax.add(int(buffers.column_amax.data_ptr()))
        if len(set(packed)) != 1:
            raise RuntimeError(f"qkv {slot} packed scratch is not shared across KDA layers")
        if len(amax) != 2 * _EXPECTED_KDA_QKV_LAYERS:
            raise RuntimeError(f"qkv {slot} delayed-amax metadata is unexpectedly shared")
    if any(
        module.manual_grad_accumulation and module._weight_grad_accumulator is None
        for _, module in found
    ):
        raise RuntimeError("qkv manual gradient accumulator was not allocated")
    for _, module in found:
        module._sm120_workspace_verified = True
    print(
        "SM120 KDA qkv FP4 workspace verified | input/grad packed=shared | "
        "delayed_amax=per-layer | manual_grad=per-layer"
    )
    return len(found)


@torch.no_grad()
def _verify_sm120_kda_o_workspace(model: nn.Module) -> int:
    """Audit R28 O-input rowwise-scratch / columnwise-retained topology."""
    model = _loop_bank_view(model)

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAOFP4Linear)
    ]
    if len(found) != _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(f"Expected 24 KDA o_proj workspace owners, found {len(found)}")
    if all(module._sm120_workspace_verified for _, module in found):
        return len(found)

    def row_ptrs(buffers):
        return (int(buffers.row_data.data_ptr()), int(buffers.row_scale.data_ptr()))

    def col_ptrs(buffers):
        return (int(buffers.column_data.data_ptr()), int(buffers.column_scale.data_ptr()))

    o_rows: dict[str, tuple[tuple[int, int], ...]] = {}
    o_cols: dict[str, tuple[tuple[int, int], ...]] = {}
    for slot in ("input", "output_grad"):
        rows = []
        cols = []
        amax = set()
        for name, module in found:
            buffers = module._quant_buffers.get(slot)
            if buffers is None:
                raise RuntimeError(f"{name} has not allocated KDA o_proj {slot}")
            rp = row_ptrs(buffers)
            cp = col_ptrs(buffers)
            if len(set(rp + cp)) != 4:
                raise RuntimeError(f"{name} KDA o_proj {slot} aliases within a packed group")
            rows.append(rp)
            cols.append(cp)
            amax.add(int(buffers.row_amax.data_ptr()))
            amax.add(int(buffers.column_amax.data_ptr()))
        if slot == "output_grad":
            expected_row_groups = expected_col_groups = 1
        elif _R26_RECOMPUTE_KDA_O_INPUT:
            expected_row_groups = expected_col_groups = 1
        elif _R28_KDA_O_WGRAD_ONLY:
            expected_row_groups = 1
            expected_col_groups = _EXPECTED_KDA_O_LAYERS
        else:
            expected_row_groups = expected_col_groups = _EXPECTED_KDA_O_LAYERS
        if len(set(rows)) != expected_row_groups or len(set(cols)) != expected_col_groups:
            raise RuntimeError(
                f"KDA o_proj {slot} orientation groups row/col="
                f"{len(set(rows))}/{len(set(cols))}, expected="
                f"{expected_row_groups}/{expected_col_groups}"
            )
        if len(amax) != 2 * _EXPECTED_KDA_O_LAYERS:
            raise RuntimeError(
                f"KDA o_proj {slot} delayed-amax metadata is unexpectedly shared"
            )
        o_rows[slot] = tuple(rows)
        o_cols[slot] = tuple(cols)

    qkv_found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    if len(qkv_found) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(
            f"Expected 24 QKV owners for O/QKV alias audit, found {len(qkv_found)}"
        )

    def qkv_storage(slot: str) -> set[int]:
        rows = []
        cols = []
        for name, module in qkv_found:
            buffers = module._quant_buffers.get(slot)
            if buffers is None:
                raise RuntimeError(f"{name} has not allocated QKV {slot}")
            rows.append(row_ptrs(buffers))
            cols.append(col_ptrs(buffers))
        if len(set(rows)) != 1 or len(set(cols)) != 1:
            raise RuntimeError(f"QKV {slot} packed scratch is not shared")
        return set(rows[0] + cols[0])

    qkv_input_storage = qkv_storage("input")
    qkv_dy_storage = qkv_storage("output_grad")
    o_dy_storage = set(o_rows["output_grad"][0] + o_cols["output_grad"][0])
    o_input_storage = set()
    for rp, cp in zip(o_rows["input"], o_cols["input"]):
        o_input_storage.update(rp)
        o_input_storage.update(cp)
    pairs = {
        "o_input_vs_o_dy": (o_input_storage, o_dy_storage),
        "o_input_vs_qkv_input": (o_input_storage, qkv_input_storage),
        "o_input_vs_qkv_dy": (o_input_storage, qkv_dy_storage),
        "o_dy_vs_qkv_input": (o_dy_storage, qkv_input_storage),
        "o_dy_vs_qkv_dy": (o_dy_storage, qkv_dy_storage),
        "qkv_input_vs_qkv_dy": (qkv_input_storage, qkv_dy_storage),
    }
    for label, (left, right) in pairs.items():
        if left & right:
            raise RuntimeError(f"KDA packed workspace aliases at {label}")

    if any(
        module.manual_grad_accumulation and module._weight_grad_accumulator is None
        for _, module in found
    ):
        raise RuntimeError("KDA o_proj manual gradient accumulator was not allocated")
    for _, module in found:
        module._sm120_workspace_verified = True
    if _R26_RECOMPUTE_KDA_O_INPUT:
        input_desc = "shared-replay row/col=1/1"
    elif _R28_KDA_O_WGRAD_ONLY:
        input_desc = "no-replay row/col=1/24"
    else:
        input_desc = "private row/col=24/24"
    print(
        "SM120 KDA o_proj FP4 workspace verified | "
        f"input={input_desc} | grad=row/col=1/1 | "
        "O/QKV packed groups disjoint | delayed_amax=per-layer | manual_grad=per-layer"
    )
    return len(found)


@torch.no_grad()
def prefetch_sm120_fp4_weight_caches(model: nn.Module) -> int:
    """Enqueue next-step FP4 weight quantization on one background stream."""
    model = _loop_bank_view(model)
    if not _R22_FP4_WEIGHT_PREFETCH:
        return 0
    found = [
        module for module in model.modules()
        if isinstance(module, (
            SM120ReleaseTrunkFP4MLP,
            SM120ReleaseKDAQKVFP4Linear,
            SM120ReleaseKDAOFP4Linear,
        ))
    ]
    expected = _EXPECTED_TRUNK_LAYERS + _EXPECTED_KDA_QKV_LAYERS + _EXPECTED_KDA_O_LAYERS
    if len(found) != expected:
        raise RuntimeError(
            f"R22 FP4 prefetch expected {expected} cache owners, found {len(found)}"
        )
    device = found[0].weight.device if hasattr(found[0], "weight") else found[0].fc1_weight.device
    device_index = int(device.index or 0)
    stream = _r22_fp4_prefetch_stream(device_index)
    stream.wait_stream(torch.cuda.current_stream(device))
    for module in found:
        module.prefetch_weight_cache(stream)
    return len(found)


@torch.no_grad()
def audit_and_invalidate_sm120_fp4_weight_caches(model: nn.Module) -> int:
    """Invalidate FP4 weight caches; strict build-count checks are opt-in."""
    model = _loop_bank_view(model)

    if os.environ.get("KDA_STRICT_AUDIT", "0") != "1":
        count = 0
        for module in model.modules():
            if isinstance(
                module,
                (SM120ReleaseTrunkFP4MLP, SM120ReleaseKDAQKVFP4Linear, SM120ReleaseKDAOFP4Linear),
            ):
                module._sm120_last_audited_weight_cache_builds = int(module.weight_cache_builds)
                module.invalidate_weight_cache()
                count += 1
        return count

    mlp_found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    qkv_found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    o_found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAOFP4Linear)
    ]
    if len(mlp_found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(
            f"Expected 32 MLP FP4 cache owners, found {len(mlp_found)}"
        )
    if len(qkv_found) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Expected 24 qkv FP4 cache owners, found {len(qkv_found)}")
    if len(o_found) != _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(f"Expected 24 KDA o_proj FP4 cache owners, found {len(o_found)}")
    failures = []
    for name, module in mlp_found + qkv_found + o_found:
        previous = int(module._sm120_last_audited_weight_cache_builds)
        current = int(module.weight_cache_builds)
        delta = current - previous
        if delta != 1:
            failures.append(f"{name}: builds {previous}->{current} (delta={delta})")
        module._sm120_last_audited_weight_cache_builds = current
        module.invalidate_weight_cache()
    if failures:
        raise RuntimeError(
            "FP4 weights must be generated exactly once per optimizer step; "
            + "; ".join(failures)
        )
    _verify_sm120_kda_qkv_workspace(model)
    _verify_sm120_kda_o_workspace(model)
    return len(mlp_found) + len(qkv_found) + len(o_found)


@torch.no_grad()
def materialize_sm120_fp4_accumulated_grads(model: nn.Module) -> int:
    """Expose persistent MLP, QKV, and KDA-O grads to the formal optimizer."""
    model = _loop_bank_view(model)

    mlp_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    qkv_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    o_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseKDAOFP4Linear)
    ]
    if len(mlp_found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"Expected 32 MLP FP4 grad owners, found {len(mlp_found)}")
    if len(qkv_found) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Expected 24 qkv FP4 grad owners, found {len(qkv_found)}")
    if len(o_found) != _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(f"Expected 24 KDA o_proj FP4 grad owners, found {len(o_found)}")
    for module in mlp_found:
        module.materialize_accumulated_parameter_grads()
    for module in qkv_found:
        module.materialize_accumulated_weight_grad()
    for module in o_found:
        module.materialize_accumulated_weight_grad()
    return len(mlp_found) + len(qkv_found) + len(o_found)


@torch.no_grad()
def reset_sm120_fp4_accumulated_grads(model: nn.Module) -> int:
    """Reset persistent MLP, QKV, and KDA-O grads after an optimizer update."""
    model = _loop_bank_view(model)

    mlp_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    qkv_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    o_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseKDAOFP4Linear)
    ]
    if len(mlp_found) not in (0, _EXPECTED_TRUNK_LAYERS):
        raise RuntimeError(f"Unexpected MLP FP4 grad owner count: {len(mlp_found)}")
    if len(qkv_found) not in (0, _EXPECTED_KDA_QKV_LAYERS):
        raise RuntimeError(f"Unexpected qkv FP4 grad owner count: {len(qkv_found)}")
    if len(o_found) not in (0, _EXPECTED_KDA_O_LAYERS):
        raise RuntimeError(f"Unexpected KDA o_proj FP4 grad owner count: {len(o_found)}")
    for module in mlp_found:
        module.reset_accumulated_parameter_grads()
    for module in qkv_found:
        module.reset_accumulated_weight_grad()
    for module in o_found:
        module.reset_accumulated_weight_grad()
    return len(mlp_found) + len(qkv_found) + len(o_found)


@torch.no_grad()
def snapshot_sm120_fp4_capture_state(model: nn.Module) -> dict[str, Any]:
    """Snapshot FP4 mutable state immediately before TE CUDA Graph capture."""
    model = _loop_bank_view(model)

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    if len(found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"Expected 32 SM120 FP4 capture owners, found {len(found)}")
    return {name: module.snapshot_capture_state() for name, module in found}


@torch.no_grad()
def restore_sm120_fp4_capture_state(model: nn.Module, state: dict[str, Any]) -> int:
    """Rollback graph-builder warmup/capture mutations before real replay."""
    model = _loop_bank_view(model)

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    if len(found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"Expected 32 SM120 FP4 capture owners, found {len(found)}")
    expected = {name for name, _ in found}
    if set(state) != expected:
        raise RuntimeError(
            "SM120 FP4 capture snapshot scope mismatch: "
            f"expected={sorted(expected)}, got={sorted(state)}"
        )
    for name, module in found:
        module.restore_capture_state(state[name])
    return len(found)


@torch.no_grad()


@torch.no_grad()
def verify_sm120_fp4_workspace_topology(model: nn.Module) -> dict[str, Any]:
    """Validate production packed-workspace aliasing after the first full backward."""
    model = _loop_bank_view(model)

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    if len(found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"Expected 32 SM120 FP4 workspace owners, found {len(found)}")

    checkpointed = [(n, m) for n, m in found if m.checkpoint_recomputed_fc2_input]
    private = [(n, m) for n, m in found if not m.checkpoint_recomputed_fc2_input]
    expected_checkpointed = 8 if _R28_MLA_MLP_OUTER_CHECKPOINT else 0
    expected_private = _EXPECTED_TRUNK_LAYERS - expected_checkpointed
    if (len(checkpointed), len(private)) != (expected_checkpointed, expected_private):
        raise RuntimeError(
            f"Expected R28 MLP workspace topology {expected_checkpointed}+{expected_private}, got "
            f"{len(checkpointed)} + {len(private)}"
        )

    def packed_ptrs(buffers):
        return (
            int(buffers.row_data.data_ptr()),
            int(buffers.row_scale.data_ptr()),
            int(buffers.column_data.data_ptr()),
            int(buffers.column_scale.data_ptr()),
        )

    def delayed_amax_ptrs(buffers):
        return (
            int(buffers.row_amax.data_ptr()),
            int(buffers.column_amax.data_ptr()),
            int(buffers.row_amax_next.data_ptr()),
            int(buffers.column_amax_next.data_ptr()),
        )

    fc2_ptrs = []
    fc2_amax = set()
    for name, module in found:
        buffers = module._quant_buffers.get("fc2_input")
        if buffers is None:
            raise RuntimeError(f"{name} has not allocated fc2_input")
        group = packed_ptrs(buffers)
        if len(set(group)) != 4:
            raise RuntimeError(f"{name} fc2_input aliases within its packed group")
        fc2_ptrs.append(group)
        fc2_amax.update(delayed_amax_ptrs(buffers))
    expected_fc2_groups = 1 if _R26_EPHEMERAL_MLP_FC2_INPUT else (1 + len(private))
    if len(set(fc2_ptrs)) != expected_fc2_groups:
        raise RuntimeError(
            f"R26 fc2_input packed groups={len(set(fc2_ptrs))}, "
            f"expected={expected_fc2_groups}"
        )
    if len(fc2_amax) != 4 * _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(
            "R26 fc2_input current/next delayed-amax pointers are not all per-layer"
        )
    checkpoint_storage = set(fc2_ptrs[0])
    private_flat = tuple(ptr for group in fc2_ptrs[len(checkpointed):] for ptr in group)

    # The two backward slots remain globally shared across all 32 trunk MLPs.
    grad_groups = {}
    for slot in ("fc1_grad", "fc2_grad"):
        ptrs = []
        delayed_amax = set()
        for name, module in found:
            buffers = module._quant_buffers.get(slot)
            if buffers is None:
                raise RuntimeError(f"{name} has not allocated {slot}")
            group = packed_ptrs(buffers)
            if len(set(group)) != 4:
                raise RuntimeError(f"{name} {slot} aliases within packed group")
            ptrs.append(group)
            delayed_amax.update(delayed_amax_ptrs(buffers))
        if len(set(ptrs)) != 1:
            raise RuntimeError(f"{slot} packed scratch is not globally shared")
        if len(delayed_amax) != 4 * _EXPECTED_TRUNK_LAYERS:
            raise RuntimeError(
                f"R20 {slot} current/next delayed-amax pointers are not all per-layer"
            )
        grad_groups[slot] = set(ptrs[0])
    retained_groups = set().union(*(set(group) for group in fc2_ptrs))
    if grad_groups["fc1_grad"] & grad_groups["fc2_grad"]:
        raise RuntimeError("R20 fc1_grad/fc2_grad shared groups alias")
    for slot, storage in grad_groups.items():
        if storage & retained_groups:
            raise RuntimeError(f"R20 {slot} aliases retained/shared fc2_input")

    unique_packed: dict[int, int] = {}
    grad_accumulator_bytes = 0
    for _, module in found:
        for buffers in module._quant_buffers.values():
            for tensor in (
                buffers.row_data, buffers.row_scale,
                buffers.column_data, buffers.column_scale,
            ):
                unique_packed.setdefault(int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size()))
        for tensor in module._parameter_grad_accumulators.values():
            grad_accumulator_bytes += int(tensor.numel() * tensor.element_size())

    projection_modules = [
        module
        for module in model.modules()
        if isinstance(
            module,
            (SM120ReleaseKDAQKVFP4Linear, SM120ReleaseKDAOFP4Linear),
        )
    ]
    if len(projection_modules) != _EXPECTED_KDA_QKV_LAYERS + _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(
            f"Expected 48 KDA FP4 projection workspace owners, "
            f"found {len(projection_modules)}"
        )
    for module in projection_modules:
        for buffers in module._quant_buffers.values():
            for tensor in (
                buffers.row_data, buffers.row_scale,
                buffers.column_data, buffers.column_scale,
            ):
                unique_packed.setdefault(
                    int(tensor.data_ptr()),
                    int(tensor.numel() * tensor.element_size()),
                )
        accumulator = module._weight_grad_accumulator
        if accumulator is not None:
            grad_accumulator_bytes += int(
                accumulator.numel() * accumulator.element_size()
            )

    report = {
        "checkpointed_fc2_input_layers": len(checkpointed),
        "private_fc2_input_layers": len(private),
        "unique_fc2_input_packed_groups": len(set(fc2_ptrs)),
        "shared_grad_slots": 2,
        "manual_grad_accumulation": bool(found[0][1].manual_grad_accumulation),
        "kda_fp4_projection_owners": len(projection_modules),
        "unique_quant_packed_gib": sum(unique_packed.values()) / 1024**3,
        "manual_grad_accumulator_gib": grad_accumulator_bytes / 1024**3,
    }
    print(
        "SM120 FP4 workspace topology verified | "
        f"fc2_input_groups={report['unique_fc2_input_packed_groups']} "
        f"({len(checkpointed)} outer-replay + {len(private)} internal-recompute; "
        f"ephemeral={int(_R26_EPHEMERAL_MLP_FC2_INPUT)}) | "
        "grad_scratch=shared | "
        f"unique_packed={report['unique_quant_packed_gib']:.2f}GiB | "
        f"manual_grad={report['manual_grad_accumulator_gib']:.2f}GiB"
    )
    return report


@torch.no_grad()
def audit_r20_mlp_checkpoint_state(model: nn.Module) -> dict[str, int]:
    """Require one-step quant/commit/SR deltas for all 32 custom FP4 MLPs."""
    model = _loop_bank_view(model)

    global _R20_MLP_AUDIT_STEP, _R22_MLP_SR_DEVICE_AUDIT_STEP
    long_train = os.environ.get("LONG_TRAIN", "0") == "1"
    expected_audits = int(os.environ.get("MAX_STEPS", "0"))
    if os.environ.get("KDA_STRICT_AUDIT", "0") != "1":
        # Keep only the checkpoint-visible step counter.  Do not traverse 32 MLPs
        # or transfer stochastic-rounding counters to the host in production.
        _R20_MLP_AUDIT_STEP += 1
        _R22_MLP_SR_DEVICE_AUDIT_STEP = _R20_MLP_AUDIT_STEP
        return {}
    if expected_audits <= 0:
        raise RuntimeError("MLP audit requires MAX_STEPS > 0")
    if _R20_MLP_AUDIT_STEP >= expected_audits:
        raise RuntimeError(
            f"R20 MLP state audit was called more than {expected_audits} times"
        )

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    if len(found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"R20 expected 32 MLP audit owners, found {len(found)}")
    totals = {
        "fc2_input_quant": 0,
        "fc2_grad_quant": 0,
        "fc1_grad_quant": 0,
        "fc2_input_commit": 0,
        "fc2_grad_commit": 0,
        "fc1_grad_commit": 0,
    }
    expected_sr = {
        "fc2_grad": 1_342_177_280,
        "fc1_grad": 5_368_709_120,
    }
    next_audit_step = _R20_MLP_AUDIT_STEP + 1
    sr_device_interval = max(1, int(os.environ.get(
        "R22_DEVICE_STATE_AUDIT_INTERVAL", "16" if long_train else "1"
    )))
    check_sr_device = (
        not long_train
        or next_audit_step == 1
        or next_audit_step % sr_device_interval == 0
        or next_audit_step == expected_audits
    )
    sr_steps_since_device_check = next_audit_step - _R22_MLP_SR_DEVICE_AUDIT_STEP
    if check_sr_device and sr_steps_since_device_check <= 0:
        raise RuntimeError("R22 SR device-audit step accounting drifted")
    # Collect all CUDA stochastic-rounding counters only on the periodic device
    # audit. Host-side quantize/commit call counts are still checked every step.
    # synchronization.  The R20 audit used offset.item() 64 times per optimizer
    # step; that preserved correctness but inserted repeated driver round-trips.
    sr_audit_rows: list[tuple[str, SM120ReleaseTrunkFP4MLP, str, int, int]] = []
    sr_device_scalars: list[torch.Tensor] = []
    for name, module in found:
        layer_idx = int(name.split(".")[2])
        selected = layer_idx in _R20_MLA_MLP_CHECKPOINT_LAYERS
        expected_quant = {
            "fc2_input": 128 if (_R26_EPHEMERAL_MLP_FC2_INPUT or selected) else 64,
            "fc2_grad": 64,
            "fc1_grad": 64,
        }
        for slot, wanted in expected_quant.items():
            current = int(module._r20_quantize_counts.get(slot, 0))
            previous = int(module._r20_last_audited_quantize_counts.get(slot, 0))
            delta = current - previous
            if delta != wanted:
                raise RuntimeError(
                    f"R20 quant count drift at {name}/{slot}: {previous}->{current}, "
                    f"delta={delta}, expected={wanted}"
                )
            module._r20_last_audited_quantize_counts[slot] = current
            totals[f"{slot}_quant"] += delta
        for slot in ("fc2_input", "fc2_grad", "fc1_grad"):
            current = int(module._r20_commit_counts.get(slot, 0))
            previous = int(module._r20_last_audited_commit_counts.get(slot, 0))
            delta = current - previous
            if delta != 64:
                raise RuntimeError(
                    f"R20 delayed-amax commit drift at {name}/{slot}: "
                    f"{previous}->{current}, delta={delta}, expected=64"
                )
            module._r20_last_audited_commit_counts[slot] = current
            totals[f"{slot}_commit"] += delta
        if check_sr_device:
            for slot, wanted_per_step in expected_sr.items():
                offset = module._sr_offset_tensors.get(slot)
                if offset is None or offset.numel() != 1 or offset.dtype != torch.int64:
                    raise RuntimeError(f"R20 missing device SR counter at {name}/{slot}")
                previous = int(module._r20_last_audited_sr_offsets.get(slot, 0))
                wanted = int(wanted_per_step) * int(sr_steps_since_device_check)
                sr_audit_rows.append((name, module, slot, previous, wanted))
                sr_device_scalars.append(offset.reshape(1))
    if check_sr_device:
        if not sr_device_scalars:
            raise RuntimeError("R22 SR device audit found no counters")
        current_values = torch.cat(sr_device_scalars, dim=0).cpu().tolist()
        if len(current_values) != len(sr_audit_rows):
            raise RuntimeError("R22 SR audit scalar transfer count mismatch")
        for (name, module, slot, previous, wanted), current_raw in zip(
            sr_audit_rows, current_values
        ):
            current = int(current_raw)
            if current - previous != wanted:
                raise RuntimeError(
                    f"R20 SR delta drift at {name}/{slot}: {previous}->{current}, "
                    f"expected_delta={wanted}"
                )
            module._r20_last_audited_sr_offsets[slot] = current
        _R22_MLP_SR_DEVICE_AUDIT_STEP = next_audit_step
    expected_totals = {
        "fc2_input_quant": 4_096 if _R26_EPHEMERAL_MLP_FC2_INPUT else 2_560,
        "fc2_grad_quant": 2_048,
        "fc1_grad_quant": 2_048,
        "fc2_input_commit": 2_048,
        "fc2_grad_commit": 2_048,
        "fc1_grad_commit": 2_048,
    }
    if totals != expected_totals:
        raise RuntimeError(f"R20 MLP aggregate audit drifted: {totals} != {expected_totals}")
    _R20_MLP_AUDIT_STEP += 1
    audit_log_interval = max(1, int(os.environ.get(
        "R22_AUDIT_LOG_INTERVAL", "16" if long_train else "1"
    )))
    if (
        not long_train
        or _R20_MLP_AUDIT_STEP == 1
        or _R20_MLP_AUDIT_STEP % audit_log_interval == 0
        or _R20_MLP_AUDIT_STEP == expected_audits
    ):
        print(
            "R20 MLA-MLP quant/state audit passed | "
            f"step={_R20_MLP_AUDIT_STEP}/{expected_audits} "
            f"fc2_input_quant={expected_totals['fc2_input_quant']} "
            "grad_quant=2048/2048 commits=2048/2048/2048 "
            "sr_delta=1342177280/5368709120"
        )
    return totals


@torch.no_grad()
def verify_sm120_fp4_workspace_topology_once(model: nn.Module) -> dict[str, Any] | None:
    """Audit retained/shared FP4 lifetimes after the first complete backward."""

    global _WORKSPACE_TOPOLOGY_VERIFIED
    if _WORKSPACE_TOPOLOGY_VERIFIED:
        return None
    report = verify_sm120_fp4_workspace_topology(model)
    _verify_sm120_kda_qkv_workspace(model)
    _verify_sm120_kda_o_workspace(model)
    _WORKSPACE_TOPOLOGY_VERIFIED = True
    return report


# =============================================================================
# Inlined module: r20_full_exact_kda_mla_mlp
# =============================================================================

"""Fail-closed exact KDA replay plus eight MLA-MLP checkpoints for R20.

Only a trunk KDA attention checkpoint may enter the exact route.  Every
``(optimizer step, microbatch, layer, invocation)`` receives a fresh memo and a
single-use non-reentrant checkpoint context closure.  MTP, evaluation, prefill,
decode, and any other unscoped ``chunk_kda`` call are forwarded to the frozen
FLA implementation unchanged.

Every trunk KDA checkpoint keeps the exact BF16 ``o`` plus losslessly packed
lower triangles of ``Aqk/Akk``.  The 64x64 matrices are triangular by construction,
so R27 stores 2080 rather than 4096 values per matrix and restores all 24/24 memo
hits without another ``chunk_kda_fwd``.  FLA's normal W/U/H backward
reconstruction remains enabled.  The autograd function releases
the memo in ``finally`` at the end of its backward and clears its context
reference, so leaked or multiply-released storage fails the per-step audit.
"""


import contextlib
import contextvars
import functools
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal, Sequence

import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils.checkpoint import set_checkpoint_early_stop

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.kda.chunk_bwd import chunk_kda_bwd
from fla.ops.kda.chunk_fwd import chunk_kda_fwd
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


R20_KDA_LAYERS = (
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14,
    16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30,
)
R20_MLA_MLP_CHECKPOINT_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)


def _r26_parse_layer_set(raw: str) -> frozenset[int]:
    values = frozenset(
        int(part.strip()) for part in str(raw).split(",") if part.strip()
    )
    invalid = sorted(values.difference(R20_KDA_LAYERS))
    if invalid:
        raise RuntimeError(
            f"R26_KDA_MEMO_RECOMPUTE_LAYERS contains non-KDA layers: {invalid}"
        )
    return values


_R26_KDA_MEMO_RECOMPUTE_LAYERS = _r26_parse_layer_set(
    os.environ.get("R26_KDA_MEMO_RECOMPUTE_LAYERS", "")
)
_R27_PACK_KDA_TRI_MEMO = os.environ.get("R27_PACK_KDA_TRI_MEMO", "1") == "1"
if not _R27_PACK_KDA_TRI_MEMO:
    raise RuntimeError("R27 production requires lossless packed KDA triangle memos")

# R27 memo compression is exact: for BT=64, both Aqk and Akk are lower
# triangular within each chunk.  The FLA forward already masks the upper
# triangle; storing 2080 values instead of 4096 per matrix removes ~0.94 GiB
# across 24 KDA memos without recomputing the KDA recurrence.
import triton
import triton.language as tl

_R27_KDA_BT = 64
_R27_KDA_TRI = _R27_KDA_BT * (_R27_KDA_BT + 1) // 2
_R27_KDA_T = 16384
_R27_KDA_H = 20
_R27_KDA_NT = _R27_KDA_T // _R27_KDA_BT
_R27_KDA_A_FULL_SHAPE = (1, _R27_KDA_T, _R27_KDA_H, _R27_KDA_BT)
_R27_KDA_A_PACKED_SHAPE = (2, _R27_KDA_NT, _R27_KDA_H, _R27_KDA_TRI)
_R27_KDA_A_SCRATCH: dict[int, torch.Tensor] = {}


@triton.jit
def _r27_pack_kda_tri_pair_kernel(aqk, akk, packed):
    i_chunk = tl.program_id(0)
    i_head = tl.program_id(1)
    offs = tl.arange(0, 4096)
    row = offs // 64
    col = offs - row * 64
    lower = col <= row
    tri = row * (row + 1) // 2 + col
    token = i_chunk * 64 + row
    src = (token * 20 + i_head) * 64 + col
    dst = (i_chunk * 20 + i_head) * 2080 + tri
    total = 256 * 20 * 2080
    a = tl.load(aqk + src, mask=lower, other=0.0)
    k = tl.load(akk + src, mask=lower, other=0.0)
    tl.store(packed + dst, a, mask=lower)
    tl.store(packed + total + dst, k, mask=lower)


@triton.jit
def _r27_unpack_kda_tri_pair_kernel(packed, aqk, akk):
    i_chunk = tl.program_id(0)
    i_head = tl.program_id(1)
    offs = tl.arange(0, 4096)
    row = offs // 64
    col = offs - row * 64
    lower = col <= row
    tri = row * (row + 1) // 2 + col
    token = i_chunk * 64 + row
    dst = (token * 20 + i_head) * 64 + col
    src = (i_chunk * 20 + i_head) * 2080 + tri
    total = 256 * 20 * 2080
    a = tl.load(packed + src, mask=lower, other=0.0)
    k = tl.load(packed + total + src, mask=lower, other=0.0)
    tl.store(aqk + dst, a)
    tl.store(akk + dst, k)


def _r27_pack_kda_triangles(
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if tuple(Aqk.shape) != _R27_KDA_A_FULL_SHAPE or tuple(Akk.shape) != _R27_KDA_A_FULL_SHAPE:
        raise RuntimeError(
            f"R27 KDA triangle pack requires {_R27_KDA_A_FULL_SHAPE}, "
            f"got Aqk={tuple(Aqk.shape)} Akk={tuple(Akk.shape)}"
        )
    if Aqk.dtype != torch.bfloat16 or Akk.dtype != torch.bfloat16 or not Aqk.is_cuda or not Akk.is_cuda:
        raise RuntimeError("R27 KDA triangle pack requires CUDA BF16 Aqk/Akk")
    if Aqk.device != Akk.device or not Aqk.is_contiguous() or not Akk.is_contiguous():
        raise RuntimeError("R27 KDA triangle pack requires same-device contiguous Aqk/Akk")
    packed = out
    if packed is None:
        packed = torch.empty(_R27_KDA_A_PACKED_SHAPE, device=Aqk.device, dtype=Aqk.dtype)
    elif (
        tuple(packed.shape) != _R27_KDA_A_PACKED_SHAPE
        or packed.dtype != Aqk.dtype
        or packed.device != Aqk.device
        or not packed.is_contiguous()
    ):
        raise RuntimeError(
            f"R28 KDA packed destination drifted: shape={tuple(packed.shape)} "
            f"dtype={packed.dtype} device={packed.device}"
        )
    _r27_pack_kda_tri_pair_kernel[(_R27_KDA_NT, _R27_KDA_H)](
        Aqk, Akk, packed, num_warps=8
    )
    return packed


def _r27_unpack_kda_triangles(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if tuple(packed.shape) != _R27_KDA_A_PACKED_SHAPE or packed.dtype != torch.bfloat16 or not packed.is_cuda:
        raise RuntimeError(
            f"R27 packed KDA memo drifted: shape={tuple(packed.shape)} "
            f"dtype={packed.dtype} device={packed.device}"
        )
    device_index = int(packed.device.index or 0)
    scratch = _R27_KDA_A_SCRATCH.get(device_index)
    if scratch is None or scratch.device != packed.device:
        scratch = torch.empty((2,) + _R27_KDA_A_FULL_SHAPE, device=packed.device, dtype=packed.dtype)
        _R27_KDA_A_SCRATCH[device_index] = scratch
    Aqk = scratch[0]
    Akk = scratch[1]
    _r27_unpack_kda_tri_pair_kernel[(_R27_KDA_NT, _R27_KDA_H)](
        packed, Aqk, Akk, num_warps=8
    )
    return Aqk, Akk


@dataclass
class ExactKDACounters:
    checkpoint_invocations: int = 0
    microbatch_prefix_audits: int = 0
    context_closures_claimed: int = 0
    scoped_route_calls: int = 0
    unscoped_original_calls: int = 0
    qkv_compute: int = 0
    core_compute: int = 0
    core_cache_hit: int = 0
    core_recompute: int = 0
    core_internal_backward_replay: int = 0
    backward_forward_ctx: int = 0
    backward_recompute_ctx: int = 0
    o_compute: int = 0
    mla_mlp_checkpoint_invocations: int = 0
    mla_mlp_original: int = 0
    mla_mlp_replay: int = 0
    mla_mlp_backward: int = 0
    mla_mlp_compute: int = 0
    kda_mlp_compute: int = 0
    kda_mlp_backward: int = 0
    releases: int = 0


@dataclass(frozen=True)
class ExactKDAInvocation:
    optimizer_step: int
    microbatch: int
    layer_idx: int
    invocation: int


@dataclass
class ExactKDAMemo:
    identity: ExactKDAInvocation
    counters: ExactKDACounters = field(default_factory=ExactKDACounters)
    cache_enabled: bool = True
    packed_slot: int = -1
    o: torch.Tensor | None = None
    a_packed: torch.Tensor | None = None
    original_ptrs: tuple[int, int] | None = None
    ownership_checks: int = 0
    state: Literal["new", "stored", "uncached", "replayed", "released"] = "new"
    store_count: int = 0
    cache_hit_count: int = 0
    replay_compute_count: int = 0
    backward_count: int = 0
    release_count: int = 0

    def _validate_full_matrices(self, Aqk: torch.Tensor, Akk: torch.Tensor) -> None:
        if tuple(Aqk.shape) != _R27_KDA_A_FULL_SHAPE or tuple(Akk.shape) != _R27_KDA_A_FULL_SHAPE:
            raise RuntimeError(
                f"R27 KDA memo matrix shape drift: Aqk={tuple(Aqk.shape)} Akk={tuple(Akk.shape)}"
            )
        if Aqk.dtype != torch.bfloat16 or Akk.dtype != torch.bfloat16:
            raise RuntimeError("exact KDA Aqk/Akk must remain BF16")
        if not Aqk.is_cuda or not Akk.is_cuda or Aqk.device != Akk.device:
            raise RuntimeError("exact KDA Aqk/Akk must remain on the same CUDA device")

    def store(self, o: torch.Tensor, Aqk: torch.Tensor, Akk: torch.Tensor) -> None:
        if not self.cache_enabled:
            raise RuntimeError(f"uncached R27 memo cannot store forward tensors: {self.identity}")
        if self.state != "new":
            raise RuntimeError(
                f"exact KDA memo store requires state=new, got {self.state} for {self.identity}"
            )
        if self.store_count != 0 or self.o is not None or self.a_packed is not None:
            raise RuntimeError("exact KDA memo was written more than once")
        expected_o = (1, 16384, 20, 128)
        if tuple(o.shape) != expected_o or o.dtype != torch.bfloat16 or not o.is_cuda:
            raise RuntimeError(
                f"exact KDA memo expected CUDA BF16 o={expected_o}, got "
                f"shape={tuple(o.shape)} dtype={o.dtype} device={o.device}"
            )
        self._validate_full_matrices(Aqk, Akk)
        self.o = o
        packed_out = None
        packed_view = getattr(_TRACKER, "packed_memo_view", None)
        if self.packed_slot >= 0 and callable(packed_view):
            packed_out = packed_view(self.packed_slot, Aqk)
        self.a_packed = _r27_pack_kda_triangles(Aqk, Akk, out=packed_out)
        self.original_ptrs = self.current_ptrs()
        self.state = "stored"
        self.store_count = 1

    def mark_uncached_forward(self) -> None:
        if self.cache_enabled or self.state != "new":
            raise RuntimeError(
                f"R27 uncached forward state drift: cache={self.cache_enabled} "
                f"state={self.state} identity={self.identity}"
            )
        if self.o is not None or self.a_packed is not None:
            raise RuntimeError("R27 uncached memo unexpectedly owns tensors")
        self.state = "uncached"

    def claim_recompute(self, Aqk: torch.Tensor, Akk: torch.Tensor) -> None:
        if self.cache_enabled or self.state != "uncached":
            raise RuntimeError(
                f"R27 replay-compute state drift: cache={self.cache_enabled} "
                f"state={self.state} identity={self.identity}"
            )
        if self.replay_compute_count != 0 or self.a_packed is not None:
            raise RuntimeError(f"R27 KDA replay computed more than once: {self.identity}")
        self._validate_full_matrices(Aqk, Akk)
        # Experimental uncached mode remains supported for diagnostics, but even
        # there the replay matrices are compacted immediately and live only until
        # this layer's original backward consumes them.
        self.a_packed = _r27_pack_kda_triangles(Aqk, Akk)
        self.replay_compute_count = 1
        self.state = "replayed"

    def require_owned(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.cache_enabled:
            raise RuntimeError(f"R27 uncached memo has no persistent forward cache: {self.identity}")
        if self.state not in ("stored", "replayed"):
            raise RuntimeError(
                f"exact KDA memo ownership requires stored/replayed state, got {self.state} for {self.identity}"
            )
        if self.o is None or self.a_packed is None:
            raise RuntimeError("exact KDA replay cache is empty")
        if self.original_ptrs != self.current_ptrs():
            raise RuntimeError("exact KDA replay cache storage ownership changed")
        self.ownership_checks += 1
        return self.o, self.a_packed

    def claim_replay(self) -> torch.Tensor:
        if not self.cache_enabled:
            raise RuntimeError(f"R27 uncached memo cannot claim cache replay: {self.identity}")
        if self.state != "stored":
            raise RuntimeError(
                f"exact KDA replay requires state=stored, got {self.state} for {self.identity}"
            )
        if self.cache_hit_count != 0:
            raise RuntimeError(f"exact KDA replay claimed more than once: {self.identity}")
        o, _ = self.require_owned()
        self.state = "replayed"
        self.cache_hit_count = 1
        return o

    def materialize_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.state != "replayed" or self.a_packed is None:
            raise RuntimeError(
                f"R27 KDA memo matrices unavailable: state={self.state} identity={self.identity}"
            )
        return _r27_unpack_kda_triangles(self.a_packed)

    def current_ptrs(self) -> tuple[int, int]:
        if self.o is None or self.a_packed is None:
            raise RuntimeError("exact KDA replay cache has incomplete ownership")
        return (int(self.o.data_ptr()), int(self.a_packed.data_ptr()))

    def cached_bytes(self) -> int:
        if self.cache_enabled:
            tensors = self.require_owned()
            return sum(int(t.numel() * t.element_size()) for t in tensors)
        if self.a_packed is not None:
            return int(self.a_packed.numel() * self.a_packed.element_size())
        return 0

    def release(self) -> None:
        if self.state != "replayed":
            raise RuntimeError(
                f"exact KDA release requires state=replayed, got {self.state} for {self.identity}"
            )
        if self.cache_enabled:
            if (self.store_count, self.cache_hit_count, self.replay_compute_count, self.backward_count) != (1, 1, 0, 1):
                raise RuntimeError(
                    "cached KDA release requires one store/hit/backward: "
                    f"identity={self.identity} counts={self.store_count}/{self.cache_hit_count}/"
                    f"{self.replay_compute_count}/{self.backward_count}"
                )
            self.require_owned()
            self.o = None
            self.a_packed = None
        else:
            if (self.store_count, self.cache_hit_count, self.replay_compute_count, self.backward_count) != (0, 0, 1, 1):
                raise RuntimeError(
                    "uncached KDA release requires one replay-compute/backward: "
                    f"identity={self.identity} counts={self.store_count}/{self.cache_hit_count}/"
                    f"{self.replay_compute_count}/{self.backward_count}"
                )
            self.a_packed = None
            if self.o is not None:
                raise RuntimeError("R27 uncached memo unexpectedly retained o")
        self.original_ptrs = None
        self.state = "released"
        self.release_count += 1
        if self.release_count != 1:
            raise RuntimeError(f"exact KDA memo released more than once: {self.identity}")
        self.counters.releases += 1
        _TRACKER.note_release(self)


class _ExactStepTracker:
    """Production-shape invocation ledger, reset only after a strict step audit."""

    def __init__(self) -> None:
        self.expected_layers: tuple[int, ...] = ()
        self.optimizer_step = 0
        self.counters = ExactKDACounters()
        self.live: dict[ExactKDAInvocation, ExactKDAMemo] = {}
        self.completed_reports: list[dict[str, int]] = []
        # R28 allocates one contiguous packed-A slab per microbatch instead of
        # 24 independent ~40.6MiB blocks.  The slab is released when the last
        # KDA backward releases its memo, so current allocated memory remains low.
        self._packed_slab: torch.Tensor | None = None

    def configure(self, layer_indices: Sequence[int]) -> None:
        observed = tuple(int(value) for value in layer_indices)
        if observed != R20_KDA_LAYERS:
            raise RuntimeError(
                f"R20 exact KDA topology requires layers={R20_KDA_LAYERS}, got {observed}"
            )
        if self.expected_layers and self.expected_layers != observed:
            raise RuntimeError("R17 exact KDA topology cannot be reconfigured")
        self.expected_layers = observed

    def packed_memo_view(self, slot: int, like: torch.Tensor) -> torch.Tensor:
        slot = int(slot)
        if not 0 <= slot < len(self.expected_layers):
            raise RuntimeError(f"R28 packed memo slot out of range: {slot}")
        if self._packed_slab is None:
            if slot != 0:
                raise RuntimeError(
                    f"R28 packed memo slab must be created by layer slot 0, got {slot}"
                )
            self._packed_slab = torch.empty(
                (len(self.expected_layers),) + _R27_KDA_A_PACKED_SHAPE,
                device=like.device,
                dtype=like.dtype,
            )
        slab = self._packed_slab
        if slab.device != like.device or slab.dtype != like.dtype:
            raise RuntimeError(
                f"R28 packed memo slab device/dtype drift: {slab.device}/{slab.dtype} "
                f"vs {like.device}/{like.dtype}"
            )
        return slab[slot]

    def new_memo(self, layer_idx: int) -> ExactKDAMemo:
        if not self.expected_layers:
            raise RuntimeError("R17 exact KDA model topology was not configured")
        ordinal = self.counters.checkpoint_invocations
        expected_per_step = 24 * 64
        if ordinal >= expected_per_step:
            raise RuntimeError(
                "R17 exact KDA received more than 24*64 checkpoint invocations "
                f"before step audit (step={self.optimizer_step})"
            )
        microbatch, layer_ordinal = divmod(ordinal, len(self.expected_layers))
        if layer_ordinal == 0:
            if os.environ.get("KDA_STRICT_AUDIT", "0") == "1":
                self._audit_microbatch_prefix(microbatch)
            elif self.live:
                raise RuntimeError(
                    "exact KDA memo leaked across a microbatch boundary: "
                    f"step={self.optimizer_step} micro={microbatch} live={len(self.live)}"
                )
        if len(self.live) != layer_ordinal:
            raise RuntimeError(
                "R17 exact KDA memo lifetime leaked across a microbatch boundary "
                "or drifted within the 24-layer forward: "
                f"step={self.optimizer_step} micro={microbatch} "
                f"layer_ordinal={layer_ordinal} live={len(self.live)}"
            )
        expected_layer = self.expected_layers[layer_ordinal]
        if int(layer_idx) != expected_layer:
            raise RuntimeError(
                "R17 exact KDA layer order drifted: "
                f"step={self.optimizer_step} micro={microbatch} "
                f"expected_layer={expected_layer} observed_layer={layer_idx}"
            )
        identity = ExactKDAInvocation(
            optimizer_step=self.optimizer_step,
            microbatch=microbatch,
            layer_idx=int(layer_idx),
            invocation=ordinal,
        )
        if identity in self.live:
            raise RuntimeError(f"duplicate exact KDA memo identity: {identity}")
        memo = ExactKDAMemo(
            identity=identity,
            counters=self.counters,
            cache_enabled=(int(layer_idx) not in _R26_KDA_MEMO_RECOMPUTE_LAYERS),
            packed_slot=layer_ordinal,
        )
        self.live[identity] = memo
        self.counters.checkpoint_invocations += 1
        return memo

    def note_mla_mlp_checkpoint(self, layer_idx: int) -> None:
        """Count legacy MLA outer-checkpoint wrappers when explicitly enabled."""

        if not _R28_MLA_MLP_OUTER_CHECKPOINT:
            raise RuntimeError("R28 production unexpectedly invoked an MLA MLP checkpoint")
        ordinal = self.counters.mla_mlp_checkpoint_invocations
        expected_per_step = len(R20_MLA_MLP_CHECKPOINT_LAYERS) * 64
        if ordinal >= expected_per_step:
            raise RuntimeError(
                "R20 received more than 8*64 MLA MLP checkpoint invocations "
                f"before step audit (step={self.optimizer_step})"
            )
        microbatch, layer_ordinal = divmod(
            ordinal, len(R20_MLA_MLP_CHECKPOINT_LAYERS)
        )
        expected_layer = R20_MLA_MLP_CHECKPOINT_LAYERS[layer_ordinal]
        if int(layer_idx) != expected_layer:
            raise RuntimeError(
                "R20 MLA MLP checkpoint order drifted: "
                f"step={self.optimizer_step} micro={microbatch} "
                f"expected_layer={expected_layer} observed_layer={layer_idx}"
            )
        self.counters.mla_mlp_checkpoint_invocations += 1

    def _audit_microbatch_prefix(self, completed_microbatches: int) -> None:
        """Reject any counter drift before another microbatch can allocate memos."""

        per_layer = len(self.expected_layers) * int(completed_microbatches)
        recompute_per_micro = len(_R26_KDA_MEMO_RECOMPUTE_LAYERS)
        cached_per_micro = len(self.expected_layers) - recompute_per_micro
        values = {
            "microbatch_prefix_audits": self.counters.microbatch_prefix_audits,
            "checkpoint_invocations": self.counters.checkpoint_invocations,
            "context_closures_claimed": self.counters.context_closures_claimed,
            "core_compute": self.counters.core_compute,
            "core_cache_hit": self.counters.core_cache_hit,
            "core_recompute": self.counters.core_recompute,
            "core_internal_backward_replay": self.counters.core_internal_backward_replay,
            "backward_forward_ctx": self.counters.backward_forward_ctx,
            "backward_recompute_ctx": self.counters.backward_recompute_ctx,
            "releases": self.counters.releases,
            "o_compute": self.counters.o_compute,
            "qkv_compute": self.counters.qkv_compute,
            "scoped_route_calls": self.counters.scoped_route_calls,
            "unscoped_original_calls": self.counters.unscoped_original_calls,
            "mla_mlp_checkpoint_invocations": (
                self.counters.mla_mlp_checkpoint_invocations
            ),
            "mla_mlp_original": self.counters.mla_mlp_original,
            "mla_mlp_replay": self.counters.mla_mlp_replay,
            "mla_mlp_backward": self.counters.mla_mlp_backward,
            "mla_mlp_compute": self.counters.mla_mlp_compute,
            "kda_mlp_compute": self.counters.kda_mlp_compute,
            "kda_mlp_backward": self.counters.kda_mlp_backward,
            "live_memos": len(self.live),
        }
        required_equal = {
            "microbatch_prefix_audits": int(completed_microbatches),
            "checkpoint_invocations": per_layer,
            "context_closures_claimed": per_layer,
            "core_compute": per_layer,
            "core_cache_hit": cached_per_micro * int(completed_microbatches),
            "core_recompute": recompute_per_micro * int(completed_microbatches),
            "core_internal_backward_replay": per_layer,
            "backward_forward_ctx": per_layer,
            "backward_recompute_ctx": 0,
            "releases": per_layer,
            "o_compute": (2 if _R26_RECOMPUTE_KDA_O_INPUT else 1) * per_layer,
            "qkv_compute": 2 * per_layer,
            "scoped_route_calls": 2 * per_layer,
            "unscoped_original_calls": int(completed_microbatches),
            "mla_mlp_checkpoint_invocations": (
                len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
                if _R28_MLA_MLP_OUTER_CHECKPOINT else 0
            ),
            "mla_mlp_original": (
                len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
            ),
            "mla_mlp_replay": (
                len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
                if _R28_MLA_MLP_OUTER_CHECKPOINT else 0
            ),
            "mla_mlp_backward": (
                len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
            ),
            "mla_mlp_compute": (
                (2 if _R28_MLA_MLP_OUTER_CHECKPOINT else 1)
                * len(R20_MLA_MLP_CHECKPOINT_LAYERS)
                * int(completed_microbatches)
            ),
            "kda_mlp_compute": len(R20_KDA_LAYERS) * int(completed_microbatches),
            "kda_mlp_backward": len(R20_KDA_LAYERS) * int(completed_microbatches),
            "live_memos": 0,
        }
        bad = {
            key: (values[key], wanted)
            for key, wanted in required_equal.items()
            if values[key] != wanted
        }
        if bad:
            raise RuntimeError(
                "R17 exact KDA microbatch-prefix audit failed before allocation: "
                f"completed_microbatches={completed_microbatches} bad={bad}; all={values}"
            )
        self.counters.microbatch_prefix_audits += 1

    def note_release(self, memo: ExactKDAMemo) -> None:
        owned = self.live.pop(memo.identity, None)
        if owned is not memo:
            raise RuntimeError(f"unknown exact KDA memo release: {memo.identity}")
        if not self.live:
            # Every memo cleared its view before note_release().  Dropping the slab
            # now returns one large block to the caching allocator for exact reuse
            # by the next microbatch instead of leaving 24 size-class fragments.
            self._packed_slab = None

    def audit_step(self) -> dict[str, int]:
        # Production path only commits the step ledger.  Strict invocation/count
        # qualification is opt-in because the local memo lifecycle checks already
        # protect correctness and the exhaustive counter audit is debug machinery.
        if os.environ.get("KDA_STRICT_AUDIT", "0") != "1":
            if self.live:
                raise RuntimeError(
                    f"cannot commit optimizer step with live exact-KDA memos: {len(self.live)}"
                )
            values = {
                "optimizer_step": int(self.optimizer_step),
                "live_memos": 0,
            }
            self.optimizer_step += 1
            self.counters = ExactKDACounters()
            return values

        _audit_whitelisted_norms()
        expected = 24 * 64
        recompute_expected = len(_R26_KDA_MEMO_RECOMPUTE_LAYERS) * 64
        cache_hit_expected = expected - recompute_expected
        values = {
            "optimizer_step": self.optimizer_step,
            "checkpoint_invocations": self.counters.checkpoint_invocations,
            "microbatch_prefix_audits": self.counters.microbatch_prefix_audits,
            "context_closures_claimed": self.counters.context_closures_claimed,
            "core_compute": self.counters.core_compute,
            "core_cache_hit": self.counters.core_cache_hit,
            "core_recompute": self.counters.core_recompute,
            "core_internal_backward_replay": self.counters.core_internal_backward_replay,
            "backward_forward_ctx": self.counters.backward_forward_ctx,
            "backward_recompute_ctx": self.counters.backward_recompute_ctx,
            "releases": self.counters.releases,
            "scoped_route_calls": self.counters.scoped_route_calls,
            "unscoped_original_calls": self.counters.unscoped_original_calls,
            "live_memos": len(self.live),
            "qkv_compute": self.counters.qkv_compute,
            "o_compute": self.counters.o_compute,
            "mla_mlp_checkpoint_invocations": (
                self.counters.mla_mlp_checkpoint_invocations
            ),
            "mla_mlp_original": self.counters.mla_mlp_original,
            "mla_mlp_replay": self.counters.mla_mlp_replay,
            "mla_mlp_backward": self.counters.mla_mlp_backward,
            "mla_mlp_compute": self.counters.mla_mlp_compute,
            "kda_mlp_compute": self.counters.kda_mlp_compute,
            "kda_mlp_backward": self.counters.kda_mlp_backward,
        }
        required_equal = {
            "checkpoint_invocations": expected,
            "microbatch_prefix_audits": 64,
            "context_closures_claimed": expected,
            "core_compute": expected,
            "core_cache_hit": cache_hit_expected,
            "core_recompute": recompute_expected,
            "core_internal_backward_replay": expected,
            "backward_forward_ctx": expected,
            "backward_recompute_ctx": 0,
            "releases": expected,
            "scoped_route_calls": 2 * expected,
            "live_memos": 0,
            "qkv_compute": 2 * expected,
            "o_compute": (2 if _R26_RECOMPUTE_KDA_O_INPUT else 1) * expected,
            "unscoped_original_calls": 64,
            "mla_mlp_checkpoint_invocations": (8 * 64 if _R28_MLA_MLP_OUTER_CHECKPOINT else 0),
            "mla_mlp_original": 8 * 64,
            "mla_mlp_replay": (8 * 64 if _R28_MLA_MLP_OUTER_CHECKPOINT else 0),
            "mla_mlp_backward": 8 * 64,
            "mla_mlp_compute": (2 if _R28_MLA_MLP_OUTER_CHECKPOINT else 1) * 8 * 64,
            "kda_mlp_compute": 24 * 64,
            "kda_mlp_backward": 24 * 64,
        }
        bad = {
            key: (values[key], wanted)
            for key, wanted in required_equal.items()
            if values[key] != wanted
        }
        if bad:
            raise RuntimeError(f"R17 exact KDA step audit failed: {bad}; all={values}")
        long_train = os.environ.get("LONG_TRAIN", "0") == "1"
        self.completed_reports.append(values)
        if long_train and len(self.completed_reports) > 128:
            self.completed_reports[:] = self.completed_reports[-128:]
        next_tracker_step = self.optimizer_step + 1
        audit_log_interval = max(1, int(os.environ.get(
            "R22_AUDIT_LOG_INTERVAL", "16" if long_train else "1"
        )))
        if (
            not long_train
            or next_tracker_step == 1
            or next_tracker_step % audit_log_interval == 0
        ):
            print(
                "R20 exact+MLA-MLP step audit passed | "
                f"step={next_tracker_step} store/hit/recompute/release="
                f"{expected}/{cache_hit_expected}/{recompute_expected}/{expected} "
                f"mla_ckpt/original/replay/backward="
                f"{512 if _R28_MLA_MLP_OUTER_CHECKPOINT else 0}/512/"
                f"{512 if _R28_MLA_MLP_OUTER_CHECKPOINT else 0}/512 "
                f"mla_forward={(1024 if _R28_MLA_MLP_OUTER_CHECKPOINT else 512)} "
                "kda_forward/backward=1536/1536 "
                f"unscoped_original={values['unscoped_original_calls']} "
                f"micro_prefix={values['microbatch_prefix_audits']} live=0"
            )
        self.optimizer_step += 1
        self.counters = ExactKDACounters()
        return values


_TRACKER = _ExactStepTracker()
_WHITELISTED_TE_RMSNORMS: tuple[torch.nn.Module, ...] = ()


def _contains_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(key) or _contains_tensor(item) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return any(_contains_tensor(item) for item in value)
    return False


def _require_inert_te_rmsnorm(
    norm: torch.nn.Module, layer_idx: int, *, require_reset: bool = False
) -> None:
    if int(norm.num_quantizers("forward")) != 0 or int(norm.num_quantizers("backward")) != 0:
        raise RuntimeError(f"R17 TE RMSNorm exposes quantizers at layer {layer_idx}")
    if norm.get_input_quantizer() is not None or norm.get_grad_output_quantizer() is not None:
        raise RuntimeError(f"R17 standalone TE RMSNorm is connected to a fuser at layer {layer_idx}")
    if (
        int(getattr(norm, "dim", -1)) != 1280
        or tuple(norm.weight.shape) != (1280,)
        or float(getattr(norm, "eps", -1.0)) != 1e-5
        or bool(getattr(norm, "zero_centered_gamma", False))
    ):
        raise RuntimeError(f"R17 TE RMSNorm shape/epsilon/gamma drifted at layer {layer_idx}")
    fp8_metas = getattr(norm, "_fp8_metas", None)
    quantizers = getattr(norm, "_quantizers", None)
    allowed_metas = (None, {"forward": None, "backward": None})
    allowed_quantizers = (None, {"forward": [], "backward": []})
    if fp8_metas not in allowed_metas or quantizers not in allowed_quantizers:
        raise RuntimeError(
            "R17 whitelisted TE RMSNorm acquired active FP8 state: "
            f"layer={layer_idx} metas={fp8_metas!r} quantizers={quantizers!r}"
        )
    if _contains_tensor(fp8_metas) or _contains_tensor(quantizers):
        raise RuntimeError(f"R17 TE RMSNorm owns FP8 tensor/scale/amax state at layer {layer_idx}")
    if require_reset and (fp8_metas is not None or quantizers is not None):
        raise RuntimeError(
            f"R17 TE RMSNorm FP8 containers were not reset after step at layer {layer_idx}"
        )


def _audit_whitelisted_norms() -> None:
    if len(_WHITELISTED_TE_RMSNORMS) != 24:
        raise RuntimeError("R17 TE RMSNorm whitelist is incomplete")
    for layer_idx, norm in enumerate(_WHITELISTED_TE_RMSNORMS):
        _require_inert_te_rmsnorm(norm, layer_idx, require_reset=True)


@dataclass(frozen=True)
class _ExactScope:
    memo: ExactKDAMemo
    phase: Literal["forward", "recompute"]


_ACTIVE_SCOPE: contextvars.ContextVar[_ExactScope | None] = contextvars.ContextVar(
    "r16_exact_kda_scope", default=None
)

# Native non-reentrant checkpointing needs an explicit replay marker because
# Transformer Engine's FP8 recompute flag is intentionally inactive in the
# R26 BF16+NVFP4 production recipe.  This context is only true while PyTorch is
# replaying an activation-checkpointed region.
_R26_NATIVE_CHECKPOINT_REPLAY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "r26_native_checkpoint_replay", default=False
)


@contextlib.contextmanager
def _r26_native_checkpoint_phase(recompute: bool, kda_context=None) -> Iterator[None]:
    token = _R26_NATIVE_CHECKPOINT_REPLAY.set(bool(recompute))
    try:
        with kda_context if kda_context is not None else contextlib.nullcontext():
            yield
    finally:
        _R26_NATIVE_CHECKPOINT_REPLAY.reset(token)


def _r26_native_checkpoint_context_fn() -> tuple[Any, Any]:
    from fla.ops.kda.replay_cache import checkpoint_replay_contexts
    original, replay = checkpoint_replay_contexts()
    return (
        _r26_native_checkpoint_phase(False, original),
        _r26_native_checkpoint_phase(True, replay),
    )


@contextlib.contextmanager
def _checkpoint_scope(
    memo: ExactKDAMemo, phase: Literal["forward", "recompute"]
) -> Iterator[None]:
    if memo.state == "released":
        raise RuntimeError(f"cannot enter a released exact KDA memo: {memo.identity}")
    if _ACTIVE_SCOPE.get() is not None:
        raise RuntimeError("nested exact KDA checkpoint scopes are forbidden")
    scope = _ExactScope(memo=memo, phase=phase)
    token = _ACTIVE_SCOPE.set(scope)
    try:
        yield
    finally:
        if _ACTIVE_SCOPE.get() is not scope:
            raise RuntimeError("exact KDA checkpoint scope was corrupted")
        _ACTIVE_SCOPE.reset(token)


def make_checkpoint_context_fn(memo: ExactKDAMemo) -> Callable[[], tuple[Any, Any]]:
    """Return a single-use context factory carrying one invocation's memo."""

    claimed = False

    def context_fn() -> tuple[Any, Any]:
        nonlocal claimed
        if claimed:
            raise RuntimeError("exact KDA checkpoint context closure cannot be reused")
        claimed = True
        memo.counters.context_closures_claimed += 1
        return (
            _checkpoint_scope(memo, "forward"),
            _checkpoint_scope(memo, "recompute"),
        )

    return context_fn


def _require_production_contract(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    disable_recompute: bool,
    return_intermediate_states: bool,
    cp_context: Any,
    state_v_first: bool,
    chunk_size: int,
    use_qk_l2norm_in_kernel: bool,
    q_rstd_precomputed: torch.Tensor | None,
    k_rstd_precomputed: torch.Tensor | None,
) -> None:
    expected_q = (1, 16384, 20, 128)
    if tuple(q.shape) != expected_q or tuple(k.shape) != expected_q:
        raise RuntimeError(f"R17 exact full requires q/k={expected_q}")
    if tuple(v.shape) != expected_q or tuple(g.shape) != expected_q:
        raise RuntimeError(f"R17 exact full requires v/g={expected_q}")
    if tuple(beta.shape) != (1, 16384, 20):
        raise RuntimeError("R17 exact full requires beta=[1,16384,20]")
    if any(t.dtype != torch.bfloat16 or not t.is_cuda for t in (q, k, v, g, beta)):
        raise RuntimeError("R17 exact full requires CUDA BF16 inputs")
    if initial_state is not None or output_final_state:
        raise RuntimeError("R17 exact full forbids recurrent/final state")
    if cu_seqlens is not None or cu_seqlens_cpu is not None or cp_context is not None:
        raise RuntimeError("R17 exact full forbids varlen/context parallelism")
    if disable_recompute:
        raise RuntimeError("R17 exact full requires FLA internal replay")
    if return_intermediate_states or state_v_first:
        raise RuntimeError("R17 exact full forbids inference/V-first modes")
    if int(chunk_size) != 64:
        raise RuntimeError("R17 exact full requires chunk_size=64")
    if use_qk_l2norm_in_kernel:
        raise RuntimeError(
            "R17 exact full requires fused frontend Q/K normalization"
        )
    if q_rstd_precomputed is None or k_rstd_precomputed is None:
        raise RuntimeError(
            "R17 exact full requires both precomputed Q/K reciprocal norms"
        )
    expected_rstd = (1, 16384, 20)
    for name, tensor in (
        ("q_rstd_precomputed", q_rstd_precomputed),
        ("k_rstd_precomputed", k_rstd_precomputed),
    ):
        if (
            tuple(tensor.shape) != expected_rstd
            or tensor.dtype != torch.float32
            or not tensor.is_cuda
        ):
            raise RuntimeError(
                f"R17 exact full requires CUDA FP32 {name}={expected_rstd}, "
                f"got shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                f"device={tensor.device}"
            )


def _r26_run_chunk_kda_fwd(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_input: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    use_gate_in_kernel: bool,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
):
    return chunk_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g_input,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=False,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=64,
        disable_recompute=False,
        return_intermediate_states=False,
        cp_context=None,
        state_v_first=False,
    )


class ExactMemoChunkKDAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        chunk_size: int = 64,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        cp_context: Any = None,
        q_rstd_precomputed: torch.Tensor | None = None,
        k_rstd_precomputed: torch.Tensor | None = None,
    ):
        scope = _ACTIVE_SCOPE.get()
        if scope is None:
            raise RuntimeError(
                "exact KDA core called outside its bound checkpoint scope: "
                "memo_bound=False, phase='unbound'"
            )
        memo, phase = scope.memo, scope.phase
        _require_production_contract(
            q,
            k,
            v,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            cp_context=cp_context,
            state_v_first=state_v_first,
            chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            q_rstd_precomputed=q_rstd_precomputed,
            k_rstd_precomputed=k_rstd_precomputed,
        )

        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        elif q_rstd_precomputed is not None:
            q_rstd, k_rstd = q_rstd_precomputed, k_rstd_precomputed

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(
                beta_raw, scale=2.0 if allow_neg_eigval else 1.0
            )
        g_input = g

        if phase == "forward":
            (
                o,
                final_state,
                g_cumsum,
                Aqk,
                Akk,
                w,
                u,
                qg,
                kg,
                v_new,
                h,
                initial_state,
            ) = _r26_run_chunk_kda_fwd(
                q=q,
                k=k,
                v=v,
                g_input=g_input,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
            )
            if final_state is not None:
                raise RuntimeError("exact KDA core unexpectedly produced final_state")
            memo.counters.core_compute += 1
            if memo.cache_enabled:
                memo.store(o, Aqk, Akk)
            else:
                # Diagnostic-only fallback.  R27 production configures no
                # uncached layers; this path exists only for explicit A/B.
                memo.mark_uncached_forward()
        elif memo.cache_enabled:
            o = memo.claim_replay()
            Aqk = Akk = None
            final_state = None
            # FLA backward deliberately reconstructs g_cumsum, W/U/Qg/Kg,
            # v_new and h from exact replayed inputs plus cached Aqk/Akk.
            g_cumsum = w = u = qg = kg = v_new = h = None
            memo.counters.core_cache_hit += 1
        else:
            (
                o,
                final_state,
                g_cumsum,
                Aqk,
                Akk,
                w,
                u,
                qg,
                kg,
                v_new,
                h,
                initial_state,
            ) = _r26_run_chunk_kda_fwd(
                q=q,
                k=k,
                v=v,
                g_input=g_input,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
            )
            if final_state is not None:
                raise RuntimeError("R27 KDA replay unexpectedly produced final_state")
            memo.claim_recompute(Aqk, Akk)
            Aqk = Akk = None
            memo.counters.core_recompute += 1
            # Do not retain the large internal state in the replay ctx.  Aqk/Akk
            # are restored just-in-time for the original backward; the ordinary
            # FLA backward reconstructs the remaining intermediates.
            g_cumsum = w = u = qg = kg = v_new = h = None

        # R27 never pins the full 64x64 Aqk/Akk matrices in an autograd ctx.
        # The forward memo owns only the losslessly packed lower triangles; one
        # shared full-size scratch is materialized immediately before backward.
        if phase == "forward":
            Aqk = Akk = None

        ctx.memo = memo
        ctx.phase = phase
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            g_input,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            cu_seqlens,
            None,
        )
        ctx.chunk_size = 64
        ctx.safe_gate = safe_gate
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_precomputed_qk_l2norm = q_rstd_precomputed is not None
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.disable_recompute = False
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx: Any, do: torch.Tensor, dht: torch.Tensor):
        memo: ExactKDAMemo = ctx.memo
        phase = ctx.phase
        if memo.backward_count != 0:
            raise RuntimeError(f"exact KDA memo backward executed more than once: {memo.identity}")
        memo.backward_count = 1
        if phase == "forward":
            memo.counters.backward_forward_ctx += 1
        else:
            memo.counters.backward_recompute_ctx += 1
        # PyTorch's non-reentrant checkpoint keeps the original autograd graph.
        # Accessing its saved tensors triggers replay and fills the holder, so
        # the actual custom backward must belong to the original forward ctx.
        try:
            if phase != "forward":
                raise RuntimeError(
                    f"unexpected exact KDA backward ctx phase={phase!r}; "
                    "the measured non-reentrant lifecycle requires 'forward'"
                )
            (
                q,
                q_rstd,
                k,
                k_rstd,
                v,
                g_cumsum,
                g_input,
                beta_raw,
                beta,
                A_log,
                dt_bias,
                Aqk,
                Akk,
                w,
                u,
                qg,
                kg,
                v_new,
                h,
                initial_state,
                cu_seqlens,
                chunk_indices,
            ) = ctx.saved_tensors
            if memo.state != "replayed":
                raise RuntimeError(
                    "exact KDA backward began without completed checkpoint replay: "
                    f"state={memo.state} identity={memo.identity}"
                )
            if memo.cache_enabled:
                if memo.cache_hit_count != 1 or memo.replay_compute_count != 0:
                    raise RuntimeError(
                        f"cached KDA replay accounting drifted: {memo.identity}"
                    )
                memo.require_owned()
            else:
                if memo.replay_compute_count != 1 or memo.cache_hit_count != 0:
                    raise RuntimeError(
                        f"uncached KDA replay accounting drifted: {memo.identity}"
                    )
            Aqk, Akk = memo.materialize_matrices()
            dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_bwd(
                q=q,
                k=k,
                v=v,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                scale=ctx.scale,
                initial_state=initial_state,
                do=do,
                dht=dht,
                g=g_cumsum,
                g_org=g_input if ctx.use_gate_in_kernel else None,
                state_v_first=False,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=64,
                safe_gate=ctx.safe_gate,
                lower_bound=ctx.lower_bound,
                use_gate_in_kernel=ctx.use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
                disable_recompute=False,
                cp_context=None,
                w=w,
                u=u,
                qg=qg,
                kg=kg,
                v_new=v_new,
                h=h,
            )
            memo.counters.core_internal_backward_replay += 1
            if memo.cache_enabled:
                memo.require_owned()
            if ctx.use_qk_l2norm_in_kernel or ctx.use_precomputed_qk_l2norm:
                dq = l2norm_bwd(q, q_rstd, dq)
                dk = l2norm_bwd(k, k_rstd, dk)
            if ctx.use_beta_sigmoid_in_kernel:
                db = fused_beta_sigmoid_bwd(
                    beta_raw, db, scale=2.0 if ctx.allow_neg_eigval else 1.0
                )
            result = (
                dq.to(q),
                dk.to(k),
                dv.to(v),
                dg.to(g_input),
                db.to(beta_raw),
                dA,
                dbias,
                None,
                dh0,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            return result
        finally:
            # Release whichever ctx actually executes backward.  Never tie the
            # release to phase='recompute': replay is normally early-stopped.
            try:
                if memo.state == "replayed":
                    memo.release()
            finally:
                ctx.memo = None


@torch.compiler.disable
def exact_memo_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    cp_context: Any = None,
    q_rstd_precomputed: torch.Tensor | None = None,
    k_rstd_precomputed: torch.Tensor | None = None,
    **kwargs: Any,
):
    if kwargs.get("transpose_state_layout") is not None:
        raise RuntimeError("deprecated transpose_state_layout is forbidden in R17")
    chunk_size = int(kwargs.pop("chunk_size", 64))
    A_log = kwargs.pop("A_log", None)
    dt_bias = kwargs.pop("dt_bias", None)
    if kwargs:
        raise RuntimeError(f"unsupported exact KDA R17 kwargs: {sorted(kwargs)}")
    if use_gate_in_kernel and A_log is None:
        raise RuntimeError("A_log is required for fused KDA gate activation")
    if scale is None:
        scale = int(q.shape[-1]) ** -0.5
    return ExactMemoChunkKDAFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        safe_gate,
        lower_bound,
        chunk_size,
        disable_recompute,
        return_intermediate_states,
        cp_context,
        q_rstd_precomputed,
        k_rstd_precomputed,
    )


_ORIGINAL_CHUNK_KDA: Callable[..., Any] | None = None


# =============================================================================
# Logical-context KDA A-memo
# =============================================================================
# Logical chunks run KDA with a carried recurrent state, so they bypass the
# fixed-contract R20 memo above.  This memo keeps the lossless packed Aqk/Akk
# triangles from the original forward; checkpoint replay rebuilds only
# g_cumsum/W/U/h/o from them (skipping the intra token-parallel and fused
# inter+solve kernels) and hands that payload to the original backward, so
# the backward itself still performs no internal reconstruction.
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h as _logical_fwd_h
from fla.ops.gla.chunk import chunk_gla_fwd_o_gk as _logical_gla_fwd_o_gk
from fla.ops.kda.gate import kda_gate_chunk_cumsum as _logical_kda_gate_chunk_cumsum
from fla.ops.kda.wy_fast import recompute_w_u_fwd as _logical_recompute_w_u_fwd
from fla.ops.utils.constant import RCP_LN2 as _LOGICAL_RCP_LN2

_LOGICAL_KDA_MEMO_SCOPE: contextvars.ContextVar = contextvars.ContextVar(
    "logical_kda_a_memo_scope", default=None
)


class _LogicalKDAMemo:
    """One checkpointed logical KDA invocation."""

    __slots__ = ("a_packed", "payload", "stores", "replays", "backwards")

    def __init__(self) -> None:
        self.a_packed: torch.Tensor | None = None
        self.payload: tuple[torch.Tensor, ...] | None = None
        self.stores = 0
        self.replays = 0
        self.backwards = 0


@contextlib.contextmanager
def _logical_kda_memo_phase(memo: _LogicalKDAMemo, phase: str) -> Iterator[None]:
    token = _LOGICAL_KDA_MEMO_SCOPE.set((memo, phase))
    try:
        yield
    finally:
        _LOGICAL_KDA_MEMO_SCOPE.reset(token)


def _logical_kda_a_memo_supported(q: torch.Tensor) -> bool:
    return (
        _KDA_LOGICAL_A_MEMO
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and tuple(q.shape) == (1, _R27_KDA_T, _R27_KDA_H, 128)
    )


def _logical_unpack_kda_triangles(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Fresh buffers: the replay payload lives until this layer's backward.
    aqk = torch.empty(_R27_KDA_A_FULL_SHAPE, device=packed.device, dtype=packed.dtype)
    akk = torch.empty_like(aqk)
    _r27_unpack_kda_tri_pair_kernel[(_R27_KDA_NT, _R27_KDA_H)](packed, aqk, akk, num_warps=8)
    return aqk, akk


def _kda_safe_gate_settings() -> tuple[bool, float | None]:
    """Env-derived safe-gate settings, read at call time (production defaults are
    force-assigned at import; the memo functions must observe the same values)."""
    enabled = os.environ.get("KDA_SAFE_GATE", "0") == "1"
    return enabled, (float(os.environ.get("KDA_GATE_LOWER_BOUND", "-5")) if enabled else None)


class _LogicalAMemoChunkKDAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None,
        use_qk_l2norm_in_kernel: bool,
        q_rstd_precomputed: torch.Tensor | None,
        k_rstd_precomputed: torch.Tensor | None,
    ):
        scope = _LOGICAL_KDA_MEMO_SCOPE.get()
        if scope is None:
            raise RuntimeError("logical KDA A-memo was called outside its checkpoint scope")
        memo, phase = scope
        q_rstd = k_rstd = None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        elif q_rstd_precomputed is not None:
            q_rstd, k_rstd = q_rstd_precomputed, k_rstd_precomputed
        beta_raw = beta
        beta = fused_beta_sigmoid(beta_raw, scale=1.0)
        g_input = g

        if phase == "forward":
            if memo.stores or memo.a_packed is not None:
                raise RuntimeError("logical KDA A-memo stored more than once")
            (o, final_state, _, Aqk, Akk, _, _, _, _, _, _, initial_state) = chunk_kda_fwd(
                q=q,
                k=k,
                v=v,
                g=g_input,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=None,
                cu_seqlens_cpu=None,
                chunk_indices=None,
                safe_gate=_kda_safe_gate_settings()[0],
                lower_bound=_kda_safe_gate_settings()[1],
                use_gate_in_kernel=True,
                A_log=A_log,
                dt_bias=dt_bias,
                chunk_size=64,
                disable_recompute=False,
                return_intermediate_states=False,
                cp_context=None,
                state_v_first=False,
            )
            memo.a_packed = _r27_pack_kda_triangles(Aqk, Akk)
            memo.stores += 1
            del Aqk, Akk
        elif phase == "recompute":
            if memo.a_packed is None or memo.replays:
                raise RuntimeError(
                    f"logical KDA A-memo replay without a stored memo: "
                    f"stores={memo.stores} replays={memo.replays}"
                )
            Aqk, Akk = _logical_unpack_kda_triangles(memo.a_packed)
            memo.a_packed = None
            # Same kernels/arguments as chunk_kda_fwd(disable_recompute=True),
            # with the intra/solve stage replaced by the memoized matrices.
            g_cumsum = _logical_kda_gate_chunk_cumsum(
                g=g_input,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=_LOGICAL_RCP_LN2,
                chunk_size=64,
                cu_seqlens=None,
                chunk_indices=None,
                lower_bound=_kda_safe_gate_settings()[1],
            )
            w, u, qg, kg = _logical_recompute_w_u_fwd(
                k=k,
                v=v,
                beta=beta,
                A=Akk,
                q=q,
                gk=g_cumsum,
                cu_seqlens=None,
                chunk_indices=None,
            )
            h, v_new, final_state = _logical_fwd_h(
                k=kg,
                w=w,
                u=u,
                gk=g_cumsum,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=None,
                cu_seqlens_cpu=None,
                chunk_indices=None,
                chunk_size=64,
                state_v_first=False,
            )
            o = _logical_gla_fwd_o_gk(
                q=q,
                v=v_new,
                g=g_cumsum,
                A=Aqk,
                h=h,
                scale=scale,
                cu_seqlens=None,
                chunk_size=64,
                chunk_indices=None,
                state_v_first=False,
            )
            memo.payload = (g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h)
            memo.replays += 1
        else:
            raise RuntimeError(f"unknown logical KDA A-memo phase {phase!r}")

        # Identical save metadata in both phases keeps checkpoint early-stop exact.
        ctx.save_for_backward(
            q, q_rstd, k, k_rstd, v, g_input, beta_raw, beta, A_log, dt_bias, initial_state
        )
        # Only the original node owns the memo; the replay node is discarded.
        ctx.memo = memo if phase == "forward" else None
        ctx.scale = scale
        ctx.use_l2norm = bool(use_qk_l2norm_in_kernel or q_rstd_precomputed is not None)
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx: Any, do: torch.Tensor, dht: torch.Tensor):
        memo = ctx.memo
        if memo is None:
            raise RuntimeError("logical KDA A-memo backward reached a replay ctx")
        try:
            # Unpacking triggers the checkpoint replay that fills memo.payload.
            (q, q_rstd, k, k_rstd, v, g_input, beta_raw, beta, A_log, dt_bias,
             initial_state) = ctx.saved_tensors
            payload, memo.payload = memo.payload, None
            if payload is None:
                raise RuntimeError("logical KDA A-memo backward found no replay payload")
            memo.backwards += 1
            g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h = payload
            del payload
            dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_bwd(
                q=q,
                k=k,
                v=v,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                scale=ctx.scale,
                initial_state=initial_state,
                do=do,
                dht=dht,
                g=g_cumsum,
                g_org=g_input,
                state_v_first=False,
                cu_seqlens=None,
                chunk_indices=None,
                chunk_size=64,
                safe_gate=_kda_safe_gate_settings()[0],
                lower_bound=_kda_safe_gate_settings()[1],
                use_gate_in_kernel=True,
                A_log=A_log,
                dt_bias=dt_bias,
                disable_recompute=True,
                cp_context=None,
                w=w,
                u=u,
                qg=qg,
                kg=kg,
                v_new=v_new,
                h=h,
            )
            del g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h
            if ctx.use_l2norm:
                dq = l2norm_bwd(q, q_rstd, dq)
                dk = l2norm_bwd(k, k_rstd, dk)
            db = fused_beta_sigmoid_bwd(beta_raw, db, scale=1.0)
            return (dq.to(q), dk.to(k), dv.to(v), dg.to(g_input), db.to(beta_raw), dA, dbias,
                    None, dh0, None, None, None)
        finally:
            memo.payload = None
            memo.a_packed = None
            ctx.memo = None


@contextlib.contextmanager
def _nested_checkpoint_contexts(outer: Any, inner: Any) -> Iterator[None]:
    with outer, inner:
        yield


def logical_kda_activation_checkpoint(fn: Callable[..., Any], x: torch.Tensor):
    """Production logical KDA checkpoint: Loop2/R26 replay contexts plus A-memo scope."""
    if (
        not _KDA_LOGICAL_A_MEMO
        or CHECKPOINT_USE_REENTRANT
        or (USE_TE and TE_FP8_RUNTIME_ENABLED)
    ):
        return activation_checkpoint(fn, x)
    memo = _LogicalKDAMemo()
    base_context_fn = _loop_checkpoint_context_fn()

    def context_fn():
        original, replay = base_context_fn()
        return (
            _nested_checkpoint_contexts(original, _logical_kda_memo_phase(memo, "forward")),
            _nested_checkpoint_contexts(replay, _logical_kda_memo_phase(memo, "recompute")),
        )

    kwargs = {
        "use_reentrant": False,
        "preserve_rng_state": CHECKPOINT_PRESERVE_RNG_STATE,
        "context_fn": context_fn,
    }
    if CHECKPOINT_DETERMINISM_CHECK in ("default", "none"):
        kwargs["determinism_check"] = CHECKPOINT_DETERMINISM_CHECK
    else:
        raise RuntimeError("CHECKPOINT_DETERMINISM_CHECK must be one of: default, none")
    return checkpoint.checkpoint(fn, x, **kwargs)


def _install_forward_counter(module: torch.nn.Module, field: str) -> None:
    marker = getattr(module, "_r17_exact_forward_counter", None)
    if marker is not None:
        if marker != field:
            raise RuntimeError("R17 module forward counter marker was corrupted")
        return
    original = module.forward

    def counted(_self: torch.nn.Module, *args: Any, **kwargs: Any):
        counters = _TRACKER.counters
        setattr(counters, field, int(getattr(counters, field)) + 1)
        return original(*args, **kwargs)

    module.forward = types.MethodType(counted, module)
    module._r17_exact_forward_counter = field  # type: ignore[attr-defined]


def _install_mlp_observers(module: torch.nn.Module, *, kind: Literal["kda", "mla"]) -> None:
    """Observe native/TE checkpoint replay and custom-FP4 backward exactly once."""

    marker = getattr(module, "_r20_mlp_observer_kind", None)
    if marker is not None:
        if marker != kind:
            raise RuntimeError("R20 MLP observer marker was corrupted")
        return
    from transformer_engine.pytorch.distributed import (
        in_fp8_activation_recompute_phase,
    )

    original = module.forward

    def counted(_self: torch.nn.Module, *args: Any, **kwargs: Any):
        counters = _TRACKER.counters
        # R26 normally runs BF16+NVFP4 with TE FP8 disabled, so the eight MLA
        # MLP residuals replay through native torch non-reentrant checkpointing.
        # Keep the old TE phase detector only for explicit FP8 A/B runs.
        replay = bool(_R26_NATIVE_CHECKPOINT_REPLAY.get())
        if USE_TE and TE_FP8_RUNTIME_ENABLED:
            replay = replay or bool(in_fp8_activation_recompute_phase())
        if kind == "mla":
            counters.mla_mlp_compute += 1
            if replay:
                counters.mla_mlp_replay += 1
            else:
                counters.mla_mlp_original += 1
        else:
            if replay:
                raise RuntimeError("R20 KDA MLP entered checkpoint-recompute phase")
            counters.kda_mlp_compute += 1
        return original(*args, **kwargs)

    def backward_observer() -> None:
        counters = _TRACKER.counters
        if kind == "mla":
            counters.mla_mlp_backward += 1
        else:
            counters.kda_mlp_backward += 1

    module.forward = types.MethodType(counted, module)
    module._r20_mlp_backward_observer = backward_observer  # type: ignore[attr-defined]
    module._r20_mlp_observer_kind = kind  # type: ignore[attr-defined]


def install_r20_scoped_chunk_kda(
    original_chunk_kda: Callable[..., Any],
) -> Callable[..., Any]:
    """Return the only allowed global wrapper: scoped exact, unscoped original."""

    global _ORIGINAL_CHUNK_KDA
    if _ORIGINAL_CHUNK_KDA is not None:
        raise RuntimeError("R17 scoped chunk_kda wrapper was installed more than once")
    if not callable(original_chunk_kda):
        raise RuntimeError("R17 requires a callable frozen FLA chunk_kda")
    _ORIGINAL_CHUNK_KDA = original_chunk_kda

    @functools.wraps(original_chunk_kda)
    def routed(*args: Any, **kwargs: Any):
        scope = _ACTIVE_SCOPE.get()
        if scope is None:
            _TRACKER.counters.unscoped_original_calls += 1
            return original_chunk_kda(*args, **kwargs)
        if scope.memo.counters is not _TRACKER.counters:
            raise RuntimeError(
                "R17 exact KDA scope belongs to a completed optimizer step"
            )
        _TRACKER.counters.scoped_route_calls += 1
        return exact_memo_chunk_kda(*args, **kwargs)

    routed._r17_exact_scoped_router = True  # type: ignore[attr-defined]
    routed._r17_original_chunk_kda = original_chunk_kda  # type: ignore[attr-defined]
    return routed


def configure_r20_exact_mla8_model(model: torch.nn.Module, config: Any) -> tuple[int, ...]:
    """Bind the exact tracker and verify the fixed 24-KDA/8-MLA topology."""

    global _WHITELISTED_TE_RMSNORMS
    if int(getattr(config, "n_layer", -1)) != 32:
        raise RuntimeError("R17 exact full candidate requires exactly 32 trunk layers")
    if bool(getattr(config, "kda_disable_internal_recompute", True)):
        raise RuntimeError("R17 exact full candidate requires FLA internal replay enabled")
    if str(getattr(config, "kda_checkpoint_scope", "")).lower() != "attention":
        raise RuntimeError("R17 exact full candidate requires KDA attention-only checkpointing")
    blocks = tuple(model.transformer.h)
    if len(blocks) != 32:
        raise RuntimeError(f"R17 expected 32 trunk blocks, found {len(blocks)}")
    mtp_modules = tuple(model.mtp_modules)
    if (
        not bool(getattr(config, "mtp_enabled", False))
        or int(getattr(config, "mtp_depth", -1)) != 1
        or bool(getattr(config, "mtp_checkpoint_block", True))
        or len(mtp_modules) != 1
        or not bool(getattr(mtp_modules[0].block, "is_kda_layer", False))
    ):
        raise RuntimeError(
            "R17 requires exactly one uncheckpointed KDA MTP block so the "
            "unscoped original route is exactly one call per microbatch"
        )
    kda_layers: list[int] = []
    whitelisted_norms: list[torch.nn.Module] = []
    for block in blocks:
        layer_idx = int(block.layer_idx)
        is_kda = bool(getattr(block, "is_kda_layer", False))
        expected_kda = layer_idx in R20_KDA_LAYERS
        if is_kda != expected_kda:
            raise RuntimeError(
                f"R20 trunk mixer schedule drifted at layer={layer_idx}: "
                f"is_kda={is_kda} expected={expected_kda}"
            )
        mlp = block.mlp
        if is_kda:
            if bool(getattr(mlp, "checkpoint_recomputed_fc2_input", True)):
                raise RuntimeError(f"R20 KDA MLP fc2 input must remain private at layer {layer_idx}")
            if not bool(getattr(mlp, "recompute_fc1_for_backward", False)):
                raise RuntimeError(f"R20 KDA MLP must recompute FC1 at layer {layer_idx}")
            _install_mlp_observers(mlp, kind="kda")
        else:
            if layer_idx not in R20_MLA_MLP_CHECKPOINT_LAYERS:
                raise RuntimeError(f"R28 found an unexpected MLA layer {layer_idx}")
            if _R28_MLA_MLP_OUTER_CHECKPOINT:
                if not bool(getattr(mlp, "checkpoint_recomputed_fc2_input", False)):
                    raise RuntimeError(
                        f"R28 legacy MLA outer checkpoint requires replay fc2 input at layer {layer_idx}"
                    )
                if bool(getattr(mlp, "recompute_fc1_for_backward", True)):
                    raise RuntimeError(
                        f"R28 legacy MLA outer checkpoint forbids nested FC1 recompute at layer {layer_idx}"
                    )
            else:
                if bool(getattr(mlp, "checkpoint_recomputed_fc2_input", True)):
                    raise RuntimeError(
                        f"R28 MLA MLP must not depend on outer replay at layer {layer_idx}"
                    )
                if not bool(getattr(mlp, "recompute_fc1_for_backward", False)):
                    raise RuntimeError(
                        f"R28 MLA MLP must use internal FC1 recompute at layer {layer_idx}"
                    )
            _install_mlp_observers(mlp, kind="mla")
            continue
        kda_layers.append(layer_idx)
        qkv = block.attn.qkv_proj
        o_proj = block.attn.o_proj
        # This local checkpoint intentionally bypasses te.checkpoint. The only
        # allowed TE object in _attn_residual is the formal BF16 RMSNorm, which
        # has no FP8 metadata/state. All of KDA attention itself must remain
        # custom FP4 or ordinary BF16. Re-check after FP8 conversion as well.
        norm = block.ln_1
        norm_mro = tuple(norm.__class__.__mro__)
        norm_te_bases = [
            base
            for base in norm_mro
            if str(base.__module__).startswith("transformer_engine")
        ]
        norm_te_mro = tuple(
            f"{base.__module__}.{base.__name__}" for base in norm_te_bases
        )
        expected_norm_te_mro = (
            "transformer_engine.pytorch.module.rmsnorm.RMSNorm",
            "transformer_engine.pytorch.ops.basic.rmsnorm.RMSNorm",
            "transformer_engine.pytorch.ops.op.BasicOperation",
            "transformer_engine.pytorch.ops.op.FusibleOperation",
        )
        if (
            norm.__class__.__name__ != "RMSNorm"
            or norm_te_mro != expected_norm_te_mro
            or norm.weight.dtype != torch.bfloat16
            or not norm.weight.is_cuda
        ):
            raise RuntimeError(
                "R17 exact checkpoint requires the one formal CUDA BF16 TE RMSNorm "
                f"at layer={layer_idx}; mro="
                f"{[base.__module__ + '.' + base.__name__ for base in norm_mro]} "
                f"dtype={norm.weight.dtype} device={norm.weight.device}"
            )
        _require_inert_te_rmsnorm(norm, layer_idx)
        whitelisted_norms.append(norm)
        for child_name, child in block.attn.named_modules():
            mro = tuple(child.__class__.__mro__)
            te_bases = [
                base
                for base in mro
                if str(base.__module__).startswith("transformer_engine")
            ]
            if (
                te_bases
                or child.__class__.__name__.startswith("TEManaged")
                or bool(getattr(child, "is_fused_mlp", False))
            ):
                raise RuntimeError(
                    "R17 KDA attention contains a non-whitelisted TE module: "
                    f"layer={layer_idx} child={child_name} "
                    f"mro={[base.__module__ + '.' + base.__name__ for base in mro]}"
                )
        if not bool(getattr(qkv, "checkpoint_recomputed_input", False)):
            raise RuntimeError(f"R17 QKV must retain shared replay input at layer {layer_idx}")
        if bool(getattr(o_proj, "checkpoint_recomputed_input", False)) != _R26_RECOMPUTE_KDA_O_INPUT:
            raise RuntimeError(
                f"R26 O replay-input policy drifted at layer {layer_idx}: "
                f"got={getattr(o_proj, 'checkpoint_recomputed_input', None)} "
                f"expected={_R26_RECOMPUTE_KDA_O_INPUT}"
            )
        _install_forward_counter(qkv, "qkv_compute")
        _install_forward_counter(o_proj, "o_compute")
    observed_norms = tuple(whitelisted_norms)
    if _WHITELISTED_TE_RMSNORMS and tuple(map(id, _WHITELISTED_TE_RMSNORMS)) != tuple(
        map(id, observed_norms)
    ):
        raise RuntimeError("R17 TE RMSNorm whitelist cannot be rebound")
    _WHITELISTED_TE_RMSNORMS = observed_norms
    _TRACKER.configure(kda_layers)
    print(
        "R17 exact KDA model configured | trunk_layers=32 | kda_layers="
        + ",".join(str(value) for value in kda_layers)
        + f" | O={('shared-replay' if _R26_RECOMPUTE_KDA_O_INPUT else ('wgrad-column-retained' if _R28_KDA_O_WGRAD_ONLY else 'private-packed'))} | QKV=shared-replay"
        + f" | MLA_MLP_outer_ckpt={int(_R28_MLA_MLP_OUTER_CHECKPOINT)}"
        + " | memo=tri-packed-24/24"
        + " | memo_recompute=" + ",".join(str(v) for v in sorted(_R26_KDA_MEMO_RECOMPUTE_LAYERS))
    )
    return tuple(kda_layers)


def r20_exact_attention_checkpoint(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    layer_idx: int,
) -> torch.Tensor:
    """Direct torch non-reentrant checkpoint for one trunk KDA attention."""

    if _ACTIVE_SCOPE.get() is not None:
        raise RuntimeError("nested R17 exact attention checkpoints are forbidden")
    memo = _TRACKER.new_memo(int(layer_idx))
    context_fn = make_checkpoint_context_fn(memo)
    with set_checkpoint_early_stop(True):
        return torch_checkpoint(
            fn,
            x,
            use_reentrant=False,
            preserve_rng_state=False,
            determinism_check="none",
            context_fn=context_fn,
        )


def r20_mla_mlp_checkpoint(
    checkpoint_fn: Callable[..., torch.Tensor],
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    layer_idx: int,
) -> torch.Tensor:
    """Legacy MLA outer-checkpoint path; disabled in R28 production."""

    if not _R28_MLA_MLP_OUTER_CHECKPOINT:
        raise RuntimeError("R28 production forbids whole-MLA-MLP checkpoint replay")
    if int(layer_idx) not in R20_MLA_MLP_CHECKPOINT_LAYERS:
        raise RuntimeError(f"R20 rejected MLA MLP checkpoint layer {layer_idx}")
    if getattr(fn, "__name__", "") != "_mlp_residual":
        raise RuntimeError("R20 MLA checkpoint target must be Block._mlp_residual")
    if getattr(checkpoint_fn, "__name__", "") != "activation_checkpoint":
        raise RuntimeError("R20 MLA checkpoint must use the frozen TE helper")
    _TRACKER.note_mla_mlp_checkpoint(int(layer_idx))
    return checkpoint_fn(fn, x)


def audit_r20_exact_mla8_optimizer_step() -> dict[str, int]:
    """Require 24*64 store/hit/internal-replay/release before optimizer work."""

    return _TRACKER.audit_step()


# =============================================================================
# Inlined module: r20_muon_pinned_offload
# =============================================================================

"""Production-order raw-FP32 pinned-host Muon with two CUDA staging slabs.

This module deliberately bypasses ``Optimizer.state_dict/load_state_dict`` for
Muon momentum.  Between optimizer steps all 225 momentum tensors live as raw
FP32 pinned CPU tensors.  One copy stream and two persistent GPU slabs execute
H2D -> frozen NS5/update -> D2H in production parameter order.  The final D2H
may remain asynchronous across the next model step; same-stream ordering plus
an explicit prior-step event dependency protects the next H2D.  Checkpointing
always synchronizes every pending D2H before exposing raw state tensors.
"""


import math
import os
from typing import Any, Callable, Iterable, Sequence

import torch
from torch.optim.optimizer import Optimizer



RAW_CHECKPOINT_SCHEMA = "r17_raw_muon_fp32_pinned_v1"
PRODUCTION_MUON_LR = 0.01
PRODUCTION_MUON_MOMENTUM = 0.95
PRODUCTION_MUON_WEIGHT_DECAY = 0.0
PRODUCTION_MUON_NS_STEPS = 5
PRODUCTION_MUON_NESTEROV = True
PRODUCTION_AUX_LR = 1.0e-4
PRODUCTION_AUX_WEIGHT_DECAY = 0.0
PRODUCTION_BNB_MIN_8BIT_SIZE = 4096

# R22 operator-scheduling candidate: batch same-shape Newton-Schulz matrices so
# Blackwell sees fewer, larger strided-batched GEMMs instead of thousands of
# independent small launches.  group_size=1 is the exact R20/R21 fallback.
R22_MUON_GROUP_SIZE = int(os.environ.get("R22_MUON_GROUP_SIZE", "4"))
R22_MUON_GROUP_MAX_MIN_DIM = int(os.environ.get("R22_MUON_GROUP_MAX_MIN_DIM", "512"))
if R22_MUON_GROUP_SIZE not in (1, 2, 4, 8):
    raise RuntimeError("R22_MUON_GROUP_SIZE must be one of 1,2,4,8")
if R22_MUON_GROUP_MAX_MIN_DIM < 1:
    raise RuntimeError("R22_MUON_GROUP_MAX_MIN_DIM must be >= 1")


class R17PinnedHostMuon(Optimizer):
    """Fail-closed production Muon whose momentum is never GPU-resident at rest."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        *,
        param_names: Sequence[str],
        ns_callable: Callable[..., torch.Tensor],
        lr: float = 1e-2,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        nesterov: bool = True,
    ) -> None:
        validate_inventory()
        observed_recipe = (
            float(lr),
            float(momentum),
            float(weight_decay),
            int(ns_steps),
            bool(nesterov),
        )
        expected_recipe = (
            PRODUCTION_MUON_LR,
            PRODUCTION_MUON_MOMENTUM,
            PRODUCTION_MUON_WEIGHT_DECAY,
            PRODUCTION_MUON_NS_STEPS,
            PRODUCTION_MUON_NESTEROV,
        )
        if observed_recipe != expected_recipe:
            raise RuntimeError(
                "R17 Muon recipe drifted at construction: "
                f"observed={observed_recipe} expected={expected_recipe}"
            )
        parameters = list(params)
        names = tuple(str(name) for name in param_names)
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
            ns_steps=int(ns_steps),
            nesterov=bool(nesterov),
        )
        super().__init__(parameters, defaults)
        if len(self.param_groups) != 1:
            raise RuntimeError("R17 Muon requires one production parameter group")
        if (
            not callable(ns_callable)
            or getattr(ns_callable, "__name__", None) != "zeropower_via_newtonschulz5"
        ):
            raise RuntimeError("R17 Muon requires the frozen NS5 callable")
        self._parameters = tuple(parameters)
        self._param_names = names
        self._specs = tuple(PRODUCTION_MUON_TENSORS)
        self._schedule_mode = os.environ.get(
            "MUON_MATRIX_SCHEDULE", "production"
        ).strip().lower()
        if self._schedule_mode == "production":
            self._schedule = tuple(range(len(self._specs)))
        elif self._schedule_mode == "ns_cost_desc":
            # Muon's NS5 cost grows roughly with numel * min(rows, cols).
            # Put long-running matrices first so their compute hides H2D/D2H
            # for the next long-running matrix; keep ordinal as a stable tie-break.
            self._schedule = tuple(
                sorted(
                    range(len(self._specs)),
                    key=lambda i: (
                        -(self._specs[i].numel * min(self._specs[i].shape)),
                        -self._specs[i].numel,
                        self._specs[i].ordinal,
                    ),
                )
            )
        else:
            raise RuntimeError(
                "MUON_MATRIX_SCHEDULE must be production or ns_cost_desc"
            )
        if sorted(self._schedule) != list(range(len(self._specs))):
            raise RuntimeError("R21 Muon matrix schedule is not a full permutation")
        self._group_size = int(R22_MUON_GROUP_SIZE)
        self._groups = self._build_group_schedule()
        self._ns_callable = ns_callable
        self._host_states: list[torch.Tensor] | None = None
        self._slabs: tuple[torch.Tensor, ...] | None = None
        self._views: tuple[torch.Tensor, ...] = ()
        self._group_grad_slab: torch.Tensor | None = None
        self._grad_scratch: torch.Tensor | None = None
        self._h2d_stream: torch.cuda.Stream | None = None
        self._d2h_stream: torch.cuda.Stream | None = None
        self._copy_stream: torch.cuda.Stream | None = None
        self._h2d_ready: tuple[torch.cuda.Event, ...] = ()
        self._compute_done: tuple[torch.cuda.Event, ...] = ()
        self._d2h_done: tuple[torch.cuda.Event, ...] = ()
        self._slab_free: tuple[torch.cuda.Event, ...] = ()
        self._slab_busy: list[bool] = [False, False, False]
        self._h2d_prefetched_step = -1
        self._pending_d2h = False
        self._steps = 0
        self._checkpoint_prepares = 0
        self._checkpoint_prepared_step = -1
        self._validate_parameter_inventory()

    def _build_group_schedule(self) -> tuple[tuple[int, ...], ...]:
        """Group identical matrix shapes while preserving cost-desc shape order."""
        if self._group_size <= 1:
            return tuple((index,) for index in self._schedule)
        by_shape: dict[tuple[int, int], list[int]] = {}
        for index in self._schedule:
            by_shape.setdefault(self._specs[index].shape, []).append(index)
        shape_order = sorted(
            by_shape,
            key=lambda shape: (
                -(shape[0] * shape[1] * min(shape)),
                -(shape[0] * shape[1]),
                shape[0],
                shape[1],
            ),
        )
        groups: list[tuple[int, ...]] = []
        for shape in shape_order:
            indices = by_shape[shape]
            # Large 1280-wide NS5 GEMMs already have enough work to occupy SM120.
            # Batch only skinny/medium matrices where launch/occupancy dominates.
            shape_group_size = (
                self._group_size
                if min(shape) <= R22_MUON_GROUP_MAX_MIN_DIM
                else 1
            )
            for start in range(0, len(indices), shape_group_size):
                group = tuple(indices[start:start + shape_group_size])
                if not group:
                    continue
                if any(self._specs[index].shape != shape for index in group):
                    raise RuntimeError("R22 Muon grouped schedule mixed matrix shapes")
                groups.append(group)
        flattened = [index for group in groups for index in group]
        if sorted(flattened) != list(range(len(self._specs))):
            raise RuntimeError("R22 Muon grouped schedule is not a full permutation")
        return tuple(groups)

    @staticmethod
    def _batched_zeropower_via_newtonschulz5(
        G: torch.Tensor,
        steps: int = 5,
        eps: float = 1e-7,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Batched equivalent of the frozen per-matrix NS5 implementation."""
        if G.ndim != 3:
            raise RuntimeError(f"R22 batched Muon expects [B,M,N], got {tuple(G.shape)}")
        target_dtype = G.dtype if out_dtype is None else out_dtype
        ns_dtype = os.environ.get("MUON_NS_DTYPE", "bf16").lower()
        if G.is_cuda and ns_dtype in ("bf16", "bfloat16"):
            X = G.bfloat16()
        else:
            X = G.float()
        transposed = False
        if X.shape[-2] > X.shape[-1]:
            X = X.transpose(-2, -1)
            transposed = True
        norm = torch.linalg.vector_norm(X, dim=(-2, -1), keepdim=True)
        X = (X / (norm + eps)).contiguous()
        a, b, c = 3.4445, -4.7750, 2.0315
        n_steps = int(steps)
        if n_steps > 0 and X.is_cuda:
            bsz, m, _ = X.shape
            A = torch.empty((bsz, m, m), device=X.device, dtype=X.dtype)
            B = torch.empty((bsz, m, m), device=X.device, dtype=X.dtype)
            X_next = torch.empty_like(X)
            for _ in range(n_steps):
                torch.bmm(X, X.transpose(1, 2), out=A)
                torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
                torch.baddbmm(X, B, X, beta=a, alpha=1.0, out=X_next)
                X, X_next = X_next, X
        else:
            for _ in range(n_steps):
                A = torch.bmm(X, X.transpose(1, 2))
                B = b * A + c * torch.bmm(A, A)
                X = a * X + torch.bmm(B, X)
        if transposed:
            X = X.transpose(-2, -1)
        return X if X.dtype == target_dtype else X.to(dtype=target_dtype)

    def _group_view(self, slab_index: int, group: tuple[int, ...]) -> torch.Tensor:
        assert self._slabs is not None
        spec = self._specs[group[0]]
        count = len(group)
        numel = spec.numel
        return self._slabs[slab_index][: count * numel].view(count, *spec.shape)

    def _group_grad_view(self, group: tuple[int, ...]) -> torch.Tensor:
        assert self._group_grad_slab is not None
        spec = self._specs[group[0]]
        count = len(group)
        numel = spec.numel
        return self._group_grad_slab[: count * numel].view(count, *spec.shape)

    @torch.no_grad()
    def _update_group(
        self, group_indices: tuple[int, ...], momentum_batch: torch.Tensor,
        grads: tuple[torch.Tensor, ...], group: dict[str, Any],
    ) -> None:
        g_batch = self._group_grad_view(group_indices)
        for lane, index in enumerate(group_indices):
            g_batch[lane].copy_(grads[index], non_blocking=False)
        lr = float(group["lr"])
        momentum = float(group["momentum"])
        weight_decay = float(group["weight_decay"])
        if weight_decay != 0.0:
            for index in group_indices:
                self._parameters[index].mul_(1.0 - lr * weight_decay)
        momentum_batch.mul_(momentum).add_(g_batch)
        if bool(group["nesterov"]):
            g_batch.add_(momentum_batch, alpha=momentum)
            update_input = g_batch
        else:
            update_input = momentum_batch
        update = self._batched_zeropower_via_newtonschulz5(
            update_input,
            steps=int(group["ns_steps"]),
            out_dtype=self._parameters[group_indices[0]].dtype,
        )
        rows, cols = self._specs[group_indices[0]].shape
        aspect = max(1.0, rows / max(1, cols)) ** 0.5
        step_alpha = -lr * aspect
        for lane, index in enumerate(group_indices):
            parameter = self._parameters[index]
            u_lane = update[lane]
            if u_lane.dtype != parameter.dtype:
                u_lane = u_lane.to(dtype=parameter.dtype)
            parameter.add_(u_lane, alpha=step_alpha)

    def _require_runtime_recipe(self) -> dict[str, Any]:
        if len(self.param_groups) != 1:
            raise RuntimeError("R17 Muon runtime recipe requires one parameter group")
        group = self.param_groups[0]
        observed_fixed = (
            float(group.get("momentum", float("nan"))),
            float(group.get("weight_decay", float("nan"))),
            int(group.get("ns_steps", -1)),
            bool(group.get("nesterov", False)),
            float(group.get("base_lr", float("nan"))),
            group.get("role"),
        )
        expected_fixed = (
            PRODUCTION_MUON_MOMENTUM,
            PRODUCTION_MUON_WEIGHT_DECAY,
            PRODUCTION_MUON_NS_STEPS,
            PRODUCTION_MUON_NESTEROV,
            PRODUCTION_MUON_LR,
            "muon",
        )
        lr = float(group.get("lr", float("nan")))
        if observed_fixed != expected_fixed or not (
            math.isfinite(lr) and 0.0 < lr <= PRODUCTION_MUON_LR
        ):
            raise RuntimeError(
                "R17 Muon runtime recipe drifted: "
                f"fixed={observed_fixed} expected={expected_fixed} lr={lr}"
            )
        return group

    def _validate_parameter_inventory(self) -> None:
        if len(self._parameters) != EXPECTED_TENSOR_COUNT:
            raise RuntimeError(
                f"R17 Muon parameter count={len(self._parameters)}, "
                f"expected={EXPECTED_TENSOR_COUNT}"
            )
        if len(self._param_names) != EXPECTED_TENSOR_COUNT:
            raise RuntimeError("R17 Muon name count does not match parameters")
        total = 0
        for index, (parameter, name, spec) in enumerate(
            zip(self._parameters, self._param_names, self._specs)
        ):
            if spec.ordinal != index or name != spec.name:
                raise RuntimeError(
                    "R17 Muon production order drifted: "
                    f"ordinal={index} expected={spec.name!r} observed={name!r}"
                )
            if tuple(parameter.shape) != spec.shape or parameter.ndim != 2:
                raise RuntimeError(
                    f"R17 Muon shape drift at {name}: "
                    f"expected={spec.shape} observed={tuple(parameter.shape)}"
                )
            if parameter.dtype != torch.bfloat16 or not parameter.is_cuda:
                raise RuntimeError(
                    f"R17 Muon requires CUDA BF16 parameter {name}, got "
                    f"{parameter.dtype} on {parameter.device}"
                )
            total += int(parameter.numel())
        if total != EXPECTED_PARAMETER_NUMEL:
            raise RuntimeError(
                f"R17 Muon parameter numel={total}, expected={EXPECTED_PARAMETER_NUMEL}"
            )
        devices = {parameter.device for parameter in self._parameters}
        if len(devices) != 1:
            raise RuntimeError(f"R17 Muon parameters span devices: {devices}")

    def _ensure_storage(self) -> None:
        if self._host_states is not None:
            return
        device = self._parameters[0].device
        if torch.cuda.get_device_capability(device) != (12, 0):
            raise RuntimeError("R17 Muon offload is restricted to SM120")
        host_states: list[torch.Tensor] = []
        for spec in self._specs:
            state = torch.zeros(spec.shape, dtype=torch.float32, pin_memory=True)
            if state.dtype != torch.float32 or not state.is_pinned() or state.is_cuda:
                raise RuntimeError("R17 Muon failed to allocate pinned CPU FP32 state")
            host_states.append(state)
        max_numel = max(spec.numel for spec in self._specs)
        if self._group_size <= 1:
            slab_numel = max_numel
        else:
            slab_numel = max(
                len(group) * self._specs[group[0]].numel
                for group in self._groups
            )
        slabs = tuple(
            torch.empty(slab_numel, dtype=torch.float32, device=device)
            for _ in range(3)
        )
        if len({int(slab.data_ptr()) for slab in slabs}) != 3:
            raise RuntimeError("R17 Muon staging slabs alias")
        self._host_states = host_states
        self._slabs = slabs
        if self._group_size <= 1:
            views: list[torch.Tensor | None] = [None] * len(self._specs)
            for schedule_pos, index in enumerate(self._schedule):
                spec = self._specs[index]
                views[index] = self._slabs[schedule_pos % 3][: spec.numel].view(spec.shape)
            if any(view is None for view in views):
                raise RuntimeError("R21 Muon matrix schedule left an unassigned staging view")
            self._views = tuple(view for view in views if view is not None)
            self._grad_scratch = torch.empty(
                max_numel, dtype=torch.float32, device=device
            )
        else:
            # One reusable FP32 gradient slab feeds all same-shape NS5 batches.
            self._group_grad_slab = torch.empty(
                slab_numel, dtype=torch.float32, device=device
            )
            self._views = ()
        self._h2d_stream = torch.cuda.Stream(device=device)
        self._d2h_stream = torch.cuda.Stream(device=device)
        self._copy_stream = self._d2h_stream
        event_count = len(self._schedule) if self._group_size <= 1 else len(self._groups)
        self._h2d_ready = tuple(torch.cuda.Event() for _ in range(event_count))
        self._compute_done = tuple(torch.cuda.Event() for _ in range(event_count))
        self._d2h_done = tuple(torch.cuda.Event() for _ in range(event_count))
        self._slab_free = tuple(torch.cuda.Event() for _ in range(3))
        self._slab_busy = [False, False, False]
        self._h2d_prefetched_step = -1

    def _require_step_grads(self) -> tuple[torch.Tensor, ...]:
        grads: list[torch.Tensor] = []
        for parameter, spec in zip(self._parameters, self._specs):
            grad = parameter.grad
            if grad is None:
                raise RuntimeError(f"R17 Muon missing production gradient: {spec.name}")
            if (
                tuple(grad.shape) != spec.shape
                or grad.dtype != torch.bfloat16
                or not grad.is_cuda
                or grad.device != parameter.device
            ):
                raise RuntimeError(
                    f"R17 Muon gradient drift at {spec.name}: "
                    f"shape={tuple(grad.shape)} dtype={grad.dtype} device={grad.device}"
                )
            grads.append(grad)
        if len(grads) != EXPECTED_TENSOR_COUNT:
            raise RuntimeError("R17 Muon did not observe all 225 production gradients")
        return tuple(grads)

    @torch.no_grad()
    def _update_one(
        self,
        parameter: torch.Tensor,
        grad: torch.Tensor,
        momentum_buffer: torch.Tensor,
        group: dict[str, Any],
    ) -> None:
        if self._grad_scratch is not None:
            g = self._grad_scratch[: grad.numel()].view_as(grad)
            g.copy_(grad)
        else:
            g = grad.float()
        weight_decay = float(group["weight_decay"])
        lr = float(group["lr"])
        momentum = float(group["momentum"])
        if weight_decay != 0.0:
            parameter.mul_(1.0 - lr * weight_decay)
        momentum_buffer.mul_(momentum).add_(g)
        if bool(group["nesterov"]):
            g.add_(momentum_buffer, alpha=momentum)
            update_input = g
        else:
            update_input = momentum_buffer
        try:
            update = self._ns_callable(
                update_input,
                steps=int(group["ns_steps"]),
                out_dtype=parameter.dtype,
            )
        except TypeError:
            update = self._ns_callable(update_input, steps=int(group["ns_steps"]))
        aspect = max(1.0, parameter.shape[0] / max(1, parameter.shape[1])) ** 0.5
        if update.dtype != parameter.dtype:
            update = update.to(dtype=parameter.dtype)
        parameter.add_(update, alpha=-lr * aspect)

    @torch.no_grad()
    def prefetch_next_step_h2d(self) -> None:
        """Enqueue the first 3 slabs' H2D transfers on _h2d_stream ahead of step()."""
        self._ensure_storage()
        if self._h2d_prefetched_step == self._steps:
            return
        assert self._host_states is not None
        assert self._h2d_stream is not None
        assert self._slabs is not None
        if self._group_size > 1:
            groups = self._groups
            for group_pos in range(min(3, len(groups))):
                slab_index = group_pos % 3
                group_indices = groups[group_pos]
                momentum_batch = self._group_view(slab_index, group_indices)
                with torch.cuda.stream(self._h2d_stream):
                    if self._slab_busy[slab_index]:
                        self._h2d_stream.wait_event(self._slab_free[slab_index])
                    if self._pending_d2h:
                        self._h2d_stream.wait_event(self._d2h_done[group_pos])
                    for lane, index in enumerate(group_indices):
                        momentum_batch[lane].copy_(
                            self._host_states[index], non_blocking=True
                        )
                    self._h2d_ready[group_pos].record(self._h2d_stream)
                self._slab_busy[slab_index] = True
        else:
            schedule = self._schedule
            for schedule_pos in range(min(3, len(schedule))):
                slab_index = schedule_pos % 3
                index = schedule[schedule_pos]
                with torch.cuda.stream(self._h2d_stream):
                    if self._slab_busy[slab_index]:
                        self._h2d_stream.wait_event(self._slab_free[slab_index])
                    if self._pending_d2h:
                        self._h2d_stream.wait_event(self._d2h_done[index])
                    self._views[index].copy_(
                        self._host_states[index], non_blocking=True
                    )
                    self._h2d_ready[index].record(self._h2d_stream)
                self._slab_busy[slab_index] = True
        self._h2d_prefetched_step = self._steps

    @torch.no_grad()
    def _step_grouped(
        self, grads: tuple[torch.Tensor, ...], group: dict[str, Any]
    ) -> None:
        assert self._host_states is not None
        assert self._h2d_stream is not None
        assert self._d2h_stream is not None
        assert self._slabs is not None
        compute_stream = torch.cuda.current_stream(self._parameters[0].device)
        groups = self._groups
        if not groups:
            raise RuntimeError("R22 Muon grouped schedule is empty")

        self.prefetch_next_step_h2d()

        for group_pos, group_indices in enumerate(groups):
            slab_index = group_pos % 3
            momentum_batch = self._group_view(slab_index, group_indices)
            compute_stream.wait_event(self._h2d_ready[group_pos])
            self._update_group(group_indices, momentum_batch, grads, group)
            self._compute_done[group_pos].record(compute_stream)
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(self._compute_done[group_pos])
                for lane, index in enumerate(group_indices):
                    self._host_states[index].copy_(
                        momentum_batch[lane], non_blocking=True
                    )
                self._d2h_done[group_pos].record(self._d2h_stream)
                self._slab_free[slab_index].record(self._d2h_stream)
            next_pos = group_pos + 3
            if next_pos < len(groups):
                next_indices = groups[next_pos]
                next_batch = self._group_view(slab_index, next_indices)
                with torch.cuda.stream(self._h2d_stream):
                    self._h2d_stream.wait_event(self._slab_free[slab_index])
                    if self._pending_d2h:
                        self._h2d_stream.wait_event(self._d2h_done[next_pos])
                    for lane, index in enumerate(next_indices):
                        next_batch[lane].copy_(
                            self._host_states[index], non_blocking=True
                        )
                    self._h2d_ready[next_pos].record(self._h2d_stream)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        group = self._require_runtime_recipe()
        self._ensure_storage()
        assert self._host_states is not None
        assert self._h2d_stream is not None
        assert self._d2h_stream is not None
        grads = self._require_step_grads()
        if self._group_size > 1:
            self._step_grouped(grads, group)
            self._pending_d2h = True
            self._steps += 1
            return loss
        compute_stream = torch.cuda.current_stream(self._parameters[0].device)
        count = len(self._specs)
        schedule = self._schedule

        self.prefetch_next_step_h2d()

        for schedule_pos, index in enumerate(schedule):
            slab_index = schedule_pos % 3
            compute_stream.wait_event(self._h2d_ready[index])
            self._update_one(
                self._parameters[index],
                grads[index],
                self._views[index],
                group,
            )
            self._compute_done[index].record(compute_stream)
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(self._compute_done[index])
                self._host_states[index].copy_(
                    self._views[index], non_blocking=True
                )
                self._d2h_done[index].record(self._d2h_stream)
                self._slab_free[slab_index].record(self._d2h_stream)
            next_pos = schedule_pos + 3
            if next_pos < count:
                next_index = schedule[next_pos]
                with torch.cuda.stream(self._h2d_stream):
                    self._h2d_stream.wait_event(self._slab_free[slab_index])
                    if self._pending_d2h:
                        self._h2d_stream.wait_event(self._d2h_done[next_index])
                    self._views[next_index].copy_(
                        self._host_states[next_index], non_blocking=True
                    )
                    self._h2d_ready[next_index].record(self._h2d_stream)

        self._pending_d2h = True
        self._steps += 1
        return loss

    def synchronize_all_d2h(self) -> None:
        self._ensure_storage()
        if not self._pending_d2h:
            return
        final_event = (
            self._d2h_done[len(self._groups) - 1]
            if self._group_size > 1
            else self._d2h_done[self._schedule[-1]]
        )
        final_event.synchronize()
        if not all(event.query() for event in self._d2h_done):
            raise RuntimeError("R17 Muon checkpoint wait left a pending D2H event")
        self._pending_d2h = False

    def prepare_checkpoint(self) -> None:
        if self._checkpoint_prepared_step == self._steps and not self._pending_d2h:
            return
        self.synchronize_all_d2h()
        assert self._host_states is not None
        if not all(
            state.dtype == torch.float32 and state.is_pinned() and not state.is_cuda
            for state in self._host_states
        ):
            raise RuntimeError("R17 Muon pre-save state is not raw pinned CPU FP32")
        self._checkpoint_prepares += 1
        self._checkpoint_prepared_step = self._steps

    def state_dict(self) -> dict[str, Any]:
        # Intentionally bypass the generic Optimizer serializer, which may
        # cast/move state according to parameter dtype/device.
        self.prepare_checkpoint()
        assert self._host_states is not None
        group = self.param_groups[0]
        return {
            "schema": RAW_CHECKPOINT_SCHEMA,
            "inventory_sha256": EXPECTED_INVENTORY_SHA256,
            "matrix_schedule": self._schedule_mode,
            "runtime_group_size": self._group_size,
            "tensor_count": EXPECTED_TENSOR_COUNT,
            "parameter_numel": EXPECTED_PARAMETER_NUMEL,
            "steps": self._steps,
            "hyperparameters": {
                key: group[key]
                for key in (
                    "lr",
                    "momentum",
                    "weight_decay",
                    "ns_steps",
                    "nesterov",
                    "base_lr",
                    "role",
                )
                if key in group
            },
            "states": [
                {
                    "ordinal": spec.ordinal,
                    "name": spec.name,
                    "shape": list(spec.shape),
                    # A detached view remains pinned and raw FP32. torch.save
                    # reads it only after prepare_checkpoint synchronized D2H.
                    "momentum_buffer_fp32": state.detach(),
                }
                for spec, state in zip(self._specs, self._host_states)
            ],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # Intentionally bypass the generic Optimizer loader and every cast.
        if not isinstance(state_dict, dict):
            raise RuntimeError("R17 Muon raw state must be a dict")
        if state_dict.get("schema") != RAW_CHECKPOINT_SCHEMA:
            raise RuntimeError(
                "R17 Muon refuses legacy/generic optimizer state; "
                f"expected schema={RAW_CHECKPOINT_SCHEMA!r}"
            )
        if state_dict.get("inventory_sha256") != EXPECTED_INVENTORY_SHA256:
            raise RuntimeError("R17 Muon raw checkpoint inventory digest mismatch")
        rows = state_dict.get("states")
        if not isinstance(rows, list) or len(rows) != EXPECTED_TENSOR_COUNT:
            raise RuntimeError("R17 Muon raw checkpoint state count mismatch")
        self._ensure_storage()
        assert self._host_states is not None
        for expected, target, row in zip(self._specs, self._host_states, rows):
            if not isinstance(row, dict):
                raise RuntimeError(
                    f"R17 Muon raw checkpoint row is not a dict at {expected.ordinal}"
                )
            raw = row.get("momentum_buffer_fp32")
            if (
                row.get("ordinal") != expected.ordinal
                or row.get("name") != expected.name
                or tuple(row.get("shape", ())) != expected.shape
            ):
                raise RuntimeError(
                    f"R17 Muon raw checkpoint identity drift at {expected.ordinal}"
                )
            if (
                not isinstance(raw, torch.Tensor)
                or raw.dtype != torch.float32
                or raw.is_cuda
                or tuple(raw.shape) != expected.shape
            ):
                raise RuntimeError(
                    f"R17 Muon raw checkpoint tensor drift at {expected.name}"
                )
            target.copy_(raw)
        hyperparameters = state_dict.get("hyperparameters", {})
        if not isinstance(hyperparameters, dict):
            raise RuntimeError("R17 Muon raw hyperparameters must be a dict")
        for key in ("lr", "momentum", "weight_decay", "ns_steps", "nesterov", "base_lr", "role"):
            if key in hyperparameters:
                self.param_groups[0][key] = hyperparameters[key]
        self._require_runtime_recipe()
        self._steps = int(state_dict.get("steps", 0))
        self._pending_d2h = False
        self._slab_busy = [False, False, False]
        self._h2d_prefetched_step = -1
        self._checkpoint_prepared_step = -1

    def diagnostics(self) -> dict[str, Any]:
        self._require_runtime_recipe()
        self._ensure_storage()
        assert self._host_states is not None and self._slabs is not None
        return {
            "schema": RAW_CHECKPOINT_SCHEMA,
            "tensor_count": len(self._parameters),
            "parameter_numel": sum(int(value.numel()) for value in self._parameters),
            "host_pinned_gib": sum(
                int(value.numel() * value.element_size())
                for value in self._host_states
            )
            / 1024**3,
            "slab_count": len(self._slabs),
            "slab_mib_each": self._slabs[0].numel()
            * self._slabs[0].element_size()
            / 1024**2,
            "group_size": self._group_size,
            "group_max_min_dim": int(R22_MUON_GROUP_MAX_MIN_DIM),
            "group_count": len(self._groups),
            "pending_d2h": self._pending_d2h,
            "steps": self._steps,
            "checkpoint_prepares": self._checkpoint_prepares,
            "generic_state_dict_used": False,
            "generic_load_state_dict_used": False,
        }


def _named_optimizer_map(composite_optimizer: Any) -> dict[str, Any]:
    rows = getattr(composite_optimizer, "named_optimizers", None)
    if not isinstance(rows, list):
        raise RuntimeError("R17 expected the frozen CompositeOptimizer")
    mapping = dict(rows)
    if list(mapping) != ["muon", "aux_lion8bit"]:
        raise RuntimeError(
            "R17 CompositeOptimizer keys/order drifted: "
            f"observed={list(mapping)} expected=['muon', 'aux_lion8bit']"
        )
    if not isinstance(mapping["muon"], R17PinnedHostMuon):
        raise RuntimeError("R17 CompositeOptimizer did not install pinned-host Muon")
    return mapping


def verify_r17_optimizer_topology(composite_optimizer: Any) -> dict[str, Any]:
    mapping = _named_optimizer_map(composite_optimizer)
    aux_args = getattr(mapping["aux_lion8bit"], "args", None)
    if int(getattr(aux_args, "min_8bit_size", -1)) != PRODUCTION_BNB_MIN_8BIT_SIZE:
        raise RuntimeError("R17 Lion8bit min_8bit_size must remain 4096")
    aux_groups = getattr(mapping["aux_lion8bit"], "param_groups", None)
    if not isinstance(aux_groups, list) or len(aux_groups) != 1:
        raise RuntimeError("R17 Lion8bit auxiliary recipe requires one parameter group")
    aux_group = aux_groups[0]
    aux_fixed = (
        tuple(float(value) for value in aux_group.get("betas", ())),
        float(aux_group.get("weight_decay", float("nan"))),
        float(aux_group.get("base_lr", float("nan"))),
        aux_group.get("role"),
    )
    expected_aux_fixed = (
        (0.9, 0.99),
        PRODUCTION_AUX_WEIGHT_DECAY,
        PRODUCTION_AUX_LR,
        "aux_lion8bit",
    )
    aux_lr = float(aux_group.get("lr", float("nan")))
    if aux_fixed != expected_aux_fixed or not (
        math.isfinite(aux_lr) and 0.0 < aux_lr <= PRODUCTION_AUX_LR
    ):
        raise RuntimeError(
            "R17 Lion8bit auxiliary recipe drifted: "
            f"fixed={aux_fixed} expected={expected_aux_fixed} lr={aux_lr}"
        )
    diagnostics = mapping["muon"].diagnostics()
    print(
        "R17 optimizer verified | keys=muon,aux_lion8bit | "
        f"raw_host_fp32={diagnostics['host_pinned_gib']:.3f}GiB | "
        f"slabs={diagnostics['slab_count']}x{diagnostics['slab_mib_each']:.3f}MiB | "
        f"ns_group={diagnostics['group_size']} max_min_dim={diagnostics['group_max_min_dim']} "
        f"groups={diagnostics['group_count']}"
    )
    return diagnostics


def prepare_r17_muon_checkpoint(composite_optimizer: Any) -> None:
    mapping = _named_optimizer_map(composite_optimizer)
    mapping["muon"].prepare_checkpoint()


def prefetch_r17_muon_h2d(composite_optimizer: Any) -> None:
    mapping = _named_optimizer_map(composite_optimizer)
    mapping["muon"].prefetch_next_step_h2d()


def r17_muon_diagnostics(composite_optimizer: Any) -> dict[str, Any]:
    return _named_optimizer_map(composite_optimizer)["muon"].diagnostics()


# =============================================================================
# Inlined module: r20_runtime_audit
# =============================================================================

"""Hard CUDA-allocator and driver-memory envelope for R20."""


import os
from typing import Any

import torch


_REPORTS: list[dict[str, Any]] = []
_AUDIT_CALL_COUNT = 0
_MEMORY_STABILITY_BASELINE: dict[str, float | int] | None = None


def sample_r20_memory_budget_light() -> dict[str, Any]:
    """Allocator-only sample without a driver mem_get_info call or console output."""
    if not torch.cuda.is_available():
        raise RuntimeError("R22 light memory sample requires CUDA")
    device = torch.device("cuda:0")
    current_allocated_gib = torch.cuda.memory_allocated(device) / 1024**3
    current_reserved_gib = torch.cuda.memory_reserved(device) / 1024**3
    peak_allocated_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    peak_reserved_gib = torch.cuda.max_memory_reserved(device) / 1024**3
    last = _REPORTS[-1] if _REPORTS else {}
    return {
        "call_index": int(_AUDIT_CALL_COUNT),
        "physical_gib": float(last.get("physical_gib", torch.cuda.get_device_properties(device).total_memory / 1024**3)),
        "driver_total_gib": float(last.get("driver_total_gib", 0.0)),
        "driver_free_gib": float(last.get("driver_free_gib", 0.0)),
        "current_allocated_gib": current_allocated_gib,
        "current_reserved_gib": current_reserved_gib,
        "peak_allocated_gib": peak_allocated_gib,
        "peak_reserved_gib": peak_reserved_gib,
        "light_sample": True,
    }


# =============================================================================
# Inlined module: kda_fused_conv_l2norm_d128
# =============================================================================

"""SM120 production-shape fusion for KDA QKV short-conv and Q/K L2Norm."""


import torch
import triton
import triton.language as tl
try:
    from causal_conv1d.cpp_functions import causal_conv1d_bwd_function
except Exception as _causal_bwd_exc:
    raise RuntimeError(
        "Production fused KDA conv backward requires the Dao causal-conv1d CUDA "
        "extension for the legacy A/B path. Install causal-conv1d==1.6.2.post1 "
        "into the same environment, then run ./validate_env.sh."
    ) from _causal_bwd_exc

_R29_SPLIT_CONV_BWD = os.environ.get("R29_SPLIT_CONV_BWD", "1") == "1"
_R29_SPLIT_CONV_EXT = None  # split-dao3 uses the installed Dao kernel directly.
# Logical-context KDA uses the same fused conv+L2Norm/split-Dao frontend with a
# carried conv prefix, and memoizes packed Aqk/Akk across checkpoint replay.
_KDA_LOGICAL_FUSED_CONV = os.environ.get("KDA_LOGICAL_FUSED_CONV", "1") == "1"
_KDA_LOGICAL_A_MEMO = os.environ.get("KDA_LOGICAL_A_MEMO", "0") == "1"

# R29 split-gradient backward: keep dq/dk/dv split all the way into the
# already-optimized Dao causal-conv CUDA kernel.  The convolution is depthwise,
# so the Q/K/V channel ranges are mathematically independent.  Passing three
# channel-last views deletes the large dconv pack while retaining Dao's tuned
# backward implementation.  dx is preallocated once and each call writes its
# own channel slice directly.
KDA_FUSED_CONV_L2NORM_TUNING_ID = (
    "sm120-b1-t16383or16384-h20-d128-w4-bf16-pregrad-v5-split-dao3"
    if _R29_SPLIT_CONV_BWD
    else "sm120-b1-t16383or16384-h20-d128-w4-bf16-pregrad-v4-envpack"
)
_B, _H, _D, _W = 1, 20, 128, 4
_C = 3 * _H * _D
_TRAINING_TOKENS = (16383, 16384)
_FWD_BT, _FWD_WARPS = 64, 4
_BWD_BT = int(os.environ.get("KDA_FUSED_CONV_PACK_BT", "32"))
_BWD_WARPS = int(os.environ.get("KDA_FUSED_CONV_PACK_WARPS", "4"))
if _BWD_BT not in (8, 16, 32, 64):
    raise RuntimeError("KDA_FUSED_CONV_PACK_BT must be one of 8,16,32,64")
if _BWD_WARPS not in (1, 2, 4, 8):
    raise RuntimeError("KDA_FUSED_CONV_PACK_WARPS must be one of 1,2,4,8")


@triton.jit(do_not_specialize=["T"])
def _fused_conv_l2norm_d128_fwd_kernel(
    x,
    prefix,
    weight,
    bias,
    q,
    k,
    v,
    q_rstd,
    k_rstd,
    T,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    EPS: tl.constexpr,
    BT: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_sh = tl.program_id(1)
    i_stream = i_sh // H
    i_h = i_sh - i_stream * H
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, 128)
    m_t = o_t < T
    m_d = o_d < D
    i_c = i_stream * H * D + i_h * D + o_d

    b_bias = tl.load(bias + i_c, mask=m_d, other=0.0).to(tl.float32)
    b_y = tl.zeros([BT, 128], dtype=tl.float32) + b_bias[None, :]
    for i_w in range(W):
        i_src_t = o_t - (W - 1 - i_w)
        m_src = m_t & (i_src_t >= 0)
        p_x = x + i_src_t[:, None] * C + i_c[None, :]
        b_x = tl.load(
            p_x,
            mask=m_src[:, None] & m_d[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_PREFIX:
            # Logical-context carry: the previous chunk's last W-1 conv inputs,
            # stored [B, W-1, C], replace the causal zero padding.
            m_pre = m_t & (i_src_t < 0)
            p_pre = prefix + (i_src_t + (W - 1))[:, None] * C + i_c[None, :]
            b_x += tl.load(
                p_pre,
                mask=m_pre[:, None] & m_d[None, :],
                other=0.0,
            ).to(tl.float32)
        b_w = tl.load(weight + i_c * W + i_w, mask=m_d, other=0.0).to(tl.float32)
        b_y += b_x * b_w[None, :]

    b_y = b_y * (1.0 / (1.0 + tl.exp(-b_y)))
    # Match the original Dao-conv -> BF16 tensor -> FLA-L2Norm boundary.
    b_y = b_y.to(tl.bfloat16).to(tl.float32)
    o_out = o_t[:, None] * (H * D) + i_h * D + o_d[None, :]
    m_out = m_t[:, None] & m_d[None, :]
    b_rstd = tl.zeros([BT], dtype=tl.float32)
    if i_stream < 2:
        b_rstd = 1.0 / tl.sqrt(tl.sum(b_y * b_y, axis=1) + EPS)
        b_y *= b_rstd[:, None]
    if i_stream == 0:
        tl.store(q + o_out, b_y.to(q.dtype.element_ty), mask=m_out)
        tl.store(q_rstd + o_t * H + i_h, b_rstd, mask=m_t)
    elif i_stream == 1:
        tl.store(k + o_out, b_y.to(k.dtype.element_ty), mask=m_out)
        tl.store(k_rstd + o_t * H + i_h, b_rstd, mask=m_t)
    else:
        tl.store(v + o_out, b_y.to(v.dtype.element_ty), mask=m_out)


@triton.jit(do_not_specialize=["T"])
def _pack_qkv_bwd_d128_kernel(
    dq,
    dk,
    dv,
    dconv,
    T,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_sh = tl.program_id(1)
    i_stream = i_sh // H
    i_h = i_sh - i_stream * H
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, 128)
    m_t = o_t < T
    m_d = o_d < D
    m = m_t[:, None] & m_d[None, :]
    o_head = o_t[:, None] * (H * D) + i_h * D + o_d[None, :]
    if i_stream == 0:
        b_out = tl.load(dq + o_head, mask=m, other=0.0)
    elif i_stream == 1:
        b_out = tl.load(dk + o_head, mask=m, other=0.0)
    else:
        b_out = tl.load(dv + o_head, mask=m, other=0.0)

    o_combined = (
        o_t[:, None] * C
        + i_stream * H * D
        + i_h * D
        + o_d[None, :]
    )
    tl.store(dconv + o_combined, b_out.to(dconv.dtype.element_ty), mask=m)


def _validate(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> None:
    if x.ndim != 3 or x.shape[0] != _B or x.shape[1] not in _TRAINING_TOKENS or x.shape[2] != _C:
        raise ValueError(
            "fused KDA conv+L2Norm requires "
            f"x=[{_B}, T, {_C}] with T in {_TRAINING_TOKENS}, got {tuple(x.shape)}"
        )
    if tuple(weight.shape) != (_C, _W) or tuple(bias.shape) != (_C,):
        raise ValueError(
            f"fused KDA conv+L2Norm requires weight/bias={(_C, _W)}/{(_C,)}, "
            f"got {tuple(weight.shape)}/{tuple(bias.shape)}"
        )
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or bias.dtype != x.dtype:
        raise TypeError("fused KDA conv+L2Norm requires BF16 x/weight/bias")
    if not x.is_cuda or not weight.is_cuda or not bias.is_cuda:
        raise RuntimeError("fused KDA conv+L2Norm requires CUDA tensors")
    if x.device != weight.device or x.device != bias.device:
        raise RuntimeError("fused KDA conv+L2Norm tensors must share a CUDA device")
    if torch.cuda.get_device_capability(x.device) != (12, 0):
        raise RuntimeError("fused KDA conv+L2Norm is restricted to SM120")
    if not x.is_contiguous() or not weight.is_contiguous() or not bias.is_contiguous():
        raise RuntimeError("fused KDA conv+L2Norm requires contiguous inputs")


def _validate_prefix(prefix: torch.Tensor | None, x: torch.Tensor) -> None:
    if prefix is None:
        return
    if tuple(prefix.shape) != (_B, _W - 1, _C):
        raise ValueError(
            f"fused KDA conv prefix must be [{_B}, {_W - 1}, {_C}], got {tuple(prefix.shape)}"
        )
    if prefix.dtype != x.dtype or prefix.device != x.device or not prefix.is_contiguous():
        raise ValueError("fused KDA conv prefix must be contiguous and match x dtype/device")
    if prefix.requires_grad:
        raise ValueError("fused KDA conv prefix is detached logical history")


class _FusedConvL2NormD128Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                prefix: torch.Tensor | None = None):
        _validate(x, weight, bias)
        _validate_prefix(prefix, x)
        ctx.set_materialize_grads(False)
        T = x.shape[1]
        q = torch.empty((_B, T, _H, _D), device=x.device, dtype=x.dtype)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        q_rstd = torch.empty((_B, T, _H), device=x.device, dtype=torch.float32)
        k_rstd = torch.empty_like(q_rstd)
        _fused_conv_l2norm_d128_fwd_kernel[(triton.cdiv(T, _FWD_BT), 3 * _H)](
            x=x,
            prefix=x if prefix is None else prefix,
            weight=weight,
            bias=bias,
            q=q,
            k=k,
            v=v,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            T=T,
            C=_C,
            H=_H,
            D=_D,
            W=_W,
            EPS=1e-6,
            BT=_FWD_BT,
            HAS_PREFIX=prefix is not None,
            num_warps=_FWD_WARPS,
        )
        ctx.save_for_backward(x, weight, bias, prefix)
        return q, k, v, q_rstd, k_rstd

    @staticmethod
    def backward(
        ctx,
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        dq_rstd: torch.Tensor | None,
        dk_rstd: torch.Tensor | None,
    ):
        x, weight, bias, prefix = ctx.saved_tensors
        if dq is None or dk is None or dv is None:
            raise RuntimeError("fused KDA conv+L2Norm requires q/k/v gradients")
        T = x.shape[1]
        # The exact-KDA L2Norm backward normally produces contiguous tensors.
        # Avoid launching three redundant contiguous copies on the hot path.
        if not dq.is_contiguous():
            dq = dq.contiguous()
        if not dk.is_contiguous():
            dk = dk.contiguous()
        if not dv.is_contiguous():
            dv = dv.contiguous()
        if _R29_SPLIT_CONV_BWD:
            stream_channels = _H * _D
            dx = torch.empty_like(x)
            dweight_parts = []
            dbias_parts = []
            for stream_idx, grad in enumerate((dq, dk, dv)):
                c0 = stream_idx * stream_channels
                c1 = c0 + stream_channels
                x_part = x[..., c0:c1].transpose(1, 2)
                grad_part = grad.reshape(_B, T, stream_channels).transpose(1, 2)
                dx_part = dx[..., c0:c1].transpose(1, 2)
                # Dao channel-last initial state: [B, C, W-1] with stride(1)=1.
                init_part = None if prefix is None else prefix[..., c0:c1].transpose(1, 2)
                _, dw_part, db_part, _ = causal_conv1d_bwd_function(
                    x_part,
                    weight[c0:c1],
                    bias[c0:c1],
                    grad_part,
                    None,
                    init_part,
                    None,
                    dx_part,
                    False,
                    True,
                )
                dweight_parts.append(dw_part)
                dbias_parts.append(db_part)
            return dx, torch.cat(dweight_parts, dim=0), torch.cat(dbias_parts, dim=0), None

        # Explicit A/B fallback only. Production r29_fused never allocates dconv.
        dconv = torch.empty_like(x)
        _pack_qkv_bwd_d128_kernel[(triton.cdiv(T, _BWD_BT), 3 * _H)](
            dq=dq,
            dk=dk,
            dv=dv,
            dconv=dconv,
            T=T,
            C=_C,
            H=_H,
            D=_D,
            BT=_BWD_BT,
            num_warps=_BWD_WARPS,
            num_stages=1,
        )
        dx_c, dweight, dbias, _ = causal_conv1d_bwd_function(
            x.transpose(1, 2),
            weight,
            bias,
            dconv.transpose(1, 2),
            None,
            None if prefix is None else prefix.transpose(1, 2),
            None,
            None,
            False,
            True,
        )
        return dx_c.transpose(1, 2), dweight, dbias, None


@torch._dynamo.disable
def fused_causal_conv_qkv_l2norm_d128(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    prefix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized Q/K, V and FP32 reciprocal norms for exact KDA backward.

    ``prefix`` is the detached logical-context conv carry ``[B, W-1, C]`` (the
    previous chunk's last conv inputs); ``None`` is causal zero padding.
    """
    return _FusedConvL2NormD128Function.apply(x, weight, bias, prefix)


def _logical_fused_conv_prefix(
    cache: torch.Tensor | None,
    x: torch.Tensor,
    width: int,
) -> torch.Tensor | None:
    """Convert a Dao-layout conv carry ``[B, C, >=W-1]`` to the fused ``[B, W-1, C]``."""
    if cache is None:
        return None
    width = int(width)
    if cache.ndim != 3 or cache.shape[0] != x.shape[0] or cache.shape[1] != x.shape[-1]:
        raise RuntimeError(
            f"logical KDA conv carry must be [B, C, W-1] matching x, got {tuple(cache.shape)}"
        )
    if cache.shape[-1] < width - 1:
        raise RuntimeError(
            f"logical KDA conv carry width {cache.shape[-1]} is smaller than required {width - 1}"
        )
    prefix = cache[..., -(width - 1):].detach().transpose(1, 2)
    if prefix.dtype != x.dtype or prefix.device != x.device:
        prefix = prefix.to(device=x.device, dtype=x.dtype)
    if not prefix.is_contiguous():
        prefix = prefix.contiguous()
    return prefix


# =============================================================================
# Formal training source with the former speedup.py patches materialized
# =============================================================================

import math
import time
import os
import random
import contextlib
import inspect
import importlib
import importlib.metadata as importlib_metadata
import logging
import multiprocessing as mp
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
from speed.landmark.api import exact_landmark_attention
from speed.landmark.training import (
    LandmarkTrainingGeometry,
    augment_training_sequence,
    gather_training_real_states,
)
from speed.logical_context import (
    LogicalContextGeometry,
    normalize_dao_conv_initial_state,
    detach_state_tree,
    packed_lm_chunk_advance,
    retain_detached_kv_tail,
)
import triton
import triton.language as tl
import numpy as np
from torch.utils.data import IterableDataset, DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from datasets import load_dataset
from torch.optim.optimizer import Optimizer
import torch.utils.checkpoint as checkpoint


CHECKPOINT_DETERMINISM_CHECK = os.environ.get(
    "CHECKPOINT_DETERMINISM_CHECK",
    "none" if os.environ.get("USE_TORCH_COMPILE", "1") == "1" else "default",
).lower()
CHECKPOINT_PRESERVE_RNG_STATE = os.environ.get("CHECKPOINT_PRESERVE_RNG_STATE", "0") == "1"
CHECKPOINT_USE_REENTRANT = os.environ.get("CHECKPOINT_USE_REENTRANT", "0") == "1"


# Nsight capture controls are inert during normal training.  They allow a
# bounded group of microbatches to be captured without tracing initialization
# or changing the formal recipe.
NSYS_NVTX = os.environ.get("NSYS_NVTX", "0") == "1"
NSYS_CAPTURE = os.environ.get("NSYS_CAPTURE", "0") == "1"
NSYS_PROFILE_OPT_STEP = max(1, int(os.environ.get("NSYS_PROFILE_OPT_STEP", "1")))
NSYS_CAPTURE_MICROBATCHES = max(1, int(os.environ.get("NSYS_CAPTURE_MICROBATCHES", "4")))
TORCH_PROFILE = os.environ.get("TORCH_PROFILE", "0") == "1"
TORCH_PROFILE_OPT_STEP = max(1, int(os.environ.get("TORCH_PROFILE_OPT_STEP", "2")))
TORCH_PROFILE_MICROBATCHES = max(1, int(os.environ.get("TORCH_PROFILE_MICROBATCHES", "4")))
TORCH_PROFILE_OUTPUT = os.environ.get("TORCH_PROFILE_OUTPUT", "/tmp/kda-torch-profile")
_PERF_ANALYSIS_RUN = os.environ.get("PERF_ANALYSIS_RUN", "0") == "1"
if (
    not _PERF_ANALYSIS_RUN
    and (NSYS_NVTX, NSYS_CAPTURE, NSYS_PROFILE_OPT_STEP, NSYS_CAPTURE_MICROBATCHES,
         TORCH_PROFILE, TORCH_PROFILE_OPT_STEP, TORCH_PROFILE_MICROBATCHES,
         TORCH_PROFILE_OUTPUT) != (False, False, 1, 4, False, 2, 4, '/tmp/kda-torch-profile')
):
    raise RuntimeError('R17 profiling environment must remain disabled/default')


# Replaced by the package copy (AST-equivalence verified).
from train.common import nvtx_range  # noqa: E402


def nsys_profiler_start():
    if NSYS_CAPTURE and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.profiler.start()


def nsys_profiler_stop():
    if NSYS_CAPTURE and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()


def activation_checkpoint(fn, *args):
    # FP8 A/B runs still use Transformer Engine so its quantization global state
    # is preserved across recompute.  R26 production deliberately disables FP8;
    # in that mode a native torch non-reentrant checkpoint is the correct path.
    if USE_TE and TE_FP8_RUNTIME_ENABLED and hasattr(te, "checkpoint"):
        return te.checkpoint(
            fn,
            *args,
            use_reentrant=CHECKPOINT_USE_REENTRANT,
        )

    if CHECKPOINT_USE_REENTRANT:
        return checkpoint.checkpoint(
            fn,
            *args,
            use_reentrant=True,
            preserve_rng_state=CHECKPOINT_PRESERVE_RNG_STATE,
        )
    kwargs = {
        "use_reentrant": False,
        "preserve_rng_state": CHECKPOINT_PRESERVE_RNG_STATE,
        "context_fn": _loop_checkpoint_context_fn(),
    }
    if CHECKPOINT_DETERMINISM_CHECK in ("default", "none"):
        kwargs["determinism_check"] = CHECKPOINT_DETERMINISM_CHECK
    else:
        raise RuntimeError("CHECKPOINT_DETERMINISM_CHECK must be one of: default, none")
    return checkpoint.checkpoint(fn, *args, **kwargs)


# ===========================================================================
# Optional NVIDIA Transformer Engine backend
#   - fused RMSNorm in BF16/FP16
#   - TE Linear modules under TE FP8 autocast
# ===========================================================================
USE_TE = False
TE_IMPORT_ERROR = None
TE_VERSION = None
TE_FP8_RUNTIME_ENABLED = False
TE_FP8_RECIPE_OBJECT = None
TE_FP8_CACHE_WEIGHTS = True
TE_FIRST_MICROBATCH = None
FUSED_MLP_STATE_MIGRATED = False
TE_RMSNORM_BACKEND = os.environ.get("RMSNORM_BACKEND", "auto").lower()
try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format as TEFormat
    from transformer_engine.common.recipe import DelayedScaling as TEDelayedScaling
    try:
        from transformer_engine.common.recipe import Float8CurrentScaling as TEFloat8CurrentScaling
    except Exception:
        TEFloat8CurrentScaling = None
    try:
        from transformer_engine.common.recipe import MXFP8BlockScaling as TEMXFP8BlockScaling
    except Exception:
        TEMXFP8BlockScaling = None
    try:
        from importlib.metadata import version as _package_version
        TE_VERSION = _package_version("transformer-engine")
    except Exception:
        TE_VERSION = "unknown"
    USE_TE = True
    print(f"✅ NVIDIA Transformer Engine detected: version={TE_VERSION}.")
except Exception as e:
    TE_IMPORT_ERROR = repr(e)
    print(f"⚠️ NVIDIA Transformer Engine unavailable: {TE_IMPORT_ERROR}")


def set_te_first_microbatch(is_first):
    """Tell TE Linear whether weights may be reused across grad-accum microbatches."""
    global TE_FIRST_MICROBATCH
    if TE_FP8_RUNTIME_ENABLED and TE_FP8_CACHE_WEIGHTS:
        TE_FIRST_MICROBATCH = bool(is_first)
    else:
        TE_FIRST_MICROBATCH = None


def te_fp8_autocast_context():
    """Version-compatible TE quantization autocast context."""
    if not (USE_TE and TE_FP8_RUNTIME_ENABLED):
        return contextlib.nullcontext()
    if hasattr(te, "autocast"):
        return te.autocast(enabled=True, recipe=TE_FP8_RECIPE_OBJECT)
    return te.fp8_autocast(enabled=True, fp8_recipe=TE_FP8_RECIPE_OBJECT)


if USE_TE:
    class TEManagedLinear(te.Linear):
        """TE Linear that enables FP8 weight-cache reuse across microbatches."""
        def forward(self, inp):
            first_microbatch = TE_FIRST_MICROBATCH if self.training else None
            return super().forward(inp, is_first_microbatch=first_microbatch)


    class FusedRMSNormSiLUMLP(te.LayerNormMLP):
        """TE fused RMSNorm -> FC1 -> SiLU -> FC2 with legacy-weight helpers."""
        is_fused_mlp = True

        def __init__(self, hidden_size, intermediate_size, eps=1e-5, bias=False):
            super().__init__(
                int(hidden_size),
                int(intermediate_size),
                eps=float(eps),
                bias=bool(bias),
                normalization="RMSNorm",
                activation="silu",
                return_bias=False,
                return_layernorm_output=False,
                device="cpu",
                params_dtype=torch.float32,
            )
            self.hidden_size = int(hidden_size)
            self.intermediate_size = int(intermediate_size)
            self.eps = float(eps)

        def forward(self, inp):
            first_microbatch = TE_FIRST_MICROBATCH if self.training else None
            out = super().forward(inp, is_first_microbatch=first_microbatch)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out

        def _parameter_by_candidates(self, *names):
            for name in names:
                value = getattr(self, name, None)
                if isinstance(value, torch.nn.Parameter):
                    return value
            return None

        def norm_weight_parameter(self):
            return self._parameter_by_candidates("layer_norm_weight", "layernorm_weight", "norm_weight")

        def fc1_weight_parameter(self):
            return self._parameter_by_candidates("fc1_weight", "linear1_weight")

        def fc2_weight_parameter(self):
            return self._parameter_by_candidates("fc2_weight", "linear2_weight")

        @torch.no_grad()
        def reset_fused_parameters(self, std):
            norm = self.norm_weight_parameter()
            fc1 = self.fc1_weight_parameter()
            fc2 = self.fc2_weight_parameter()
            if norm is None or fc1 is None or fc2 is None:
                names = [name for name, _ in self.named_parameters(recurse=False)]
                raise RuntimeError(
                    "Transformer Engine LayerNormMLP parameter layout is unsupported; "
                    f"direct parameters={names}"
                )
            norm.fill_(1.0)
            torch.nn.init.normal_(fc1, mean=0.0, std=float(std))
            torch.nn.init.normal_(fc2, mean=0.0, std=float(std))
            for name, param in self.named_parameters():
                if "bias" in name and param is not None:
                    param.zero_()

        @torch.no_grad()
        def copy_from_reference(self, norm, fc1, fc2):
            nw = self.norm_weight_parameter()
            w1 = self.fc1_weight_parameter()
            w2 = self.fc2_weight_parameter()
            if nw is None or w1 is None or w2 is None:
                raise RuntimeError("Could not resolve TE LayerNormMLP parameters")
            nw.copy_(norm.weight)
            w1.copy_(fc1.weight)
            w2.copy_(fc2.weight)
else:
    TEManagedLinear = None
    FusedRMSNormSiLUMLP = None

# ===========================================================================
# Optional fused / cut cross entropy backends
# ===========================================================================
# Priority:
#   1) Explicit fused CE backend selected by LOSS_BACKEND env var.
#   2) Cut Cross Entropy: computes linear CE without materializing full logits.
#   3) Safe eager chunked CE fallback: not ideal, but kept outside torch.compile.

LOSS_REQUIRE_BACKEND = os.environ.get("LOSS_REQUIRE_BACKEND", "0") == "1"
LOSS_VALIDATION_ATOL = float(os.environ.get("LOSS_VALIDATION_ATOL", "0.05"))
LOSS_VALIDATION_RTOL = float(os.environ.get("LOSS_VALIDATION_RTOL", "0.01"))

USE_LIGER_FLCE = False
LIGER_FLCE_IMPORT_ERROR = None
try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    USE_LIGER_FLCE = True
    print("✅ Liger FusedLinearCrossEntropyLoss detected.")
except Exception as e:
    LIGER_FLCE_IMPORT_ERROR = repr(e)
    print(f"⚠️ Liger FusedLinearCrossEntropyLoss unavailable: {LIGER_FLCE_IMPORT_ERROR}")

USE_CUT_CE = False
CUT_CE_IMPORT_ERROR = None
CUT_CE_VERSION = None
CUT_CE_SOURCE = None
CUTCE_SM120_STATIC_TUNED = False
CUTCE_SM120_STATIC_TUNING_ID = None
try:
    from cut_cross_entropy import linear_cross_entropy, LinearCrossEntropyImpl
    from cut_cross_entropy import tl_autotune as _cutce_tl_autotune
    CUT_CE_VERSION = importlib_metadata.version("cut-cross-entropy")
    CUT_CE_SOURCE = inspect.getsourcefile(linear_cross_entropy)
    CUTCE_SM120_STATIC_TUNED = bool(
        getattr(_cutce_tl_autotune, "SM120_STATIC_TUNED", False)
    )
    CUTCE_SM120_STATIC_TUNING_ID = getattr(
        _cutce_tl_autotune, "SM120_STATIC_TUNING_ID", None
    )
    USE_CUT_CE = True
    print(
        f"✅ Cut Cross Entropy detected: version={CUT_CE_VERSION} | "
        f"source={CUT_CE_SOURCE} | sm120_static={CUTCE_SM120_STATIC_TUNED}."
    )
except Exception as e:
    CUT_CE_IMPORT_ERROR = repr(e)
    print(f"⚠️ Cut Cross Entropy unavailable: {CUT_CE_IMPORT_ERROR}")

try:
    from cut_cross_entropy.dense import dense_ignore_linear_cross_entropy
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = True
    CUTCE_DENSE_IGNORE_GRAPH_ERROR = None
except Exception as e:
    dense_ignore_linear_cross_entropy = None
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = False
    CUTCE_DENSE_IGNORE_GRAPH_ERROR = repr(e)

CUTCE_IMPL = os.environ.get("CUTCE_IMPL", "cce").strip().lower()
CUTCE_REQUIRE_SM120_STATIC = os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0") == "1"
CUTCE_REQUIRED_SM120_TUNING_ID = os.environ.get(
    "CUTCE_REQUIRED_SM120_TUNING_ID", ""
).strip()
CUTCE_FUSE_MAIN_MTP = os.environ.get("CUTCE_FUSE_MAIN_MTP", "0") == "1"
_CUTCE_DENSE_IGNORE_RAW = os.environ.get("CUTCE_DENSE_IGNORE", "1")
if _CUTCE_DENSE_IGNORE_RAW not in ("0", "1"):
    raise RuntimeError("CUTCE_DENSE_IGNORE must be 0 or 1")
CUTCE_DENSE_IGNORE = _CUTCE_DENSE_IGNORE_RAW == "1"
if CUTCE_DENSE_IGNORE and not CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE:
    raise RuntimeError(f"Dense-ignore CutCE required but unavailable: {CUTCE_DENSE_IGNORE_GRAPH_ERROR}")
if CUTCE_REQUIRE_SM120_STATIC and not CUTCE_SM120_STATIC_TUNED:
    raise RuntimeError(
        "CUTCE_REQUIRE_SM120_STATIC=1 but the validated RTX 5090 CutCE overlay "
        "was not imported; refusing the generic heuristic path"
    )
if (
    CUTCE_REQUIRE_SM120_STATIC
    and CUTCE_REQUIRED_SM120_TUNING_ID
    and CUTCE_SM120_STATIC_TUNING_ID != CUTCE_REQUIRED_SM120_TUNING_ID
):
    raise RuntimeError(
        "CutCE SM120 tuning ID mismatch: "
        f"expected={CUTCE_REQUIRED_SM120_TUNING_ID!r}, "
        f"actual={CUTCE_SM120_STATIC_TUNING_ID!r}"
    )
_cutce_filter_raw = os.environ.get("CUTCE_FILTER_EPS", "high").strip().lower()
if _cutce_filter_raw in ("high", "auto"):
    CUTCE_FILTER_EPS = _cutce_filter_raw
elif _cutce_filter_raw in ("none", "null", "off"):
    CUTCE_FILTER_EPS = None
else:
    try:
        CUTCE_FILTER_EPS = float(_cutce_filter_raw)
    except ValueError as exc:
        raise RuntimeError(
            "CUTCE_FILTER_EPS must be high, auto, none, or a non-negative float"
        ) from exc
    if CUTCE_FILTER_EPS < 0:
        raise RuntimeError("CUTCE_FILTER_EPS must be non-negative")


def cutce_call_kwargs(ignore_index, reduction):
    """Return an explicit, version-stable CutCE execution policy."""
    if not USE_CUT_CE:
        raise RuntimeError("Cut Cross Entropy is unavailable")
    signature = inspect.signature(linear_cross_entropy)
    missing = [name for name in ("impl", "filter_eps") if name not in signature.parameters]
    if missing:
        raise RuntimeError(
            "Installed CutCE lacks required explicit controls: " + ", ".join(missing)
        )
    available_impls = {member.name.lower() for member in LinearCrossEntropyImpl}
    if CUTCE_IMPL not in available_impls:
        raise RuntimeError(
            f"CUTCE_IMPL={CUTCE_IMPL!r} is unavailable in CutCE {CUT_CE_VERSION}; "
            f"available={sorted(available_impls)}"
        )
    return {
        "ignore_index": ignore_index,
        "reduction": reduction,
        "impl": CUTCE_IMPL,
        "filter_eps": CUTCE_FILTER_EPS,
    }


# ===========================================================================
# Optional bitsandbytes Lion-8bit optimizer backend
# ===========================================================================
USE_BNB = False
BNB_IMPORT_ERROR = None
try:
    import bitsandbytes as bnb
    USE_BNB = True
    print("✅ bitsandbytes detected. Lion8bit optimizer is available.")
except Exception as e:
    BNB_IMPORT_ERROR = repr(e)
    print(f"⚠️ bitsandbytes unavailable: {BNB_IMPORT_ERROR}")


# ===========================================================================
# Optional FlashAttention backend for periodic Native MLA layers
# ===========================================================================
USE_FLASH_ATTN = False
FLASH_ATTN_IMPORT_ERROR = None
FLASH_ATTN_PACKAGE_SOURCE = "unavailable"
FLASH_ATTN_EXTENSION_SOURCE = "unavailable"
FLASH_ATTN_REQUIRE_SM120_TUNE = os.environ.get("FLASH_ATTN_REQUIRE_SM120_TUNE", "0") == "1"
FLASH_ATTN_SM120_REQUIRED_MARKER = os.environ.get(
    "FLASH_ATTN_SM120_REQUIRED_MARKER",
    "flash-attn-2.8.3-sm120-tune-overlay",
).strip()
FLASH_ATTN_SM120_FWD_CONFIG = os.environ.get("FLASH_ATTN_SM120_FWD64_CONFIG", "").strip()
FLASH_ATTN_SM120_BWD_CONFIG = os.environ.get("FLASH_ATTN_SM120_BWD64_CONFIG", "").strip()
try:
    import flash_attn
    import flash_attn_2_cuda
    from flash_attn import flash_attn_func
    FLASH_ATTN_PACKAGE_SOURCE = os.path.realpath(flash_attn.__file__)
    FLASH_ATTN_EXTENSION_SOURCE = os.path.realpath(flash_attn_2_cuda.__file__)
    if FLASH_ATTN_REQUIRE_SM120_TUNE:
        if not FLASH_ATTN_SM120_REQUIRED_MARKER:
            raise RuntimeError("FLASH_ATTN_SM120_REQUIRED_MARKER cannot be empty in strict mode")
        if FLASH_ATTN_SM120_REQUIRED_MARKER not in FLASH_ATTN_EXTENSION_SOURCE:
            raise RuntimeError(
                "Strict SM120 FlashAttention overlay was requested, but the loaded extension does not "
                f"contain marker {FLASH_ATTN_SM120_REQUIRED_MARKER!r}: {FLASH_ATTN_EXTENSION_SOURCE}"
            )
        expected_fwd = "m64n64"
        expected_bwd = "m128n64_qreg"
        if FLASH_ATTN_SM120_FWD_CONFIG != expected_fwd or FLASH_ATTN_SM120_BWD_CONFIG != expected_bwd:
            raise RuntimeError(
                "Strict SM120 FlashAttention requires the validated launch pair "
                f"{expected_fwd}/{expected_bwd}; got "
                f"{FLASH_ATTN_SM120_FWD_CONFIG or '<unset>'}/{FLASH_ATTN_SM120_BWD_CONFIG or '<unset>'}"
            )
    USE_FLASH_ATTN = True
    print(
        "✅ flash-attn detected. Native MLA layers can use flash_attn_func. "
        f"package={FLASH_ATTN_PACKAGE_SOURCE} | extension={FLASH_ATTN_EXTENSION_SOURCE} | "
        f"sm120_pair={FLASH_ATTN_SM120_FWD_CONFIG or 'upstream'}/"
        f"{FLASH_ATTN_SM120_BWD_CONFIG or 'upstream'} | strict={FLASH_ATTN_REQUIRE_SM120_TUNE}"
    )
except Exception as e:
    FLASH_ATTN_IMPORT_ERROR = repr(e)
    print(f"⚠️ flash-attn unavailable: {FLASH_ATTN_IMPORT_ERROR}. Native MLA will use SDPA fallback when allowed.")


# ===========================================================================
# Optional Flash Linear Attention KDA backend
# ===========================================================================
USE_FLA_KDA = False
FLA_KDA_IMPORT_ERROR = None
FLA_KDA_SUPPORTS_GATE_BETA_FUSION = False
FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE = False
FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM = False
FLA_KDA_API_SIGNATURE = "unavailable"
FLA_KDA_TILELANG_AVAILABLE = False
FLA_KDA_TILELANG_ERROR = None
FLA_DELTA_FORCE_BV_ACTIVE = None
FLA_DELTA_SOURCE = None
FLA_RTX5090_POLICY_ACTIVE = False
FLA_RTX5090_POLICY_ID = None
FLA_EXPECTED_VERSION = os.environ.get("FLA_REQUIRE_VERSION", "").strip()
KDA_REQUIRE_FLA = os.environ.get("KDA_REQUIRE_FLA", "0") == "1"
KDA_REQUIRE_GATE_BETA_FUSION = os.environ.get("KDA_REQUIRE_GATE_BETA_FUSION", "0") == "1"
KDA_REQUIRE_DISABLE_RECOMPUTE = os.environ.get("KDA_REQUIRE_DISABLE_RECOMPUTE", "0") == "1"
KDA_REQUIRE_DELTA_BV16 = os.environ.get("KDA_REQUIRE_DELTA_BV16", "0") == "1"
KDA_REQUIRE_RTX5090_POLICY = os.environ.get("KDA_REQUIRE_RTX5090_POLICY", "0") == "1"
FLA_REQUIRE_TILELANG = os.environ.get("FLA_REQUIRE_TILELANG", "0") == "1"
FLA_BACKEND_DISPATCH_DISABLED = os.environ.get("FLA_DISABLE_BACKEND_DISPATCH", "0") == "1"
FLA_TILELANG_ENABLED = os.environ.get("FLA_TILELANG", "1") != "0"
FLA_USE_TMA_ENABLED = os.environ.get("FLA_USE_TMA", "0") == "1"

if os.environ.get("FLA_BACKEND_LOG", "1") == "1":
    _fla_backend_logger = logging.getLogger("fla.ops.backends")
    _fla_backend_logger.setLevel(logging.INFO)
    if not _fla_backend_logger.handlers:
        _fla_backend_handler = logging.StreamHandler()
        _fla_backend_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        _fla_backend_logger.addHandler(_fla_backend_handler)
    _fla_backend_logger.propagate = False


def _distribution_version(name):
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


FLA_PACKAGE_VERSIONS = {
    "flash-linear-attention": _distribution_version("flash-linear-attention"),
    "fla-core": _distribution_version("fla-core"),
    "tilelang": _distribution_version("tilelang"),
}


def _probe_explicit_callable_keywords(fn, required_names):
    """Walk wrappers and require explicit API names rather than accepting **kwargs."""
    current = fn
    seen = set()
    observed = []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        try:
            signature = inspect.signature(current, follow_wrapped=False)
            observed.append(str(signature))
            parameters = signature.parameters
            if all(name in parameters for name in required_names):
                return True, str(signature)
        except (TypeError, ValueError) as exc:
            observed.append(f"<signature error: {exc!r}>")
        current = getattr(current, "__wrapped__", None)
    return False, " -> ".join(observed) if observed else "unavailable"


try:
    from fla.ops.kda import chunk_kda as fla_chunk_kda, fused_recurrent_kda as fla_fused_recurrent_kda
    _fla_delta_module = importlib.import_module("fla.ops.common.chunk_delta_h")
    _fla_chunk_bwd_module = importlib.import_module("fla.ops.kda.chunk_bwd")
    _fla_wy_fast_module = importlib.import_module("fla.ops.kda.wy_fast")
    FLA_DELTA_FORCE_BV_ACTIVE = getattr(_fla_delta_module, "KDA_DELTA_FORCE_BV", None)
    FLA_DELTA_SOURCE = inspect.getsourcefile(_fla_delta_module)

    # R24's package must own every KDA file whose launch policy is part of the
    # production contract.  This prevents a reinstall of fla-core from silently
    # switching us back to site-packages implementations.
    _kda_overlay_root = os.path.realpath(os.environ.get("KDA_D128_OVERLAY", ""))
    _policy_modules = (_fla_delta_module, _fla_chunk_bwd_module, _fla_wy_fast_module)
    _policy_sources = {
        module.__name__: os.path.realpath(inspect.getsourcefile(module) or "")
        for module in _policy_modules
    }
    if not _kda_overlay_root or any(
        not source.startswith(_kda_overlay_root + os.sep)
        for source in _policy_sources.values()
    ):
        raise RuntimeError(
            "R24 KDA overlay resolution failed; project-local modules were not imported: "
            f"overlay={_kda_overlay_root!r}, sources={_policy_sources}"
        )

    # The recurrence and chunk-bwd kernels retain the fixed SM120 policy.  The
    # historical WY source file was not present in the delivered directory, so R24
    # uses an exact-source-verified FLA-0.5.1 WY bridge and keeps its autotuner.
    # This is intentionally *not* mislabeled as a static kernel.
    _static_modules = (_fla_delta_module, _fla_chunk_bwd_module)
    _static_ids = {getattr(module, "RTX5090_STATIC_TUNING_ID", None) for module in _static_modules}
    _wy_policy_active = bool(getattr(_fla_wy_fast_module, "KDA_RTX5090_WY_POLICY_ACTIVE", False))
    _wy_policy_id = getattr(_fla_wy_fast_module, "RTX5090_WY_POLICY_ID", None)
    FLA_RTX5090_POLICY_ACTIVE = (
        all(bool(getattr(module, "KDA_RTX5090_STATIC", False)) for module in _static_modules)
        and len(_static_ids) == 1
        and None not in _static_ids
        and _wy_policy_active
        and bool(_wy_policy_id)
    )
    if FLA_RTX5090_POLICY_ACTIVE:
        FLA_RTX5090_POLICY_ID = f"{next(iter(_static_ids))}+{_wy_policy_id}"
    USE_FLA_KDA = True
    FLA_KDA_SUPPORTS_GATE_BETA_FUSION, FLA_KDA_API_SIGNATURE = _probe_explicit_callable_keywords(
        fla_chunk_kda,
        ("use_gate_in_kernel", "use_beta_sigmoid_in_kernel"),
    )
    FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE, _disable_recompute_signature = _probe_explicit_callable_keywords(
        fla_chunk_kda,
        ("disable_recompute",),
    )
    FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM, _precomputed_qk_norm_signature = _probe_explicit_callable_keywords(
        fla_chunk_kda,
        ("q_rstd_precomputed", "k_rstd_precomputed"),
    )
    if FLA_KDA_API_SIGNATURE == "unavailable":
        FLA_KDA_API_SIGNATURE = _disable_recompute_signature
    try:
        from fla.ops.kda.backends.tilelang import KDATileLangBackend
        FLA_KDA_TILELANG_AVAILABLE = bool(KDATileLangBackend.is_available())
    except Exception as e:
        FLA_KDA_TILELANG_ERROR = repr(e)

    if FLA_KDA_SUPPORTS_GATE_BETA_FUSION:
        print("fla-core KDA gate/beta in-kernel fusion API detected.")
    else:
        print("fla-core KDA gate/beta in-kernel fusion API unavailable. Precomputing gate/beta in PyTorch.")
    print(f"fla-core KDA disable_recompute support={FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE}.")
    print("✅ fla-core KDA kernels detected. Kimi Delta Attention will use chunk_kda/fused_recurrent_kda.")
except Exception as e:
    USE_FLA_KDA = False
    FLA_KDA_IMPORT_ERROR = repr(e)
    print(f"⚠️ fla-core KDA kernels unavailable: {FLA_KDA_IMPORT_ERROR}. Falling back to exact eager recurrent KDA.")

if KDA_REQUIRE_DELTA_BV16 and FLA_DELTA_FORCE_BV_ACTIVE != 16:
    raise RuntimeError(
        "KDA_REQUIRE_DELTA_BV16=1, but the hash-verified FLA delta-state patch "
        f"is not active (observed BV={FLA_DELTA_FORCE_BV_ACTIVE!r}, source={FLA_DELTA_SOURCE!r})"
    )
if KDA_REQUIRE_RTX5090_POLICY and not FLA_RTX5090_POLICY_ACTIVE:
    raise RuntimeError(
        "KDA_REQUIRE_RTX5090_POLICY=1, but the R24 SM120 KDA policy set is not active "
        "(delta/chunk fixed-static + verified FLA-0.5.1 WY autotune); "
        f"policy={FLA_RTX5090_POLICY_ID!r}"
    )

print(
    "FLA runtime: "
    f"flash-linear-attention={FLA_PACKAGE_VERSIONS['flash-linear-attention']} | "
    f"fla-core={FLA_PACKAGE_VERSIONS['fla-core']} | "
    f"tilelang={FLA_PACKAGE_VERSIONS['tilelang']} | "
    f"chunk_kda_signature={FLA_KDA_API_SIGNATURE}"
)
print(
    "FLA controls: "
    f"FLA_DISABLE_BACKEND_DISPATCH={int(FLA_BACKEND_DISPATCH_DISABLED)} | "
    f"FLA_TILELANG={int(FLA_TILELANG_ENABLED)} | "
    f"tilelang_backend_available={FLA_KDA_TILELANG_AVAILABLE} | "
    f"FLA_USE_TMA={int(FLA_USE_TMA_ENABLED)} | "
    f"delta_force_bv={FLA_DELTA_FORCE_BV_ACTIVE} | "
    f"rtx5090_policy={FLA_RTX5090_POLICY_ACTIVE}:{FLA_RTX5090_POLICY_ID} | "
    f"delta_source={FLA_DELTA_SOURCE}"
)

if not USE_FLA_KDA:
    raise RuntimeError('R17 exact KDA requires the frozen FLA chunk_kda')
fla_chunk_kda = install_r20_scoped_chunk_kda(fla_chunk_kda)
_FLA_TILELANG_DISPATCH_ASSERTED = False


def assert_fla_tilelang_dispatch_once():
    """Fail closed when TileLang was required but KDA backward used another backend."""
    global _FLA_TILELANG_DISPATCH_ASSERTED
    if _FLA_TILELANG_DISPATCH_ASSERTED or not FLA_REQUIRE_TILELANG:
        return
    try:
        from fla.ops.backends import BackendRegistry
        registry = BackendRegistry._registries.get("kda")
        logged = set() if registry is None else set(registry._logged)
    except Exception as exc:
        raise RuntimeError(f"Could not inspect FLA backend dispatch state: {exc!r}") from exc
    expected = "kda:chunk_kda_bwd_wy_dqkg_fused:tilelang"
    if expected not in logged:
        raise RuntimeError(
            "FLA_REQUIRE_TILELANG=1 but the first KDA backward did not record the TileLang "
            f"wy_dqkg backend. FLA dispatch records={sorted(logged)}"
        )
    _FLA_TILELANG_DISPATCH_ASSERTED = True
    print("Verified runtime dispatch: KDA wy_dqkg backward -> TileLang")


# ===========================================================================
# Optional Flash Linear Attention short convolution backend
# ===========================================================================
USE_FLA_CONV = False
FLA_CONV_IMPORT_ERROR = None
try:
    from fla.modules.convolution import causal_conv1d as fla_causal_conv1d
    USE_FLA_CONV = True
    print("✅ fla-core causal_conv1d detected. KDA frontend short conv can use FLA Triton.")
except Exception as e:
    FLA_CONV_IMPORT_ERROR = repr(e)
    print(f"⚠️ fla-core causal_conv1d unavailable: {FLA_CONV_IMPORT_ERROR}.")


# ===========================================================================
# Optional Dao-AILab causal-conv1d backend
# ===========================================================================
USE_CAUSAL_CONV1D = False
CAUSAL_CONV1D_IMPORT_ERROR = None
try:
    from causal_conv1d import causal_conv1d_fn
    USE_CAUSAL_CONV1D = True
    print("✅ causal-conv1d detected. KDA short conv can fuse causal padding + depthwise conv + SiLU.")
except Exception as e:
    CAUSAL_CONV1D_IMPORT_ERROR = repr(e)
    print(f"⚠️ Dao causal-conv1d unavailable: {CAUSAL_CONV1D_IMPORT_ERROR}. FLA/PyTorch short-conv backends remain available.")

# ===========================================================================
# Part 1: Triton RoPE Kernel (保持不变，性能极佳)
# ===========================================================================

# Production-shape fusion developed for the RTX 5090 training path. Its
# precomputed reciprocal norms use an explicitly probed FLA backward API.
# The fused D128 frontend is inlined above; keep the former optional-import
# state variables for compatibility with the original diagnostics.
USE_KDA_FUSED_CONV_L2NORM_D128 = True
KDA_FUSED_CONV_L2NORM_IMPORT_ERROR = None


@triton.jit
def _rope_kernel(
    q_ptr, cos_ptr, sin_ptr, out_ptr,
    stride_batch, stride_head, stride_dim,
    stride_out_batch, stride_out_head, stride_out_dim,
    seq_len, head_dim,
    BACKWARD_FLAG: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid_batch = tl.program_id(0)
    pid_head = tl.program_id(1)
    row_idx = pid_batch * stride_batch + pid_head * stride_head
    out_row_idx = pid_batch * stride_out_batch + pid_head * stride_out_head
    token_pos = pid_batch % seq_len
    off_half = tl.arange(0, BLOCK_SIZE)
    mask = off_half < (head_dim // 2)
    idx_half1, idx_half2 = off_half, off_half + (head_dim // 2)
    
    q1 = tl.load(q_ptr + row_idx + idx_half1 * stride_dim, mask=mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_ptr + row_idx + idx_half2 * stride_dim, mask=mask, other=0.0).to(tl.float32)
    
    cos_ptr_base = cos_ptr + token_pos * (head_dim // 2)
    sin_ptr_base = sin_ptr + token_pos * (head_dim // 2)
    c = tl.load(cos_ptr_base + off_half, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(sin_ptr_base + off_half, mask=mask, other=0.0).to(tl.float32)
    
    if BACKWARD_FLAG:
        out1, out2 = q1 * c + q2 * s, q2 * c - q1 * s
    else:
        out1, out2 = q1 * c - q2 * s, q1 * s + q2 * c
        
    tl.store(out_ptr + out_row_idx + idx_half1 * stride_out_dim, out1, mask=mask)
    tl.store(out_ptr + out_row_idx + idx_half2 * stride_out_dim, out2, mask=mask)

class TritonRoPEFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        B, S, H, D = x.shape
        x_reshaped = x.view(B*S, H, D).contiguous()
        out = torch.empty_like(x_reshaped)
        grid = (B * S, H)
        _rope_kernel[grid](x_reshaped, cos, sin, out, x_reshaped.stride(0), x_reshaped.stride(1), x_reshaped.stride(2),
                           out.stride(0), out.stride(1), out.stride(2), S, D, BACKWARD_FLAG=False, 
                           BLOCK_SIZE=triton.next_power_of_2(D // 2))
        return out.view(B, S, H, D)

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin = ctx.saved_tensors
        B, S, H, D = grad_output.shape
        grad_flat = grad_output.view(B*S, H, D).contiguous()
        grad_input = torch.empty_like(grad_flat)
        grid = (B * S, H)
        _rope_kernel[grid](grad_flat, cos, sin, grad_input, grad_flat.stride(0), grad_flat.stride(1), grad_flat.stride(2),
                           grad_input.stride(0), grad_input.stride(1), grad_input.stride(2), S, D, BACKWARD_FLAG=True, 
                           BLOCK_SIZE=triton.next_power_of_2(D // 2))
        return grad_input.view(B, S, H, D), None, None

def apply_rope_triton(x, cos, sin):
    return TritonRoPEFunc.apply(x, cos, sin)


# Replaced by the package copies (AST-equivalence verified).
from train.common import (  # noqa: E402
    resolve_inference_dtype as _resolve_inference_dtype,
)
from train.common import (  # noqa: E402
    autocast_context_for_tensor as _autocast_context_for_tensor,
)
from train.common import (  # noqa: E402
    validate_cache_capacity as _validate_cache_capacity,
)

# ===========================================================================
# Part 2: Fixed optimizer recipe
#   - Muon for hidden 2D matrices
#   - bitsandbytes Lion8bit for auxiliary parameters
# ===========================================================================


MUON_COMPILE = os.environ.get("MUON_COMPILE", "1") == "1"
MUON_COMPILE_FULLGRAPH = os.environ.get("MUON_COMPILE_FULLGRAPH", "1") == "1"
MUON_COMPILE_DYNAMIC = os.environ.get("MUON_COMPILE_DYNAMIC", "0") == "1"
MUON_COMPILE_MAX_AUTOTUNE = os.environ.get(
    "MUON_COMPILE_MAX_AUTOTUNE",
    os.environ.get("TORCH_COMPILE_MAX_AUTOTUNE", "1"),
) == "1"
MUON_COMPILE_COORDINATE_DESCENT = os.environ.get(
    "MUON_COMPILE_COORDINATE_DESCENT",
    os.environ.get("TORCH_COMPILE_COORDINATE_DESCENT", "1"),
) == "1"
MUON_COMPILE_RECOMPILE_LIMIT = int(os.environ.get("MUON_COMPILE_RECOMPILE_LIMIT", "256"))
MUON_NS_DTYPE = os.environ.get("MUON_NS_DTYPE", "tf32").lower()
if MUON_NS_DTYPE not in ("tf32", "bf16", "bfloat16", "fp32", "float32"):
    raise RuntimeError("MUON_NS_DTYPE must be one of: tf32, bf16, fp32")
if MUON_NS_DTYPE == "tf32":
    torch.set_float32_matmul_precision("high")
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass
if MUON_COMPILE and hasattr(torch, "_dynamo"):
    try:
        torch._dynamo.config.recompile_limit = max(
            int(torch._dynamo.config.recompile_limit),
            MUON_COMPILE_RECOMPILE_LIMIT,
        )
        if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
            torch._dynamo.config.accumulated_recompile_limit = max(
                int(torch._dynamo.config.accumulated_recompile_limit),
                MUON_COMPILE_RECOMPILE_LIMIT * 4,
            )
    except Exception:
        pass


def _muon_ns_cast_input(G):
    if not G.is_cuda:
        return G.float()
    if MUON_NS_DTYPE in ("bf16", "bfloat16"):
        return G.bfloat16()
    return G.float()


def _zeropower_via_newtonschulz5_impl(G, steps=5, eps=1e-7, out_dtype=None):
    """Approximate matrix orthogonalization used by Muon.

    Input must be 2D. The implementation transposes tall matrices so that the
    Newton-Schulz inner products are on the smaller dimension. This is a
    reference implementation intended for single-GPU experiments.
    """
    target_dtype = G.dtype if out_dtype is None else out_dtype
    X = _muon_ns_cast_input(G)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = (X / (X.norm() + eps)).contiguous()
    # Coefficients used by the public Muon implementation for a quintic NS iteration.
    a, b, c = 3.4445, -4.7750, 2.0315
    n_steps = int(steps)
    if n_steps > 0 and X.is_cuda:
        m = X.shape[0]
        A = torch.empty((m, m), device=X.device, dtype=X.dtype)
        B = torch.empty((m, m), device=X.device, dtype=X.dtype)
        X_next = torch.empty_like(X)
        for _ in range(n_steps):
            torch.mm(X, X.T, out=A)
            torch.addmm(A, A, A, beta=b, alpha=c, out=B)
            torch.addmm(X, B, X, beta=a, alpha=1.0, out=X_next)
            X, X_next = X_next, X
    else:
        for _ in range(n_steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    if transposed:
        X = X.T
    return X if X.dtype == target_dtype else X.to(dtype=target_dtype)


if MUON_COMPILE and hasattr(torch, "compile"):
    _zeropower_via_newtonschulz5_compiled = torch.compile(
        _zeropower_via_newtonschulz5_impl,
        backend="inductor",
        fullgraph=MUON_COMPILE_FULLGRAPH,
        dynamic=MUON_COMPILE_DYNAMIC,
        options={
            "max_autotune": MUON_COMPILE_MAX_AUTOTUNE,
            "shape_padding": True,
            "coordinate_descent_tuning": MUON_COMPILE_COORDINATE_DESCENT,
            "epilogue_fusion": True,
            # Optimizer.step is already outside the model CUDA graph. Capturing
            # per-parameter NS5 graphs here risks replay-lifetime surprises.
            "triton.cudagraphs": False,
        },
    )
else:
    _zeropower_via_newtonschulz5_compiled = None


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7, *, out_dtype=None):
    assert G.ndim == 2, f"Muon zeropower expects a 2D tensor, got {tuple(G.shape)}"
    if _zeropower_via_newtonschulz5_compiled is not None and G.is_cuda:
        return _zeropower_via_newtonschulz5_compiled(G, steps=steps, eps=eps, out_dtype=out_dtype)
    return _zeropower_via_newtonschulz5_impl(G, steps=steps, eps=eps, out_dtype=out_dtype)


class Muon(Optimizer):
    """Single-GPU Muon optimizer for 2D hidden weights.

    This should not be used for embeddings, output heads, norms, or biases.
    Those are handled by an auxiliary optimizer in build_optimizer().
    """
    def __init__(self, params, lr=1e-2, momentum=0.95, weight_decay=0.0, ns_steps=5, nesterov=True):
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
            ns_steps=int(ns_steps),
            nesterov=bool(nesterov),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            ns_steps = group["ns_steps"]
            nesterov = group["nesterov"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                if g.ndim != 2:
                    raise RuntimeError(f"Muon received non-2D parameter with shape {tuple(p.shape)}")
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if nesterov else buf
                update = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Aspect-ratio correction from Muon reference implementations.
                update = update * (max(1.0, p.shape[0] / max(1, p.shape[1])) ** 0.5)
                p.add_(update.to(dtype=p.dtype), alpha=-lr)
        return loss


class CompositeOptimizer:
    """Small wrapper around multiple optimizers with one optimizer-like API."""
    def __init__(self, named_optimizers):
        self.named_optimizers = list(named_optimizers)
        self.optimizers = [opt for _, opt in self.named_optimizers]
        self.param_groups = []
        for name, opt in self.named_optimizers:
            for group in opt.param_groups:
                group.setdefault("optimizer_name", name)
                group.setdefault("base_lr", group.get("lr", 0.0))
                self.param_groups.append(group)

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def set_lr_from_schedule(self, scheduled_lr, base_aux_lr):
        scale = float(scheduled_lr) / max(float(base_aux_lr), 1e-20)
        for group in self.param_groups:
            group["lr"] = float(group.get("base_lr", group.get("lr", scheduled_lr))) * scale

    def state_dict(self):
        return {name: opt.state_dict() for name, opt in self.named_optimizers}

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            raise RuntimeError("CompositeOptimizer expected a dict state_dict")
        for name, opt in self.named_optimizers:
            if name not in state_dict:
                raise RuntimeError(f"CompositeOptimizer state missing sub-optimizer {name!r}")
            opt.load_state_dict(state_dict[name])


def _param_count(params):
    return sum(p.numel() for p in params)


def split_muon_aux_params(model):
    """Split params into Muon hidden 2D matrices and auxiliary params.

    Muon excludes embeddings/tied head and all non-2D parameters.
    """
    muon_params = []
    aux_params = []
    muon_names = []
    aux_names = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        is_embedding_or_head = name.startswith("transformer.wte") or name.startswith("lm_head")
        use_muon = (p.ndim == 2) and (not is_embedding_or_head)
        if use_muon:
            muon_params.append(p)
            muon_names.append(name)
        else:
            aux_params.append(p)
            aux_names.append(name)
    return muon_params, aux_params, muon_names, aux_names

# ===========================================================================
# Part 3: 模型定义
# ===========================================================================

class GPTConfig:
    """Fixed winning recipe config.

    Fixed by design:
      - Kimi Linear hybrid uses KDA layers plus periodic Native MLA layers
      - Native MLA layers include the paper's SDPA-output gated attention by default
      - optimizer recipe is Muon + Lion8bit auxiliary params
      - FIM is always enabled with middle-only loss and EOS scoring
      - SBSTRUCT1 source mix is fixed by validated preprocessing at code/web/math=20/55/25
      - online semantic FIM curriculum is always enabled:
          phase0 0%-20%:  FIM=0.50/0.00/0.25
          phase1 20%-50%: FIM=0.75/0.00/0.50
          phase2 50%-100%:FIM=1.00/0.00/1.00

    Kept variable via env only for things that are still useful to sweep:
      model scale, context length, MLA dimensions, Muon hyperparams, loss backend,
      fallback CE chunk size, FIM span sizing/debugging, and bnb min_8bit_size.
    """
    vocab_size_requested = int(os.environ.get("VOCAB_SIZE", "65536"))
    vocab_size_multiple = max(1, int(os.environ.get("VOCAB_SIZE_MULTIPLE", "128")))
    vocab_size = ((vocab_size_requested + vocab_size_multiple - 1) // vocab_size_multiple) * vocab_size_multiple
    block_size = int(os.environ.get("BLOCK_SIZE", "8192"))
    n_layer = int(os.environ.get("N_LAYER", "24"))
    n_head = int(os.environ.get("N_HEAD", "16"))
    n_embd = int(os.environ.get("N_EMBD", "1024"))
    loop_steps = int(os.environ.get("LOOP_STEPS", "2"))
    # Stored-layer count stays 32; this flag changes executed depth only.
    dropout = 0.0
    bias = False
    tie_embeddings = True
    init_std = float(os.environ.get("INIT_STD", "0.02"))

    # Large-vocab CE. Default remains CutCE, with Liger/chunked override available
    # only for backend debugging.
    loss_backend = os.environ.get("LOSS_BACKEND", "cut").lower()
    lm_head_chunk_size = int(os.environ.get("LM_HEAD_CHUNK_SIZE", "512"))
    loss_sanity_max = float(os.environ.get("LOSS_SANITY_MAX", "50.0"))

    # Fixed optimizer recipe: Muon hidden matrices + Lion8bit auxiliary params.
    optimizer_backend = "muon_lion8bit"
    bnb_min_8bit_size = int(os.environ.get("BNB_MIN_8BIT_SIZE", "4096"))
    muon_lr = float(os.environ.get("MUON_LR", "0.01"))
    muon_momentum = float(os.environ.get("MUON_MOMENTUM", "0.95"))
    muon_ns_steps = int(os.environ.get("MUON_NS_STEPS", "5"))
    muon_nesterov = os.environ.get("MUON_NESTEROV", "1") == "1"
    muon_weight_decay = float(os.environ.get("MUON_WEIGHT_DECAY", "0.0"))
    muon_aux_weight_decay = float(os.environ.get("MUON_AUX_WEIGHT_DECAY", "0.0"))


    # NVIDIA Transformer Engine FP8 Linear training. MODEL_DTYPE remains BF16;
    # TE internally quantizes selected GEMMs and maintains scaling metadata.
    fp8_enabled = os.environ.get("FP8_ENABLED", "0") == "1"
    fp8_recipe = os.environ.get("TE_FP8_RECIPE", os.environ.get("FP8_RECIPE", "delayed")).lower()
    fp8_format = os.environ.get("TE_FP8_FORMAT", "hybrid").lower()
    fp8_margin = int(os.environ.get("TE_FP8_MARGIN", "0"))
    fp8_amax_history_len = int(os.environ.get("TE_FP8_AMAX_HISTORY_LEN", "16"))
    fp8_amax_compute_algo = os.environ.get("TE_FP8_AMAX_COMPUTE_ALGO", "max").lower()
    # By default convert the large MLP and attention projection GEMMs, but keep
    # gate/beta auxiliaries, embeddings, and the tied LM head in BF16.
    fp8_scope = os.environ.get("FP8_SCOPE", "mlp_mla_kda_qkv_o").lower()
    fp8_include_mtp = os.environ.get("FP8_INCLUDE_MTP", "0") == "1"
    fp8_cache_weights = os.environ.get("TE_FP8_CACHE_WEIGHTS", "1") == "1"

    # Optional local compile islands. TE modules already launch optimized kernels;
    # these remain opt-in and are mainly for testing current torch/TE integration.
    compile_fp8_attention_linears = os.environ.get(
        "COMPILE_TE_ATTENTION_LINEARS",
        os.environ.get("COMPILE_FP8_ATTENTION_LINEARS", "0"),
    ) == "1"
    compile_fp8_attention_scope = os.environ.get(
        "COMPILE_TE_ATTENTION_SCOPE",
        os.environ.get("COMPILE_FP8_ATTENTION_SCOPE", "mla"),
    ).lower()

    compile_dense_mlp = os.environ.get("COMPILE_DENSE_MLP", "0") == "1"
    compile_dense_mlp_include_mtp = os.environ.get("COMPILE_DENSE_MLP_INCLUDE_MTP", "0") == "1"
    compile_dense_mlp_fullgraph = os.environ.get("COMPILE_DENSE_MLP_FULLGRAPH", "1") == "1"
    # Nested compilation around TE modules can be version-sensitive. Global block
    # compile remains available; local MLP compilation defaults to skip for TE MLPs.
    compile_dense_mlp_fp8_policy = os.environ.get("COMPILE_DENSE_MLP_FP8_POLICY", "skip").lower()
    compile_dense_mlp_static_tokens = int(os.environ.get("COMPILE_DENSE_MLP_STATIC_TOKENS", "0"))

    # Explicit fusion islands. Each feature is independently switchable and has
    # a matching numerical/gradient smoke test in test_train_te_fusions.py.
    fused_mlp_enabled = os.environ.get("FUSED_MLP", "1") == "1"
    fused_mlp_backend = os.environ.get("FUSED_MLP_BACKEND", "te").lower()
    mla_fuse_qkv_rope_pack = os.environ.get("MLA_FUSE_QKV_ROPE_PACK", "1") == "1"
    mla_fuse_gate_o_proj = os.environ.get("MLA_FUSE_GATE_O_PROJ", "1") == "1"

    # Fixed curriculum recipe.
    curriculum_enabled = True
    curriculum_boundary1_frac = 0.20
    curriculum_boundary2_frac = 0.50
    curriculum_phase0_weights = "20,55,25"
    curriculum_phase1_weights = "20,55,25"
    curriculum_phase2_weights = "20,55,25"
    curriculum_phase0_fim = "0.50,0.00,0.25"
    curriculum_phase1_fim = "0.75,0.00,0.50"
    curriculum_phase2_fim = "1.00,0.00,1.00"

    # Fixed FIM objective. Span sizing/debug can still be adjusted.
    fim_enabled = True
    fim_ratio_code = 1.00  # ignored by curriculum, kept for older helpers/logs
    fim_ratio_web = 0.00   # ignored by curriculum, kept for older helpers/logs
    fim_ratio_math = 1.00  # ignored by curriculum, kept for older helpers/logs
    fim_min_tokens = int(os.environ.get("FIM_MIN_TOKENS", "512"))
    fim_middle_min_frac = float(os.environ.get("FIM_MIDDLE_MIN_FRAC", "0.10"))
    fim_middle_max_frac = float(os.environ.get("FIM_MIDDLE_MAX_FRAC", "0.40"))
    fim_debug_samples = int(os.environ.get("FIM_DEBUG_SAMPLES", "2"))
    fim_prefix_token = os.environ.get("FIM_PREFIX_TOKEN", "<|fim_prefix|>")
    fim_suffix_token = os.environ.get("FIM_SUFFIX_TOKEN", "<|fim_suffix|>")
    fim_middle_token = os.environ.get("FIM_MIDDLE_TOKEN", "<|fim_middle|>")
    fim_loss_mode = os.environ.get("FIM_LOSS_MODE", "middle_only").lower()
    fim_score_eos = True

    # Kimi Linear hybrid token mixer: 3 KDA layers followed by 1 MLA layer.
    # MLA layers use NoPE in the Kimi Linear recipe; KDA carries position/recency.
    kimi_linear_enabled = os.environ.get("KIMI_LINEAR", "1") == "1"
    kda_to_mla_ratio = int(os.environ.get("KDA_TO_MLA_RATIO", "3"))
    kda_head_dim = int(os.environ.get("KDA_HEAD_DIM", "128"))
    kda_short_conv_kernel_size = int(os.environ.get("KDA_SHORT_CONV_KERNEL", "4"))
    kda_chunk_size = int(os.environ.get("KDA_CHUNK_SIZE", "64"))
    kda_use_fla = os.environ.get("KDA_USE_FLA", "1") == "1"
    kda_conv_backend = os.environ.get(
        "KDA_CONV_BACKEND",
        os.environ.get("KDA_FRONTEND_CONV_BACKEND", "fla"),
    ).lower()
    kda_use_causal_conv1d = os.environ.get("KDA_USE_CAUSAL_CONV1D", "1") == "1"
    kda_fused_conv_l2norm_d128 = os.environ.get(
        "KDA_FUSED_CONV_L2NORM_D128", "0"
    ) == "1"
    kda_require_fused_conv_l2norm_d128 = os.environ.get(
        "KDA_REQUIRE_FUSED_CONV_L2NORM_D128", "0"
    ) == "1"
    kda_fuse_gate_beta = os.environ.get("KDA_FUSE_GATE_BETA", "1") == "1"
    kda_safe_gate = os.environ.get("KDA_SAFE_GATE", "0") == "1"
    kda_gate_lower_bound = float(os.environ.get("KDA_GATE_LOWER_BOUND", "-5"))
    if kda_safe_gate and not (-5.0 <= kda_gate_lower_bound < 0.0):
        raise RuntimeError(
            f"KDA_SAFE_GATE=1 requires KDA_GATE_LOWER_BOUND in [-5,0), got {kda_gate_lower_bound}"
        )
    kda_fuse_norm_gate = os.environ.get("KDA_FUSE_NORM_GATE", "1") == "1"
    kda_require_fla = KDA_REQUIRE_FLA
    kda_require_gate_beta_fusion = KDA_REQUIRE_GATE_BETA_FUSION
    kda_require_disable_recompute = KDA_REQUIRE_DISABLE_RECOMPUTE
    fla_require_tilelang = FLA_REQUIRE_TILELANG
    fla_expected_version = FLA_EXPECTED_VERSION
    # FLA KDA itself recomputes internal intermediates during backward by default.
    # When the outer Transformer block is already activation-checkpointed, disabling
    # this *inner* recompute can improve speed at a local (per-block) memory cost.
    kda_disable_internal_recompute = os.environ.get("KDA_DISABLE_INTERNAL_RECOMPUTE", "0") == "1"
    fuse_rmsnorm = os.environ.get("FUSE_RMSNORM", "1") == "1"
    mla_use_nope = os.environ.get("MLA_USE_NOPE", "1") == "1"
    mla_attention_backend = os.environ.get("MLA_ATTENTION_BACKEND", "flash").lower()

    # Landmark Attention (arXiv:2305.16300).  The CUDA-hot model length remains
    # BLOCK_SIZE; every LANDMARK_BLOCK_SIZE-th model position is a virtual
    # landmark, so tokenizer/data length is reduced by one position per block.
    landmark_enabled = os.environ.get("LANDMARK_ATTENTION", "0") == "1"
    landmark_backend = os.environ.get("LANDMARK_BACKEND", "triton").lower()
    landmark_block_size = int(os.environ.get("LANDMARK_BLOCK_SIZE", "64"))
    if landmark_enabled:
        _landmark_geometry = LandmarkTrainingGeometry.from_model_length(
            model_length=block_size, block_size=landmark_block_size
        )
        training_real_context_size = int(_landmark_geometry.real_length)
        landmark_num_blocks = int(_landmark_geometry.num_blocks)
    else:
        training_real_context_size = int(block_size)
        landmark_num_blocks = 0
    hisa_enabled = os.environ.get("HISA_ENABLED", "1") == "1"
    hisa_block_top_m = int(os.environ.get("HISA_BLOCK_TOP_M", "32"))
    hisa_token_top_k = int(os.environ.get("HISA_TOKEN_TOP_K", "1024"))
    # Logical-context MLA keeps the current 16K chunk exact and sparsifies only
    # detached remote Landmark blocks.  Zero is the exact 64K oracle.
    landmark_remote_top_m = int(os.environ.get("LANDMARK_REMOTE_TOP_M", "32"))
    landmark_remote_route_tile = int(os.environ.get("LANDMARK_REMOTE_ROUTE_TILE", "16"))
    landmark_remote_route_query_chunk = int(
        os.environ.get("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK", "2048")
    )

    # Total logical context is independent from the fixed CUDA-hot BLOCK_SIZE.
    # Historical chunks are visible through detached KDA recurrent state and
    # exact Landmark KV prefixes; autograd remains bounded to one physical chunk.
    logical_context_size = int(os.environ.get("LOGICAL_CONTEXT_SIZE", str(block_size)))
    _logical_geometry = LogicalContextGeometry.from_total_model_positions(
        chunk_model_positions=block_size,
        chunk_real_tokens=training_real_context_size,
        total_model_positions=logical_context_size,
    )
    logical_context_chunks = int(_logical_geometry.chunks)
    logical_real_context_size = int(_logical_geometry.total_real_tokens)
    logical_history_model_positions = int(_logical_geometry.history_model_positions)

    # Gated Attention (Qiu et al., 2025): apply a query-dependent,
    # head-specific, multiplicative sigmoid gate immediately after the SDPA
    # value aggregation and before Wo. The gate input is the attention module's
    # pre-normalized hidden state X, because Block passes ln_1(x) into attention.
    gated_attention_enabled = os.environ.get("GATED_ATTENTION", os.environ.get("GATED_ATTN", "1")) == "1"
    gated_attention_granularity = os.environ.get("GATED_ATTENTION_GRANULARITY", "elementwise").lower()
    gated_attention_head_specific = os.environ.get("GATED_ATTENTION_HEAD_SPECIFIC", "1") == "1"
    gated_attention_activation = os.environ.get("GATED_ATTENTION_ACTIVATION", "sigmoid").lower()
    gated_attention_position = "sdpa"

    activation_checkpoint_mode = os.environ.get("ACTIVATION_CHECKPOINT_MODE", "block").lower()
    kda_block_checkpoint_stride_env = os.environ.get("KDA_BLOCK_CHECKPOINT_STRIDE")
    kda_block_checkpoint = os.environ.get(
        "KDA_BLOCK_CHECKPOINT",
        "1" if kda_block_checkpoint_stride_env is not None else "0",
    ) == "1"
    # Scope used for KDA layers selected by KDA_BLOCK_CHECKPOINT[_STRIDE].
    #   attention: recompute only the KDA attention residual; keep TE FP8 MLP activations.
    #   block:     recompute the complete KDA block (original behavior, lowest memory).
    #   mlp:       recompute only the MLP residual.
    kda_checkpoint_scope = os.environ.get("KDA_CHECKPOINT_SCOPE", "attention").lower()
    kda_block_checkpoint_stride = int(kda_block_checkpoint_stride_env or "1")
    kda_block_checkpoint_offset = int(os.environ.get("KDA_BLOCK_CHECKPOINT_OFFSET", "0"))
    kda_strided_uncheckpointed = os.environ.get("KDA_STRIDED_UNCHECKPOINTED", "1") == "1"
    mla_block_checkpoint = os.environ.get("MLA_BLOCK_CHECKPOINT", "1") == "1"


    # Multi-Token Prediction (DeepSeek-style sequential MTP). Depth=1 means
    # every supervised position also predicts one additional future token.
    mtp_enabled = os.environ.get("MTP_ENABLED", "0") == "1"
    mtp_depth = int(os.environ.get("MTP_DEPTH", "1"))
    mtp_loss_weight = float(os.environ.get("MTP_LOSS_WEIGHT", "0.1"))
    mtp_chain_mask = os.environ.get("MTP_CHAIN_MASK", "1") == "1"
    mtp_boundary_mask = os.environ.get("MTP_BOUNDARY_MASK", "1") == "1"
    # Eager is the validated formal path. Compilation remains an explicit A/B
    # switch because it regressed this fixed 16K workload on RTX 5090.
    mtp_compile = os.environ.get("MTP_COMPILE", "0") == "1"
    mtp_checkpoint_block = os.environ.get("MTP_CHECKPOINT_BLOCK", "1") == "1"
    mtp_debug_validate_idx = os.environ.get("MTP_DEBUG_VALIDATE_IDX", "0") == "1"
    # Optional causal tail padding lets MTP token rows meet TE FP8 alignment.
    # Padded outputs are discarded, so the supervised T-d positions are unchanged.
    mtp_pad_to_multiple = int(os.environ.get("MTP_PAD_TO_MULTIPLE", "1"))

    # LatentMoE was removed from the active training recipe. The implementation is
    # left in the file for reference, but LATENT_MOE is intentionally ignored so
    # stale launch scripts cannot accidentally re-enable the slower routed path.
    latent_moe_requested = os.environ.get("LATENT_MOE", "0") == "1"
    latent_moe_enabled = False
    latent_moe_every_n = int(os.environ.get("LATENT_MOE_EVERY_N", "1"))
    latent_moe_start_layer = int(os.environ.get("LATENT_MOE_START_LAYER", "0"))
    latent_moe_end_layer = int(os.environ.get("LATENT_MOE_END_LAYER", str(n_layer)))
    latent_moe_in_mtp = False
    latent_moe_num_experts = int(os.environ.get("LATENT_MOE_NUM_EXPERTS", "16"))
    latent_moe_top_k = int(os.environ.get("LATENT_MOE_TOP_K", "2"))
    latent_moe_latent_dim = int(os.environ.get("LATENT_MOE_LATENT_DIM", str(max(64, n_embd // 4))))
    latent_moe_intermediate_multiple = max(1, int(os.environ.get("LATENT_MOE_INTERMEDIATE_MULTIPLE", "256")))
    latent_moe_default_intermediate_raw = max(64, (3 * n_embd + 3) // 4)
    latent_moe_default_intermediate = ((latent_moe_default_intermediate_raw + latent_moe_intermediate_multiple - 1) // latent_moe_intermediate_multiple) * latent_moe_intermediate_multiple
    latent_moe_intermediate = int(os.environ.get("LATENT_MOE_INTERMEDIATE", str(latent_moe_default_intermediate)))
    latent_moe_shared_experts = int(os.environ.get("LATENT_MOE_SHARED_EXPERTS", "0"))
    latent_moe_route = os.environ.get("LATENT_MOE_ROUTE", "grouped" if hasattr(torch, "_grouped_mm") else "sparse").lower()
    latent_moe_chunk_tokens = int(os.environ.get("LATENT_MOE_CHUNK_TOKENS", "8192"))
    latent_moe_index_chunk_tokens = int(os.environ.get("LATENT_MOE_INDEX_CHUNK_TOKENS", "512"))
    latent_moe_activation = os.environ.get("LATENT_MOE_ACTIVATION", "silu").lower()
    latent_moe_router_norm = os.environ.get("LATENT_MOE_ROUTER_NORM", "full").lower()
    latent_moe_aux_loss_weight = 0.0
    latent_moe_jitter_eps = float(os.environ.get("LATENT_MOE_JITTER_EPS", "0.0"))

    # MoE has been removed from the active training recipe. Keep request flags
    # only for checkpoint/config visibility; all MoE env vars are ignored.
    deepseek_moe_requested = os.environ.get("DEEPSEEK_MOE", "0") == "1"
    deepseek_moe_enabled = False
    deepseek_moe_every_n = int(os.environ.get("DEEPSEEK_MOE_EVERY_N", "1"))
    deepseek_moe_start_layer = int(os.environ.get("DEEPSEEK_MOE_START_LAYER", "1"))  # paper: keep first FFN dense
    deepseek_moe_end_layer = int(os.environ.get("DEEPSEEK_MOE_END_LAYER", str(n_layer)))
    deepseek_moe_in_mtp = os.environ.get("DEEPSEEK_MOE_IN_MTP", "0") == "1"
    deepseek_moe_num_routed_experts = int(os.environ.get("DEEPSEEK_MOE_NUM_ROUTED_EXPERTS", "64"))
    deepseek_moe_top_k = int(os.environ.get("DEEPSEEK_MOE_TOP_K", "1"))
    deepseek_moe_shared_experts = int(os.environ.get("DEEPSEEK_MOE_SHARED_EXPERTS", "2"))
    deepseek_moe_intermediate_multiple = max(1, int(os.environ.get("DEEPSEEK_MOE_INTERMEDIATE_MULTIPLE", "256")))
    deepseek_moe_default_intermediate_raw = max(64, n_embd)  # 0.25 x standard 4d FFN by default
    deepseek_moe_default_intermediate = ((deepseek_moe_default_intermediate_raw + deepseek_moe_intermediate_multiple - 1) // deepseek_moe_intermediate_multiple) * deepseek_moe_intermediate_multiple
    deepseek_moe_intermediate = int(os.environ.get("DEEPSEEK_MOE_INTERMEDIATE", str(deepseek_moe_default_intermediate)))
    deepseek_moe_route = os.environ.get("DEEPSEEK_MOE_ROUTE", "grouped" if hasattr(torch, "_grouped_mm") else "sparse").lower()
    deepseek_moe_router_norm_topk = os.environ.get("DEEPSEEK_MOE_NORM_TOPK_PROB", "0") == "1"
    deepseek_moe_activation = os.environ.get("DEEPSEEK_MOE_ACTIVATION", "silu").lower()
    deepseek_moe_aux_loss_alpha = float(os.environ.get("DEEPSEEK_MOE_AUX_LOSS_ALPHA", "1e-4"))
    deepseek_moe_device_aux_loss_alpha = float(os.environ.get("DEEPSEEK_MOE_DEVICE_AUX_LOSS_ALPHA", "0.0"))
    deepseek_moe_num_device_groups = int(os.environ.get("DEEPSEEK_MOE_DEVICE_GROUPS", "1"))
    deepseek_moe_jitter_eps = float(os.environ.get("DEEPSEEK_MOE_JITTER_EPS", "0.0"))
    deepseek_moe_chunk_tokens = int(os.environ.get("DEEPSEEK_MOE_CHUNK_TOKENS", "8192"))
    deepseek_moe_index_chunk_tokens = int(os.environ.get("DEEPSEEK_MOE_INDEX_CHUNK_TOKENS", "512"))
    deepseek_moe_overlap_shared = os.environ.get("DEEPSEEK_MOE_OVERLAP_SHARED", "0") == "1"

    # Native MLA dimensions used by the periodic full-attention layers.
    mla_kv_rank = int(os.environ.get("MLA_KV_RANK", "256"))
    mla_q_rank = int(os.environ.get("MLA_Q_RANK", "256"))
    mla_qk_nope_head_dim = int(os.environ.get("MLA_QK_NOPE_HEAD_DIM", "48"))
    mla_qk_rope_head_dim = int(os.environ.get("MLA_QK_ROPE_HEAD_DIM", "16"))
    mla_v_head_dim = int(os.environ.get("MLA_V_HEAD_DIM", str(n_embd // n_head)))


MAX_FUSED_RMSNORM_COLS = 4096


def _next_power_of_2(x):
    return 1 << (int(x) - 1).bit_length()


# ===========================================================================
# MoE kernels removed in no-MoE build. Keep explicit disabled sentinels so
# stale/legacy config-validation branches can never fail with NameError.
# ===========================================================================

MOE_PERSISTENT_GROUPED_MM_AVAILABLE = False
MOE_PERSISTENT_GROUPED_MM_IMPORT_ERROR = "removed in no-MoE production build"
MOE_TOP1_FUSED_AVAILABLE = False
MOE_TOP1_FUSED_IMPORT_ERROR = "removed in no-MoE production build"


def grouped_swiglu_mlp_label():
    return "removed"

def moe_dispatch_label():
    return "removed"

def moe_topk_combine_label():
    return "removed"

@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    variance = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(variance + eps)
    out = x * rstd * weight

    tl.store(out_ptr + row_start + offsets, out, mask=mask)
    tl.store(rstd_ptr + row_idx, rstd)


@triton.jit
def _rmsnorm_bwd_kernel(
    grad_out_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_weight_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    grad_out = tl.load(grad_out_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

    grad_norm = grad_out * weight
    dot = tl.sum(grad_norm * x, axis=0)
    rstd3 = rstd * rstd * rstd

    grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
    grad_weight = grad_out * x * rstd

    tl.store(grad_x_ptr + row_start + offsets, grad_x, mask=mask)
    tl.atomic_add(grad_weight_ptr + offsets, grad_weight, mask=mask)


class FusedRMSNormFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, block_size):
        x = x.contiguous()
        weight = weight.contiguous()
        out = torch.empty_like(x)
        n_cols = x.size(-1)
        n_rows = x.numel() // n_cols
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _rmsnorm_fwd_kernel[(n_rows,)](
            x,
            weight,
            out,
            rstd,
            n_cols,
            float(eps),
            BLOCK_SIZE=block_size,
        )
        ctx.save_for_backward(x, weight, rstd)
        ctx.n_cols = int(n_cols)
        ctx.block_size = int(block_size)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, rstd = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_x = torch.empty_like(x)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)
        n_rows = x.numel() // ctx.n_cols
        _rmsnorm_bwd_kernel[(n_rows,)](
            grad_out,
            x,
            weight,
            rstd,
            grad_x,
            grad_weight,
            ctx.n_cols,
            BLOCK_SIZE=ctx.block_size,
        )
        return grad_x, grad_weight.to(dtype=weight.dtype), None, None


@torch._dynamo.disable
def fused_rmsnorm(x, weight, eps):
    n_cols = int(x.size(-1))
    block_size = _next_power_of_2(n_cols)
    return FusedRMSNormFunc.apply(x, weight, float(eps), block_size)


if USE_TE:
    class RMSNorm(te.RMSNorm):
        """TE fused RMSNorm with a state-dict-compatible `weight` parameter."""
        def __init__(self, dim, eps=1e-5, fuse_rmsnorm=True):
            # Construct on CPU so the existing model.to(device, dtype) flow remains
            # authoritative and CPU configuration remains import-safe.
            super().__init__(int(dim), eps=float(eps), device="cpu")
            self.dim = int(dim)
            self.eps = float(eps)
            self.fuse_rmsnorm = bool(fuse_rmsnorm)

        def _can_use_triton(self, x):
            return (
                self.fuse_rmsnorm
                and TE_RMSNORM_BACKEND == "triton"
                and x.is_cuda
                and self.weight.is_cuda
                and x.size(-1) == self.dim
                and 0 < self.dim <= MAX_FUSED_RMSNORM_COLS
                and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and self.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            )

        def forward(self, x):
            if self.fuse_rmsnorm and TE_RMSNORM_BACKEND in ("te", "auto") and x.is_cuda:
                return super().forward(x)
            if self._can_use_triton(x):
                return fused_rmsnorm(x, self.weight, self.eps)
            y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
            return y.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)
else:
    class RMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-5, fuse_rmsnorm=True):
            super().__init__()
            self.dim = int(dim)
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = float(eps)
            self.fuse_rmsnorm = bool(fuse_rmsnorm)

        def _can_use_fused(self, x):
            return (
                self.fuse_rmsnorm
                and TE_RMSNORM_BACKEND != "eager"
                and x.is_cuda
                and self.weight.is_cuda
                and x.size(-1) == self.dim
                and 0 < self.dim <= MAX_FUSED_RMSNORM_COLS
                and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and self.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            )

        def forward(self, x):
            if self._can_use_fused(x):
                return fused_rmsnorm(x, self.weight, self.eps)
            y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
            return y.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


# ===========================================================================
# Fusion island A/B: MLA packing and gated output projection
# ===========================================================================

@triton.jit
def _mla_pack_k_fwd_kernel(
    k_nope_ptr, k_rope_ptr, k_out_ptr,
    stride_kn_token, stride_kn_head, stride_kn_dim,
    stride_kr_token, stride_kr_dim,
    n_tokens: tl.constexpr, n_heads: tl.constexpr,
    nope_dim: tl.constexpr, rope_dim: tl.constexpr, qk_dim: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    nope_off = token * stride_kn_token + head * stride_kn_head + offs * stride_kn_dim
    rope_off = token * stride_kr_token + (offs - nope_dim) * stride_kr_dim
    nope = tl.load(k_nope_ptr + nope_off, mask=valid & is_nope, other=0.0)
    rope = tl.load(k_rope_ptr + rope_off, mask=valid & (~is_nope), other=0.0)
    out = tl.where(is_nope, nope, rope)
    out_off = token * n_heads * qk_dim + head * qk_dim + offs
    tl.store(k_out_ptr + out_off, out, mask=valid)


@triton.jit
def _mla_pack_k_bwd_kernel(
    grad_out_ptr, grad_nope_ptr, grad_rope_acc_ptr,
    n_tokens: tl.constexpr, n_heads: tl.constexpr,
    nope_dim: tl.constexpr, rope_dim: tl.constexpr, qk_dim: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    grad_off = token * n_heads * qk_dim + head * qk_dim + offs
    grad = tl.load(grad_out_ptr + grad_off, mask=valid, other=0.0).to(tl.float32)
    is_nope = offs < nope_dim
    nope_off = token * n_heads * nope_dim + head * nope_dim + offs
    tl.store(grad_nope_ptr + nope_off, grad, mask=valid & is_nope)
    rope_idx = offs - nope_dim
    rope_off = token * rope_dim + rope_idx
    tl.atomic_add(grad_rope_acc_ptr + rope_off, grad, mask=valid & (~is_nope))


class FusedMLAPackKFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k_nope, k_rope):
        B, T, H, Dn = k_nope.shape
        Dr = k_rope.size(-1)
        Dq = Dn + Dr
        out = torch.empty((B, T, H, Dq), device=k_nope.device, dtype=k_nope.dtype)
        block = triton.next_power_of_2(Dq)
        _mla_pack_k_fwd_kernel[(B * T * H,)](
            k_nope, k_rope, out,
            k_nope.stride(1), k_nope.stride(2), k_nope.stride(3),
            k_rope.stride(1), k_rope.stride(3),
            B * T, H, Dn, Dr, Dq,
            BLOCK=block,
        )
        ctx.shape = (B, T, H, Dn, Dr)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        B, T, H, Dn, Dr = ctx.shape
        Dq = Dn + Dr
        grad_out = grad_out.contiguous()
        grad_nope = torch.empty((B, T, H, Dn), device=grad_out.device, dtype=grad_out.dtype)
        grad_rope_acc = torch.zeros((B, T, Dr), device=grad_out.device, dtype=torch.float32)
        block = triton.next_power_of_2(Dq)
        _mla_pack_k_bwd_kernel[(B * T * H,)](
            grad_out, grad_nope, grad_rope_acc,
            B * T, H, Dn, Dr, Dq,
            BLOCK=block,
        )
        return grad_nope, grad_rope_acc.to(dtype=grad_out.dtype).unsqueeze(2)


@torch._dynamo.disable
def fused_mla_pack_k(k_nope, k_rope):
    return FusedMLAPackKFunc.apply(k_nope, k_rope)


@triton.jit
def _mla_pack_qk_rope_fwd_kernel(
    q_ptr, k_nope_ptr, k_rope_ptr, cos_ptr, sin_ptr,
    q_out_ptr, k_out_ptr, k_rope_rot_ptr,
    stride_q_token, stride_q_head, stride_q_dim,
    stride_kn_token, stride_kn_head, stride_kn_dim,
    stride_kr_token, stride_kr_dim,
    n_tokens: tl.constexpr, n_heads: tl.constexpr,
    nope_dim: tl.constexpr, rope_dim: tl.constexpr, qk_dim: tl.constexpr,
    seq_len: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    pos = token % seq_len
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    rope_idx = offs - nope_dim
    half = rope_dim // 2
    pair = rope_idx % half
    first_half = rope_idx < half

    q_base = token * stride_q_token + head * stride_q_head
    q_nope = tl.load(q_ptr + q_base + offs * stride_q_dim, mask=valid & is_nope, other=0.0).to(tl.float32)
    q1 = tl.load(q_ptr + q_base + (nope_dim + pair) * stride_q_dim, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    q2 = tl.load(q_ptr + q_base + (nope_dim + pair + half) * stride_q_dim, mask=valid & (~is_nope), other=0.0).to(tl.float32)

    k_nope_base = token * stride_kn_token + head * stride_kn_head
    kn = tl.load(k_nope_ptr + k_nope_base + offs * stride_kn_dim, mask=valid & is_nope, other=0.0).to(tl.float32)
    kr_base = token * stride_kr_token
    k1 = tl.load(k_rope_ptr + kr_base + pair * stride_kr_dim, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    k2 = tl.load(k_rope_ptr + kr_base + (pair + half) * stride_kr_dim, mask=valid & (~is_nope), other=0.0).to(tl.float32)

    trig_off = pos * half + pair
    c = tl.load(cos_ptr + trig_off, mask=valid & (~is_nope), other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + trig_off, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    qrot = tl.where(first_half, q1 * c - q2 * sn, q1 * sn + q2 * c)
    krot = tl.where(first_half, k1 * c - k2 * sn, k1 * sn + k2 * c)
    qv = tl.where(is_nope, q_nope, qrot)
    kv = tl.where(is_nope, kn, krot)
    out_base = token * n_heads * qk_dim + head * qk_dim
    tl.store(q_out_ptr + out_base + offs, qv, mask=valid)
    tl.store(k_out_ptr + out_base + offs, kv, mask=valid)
    tl.store(k_rope_rot_ptr + token * rope_dim + rope_idx, krot, mask=(head == 0) & valid & (~is_nope))


@triton.jit
def _mla_pack_qk_rope_bwd_kernel(
    grad_q_ptr, grad_k_ptr, cos_ptr, sin_ptr,
    grad_q_in_ptr, grad_k_nope_ptr, grad_k_rope_acc_ptr,
    n_tokens: tl.constexpr, n_heads: tl.constexpr,
    nope_dim: tl.constexpr, rope_dim: tl.constexpr, qk_dim: tl.constexpr,
    seq_len: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    pos = token % seq_len
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    rope_idx = offs - nope_dim
    half = rope_dim // 2
    pair = rope_idx % half
    first_half = rope_idx < half
    base = token * n_heads * qk_dim + head * qk_dim

    gqn = tl.load(grad_q_ptr + base + offs, mask=valid & is_nope, other=0.0).to(tl.float32)
    gq1 = tl.load(grad_q_ptr + base + nope_dim + pair, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    gq2 = tl.load(grad_q_ptr + base + nope_dim + pair + half, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    gkn = tl.load(grad_k_ptr + base + offs, mask=valid & is_nope, other=0.0).to(tl.float32)
    gk1 = tl.load(grad_k_ptr + base + nope_dim + pair, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    gk2 = tl.load(grad_k_ptr + base + nope_dim + pair + half, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    trig_off = pos * half + pair
    c = tl.load(cos_ptr + trig_off, mask=valid & (~is_nope), other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + trig_off, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    gqr = tl.where(first_half, gq1 * c + gq2 * sn, gq2 * c - gq1 * sn)
    gkr = tl.where(first_half, gk1 * c + gk2 * sn, gk2 * c - gk1 * sn)
    gq = tl.where(is_nope, gqn, gqr)
    tl.store(grad_q_in_ptr + base + offs, gq, mask=valid)
    kn_base = token * n_heads * nope_dim + head * nope_dim
    tl.store(grad_k_nope_ptr + kn_base + offs, gkn, mask=valid & is_nope)
    kr_off = token * rope_dim + rope_idx
    tl.atomic_add(grad_k_rope_acc_ptr + kr_off, gkr, mask=valid & (~is_nope))


class FusedMLAPackQKRoPEFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k_nope, k_rope, cos, sin):
        cos = cos.contiguous()
        sin = sin.contiguous()
        B, T, H, Dq = q.shape
        Dn = k_nope.size(-1)
        Dr = k_rope.size(-1)
        if Dn + Dr != Dq:
            raise RuntimeError(f"MLA fused pack shape mismatch: {Dn}+{Dr}!={Dq}")
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(q)
        k_rot = torch.empty((B, T, Dr), device=q.device, dtype=q.dtype)
        block = triton.next_power_of_2(Dq)
        _mla_pack_qk_rope_fwd_kernel[(B * T * H,)](
            q, k_nope, k_rope, cos, sin, q_out, k_out, k_rot,
            q.stride(1), q.stride(2), q.stride(3),
            k_nope.stride(1), k_nope.stride(2), k_nope.stride(3),
            k_rope.stride(1), k_rope.stride(3),
            B * T, H, Dn, Dr, Dq, T,
            BLOCK=block,
        )
        ctx.save_for_backward(cos, sin)
        ctx.shape = (B, T, H, Dn, Dr, Dq)
        return q_out, k_out, k_rot.unsqueeze(2)

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_k_rot_unused):
        cos, sin = ctx.saved_tensors
        B, T, H, Dn, Dr, Dq = ctx.shape
        grad_q = grad_q.contiguous()
        grad_k = grad_k.contiguous()
        gq = torch.empty_like(grad_q)
        gkn = torch.empty((B, T, H, Dn), device=grad_k.device, dtype=grad_k.dtype)
        gkr_acc = torch.zeros((B, T, Dr), device=grad_k.device, dtype=torch.float32)
        block = triton.next_power_of_2(Dq)
        _mla_pack_qk_rope_bwd_kernel[(B * T * H,)](
            grad_q, grad_k, cos, sin, gq, gkn, gkr_acc,
            B * T, H, Dn, Dr, Dq, T,
            BLOCK=block,
        )
        if grad_k_rot_unused is not None:
            cache_grad = grad_k_rot_unused.squeeze(2)
            half = Dr // 2
            c = cos.view(1, T, half).to(cache_grad.dtype)
            sn = sin.view(1, T, half).to(cache_grad.dtype)
            g1, g2 = cache_grad[..., :half], cache_grad[..., half:]
            inv = torch.cat((g1 * c + g2 * sn, g2 * c - g1 * sn), dim=-1)
            gkr_acc.add_(inv.float())
        return gq, gkn, gkr_acc.to(dtype=grad_k.dtype).unsqueeze(2), None, None


@torch._dynamo.disable
def fused_mla_pack_qk_rope(q, k_nope, k_rope, cos, sin):
    return FusedMLAPackQKRoPEFunc.apply(q, k_nope, k_rope, cos, sin)


def _gate_kind(granularity, head_specific):
    if granularity == "headwise":
        return 0 if head_specific else 1
    return 2 if head_specific else 3


@triton.jit
def _fused_gate_linear_fwd_kernel(
    y_ptr, gate_ptr, weight_ptr, bias_ptr, out_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr,
    GATE_KIND: tl.constexpr, NS_SIGMOID: tl.constexpr, HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid - pid_m * grid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_block in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k_block * BLOCK_K + offs_k
        y = tl.load(
            y_ptr + offs_m[:, None] * K + kk[None, :],
            mask=(offs_m[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        head = kk // D
        dim = kk - head * D
        if GATE_KIND == 0:
            gate_off = offs_m[:, None] * H + head[None, :]
        elif GATE_KIND == 1:
            gate_off = offs_m[:, None]
        elif GATE_KIND == 2:
            gate_off = offs_m[:, None] * K + kk[None, :]
        else:
            gate_off = offs_m[:, None] * D + dim[None, :]
        raw = tl.load(
            gate_ptr + gate_off,
            mask=(offs_m[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-raw))
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
        a = (y * gate).to(tl.bfloat16)
        w = tl.load(
            weight_ptr + offs_n[None, :] * K + kk[:, None],
            mask=(offs_n[None, :] < N) & (kk[:, None] < K),
            other=0.0,
        )
        acc += tl.dot(a, w)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc += bias[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _expand_gate_torch(gate_score, M, H, D, kind, activation, dtype):
    raw = gate_score.reshape(M, *gate_score.shape[2:]).float()
    sig = torch.sigmoid(raw)
    gate = 0.5 + 0.5 * sig if activation == "ns_sigmoid" else sig
    deriv = (0.5 if activation == "ns_sigmoid" else 1.0) * sig * (1.0 - sig)
    if kind == 0:
        gate = gate.view(M, H, 1).expand(M, H, D).reshape(M, H * D)
        deriv = deriv.view(M, H, 1).expand(M, H, D).reshape(M, H * D)
    elif kind == 1:
        gate = gate.view(M, 1, 1).expand(M, H, D).reshape(M, H * D)
        deriv = deriv.view(M, 1, 1).expand(M, H, D).reshape(M, H * D)
    elif kind == 2:
        gate = gate.view(M, H * D)
        deriv = deriv.view(M, H * D)
    else:
        gate = gate.view(M, 1, D).expand(M, H, D).reshape(M, H * D)
        deriv = deriv.view(M, 1, D).expand(M, H, D).reshape(M, H * D)
    return gate.to(dtype=dtype), deriv.to(dtype=dtype)


class FusedGateLinearFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, gate_score, weight, bias, n_heads, head_dim, gate_kind, activation):
        y = y.contiguous()
        gate_score = gate_score.contiguous()
        weight = weight.contiguous()
        B, T, H, D = y.shape
        M, K, N = B * T, H * D, weight.size(0)
        if H != int(n_heads) or D != int(head_dim) or weight.size(1) != K:
            raise RuntimeError(
                f"Fused gate-o shape mismatch: y={tuple(y.shape)}, weight={tuple(weight.shape)}, "
                f"expected H={n_heads},D={head_dim}"
            )
        y2 = y.view(M, K)
        out = torch.empty((M, N), device=y.device, dtype=y.dtype)
        bias_tensor = bias if bias is not None else weight.new_empty((1,))
        BM, BN, BK = 32, 64, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _fused_gate_linear_fwd_kernel[grid](
            y2, gate_score, weight, bias_tensor, out,
            M, N, K, H, D,
            GATE_KIND=int(gate_kind),
            NS_SIGMOID=(str(activation) == "ns_sigmoid"),
            HAS_BIAS=(bias is not None),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4,
        )
        ctx.save_for_backward(y, gate_score, weight)
        ctx.bias_present = bias is not None
        ctx.meta = (B, T, H, D, int(gate_kind), str(activation))
        return out.view(B, T, N)

    @staticmethod
    def backward(ctx, grad_out):
        y, gate_score, weight = ctx.saved_tensors
        B, T, H, D, kind, activation = ctx.meta
        M, K = B * T, H * D
        go = grad_out.reshape(M, -1).contiguous()
        y2 = y.reshape(M, K)
        gate, deriv = _expand_gate_torch(gate_score, M, H, D, kind, activation, y.dtype)
        gated = y2 * gate
        grad_gated = torch.matmul(go, weight)
        grad_y = (grad_gated * gate).view_as(y)
        raw_grad_expanded = grad_gated * y2 * deriv
        if kind == 0:
            grad_gate = raw_grad_expanded.view(M, H, D).sum(dim=-1, keepdim=True)
        elif kind == 1:
            grad_gate = raw_grad_expanded.sum(dim=-1, keepdim=True).view(M, 1, 1)
        elif kind == 2:
            grad_gate = raw_grad_expanded.view(M, H, D)
        else:
            grad_gate = raw_grad_expanded.view(M, H, D).sum(dim=1, keepdim=True)
        grad_gate = grad_gate.view_as(gate_score).to(dtype=gate_score.dtype)
        grad_weight = torch.matmul(go.transpose(0, 1), gated).to(dtype=weight.dtype)
        grad_bias = go.sum(dim=0).to(dtype=grad_out.dtype) if ctx.bias_present else None
        return grad_y, grad_gate, grad_weight, grad_bias, None, None, None, None


@torch._dynamo.disable
def fused_gate_linear(y, gate_score, linear, n_heads, head_dim, granularity, head_specific, activation):
    kind = _gate_kind(granularity, head_specific)
    return FusedGateLinearFunc.apply(
        y, gate_score, linear.weight, linear.bias,
        int(n_heads), int(head_dim), int(kind), str(activation),
    )



def _causal_tile_landmark_topk_reference(
    q,
    prefix_k,
    *,
    block_size: int,
    top_m: int,
    route_tile: int,
):
    """Audit oracle for causal tile-shared remote routing.

    The first query row in each tile chooses the remote Landmark blocks for the
    whole tile.  Because that row is not later than any consumer in the tile,
    the candidate set cannot leak future current-chunk information backward.
    """
    if q.ndim != 4 or prefix_k.ndim != 4:
        raise ValueError("q/prefix_k must have shape [B,H,T,D]")
    block_size = int(block_size)
    route_tile = int(route_tile)
    top_m = int(top_m)
    if route_tile <= 0 or q.shape[-2] % route_tile:
        raise ValueError("query length must be divisible by route_tile")
    routers = q[..., ::route_tile, :]
    if prefix_k.shape[-2] % block_size:
        raise ValueError("remote prefix must contain complete Landmark blocks")
    num_blocks = prefix_k.shape[-2] // block_size
    if top_m <= 0 or top_m > num_blocks:
        raise ValueError("top_m must select at least one and at most every remote block")
    landmark_k = prefix_k[..., block_size - 1 :: block_size, :]
    scores = torch.einsum("bhqd,bhrd->bhqr", routers, landmark_k)
    return torch.topk(scores, k=top_m, dim=-1, largest=True, sorted=True).indices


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
    if prefix_compressed_kv is None:
        combined_c = current_compressed_kv
        combined_r = current_k_rope
    else:
        if prefix_k_rope is None:
            raise ValueError("compressed MLA history requires k_rope")
        if prefix_compressed_kv.shape[:1] != current_compressed_kv.shape[:1]:
            raise ValueError("compressed MLA history batch geometry changed")
        if prefix_compressed_kv.shape[-1] != current_compressed_kv.shape[-1]:
            raise ValueError("compressed MLA latent rank changed")
        if prefix_k_rope.shape[0] != current_k_rope.shape[0] or prefix_k_rope.shape[-2:] != current_k_rope.shape[-2:]:
            raise ValueError("compressed MLA RoPE geometry changed")
        combined_c = torch.cat((prefix_compressed_kv.detach(), current_compressed_kv), dim=1)
        combined_r = torch.cat((prefix_k_rope.detach(), current_k_rope), dim=1)
    if max_history_tokens == 0:
        return {
            "compressed_kv": combined_c[:, :0].detach(),
            "k_rope": combined_r[:, :0].detach(),
        }
    if combined_c.size(1) > max_history_tokens:
        combined_c = combined_c[:, -max_history_tokens:]
        combined_r = combined_r[:, -max_history_tokens:]
    return {
        "compressed_kv": combined_c.contiguous().detach(),
        "k_rope": combined_r.contiguous().detach(),
    }


def _require_sparse_remote_landmark_kernels():
    """Return the exact/split Triton modules required by sparse logical MLA."""
    import speed.landmark.triton_exact as exact_mod
    import speed.landmark.triton_split as split_mod

    required_exact = ("_fwd_kernel",)
    required_split = ("split_backward",)
    if any(not hasattr(exact_mod, name) for name in required_exact):
        raise RuntimeError("Sparse remote Landmark requires the bundled exact Triton forward kernel")
    if any(not hasattr(split_mod, name) for name in required_split):
        raise RuntimeError("Sparse remote Landmark requires the bundled split backward kernels")
    return exact_mod, split_mod


def _expand_detached_mla_prefix_from_weight(
    prefix_compressed_kv,
    prefix_k_rope,
    kv_b_weight,
    *,
    n_head: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
):
    """Shared MLA history expansion used by forward and HISA backward replay."""
    from speed.landmark.mla_prefix import expand_mla_prefix
    return expand_mla_prefix(prefix_compressed_kv, prefix_k_rope, kv_b_weight,
        n_head=n_head, qk_nope_head_dim=qk_nope_head_dim, v_head_dim=v_head_dim)


@triton.jit
def _remote_landmark_score_kernel(
    Q,
    LandmarkK,
    Scores,
    NQ: tl.constexpr,
    NR: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BR: tl.constexpr,
):
    q_tile = tl.program_id(0)
    bh = tl.program_id(1)
    r_tile = tl.program_id(2)
    rows = q_tile * BQ + tl.arange(0, BQ)
    rem = r_tile * BR + tl.arange(0, BR)
    dims = tl.arange(0, D)
    q = tl.load(
        Q + (bh * NQ + rows[:, None]) * D + dims[None, :],
        mask=rows[:, None] < NQ,
        other=0.0,
    )
    k = tl.load(
        LandmarkK + (bh * NR + rem[None, :]) * D + dims[:, None],
        mask=rem[None, :] < NR,
        other=0.0,
    )
    score = tl.dot(q, k, allow_tf32=False)
    tl.store(
        Scores + (bh * NQ + rows[:, None]) * NR + rem[None, :],
        score,
        mask=(rows[:, None] < NQ) & (rem[None, :] < NR),
    )


@triton.jit
def _remote_sparse_merge_fwd_kernel(
    Q,
    PrefixK,
    PrefixV,
    Routes,
    Out,
    L,
    M,
    NQ: tl.constexpr,
    NP: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
    TOPM: tl.constexpr,
    SCALE: tl.constexpr,
):
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    rows = tile * ROUTE_TILE + tl.arange(0, ROUTE_TILE)
    dims = tl.arange(0, D)
    cols = tl.arange(0, BLK)
    qoff = (bh * NQ + rows[:, None]) * D + dims[None, :]
    q = tl.load(Q + qoff)
    acc = tl.load(Out + qoff).to(tl.float32)
    l_prev = tl.load(L + bh * NQ + rows).to(tl.float32)
    m_prev = tl.load(M + bh * NQ + rows).to(tl.float32)
    num_tiles: tl.constexpr = NQ // ROUTE_TILE

    for rank in range(0, TOPM):
        block_id = tl.load(Routes + (bh * num_tiles + tile) * TOPM + rank)
        koff = (bh * NP + block_id * BLK + cols[:, None]) * D + dims[None, :]
        k = tl.load(PrefixK + koff)
        qk = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE
        is_landmark = cols == BLK - 1
        landmark_qk = tl.max(tl.where(is_landmark[None, :], qk, -float("inf")), axis=1)
        normal_qk = tl.where(is_landmark[None, :], -float("inf"), qk)
        normal_m = tl.max(normal_qk, axis=1)
        normal_p = tl.exp(normal_qk - normal_m[:, None])
        normal_p = normal_p / tl.sum(normal_p, axis=1)[:, None]
        v = tl.load(PrefixV + koff)
        block_value = tl.dot(normal_p.to(q.dtype), v, allow_tf32=False)

        m_curr = tl.maximum(m_prev, landmark_qk)
        local_mass = l_prev * tl.exp(m_prev - m_curr)
        remote_mass = tl.exp(landmark_qk - m_curr)
        l_curr = local_mass + remote_mass
        inv_l = 1.0 / l_curr
        acc = acc * (local_mass * inv_l)[:, None]
        acc += block_value * (remote_mass * inv_l)[:, None]
        l_prev = l_curr
        m_prev = m_curr

    tl.store(Out + qoff, acc)
    tl.store(L + bh * NQ + rows, l_prev)
    tl.store(M + bh * NQ + rows, m_prev)


@triton.jit
def _remote_sparse_dq_kernel(
    Q,
    PrefixK,
    PrefixV,
    Routes,
    Out,
    DO,
    L,
    M,
    DQ,
    NQ: tl.constexpr,
    NP: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
    TOPM: tl.constexpr,
    SCALE: tl.constexpr,
):
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    rows = tile * ROUTE_TILE + tl.arange(0, ROUTE_TILE)
    dims = tl.arange(0, D)
    cols = tl.arange(0, BLK)
    qoff = (bh * NQ + rows[:, None]) * D + dims[None, :]
    q = tl.load(Q + qoff)
    do = tl.load(DO + qoff)
    out = tl.load(Out + qoff).to(tl.float32)
    delta = tl.sum(out * do.to(tl.float32), axis=1)
    m = tl.load(M + bh * NQ + rows).to(tl.float32)
    inv_l = 1.0 / tl.load(L + bh * NQ + rows).to(tl.float32)
    dq = tl.zeros((ROUTE_TILE, D), dtype=tl.float32)
    num_tiles: tl.constexpr = NQ // ROUTE_TILE

    for rank in range(0, TOPM):
        block_id = tl.load(Routes + (bh * num_tiles + tile) * TOPM + rank)
        koff = (bh * NP + block_id * BLK + cols[:, None]) * D + dims[None, :]
        k = tl.load(PrefixK + koff)
        v = tl.load(PrefixV + koff)
        qk = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE
        is_landmark = cols == BLK - 1
        landmark_qk = tl.max(tl.where(is_landmark[None, :], qk, -float("inf")), axis=1)
        normal_qk = tl.where(is_landmark[None, :], -float("inf"), qk)
        normal_m = tl.max(normal_qk, axis=1)
        cond = tl.exp(normal_qk - normal_m[:, None])
        cond = cond / tl.sum(cond, axis=1)[:, None]
        gate = tl.exp(landmark_qk - m) * inv_l
        dp = tl.dot(do, tl.trans(v), allow_tf32=False)
        avg = tl.sum(cond * dp, axis=1)
        p = gate[:, None] * cond
        ds = tl.where(
            is_landmark[None, :],
            gate[:, None] * (avg - delta)[:, None],
            p * (dp - avg[:, None]),
        )
        dq += tl.dot(ds.to(q.dtype), k, allow_tf32=False)

    dq_existing = tl.load(DQ + qoff).to(tl.float32)
    tl.store(DQ + qoff, dq_existing + dq * SCALE)


def _build_causal_tile_remote_routes_cuda(
    q_heads,
    prefix_compressed_kv,
    prefix_k_rope,
    kv_b_weight,
    *,
    n_head: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    block_size: int,
    top_m: int,
    route_tile: int,
    query_chunk: int,
):
    """Build causal tile-shared Top-M routes without materializing token scores."""
    if not q_heads.is_cuda:
        raise RuntimeError("sparse remote Landmark routing requires CUDA")
    B, H, NQ, D = q_heads.shape
    block_size = int(block_size)
    top_m = int(top_m)
    route_tile = int(route_tile)
    query_chunk = int(query_chunk)
    if H != int(n_head) or D != int(qk_nope_head_dim) + int(prefix_k_rope.size(-1)):
        raise RuntimeError("sparse remote router head geometry mismatch")
    if NQ % route_tile:
        raise RuntimeError("route tile must divide the physical query length")
    if prefix_compressed_kv.size(1) % block_size:
        raise RuntimeError("remote compressed history must be Landmark-block aligned")
    num_remote_blocks = prefix_compressed_kv.size(1) // block_size
    if top_m <= 0 or top_m > num_remote_blocks:
        raise RuntimeError(
            f"LANDMARK_REMOTE_TOP_M={top_m} is invalid for {num_remote_blocks} remote blocks"
        )
    if query_chunk <= 0:
        raise RuntimeError("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK must be positive")

    with torch.no_grad():
        landmark_c = prefix_compressed_kv[:, block_size - 1 :: block_size].contiguous()
        landmark_r = prefix_k_rope[:, block_size - 1 :: block_size].contiguous()
        landmark_k, _ = _expand_detached_mla_prefix_from_weight(
            landmark_c,
            landmark_r,
            kv_b_weight,
            n_head=n_head,
            qk_nope_head_dim=qk_nope_head_dim,
            v_head_dim=v_head_dim,
        )
        routers = q_heads[:, :, ::route_tile, :].detach().contiguous()
        num_routers = routers.size(2)
        route_chunks = []
        for start in range(0, num_routers, query_chunk):
            qpart = routers[:, :, start : start + query_chunk].contiguous()
            qn = qpart.size(2)
            scores = torch.empty(
                (B, H, qn, num_remote_blocks),
                device=qpart.device,
                dtype=torch.float32,
            )
            grid = (
                triton.cdiv(qn, 16),
                B * H,
                triton.cdiv(num_remote_blocks, 32),
            )
            _remote_landmark_score_kernel[grid](
                qpart,
                landmark_k,
                scores,
                NQ=qn,
                NR=num_remote_blocks,
                D=D,
                BQ=16,
                BR=32,
                num_warps=4,
                num_stages=1,
            )
            route_chunks.append(
                torch.topk(scores, k=top_m, dim=-1, largest=True, sorted=True)
                .indices.to(torch.int32)
            )
        return torch.cat(route_chunks, dim=2).contiguous()


class _SparseRemoteLogicalLandmarkAttention(torch.autograd.Function):
    """Exact local Landmark attention plus sparse detached remote blocks."""

    @staticmethod
    def forward(
        ctx,
        q,
        current_k,
        current_v,
        prefix_compressed_kv,
        prefix_k_rope,
        kv_b_weight,
        route_ids,
        n_head,
        qk_nope_head_dim,
        v_head_dim,
        block_size,
        route_tile,
        scale,
    ):
        exact_mod, _ = _require_sparse_remote_landmark_kernels()
        q = q.contiguous()
        current_k = current_k.contiguous()
        current_v = current_v.contiguous()
        prefix_compressed_kv = prefix_compressed_kv.contiguous()
        prefix_k_rope = prefix_k_rope.contiguous()
        route_ids = route_ids.contiguous()
        B, H, NQ, D = q.shape
        block_size = int(block_size)
        route_tile = int(route_tile)
        top_m = int(route_ids.size(-1))
        if H != int(n_head) or D != 64 or block_size != 64:
            raise RuntimeError("sparse logical Landmark is qualified only for H-compatible D=64, block=64")
        if route_tile not in (16, 32, 64) or NQ % route_tile:
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must be 16, 32, or 64 and divide NQ")
        if q.dtype not in (torch.float16, torch.bfloat16) or not q.is_cuda:
            raise RuntimeError("sparse logical Landmark requires CUDA FP16/BF16 tensors")
        if current_k.shape != q.shape or current_v.shape != q.shape:
            raise RuntimeError("sparse logical Landmark requires equal q/k/v D=64 geometry")
        if route_ids.shape != (B, H, NQ // route_tile, top_m):
            raise RuntimeError("sparse logical Landmark route tensor has invalid shape")

        prefix_k, prefix_v = _expand_detached_mla_prefix_from_weight(
            prefix_compressed_kv,
            prefix_k_rope,
            kv_b_weight,
            n_head=n_head,
            qk_nope_head_dim=qk_nope_head_dim,
            v_head_dim=v_head_dim,
        )
        NP = prefix_k.size(2)
        out = torch.empty_like(q)
        l = torch.empty((B * H, NQ), device=q.device, dtype=torch.float32)
        m = torch.empty_like(l)
        grid_local = (triton.cdiv(NQ, block_size), B * H, 1)
        exact_mod._fwd_kernel[grid_local](
            q,
            current_k,
            current_v,
            float(scale),
            out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            current_k.stride(0), current_k.stride(1), current_k.stride(2), current_k.stride(3),
            current_v.stride(0), current_v.stride(1), current_v.stride(2), current_v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            l,
            m,
            B,
            H,
            NQ,
            NQ,
            BLOCK=block_size,
            BLOCK_DMODEL=D,
            N_PREFIX_Q=0,
            num_warps=4,
            num_stages=2,
        )
        _remote_sparse_merge_fwd_kernel[(NQ // route_tile, B * H)](
            q,
            prefix_k,
            prefix_v,
            route_ids,
            out,
            l,
            m,
            NQ=NQ,
            NP=NP,
            D=D,
            BLK=block_size,
            ROUTE_TILE=route_tile,
            TOPM=top_m,
            SCALE=float(scale),
            num_warps=4 if route_tile <= 32 else 8,
            num_stages=1,
        )
        # Preserve only the compressed history plus the kv_b weight; backward
        # re-expands the detached prefix once, exactly like the HISA remote
        # path.  Holding the expanded pk/pv (2 x ~294 MB per layer execution at
        # 114,688 history tokens) fit the 64K envelope but not 128K.
        ctx.save_for_backward(
            q,
            current_k,
            current_v,
            prefix_compressed_kv,
            prefix_k_rope,
            kv_b_weight,
            route_ids,
            out,
            l,
            m,
        )
        ctx.n_head = int(n_head)
        ctx.qk_nope_head_dim = int(qk_nope_head_dim)
        ctx.v_head_dim = int(v_head_dim)
        ctx.block_size = block_size
        ctx.route_tile = route_tile
        ctx.scale = float(scale)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        _, split_mod = _require_sparse_remote_landmark_kernels()
        (
            q,
            current_k,
            current_v,
            prefix_compressed_kv,
            prefix_k_rope,
            kv_b_weight,
            route_ids,
            out,
            l,
            m,
        ) = ctx.saved_tensors
        prefix_k, prefix_v = _expand_detached_mla_prefix_from_weight(
            prefix_compressed_kv,
            prefix_k_rope,
            kv_b_weight,
            n_head=ctx.n_head,
            qk_nope_head_dim=ctx.qk_nope_head_dim,
            v_head_dim=ctx.v_head_dim,
        )
        do = do.contiguous()
        dq, dk, dv = split_mod.split_backward(
            q,
            current_k,
            current_v,
            out,
            do,
            l,
            m,
            block_size=ctx.block_size,
            scale=ctx.scale,
        )
        with nvtx_range("LANDMARK/BWD/REMOTE_DQ"):
            _remote_sparse_dq_kernel[(q.size(2) // ctx.route_tile, q.size(0) * q.size(1))](
                q,
                prefix_k,
                prefix_v,
                route_ids,
                out,
                do,
                l,
                m,
                dq,
                NQ=q.size(2),
                NP=prefix_k.size(2),
                D=q.size(3),
                BLK=ctx.block_size,
                ROUTE_TILE=ctx.route_tile,
                TOPM=route_ids.size(-1),
                SCALE=ctx.scale,
                num_warps=4 if ctx.route_tile <= 32 else 8,
                num_stages=1,
            )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None


_SPARSE_REMOTE_CUDA_SELFTEST_DONE = False


def _validate_sparse_remote_cuda_once(*, top_m: int, route_tile: int):
    """Compile and numerically audit the production sparse CUDA path once.

    The audit deliberately selects every one of 16 detached remote blocks, so
    sparse remote attention must reduce to the exact grouped-softmax oracle.
    It checks forward plus dQ/dK/dV while restoring RNG state afterwards.
    """
    global _SPARSE_REMOTE_CUDA_SELFTEST_DONE
    if _SPARSE_REMOTE_CUDA_SELFTEST_DONE:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Sparse remote Landmark CUDA self-test requires CUDA")

    from speed.landmark.reference import landmark_attention_factorized

    dev = torch.cuda.current_device()
    block = 64
    top_m = int(top_m)
    route_tile = int(route_tile)
    if top_m not in (16, 32, 64) or route_tile not in (16, 32, 64):
        raise RuntimeError("Sparse remote Landmark CUDA self-test received an unqualified config")
    n_head = 1
    qk_nope = 48
    rope_dim = 16
    v_dim = 64
    rank = 256
    nq = block
    nprefix = block * top_m
    scale = 1.0 / math.sqrt(64)
    dtype = torch.bfloat16

    with torch.random.fork_rng(devices=[dev], enabled=True):
        torch.manual_seed(920260905)
        torch.cuda.manual_seed_all(920260905)

        q0 = torch.randn((1, 1, nq, 64), device="cuda", dtype=dtype)
        k0 = torch.randn_like(q0)
        v0 = torch.randn_like(q0)
        prefix_c = torch.randn((1, nprefix, rank), device="cuda", dtype=dtype)
        prefix_r = torch.randn((1, nprefix, 1, rope_dim), device="cuda", dtype=dtype)
        weight = torch.randn(
            (n_head * (qk_nope + v_dim), rank), device="cuda", dtype=dtype
        ) * 0.02
        with torch.no_grad():
            p_k, p_v = _expand_detached_mla_prefix_from_weight(
                prefix_c, prefix_r, weight,
                n_head=n_head,
                qk_nope_head_dim=qk_nope,
                v_head_dim=v_dim,
            )
            route_probe = _build_causal_tile_remote_routes_cuda(
                q0, prefix_c, prefix_r, weight,
                n_head=n_head,
                qk_nope_head_dim=qk_nope,
                v_head_dim=v_dim,
                block_size=block,
                top_m=min(4, top_m),
                route_tile=route_tile,
                query_chunk=32,
            )
            route_ref = _causal_tile_landmark_topk_reference(
                q0.float(), p_k.float(), block_size=block, top_m=min(4, top_m), route_tile=route_tile
            )
            if not torch.equal(route_probe.long(), route_ref.long()):
                raise RuntimeError("Sparse remote Landmark CUDA self-test router mismatch")

        routes = torch.arange(top_m, device="cuda", dtype=torch.int32).view(1, 1, 1, top_m)
        routes = routes.expand(1, 1, nq // route_tile, top_m).contiguous()
        upstream = torch.randn_like(q0)

        q = q0.detach().clone().requires_grad_(True)
        ck = k0.detach().clone().requires_grad_(True)
        cv = v0.detach().clone().requires_grad_(True)
        got = _SparseRemoteLogicalLandmarkAttention.apply(
            q, ck, cv, prefix_c, prefix_r, weight, routes,
            n_head, qk_nope, v_dim, block, route_tile, scale,
        )
        got_grads = torch.autograd.grad((got * upstream).sum(), (q, ck, cv))

        rq = q0.float().requires_grad_(True)
        rk = k0.float().requires_grad_(True)
        rv = v0.float().requires_grad_(True)
        ref = landmark_attention_factorized(
            rq,
            torch.cat((p_k.float(), rk), dim=-2),
            torch.cat((p_v.float(), rv), dim=-2),
            block_size=block,
            scale=scale,
            query_start=nprefix,
        )
        ref_grads = torch.autograd.grad(
            (ref * upstream.float()).sum(), (rq, rk, rv)
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(got.float(), ref.detach(), rtol=0.06, atol=0.06)
        for got_grad, ref_grad in zip(got_grads, ref_grads):
            torch.testing.assert_close(
                got_grad.float(), ref_grad.detach(), rtol=0.10, atol=0.10
            )

    _SPARSE_REMOTE_CUDA_SELFTEST_DONE = True
    print(
        "✅ Sparse remote Landmark CUDA self-test: PASS | "
        f"block64/top{top_m}/tile{route_tile} | router+fwd+dQ+dK+dV"
    )


class NativeMLASelfAttention(nn.Module):
    """Native MLA attention with decoupled RoPE and joint KV latent compression.

    Training / prefill path:
      compressed_kv -> kv_b_proj -> expanded k_nope/value -> SDPA
      -> optional SDPA-output gate Y * sigmoid(X W_theta) -> Wo

    Decode path:
      cache only compressed_kv and rotated k_rope. The noPE key projection is
      absorbed into the query-side score computation:

        q_nope · (W_k_up c_i) = (q_nope W_k_up) · c_i

      Values are reconstructed after softmax from the latent context:

        sum_i a_i (W_v_up c_i) = W_v_up sum_i a_i c_i

    This preserves the training graph while adding the MLA inference-time cache
    advantage. No training code calls decode_step().
    """
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.layer_idx = -1 if layer_idx is None else int(layer_idx)
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        assert config.mla_kv_rank > 0, "MLA_KV_RANK must be positive"
        assert config.mla_q_rank >= 0, "MLA_Q_RANK must be >= 0; set 0 to disable Q low-rank"
        assert config.mla_qk_rope_head_dim > 0, "MLA_QK_ROPE_HEAD_DIM must be positive for native MLA"
        assert config.mla_qk_rope_head_dim % 2 == 0, "MLA_QK_ROPE_HEAD_DIM must be even for RoPE"
        assert config.mla_qk_nope_head_dim > 0, "MLA_QK_NOPE_HEAD_DIM must be positive"
        assert config.mla_v_head_dim > 0, "MLA_V_HEAD_DIM must be positive"

        self.landmark_enabled = (
            bool(getattr(config, "landmark_enabled", False))
            and self.layer_idx >= 0
            and self.layer_idx < int(getattr(config, "n_layer", 0))
        )
        self.landmark_backend = str(getattr(config, "landmark_backend", "triton")).lower()
        self.landmark_block_size = int(getattr(config, "landmark_block_size", 64))
        self.hisa_enabled = bool(getattr(config, "hisa_enabled", False))
        self.hisa_block_top_m = int(getattr(config, "hisa_block_top_m", 32))
        self.hisa_token_top_k = int(getattr(config, "hisa_token_top_k", 1024))
        if self.hisa_enabled:
            from speed.landmark.hisa_training import validate_hisa_config
            validate_hisa_config(config)
        self.remote_top_m = int(getattr(config, "landmark_remote_top_m", 32))
        self.remote_route_tile = int(getattr(config, "landmark_remote_route_tile", 16))
        self.remote_route_query_chunk = int(getattr(config, "landmark_remote_route_query_chunk", 2048))
        if self.remote_top_m not in (0, 16, 32, 64):
            raise RuntimeError("LANDMARK_REMOTE_TOP_M must be one of: 0, 16, 32, 64")
        if self.remote_route_tile not in (16, 32, 64):
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must be one of: 16, 32, 64")
        if self.remote_route_query_chunk <= 0:
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK must be positive")
        self.attention_kind = "native_mla"
        self.n_head = config.n_head
        self.qk_nope_head_dim = int(config.mla_qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.mla_qk_rope_head_dim)
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(config.mla_v_head_dim)
        self.kv_rank = int(config.mla_kv_rank)
        self.q_rank = int(config.mla_q_rank)

        self.q_size = self.n_head * self.q_head_dim
        self.v_size = self.n_head * self.v_head_dim
        self.kv_b_size = self.n_head * (self.qk_nope_head_dim + self.v_head_dim)
        self.use_nope = bool(getattr(config, "mla_use_nope", False))
        self.attention_backend = str(getattr(config, "mla_attention_backend", "flash")).lower()
        if self.attention_backend not in ("flash", "sdpa", "auto"):
            raise RuntimeError("MLA_ATTENTION_BACKEND must be one of: flash, sdpa, auto")
        self.flash_supported_shape = self.q_head_dim == self.v_head_dim
        if self.landmark_enabled and self.q_head_dim != self.v_head_dim:
            raise RuntimeError(
                "Exact Landmark MLA requires q/k/value head dimensions to match "
                f"({self.q_head_dim} != {self.v_head_dim})"
            )
        if self.landmark_backend not in ("triton", "reference"):
            raise RuntimeError("LANDMARK_BACKEND must be one of: triton, reference")
        self.fuse_qkv_rope_pack = bool(getattr(config, "mla_fuse_qkv_rope_pack", True))
        self.fuse_gate_o_proj = bool(getattr(config, "mla_fuse_gate_o_proj", True))

        self.gated_attention_enabled = bool(getattr(config, "gated_attention_enabled", True))
        self.gated_attention_position = str(getattr(config, "gated_attention_position", "sdpa")).lower()
        self.gated_attention_granularity = str(getattr(config, "gated_attention_granularity", "elementwise")).lower()
        self.gated_attention_head_specific = bool(getattr(config, "gated_attention_head_specific", True))
        self.gated_attention_activation = str(getattr(config, "gated_attention_activation", "sigmoid")).lower()
        if self.gated_attention_granularity in ("element", "element-wise", "element_wise"):
            self.gated_attention_granularity = "elementwise"
        if self.gated_attention_granularity in ("head", "head-wise", "head_wise"):
            self.gated_attention_granularity = "headwise"
        if self.gated_attention_activation in ("ns-sigmoid", "nonsparse_sigmoid", "non_sparse_sigmoid"):
            self.gated_attention_activation = "ns_sigmoid"
        if self.gated_attention_position != "sdpa":
            raise RuntimeError("GATED_ATTENTION implements the paper's G1 SDPA-output gate; position must be 'sdpa'")
        if self.gated_attention_granularity not in ("elementwise", "headwise"):
            raise RuntimeError("GATED_ATTENTION_GRANULARITY must be one of: elementwise, headwise")
        if self.gated_attention_activation not in ("sigmoid", "ns_sigmoid"):
            raise RuntimeError("GATED_ATTENTION_ACTIVATION must be one of: sigmoid, ns_sigmoid")

        # Fuse W_theta into the query-side projection. This is exactly equivalent
        # to a separate gate projection X @ W_theta because the added output rows
        # are independent parameters, but it avoids an extra Linear/GEMM launch.
        if self.gated_attention_enabled:
            if self.gated_attention_granularity == "headwise":
                self.sdpa_output_gate_dim = self.n_head if self.gated_attention_head_specific else 1
            else:
                self.sdpa_output_gate_dim = (
                    self.n_head * self.v_head_dim if self.gated_attention_head_specific else self.v_head_dim
                )
        else:
            self.sdpa_output_gate_dim = 0

        # Query low-rank path. DeepSeek-V2 uses q_a -> norm -> q_b.
        # Q_RANK=0 is supported as an ablation, but native MLA default keeps the Q low-rank path.
        if self.q_rank > 0:
            self.qkv_a_proj = nn.Linear(
                config.n_embd,
                self.q_rank + self.kv_rank + self.qk_rope_head_dim + self.sdpa_output_gate_dim,
                bias=config.bias,
            )
            self.q_a_layernorm = RMSNorm(self.q_rank, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True)))
            self.q_b_proj = nn.Linear(self.q_rank, self.q_size, bias=False)
            self.q_proj = None
            self.kv_a_proj_with_mqa = None
        else:
            self.qkv_a_proj = None
            self.q_a_layernorm = None
            self.q_b_proj = None
            self.q_proj = nn.Linear(config.n_embd, self.q_size + self.sdpa_output_gate_dim, bias=config.bias)
            self.kv_a_proj_with_mqa = nn.Linear(
                config.n_embd,
                self.kv_rank + self.qk_rope_head_dim,
                bias=config.bias,
            )

        # KV joint latent path. kv_a also emits the per-token RoPE key channel.
        # In autoregressive decode, the compressed_kv and k_rope are the cacheable objects.
        self.kv_a_layernorm = RMSNorm(self.kv_rank, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True)))
        self.kv_b_proj = nn.Linear(self.kv_rank, self.kv_b_size, bias=False)

        self.o_proj = nn.Linear(self.v_size, config.n_embd, bias=config.bias)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.qk_rope_head_dim, 2).float() / self.qk_rope_head_dim))
        t = torch.arange(config.block_size).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs), persistent=False)

    def _shape_sdpa_output_gate_score(self, gate_score, B, T):
        if gate_score is None:
            return None
        if self.gated_attention_granularity == "headwise":
            if self.gated_attention_head_specific:
                return gate_score.view(B, T, self.n_head, 1)
            return gate_score.view(B, T, 1, 1)
        if self.gated_attention_head_specific:
            return gate_score.view(B, T, self.n_head, self.v_head_dim)
        return gate_score.view(B, T, 1, self.v_head_dim)

    def _compute_q_kv_rope(self, x):
        B, T, _ = x.size()
        gate_score = None
        if self.q_rank > 0:
            qkv_latent = self.qkv_a_proj(x)
            if self.sdpa_output_gate_dim > 0:
                q_latent, kv_plus_rope, gate_score = qkv_latent.split(
                    [self.q_rank, self.kv_rank + self.qk_rope_head_dim, self.sdpa_output_gate_dim],
                    dim=-1,
                )
                gate_score = self._shape_sdpa_output_gate_score(gate_score, B, T)
            else:
                q_latent, kv_plus_rope = qkv_latent.split(
                    [self.q_rank, self.kv_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
            q = self.q_b_proj(self.q_a_layernorm(q_latent))
        else:
            q = self.q_proj(x)
            if self.sdpa_output_gate_dim > 0:
                q, gate_score = q.split([self.q_size, self.sdpa_output_gate_dim], dim=-1)
                gate_score = self._shape_sdpa_output_gate_score(gate_score, B, T)
            kv_plus_rope = self.kv_a_proj_with_mqa(x)
        q = q.view(B, T, self.n_head, self.q_head_dim)
        compressed_kv, k_rope = kv_plus_rope.split([self.kv_rank, self.qk_rope_head_dim], dim=-1)
        compressed_kv = self.kv_a_layernorm(compressed_kv)
        k_rope = k_rope.view(B, T, 1, self.qk_rope_head_dim)
        return q, compressed_kv, k_rope, gate_score

    def _compute_q(self, x):
        q, _, _, _ = self._compute_q_kv_rope(x)
        return q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

    def _compute_compressed_kv_and_rope(self, x):
        _, compressed_kv, k_rope, _ = self._compute_q_kv_rope(x)
        return compressed_kv, k_rope

    def _rope_cos_sin(self, x, start_pos, T):
        end_pos = int(start_pos) + int(T)
        if end_pos > self.cos_cached.size(0):
            raise RuntimeError(
                f"MLA RoPE position {end_pos} exceeds block_size cache {self.cos_cached.size(0)}"
            )
        return self.cos_cached[start_pos:end_pos].to(x.dtype), self.sin_cached[start_pos:end_pos].to(x.dtype)

    def _activate_sdpa_output_gate(self, gate_score, dtype):
        if gate_score is None:
            return None
        if self.gated_attention_activation == "sigmoid":
            return torch.sigmoid(gate_score).to(dtype=dtype)
        if self.gated_attention_activation == "ns_sigmoid":
            # Paper Sec. 4.2 ablation: NS-sigmoid(x) = 0.5 + 0.5 * sigmoid(x).
            return (0.5 + 0.5 * torch.sigmoid(gate_score)).to(dtype=dtype)
        raise RuntimeError(f"Unsupported GATED_ATTENTION_ACTIVATION={self.gated_attention_activation!r}")

    def _apply_sdpa_output_gate(self, y, gate_score):
        if gate_score is None:
            return y
        B, T, H, D = y.shape
        if H != self.n_head or D != self.v_head_dim:
            raise RuntimeError(
                f"SDPA gate expected y [B,T,{self.n_head},{self.v_head_dim}], got {tuple(y.shape)}"
            )
        if gate_score.shape[:-1] != (B, T, H) and gate_score.shape[:-1] != (B, T, 1):
            raise RuntimeError(f"Bad SDPA gate shape {tuple(gate_score.shape)} for y {tuple(y.shape)}")
        if gate_score.size(-1) not in (1, D):
            raise RuntimeError(f"Bad SDPA gate last dim {gate_score.size(-1)}; expected 1 or {D}")
        gate = self._activate_sdpa_output_gate(gate_score, y.dtype)
        return y * gate

    def _pack_qk_reference(self, q, k_nope, k_rope, start_pos, T):
        B = q.size(0)
        if self.use_nope:
            q_packed = q.contiguous()
            k_packed = torch.cat(
                (k_nope, k_rope.expand(B, T, self.n_head, self.qk_rope_head_dim)),
                dim=-1,
            ).contiguous()
            return q_packed, k_packed, k_rope

        cos, sin = self._rope_cos_sin(q, start_pos=start_pos, T=T)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_rope = apply_rope_triton(q_rope, cos, sin)
        k_rope_rot = apply_rope_triton(k_rope, cos, sin)
        q_packed = torch.cat((q_nope, q_rope), dim=-1).contiguous()
        k_packed = torch.cat(
            (k_nope, k_rope_rot.expand(B, T, self.n_head, self.qk_rope_head_dim)),
            dim=-1,
        ).contiguous()
        return q_packed, k_packed, k_rope_rot

    def _pack_qk(self, q, k_nope, k_rope, start_pos, T):
        can_fuse = (
            self.fuse_qkv_rope_pack
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )
        if not can_fuse:
            return self._pack_qk_reference(q, k_nope, k_rope, start_pos, T)
        if self.use_nope:
            return q.contiguous(), fused_mla_pack_k(k_nope, k_rope), k_rope
        cos, sin = self._rope_cos_sin(q, start_pos=start_pos, T=T)
        return fused_mla_pack_qk_rope(q, k_nope, k_rope, cos, sin)

    def _project_gated_output(self, y, gate_score):
        can_fuse = (
            gate_score is not None
            and self.fuse_gate_o_proj
            and y.is_cuda
            and isinstance(self.o_proj, nn.Linear)
            and y.dtype == torch.bfloat16
            and self.o_proj.weight.dtype == torch.bfloat16
        )
        if can_fuse:
            return fused_gate_linear(
                y,
                gate_score,
                self.o_proj,
                self.n_head,
                self.v_head_dim,
                self.gated_attention_granularity,
                self.gated_attention_head_specific,
                self.gated_attention_activation,
            )
        y = self._apply_sdpa_output_gate(y, gate_score)
        B, T, _, _ = y.shape
        return self.o_proj(y.contiguous().view(B, T, self.v_size))

    def _expanded_attention_from_parts(self, q, compressed_kv, k_rope, gate_score=None, start_pos=0, is_causal=True):
        B, T, _, _ = q.size()
        kv = self.kv_b_proj(compressed_kv).view(B, T, self.n_head, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        q_packed, k_packed, k_rope_rot = self._pack_qk(q, k_nope, k_rope, start_pos, T)

        if self.landmark_enabled:
            if not is_causal:
                raise RuntimeError("Landmark MLA production path requires causal attention")
            if T % self.landmark_block_size:
                raise RuntimeError(
                    f"Landmark MLA requires full blocks: T={T}, block={self.landmark_block_size}"
                )
            # exact_landmark_attention expects [B,H,T,D].  No silent fallback:
            # LANDMARK_BACKEND=triton must launch the Triton implementation.
            y = exact_landmark_attention(
                q_packed.transpose(1, 2).contiguous(),
                k_packed.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                block_size=self.landmark_block_size,
                backend=self.landmark_backend,
            ).transpose(1, 2)
        else:
            can_use_flash = (
                self.attention_backend in ("flash", "auto")
                and USE_FLASH_ATTN
                and q_packed.is_cuda
                and q_packed.dtype in (torch.float16, torch.bfloat16)
                and self.flash_supported_shape
            )
            if can_use_flash:
                y = flash_attn_func(
                    q_packed,
                    k_packed,
                    v if v.stride(-1) == 1 else v.contiguous(),
                    dropout_p=0.0,
                    causal=is_causal,
                )
            else:
                if self.attention_backend == "flash":
                    reason = []
                    if not USE_FLASH_ATTN:
                        reason.append(f"flash-attn import failed: {FLASH_ATTN_IMPORT_ERROR}")
                    if not q_packed.is_cuda:
                        reason.append("input is not CUDA")
                    if q_packed.dtype not in (torch.float16, torch.bfloat16):
                        reason.append(f"dtype={q_packed.dtype} is not fp16/bf16")
                    if not self.flash_supported_shape:
                        reason.append(f"flash-attn requires MLA_V_HEAD_DIM == q_head_dim ({self.v_head_dim} != {self.q_head_dim})")
                    raise RuntimeError("MLA_ATTENTION_BACKEND=flash requested but unavailable: " + "; ".join(reason))
                y = F.scaled_dot_product_attention(
                    q_packed.transpose(1, 2),
                    k_packed.transpose(1, 2),
                    v.transpose(1, 2),
                    is_causal=is_causal,
                ).transpose(1, 2)

        return self._project_gated_output(y, gate_score), k_rope_rot

    def forward(self, x):
        if os.environ.get("LANDMARK_MLA_UNIFIED", "0") == "1":
            from speed.landmark.mla_unified import unified_forward
            return unified_forward(self, x)
        q, compressed_kv, k_rope, gate_score = self._compute_q_kv_rope(x)
        y, _ = self._expanded_attention_from_parts(
            q,
            compressed_kv,
            k_rope,
            gate_score=gate_score,
            start_pos=0,
            is_causal=True,
        )
        return y

    def forward_logical_chunk(self, x, memory=None, max_history_tokens=0):
        """Train one physical chunk inside a larger logical context.

        The current physical chunk is always exact Landmark grouped-softmax.
        ``LANDMARK_REMOTE_TOP_M=0`` preserves the previous exact-prefix oracle.
        Positive Top-M values keep remote history detached/compressed and route
        only selected historical Landmark blocks.  Routing is tile-causal: the
        first query in each 16/32/64-row tile chooses candidates for that tile,
        so a later current-chunk row can never change an earlier row's set.
        """
        if os.environ.get("LANDMARK_MLA_UNIFIED", "0") == "1":
            from speed.landmark.mla_unified import unified_logical
            return unified_logical(self, x, memory, max_history_tokens)
        if not self.landmark_enabled:
            raise RuntimeError("logical-context MLA requires Landmark Attention")
        if not self.use_nope:
            raise RuntimeError(
                "logical-context training currently requires MLA_USE_NOPE=1; "
                "remote RoPE position remapping is not yet qualified"
            )
        B, T, _ = x.size()
        if T % self.landmark_block_size:
            raise RuntimeError(
                f"logical Landmark chunk T={T} must be divisible by block={self.landmark_block_size}"
            )

        q, compressed_kv, k_rope, gate_score = self._compute_q_kv_rope(x)
        kv = self.kv_b_proj(compressed_kv).view(
            B, T, self.n_head, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        q_packed, k_packed, _ = self._pack_qk(q, k_nope, k_rope, 0, T)
        q_heads = q_packed.transpose(1, 2).contiguous()
        current_k = k_packed.transpose(1, 2).contiguous()
        current_v = v.transpose(1, 2).contiguous()

        # Exact 64K oracle: retain the original expanded-prefix implementation
        # byte-for-byte in its mathematical path.  This remains the numerical
        # reference for sparse qualification and can be selected with Top-M=0.
        if self.remote_top_m == 0:
            if memory is None:
                all_k = current_k
                all_v = current_v
            else:
                prefix_k = memory.get("k")
                prefix_v = memory.get("v")
                if prefix_k is None or prefix_v is None:
                    raise RuntimeError("exact logical MLA memory requires both k and v")
                if prefix_k.shape[:2] != current_k.shape[:2] or prefix_v.shape[:2] != current_v.shape[:2]:
                    raise RuntimeError("logical MLA memory batch/head geometry changed")
                if prefix_k.size(-2) % self.landmark_block_size:
                    raise RuntimeError("logical MLA history must be Landmark-block aligned")
                all_k = torch.cat((prefix_k, current_k), dim=-2).contiguous()
                all_v = torch.cat((prefix_v, current_v), dim=-2).contiguous()

            y_heads = exact_landmark_attention(
                q_heads,
                all_k,
                all_v,
                block_size=self.landmark_block_size,
                backend=self.landmark_backend,
            )
            new_memory = retain_detached_kv_tail(
                all_k,
                all_v,
                max_history_tokens=int(max_history_tokens),
            )
        else:
            if os.environ.get("LANDMARK_BWD_IMPL", "split") != "split":
                raise RuntimeError("sparse logical Landmark requires LANDMARK_BWD_IMPL=split")
            if self.landmark_backend != "triton":
                raise RuntimeError("sparse logical Landmark requires LANDMARK_BACKEND=triton")
            if self.landmark_block_size != 64 or self.q_head_dim != 64 or self.v_head_dim != 64:
                raise RuntimeError(
                    "sparse logical Landmark is qualified only for block64 and q/k/v head dim64"
                )
            if T % self.remote_route_tile:
                raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must divide the physical model length")

            prefix_compressed_kv = None
            prefix_k_rope = None
            if memory is None:
                y_heads = exact_landmark_attention(
                    q_heads,
                    current_k,
                    current_v,
                    block_size=self.landmark_block_size,
                    backend=self.landmark_backend,
                )
            else:
                prefix_compressed_kv = memory.get("compressed_kv")
                prefix_k_rope = memory.get("k_rope")
                if prefix_compressed_kv is None or prefix_k_rope is None:
                    raise RuntimeError(
                        "sparse logical MLA memory requires compressed_kv and k_rope"
                    )
                if prefix_compressed_kv.ndim != 3 or prefix_k_rope.ndim != 4:
                    raise RuntimeError("sparse logical MLA memory rank changed")
                if prefix_compressed_kv.size(0) != B or prefix_k_rope.size(0) != B:
                    raise RuntimeError("sparse logical MLA memory batch geometry changed")
                if prefix_compressed_kv.size(1) != prefix_k_rope.size(1):
                    raise RuntimeError("sparse logical MLA latent/RoPE history length mismatch")
                if prefix_compressed_kv.size(1) % self.landmark_block_size:
                    raise RuntimeError("sparse logical MLA history must be Landmark-block aligned")
                num_remote_blocks = prefix_compressed_kv.size(1) // self.landmark_block_size
                if self.remote_top_m > num_remote_blocks:
                    raise RuntimeError(
                        f"LANDMARK_REMOTE_TOP_M={self.remote_top_m} exceeds "
                        f"available remote blocks={num_remote_blocks}"
                    )
                if self.hisa_enabled:
                    from speed.landmark.hisa_training import build_hisa_routes, hisa_remote_attention
                    with torch.no_grad():
                        prefix_k, prefix_v = _expand_detached_mla_prefix_from_weight(
                            prefix_compressed_kv.detach(), prefix_k_rope.detach(),
                            self.kv_b_proj.weight.detach(), n_head=self.n_head,
                            qk_nope_head_dim=self.qk_nope_head_dim, v_head_dim=self.v_head_dim,
                        )
                        route_ids, selected = build_hisa_routes(
                            q_heads, prefix_k, block_size=self.landmark_block_size,
                            block_top_m=self.hisa_block_top_m,
                            token_top_k=self.hisa_token_top_k, route_tile=self.remote_route_tile,
                            query_chunk=self.remote_route_query_chunk,
                        )
                    y_heads = hisa_remote_attention(
                        q_heads, current_k, current_v, prefix_k, prefix_v, route_ids, selected,
                        route_tile=self.remote_route_tile, block_size=self.landmark_block_size,
                        scale=1.0 / math.sqrt(self.q_head_dim),
                        prefix_compressed_kv=prefix_compressed_kv,
                        prefix_k_rope=prefix_k_rope,
                        prefix_weight=self.kv_b_proj.weight,
                    )
                else:
                    route_ids = _build_causal_tile_remote_routes_cuda(
                        q_heads,
                        prefix_compressed_kv,
                        prefix_k_rope,
                        self.kv_b_proj.weight,
                        n_head=self.n_head,
                        qk_nope_head_dim=self.qk_nope_head_dim,
                        v_head_dim=self.v_head_dim,
                        block_size=self.landmark_block_size,
                        top_m=self.remote_top_m,
                        route_tile=self.remote_route_tile,
                        query_chunk=self.remote_route_query_chunk,
                    )
                    y_heads = _SparseRemoteLogicalLandmarkAttention.apply(
                        q_heads,
                        current_k,
                        current_v,
                        prefix_compressed_kv,
                        prefix_k_rope,
                        self.kv_b_proj.weight,
                        route_ids,
                        self.n_head,
                        self.qk_nope_head_dim,
                        self.v_head_dim,
                        self.landmark_block_size,
                        self.remote_route_tile,
                        1.0 / math.sqrt(self.q_head_dim),
                    )

            new_memory = _retain_detached_compressed_mla_tail(
                prefix_compressed_kv,
                prefix_k_rope,
                compressed_kv,
                k_rope,
                max_history_tokens=int(max_history_tokens),
            )

        y = y_heads.transpose(1, 2)
        y = self._project_gated_output(y, gate_score)
        return y, new_memory

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        """Full-sequence MLA prefill with preallocated compressed latent KV cache.

        The output is numerically the same path as forward(): expanded K/V + SDPA.
        The cache stores only:
          compressed_kv: [B, max_cache_len, kv_rank]
          k_rope:        [B, max_cache_len, rope_dim] after RoPE
        and uses seq_len to mark the live prefix. No expanded K/V is cached.
        """
        B, T, _ = x.size()
        q, compressed_kv, k_rope, gate_score = self._compute_q_kv_rope(x)
        y, k_rope_rot = self._expanded_attention_from_parts(
            q,
            compressed_kv,
            k_rope,
            gate_score=gate_score,
            start_pos=0,
            is_causal=True,
        )

        max_cache_len = _validate_cache_capacity(max_cache_len, T, self.cos_cached.size(0), "MLA cache")
        cache_dtype = compressed_kv.dtype if cache_dtype is None else _resolve_inference_dtype(cache_dtype)
        compressed_cache = torch.empty(
            (B, max_cache_len, self.kv_rank),
            device=compressed_kv.device,
            dtype=cache_dtype,
        )
        k_rope_cache = torch.empty(
            (B, max_cache_len, self.qk_rope_head_dim),
            device=k_rope_rot.device,
            dtype=cache_dtype,
        )
        compressed_cache[:, :T].copy_(compressed_kv.to(dtype=cache_dtype))
        k_rope_cache[:, :T].copy_(k_rope_rot.squeeze(2).to(dtype=cache_dtype))
        cache = {
            "kind": "native_mla",
            "compressed_kv": compressed_cache,
            "k_rope": k_rope_cache,
            "seq_len": int(T),
            "max_seq_len": int(max_cache_len),
            "preallocated": True,
        }
        return y, cache

    def decode_step(self, x, cache=None):
        """Decode one token using MLA latent KV cache + absorbed noPE score.

        x must be [B, 1, C]. The cache length defines the absolute RoPE position
        for the current token. This method writes current-token compressed_kv and
        k_rope into the preallocated cache before computing attention, so the
        current token can attend to itself exactly like causal full-sequence decoding.
        """
        B, T, _ = x.size()
        if T != 1:
            raise RuntimeError(f"MLA decode_step expects T=1, got T={T}")

        past_len = 0 if cache is None else int(cache.get("seq_len", cache["compressed_kv"].size(1)))
        q, compressed_new, k_rope_new, gate_score = self._compute_q_kv_rope(x)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        if self.use_nope:
            q_rope = q_rope.squeeze(1)          # [B, H, rope_dim]
            k_rope_new = k_rope_new.squeeze(2)  # [B, 1, rope_dim]
        else:
            cos, sin = self._rope_cos_sin(x, start_pos=past_len, T=1)
            q_rope = apply_rope_triton(q_rope, cos, sin).squeeze(1)          # [B, H, rope_dim]
            k_rope_new = apply_rope_triton(k_rope_new, cos, sin).squeeze(2)  # [B, 1, rope_dim]
        q_nope = q_nope.squeeze(1)                                      # [B, H, nope_dim]

        if cache is None:
            # Compatibility path for direct attention-level tests. GPT.prefill_kv_cache()
            # always provides a preallocated cache.
            compressed_cache = compressed_new.contiguous()
            k_rope_cache = k_rope_new.contiguous()
            new_cache = {
                "kind": "native_mla",
                "compressed_kv": compressed_cache,
                "k_rope": k_rope_cache,
                "seq_len": int(1),
                "max_seq_len": int(1),
                "preallocated": False,
            }
        elif cache.get("preallocated", False):
            max_seq_len = int(cache.get("max_seq_len", cache["compressed_kv"].size(1)))
            if past_len >= max_seq_len:
                raise RuntimeError(f"MLA cache capacity exceeded: seq_len={past_len}, max_seq_len={max_seq_len}")
            cache["compressed_kv"][:, past_len:past_len + 1].copy_(compressed_new.to(dtype=cache["compressed_kv"].dtype))
            cache["k_rope"][:, past_len:past_len + 1].copy_(k_rope_new.to(dtype=cache["k_rope"].dtype))
            cache["seq_len"] = int(past_len + 1)
            compressed_cache = cache["compressed_kv"][:, :past_len + 1]
            k_rope_cache = cache["k_rope"][:, :past_len + 1]
            new_cache = cache
        else:
            # Legacy cache compatibility. Kept for attention-level unit tests only.
            compressed_cache = torch.cat([cache["compressed_kv"], compressed_new], dim=1).contiguous()
            k_rope_cache = torch.cat([cache["k_rope"], k_rope_new], dim=1).contiguous()
            new_cache = {
                "kind": "native_mla",
                "compressed_kv": compressed_cache,
                "k_rope": k_rope_cache,
                "seq_len": int(past_len + 1),
                "max_seq_len": int(past_len + 1),
                "preallocated": False,
            }

        kv_b_weight = self.kv_b_proj.weight.view(
            self.n_head,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_rank,
        )
        if kv_b_weight.dtype != q_nope.dtype:
            kv_b_weight = kv_b_weight.to(dtype=q_nope.dtype)
        w_k_nope = kv_b_weight[:, :self.qk_nope_head_dim, :]  # [H, nope_dim, kv_rank]
        w_v = kv_b_weight[:, self.qk_nope_head_dim:, :]       # [H, v_dim, kv_rank]

        if compressed_cache.dtype != q_nope.dtype:
            compressed_attn = compressed_cache.to(dtype=q_nope.dtype)
        else:
            compressed_attn = compressed_cache
        if k_rope_cache.dtype != q_rope.dtype:
            k_rope_attn = k_rope_cache.to(dtype=q_rope.dtype)
        else:
            k_rope_attn = k_rope_cache

        # Absorbed noPE score:
        # q_nope · (W_k_up c_i) == (q_nope W_k_up) · c_i
        q_nope_abs = torch.matmul(
            q_nope.unsqueeze(-2),
            w_k_nope.unsqueeze(0),
        ).squeeze(-2)
        score_nope = torch.bmm(q_nope_abs, compressed_attn.transpose(1, 2))
        score_rope = torch.bmm(q_rope, k_rope_attn.transpose(1, 2))
        scores = (score_nope + score_rope) * (self.q_head_dim ** -0.5)
        att = F.softmax(scores.float(), dim=-1).to(dtype=q_nope.dtype)

        # Latent value aggregation, then reconstruct per-head values.
        latent_ctx = torch.bmm(att, compressed_attn)
        value_ctx = torch.matmul(
            latent_ctx.unsqueeze(-2),
            w_v.transpose(1, 2).unsqueeze(0),
        ).squeeze(-2)
        if gate_score is not None:
            value_ctx = self._apply_sdpa_output_gate(value_ctx.unsqueeze(1), gate_score).squeeze(1)
        y = self.o_proj(value_ctx.contiguous().view(B, 1, self.v_size))
        return y, new_cache


def is_kimi_kda_layer(config, layer_idx):
    """Layerwise Kimi Linear schedule: 3 KDA layers followed by 1 MLA layer.

    Layer numbers are interpreted as 1-indexed to match the released Kimi config:
    KDA at 1,2,3 then full attention at 4, repeating. If n_layer is not divisible
    by 4, the final layer is kept as MLA to preserve a final global-attention mixer.
    """
    if not bool(getattr(config, "kimi_linear_enabled", False)):
        return False
    ratio = max(1, int(getattr(config, "kda_to_mla_ratio", 3)))
    layer_no = int(layer_idx) + 1
    if layer_no == int(getattr(config, "n_layer", layer_no)):
        return False
    return (layer_no % (ratio + 1)) != 0


class CausalDepthwiseShortConv1d(nn.Module):
    """Depthwise causal short convolution used before KDA q/k/v activations."""
    def __init__(self, hidden_size, kernel_size=4, backend="fla", use_fused=True):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.backend = str(backend).lower()
        self.use_fused = bool(use_fused)
        if self.backend in ("causal_conv1d", "causal-conv1d"):
            self.backend = "dao"
        if self.backend in ("pytorch", "eager"):
            self.backend = "torch"
        if self.backend not in ("fla", "dao", "torch", "auto"):
            raise RuntimeError("KDA_CONV_BACKEND must be one of: fla, dao, torch, auto")
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.kernel_size,
            groups=self.hidden_size,
            bias=True,
        )

    def _can_use_fla(self, x, activation):
        return (
            self.backend in ("fla", "auto")
            and USE_FLA_CONV
            and x.is_cuda
            and activation in (None, "silu", "swish")
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def _can_use_dao(self, x, activation):
        return (
            self.backend in ("dao", "auto")
            and self.use_fused
            and USE_CAUSAL_CONV1D
            and x.is_cuda
            and self.kernel_size in (2, 3, 4)
            and activation in (None, "silu", "swish")
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def _conv_weight_bias(self, dtype):
        weight = self.conv.weight.squeeze(1)
        bias = self.conv.bias
        if weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
        if bias is not None and bias.dtype != dtype:
            bias = bias.to(dtype=dtype)
        return weight, bias

    @torch._dynamo.disable
    def _fla_forward(self, x, activation):
        weight, bias = self._conv_weight_bias(x.dtype)
        y, _ = fla_causal_conv1d(
            x=x,
            weight=weight,
            bias=bias,
            activation=activation,
            backend="triton",
        )
        return y

    @torch._dynamo.disable
    def _fla_forward_with_state(self, x, cache, activation, output_final_state):
        weight, bias = self._conv_weight_bias(x.dtype)
        y, final_state = fla_causal_conv1d(
            x=x,
            weight=weight,
            bias=bias,
            initial_state=cache,
            output_final_state=output_final_state,
            activation=activation,
            backend="triton",
        )
        return y, final_state

    @torch._dynamo.disable
    def _fused_forward(self, x_c, activation):
        weight, bias = self._conv_weight_bias(x_c.dtype)
        return causal_conv1d_fn(x_c, weight, bias, activation=activation)

    @torch._dynamo.disable
    def _fused_forward_with_state(self, x_c, prefix, activation):
        weight, bias = self._conv_weight_bias(x_c.dtype)
        return causal_conv1d_fn(
            x_c,
            weight,
            bias,
            initial_states=prefix,
            return_final_states=True,
            activation=activation,
        )

    def _fla_cache(self, cache, x):
        if cache is None:
            return None
        cache = cache.to(dtype=x.dtype, device=x.device)
        if cache.size(-1) == self.kernel_size:
            return cache
        if cache.size(-1) == self.kernel_size - 1:
            return F.pad(cache, (1, 0))
        raise RuntimeError(
            f"KDA short-conv cache length {cache.size(-1)} is incompatible with kernel_size={self.kernel_size}"
        )

    def _prefix_cache(self, cache, x_c):
        try:
            return normalize_dao_conv_initial_state(
                cache,
                x_c,
                state_width=self.kernel_size - 1,
            )
        except ValueError as exc:
            raise RuntimeError(
                f"KDA short-conv cache is incompatible with kernel_size={self.kernel_size}: {exc}"
            ) from exc

    def forward(self, x, activation=None):
        # x: [B, T, C]. FLA keeps causal padding + conv + activation fused.
        if self._can_use_fla(x, activation):
            return self._fla_forward(x, activation)
        x_c = x.transpose(1, 2)
        if self._can_use_dao(x_c, activation):
            return self._fused_forward(x_c, activation).transpose(1, 2)
        x_pad = F.pad(x_c, (self.kernel_size - 1, 0))
        y = self.conv(x_pad).transpose(1, 2)
        return F.silu(y) if activation in ("silu", "swish") else y

    def forward_with_state(self, x, cache=None, output_final_state=False, activation=None):
        if self._can_use_fla(x, activation):
            y, final_state = self._fla_forward_with_state(
                x,
                self._fla_cache(cache, x),
                activation,
                output_final_state,
            )
            return y, final_state.detach() if output_final_state and final_state is not None else None

        x_c = x.transpose(1, 2)
        prefix = self._prefix_cache(cache, x_c)
        if self._can_use_dao(x_c, activation):
            y, final_state = self._fused_forward_with_state(x_c, prefix, activation)
            new_cache = final_state.detach() if output_final_state else None
            return y.transpose(1, 2), new_cache
        x_full = torch.cat([prefix, x_c], dim=-1)
        y = self.conv(x_full).transpose(1, 2)
        y = F.silu(y) if activation in ("silu", "swish") else y
        # clone, not a view: a detached slice still pins the whole
        # [B, C, T + W - 1] conv input storage in the cache.
        new_cache = (
            x_full[:, :, -(self.kernel_size - 1):].detach().clone()
            if output_final_state else None
        )
        return y, new_cache


# Replaced by the package copies (AST-equivalence verified against
# train.kda.native, the KDA numerical gold standard).
from train.kda.native import kda_log_gate, kda_recurrent_reference  # noqa: E402



KDA_NORM_GATE_BWD_SPLIT_REDUCTION = os.environ.get("KDA_NORM_GATE_BWD_SPLIT_REDUCTION", "0") == "1"
KDA_NORM_GATE_BWD_HIERARCHICAL = os.environ.get("KDA_NORM_GATE_BWD_HIERARCHICAL", "0") == "1"
MAX_FUSED_NORM_GATE_COLS = 1024


@triton.jit
def _headwise_rmsnorm_gate_fwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    variance = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(variance + eps)
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    out = x * rstd * weight * gate_sigmoid

    tl.store(out_ptr + row_start + offsets, out, mask=mask)
    tl.store(rstd_ptr + row_idx, rstd)


@triton.jit
def _headwise_rmsnorm_gate_bwd_kernel(
    grad_out_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_gate_ptr,
    grad_weight_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    grad_out = tl.load(grad_out_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    norm_scale = weight * gate_sigmoid
    grad_norm = grad_out * norm_scale
    dot = tl.sum(grad_norm * x, axis=0)
    rstd3 = rstd * rstd * rstd

    grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
    grad_gate = grad_out * x * rstd * weight * gate_sigmoid * (1.0 - gate_sigmoid)
    grad_weight = grad_out * x * rstd * gate_sigmoid

    tl.store(grad_x_ptr + row_start + offsets, grad_x, mask=mask)
    tl.store(grad_gate_ptr + row_start + offsets, grad_gate, mask=mask)
    tl.atomic_add(grad_weight_ptr + offsets, grad_weight, mask=mask)


@triton.jit
def _headwise_rmsnorm_gate_bwd_noweight_kernel(
    grad_out_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_gate_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    grad_out = tl.load(grad_out_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    norm_scale = weight * gate_sigmoid
    grad_norm = grad_out * norm_scale
    dot = tl.sum(grad_norm * x, axis=0)
    rstd3 = rstd * rstd * rstd

    grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
    grad_gate = grad_out * x * rstd * weight * gate_sigmoid * (1.0 - gate_sigmoid)

    tl.store(grad_x_ptr + row_start + offsets, grad_x, mask=mask)
    tl.store(grad_gate_ptr + row_start + offsets, grad_gate, mask=mask)


@triton.jit
def _headwise_rmsnorm_gate_grad_weight_reduce_kernel(
    grad_out_ptr,
    x_ptr,
    gate_ptr,
    rstd_ptr,
    grad_weight_ptr,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = pid_c * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask_r = rows < n_rows
    mask_c = cols < n_cols
    offsets = rows[:, None] * n_cols + cols[None, :]
    mask = mask_r[:, None] & mask_c[None, :]

    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=mask_r, other=0.0).to(tl.float32)[:, None]
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    partial = tl.sum(grad_out * x * rstd * gate_sigmoid, axis=0)
    tl.atomic_add(grad_weight_ptr + cols, partial, mask=mask_c)


@triton.jit
def _headwise_rmsnorm_gate_bwd_hierarchical_kernel(
    grad_out_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_gate_ptr,
    partial_weight_ptr,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Compute dx/dgate and one weight-gradient partial per row tile."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    mask_r = rows < n_rows
    mask_c = cols < n_cols
    offsets = rows[:, None] * n_cols + cols[None, :]
    mask = mask_r[:, None] & mask_c[None, :]

    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    rstd = tl.load(rstd_ptr + rows, mask=mask_r, other=0.0).to(tl.float32)[:, None]

    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    grad_norm = grad_out * weight * gate_sigmoid
    dot = tl.sum(grad_norm * x, axis=1)[:, None]
    rstd3 = rstd * rstd * rstd
    grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
    grad_gate = grad_out * x * rstd * weight * gate_sigmoid * (1.0 - gate_sigmoid)
    partial_weight = tl.sum(grad_out * x * rstd * gate_sigmoid, axis=0)

    tl.store(grad_x_ptr + offsets, grad_x, mask=mask)
    tl.store(grad_gate_ptr + offsets, grad_gate, mask=mask)
    tl.store(partial_weight_ptr + pid * n_cols + cols, partial_weight, mask=mask_c)


@triton.jit
def _headwise_rmsnorm_gate_partial_weight_reduce_kernel(
    partial_weight_ptr,
    grad_weight_ptr,
    n_partials,
    n_cols: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = pid_c * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask_r = rows < n_partials
    mask_c = cols < n_cols
    offsets = rows[:, None] * n_cols + cols[None, :]
    values = tl.load(
        partial_weight_ptr + offsets,
        mask=mask_r[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    partial = tl.sum(values, axis=0)
    tl.atomic_add(grad_weight_ptr + cols, partial, mask=mask_c)


class FusedHeadwiseRMSNormGatedFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, block_size):
        x = x.contiguous()
        gate = gate.contiguous()
        weight = weight.contiguous()
        out = torch.empty_like(x)
        n_cols = x.size(-1)
        n_rows = x.numel() // n_cols
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _headwise_rmsnorm_gate_fwd_kernel[(n_rows,)](
            x,
            gate,
            weight,
            out,
            rstd,
            n_cols,
            float(eps),
            BLOCK_SIZE=block_size,
        )
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.n_cols = int(n_cols)
        ctx.block_size = int(block_size)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, gate, weight, rstd = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_x = torch.empty_like(x)
        grad_gate = torch.empty_like(gate)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)
        n_rows = x.numel() // ctx.n_cols
        if KDA_NORM_GATE_BWD_SPLIT_REDUCTION:
            if KDA_NORM_GATE_BWD_HIERARCHICAL:
                block_rows = 16
                n_partials = triton.cdiv(n_rows, block_rows)
                partial_weight = torch.empty(
                    (n_partials, ctx.n_cols),
                    device=x.device,
                    dtype=torch.float32,
                )
                _headwise_rmsnorm_gate_bwd_hierarchical_kernel[(n_partials,)](
                    grad_out,
                    x,
                    gate,
                    weight,
                    rstd,
                    grad_x,
                    grad_gate,
                    partial_weight,
                    n_rows,
                    ctx.n_cols,
                    BLOCK_ROWS=block_rows,
                    BLOCK_COLS=ctx.block_size,
                    num_warps=8,
                )
                reduce_rows = 256
                reduce_cols = 32
                reduce_grid = (
                    triton.cdiv(n_partials, reduce_rows),
                    triton.cdiv(ctx.n_cols, reduce_cols),
                )
                _headwise_rmsnorm_gate_partial_weight_reduce_kernel[reduce_grid](
                    partial_weight,
                    grad_weight,
                    n_partials,
                    ctx.n_cols,
                    BLOCK_ROWS=reduce_rows,
                    BLOCK_COLS=reduce_cols,
                    num_warps=8,
                )
            else:
                _headwise_rmsnorm_gate_bwd_noweight_kernel[(n_rows,)](
                    grad_out,
                    x,
                    gate,
                    weight,
                    rstd,
                    grad_x,
                    grad_gate,
                    ctx.n_cols,
                    BLOCK_SIZE=ctx.block_size,
                )
                block_rows = 32
                block_cols = 16
                grid = (triton.cdiv(n_rows, block_rows), triton.cdiv(ctx.n_cols, block_cols))
                _headwise_rmsnorm_gate_grad_weight_reduce_kernel[grid](
                    grad_out,
                    x,
                    gate,
                    rstd,
                    grad_weight,
                    n_rows,
                    ctx.n_cols,
                    BLOCK_ROWS=block_rows,
                    BLOCK_COLS=block_cols,
                    num_warps=4,
                )
        else:
            _headwise_rmsnorm_gate_bwd_kernel[(n_rows,)](
                grad_out,
                x,
                gate,
                weight,
                rstd,
                grad_x,
                grad_gate,
                grad_weight,
                ctx.n_cols,
                BLOCK_SIZE=ctx.block_size,
            )
        return grad_x, grad_gate, grad_weight.to(dtype=weight.dtype), None, None


@torch._dynamo.disable
def fused_headwise_rmsnorm_gated(x, gate, weight, eps):
    n_cols = int(x.size(-1))
    block_size = _next_power_of_2(n_cols)
    return FusedHeadwiseRMSNormGatedFunc.apply(x, gate, weight, float(eps), block_size)


class HeadwiseRMSNormGated(nn.Module):
    """RMSNorm over each KDA head, followed by sigmoid gate multiplication."""
    def __init__(self, head_dim, eps=1e-5, fuse_norm_gate=True):
        super().__init__()
        self.head_dim = int(head_dim)
        self.weight = nn.Parameter(torch.ones(int(head_dim)))
        self.eps = float(eps)
        self.fuse_norm_gate = bool(fuse_norm_gate)

    def _can_use_fused(self, x, gate):
        return (
            self.fuse_norm_gate
            and x.is_cuda
            and gate.is_cuda
            and self.weight.is_cuda
            and x.shape == gate.shape
            and x.size(-1) == self.head_dim
            and 0 < self.head_dim <= MAX_FUSED_NORM_GATE_COLS
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and gate.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def forward(self, x, gate):
        if self._can_use_fused(x, gate):
            return fused_headwise_rmsnorm_gated(x, gate, self.weight, self.eps)
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)
        return y * torch.sigmoid(gate).to(dtype=x.dtype)


class KimiDeltaAttention(nn.Module):
    """Kimi Delta Attention token mixer."""
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attention_kind = "kda"
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(config.n_embd)
        self.num_heads = int(config.n_head)
        self.head_dim = int(getattr(config, "kda_head_dim", 128))
        self.short_conv_kernel_size = int(getattr(config, "kda_short_conv_kernel_size", 4))
        self.chunk_size = int(getattr(config, "kda_chunk_size", 64))
        self.use_fla = bool(getattr(config, "kda_use_fla", True)) and USE_FLA_KDA
        self.fuse_gate_beta = (
            self.use_fla
            and bool(getattr(config, "kda_fuse_gate_beta", True))
            and FLA_KDA_SUPPORTS_GATE_BETA_FUSION
        )
        self.safe_gate = self.use_fla and bool(getattr(config, "kda_safe_gate", False))
        self.lower_bound = (
            float(getattr(config, "kda_gate_lower_bound", -5.0)) if self.safe_gate else None
        )
        is_uncheckpointed_mtp = (
            int(layer_idx) >= int(getattr(config, "n_layer", 0))
            and not bool(getattr(config, "mtp_checkpoint_block", False))
        )
        self.disable_internal_recompute = (
            self.use_fla
            and FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE
            and (
                bool(getattr(config, "kda_disable_internal_recompute", False))
                or is_uncheckpointed_mtp
            )
        )
        self.fused_conv_l2norm_d128 = bool(
            getattr(config, "kda_fused_conv_l2norm_d128", False)
        )
        if self.head_dim <= 0:
            raise RuntimeError("KDA_HEAD_DIM must be positive")
        if self.use_fla and self.head_dim > 256:
            raise RuntimeError("fla-core chunk_kda currently requires KDA_HEAD_DIM <= 256")
        if self.chunk_size not in (32, 64):
            raise RuntimeError("KDA_CHUNK_SIZE must be 32 or 64 for fla-core compatibility")

        projection_size = self.num_heads * self.head_dim
        self.qkv_proj = nn.Linear(self.hidden_size, projection_size * 3, bias=False)
        self.qkv_conv1d = CausalDepthwiseShortConv1d(
            projection_size * 3,
            self.short_conv_kernel_size,
            backend=getattr(config, "kda_conv_backend", "fla"),
            use_fused=bool(getattr(config, "kda_use_causal_conv1d", True)),
        )

        self.A_log = nn.Parameter(torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16)))
        self.fgb_proj = nn.Linear(self.hidden_size, self.head_dim * 2 + self.num_heads, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(projection_size, dtype=torch.float32))
        self.g_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.o_norm = HeadwiseRMSNormGated(
            self.head_dim,
            fuse_norm_gate=bool(getattr(config, "kda_fuse_norm_gate", True)),
        )
        self.o_proj = nn.Linear(projection_size, self.hidden_size, bias=False)

    def _shape_heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.head_dim)

    def _project_qkv_g_beta(self, x, conv_cache=None, output_final_state=False):
        qkv_projected = self.qkv_proj(x)
        qk_pre_normalized = False
        qk_precomputed_norm_stats = None
        if conv_cache is None and self.fused_conv_l2norm_d128:
            weight, bias = self.qkv_conv1d._conv_weight_bias(qkv_projected.dtype)
            if bias is None:
                raise RuntimeError("fused KDA conv+L2Norm requires the short-conv bias")
            q, k, v, q_rstd, k_rstd = fused_causal_conv_qkv_l2norm_d128(
                qkv_projected,
                weight,
                bias,
            )
            qk_pre_normalized = True
            qk_precomputed_norm_stats = (q_rstd, k_rstd)
            new_conv_cache = None
        elif conv_cache is None:
            qkv = self.qkv_conv1d(qkv_projected, activation="silu")
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q = self._shape_heads(q)
            k = self._shape_heads(k)
            v = self._shape_heads(v)
            new_conv_cache = None
        elif self.fused_conv_l2norm_d128 and _KDA_LOGICAL_FUSED_CONV:
            if any(key in conv_cache for key in ("q", "k", "v")):
                raise RuntimeError("Old split q/k/v KDA conv cache is incompatible with fused qkv_conv1d")
            weight, bias = self.qkv_conv1d._conv_weight_bias(qkv_projected.dtype)
            if bias is None:
                raise RuntimeError("fused KDA conv+L2Norm requires the short-conv bias")
            width = self.qkv_conv1d.kernel_size
            prefix = _logical_fused_conv_prefix(conv_cache.get("qkv"), qkv_projected, width)
            q, k, v, q_rstd, k_rstd = fused_causal_conv_qkv_l2norm_d128(
                qkv_projected,
                weight,
                bias,
                prefix,
            )
            qk_pre_normalized = True
            qk_precomputed_norm_stats = (q_rstd, k_rstd)
            new_conv_cache = None
            if output_final_state:
                # Dao-compatible carry [B, C, W-1] (channel stride 1): the last
                # W-1 conv inputs, cloned so the chunk activation is not retained.
                tail = qkv_projected[:, -(width - 1):, :].detach().clone()
                new_conv_cache = {"qkv": tail.transpose(1, 2)}
        else:
            if any(key in conv_cache for key in ("q", "k", "v")):
                raise RuntimeError("Old split q/k/v KDA conv cache is incompatible with fused qkv_conv1d")
            qkv, qkv_cache = self.qkv_conv1d.forward_with_state(
                qkv_projected,
                conv_cache.get("qkv"),
                output_final_state=True,
                activation="silu",
            )
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q = self._shape_heads(q)
            k = self._shape_heads(k)
            v = self._shape_heads(v)
            new_conv_cache = {"qkv": qkv_cache} if output_final_state else None
        f_latent, beta_logits, g_latent = self.fgb_proj(x).split(
            [self.head_dim, self.num_heads, self.head_dim],
            dim=-1,
        )
        raw_g = self._shape_heads(self.f_b_proj(f_latent))
        gate = self._shape_heads(self.g_b_proj(g_latent))
        return (
            q,
            k,
            v,
            raw_g,
            beta_logits,
            gate,
            new_conv_cache,
            qk_pre_normalized,
            qk_precomputed_norm_stats,
        )

    def _activate_gate_beta(self, raw_g, beta_logits, dtype):
        g = kda_log_gate(raw_g, self.A_log, self.dt_bias, lower_bound=self.lower_bound)
        beta = torch.sigmoid(beta_logits.float()).to(dtype=dtype)
        return g, beta

    @torch._dynamo.disable
    def _kda_core(
        self,
        q,
        k,
        v,
        raw_g,
        beta_logits,
        initial_state=None,
        output_final_state=False,
        qk_pre_normalized=False,
        qk_precomputed_norm_stats=None,
    ):
        extra_fla_kwargs = {}
        if self.disable_internal_recompute:
            extra_fla_kwargs["disable_recompute"] = True
        if qk_pre_normalized:
            if qk_precomputed_norm_stats is None:
                raise RuntimeError("pre-normalized KDA q/k require explicit reciprocal-norm metadata")
            extra_fla_kwargs["q_rstd_precomputed"] = qk_precomputed_norm_stats[0]
            extra_fla_kwargs["k_rstd_precomputed"] = qk_precomputed_norm_stats[1]
        if self.fuse_gate_beta and q.is_cuda:
            return fla_chunk_kda(
                q=q,
                k=k,
                v=v,
                g=raw_g,
                beta=beta_logits,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=not qk_pre_normalized,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=self.safe_gate,
                lower_bound=self.lower_bound,
                chunk_size=self.chunk_size,
                **extra_fla_kwargs,
            )

        g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
        if self.use_fla and q.is_cuda:
            return fla_chunk_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=not qk_pre_normalized,
                safe_gate=self.safe_gate,
                lower_bound=self.lower_bound,
                chunk_size=self.chunk_size,
                **extra_fla_kwargs,
            )
        return kda_recurrent_reference(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            scale=self.head_dim ** -0.5,
        )

    @torch._dynamo.disable
    def _kda_core_logical(
        self,
        q,
        k,
        v,
        raw_g,
        beta_logits,
        *,
        initial_state,
        qk_pre_normalized=False,
        qk_precomputed_norm_stats=None,
    ):
        """Stateful KDA path using the original FLA operator.

        The R20/R29 scoped memo router is intentionally bypassed because its
        fixed 16K checkpoint contract forbids ``initial_state`` and
        ``output_final_state``.  Logical streaming instead uses FLA's native
        stateful contract and detaches the returned state between chunks.
        """
        extra_fla_kwargs = {}
        if self.disable_internal_recompute:
            extra_fla_kwargs["disable_recompute"] = True
        if qk_pre_normalized:
            if qk_precomputed_norm_stats is None:
                raise RuntimeError("pre-normalized logical KDA q/k require reciprocal-norm metadata")
            extra_fla_kwargs["q_rstd_precomputed"] = qk_precomputed_norm_stats[0]
            extra_fla_kwargs["k_rstd_precomputed"] = qk_precomputed_norm_stats[1]

        logical_fla = _ORIGINAL_CHUNK_KDA if _ORIGINAL_CHUNK_KDA is not None else fla_chunk_kda
        if self.fuse_gate_beta and q.is_cuda:
            if (
                _LOGICAL_KDA_MEMO_SCOPE.get() is not None
                and not self.disable_internal_recompute
                and self.chunk_size == 64
                and _logical_kda_a_memo_supported(q)
            ):
                return _LogicalAMemoChunkKDAFunction.apply(
                    q, k, v, raw_g, beta_logits, self.A_log, self.dt_bias,
                    self.head_dim ** -0.5, initial_state, not qk_pre_normalized,
                    extra_fla_kwargs.get("q_rstd_precomputed"),
                    extra_fla_kwargs.get("k_rstd_precomputed"),
                )
            return logical_fla(
                q=q, k=k, v=v, g=raw_g, beta=beta_logits,
                A_log=self.A_log, dt_bias=self.dt_bias,
                initial_state=initial_state, output_final_state=True,
                use_qk_l2norm_in_kernel=not qk_pre_normalized,
                use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                safe_gate=self.safe_gate, lower_bound=self.lower_bound,
                chunk_size=self.chunk_size, **extra_fla_kwargs,
            )

        g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
        if self.use_fla and q.is_cuda:
            return logical_fla(
                q=q, k=k, v=v, g=g, beta=beta,
                initial_state=initial_state, output_final_state=True,
                use_qk_l2norm_in_kernel=not qk_pre_normalized,
                safe_gate=self.safe_gate, lower_bound=self.lower_bound,
                chunk_size=self.chunk_size, **extra_fla_kwargs,
            )
        return kda_recurrent_reference(
            q=q, k=k, v=v, g=g, beta=beta,
            initial_state=initial_state, output_final_state=True,
            scale=self.head_dim ** -0.5,
        )

    def forward(self, x):
        q, k, v, raw_g, beta_logits, gate, _, qk_pre_normalized, qk_norm_stats = self._project_qkv_g_beta(x)
        o, _ = self._kda_core(
            q,
            k,
            v,
            raw_g,
            beta_logits,
            output_final_state=False,
            qk_pre_normalized=qk_pre_normalized,
            qk_precomputed_norm_stats=qk_norm_stats,
        )
        o = self.o_norm(o, gate)
        return self.o_proj(o.contiguous().view(x.size(0), x.size(1), self.num_heads * self.head_dim))

    def forward_logical_chunk(self, x, memory=None):
        """Carry exact KDA recurrence + short-conv state across chunks.

        Historical state is detached between chunks, keeping the autograd graph
        bounded to one physical chunk while preserving the forward recurrence.
        """
        conv_cache = {} if memory is None else memory.get("conv", {})
        recurrent_state = None if memory is None else memory.get("recurrent_state")
        if recurrent_state is not None:
            recurrent_state = recurrent_state.detach()
        q, k, v, raw_g, beta_logits, gate, new_conv_cache, qk_pre_normalized, qk_norm_stats = self._project_qkv_g_beta(
            x, conv_cache=conv_cache, output_final_state=True
        )
        o, recurrent_state = self._kda_core_logical(
            q,
            k,
            v,
            raw_g,
            beta_logits,
            initial_state=recurrent_state,
            qk_pre_normalized=qk_pre_normalized,
            qk_precomputed_norm_stats=qk_norm_stats,
        )
        o = self.o_norm(o, gate)
        y = self.o_proj(o.contiguous().view(x.size(0), x.size(1), self.num_heads * self.head_dim))
        if recurrent_state is None:
            raise RuntimeError("logical KDA path did not return a recurrent_state")
        new_memory = {
            "conv": detach_state_tree(new_conv_cache),
            "recurrent_state": recurrent_state.detach(),
        }
        return y, new_memory

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        q, k, v, raw_g, beta_logits, gate, conv_cache, qk_pre_normalized, qk_norm_stats = self._project_qkv_g_beta(
            x, conv_cache={}, output_final_state=True
        )
        o, recurrent_state = self._kda_core(
            q,
            k,
            v,
            raw_g,
            beta_logits,
            output_final_state=True,
            qk_pre_normalized=qk_pre_normalized,
            qk_precomputed_norm_stats=qk_norm_stats,
        )
        o = self.o_norm(o, gate)
        y = self.o_proj(o.contiguous().view(x.size(0), x.size(1), self.num_heads * self.head_dim))
        if cache_dtype is not None:
            recurrent_state = recurrent_state.to(dtype=_resolve_inference_dtype(cache_dtype))
        cache = {
            "kind": "kda",
            "conv": conv_cache,
            "recurrent_state": recurrent_state,
            "seq_len": int(x.size(1)),
            "max_seq_len": int(max_cache_len if max_cache_len is not None else x.size(1)),
            "preallocated": False,
        }
        return y, cache

    def decode_step(self, x, cache=None):
        if x.size(1) != 1:
            raise RuntimeError(f"KDA decode_step expects T=1, got {x.size(1)}")
        if cache is None:
            conv_cache = {}
            recurrent_state = None
            seq_len = 0
        else:
            conv_cache = cache.get("conv", {})
            recurrent_state = cache.get("recurrent_state")
            seq_len = int(cache.get("seq_len", 0))
        q, k, v, raw_g, beta_logits, gate, new_conv_cache, _ = self._project_qkv_g_beta(
            x,
            conv_cache=conv_cache,
            output_final_state=True,
        )
        g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
        o, recurrent_state = kda_recurrent_reference(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            output_final_state=True,
            scale=self.head_dim ** -0.5,
        )
        o = self.o_norm(o, gate)
        y = self.o_proj(o.contiguous().view(x.size(0), 1, self.num_heads * self.head_dim))
        new_cache = {
            "kind": "kda",
            "conv": new_conv_cache,
            "recurrent_state": recurrent_state,
            "seq_len": seq_len + 1,
            "max_seq_len": int(cache.get("max_seq_len", seq_len + 1)) if cache is not None else seq_len + 1,
            "preallocated": False,
        }
        return y, new_cache



def is_deepseek_moe_layer(config, layer_idx):
    """MoE is hard-disabled in the no-MoE recipe."""
    return False

def is_latent_moe_layer(config, layer_idx):
    """LatentMoE is hard-disabled in the no-MoE recipe."""
    return False


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_kda_layer = is_kimi_kda_layer(config, layer_idx)
        self.ln_1 = RMSNorm(config.n_embd, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True)))
        self.attn = KimiDeltaAttention(config, layer_idx) if self.is_kda_layer else NativeMLASelfAttention(config, layer_idx=layer_idx)
        self.is_deepseek_moe_layer = False
        self.is_latent_moe_layer = False
        self.is_mtp_block = self.layer_idx >= int(getattr(config, "n_layer", 0))
        self.mlp_fuses_norm = (
            bool(getattr(config, "fused_mlp_enabled", True))
            and ((not self.is_mtp_block) or bool(getattr(config, "fp8_include_mtp", False)))
        )
        if self.mlp_fuses_norm:
            backend = str(getattr(config, "fused_mlp_backend", "te")).lower()
            if backend != "te":
                raise RuntimeError("FUSED_MLP_BACKEND currently supports only 'te'")
            if not USE_TE or FusedRMSNormSiLUMLP is None:
                raise RuntimeError(
                    f"FUSED_MLP=1 requires Transformer Engine LayerNormMLP: {TE_IMPORT_ERROR}"
                )
            self.ln_2 = nn.Identity()
            self.mlp = build_sm120_trunk_fp4_mlp(
                config=config,
                layer_idx=self.layer_idx,
                fallback_cls=FusedRMSNormSiLUMLP,
            )
        else:
            self.ln_2 = RMSNorm(config.n_embd, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True)))
            self.mlp = nn.Sequential(
                nn.Linear(config.n_embd, 4 * config.n_embd, bias=False),
                nn.SiLU(),
                nn.Linear(4 * config.n_embd, config.n_embd, bias=False),
            )

    def _profile_prefix(self):
        kind = "KDA" if self.is_kda_layer else "MLA"
        if self.is_mtp_block:
            kind = "MTP_" + kind
        return f"L{self.layer_idx:02d}/{kind}"

    def _attn_residual(self, x):
        with nvtx_range(self._profile_prefix() + "/ATTN"):
            return x + self.attn(self.ln_1(x))

    def _mlp_residual(self, x):
        with nvtx_range(self._profile_prefix() + "/MLP"):
            if self.mlp_fuses_norm:
                return x + self.mlp(x)
            return x + self.mlp(self.ln_2(x))

    def forward(self, x, checkpoint_attention=False, checkpoint_mlp=False):
        if checkpoint_attention and self.training:
            if self.is_kda_layer and not self.is_mtp_block:
                x = r20_exact_attention_checkpoint(
                    self._attn_residual, x, layer_idx=self.layer_idx
                )
            else:
                x = activation_checkpoint(self._attn_residual, x)
        else:
            x = self._attn_residual(x)

        if checkpoint_mlp and self.training:
            if self.is_kda_layer or self.is_mtp_block:
                raise RuntimeError('R20 MLP checkpoint scope escaped trunk MLA')
            x = r20_mla_mlp_checkpoint(
                activation_checkpoint, self._mlp_residual, x,
                layer_idx=self.layer_idx,
            )
        else:
            x = self._mlp_residual(x)
        return x

    def forward_logical_chunk(self, x, memory=None, max_history_tokens=0):
        with nvtx_range(self._profile_prefix() + "/ATTN_LOGICAL"):
            if self.is_kda_layer and self.training:
                # Preserve the production attention-checkpoint memory envelope.
                # Stateful tensors are detached outputs; only attn_out participates
                # in the current chunk's autograd graph.
                def _logical_kda_checkpoint(inp):
                    attn_out, checkpoint_memory = self.attn.forward_logical_chunk(
                        self.ln_1(inp), memory=memory
                    )
                    conv_qkv = checkpoint_memory.get("conv", {}).get("qkv")
                    if conv_qkv is None:
                        raise RuntimeError("logical KDA checkpoint did not return qkv conv state")
                    return (
                        attn_out,
                        checkpoint_memory["recurrent_state"],
                        conv_qkv,
                    )

                attn_out, recurrent_state, conv_qkv = logical_kda_activation_checkpoint(
                    _logical_kda_checkpoint, x
                )
                new_memory = {
                    "conv": {"qkv": conv_qkv.detach()},
                    "recurrent_state": recurrent_state.detach(),
                }
            elif self.is_kda_layer:
                attn_out, new_memory = self.attn.forward_logical_chunk(
                    self.ln_1(x), memory=memory
                )
            else:
                attn_out, new_memory = self.attn.forward_logical_chunk(
                    self.ln_1(x),
                    memory=memory,
                    max_history_tokens=max_history_tokens,
                )
        x = x + attn_out
        x = self._mlp_residual(x)
        return x, new_memory

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        attn_out, cache = self.attn.forward_prefill(
            self.ln_1(x),
            max_cache_len=max_cache_len,
            cache_dtype=cache_dtype,
        )
        x = x + attn_out
        x = self._mlp_residual(x)
        return x, cache

    def decode_step(self, x, cache=None):
        attn_out, cache = self.attn.decode_step(self.ln_1(x), cache=cache)
        x = x + attn_out
        x = self._mlp_residual(x)
        return x, cache


class MTPModule(nn.Module):
    """DeepSeek-style sequential MTP module.

    For depth d, the module combines the previous-depth representation h_i^{d-1}
    with the shared embedding of the teacher-forced token x_{i+d}, runs one
    causal Transformer block, and uses the shared lm_head outside this module to
    predict x_{i+d+1}. Embedding and output head are physically shared with the
    main model.
    """
    def __init__(self, config, depth_idx):
        super().__init__()
        self.depth_idx = int(depth_idx)
        self.h_norm = RMSNorm(config.n_embd, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True)))
        self.e_norm = RMSNorm(config.n_embd, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True)))
        self.h_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.e_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        # Use the same token mixer family as the trunk. layer_idx is offset so
        # MTP modules do not accidentally alias the final trunk-layer schedule.
        self.block = Block(config, layer_idx=int(config.n_layer) + int(depth_idx))

    def forward(self, prev_hidden, future_emb, checkpoint_block=False, pad_tail=0):
        x = self.h_proj(self.h_norm(prev_hidden)) + self.e_proj(self.e_norm(future_emb))
        if int(pad_tail) > 0:
            x = F.pad(x, (0, 0, 0, int(pad_tail)))
        if checkpoint_block and self.training:
            return activation_checkpoint(self.block, x)
        return self.block(x)


@torch._dynamo.disable
def safe_chunked_linear_cross_entropy(lm_head, hidden, targets, chunk_size=512, ignore_index=-1, reduction="mean"):
    """Fallback CE kept outside torch.compile.

    This still materializes [chunk, vocab] logits, but avoids compiling/autotuning the
    large-vocab CE path. Prefer Liger FLCE or Cut Cross Entropy when available.
    """
    C = hidden.size(-1)
    hidden_flat = hidden.reshape(-1, C)
    targets_flat = targets.reshape(-1)
    valid_count = (targets_flat != ignore_index).sum().clamp_min(1)

    total_loss = hidden_flat.new_zeros(())
    n_tokens = hidden_flat.size(0)
    chunk_size = max(1, int(chunk_size))

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        logits = lm_head(hidden_flat[start:end])
        total_loss = total_loss + F.cross_entropy(
            logits,
            targets_flat[start:end],
            ignore_index=ignore_index,
            reduction="sum",
        )

    if reduction == "sum":
        return total_loss
    if reduction == "mean":
        return total_loss / valid_count.to(total_loss.dtype)
    raise RuntimeError(f"Unsupported chunked CE reduction={reduction!r}; expected 'mean' or 'sum'")


def build_liger_flce_loss(ignore_index=-1):
    if not USE_LIGER_FLCE:
        return None
    # Liger versions differ slightly across releases. Try the most useful init first.
    for kwargs in (
        {"ignore_index": ignore_index, "reduction": "mean"},
        {"ignore_index": ignore_index},
        {},
    ):
        try:
            return LigerFusedLinearCrossEntropyLoss(**kwargs)
        except TypeError:
            continue
    return None


def _as_loss_scalar(loss_obj):
    """Return scalar loss from backends that may return loss or (loss, ...)."""
    if isinstance(loss_obj, (tuple, list)):
        return loss_obj[0]
    return loss_obj


_LOSS_BACKEND_STATE = {
    "validated": False,
    "active": None,
    "disabled_reason": None,
}


@torch._dynamo.disable
def _validate_linear_ce_backend_once(
    model,
    hidden_flat,
    targets_flat,
    requested_backend,
    liger_flce_loss=None,
    ignore_index=-1,
    sanity_max=50.0,
):
    """Validate fused/cut CE against a tiny reference CE before trusting it.

    This catches silent API/order mistakes before a long run.
    Note: run the tiny preflight outside the training process first.
    """
    if _LOSS_BACKEND_STATE["validated"]:
        return

    weight = model.lm_head.weight

    # With masked/FIM objectives, the beginning of a sequence may be entirely
    # ignore_index. Validate on actual supervised tokens, otherwise reference CE
    # can become NaN and poison the backend decision.
    valid_idx = torch.nonzero(targets_flat != ignore_index, as_tuple=False).flatten()
    if valid_idx.numel() == 0:
        raise RuntimeError("Loss backend validation found zero valid target tokens. Check the dataset loss mask.")
    valid_idx = valid_idx[:min(128, valid_idx.numel())]
    h = hidden_flat.index_select(0, valid_idx).detach()
    t = targets_flat.index_select(0, valid_idx).detach()

    # Cut CE backward requires embeddings to be fp16/bf16. Validate with the same dtype
    # that will be used in training, while computing the reference in fp32.
    h_ce = h if h.dtype in (torch.float16, torch.bfloat16) else h.to(torch.bfloat16)
    w_ce = weight if weight.dtype in (torch.float16, torch.bfloat16) else weight.to(torch.bfloat16)

    with torch.no_grad():
        ref_logits = F.linear(h.float(), weight.float())
        ref = F.cross_entropy(ref_logits, t, ignore_index=ignore_index, reduction="mean").float()
        # Backend agreement is not enough: if the reference CE itself is huge, the
        # model weights are unhealthy, usually because a bad tied-weight checkpoint
        # was loaded or embedding/lm_head init scale is wrong. Random init should be
        # near ln(vocab_size) ~= 11.76, and warm-start should usually be lower.
        if (not torch.isfinite(ref)) or ref.item() > sanity_max:
            raise RuntimeError(
                f"Reference CE sanity check failed: ref={ref.item():.4f} > {sanity_max}. "
                "Do not train/backward. Delete incompatible checkpoints or verify tied embedding init."
            )

        # Only validate the backend explicitly requested by config.
        # Never auto-try both Liger and Cut in the same CUDA process.
        requested = str(requested_backend).lower()
        candidates = [requested]
        failure_reasons = []
        for name in candidates:
            try:
                if name == "liger":
                    if liger_flce_loss is None:
                        raise RuntimeError("Liger FusedLinearCrossEntropyLoss is not available")
                    # Public Liger examples use: loss(weight, input, target).
                    cand = _as_loss_scalar(liger_flce_loss(w_ce, h_ce, t)).float()
                elif name == "cut":
                    if not USE_CUT_CE:
                        raise RuntimeError("cut-cross-entropy is not available")
                    kwargs = cutce_call_kwargs(ignore_index, "mean")
                    cand = _as_loss_scalar(linear_cross_entropy(h_ce, w_ce, t, **kwargs)).float()
                elif name == "chunked":
                    _LOSS_BACKEND_STATE["active"] = "chunked"
                    _LOSS_BACKEND_STATE["validated"] = True
                    print("🛟 Loss backend forced to safe chunked CE.")
                    return
                else:
                    raise RuntimeError(f"Unknown LOSS_BACKEND={name!r}")

                diff = (cand - ref).abs()
                tol = torch.maximum(
                    torch.tensor(LOSS_VALIDATION_ATOL, device=ref.device),
                    ref.abs() * LOSS_VALIDATION_RTOL,
                )
                if torch.isfinite(cand) and diff <= tol:
                    _LOSS_BACKEND_STATE["active"] = name
                    _LOSS_BACKEND_STATE["validated"] = True
                    print(f"✅ Loss backend validated: {name} | ref={ref.item():.4f} | backend={cand.item():.4f} | diff={diff.item():.4f}")
                    return
                else:
                    reason = (
                        f"ref={ref.item():.4f} backend={cand.item():.4f} "
                        f"diff={diff.item():.4f} tol={tol.item():.4f}"
                    )
                    failure_reasons.append(reason)
                    print(f"⚠️ Loss backend rejected: {name} | {reason}")
            except Exception as e:
                failure_reasons.append(repr(e))
                print(f"⚠️ Loss backend validation failed: {name} | {repr(e)}")

        failure_summary = "; ".join(failure_reasons) or "unknown validation failure"
        if LOSS_REQUIRE_BACKEND:
            raise RuntimeError(
                f"LOSS_REQUIRE_BACKEND=1 but requested backend {requested!r} was not usable: "
                f"{failure_summary}"
            )
        _LOSS_BACKEND_STATE["active"] = "chunked"
        _LOSS_BACKEND_STATE["validated"] = True
        _LOSS_BACKEND_STATE["disabled_reason"] = (
            f"Requested backend {requested!r} failed validation ({failure_summary}); using safe chunked CE."
        )
        print(f"🛟 {_LOSS_BACKEND_STATE['disabled_reason']}")


@torch._dynamo.disable
def compute_lm_loss_eager(model, hidden, targets, loss_backend="auto", liger_flce_loss=None, ignore_index=-1, sanity_max=50.0, reduction="mean"):
    """Compute LM loss outside torch.compile.

    Fused/Cut CE is called outside torch.compile.
    Cut CE signature: linear_cross_entropy(input_flat, weight, target_flat).
    Liger public examples use: loss(weight, input_flat, target_flat).
    """
    weight = model.lm_head.weight
    hidden_flat = hidden.reshape(-1, hidden.size(-1))
    targets_flat = targets.reshape(-1)

    # Custom fused/cut CE kernels expect fp16/bf16 embeddings in backward. RMSNorm and
    # autocast can leave hidden as fp32, so cast explicitly. Gradients still flow back
    # through the cast to the fp32 master parameters.
    hidden_ce = hidden_flat if hidden_flat.dtype in (torch.float16, torch.bfloat16) else hidden_flat.to(torch.bfloat16)
    weight_ce = weight if weight.dtype in (torch.float16, torch.bfloat16) else weight.to(torch.bfloat16)

    # Validate the explicitly selected backend once. Do not auto-try multiple CUDA kernels.
    if not _LOSS_BACKEND_STATE["validated"]:
        _validate_linear_ce_backend_once(
            model,
            hidden_ce,
            targets_flat,
            requested_backend=loss_backend,
            liger_flce_loss=liger_flce_loss,
            ignore_index=ignore_index,
            sanity_max=sanity_max,
        )
    active_backend = _LOSS_BACKEND_STATE["active"] or loss_backend

    # 1) Liger fused lm_head + CE. Public examples use: weight, input, target.
    if active_backend == "liger" and liger_flce_loss is not None and reduction == "mean":
        return _as_loss_scalar(liger_flce_loss(weight_ce, hidden_ce, targets_flat))

    # 2) Cut Cross Entropy.
    if active_backend == "cut" and USE_CUT_CE:
        kwargs = cutce_call_kwargs(ignore_index, reduction)
        return _as_loss_scalar(linear_cross_entropy(hidden_ce, weight_ce, targets_flat, **kwargs))

    # 3) Last resort: safe chunked CE outside torch.compile.
    return safe_chunked_linear_cross_entropy(
        model.lm_head,
        hidden,
        targets,
        chunk_size=model.config.lm_head_chunk_size,
        ignore_index=ignore_index,
        reduction=reduction,
    )


@torch._dynamo.disable
def compute_main_mtp_cutce_eager(
    model,
    main_hidden,
    main_targets,
    mtp_hidden,
    mtp_targets,
    loss_backend="cut",
    liger_flce_loss=None,
    ignore_index=-1,
    sanity_max=50.0,
    dense_ignore_graph=False,
):
    """Fuse main and depth-1 MTP CutCE into one exact per-token reduction."""
    weight = model.lm_head.weight
    main_hidden_flat = main_hidden.reshape(-1, main_hidden.size(-1))
    mtp_hidden_flat = mtp_hidden.reshape(-1, mtp_hidden.size(-1))
    main_targets_flat = main_targets.reshape(-1)
    mtp_targets_flat = mtp_targets.reshape(-1)

    if main_targets_flat.numel() == 0 or mtp_targets_flat.numel() == 0:
        raise RuntimeError("CUTCE_FUSE_MAIN_MTP=1 requires non-empty main and MTP targets")

    main_hidden_ce = (
        main_hidden_flat
        if main_hidden_flat.dtype in (torch.float16, torch.bfloat16)
        else main_hidden_flat.to(torch.bfloat16)
    )
    mtp_hidden_ce = (
        mtp_hidden_flat
        if mtp_hidden_flat.dtype in (torch.float16, torch.bfloat16)
        else mtp_hidden_flat.to(torch.bfloat16)
    )
    weight_ce = (
        weight
        if weight.dtype in (torch.float16, torch.bfloat16)
        else weight.to(torch.bfloat16)
    )

    if not _LOSS_BACKEND_STATE["validated"]:
        _validate_linear_ce_backend_once(
            model,
            main_hidden_ce,
            main_targets_flat,
            requested_backend=loss_backend,
            liger_flce_loss=liger_flce_loss,
            ignore_index=ignore_index,
            sanity_max=sanity_max,
        )
    active_backend = _LOSS_BACKEND_STATE["active"] or loss_backend
    if active_backend != "cut" or not USE_CUT_CE:
        raise RuntimeError(
            "CUTCE_FUSE_MAIN_MTP=1 requires the validated CutCE backend; "
            f"active={active_backend!r}"
        )

    combined_hidden = torch.cat((main_hidden_ce, mtp_hidden_ce), dim=0)
    combined_targets = torch.cat((main_targets_flat, mtp_targets_flat), dim=0)
    kwargs = cutce_call_kwargs(ignore_index, "none")
    if dense_ignore_graph or CUTCE_DENSE_IGNORE:
        if not CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE or dense_ignore_linear_cross_entropy is None:
            raise RuntimeError(
                "Graph-safe dense-ignore CutCE is unavailable: "
                f"{CUTCE_DENSE_IGNORE_GRAPH_ERROR}"
            )
        token_losses = dense_ignore_linear_cross_entropy(
            combined_hidden,
            weight_ce,
            combined_targets,
            ignore_index=ignore_index,
            filter_eps=CUTCE_FILTER_EPS,
            reduction="none",
        ).reshape(-1)
    else:
        token_losses = _as_loss_scalar(
            linear_cross_entropy(combined_hidden, weight_ce, combined_targets, **kwargs)
        ).reshape(-1)
    expected_losses = main_targets_flat.numel() + mtp_targets_flat.numel()
    if token_losses.numel() != expected_losses:
        raise RuntimeError(
            "CutCE reduction='none' returned an unexpected shape: "
            f"got={tuple(token_losses.shape)}, expected_tokens={expected_losses}"
        )

    main_rows = main_targets_flat.numel()
    main_valid = main_targets_flat.ne(ignore_index).sum().clamp_min(1)
    mtp_valid = mtp_targets_flat.ne(ignore_index).sum().clamp_min(1)
    main_loss = token_losses[:main_rows].sum() / main_valid.to(token_losses.dtype)
    mtp_loss = token_losses[main_rows:].sum() / mtp_valid.to(token_losses.dtype)
    return main_loss, mtp_loss


# Replaced by the package copies (AST-equivalence verified).
from train.common import (  # noqa: E402
    flatten_state_tensors as _flatten_state_tensors,
    rebuild_state_tree as _rebuild_state_tree,
    state_tree_template as _state_tree_template,
)


class GraphedSlotChunk(nn.Module):
    """One logical chunk slot as a graphable callable (KDA_SLOT_GRAPH=1).

    ``make_graphed_callables`` requires tensor-only args, so the incoming
    state tree is flattened to tensors and rebuilt from a structure template
    recorded during an eager warm pass.  The produced next-state tree is
    stashed once during capture: its tensors live in the shared CUDA-graph
    pool and are refreshed in place on every replay.
    """

    def __init__(self, model, slot_idx, input_template):
        super().__init__()
        self.model = model
        self.slot_idx = int(slot_idx)
        self._input_template = input_template
        self.output_tree = None

    def forward(self, idx, *state_flat):
        if self._input_template is None:
            state = None
        else:
            state = _rebuild_state_tree(self._input_template, list(state_flat), [0])
        hidden, new_state = self.model.forward_logical_chunk(
            idx, state=state, is_first_microbatch=False
        )
        if torch.cuda.is_current_stream_capturing() and self.output_tree is None:
            self.output_tree = new_state
        flat_out = []
        _flatten_state_tensors(new_state, flat_out)
        return tuple([hidden] + flat_out)


class GraphedMTPAndCutCELoss(nn.Module):
    """Capture the fixed-shape MTP + shared-head CutCE island as one callable.

    The trunk stays in its already validated Transformer Engine graph.  Keeping
    this island separate lets its backward return ``d_hidden`` into that trunk
    while removing the repeated Python/kernel-launch path for the other 63
    accumulation microbatches.  This is opt-in and does not alter the loss.
    """

    def __init__(self, model, *, bos_token_id, ignore_index=-1, sanity_max=50.0):
        super().__init__()
        self.model = model
        self.bos_token_id = int(bos_token_id)
        self.ignore_index = int(ignore_index)
        self.sanity_max = float(sanity_max)
        self.mtp_loss_weight = float(getattr(model.config, "mtp_loss_weight", 0.0))

    def forward(self, idx, base_hidden, targets):
        mtp_hidden, mtp_targets, mtp_valid_tokens = self.model.compute_mtp_dense_targets(
            idx,
            base_hidden,
            targets,
            ignore_index=self.ignore_index,
            bos_token_id=self.bos_token_id,
        )
        main_loss, mtp_loss = compute_main_mtp_cutce_eager(
            self.model,
            base_hidden,
            targets,
            mtp_hidden,
            mtp_targets,
            loss_backend="cut",
            liger_flce_loss=None,
            ignore_index=self.ignore_index,
            sanity_max=self.sanity_max,
            dense_ignore_graph=True,
        )
        latent_aux_loss = self.model.latent_moe_aux_loss()
        loss = main_loss + self.mtp_loss_weight * mtp_loss + latent_aux_loss
        # Only the combined loss participates in autograd.  Detached diagnostics
        # are still refreshed by every graph replay and preserve logging exactly.
        return (
            loss,
            main_loss.detach(),
            mtp_loss.detach(),
            latent_aux_loss.detach(),
            mtp_valid_tokens.detach(),
        )
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = nn.ModuleList([Block(config, layer_idx=i) for i in range(config.n_layer)]),
            ln_f = RMSNorm(config.n_embd, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True))),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.landmark_embedding = (
            nn.Parameter(torch.empty(config.n_embd))
            if bool(getattr(config, "landmark_enabled", False))
            else None
        )
        mtp_init_rng_state = torch.get_rng_state()
        self.mtp_modules = nn.ModuleList(
            [MTPModule(config, depth_idx=i + 1) for i in range(max(0, int(getattr(config, "mtp_depth", 0))))]
        ) if bool(getattr(config, "mtp_enabled", False)) else nn.ModuleList()
        if bool(getattr(config, "mtp_enabled", False)):
            # MTP module constructors run default PyTorch initializers before the
            # explicit _init_weights pass below. Restore RNG so enabling MTP, even
            # with MTP_LOSS_WEIGHT=0, does not change trunk/lm_head initialization.
            torch.set_rng_state(mtp_init_rng_state)

        # Important for tied embeddings: nn.Embedding defaults to N(0, 1), which is far
        # too large when reused as lm_head. Initialize all trainable projection/embedding
        # weights with a small LM-style std before tying.
        self.apply(self._init_weights)
        for module in self.modules():
            if getattr(module, "is_fused_mlp", False):
                module.reset_fused_parameters(self.config.init_std)
        if self.landmark_embedding is not None:
            nn.init.normal_(self.landmark_embedding, mean=0.0, std=self.config.init_std)

        # Weight tying: saves ~vocab_size * n_embd parameters and optimizer state.
        if config.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, is_first_microbatch=None):
        """Return final hidden states only.

        Loss is computed outside torch.compile by compute_lm_loss_eager(), so that
        FusedLinearCE / CutCE / fallback chunked CE do not trigger Inductor autotune
        on huge vocab matmuls.
        """
        if int(getattr(self.config, "loop_steps", 1)) > 1:
            hidden, _ = self.forward_logical_chunk(
                idx, state=None, is_first_microbatch=is_first_microbatch
            )
            return hidden
        # Transformer Engine's CUDA-graph wrapper requires this model-level
        # keyword so it can refresh quantized weights on the first accumulation
        # microbatch and reuse them on the remaining microbatches.  Ordinary
        # eager callers omit it and retain the existing external control path.
        if is_first_microbatch is not None:
            set_te_first_microbatch(bool(is_first_microbatch))
        x = self.transformer.wte(idx)
        landmark_active = bool(getattr(self.config, "landmark_enabled", False))
        if landmark_active:
            expected_real = int(getattr(self.config, "training_real_context_size", idx.size(1)))
            if idx.size(1) != expected_real:
                raise RuntimeError(
                    f"Landmark training expects {expected_real} real tokens, got {idx.size(1)}"
                )
            x = augment_training_sequence(
                x, self.landmark_embedding, block_size=int(self.config.landmark_block_size)
            )
            if x.size(1) != int(self.config.block_size):
                raise RuntimeError(
                    f"Landmark augmentation produced {x.size(1)} model positions; expected {self.config.block_size}"
                )
        checkpoint_mode = str(getattr(self.config, "activation_checkpoint_mode", "block")).lower()
        kda_seen = 0
        
        for block in self.transformer.h:
            kda_ordinal = None
            if block.is_kda_layer:
                kda_ordinal = kda_seen
                kda_seen += 1
            if self.training:
                if checkpoint_mode == "block":
                    if block.is_kda_layer:
                        kda_block_checkpoint = bool(getattr(self.config, "kda_block_checkpoint", False))
                        kda_stride = max(1, int(getattr(self.config, "kda_block_checkpoint_stride", 1)))
                        kda_offset = int(getattr(self.config, "kda_block_checkpoint_offset", 0)) % kda_stride
                        if kda_block_checkpoint and kda_stride > 1:
                            kda_block_checkpoint = (int(kda_ordinal) % kda_stride) == kda_offset
                        if kda_block_checkpoint:
                            checkpoint_scope = str(
                                getattr(self.config, "kda_checkpoint_scope", "attention")
                            ).lower()
                            if checkpoint_scope == "block":
                                # Lowest-memory path: recompute KDA attention and MLP.
                                x = activation_checkpoint(block, x)
                            elif checkpoint_scope == "attention":
                                # Balanced path: KDA attention carries the largest sequence-state
                                # activations, while the TE FP8 MLP is kept to avoid recomputing it.
                                x = block(
                                    x,
                                    checkpoint_attention=True,
                                    checkpoint_mlp=False,
                                )
                            elif checkpoint_scope == "mlp":
                                x = block(
                                    x,
                                    checkpoint_attention=False,
                                    checkpoint_mlp=True,
                                )
                            else:
                                raise RuntimeError(
                                    "KDA_CHECKPOINT_SCOPE must be one of: attention, block, mlp"
                                )
                        elif bool(getattr(self.config, "kda_strided_uncheckpointed", True)) and kda_stride > 1:
                            # Strided fast path: every non-checkpointed KDA block runs without recompute.
                            x = block(x)
                        else:
                            # KDA attention already uses the recurrent/chunk kernel; keep only its MLP in recompute.
                            x = block(x, checkpoint_attention=False, checkpoint_mlp=True)
                    else:
                        if bool(getattr(self.config, "mla_block_checkpoint", True)):
                            raise RuntimeError('R20 forbids whole-MLA-block checkpointing')
                        x = block(
                            x,
                            checkpoint_attention=False,
                            checkpoint_mlp=_R28_MLA_MLP_OUTER_CHECKPOINT,
                        )
                elif checkpoint_mode in ("selective", "attention"):
                    # Selective mode: checkpoint memory-heavy MLA attention and every MLP.
                    # KDA attention is backed by the recurrent/chunk kernel and is cheap enough
                    # to keep out of recompute.
                    x = block(
                        x,
                        checkpoint_attention=not block.is_kda_layer,
                        checkpoint_mlp=(True if block.is_kda_layer else _R28_MLA_MLP_OUTER_CHECKPOINT),
                    )
                elif checkpoint_mode in ("off", "none", "false", "0"):
                    x = block(x)
                else:
                    raise RuntimeError(
                        "ACTIVATION_CHECKPOINT_MODE must be one of: selective, attention, block, off"
                    )
            else:
                x = block(x)

        x = self.transformer.ln_f(x)
        if landmark_active:
            x = gather_training_real_states(
                x, block_size=int(self.config.landmark_block_size)
            )
        return x

    def forward_logical_chunk(self, idx, state=None, is_first_microbatch=None):
        """Train one fixed physical chunk inside a larger logical context.

        The model-visible history is carried by separate effective-depth KDA states
        and Landmark memory (exact or selected-remote according to Top-M).
        History is detached across chunks, never across the two depth passes.
        """
        if is_first_microbatch is not None:
            set_te_first_microbatch(bool(is_first_microbatch))
        chunks = int(getattr(self.config, "logical_context_chunks", 1))
        loops = int(getattr(self.config, "loop_steps", 1))
        if chunks <= 1 and loops == 1:
            raise RuntimeError("forward_logical_chunk requires LOGICAL_CONTEXT_SIZE > BLOCK_SIZE")
        if loops > 1 and not getattr(self, "_loop_runtime_installed", False):
            raise RuntimeError("Loop2 FP4 runtime must be installed before model forward")
        plan = _loop_slot_plan(len(self.transformer.h), loops)
        if not bool(getattr(self.config, "landmark_enabled", False)):
            raise RuntimeError("logical-context training requires Landmark Attention")
        expected_real = int(getattr(self.config, "training_real_context_size", idx.size(1)))
        if idx.ndim != 2 or idx.size(1) != expected_real:
            raise RuntimeError(
                f"logical-context chunk expects idx [B,{expected_real}], got {tuple(idx.shape)}"
            )

        if state is None:
            layer_memories = [None] * len(plan)
            chunks_seen = 0
        else:
            if loops > 1 and (state.get("loop_runtime_schema") != _LOOP_RUNTIME_SCHEMA
                              or state.get("loop_steps") != loops):
                raise RuntimeError("Logical memory belongs to a different depth-loop architecture")
            layer_memories = state.get("layers")
            chunks_seen = int(state.get("chunks_seen", 0))
            if not isinstance(layer_memories, list) or len(layer_memories) != len(plan):
                raise RuntimeError("logical-context state has incompatible layer memory")
        if chunks_seen >= chunks:
            raise RuntimeError("logical-context state exceeded configured chunk count; reset state")

        tok_emb = self.transformer.wte(idx)
        if self.mtp_modules and not (
            tok_emb.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
            self._mtp_cached_tok_emb = (idx, tok_emb)
        else:
            self._mtp_cached_tok_emb = None
        x = augment_training_sequence(
            tok_emb, self.landmark_embedding, block_size=int(self.config.landmark_block_size)
        )
        if x.size(1) != int(self.config.block_size):
            raise RuntimeError(
                f"logical Landmark augmentation produced {x.size(1)} positions; expected {self.config.block_size}"
            )

        new_memories = []
        is_final_logical_chunk = (chunks_seen + 1) >= chunks
        max_history_tokens = (
            0
            if is_final_logical_chunk
            else int(getattr(self.config, "logical_history_model_positions", 0))
        )
        if loops == 1:
            for layer_idx, (block, memory) in enumerate(zip(self.transformer.h, layer_memories)):
                x, new_memory = block.forward_logical_chunk(
                    x, memory=memory, max_history_tokens=max_history_tokens
                )
                new_memories.append(detach_state_tree(new_memory))
                layer_memories[layer_idx] = None
        else:
            for bank_index, pass_index, effective_index in plan:
                block = self.transformer.h[bank_index]
                memory = layer_memories[effective_index]
                slot = (bank_index, pass_index, effective_index) if loops > 1 else None
                with _loop_depth_scope(slot):
                    with nvtx_range(f"LOOP/B{bank_index:02d}/R{pass_index}/E{effective_index:02d}"):
                        # Do not detach x here: both depth passes belong to one graph.
                        x, new_memory = block.forward_logical_chunk(
                            x, memory=memory, max_history_tokens=max_history_tokens
                        )
                new_memories.append(detach_state_tree(new_memory))
                # Each old MLA prefix can be released as soon as that layer has
                # materialized prefix+current K/V.  Keeping all eight old prefixes
                # until the end of the model forward needlessly doubles the logical
                # memory peak on later chunks.
                layer_memories[effective_index] = None

        if loops > 1:
            if self._loop_forward_chunks < chunks:
                _loop_check_temporal_slots(new_memories)
            self._loop_forward_chunks += 1
        x = self.transformer.ln_f(x)
        x = gather_training_real_states(x, block_size=int(self.config.landmark_block_size))
        return x, {
            "layers": new_memories,
            "chunks_seen": chunks_seen + 1,
            "loop_steps": loops,
            "loop_runtime_schema": _LOOP_RUNTIME_SCHEMA,
        }

    def latent_moe_aux_loss(self):
        # MoE is removed from the active recipe; keep a zero-valued hook so older
        # training-loop accounting remains compatible.
        return self.transformer.wte.weight.new_zeros(())

    def compute_mtp_dense_targets(
        self,
        idx,
        base_hidden,
        targets,
        ignore_index=-1,
        bos_token_id=None,
    ):
        """Return dense MTP hidden states and ignore-index masked targets.

        Shapes:
          idx/targets: [B, T]
          base_hidden: [B, T, C]

        For depth d=1..D:
          input state length is T-d;
          module input at position i is h-proj(h_i^{d-1}) + e-proj(Emb(x_{i+d}));
          target is y_{i+d}, i.e. original token x_{i+d+1} under the script's
          shifted-label convention.
        """
        if not self.mtp_modules:
            return (
                base_hidden[:, :0, :],
                targets[:, :0],
                targets.new_zeros((), dtype=torch.long),
            )

        prev_hidden = base_hidden
        dense_hidden_parts = []
        dense_target_parts = []
        valid_count_parts = []
        checkpoint_block = (
            self.training
            and bool(getattr(self.config, "mtp_checkpoint_block", True))
            and str(getattr(self.config, "activation_checkpoint_mode", "block")).lower() == "block"
        )
        use_chain_mask = bool(getattr(self.config, "mtp_chain_mask", True))
        use_boundary_mask = bool(getattr(self.config, "mtp_boundary_mask", True)) and bos_token_id is not None
        vocab_size = int(getattr(self.config, "vocab_size", self.transformer.wte.num_embeddings))

        if bool(getattr(self.config, "mtp_debug_validate_idx", False)) and torch.any(idx.lt(0) | idx.ge(vocab_size)):
            bad_min = int(idx.min().item())
            bad_max = int(idx.max().item())
            raise RuntimeError(f"MTP input idx contains token ids outside [0, {vocab_size}): min={bad_min}, max={bad_max}")
        # Teacher-forced MTP inputs must come from real input tokens. The labels
        # in targets may be ignore_index under middle-only FIM and must not be
        # embedded, or masked prompt/suffix tokens would be replaced by a fake id.
        cached_tok_emb = getattr(self, "_mtp_cached_tok_emb", None)
        self._mtp_cached_tok_emb = None
        if (
            cached_tok_emb is not None
            and cached_tok_emb[0] is idx
            and cached_tok_emb[1].shape[:2] == idx.shape
        ):
            input_emb_cache = cached_tok_emb[1]
        else:
            input_emb_cache = self.transformer.wte(idx)

        for depth, module in enumerate(self.mtp_modules, start=1):
            if prev_hidden.size(1) <= 1 or targets.size(1) <= depth:
                break

            prev_slice = prev_hidden[:, :-1, :]
            L = min(prev_slice.size(1), targets.size(1) - depth)
            if L <= 0:
                break
            prev_slice = prev_slice[:, :L, :]
            future_emb = input_emb_cache[:, depth:depth + L, :]
            depth_targets = targets[:, depth:depth + L].contiguous()

            valid_mask = depth_targets.ne(ignore_index) & depth_targets.ge(0) & depth_targets.lt(vocab_size)
            if use_chain_mask:
                # Keep the teacher-forced chain inside the supervised region.
                for j in range(depth):
                    chain_targets = targets[:, j:j + L]
                    valid_mask = valid_mask & chain_targets.ne(ignore_index) & chain_targets.ge(0) & chain_targets.lt(vocab_size)
            if use_boundary_mask:
                # Prevent packed-document leakage such as EOS_docA + BOS_docB -> token_docB.
                for j in range(1, depth + 1):
                    valid_mask = valid_mask & idx[:, j:j + L].ne(int(bos_token_id))

            pad_multiple = max(1, int(getattr(self.config, "mtp_pad_to_multiple", 1)))
            padded_L = ((L + pad_multiple - 1) // pad_multiple) * pad_multiple
            tail = max(0, padded_L - L)

            mtp_hidden_padded = module(
                prev_slice,
                future_emb,
                checkpoint_block=checkpoint_block,
                pad_tail=tail,
            )
            # Every active token mixer is causal. Appended tail positions cannot
            # affect [0:L), and slicing removes their output and gradient path.
            mtp_hidden = mtp_hidden_padded[:, :L, :]
            prev_hidden = mtp_hidden

            dense_hidden_parts.append(mtp_hidden)
            dense_target_parts.append(torch.where(valid_mask, depth_targets, torch.full_like(depth_targets, int(ignore_index))))
            valid_count_parts.append(valid_mask.sum())

        if len(dense_hidden_parts) == 0:
            return (
                base_hidden[:, :0, :],
                targets[:, :0],
                targets.new_zeros((), dtype=torch.long),
            )
        dense_hidden = torch.cat(dense_hidden_parts, dim=1)
        dense_targets = torch.cat(dense_target_parts, dim=1)
        valid_tokens = torch.stack(valid_count_parts).sum()
        return dense_hidden, dense_targets, valid_tokens

    def compute_mtp_loss(
        self,
        idx,
        base_hidden,
        targets,
        loss_backend="auto",
        liger_flce_loss=None,
        ignore_index=-1,
        sanity_max=50.0,
        bos_token_id=None,
    ):
        """Compute DeepSeek-style MTP loss through the dense target path."""
        if (not self.mtp_modules) or float(getattr(self.config, "mtp_loss_weight", 0.0)) <= 0.0:
            return base_hidden.new_zeros(()), {"valid_tokens": 0, "active_depths": 0, "depth_losses": []}

        dense_hidden, dense_targets, valid_tokens = self.compute_mtp_dense_targets(
            idx,
            base_hidden,
            targets,
            ignore_index=ignore_index,
            bos_token_id=bos_token_id,
        )
        if dense_targets.numel() == 0:
            return base_hidden.new_zeros(()), {"valid_tokens": 0, "active_depths": 0, "depth_losses": []}
        mtp_loss = compute_lm_loss_eager(
            self,
            dense_hidden,
            dense_targets,
            loss_backend=loss_backend,
            liger_flce_loss=liger_flce_loss,
            ignore_index=ignore_index,
            sanity_max=sanity_max,
            reduction="sum",
        )
        mtp_loss = mtp_loss / valid_tokens.clamp_min(1).to(mtp_loss.dtype)
        return mtp_loss, {
            "valid_tokens": valid_tokens,
            "active_depths": len(self.mtp_modules),
            "depth_losses": [],
        }

    @torch.no_grad()
    def logits(self, idx):
        """Optional inference helper; not used during training."""
        hidden = self.forward(idx)
        return self.lm_head(hidden)

    @torch.no_grad()
    def prefill_kv_cache(
        self,
        idx,
        logits_last_only=True,
        max_cache_len=None,
        cache_dtype=None,
        inference_dtype=None,
    ):
        """Run full prompt prefill and return logits plus per-layer KV cache.

        This is an inference-only helper. Training still calls forward().

        Each layer cache stores compressed_kv and rotated k_rope only, not expanded K/V.

        Args:
            idx: LongTensor [B, T]
            logits_last_only: if True, project only hidden[:, -1:] to vocab to
                avoid materializing [B, T, vocab] logits during long-context tests.
            max_cache_len: preallocated cache capacity. Defaults to block_size.
                For generation, pass prompt_len + max_new_tokens to avoid full
                block allocation when the target generation length is known.
            cache_dtype: dtype used by cache tensors. Defaults to the live activation
                dtype, usually BF16 under autocast.
            inference_dtype: optional autocast dtype for this call, e.g. "bf16".

        Returns:
            logits: [B, 1, vocab] if logits_last_only else [B, T, vocab]
            kv_cache: list[dict], one per transformer block
        """
        if int(getattr(self.config, "loop_steps", 1)) > 1:
            raise RuntimeError("Loop2 cached decode is not implemented; use training forward for now")
        if bool(getattr(self.config, "landmark_enabled", False)):
            raise RuntimeError(
                "Landmark training is integrated, but prefill/decode semantic-memory cache integration is not yet enabled"
            )
        if idx.ndim != 2:
            raise RuntimeError(f"prefill_kv_cache expects idx [B,T], got {tuple(idx.shape)}")
        B, T = idx.shape
        if T <= 0:
            raise RuntimeError("prefill_kv_cache received an empty prompt")
        max_cache_len = _validate_cache_capacity(max_cache_len, T, self.config.block_size, "GPT KV cache")

        was_training = self.training
        self.eval()
        with _autocast_context_for_tensor(idx, inference_dtype):
            x = self.transformer.wte(idx)
            kv_cache = []
            for block in self.transformer.h:
                x, layer_cache = block.forward_prefill(
                    x,
                    max_cache_len=max_cache_len,
                    cache_dtype=cache_dtype,
                )
                kv_cache.append(layer_cache)
            hidden = self.transformer.ln_f(x)
            if logits_last_only:
                logits = self.lm_head(hidden[:, -1:, :])
            else:
                logits = self.lm_head(hidden)
        if was_training:
            self.train()
        return logits, kv_cache

    @torch.no_grad()
    def decode_step(self, idx, kv_cache, inference_dtype=None):
        """Decode one token using an existing per-layer KV cache.

        Args:
            idx: LongTensor [B] or [B, 1], the token just appended to the sequence.
            kv_cache: cache returned by prefill_kv_cache() or a previous decode_step().
            inference_dtype: optional autocast dtype for this call, e.g. "bf16".

        Returns:
            logits: [B, 1, vocab], predicting the next token after idx
            kv_cache: updated cache including idx. Preallocated cache tensors are
                updated in-place; the returned list contains the same layer dicts.
        """
        if int(getattr(self.config, "loop_steps", 1)) > 1:
            raise RuntimeError("Loop2 cached decode is not implemented; no silent single-pass fallback")
        if idx.ndim == 1:
            idx = idx[:, None]
        if idx.ndim != 2 or idx.size(1) != 1:
            raise RuntimeError(f"decode_step expects idx [B] or [B,1], got {tuple(idx.shape)}")
        if len(kv_cache) != len(self.transformer.h):
            raise RuntimeError(f"Expected {len(self.transformer.h)} layer caches, got {len(kv_cache)}")

        seq_len = int(kv_cache[0].get("seq_len", 0)) if kv_cache else 0
        max_seq_len = int(kv_cache[0].get("max_seq_len", self.config.block_size)) if kv_cache else self.config.block_size
        if seq_len + 1 > self.config.block_size:
            raise RuntimeError(f"decode would exceed block_size {self.config.block_size}: next length {seq_len + 1}")
        if seq_len + 1 > max_seq_len:
            raise RuntimeError(f"decode would exceed preallocated cache max_seq_len {max_seq_len}: next length {seq_len + 1}")

        was_training = self.training
        self.eval()
        with _autocast_context_for_tensor(idx, inference_dtype):
            x = self.transformer.wte(idx)
            new_cache = []
            for block, layer_cache in zip(self.transformer.h, kv_cache):
                x, updated_layer_cache = block.decode_step(x, cache=layer_cache)
                new_cache.append(updated_layer_cache)
            hidden = self.transformer.ln_f(x)
            logits = self.lm_head(hidden)
        if was_training:
            self.train()
        return logits, new_cache

    @staticmethod
    def kv_cache_stats(kv_cache):
        """Return cache stats for inference memory checks.

        bytes/mb/gb report allocated cache tensor memory. used_* reports the live
        prefix marked by seq_len. This distinction matters because the optimized
        path preallocates capacity to avoid per-token realloc/copy.
        """
        allocated_bytes = 0
        allocated_numel = 0
        used_bytes = 0
        used_numel = 0
        by_kind = {}
        seq_len = 0
        max_seq_len = 0
        token_cache_keys = {
            "native_mla": ("compressed_kv", "k_rope"),
            "kda": ("recurrent_state",),
        }
        for layer_cache in kv_cache:
            kind = layer_cache.get("kind", "unknown")
            by_kind[kind] = by_kind.get(kind, 0) + 1
            layer_seq_len = int(layer_cache.get("seq_len", 0))
            layer_max_seq_len = int(layer_cache.get("max_seq_len", layer_seq_len))
            seq_len = max(seq_len, layer_seq_len)
            max_seq_len = max(max_seq_len, layer_max_seq_len)
            keys = token_cache_keys.get(kind, tuple(k for k, v in layer_cache.items() if torch.is_tensor(v)))
            for key in keys:
                value = layer_cache.get(key)
                if not torch.is_tensor(value):
                    continue
                allocated_numel += value.numel()
                allocated_bytes += value.numel() * value.element_size()
                if kind == "kda" and key == "recurrent_state":
                    live = value
                else:
                    live = value[:, :layer_seq_len]
                used_numel += live.numel()
                used_bytes += live.numel() * live.element_size()
        return {
            "layers": len(kv_cache),
            "seq_len": seq_len,
            "max_seq_len": max_seq_len,
            "numel": int(allocated_numel),
            "bytes": int(allocated_bytes),
            "mb": float(allocated_bytes) / 1024**2,
            "gb": float(allocated_bytes) / 1024**3,
            "used_numel": int(used_numel),
            "used_bytes": int(used_bytes),
            "used_mb": float(used_bytes) / 1024**2,
            "used_gb": float(used_bytes) / 1024**3,
            "by_kind": by_kind,
        }

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        eos_token_id=None,
        inference_dtype=None,
        cache_dtype=None,
    ):
        """Simple inference smoke-test generator using the KV cache path.

        Optimized outside the kernel layer:
          - cache is preallocated to prompt_len + max_new_tokens;
          - output ids are preallocated instead of torch.cat per step;
          - optional inference_dtype enables BF16/FP16 autocast without changing training.
        """
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            return idx
        if idx.ndim != 2:
            raise RuntimeError(f"generate expects idx [B,T], got {tuple(idx.shape)}")
        B, prompt_len = idx.shape
        target_len = min(self.config.block_size, prompt_len + max_new_tokens)
        max_decode = target_len - prompt_len
        if max_decode <= 0:
            return idx[:, :self.config.block_size]

        logits, kv_cache = self.prefill_kv_cache(
            idx,
            logits_last_only=True,
            max_cache_len=target_len,
            cache_dtype=cache_dtype,
            inference_dtype=inference_dtype,
        )
        out = torch.empty((B, target_len), device=idx.device, dtype=idx.dtype)
        out[:, :prompt_len].copy_(idx)
        cur_len = prompt_len

        for _ in range(max_decode):
            next_logits = logits[:, -1, :]
            if temperature is None or float(temperature) <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / float(temperature)
                if top_k is not None and int(top_k) > 0:
                    k = min(int(top_k), next_logits.size(-1))
                    v, _ = torch.topk(next_logits, k)
                    next_logits = next_logits.masked_fill(next_logits < v[:, [-1]], -float("Inf"))
                probs = F.softmax(next_logits.float(), dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            out[:, cur_len:cur_len + 1].copy_(next_token)
            cur_len += 1
            if eos_token_id is not None and bool((next_token == int(eos_token_id)).all().item()):
                break
            logits, kv_cache = self.decode_step(next_token, kv_cache, inference_dtype=inference_dtype)
        return out[:, :cur_len]

    @torch.no_grad()
    def assert_kv_cache_equivalence(self, idx, split_at=None, atol=2e-4, rtol=2e-3, inference_dtype=None):
        """Debug helper: compare full forward logits with prefill+decode logits.

        This is intentionally not called by training. Use it after changing cache code.
        It compares next-token logits for tokens after split_at. BF16 paths should use
        looser tolerances than FP32 because softmax/attention kernels may differ.
        """
        if idx.ndim != 2:
            raise RuntimeError(f"equivalence check expects idx [B,T], got {tuple(idx.shape)}")
        B, T = idx.shape
        if T < 2:
            raise RuntimeError("Need at least 2 tokens for equivalence check")
        if split_at is None:
            split_at = max(1, T // 2)
        split_at = int(split_at)
        if not (1 <= split_at < T):
            raise RuntimeError(f"split_at must be in [1, {T - 1}], got {split_at}")

        was_training = self.training
        self.eval()
        with _autocast_context_for_tensor(idx, inference_dtype):
            full_logits = self.lm_head(self.forward(idx))
            logits, kv_cache = self.prefill_kv_cache(
                idx[:, :split_at],
                logits_last_only=True,
                max_cache_len=T,
                inference_dtype=inference_dtype,
            )
            max_diff = 0.0
            # Compare prediction after the prefix, then after each subsequently fed token.
            ref = full_logits[:, split_at - 1:split_at, :]
            max_diff = max(max_diff, float((logits - ref).abs().max().item()))
            for pos in range(split_at, T):
                logits, kv_cache = self.decode_step(idx[:, pos:pos + 1], kv_cache, inference_dtype=inference_dtype)
                ref = full_logits[:, pos:pos + 1, :]
                max_diff = max(max_diff, float((logits - ref).abs().max().item()))
        if was_training:
            self.train()
        if max_diff > (atol + rtol * float(full_logits.detach().abs().max().item())):
            raise AssertionError(f"KV cache equivalence failed: max_diff={max_diff:.6g}")
        return max_diff


# ===========================================================================
# Part 4: 多源加权数据集 (🟢 彻底重构：秒读恢复机制)
# ===========================================================================



def parse_csv_floats(text, expected_len, name):
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if len(vals) != expected_len:
        raise ValueError(f"{name} must contain {expected_len} comma-separated floats, got {text!r}")
    return vals

def resolve_single_token_id(tokenizer, token_text, name):
    """Resolve a token string to exactly one tokenizer id without expanding vocab."""
    ids = tokenizer.encode(token_text, add_special_tokens=False)
    if len(ids) == 1:
        return ids[0]

    tid = tokenizer.convert_tokens_to_ids(token_text)
    unk = getattr(tokenizer, "unk_token_id", None)
    if isinstance(tid, int) and tid >= 0 and tid != unk:
        return tid

    raise ValueError(
        f"{name}={token_text!r} is not a single existing token. "
        "Do not add new tokens in this script; use existing reserved tokens or update vocab_size/checkpoints explicitly."
    )


# ===========================================================================
# R24 Structured SBSTRUCT1 + Online Semantic FIM (inlined, no external module)
# ===========================================================================
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import array
import hashlib
import json
import math
import os
import queue
import struct
import threading
import time

import msgpack
import numpy as np
import torch

SBSTRUCT_MAGIC = b'SBSTRUCT1\n'
SBSTRUCT_SCHEMA = 'SBSTRUCT1'
_SBSTRUCT_FRAME = struct.Struct('<I')
SBSTRUCT_SPECIAL_IDS = {
    '<|pad|>':0,'<|bos|>':1,'<|eos|>':2,'<|unk|>':3,
    '<|fim_prefix|>':4,'<|fim_middle|>':5,'<|fim_suffix|>':6,
    '<|repo_start|>':7,'<|repo_end|>':8,'<|file_start|>':9,'<|file_end|>':10,
    '<|document_start|>':11,'<|document_end|>':12,
}



def _stable_u64(*parts: Any) -> int:
    h=hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(str(p).encode('utf-8','surrogatepass')); h.update(b'\0')
    return int.from_bytes(h.digest(),'little')


def _enc(tokenizer, text: str) -> list[int]:
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None and hasattr(backend, "encode"):
        return backend.encode(text, add_special_tokens=False).ids
    out = tokenizer.encode(text, add_special_tokens=False)
    ids = getattr(out, "ids", out)
    if isinstance(ids, list) and (not ids or type(ids[0]) is int):
        return ids
    return [int(x) for x in ids]


def _enc_batch(tokenizer, texts: Sequence[str]) -> list[list[int]]:
    if not texts:
        return []
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None and hasattr(backend, "encode_batch"):
        return [enc.ids for enc in backend.encode_batch(list(texts), add_special_tokens=False)]
    return [_enc(tokenizer, t) for t in texts]


def _token_id(tokenizer, token: str) -> int:
    if hasattr(tokenizer,'token_to_id'):
        v=tokenizer.token_to_id(token)
    else:
        v=tokenizer.convert_tokens_to_ids(token)
    if v is None or int(v) < 0:
        raise RuntimeError(f'missing special token {token!r}')
    return int(v)


def validate_tokenizer_contract(tokenizer) -> dict[str,int]:
    got={}
    for token, expected in SBSTRUCT_SPECIAL_IDS.items():
        tid=_token_id(tokenizer,token)
        if tid != expected:
            raise RuntimeError(f'structured tokenizer mismatch {token}: expected {expected}, got {tid}')
        if _enc(tokenizer,token) != [tid]:
            raise RuntimeError(f'structured special token is not atomic: {token}')
        if _enc(tokenizer,'A'+token+'B') != _enc(tokenizer,'A')+[tid]+_enc(tokenizer,'B'):
            raise RuntimeError(f'structured special token is not boundary stable: {token}')
        got[token]=tid
    if int(getattr(tokenizer,'bos_token_id',got['<|bos|>'])) != got['<|bos|>']:
        raise RuntimeError('bos_token_id does not match <|bos|>')
    if int(getattr(tokenizer,'eos_token_id',got['<|eos|>'])) != got['<|eos|>']:
        raise RuntimeError('eos_token_id does not match <|eos|>')
    if int(getattr(tokenizer,'pad_token_id',got['<|pad|>'])) != got['<|pad|>']:
        raise RuntimeError('pad_token_id does not match <|pad|>')
    return got


@dataclass
class TransformOutput:
    ids: list[int]
    labels: list[int]
    mode: str
    source_group: int
    context_roles: list[str]


class StructuredOnlineTransformer:
    """SBSTRUCT1 -> r24 token/label sequence.

    Source groups: 0=code, 1=web/academic/wiki/general, 2=math.
    FIM gating follows r24 phase ratios; within code FIM the semantic modes are
    capability-aware. FIM labels preserve the existing r24 full|middle_only objective.
    """
    def __init__(self, tokenizer, *, block_size: int, seed: int, fim_loss_mode: str,
                 fim_score_eos: bool, phase_fim_ratios: Sequence[Sequence[float]],
                 max_tree_paths: int=200, max_contexts: int=8):
        self.tokenizer=tokenizer; self.block_size=int(block_size); self.seed=int(seed)
        self.fim_loss_mode=str(fim_loss_mode).lower(); self.fim_score_eos=bool(fim_score_eos)
        if self.fim_loss_mode not in ('full','middle_only'): raise RuntimeError('FIM_LOSS_MODE must be full|middle_only')
        self.phase_fim_ratios=[tuple(float(x) for x in row) for row in phase_fim_ratios]
        if len(self.phase_fim_ratios)!=3 or any(len(x)!=3 for x in self.phase_fim_ratios):
            raise RuntimeError('structured FIM curriculum requires 3 phases x 3 source groups')
        self.max_tree_paths=int(max_tree_paths); self.max_contexts=int(max_contexts)
        self.sid=validate_tokenizer_contract(tokenizer)
        self.bos=int(getattr(tokenizer,'bos_token_id',self.sid['<|bos|>']))
        self.eos=int(getattr(tokenizer,'eos_token_id',self.sid['<|eos|>']))

    @staticmethod
    def source_group(record: Mapping[str,Any]) -> int:
        source=str(record.get('source') or '')
        if source=='code': return 0
        if source.startswith('math_'): return 2
        return 1

    def _gate(self, record, data_epoch: int, phase: int) -> bool:
        group=self.source_group(record); p=self.phase_fim_ratios[phase][group]
        if p<=0: return False
        x=_stable_u64(self.seed,data_epoch,int(record['sample_id']),phase,'fim-gate') / 2**64
        return x < p

    def _choose_code_mode(self, record, data_epoch: int, phase: int) -> str:
        if not self._gate(record,data_epoch,phase): return 'causal'
        caps=set(record.get('capabilities') or [])
        weights=[]
        for name,w in [('ast_fim',.20),('semantic_fim',.64),('test_aware_fim',.16)]:
            if name in caps: weights.append((name,w))
        if not weights:
            return 'ordinary_fim' if 'ordinary_fim' in caps else 'causal'
        total=sum(w for _,w in weights)
        r=(_stable_u64(self.seed,data_epoch,int(record['sample_id']),phase,'code-mode') / 2**64)*total
        acc=0.0
        for name,w in weights:
            acc+=w
            if r < acc: return name
        return weights[-1][0]

    def _finish_labels(self, prompt: list[int], target: list[int], *, fim: bool) -> tuple[list[int],list[int]]:
        if fim:
            seq=[self.bos]+prompt+target+[self.eos]
            if self.fim_loss_mode=='middle_only':
                labels=[-1]*(1+len(prompt))+list(target)+[self.eos if self.fim_score_eos else -1]
            else:
                labels=list(seq); labels[0]=-1
                if not self.fim_score_eos: labels[-1]=-1
        else:
            seq=[self.bos]+prompt+[self.eos]
            labels=[-1]+list(prompt)+[self.eos]
        if len(seq)!=len(labels): raise RuntimeError('structured seq/label alignment drift')
        return seq,labels

    def _ctx_priority(self, ctx: Mapping[str,Any], mode: str) -> tuple:
        role=str(ctx.get('role') or 'related')
        if mode=='test_aware_fim': role_rank=0 if role in ('test','tested_by') else 1
        else: role_rank={'tested_by':0,'test':0,'called_by':1,'calls':2,'imports':3,'imported_by':3,'companion':4}.get(role,5)
        return (role_rank,-float(ctx.get('score',0.0)),str(ctx.get('path','')),str(ctx.get('symbol','')))

    def _contexts(self, record, mode: str) -> list[Mapping[str,Any]]:
        ctx=list(record['structured'].get('context') or [])
        ctx.sort(key=lambda x:self._ctx_priority(x,mode))
        return ctx[:self.max_contexts]

    def _code_prefix_ids(self, record, contexts: Sequence[Mapping[str,Any]]) -> tuple[list[int],list[str]]:
        s=record['structured']; repo=s.get('repo') or {}; out=[];roles=[]
        if contexts:
            out.append(self.sid['<|repo_start|>'])
            out += _enc(self.tokenizer,f"\nrepo={repo.get('repo_path','')}\n")
            tree=list(repo.get('tree') or [])[:self.max_tree_paths]
            if tree: out += _enc(self.tokenizer,'tree:\n'+'\n'.join(str(x) for x in tree)+'\n')
            for ctx in contexts:
                role=str(ctx.get('role') or 'related'); roles.append(role)
                out.append(self.sid['<|file_start|>'])
                out += _enc(self.tokenizer,f"\nrole={role}\npath={ctx.get('path','')}\nsymbol={ctx.get('symbol','')}\n")
                out += _enc(self.tokenizer,str(ctx.get('text') or ''))
                out.append(self.sid['<|file_end|>'])
        return out,roles

    def _target_header(self,target):
        return [self.sid['<|file_start|>']] + _enc(self.tokenizer,f"\npath={target.get('path','')}\nsymbol={target.get('symbol','')}\n")

    def _code_causal(self,record,contexts):
        target=record['structured']['target']; prefix,roles=self._code_prefix_ids(record,contexts)
        header=self._target_header(target); target_ids=_enc(self.tokenizer,str(target['text']))
        tail=[self.sid['<|file_end|>']] + ([self.sid['<|repo_end|>']] if contexts else [])
        # BOS/EOS and structural controls are never truncated. If the validated base sample
        # lands a few tokens above the model context after online serialization, trim only
        # causal target payload; FIM targets are never truncated.
        payload_budget=(self.block_size+1)-2-len(prefix)-len(header)-len(tail)
        if payload_budget < 0:
            payload_budget=0
        if len(target_ids)>payload_budget:
            target_ids=target_ids[:payload_budget]
        body=prefix+header+target_ids+tail
        seq,lab=self._finish_labels(body,[],fim=False)
        return TransformOutput(seq,lab,'causal',0,roles)

    def _choose_span(self,record,data_epoch):
        spans=list(record['structured']['target'].get('fim_candidates') or [])
        if not spans: raise ValueError('structured FIM requested without span')
        preferred={'body','statement','return_statement','assignment','expression_statement','block','compound_statement'}
        spans.sort(key=lambda x:(0 if str(x.get('kind')) in preferred else 1,abs((int(x['end'])-int(x['start']))-512),int(x['start']),int(x['end'])))
        top=spans[:min(8,len(spans))]
        return top[_stable_u64(self.seed,data_epoch,int(record['sample_id']),'span')%len(top)]

    def _code_span_fim(self,record,mode,contexts,span):
        target=record['structured']['target']; text=str(target['text']);a=int(span['start']);b=int(span['end'])
        prefix_text=text[:a]; middle_text=text[a:b]; suffix_text=text[b:]
        ctx,roles=self._code_prefix_ids(record,contexts); header=self._target_header(target)
        p=[self.sid['<|fim_prefix|>']]+ctx+header+_enc(self.tokenizer,prefix_text)
        s=[self.sid['<|fim_suffix|>']]+_enc(self.tokenizer,suffix_text)+[self.sid['<|file_end|>']]
        if contexts:s.append(self.sid['<|repo_end|>'])
        prompt=p+s+[self.sid['<|fim_middle|>']]
        target_ids=_enc(self.tokenizer,middle_text)
        seq,lab=self._finish_labels(prompt,target_ids,fim=True)
        return TransformOutput(seq,lab,mode,0,roles)

    def _ordinary_fim(self,record,data_epoch):
        target=record['structured']['target']; ids=_enc(self.tokenizer,str(target['text']));n=len(ids)
        if n<16:return self._code_causal(record,[])
        min_mid=4; max_mid=max(min_mid,min(n-2,int(n*.5)))
        m=min_mid+_stable_u64(self.seed,data_epoch,int(record['sample_id']),'ordinary-len')%max(1,max_mid-min_mid+1)
        start=_stable_u64(self.seed,data_epoch,int(record['sample_id']),'ordinary-start')%max(1,n-m+1);end=start+m
        prompt=[self.sid['<|fim_prefix|>']]+self._target_header(target)+ids[:start]+[self.sid['<|fim_suffix|>']]+ids[end:]+[self.sid['<|file_end|>'],self.sid['<|fim_middle|>']]
        seq,lab=self._finish_labels(prompt,ids[start:end],fim=True)
        return TransformOutput(seq,lab,'ordinary_fim',0,[])

    def _encode_code_parts(self, record, contexts: Sequence[Mapping[str, Any]], extra_texts: Sequence[str]):
        """Batch-tokenize all code record segments in one GIL-releasing Rust call."""
        s = record['structured']
        repo = s.get('repo') or {}
        target = s['target']
        texts: list[str] = []
        has_tree = False
        if contexts:
            texts.append(f"\nrepo={repo.get('repo_path','')}\n")
            tree = list(repo.get('tree') or [])[:self.max_tree_paths]
            if tree:
                has_tree = True
                texts.append('tree:\n' + '\n'.join(str(x) for x in tree) + '\n')
            for ctx in contexts:
                role = str(ctx.get('role') or 'related')
                texts.append(f"\nrole={role}\npath={ctx.get('path','')}\nsymbol={ctx.get('symbol','')}\n")
                texts.append(str(ctx.get('text') or ''))
        texts.append(f"\npath={target.get('path','')}\nsymbol={target.get('symbol','')}\n")
        texts.extend(extra_texts)

        encoded = _enc_batch(self.tokenizer, texts)
        cursor = 0
        repo_header_ids: list[int] = []
        ctx_blocks: list[list[int]] = []
        ctx_roles: list[str] = []
        if contexts:
            repo_header_ids = [self.sid['<|repo_start|>']] + encoded[cursor]
            cursor += 1
            if has_tree:
                repo_header_ids = repo_header_ids + encoded[cursor]
                cursor += 1
            f_start = self.sid['<|file_start|>']
            f_end = self.sid['<|file_end|>']
            for ctx in contexts:
                ctx_roles.append(str(ctx.get('role') or 'related'))
                hdr_ids = encoded[cursor]
                body_ids = encoded[cursor + 1]
                cursor += 2
                ctx_blocks.append([f_start] + hdr_ids + body_ids + [f_end])
        target_header_ids = [self.sid['<|file_start|>']] + encoded[cursor]
        cursor += 1
        extra_ids = encoded[cursor:]
        return repo_header_ids, ctx_blocks, ctx_roles, target_header_ids, extra_ids

    def _code_causal_compacted(self, record, contexts: Sequence[Mapping[str, Any]]) -> TransformOutput:
        target = record['structured']['target']
        repo_hdr, ctx_blocks, ctx_roles, header, (target_ids,) = self._encode_code_parts(
            record, contexts, (str(target['text']),)
        )
        f_end = self.sid['<|file_end|>']
        r_end = self.sid['<|repo_end|>']
        # Compact contexts in O(1) without re-tokenizing if prefix+header+tail alone exceeds block_size+1.
        prefix_len = (len(repo_hdr) + sum(len(b) for b in ctx_blocks)) if ctx_blocks else 0
        while ctx_blocks and (2 + prefix_len + len(header) + 2) > self.block_size + 1:
            removed = ctx_blocks.pop()
            ctx_roles.pop()
            prefix_len = (prefix_len - len(removed)) if ctx_blocks else 0
        prefix: list[int] = []
        if ctx_blocks:
            prefix.extend(repo_hdr)
            for blk in ctx_blocks:
                prefix.extend(blk)
            tail = [f_end, r_end]
        else:
            tail = [f_end]
        payload_budget = max(0, (self.block_size + 1) - 2 - len(prefix) - len(header) - len(tail))
        if len(target_ids) > payload_budget:
            target_ids = target_ids[:payload_budget]
        body = prefix + header + target_ids + tail
        seq, lab = self._finish_labels(body, [], fim=False)
        return TransformOutput(seq, lab, 'causal', 0, ctx_roles)

    def _code_span_fim_compacted(self, record, mode: str, contexts: Sequence[Mapping[str, Any]], span) -> TransformOutput:
        target = record['structured']['target']
        text = str(target['text'])
        a = int(span['start'])
        b = int(span['end'])
        repo_hdr, ctx_blocks, ctx_roles, header, (pre_ids, mid_ids, suf_ids) = self._encode_code_parts(
            record, contexts, (text[:a], text[a:b], text[b:])
        )
        # Total length = BOS(1) + fim_prefix(1) + ctx + header + pre + fim_suffix(1) + suf + file_end(1) + [repo_end(1)] + fim_middle(1) + mid + EOS(1)
        base_len = 6 + len(header) + len(pre_ids) + len(suf_ids) + len(mid_ids)
        ctx_sum = sum(len(blk) for blk in ctx_blocks)
        while ctx_blocks and (base_len + len(repo_hdr) + ctx_sum + 1) > self.block_size + 1:
            removed = ctx_blocks.pop()
            ctx_roles.pop()
            ctx_sum -= len(removed)
        ctx_ids: list[int] = []
        if ctx_blocks:
            ctx_ids.extend(repo_hdr)
            for blk in ctx_blocks:
                ctx_ids.extend(blk)
        p = [self.sid['<|fim_prefix|>']] + ctx_ids + header + pre_ids
        s = [self.sid['<|fim_suffix|>']] + suf_ids + [self.sid['<|file_end|>']]
        if ctx_blocks:
            s.append(self.sid['<|repo_end|>'])
        prompt = p + s + [self.sid['<|fim_middle|>']]
        seq, lab = self._finish_labels(prompt, mid_ids, fim=True)
        return TransformOutput(seq, lab, mode, 0, ctx_roles)

    def _document(self,record,data_epoch,phase,mode_override):
        parts=list(record['structured']['parts']);texts=[str(x['text']) for x in parts];source=str(record['source'])
        mode=mode_override
        if mode is None:
            mode='math_fim' if source.startswith('math_') and self._gate(record,data_epoch,phase) and 'math_fim' in set(record.get('capabilities') or []) else 'causal'
        if mode=='math_fim':
            choices=[int(x) for x in record['structured'].get('fim_candidate_indices') or []]
            if not choices: mode='causal'
            else:
                idx=choices[_stable_u64(self.seed,data_epoch,int(record['sample_id']),'math-span')%len(choices)]
                pre='\n\n'.join(texts[:idx]);mid=texts[idx];suf='\n\n'.join(texts[idx+1:])
                pre_ids,suf_ids,mid_ids=_enc_batch(self.tokenizer,(pre,suf,mid))
                prompt=[self.sid['<|fim_prefix|>'],self.sid['<|document_start|>']]+pre_ids+[self.sid['<|fim_suffix|>']]+suf_ids+[self.sid['<|document_end|>'],self.sid['<|fim_middle|>']]
                seq,lab=self._finish_labels(prompt,mid_ids,fim=True)
                return TransformOutput(seq,lab,'math_fim',2,[])
        doc_ids=_enc(self.tokenizer,'\n\n'.join(texts))
        payload_budget=max(0,(self.block_size+1)-4)  # BOS + DOC_START + DOC_END + EOS
        if len(doc_ids)>payload_budget: doc_ids=doc_ids[:payload_budget]
        body=[self.sid['<|document_start|>']]+doc_ids+[self.sid['<|document_end|>']]
        seq,lab=self._finish_labels(body,[],fim=False)
        return TransformOutput(seq,lab,'causal',self.source_group(record),[])

    def transform(self,record:Mapping[str,Any],*,data_epoch:int,phase:int,mode_override:str|None=None) -> TransformOutput:
        # The full dataset was already validated; keep a cheap fail-closed check in the hot path.
        if record.get('schema')!=SBSTRUCT_SCHEMA or int(record.get('sample_id',-1))<0: raise ValueError('invalid SBSTRUCT1 record')
        if str(record.get('source'))!='code':
            out=self._document(record,data_epoch,phase,mode_override)
        else:
            mode=mode_override or self._choose_code_mode(record,data_epoch,phase)
            if mode=='causal':
                contexts=self._contexts(record,mode)
                out=self._code_causal_compacted(record,contexts)
            elif mode=='ordinary_fim':
                out=self._ordinary_fim(record,data_epoch)
            else:
                span=self._choose_span(record,data_epoch); contexts=self._contexts(record,mode)
                out=self._code_span_fim_compacted(record,mode,contexts,span)
        if len(out.ids)>self.block_size+1:
            # Structured render was capped at the same context length, but online control/BPE
            # boundaries can add a few tokens. Fail closed rather than silently truncating FIM.
            if out.mode!='causal':
                fallback=self.transform(record,data_epoch=data_epoch,phase=phase,mode_override='causal')
                if len(fallback.ids)<=self.block_size+1:return fallback
            raise RuntimeError(f'structured sample {record.get("sample_id")} exceeds block_size after context compaction: {len(out.ids)}>{self.block_size+1}')
        return out


class StructuredTrainpackIndex:
    def __init__(self, root: Path|str, *, expected_tokenizer_sha256: str|None=None):
        self.root=Path(root).expanduser().resolve()
        if not self.root.is_dir(): raise RuntimeError(f'structured data dir not found: {self.root}')
        pr=self.root/'processing_report.json'; vr=self.root/'structured_validation_report.json'
        if not pr.is_file() or not vr.is_file(): raise RuntimeError('structured data requires processing_report.json and structured_validation_report.json')
        self.processing=json.loads(pr.read_text(encoding='utf-8')); self.validation=json.loads(vr.read_text(encoding='utf-8'))
        if not self.processing.get('complete') or self.processing.get('schema')!=SBSTRUCT_SCHEMA or self.processing.get('fim_policy')!='online_training':
            raise RuntimeError('processing report is not a complete SBSTRUCT1 online-FIM dataset')
        if not self.validation.get('complete') or not self.validation.get('full_token_check') or self.validation.get('schema')!=SBSTRUCT_SCHEMA:
            raise RuntimeError('structured_validation_report must be complete with full_token_check=true')
        contract=(self.validation.get('tokenizer_contract') or {}).get('special_token_ids') or {}
        if {k:int(v) for k,v in contract.items()} != SBSTRUCT_SPECIAL_IDS:
            raise RuntimeError('structured validation tokenizer special-token contract mismatch')
        proc_sha=str((self.processing.get('tokenizer') or {}).get('sha256') or '')
        if expected_tokenizer_sha256 and proc_sha and proc_sha != str(expected_tokenizer_sha256):
            raise RuntimeError(f'structured dataset tokenizer SHA mismatch: report={proc_sha}, runtime={expected_tokenizer_sha256}')
        self.files=sorted(self.root.rglob('*.trainpack'))
        if not self.files: raise RuntimeError(f'no structured trainpack files under {self.root}')
        self.fds=[]; self.ptrs=[]; digest=hashlib.sha256(); total_bytes=0
        for fi,p in enumerate(self.files):
            st=p.stat(); total_bytes+=int(st.st_size); rel=str(p.relative_to(self.root))
            digest.update(rel.encode('utf-8','surrogateescape'));digest.update(b'\0');digest.update(str(st.st_size).encode());digest.update(b'\n')
            f=open(p,'rb',buffering=0); magic=f.read(len(SBSTRUCT_MAGIC))
            if magic!=SBSTRUCT_MAGIC: f.close(); raise RuntimeError(f'invalid SBSTRUCT1 magic: {p}: {magic!r}')
            while True:
                hdr=f.read(_SBSTRUCT_FRAME.size)
                if not hdr:break
                if len(hdr)!=_SBSTRUCT_FRAME.size: f.close();raise RuntimeError(f'truncated frame header: {p}')
                (n,)=_SBSTRUCT_FRAME.unpack(hdr)
                if n<=0: f.close();raise RuntimeError(f'invalid frame size {n}: {p}')
                off=f.tell(); end=off+n
                if end>st.st_size: f.close();raise RuntimeError(f'truncated frame payload: {p}')
                self.ptrs.append((fi,off,n)); f.seek(n,os.SEEK_CUR)
            self.fds.append(os.open(p,os.O_RDONLY));f.close()
        expected_records=int(self.validation.get('records',-1)); proc_records=int(self.processing.get('selected_samples',expected_records))
        if expected_records!=len(self.ptrs) or proc_records!=len(self.ptrs):
            self.close();raise RuntimeError(f'structured record count mismatch: index={len(self.ptrs)}, validation={expected_records}, processing={proc_records}')
        if int(self.validation.get('stored_base_tokens',-1)) != int(self.processing.get('selected_base_tokens',self.validation.get('stored_base_tokens',-2))):
            self.close();raise RuntimeError('structured base-token accounting mismatch between reports')
        self.manifest_sha256=digest.hexdigest(); self.total_bytes=total_bytes

    def __len__(self):return len(self.ptrs)
    def read(self,index:int):
        fi,off,n=self.ptrs[int(index)]; payload=os.pread(self.fds[fi],n,off)
        if len(payload)!=n: raise RuntimeError(f'short pread for structured record index {index}')
        row=msgpack.unpackb(payload,raw=False,strict_map_key=False)
        if row.get('schema')!=SBSTRUCT_SCHEMA: raise RuntimeError(f'bad structured schema at index {index}')
        return row
    def close(self):
        for fd in getattr(self,'fds',[]):
            try:os.close(fd)
            except OSError:pass
        self.fds=[]


class StructuredOnlinePacker:
    STATE_VERSION=1
    PIPELINE_ID='sbstruct1-online-fim-main-packer-v1'
    def __init__(self,tokenizer,block_size,data_root,*,micro_batch_size=1,num_workers=4,prefetch_factor=2,pin_memory=True,start_step=0,data_seed=42,
                 tokenizer_sha256=None,fim_loss_mode='full',fim_score_eos=True,curriculum_max_steps=500,curriculum_boundary_fracs=(.2,.5),
                 curriculum_fim_ratios=((.5,0,.25),(.75,0,.5),(1,0,1)),fim_debug_samples=0,logical_continuation=False):
        if not bool(getattr(tokenizer,'is_fast',False)): raise RuntimeError('structured online pipeline requires fast tokenizer')
        self.tokenizer=tokenizer; self.block_size=int(block_size);self.micro_batch_size=int(micro_batch_size);self.pin_memory=bool(pin_memory);self.logical_continuation=bool(logical_continuation)
        self.data_root=str(Path(data_root).expanduser().resolve());self.index=StructuredTrainpackIndex(self.data_root,expected_tokenizer_sha256=tokenizer_sha256)
        self.data_seed=int(data_seed);self.train_step=int(start_step);self.curriculum_max_steps=max(1,int(curriculum_max_steps));self.curriculum_boundary_fracs=tuple(float(x) for x in curriculum_boundary_fracs)
        self.curriculum_fim_ratios=[tuple(float(x) for x in r) for r in curriculum_fim_ratios]
        self.transformer=StructuredOnlineTransformer(tokenizer,block_size=self.block_size,seed=self.data_seed,fim_loss_mode=fim_loss_mode,fim_score_eos=fim_score_eos,phase_fim_ratios=self.curriculum_fim_ratios)
        self.tokens=array.array('q');self.labels=array.array('q');self.tasks=array.array('q')
        self.documents_consumed=0;self._perm_epoch=None;self._perm=None
        self.worker_count=max(1,int(num_workers));self.prefetch_factor=max(1,int(prefetch_factor));self._executor=ThreadPoolExecutor(max_workers=self.worker_count,thread_name_prefix='sbstruct')
        self._pending=deque();self._submit_doc=self.documents_consumed;self._pending_phase=self._curriculum_phase();self._closed=False
        self.last_batch_build_seconds=0.0;self.batches_emitted=0;self.fim_docs=0;self.normal_docs=0;self.short_docs=0
        self.source_tokens_total=[0,0,0];self.fim_by_source=[0,0,0];self.normal_by_source=[0,0,0];self.valid_tokens_total=0;self.total_label_tokens=0;self.fim_valid_tokens_total=0;self.normal_valid_tokens_total=0
        self.mode_docs=Counter();self.fim_debug_samples=int(fim_debug_samples)
        print(f'📦 SBSTRUCT1 online-FIM pipeline | records={len(self.index):,} files={len(self.index.files)} workers={self.worker_count} prefetch={self.prefetch_factor} exact_resume=1')

    def __iter__(self):return self
    def current_train_step(self):return int(self.train_step)
    def _curriculum_phase(self):
        b0=int(self.curriculum_max_steps*self.curriculum_boundary_fracs[0]);b1=int(self.curriculum_max_steps*self.curriculum_boundary_fracs[1])
        return 0 if self.train_step<b0 else 1 if self.train_step<b1 else 2
    def set_train_step(self,step):
        old=self._curriculum_phase();self.train_step=int(step);new=self._curriculum_phase()
        if new!=old:self._reset_prefetch()
    def current_weights_and_fim_ratios(self):
        # Source mix is frozen by the validated structured dataset; only FIM ratios follow r24 curriculum.
        return np.array([.20,.55,.25],dtype=np.float64),list(self.curriculum_fim_ratios[self._curriculum_phase()]),self._curriculum_phase()
    def curriculum_status_string(self):
        p=self._curriculum_phase();r=self.curriculum_fim_ratios[p]
        return f'SBSTRUCT fixed-mix | FIMP {p} code/web/math={r[0]:.2f}/{r[1]:.2f}/{r[2]:.2f}'
    def source_token_mix_string(self):
        total=sum(self.source_tokens_total)
        if total<=0:return 'TokMix n/a'
        return 'TokMix code/web/math '+'/'.join(f'{x/total:.2f}' for x in self.source_tokens_total)+' | TokCnt '+'/'.join(str(int(x)) for x in self.source_tokens_total)

    def _permutation(self,epoch:int):
        if self._perm_epoch!=epoch:
            arr=np.arange(len(self.index),dtype=np.int64);rng=np.random.Generator(np.random.PCG64(_stable_u64(self.data_seed,epoch,'perm')));rng.shuffle(arr)
            self._perm=arr;self._perm_epoch=epoch
        return self._perm
    def _logical_ref(self,doc_no:int):
        n=len(self.index);epoch=int(doc_no//n);pos=int(doc_no%n);return epoch,int(self._permutation(epoch)[pos])
    def _task(self,doc_no:int,phase:int):
        epoch,idx=self._logical_ref(doc_no);row=self.index.read(idx);out=self.transformer.transform(row,data_epoch=epoch,phase=phase);return doc_no,epoch,row,out
    def _reset_prefetch(self):
        for _,f in self._pending:f.cancel()
        self._pending.clear();self._submit_doc=self.documents_consumed;self._pending_phase=self._curriculum_phase()
    def _fill_prefetch(self):
        phase=self._curriculum_phase()
        if phase!=self._pending_phase:self._reset_prefetch();self._pending_phase=phase
        limit=self.worker_count*self.prefetch_factor
        while len(self._pending)<limit:
            doc=self._submit_doc;f=self._executor.submit(self._task,doc,phase);self._pending.append((doc,f));self._submit_doc+=1
    def _next_record(self):
        self._fill_prefetch();doc,f=self._pending.popleft();got_doc,epoch,row,out=f.result()
        if got_doc!=doc or doc!=self.documents_consumed:raise RuntimeError('structured prefetch ordering drift')
        self.documents_consumed+=1;self._fill_prefetch();return row,out

    def _append_record(self,row,out):
        # Never split a FIM objective across a model block. If alignment would split it,
        # deterministically demote this record to causal rather than padding or corrupting FIM.
        if len(self.tokens)>=self.block_size+1:
            raise RuntimeError('structured packer append invariant violated: current physical window is already full')
        room=(self.block_size+1)-len(self.tokens)
        if out.mode!='causal' and len(out.ids)>room and len(self.tokens)!=0:
            n=len(self.index);epoch=(self.documents_consumed-1)//n
            out=self.transformer.transform(row,data_epoch=epoch,phase=self._curriculum_phase(),mode_override='causal')
        if out.labels: out.labels[0]=-1
        group=out.source_group;self.source_tokens_total[group]+=len(out.ids);self.mode_docs[out.mode]+=1
        if out.mode=='causal':self.normal_docs+=1;self.normal_by_source[group]+=1;task=0
        else:self.fim_docs+=1;self.fim_by_source[group]+=1;task=1
        self.tokens.extend(out.ids);self.labels.extend(out.labels);self.tasks.extend(array.array('q',[task])*len(out.ids))
        if self.fim_debug_samples>0 and out.mode!='causal':
            self.fim_debug_samples-=1;print(f'🔎 structured FIM sample mode={out.mode} tokens={len(out.ids)} roles={out.context_roles[:4]}')

    def _one_sample(self):
        while len(self.tokens)<self.block_size+1:
            row,out=self._next_record();self._append_record(row,out)
        bs=self.block_size
        x=torch.frombuffer(memoryview(self.tokens)[:bs],dtype=torch.long).clone()
        y=torch.frombuffer(memoryview(self.labels)[1:bs+1],dtype=torch.long).clone()
        t_np=np.frombuffer(memoryview(self.tasks)[1:bs+1],dtype=np.int64)
        y_np=y.numpy()
        valid_mask=(y_np!=-1)
        valid=int(valid_mask.sum());fim=int((valid_mask&(t_np==1)).sum());normal=valid-fim
        advance=packed_lm_chunk_advance(self.block_size, continuous_history=self.logical_continuation)
        del self.tokens[:advance];del self.labels[:advance];del self.tasks[:advance]
        self.valid_tokens_total+=valid;self.total_label_tokens+=int(y.numel());self.fim_valid_tokens_total+=fim;self.normal_valid_tokens_total+=normal
        return x,y,valid,fim,normal
    def __next__(self):
        t0=time.perf_counter();rows=[self._one_sample() for _ in range(self.micro_batch_size)]
        x=torch.stack([r[0] for r in rows]);y=torch.stack([r[1] for r in rows]);valid=torch.tensor([r[2] for r in rows],dtype=torch.long);fim=torch.tensor([r[3] for r in rows],dtype=torch.long);normal=torch.tensor([r[4] for r in rows],dtype=torch.long)
        if self.pin_memory and torch.cuda.is_available():x=x.pin_memory();y=y.pin_memory()
        self.last_batch_build_seconds=time.perf_counter()-t0;self.batches_emitted+=1;return x,y,valid,fim,normal

    def state_dict(self):
        return {'version':self.STATE_VERSION,'pipeline_id':self.PIPELINE_ID,'exact_stream_state':True,'data_root':self.data_root,'manifest_sha256':self.index.manifest_sha256,
                'block_size':self.block_size,'logical_continuation':self.logical_continuation,'train_step':self.train_step,'data_seed':self.data_seed,'documents_consumed':self.documents_consumed,'token_buffer':list(self.tokens),'label_buffer':list(self.labels),'task_buffer':list(self.tasks),
                'counters':{'fim_docs':self.fim_docs,'normal_docs':self.normal_docs,'short_docs':self.short_docs,'fim_by_source':list(self.fim_by_source),'normal_by_source':list(self.normal_by_source),
                            'source_tokens_total':list(self.source_tokens_total),'valid_tokens_total':self.valid_tokens_total,'total_label_tokens':self.total_label_tokens,'fim_valid_tokens_total':self.fim_valid_tokens_total,'normal_valid_tokens_total':self.normal_valid_tokens_total,'mode_docs':dict(self.mode_docs)}}
    def load_state_dict(self,state):
        if int(state.get('version',-1))!=self.STATE_VERSION or state.get('pipeline_id')!=self.PIPELINE_ID:raise RuntimeError('checkpoint data state is not compatible with SBSTRUCT1 online-FIM pipeline')
        if str(state.get('data_root'))!=self.data_root or state.get('manifest_sha256')!=self.index.manifest_sha256:raise RuntimeError('structured dataset changed across resume')
        if int(state.get('block_size',-1))!=self.block_size:raise RuntimeError('structured data block size changed across resume')
        if bool(state.get('logical_continuation',False))!=self.logical_continuation:raise RuntimeError('structured data logical-continuation mode changed across resume')
        if int(state.get('data_seed',-1))!=self.data_seed:raise RuntimeError('structured data seed changed across resume')
        self.train_step=int(state['train_step']);self.documents_consumed=int(state['documents_consumed']);self.tokens=array.array('q',state.get('token_buffer',[]));self.labels=array.array('q',state.get('label_buffer',[]));self.tasks=array.array('q',state.get('task_buffer',[]))
        if not(len(self.tokens)==len(self.labels)==len(self.tasks)):raise RuntimeError('structured pack buffers misaligned in checkpoint')
        c=state.get('counters',{});self.fim_docs=int(c.get('fim_docs',0));self.normal_docs=int(c.get('normal_docs',0));self.short_docs=int(c.get('short_docs',0));self.fim_by_source=[int(x) for x in c.get('fim_by_source',[0,0,0])];self.normal_by_source=[int(x) for x in c.get('normal_by_source',[0,0,0])];self.source_tokens_total=[int(x) for x in c.get('source_tokens_total',[0,0,0])];self.valid_tokens_total=int(c.get('valid_tokens_total',0));self.total_label_tokens=int(c.get('total_label_tokens',0));self.fim_valid_tokens_total=int(c.get('fim_valid_tokens_total',0));self.normal_valid_tokens_total=int(c.get('normal_valid_tokens_total',0));self.mode_docs=Counter(c.get('mode_docs',{}));self._reset_prefetch()
        print(f'✅ SBSTRUCT1 data state restored exactly | docs={self.documents_consumed:,} buffer={len(self.tokens):,}')
    def close(self):
        if self._closed:return
        self._closed=True;self._reset_prefetch();self._executor.shutdown(wait=True,cancel_futures=True);self.index.close()
    def __del__(self):
        try:self.close()
        except Exception:pass


class LegacyMultiSourceDataset(IterableDataset):
    PIPELINE_ID = "RAW_MULTISOURCE_V1"

    def __init__(
        self,
        tokenizer,
        block_size,
        sources,
        weights,
        start_step=0,
        fim_enabled=False,
        fim_ratios=None,
        fim_token_ids=None,
        fim_min_tokens=512,
        fim_middle_min_frac=0.10,
        fim_middle_max_frac=0.40,
        fim_debug_samples=0,
        fim_loss_mode="middle_only",
        fim_score_eos=True,
        curriculum_enabled=False,
        curriculum_max_steps=500,
        curriculum_boundary_fracs=(0.20, 0.60),
        curriculum_weights=None,
        curriculum_fim_ratios=None,
    ):
        self.tokenizer = tokenizer
        self.block_size = int(block_size)
        self.base_weights = np.array(weights, dtype=np.float64) / sum(weights)
        self.weights = self.base_weights
        self.iterators = []
        self.source_paths = list(sources)
        self.source_epochs = [0 for _ in self.source_paths]
        self.source_items_consumed = [0 for _ in self.source_paths]
        self.shuffle_seed_offset = int(start_step)
        self.token_buffer = [array.array("q") for _ in self.source_paths]
        self.label_buffer = [array.array("q") for _ in self.source_paths]
        self.task_buffer = [array.array("q") for _ in self.source_paths]
        self._prefetch_stop: threading.Event | None = None
        self._prefetch_queues: list[queue.Queue] | None = None
        self._prefetch_threads: list[threading.Thread] = []

        self.fim_enabled = bool(fim_enabled)
        self.fim_ratios = list(fim_ratios or [0.0 for _ in sources])
        if len(self.fim_ratios) != len(sources):
            raise ValueError(f"fim_ratios length {len(self.fim_ratios)} must match sources length {len(sources)}")
        self.fim_token_ids = fim_token_ids or {}
        self.fim_min_tokens = int(fim_min_tokens)
        self.fim_middle_min_frac = float(fim_middle_min_frac)
        self.fim_middle_max_frac = float(fim_middle_max_frac)
        self.fim_debug_samples = int(fim_debug_samples)
        self.fim_loss_mode = str(fim_loss_mode).lower()
        if self.fim_loss_mode not in ("full", "middle_only"):
            raise ValueError(f"FIM_LOSS_MODE must be full|middle_only, got {self.fim_loss_mode!r}")
        self.fim_score_eos = bool(fim_score_eos)
        self.last_batch_build_seconds = 0.0

        self.curriculum_enabled = bool(curriculum_enabled)
        self.curriculum_max_steps = max(1, int(curriculum_max_steps))
        self.curriculum_boundary_fracs = tuple(float(x) for x in curriculum_boundary_fracs)
        self.curriculum_weights = curriculum_weights
        self.curriculum_fim_ratios = curriculum_fim_ratios
        self.train_step = int(start_step)
        self._shared_train_step = mp.Value("q", int(start_step), lock=False)
        self._worker_id = 0
        self._num_workers = 1
        if self.curriculum_enabled:
            if self.curriculum_weights is None or self.curriculum_fim_ratios is None:
                raise ValueError("Curriculum enabled but weights/fim ratios were not provided")
            if len(self.curriculum_weights) != 3 or len(self.curriculum_fim_ratios) != 3:
                raise ValueError("Curriculum expects exactly 3 phases")
            self.curriculum_weights = [np.array(w, dtype=np.float64) / sum(w) for w in self.curriculum_weights]
            self.curriculum_fim_ratios = [list(r) for r in self.curriculum_fim_ratios]
            print("📚 Curriculum enabled:")
            for pi in range(3):
                print(
                    f"   phase{pi}: weights="
                    + "/".join(f"{x:.2f}" for x in self.curriculum_weights[pi])
                    + " | fim="
                    + "/".join(f"{x:.2f}" for x in self.curriculum_fim_ratios[pi])
                )

        # Runtime counters. With multi-worker DataLoader these are worker-local;
        # optimizer-step logging uses returned valid-token counts for accurate totals.
        self.fim_docs = 0
        self.normal_docs = 0
        self.short_docs = 0
        self.fim_by_source = [0 for _ in sources]
        self.normal_by_source = [0 for _ in sources]
        self.source_tokens_total = [0 for _ in sources]
        self.valid_tokens_total = 0
        self.total_label_tokens = 0
        self.fim_valid_tokens_total = 0
        self.normal_valid_tokens_total = 0

        if self.fim_enabled:
            required = ["prefix", "suffix", "middle"]
            missing = [k for k in required if k not in self.fim_token_ids]
            if missing:
                raise ValueError(f"FIM enabled but token ids missing: {missing}")
            print(
                "🧩 FIM enabled | ratios="
                + ", ".join(f"src{i}:{r:.2f}" for i, r in enumerate(self.fim_ratios))
                + f" | min_tokens={self.fim_min_tokens} | middle_frac=[{self.fim_middle_min_frac:.2f}, {self.fim_middle_max_frac:.2f}]"
                + f" | loss_mode={self.fim_loss_mode} | score_eos={self.fim_score_eos}"
            )
        else:
            print("🧩 FIM disabled; dataset uses standard causal chunks.")

        print(
            f"📦 Data packing enabled: documents are BOS/EOS-delimited and packed into exact "
            f"{self.block_size}-token chunks; low LossTokRatio means label masking, not padding."
        )

        for source_idx, path in enumerate(self.source_paths):
            print(f"🔗 Connecting to source: {path}")
            try:
                self.iterators.append(self._make_source_iterator(source_idx))
            except Exception as e:
                print(f"❌ Failed to load {path}: {e}")
                raise e

    def _source_seed(self, source_idx, worker_id=0):
        return (
            42
            + int(self.shuffle_seed_offset)
            + int(source_idx) * 1009
            + int(worker_id) * 1000003
            + int(self.source_epochs[source_idx]) * max(1, int(getattr(self, "_num_workers", 1)))
        )

    def _make_source_iterator(self, source_idx, skip_items=0, worker_id=0, num_workers=1, seed_override=None):
        import glob as _glob

        path = self.source_paths[source_idx]
        zst_files = sorted(_glob.glob(os.path.join(path, "*.zst")))
        if zst_files:
            return self._make_zst_iterator(
                zst_files,
                source_idx,
                skip_items=skip_items,
                worker_id=worker_id,
                num_workers=num_workers,
                seed_override=seed_override,
            )
        ds = load_dataset("parquet", data_files={"train": f"{path}/*.parquet"},
                          split="train", streaming=True)
        num_workers = max(1, int(num_workers))
        worker_id = int(worker_id)
        if num_workers > 1:
            ds = ds.shard(num_shards=num_workers, index=worker_id)
        seed = self._source_seed(source_idx, worker_id=worker_id) if seed_override is None else int(seed_override)
        ds = ds.shuffle(seed=seed, buffer_size=8192)
        skip_items = int(skip_items)
        if skip_items > 0:
            ds = ds.skip(skip_items)
        return iter(ds)

    def _make_zst_iterator(self, zst_files, source_idx, skip_items=0, worker_id=0, num_workers=1, seed_override=None):
        import io as _io
        import random as _random

        import zstandard as _zstd

        num_workers = max(1, int(num_workers))
        worker_id = int(worker_id)
        files = list(zst_files)
        if num_workers > 1:
            files = files[worker_id::num_workers]
        seed = self._source_seed(source_idx, worker_id=worker_id) if seed_override is None else int(seed_override)
        _random.Random(seed).shuffle(files)
        skipped = 0
        for zst_path in files:
            with open(zst_path, "rb") as handle:
                text_stream = _io.TextIOWrapper(
                    _zstd.ZstdDecompressor().stream_reader(handle), encoding="utf-8", errors="replace"
                )
                for line in text_stream:
                    line = line.strip()
                    if not line:
                        continue
                    if skipped < skip_items:
                        skipped += 1
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(item, dict):
                        continue
                    yield item

    @property
    def documents_consumed(self):
        return int(self.fim_docs) + int(self.normal_docs)

    @property
    def mode_docs(self):
        return {0: int(self.normal_docs), 1: int(self.fim_docs)}

    def _stop_source_prefetchers(self):
        stop = getattr(self, "_prefetch_stop", None)
        if stop is not None:
            stop.set()
        queues = getattr(self, "_prefetch_queues", None)
        if queues:
            for q in queues:
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
        for thread in getattr(self, "_prefetch_threads", []):
            if thread.is_alive():
                thread.join(timeout=2.0)
        self._prefetch_stop = None
        self._prefetch_queues = None
        self._prefetch_threads = []

    def _start_source_prefetchers(self):
        self._stop_source_prefetchers()
        stop = threading.Event()
        queues: list[queue.Queue] = [queue.Queue(maxsize=32) for _ in self.source_paths]
        threads: list[threading.Thread] = []

        def _worker(src_idx: int, it_obj, start_epoch: int, out_q: queue.Queue):
            local_it = it_obj
            local_epoch = int(start_epoch)
            batch_texts: list[str] = []
            batch_slots: list[str] = []

            def _put_event(ev):
                while not stop.is_set():
                    try:
                        out_q.put(ev, timeout=0.1)
                        return True
                    except queue.Full:
                        continue
                return False

            def _flush():
                nonlocal batch_texts, batch_slots
                if not batch_slots:
                    return True
                enc_list = _enc_batch(self.tokenizer, batch_texts) if batch_texts else []
                enc_i = 0
                for kind in batch_slots:
                    if kind == "EMPTY":
                        if not _put_event(("EMPTY", None)):
                            return False
                    else:
                        if not _put_event(("ITEM", enc_list[enc_i])):
                            return False
                        enc_i += 1
                batch_texts = []
                batch_slots = []
                return True

            while not stop.is_set():
                try:
                    item = next(local_it)
                except StopIteration:
                    if not _flush():
                        return
                    if not _put_event(("EXHAUSTED", None)):
                        return
                    local_epoch += 1
                    saved_epoch = self.source_epochs[src_idx]
                    # Build next-epoch iterator using deterministic epoch seed without
                    # mutating main-thread self.source_epochs ahead of consumption.
                    seed_override = (
                        42
                        + int(self.shuffle_seed_offset)
                        + int(src_idx) * 1009
                        + int(local_epoch)
                    )
                    local_it = self._make_source_iterator(
                        src_idx,
                        skip_items=0,
                        worker_id=0,
                        num_workers=1,
                        seed_override=seed_override,
                    )
                    _ = saved_epoch
                    continue
                except Exception as exc:
                    _put_event(("ERROR", exc))
                    return
                text = item.get("text", item.get("content", ""))
                if not text:
                    batch_slots.append("EMPTY")
                else:
                    batch_slots.append("ITEM")
                    batch_texts.append(text)
                if len(batch_slots) >= 8 or out_q.empty():
                    if not _flush():
                        return

        for src_idx in range(len(self.source_paths)):
            t = threading.Thread(
                target=_worker,
                args=(src_idx, self.iterators[src_idx], self.source_epochs[src_idx], queues[src_idx]),
                name=f"rawsrc-{src_idx}",
                daemon=True,
            )
            t.start()
            threads.append(t)
        self._prefetch_stop = stop
        self._prefetch_queues = queues
        self._prefetch_threads = threads

    def close(self):
        self._stop_source_prefetchers()
        self.iterators = []

    def __del__(self):
        try:
            self._stop_source_prefetchers()
        except Exception:
            pass

    def state_dict(self):
        return {
            "version": 1,
            "source_paths": list(self.source_paths),            "train_step": int(self.current_train_step()),
            "dataloader_num_workers": int(getattr(self, "_main_dataloader_num_workers", 0)),
            "exact_stream_state": int(getattr(self, "_main_dataloader_num_workers", 0)) <= 0,
            "source_epochs": [int(x) for x in self.source_epochs],
            "source_items_consumed": [int(x) for x in self.source_items_consumed],
            "shuffle_seed_offset": int(self.shuffle_seed_offset),
            "token_buffer": [list(x) for x in self.token_buffer],
            "label_buffer": [list(x) for x in self.label_buffer],
            "task_buffer": [list(x) for x in self.task_buffer],
            "fim_debug_samples": int(self.fim_debug_samples),
            "counters": {
                "fim_docs": int(self.fim_docs),
                "normal_docs": int(self.normal_docs),
                "short_docs": int(self.short_docs),
                "fim_by_source": [int(x) for x in self.fim_by_source],
                "normal_by_source": [int(x) for x in self.normal_by_source],
                "source_tokens_total": [int(x) for x in self.source_tokens_total],
                "valid_tokens_total": int(self.valid_tokens_total),
                "total_label_tokens": int(self.total_label_tokens),
                "fim_valid_tokens_total": int(self.fim_valid_tokens_total),
                "normal_valid_tokens_total": int(self.normal_valid_tokens_total),
            },
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise RuntimeError("Dataset state must be a dict")
        saved_paths = state.get("source_paths")
        if saved_paths is not None and list(saved_paths) != self.source_paths:
            raise RuntimeError(
                "Checkpoint data sources do not match current data sources; exact resume would be invalid."
            )
        if not bool(state.get("exact_stream_state", True)):
            print(
                "⚠️ Dataset checkpoint was saved with multi-worker loading; "
                "model/optimizer resume is exact, but stream position is approximate."
            )

        n_sources = len(self.source_paths)

        def require_list(name, default):
            values = list(state.get(name, default))
            if len(values) != n_sources:
                raise RuntimeError(f"Dataset state {name} length {len(values)} != {n_sources}")
            return values

        self._stop_source_prefetchers()
        self.set_train_step(int(state.get("train_step", self.train_step)))
        self.shuffle_seed_offset = int(state.get("shuffle_seed_offset", self.shuffle_seed_offset))
        self.source_epochs = [int(x) for x in require_list("source_epochs", self.source_epochs)]
        self.source_items_consumed = [int(x) for x in require_list("source_items_consumed", self.source_items_consumed)]
        self.token_buffer = [array.array("q", x) for x in require_list("token_buffer", self.token_buffer)]
        self.label_buffer = [array.array("q", x) for x in require_list("label_buffer", self.label_buffer)]
        self.task_buffer = [array.array("q", x) for x in require_list("task_buffer", self.task_buffer)]
        self.fim_debug_samples = int(state.get("fim_debug_samples", self.fim_debug_samples))

        counters = state.get("counters", {})
        self.fim_docs = int(counters.get("fim_docs", self.fim_docs))
        self.normal_docs = int(counters.get("normal_docs", self.normal_docs))
        self.short_docs = int(counters.get("short_docs", self.short_docs))
        self.fim_by_source = [int(x) for x in require_list("fim_by_source", counters.get("fim_by_source", self.fim_by_source))]
        self.normal_by_source = [int(x) for x in require_list("normal_by_source", counters.get("normal_by_source", self.normal_by_source))]
        self.source_tokens_total = [int(x) for x in require_list("source_tokens_total", counters.get("source_tokens_total", self.source_tokens_total))]
        self.valid_tokens_total = int(counters.get("valid_tokens_total", self.valid_tokens_total))
        self.total_label_tokens = int(counters.get("total_label_tokens", self.total_label_tokens))
        self.fim_valid_tokens_total = int(counters.get("fim_valid_tokens_total", self.fim_valid_tokens_total))
        self.normal_valid_tokens_total = int(counters.get("normal_valid_tokens_total", self.normal_valid_tokens_total))

        self.iterators = [
            self._make_source_iterator(source_idx, skip_items=self.source_items_consumed[source_idx])
            for source_idx in range(n_sources)
        ]
        print(
            "Dataset resume state restored | "
            + ", ".join(
                f"src{i}:epoch={self.source_epochs[i]},skip={self.source_items_consumed[i]},buf={len(self.token_buffer[i])}"
                for i in range(n_sources)
            )
        )

    def current_train_step(self):
        shared = getattr(self, "_shared_train_step", None)
        if shared is not None:
            try:
                return int(shared.value)
            except Exception:
                pass
        return int(self.train_step)

    def set_train_step(self, step):
        step = int(step)
        self.train_step = step
        shared = getattr(self, "_shared_train_step", None)
        if shared is not None:
            try:
                shared.value = step
            except Exception:
                pass

    def _curriculum_phase(self):
        if not self.curriculum_enabled:
            return -1
        b0 = int(self.curriculum_max_steps * self.curriculum_boundary_fracs[0])
        b1 = int(self.curriculum_max_steps * self.curriculum_boundary_fracs[1])
        step = self.current_train_step()
        if step < b0:
            return 0
        if step < b1:
            return 1
        return 2

    def current_weights_and_fim_ratios(self):
        phase = self._curriculum_phase()
        if phase < 0:
            return self.base_weights, self.fim_ratios, phase
        return self.curriculum_weights[phase], self.curriculum_fim_ratios[phase], phase

    def curriculum_status_string(self):
        weights, fim_ratios, phase = self.current_weights_and_fim_ratios()
        if phase < 0:
            return "CurrP off"
        w = "/".join(f"{x:.2f}" for x in weights)
        f = "/".join(f"{x:.2f}" for x in fim_ratios)
        return f"CurrP {phase} | W {w} | FIMR {f}"

    def source_token_mix_string(self):
        total = sum(self.source_tokens_total)
        if total <= 0:
            return "TokMix n/a"
        mix = "/".join(f"{x / total:.2f}" for x in self.source_tokens_total)
        counts = "/".join(str(int(x)) for x in self.source_tokens_total)
        return f"TokMix {mix} | TokCnt {counts}"

    def _normal_sequence_and_labels(self, enc):
        seq = [self.tokenizer.bos_token_id] + enc + [self.tokenizer.eos_token_id]
        # Mask BOS so packed documents do not supervise EOS_docA -> BOS_docB.
        labels = [-1] + list(enc) + [self.tokenizer.eos_token_id]
        self.normal_docs += 1
        return seq, labels, 0

    def _fallback_normal(self, source_idx, enc):
        self.normal_by_source[source_idx] += 1
        return self._normal_sequence_and_labels(enc)

    def _maybe_make_fim_sequence_and_labels(self, source_idx, enc):
        """Return (token sequence, per-token label sequence, task_id).

        seq format:
            BOS FIM_PREFIX prefix FIM_SUFFIX suffix FIM_MIDDLE middle EOS

        label sequence is aligned to seq. During chunking we return:
            X = seq[:-1]
            Y = labels[1:]

        For FIM_LOSS_MODE=full:
            all tokens after BOS in the rearranged FIM sequence are supervised.
        For FIM_LOSS_MODE=middle_only:
            labels before the first middle token are -1.
            labels for middle tokens are their token ids.
            EOS after middle is supervised if FIM_SCORE_EOS=1.
        """
        _, current_fim_ratios, _ = self.current_weights_and_fim_ratios()
        ratio = current_fim_ratios[source_idx] if self.fim_enabled else 0.0
        if ratio <= 0.0 or np.random.random() >= ratio:
            return self._fallback_normal(source_idx, enc)

        n_orig = len(enc)
        if n_orig < self.fim_min_tokens:
            self.short_docs += 1
            return self._fallback_normal(source_idx, enc)

        # Keep one FIM sample within block_size + 1 total tokens:
        # BOS + 3 FIM markers + content + EOS <= block_size + 1.
        max_content_len = max(16, self.block_size - 4)
        if n_orig > max_content_len:
            start_win = np.random.randint(0, n_orig - max_content_len + 1)
            content = enc[start_win:start_win + max_content_len]
        else:
            content = enc

        n = len(content)
        if n < max(self.fim_min_tokens, 8):
            self.short_docs += 1
            return self._fallback_normal(source_idx, enc)

        max_mid = min(n - 2, max(8, int(n * self.fim_middle_max_frac)))
        min_mid = min(max_mid, max(8, int(n * self.fim_middle_min_frac)))
        if max_mid < 1 or n - min_mid <= 1:
            self.short_docs += 1
            return self._fallback_normal(source_idx, enc)

        middle_len = int(np.random.randint(min_mid, max_mid + 1))
        if n - middle_len <= 1:
            self.short_docs += 1
            return self._fallback_normal(source_idx, enc)

        # Keep prefix and suffix non-empty to actually train infilling.
        start = int(np.random.randint(1, n - middle_len))
        prefix = content[:start]
        middle = content[start:start + middle_len]
        suffix = content[start + middle_len:]

        prompt = (
            [self.tokenizer.bos_token_id, self.fim_token_ids["prefix"]]
            + prefix
            + [self.fim_token_ids["suffix"]]
            + suffix
            + [self.fim_token_ids["middle"]]
        )
        target = middle + [self.tokenizer.eos_token_id]
        seq = prompt + target

        if self.fim_loss_mode == "middle_only":
            labels = [-1] * len(prompt) + list(target)
            if not self.fim_score_eos:
                labels[-1] = -1
        else:
            labels = list(seq)

        assert len(seq) == len(labels), "Internal FIM label alignment bug"

        self.fim_docs += 1
        self.fim_by_source[source_idx] += 1

        if self.fim_debug_samples > 0:
            self.fim_debug_samples -= 1
            valid = sum(1 for x in labels[1:] if x != -1)
            total = max(1, len(labels) - 1)
            print("\n🔎 FIM decoded sample preview:")
            print(f"   loss_mode={self.fim_loss_mode} | valid_labels={valid}/{total} ({valid/total:.1%}) | prefix={len(prefix)} suffix={len(suffix)} middle={len(middle)}")
            print(self.tokenizer.decode(seq[:min(len(seq), 768)], skip_special_tokens=False)[:2000])
            print("🔎 End FIM sample preview\n")

        return seq, labels, 1

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            self._worker_id = int(worker_info.id)
            self._num_workers = int(worker_info.num_workers)
            worker_seed = (
                12345
                + int(self.shuffle_seed_offset) * 9973
                + self._worker_id * 1000003
            ) % (2**32)
            np.random.seed(worker_seed)
            self.source_epochs = [0 for _ in self.source_paths]
            self.source_items_consumed = [0 for _ in self.source_paths]
            self.token_buffer = [array.array("q") for _ in self.source_paths]
            self.label_buffer = [array.array("q") for _ in self.source_paths]
            self.task_buffer = [array.array("q") for _ in self.source_paths]
            self.iterators = [
                self._make_source_iterator(
                    source_idx,
                    worker_id=self._worker_id,
                    num_workers=self._num_workers,
                )
                for source_idx in range(len(self.source_paths))
            ]
            use_prefetch = False
        else:
            self._worker_id = 0
            self._num_workers = 1
            self._start_source_prefetchers()
            use_prefetch = True

        bs = self.block_size
        while True:
            current_weights, _, _ = self.current_weights_and_fim_ratios()
            idx = int(np.random.choice(len(self.source_paths), p=current_weights))
            if use_prefetch:
                assert self._prefetch_queues is not None
                ev_kind, ev_payload = self._prefetch_queues[idx].get()
                if ev_kind == "ERROR":
                    raise ev_payload
                if ev_kind == "EXHAUSTED":
                    print(f"⚠️ Source {self.source_paths[idx]} exhausted. Auto-reloading...")
                    self.source_epochs[idx] += 1
                    self.source_items_consumed[idx] = 0
                    continue
                self.source_items_consumed[idx] += 1
                if ev_kind == "EMPTY":
                    continue
                enc = ev_payload
            else:
                try:
                    item = next(self.iterators[idx])
                except StopIteration:
                    print(f"⚠️ Source {self.source_paths[idx]} exhausted. Auto-reloading...")
                    self.source_epochs[idx] += 1
                    self.source_items_consumed[idx] = 0
                    self.iterators[idx] = self._make_source_iterator(
                        idx,
                        worker_id=getattr(self, "_worker_id", 0),
                        num_workers=getattr(self, "_num_workers", 1),
                    )
                    continue
                self.source_items_consumed[idx] += 1
                text = item.get('text', item.get('content', ''))
                if not text:
                    continue
                enc = _enc(self.tokenizer, text)

            token_ids, label_ids, task_id = self._maybe_make_fim_sequence_and_labels(idx, enc)
            if label_ids:
                label_ids[0] = -1
            self.source_tokens_total[idx] += len(token_ids)

            self.token_buffer[idx].extend(token_ids)
            self.label_buffer[idx].extend(label_ids)
            self.task_buffer[idx].extend(array.array("q", [task_id]) * len(token_ids))

            while len(self.token_buffer[idx]) >= bs + 1:
                x = torch.frombuffer(memoryview(self.token_buffer[idx])[:bs], dtype=torch.long).clone()
                y = torch.frombuffer(memoryview(self.label_buffer[idx])[1:bs + 1], dtype=torch.long).clone()
                t_np = np.frombuffer(memoryview(self.task_buffer[idx])[1:bs + 1], dtype=np.int64)
                y_np = y.numpy()
                valid_mask = (y_np != -1)
                valid_n = int(valid_mask.sum())
                fim_n = int((valid_mask & (t_np == 1)).sum())
                normal_n = valid_n - fim_n
                del self.token_buffer[idx][:bs + 1]
                del self.label_buffer[idx][:bs + 1]
                del self.task_buffer[idx][:bs + 1]

                valid_count = torch.tensor(valid_n, dtype=torch.long)
                fim_valid_count = torch.tensor(fim_n, dtype=torch.long)
                normal_valid_count = torch.tensor(normal_n, dtype=torch.long)

                self.valid_tokens_total += valid_n
                self.total_label_tokens += int(y.numel())
                self.fim_valid_tokens_total += fim_n
                self.normal_valid_tokens_total += normal_n

                yield x, y, valid_count, fim_valid_count, normal_valid_count

# ---------------------------------------------------------------------------
# Long-train data plane: stateless Parquet workers + main-process packer
# ---------------------------------------------------------------------------
# Worker threads own no sampling/curriculum/FIM/packing state.  A worker task is
# a pure function of (manifest, epoch, row-group, row-order, start-position,
# tokenizer backend).  Prefetched task output is scratch and is intentionally
# absent from checkpoints: after a crash it is regenerated from the committed
# main-process cursor below.

import concurrent.futures as _data_futures
import math as _data_math
# ===========================================================================
# Part 5: 主程序 (Full MLA + tied embeddings + fused/cut CE + Muon/Lion8bit + curriculum FIM)
# ===========================================================================

def get_lr(it, max_steps, learning_rate=1e-4, min_lr=1e-5, warmup_steps=50):
    """Simple warmup + cosine decay schedule for the fixed MLA recipe."""
    if max_steps <= 0:
        return learning_rate

    warmup_steps = max(1, min(warmup_steps, max_steps))

    if it < warmup_steps:
        return learning_rate * (it + 1) / warmup_steps

    if it >= max_steps:
        return min_lr

    decay_steps = max(1, max_steps - warmup_steps)
    decay_ratio = min(1.0, (it - warmup_steps) / decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

def resolve_model_dtype(name, device):
    """Return the parameter dtype for model main weights."""
    name = str(name).lower().strip()
    if name in ("bf16", "bfloat16"):
        if not str(device).startswith("cuda"):
            raise RuntimeError("MODEL_DTYPE=bf16 is only supported for CUDA training in this script")
        return torch.bfloat16, "bf16"
    if name in ("fp32", "float32", "float"):
        return torch.float32, "fp32"
    raise RuntimeError("MODEL_DTYPE must be one of: bf16, bfloat16, fp32, float32")

LONGTRAIN_CHECKPOINT_SCHEMA = 3
LONGTRAIN_BACKEND_STATE_SCHEMA = 2
_LONGTRAIN_STOP_REQUESTED = False
_LONGTRAIN_STOP_SIGNAL = None


def _longtrain_module_expected_slots(module):
    if isinstance(module, SM120ReleaseTrunkFP4MLP):
        return {"fc2_input", "fc2_grad", "fc1_grad"}
    if isinstance(module, SM120ReleaseKDAQKVFP4Linear):
        return {"input", "output_grad"}
    if isinstance(module, SM120ReleaseKDAOFP4Linear):
        return {"input", "output_grad"}
    return set()


def _longtrain_fp4_module_state(module):
    # Runtime FP4 state is restored lazily after resume: stage_sm120_fp4_training_state()
    # first stores it in _longtrain_pending_runtime_state, then each quantization slot
    # materializes only when that slot is used again.  A terminal resume (for example
    # loading step=500 with max_steps=500) performs no further forward/backward, so the
    # live _quant_buffers may legitimately still be empty when final.pt is written.
    # Merge live state with any untouched pending state so checkpoint -> load ->
    # checkpoint is lossless even without executing another microbatch.
    slots = {}
    for slot, buffers in module._quant_buffers.items():
        slots[slot] = {
            "row_amax": buffers.row_amax.detach().cpu().clone(),
            "column_amax": buffers.column_amax.detach().cpu().clone(),
            "row_amax_next": buffers.row_amax_next.detach().cpu().clone(),
            "column_amax_next": buffers.column_amax_next.detach().cpu().clone(),
            "delayed_initialized": bool(module._delayed_initialized.get(slot, False)),
        }

    pending = getattr(module, "_longtrain_pending_runtime_state", None)
    pending_slots = pending.get("slots", {}) if isinstance(pending, dict) else {}
    for slot, saved in pending_slots.items():
        if slot in slots:
            continue
        slots[slot] = {
            "row_amax": saved["row_amax"].detach().cpu().clone(),
            "column_amax": saved["column_amax"].detach().cpu().clone(),
            "row_amax_next": saved["row_amax_next"].detach().cpu().clone(),
            "column_amax_next": saved["column_amax_next"].detach().cpu().clone(),
            "delayed_initialized": bool(saved.get("delayed_initialized", False)),
        }

    expected_slots = _longtrain_module_expected_slots(module)
    if expected_slots and set(slots) != expected_slots:
        raise RuntimeError(
            f"long-train FP4 checkpoint expected slots={sorted(expected_slots)}, "
            f"got={sorted(slots)} for {type(module).__name__}"
        )

    sr_offsets = {
        slot: tensor.detach().cpu().clone()
        for slot, tensor in module._sr_offset_tensors.items()
    }
    pending_sr_offsets = pending.get("sr_offsets", {}) if isinstance(pending, dict) else {}
    for slot, tensor in pending_sr_offsets.items():
        if slot not in sr_offsets:
            sr_offsets[slot] = tensor.detach().cpu().clone()

    return {
        "class": type(module).__name__,
        "slots": slots,
        "sr_offsets": sr_offsets,
    }


@torch.no_grad()
def capture_sm120_fp4_training_state(model: nn.Module) -> dict[str, Any]:
    """Persist numerical FP4 state needed to continue the next optimizer step exactly.

    Packed activation/gradient data and cached quantized weights are intentionally
    excluded: they are scratch and are fully consumed at an optimizer-step boundary.
    Delayed amax and stochastic-rounding offsets are persistent numerical state.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    found = {
        name: module
        for name, module in model.named_modules()
        if isinstance(
            module,
            (SM120ReleaseTrunkFP4MLP, SM120ReleaseKDAQKVFP4Linear, SM120ReleaseKDAOFP4Linear),
        )
    }
    expected_count = (_EXPECTED_TRUNK_LAYERS + _EXPECTED_KDA_QKV_LAYERS + _EXPECTED_KDA_O_LAYERS) * int(getattr(model.config, "loop_steps", 1))
    if len(found) != expected_count:
        raise RuntimeError(
            f"long-train FP4 checkpoint expected {expected_count} owners, found {len(found)}"
        )
    return {
        "schema": "sm120_fp4_training_state_v1",
        "modules": {name: _longtrain_fp4_module_state(module) for name, module in found.items()},
    }


@torch.no_grad()
def stage_sm120_fp4_training_state(model: nn.Module, state: dict[str, Any]) -> int:
    if not isinstance(state, dict) or state.get("schema") != "sm120_fp4_training_state_v1":
        raise RuntimeError("unsupported or missing long-train FP4 runtime-state schema")
    saved = state.get("modules")
    if not isinstance(saved, dict):
        raise RuntimeError("long-train FP4 runtime state has no module map")
    found = {
        name: module
        for name, module in model.named_modules()
        if isinstance(
            module,
            (SM120ReleaseTrunkFP4MLP, SM120ReleaseKDAQKVFP4Linear, SM120ReleaseKDAOFP4Linear),
        )
    }
    if set(saved) != set(found):
        raise RuntimeError(
            "long-train FP4 runtime-state scope mismatch: "
            f"missing={sorted(set(found) - set(saved))[:8]} "
            f"unexpected={sorted(set(saved) - set(found))[:8]}"
        )
    for name, module in found.items():
        module_state = saved[name]
        if module_state.get("class") != type(module).__name__:
            raise RuntimeError(
                f"long-train FP4 class mismatch at {name}: "
                f"{module_state.get('class')!r} != {type(module).__name__!r}"
            )
        expected_slots = _longtrain_module_expected_slots(module)
        if set(module_state.get("slots", {})) != expected_slots:
            raise RuntimeError(
                f"long-train FP4 slot mismatch at {name}: "
                f"{sorted(module_state.get('slots', {}))} != {sorted(expected_slots)}"
            )
        module._longtrain_pending_runtime_state = module_state
        # Diagnostic counters are session-local.  The SR *numerical* offset is
        # restored lazily with each slot, while audit baselines start at that
        # restored value so the next-step delta remains exact.
        if isinstance(module, SM120ReleaseTrunkFP4MLP):
            module._r20_quantize_counts.clear()
            module._r20_commit_counts.clear()
            module._r20_last_audited_quantize_counts.clear()
            module._r20_last_audited_commit_counts.clear()
            module._r20_last_audited_sr_offsets.clear()
    return len(found)


@torch.no_grad()
def _longtrain_restore_fp4_slot_if_pending(module, slot: str) -> None:
    pending = getattr(module, "_longtrain_pending_runtime_state", None)
    if not pending:
        return
    slots = pending.get("slots", {})
    if slot not in slots:
        raise RuntimeError(
            f"long-train FP4 resume has no saved state for {type(module).__name__}/{slot}"
        )
    buffers = module._quant_buffers[slot]
    saved = slots[slot]
    for name in ("row_amax", "column_amax", "row_amax_next", "column_amax_next"):
        target = getattr(buffers, name)
        value = saved[name]
        if not isinstance(value, torch.Tensor) or value.numel() != target.numel():
            raise RuntimeError(
                f"long-train FP4 saved {name} mismatch for {type(module).__name__}/{slot}"
            )
        target.copy_(value.to(device=target.device, dtype=target.dtype))
    module._delayed_initialized[slot] = bool(saved.get("delayed_initialized", False))
    saved_sr = pending.get("sr_offsets", {}).get(slot)
    if saved_sr is not None:
        offset = module._sr_offset_tensor(slot, buffers.row_amax.device)
        offset.copy_(saved_sr.to(device=offset.device, dtype=offset.dtype))
        if isinstance(module, SM120ReleaseTrunkFP4MLP):
            module._r20_last_audited_sr_offsets[slot] = int(saved_sr.item())
    restored = set(pending.get("_restored_slots", ()))
    restored.add(slot)
    pending["_restored_slots"] = sorted(restored)
    if restored == _longtrain_module_expected_slots(module):
        module._longtrain_pending_runtime_state = None


def _longtrain_require_te_state_export(model: nn.Module) -> None:
    """Fail closed if an active TE Linear cannot export its FP8 extra state."""
    if not (_INTEGRATED_LONG_TRAIN and USE_TE and TE_FP8_RUNTIME_ENABLED):
        return
    missing = []
    for name, module in model.named_modules():
        if TEManagedLinear is not None and isinstance(module, TEManagedLinear):
            local = module.state_dict()
            if "_extra_state" not in local:
                missing.append(name)
    if missing:
        raise RuntimeError(
            "long-train exact resume requires Transformer Engine _extra_state; "
            f"missing for {missing[:16]}"
        )


def _longtrain_runtime_state(step: int, optimizer) -> dict[str, Any]:
    if _TRACKER.live:
        raise RuntimeError("cannot checkpoint with live exact-KDA memos")
    if int(_TRACKER.optimizer_step) != int(step):
        raise RuntimeError(
            f"checkpoint step/tracker mismatch: step={step} tracker={_TRACKER.optimizer_step}"
        )
    muon_diag = r17_muon_diagnostics(optimizer)
    if int(muon_diag.get("steps", -1)) != int(step):
        raise RuntimeError(
            f"checkpoint step/Muon mismatch: step={step} muon={muon_diag.get('steps')}"
        )
    return {
        "step": int(step),
        "exact_kda_optimizer_step": int(_TRACKER.optimizer_step),
        "mlp_audit_step": int(_R20_MLP_AUDIT_STEP),
        "muon_steps": int(muon_diag["steps"]),
    }


def restore_longtrain_runtime_step(step: int, state: dict[str, Any] | None = None) -> None:
    global _R20_MLP_AUDIT_STEP, _R22_MLP_SR_DEVICE_AUDIT_STEP, _WORKSPACE_TOPOLOGY_VERIFIED, _AUDIT_CALL_COUNT, _MEMORY_STABILITY_BASELINE
    step = int(step)
    if _TRACKER.live:
        raise RuntimeError("cannot restore exact-KDA step while memos are live")
    _TRACKER.optimizer_step = step
    _TRACKER.counters = ExactKDACounters()
    _TRACKER.live.clear()
    _TRACKER.completed_reports.clear()
    _R20_MLP_AUDIT_STEP = step
    _R22_MLP_SR_DEVICE_AUDIT_STEP = step
    _REPORTS.clear()
    _AUDIT_CALL_COUNT = step
    _MEMORY_STABILITY_BASELINE = None
    _WORKSPACE_TOPOLOGY_VERIFIED = False
    if state is not None:
        for key in ("step", "exact_kda_optimizer_step", "mlp_audit_step", "muon_steps"):
            if int(state.get(key, step)) != step:
                raise RuntimeError(
                    f"long-train runtime checkpoint mismatch: {key}={state.get(key)} step={step}"
                )


def append_longtrain_metric(record: dict[str, Any]) -> None:
    if not _INTEGRATED_LONG_TRAIN:
        return
    from speed.training_metrics import write_metric

    metric_path = os.environ.get("LONG_TRAIN_METRICS_PATH", "").strip()
    if not metric_path:
        metric_path = os.environ["CHECKPOINT_PATH"] + ".metrics.jsonl"
    fsync_interval = int(os.environ.get("LONG_TRAIN_METRICS_FSYNC_INTERVAL", "10"))
    write_metric(metric_path, record, fsync_interval=fsync_interval)


@torch.no_grad()
def evaluate_logical_holdout(
    model, config, tokenizer, data_root, tokenizer_sha256, *,
    logical_geometry, groups, seed, max_steps, curriculum_fim_ratios,
):
    """Score a fixed, disjoint holdout only after the final checkpoint is committed."""
    holdout = StructuredOnlinePacker(
        tokenizer,
        int(logical_geometry.chunk_real_tokens),
        data_root,
        micro_batch_size=1,
        num_workers=2,
        prefetch_factor=2,
        pin_memory=True,
        start_step=0,
        data_seed=seed,
        tokenizer_sha256=tokenizer_sha256,
        fim_loss_mode=config.fim_loss_mode,
        fim_score_eos=config.fim_score_eos,
        curriculum_max_steps=max_steps,
        curriculum_boundary_fracs=(config.curriculum_boundary1_frac, config.curriculum_boundary2_frac),
        curriculum_fim_ratios=curriculum_fim_ratios,
        logical_continuation=logical_geometry.enabled,
    )
    was_training = model.training
    total_loss = None
    total_tokens = 0
    started = time.perf_counter()
    try:
        model.eval()
        for _ in range(groups):
            state = None
            for _ in range(logical_geometry.chunks):
                x, targets, valid, _, _ = next(holdout)
                count = int(valid.sum().item())
                if count <= 0:
                    raise RuntimeError("validation chunk has no supervised tokens")
                x = x.to("cuda", non_blocking=True)
                targets = targets.to("cuda", non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hidden, state = model.forward_logical_chunk(
                        x, state=state, is_first_microbatch=False,
                    )
                    chunk_loss = compute_lm_loss_eager(
                        model, hidden, targets,
                        loss_backend=config.loss_backend,
                        ignore_index=-1,
                        sanity_max=config.loss_sanity_max,
                        reduction="sum",
                    ).detach().float()
                total_loss = chunk_loss if total_loss is None else total_loss + chunk_loss
                total_tokens += count
                del hidden, chunk_loss, x, targets
            state = None
        if total_loss is None or total_tokens <= 0:
            raise RuntimeError("validation emitted no loss-bearing tokens")
        score = float(total_loss.item()) / total_tokens
        if not math.isfinite(score):
            raise RuntimeError(f"non-finite validation main loss: {score!r}")
        return {"val_main_loss": score, "valid_loss_tokens": total_tokens,
                "logical_groups": groups, "elapsed_seconds": time.perf_counter() - started}
    finally:
        holdout.close()
        model.train(was_training)


def _longtrain_signal_handler(signum, _frame):
    global _LONGTRAIN_STOP_REQUESTED, _LONGTRAIN_STOP_SIGNAL
    _LONGTRAIN_STOP_REQUESTED = True
    _LONGTRAIN_STOP_SIGNAL = int(signum)
    print(
        f"long-train graceful stop requested by signal {signum}; "
        "checkpoint will be committed at the next optimizer-step boundary"
    )


def install_longtrain_signal_handlers() -> None:
    if not _INTEGRATED_LONG_TRAIN:
        return
    import signal
    signal.signal(signal.SIGTERM, _longtrain_signal_handler)
    signal.signal(signal.SIGINT, _longtrain_signal_handler)


@functools.lru_cache(maxsize=1)
def _longtrain_code_sha256() -> str:
    try:
        root = Path(__file__).resolve().parent
        paths = [
            root / "train.py",
            root / "speed" / "training_metrics.py",
            root / "speed" / "landmark" / "api.py",
            root / "speed" / "landmark" / "training.py",
            root / "speed" / "landmark" / "triton_exact.py",
            root / "speed" / "landmark" / "triton_hisa.py",
            root / "speed" / "landmark" / "hisa_training.py",
        ]
        h = hashlib.sha256()
        for path in paths:
            h.update(str(path.relative_to(root)).encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
        return h.hexdigest()
    except Exception:
        return "unavailable"


def _fsync_parent_directory(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    fd = os.open(parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_torch_save(payload: dict[str, Any], path: str) -> None:
    """Write a rolling checkpoint with a previous-generation fallback."""
    import shutil
    path = os.path.abspath(path)
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    previous = path + ".prev"
    try:
        free = shutil.disk_usage(parent).free
        existing_size = os.path.getsize(path) if os.path.exists(path) else 0
        required = max(existing_size + (512 << 20), int(float(os.environ.get("LONG_TRAIN_MIN_CHECKPOINT_FREE_GIB", "8")) * 1024**3))
        if free < required:
            raise RuntimeError(
                f"insufficient free space for atomic checkpoint: free={free/1024**3:.2f}GiB "
                f"required>={required/1024**3:.2f}GiB path={path}"
            )
        with open(tmp, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if os.path.exists(path):
            os.replace(path, previous)
        os.replace(tmp, path)
        _fsync_parent_directory(path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _maybe_create_longtrain_milestone(path: str, step: int) -> None:
    if not _INTEGRATED_LONG_TRAIN:
        return
    interval = int(os.environ.get("LONG_TRAIN_MILESTONE_INTERVAL", "1000"))
    if interval <= 0 or int(step) <= 0 or int(step) % interval != 0:
        return
    if os.path.abspath(path) != os.path.abspath(os.environ.get("CHECKPOINT_PATH", path)):
        return
    root = os.environ.get("LONG_TRAIN_MILESTONE_DIR", "").strip()
    if not root:
        root = os.path.join(os.path.dirname(os.path.abspath(path)), "milestones")
    os.makedirs(root, exist_ok=True)
    target = os.path.join(root, f"step-{int(step):09d}.pt")
    if os.path.exists(target):
        return
    try:
        os.link(path, target)
        _fsync_parent_directory(target)
        print(f"📌 Long-train milestone hardlink created: {target}")
    except OSError as exc:
        # Milestones are extra retention, not part of the rolling checkpoint commit.
        print(f"⚠️ Could not create checkpoint milestone hardlink: {exc!r}")


def validate_longtrain_checkpoint_payload(payload: dict[str, Any]) -> None:
    if not isinstance(payload, dict):
        raise RuntimeError("checkpoint payload is not a dict")
    schema = int(payload.get("checkpoint_schema", 1))
    if schema < LONGTRAIN_CHECKPOINT_SCHEMA:
        if _INTEGRATED_LONG_TRAIN and os.environ.get("LONG_TRAIN_ALLOW_LEGACY_RESUME", "0") != "1":
            raise RuntimeError(
                f"long-train exact resume requires checkpoint schema {LONGTRAIN_CHECKPOINT_SCHEMA}; "
                f"got legacy schema {schema}. Set LONG_TRAIN_ALLOW_LEGACY_RESUME=1 only for an inexact migration."
            )
        return
    required = {"step", "model", "opt", "rng", "fp4_runtime", "runtime_state", "config", "dataset"}
    missing = sorted(required - set(payload))
    if missing:
        raise RuntimeError(f"long-train checkpoint is incomplete: missing={missing}")
    if int(payload["runtime_state"].get("step", -1)) != int(payload["step"]):
        raise RuntimeError("long-train checkpoint runtime step does not match payload step")


def _serialize_numpy_rng_state(state):
    return {
        "bit_generator": state[0],
        "keys": state[1].tolist(),
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached_gaussian": float(state[4]),
    }

def _deserialize_numpy_rng_state(state):
    return (
        state["bit_generator"],
        np.array(state["keys"], dtype=np.uint32),
        int(state["pos"]),
        int(state["has_gauss"]),
        float(state["cached_gaussian"]),
    )

def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": _serialize_numpy_rng_state(np.random.get_state()),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state

def restore_rng_state(state):
    if not state:
        print("Checkpoint has no RNG state; resume data order and FIM sampling cannot be exact.")
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(_deserialize_numpy_rng_state(state["numpy"]))
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"].cpu())
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["torch_cuda"]])

def _torch_load_checkpoint_file(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_checkpoint(path, map_location):
    candidates = [str(path)]
    if _INTEGRATED_LONG_TRAIN:
        candidates.append(str(path) + ".prev")
    errors = []
    for candidate in candidates:
        if not os.path.exists(candidate):
            continue
        try:
            payload = _torch_load_checkpoint_file(candidate, map_location)
            if _INTEGRATED_LONG_TRAIN:
                validate_longtrain_checkpoint_payload(payload)
            if candidate != str(path):
                print(f"⚠️ Primary checkpoint unavailable/corrupt; resumed fallback {candidate}")
            return payload
        except Exception as exc:
            errors.append((candidate, repr(exc)))
    if errors:
        raise RuntimeError(f"all checkpoint candidates failed: {errors}")
    raise FileNotFoundError(str(path))

def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_manifest_signature(path: str) -> dict[str, Any]:
    root = Path(path).resolve()
    trainpacks = sorted(root.rglob("*.trainpack"))
    parquets = [] if trainpacks else sorted(root.glob("*.parquet"))
    zsts = [] if trainpacks else sorted(root.glob("*.zst"))
    files = trainpacks if trainpacks else parquets + zsts
    digest = hashlib.sha256()
    total_bytes = 0
    for file in files:
        st = file.stat()
        relative = str(file.relative_to(root))
        total_bytes += int(st.st_size)
        digest.update(relative.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\0")
        digest.update(str(int(st.st_size)).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(int(st.st_mtime_ns)).encode("ascii"))
        digest.update(b"\n")
    for report_name in ("processing_report.json", "structured_validation_report.json"):
        report = root / report_name
        if report.is_file():
            digest.update(report_name.encode("ascii")); digest.update(b"\0")
            digest.update(_sha256_file(str(report)).encode("ascii")); digest.update(b"\n")
    if trainpacks:
        data_format = "SBSTRUCT1"
    elif zsts and not parquets:
        data_format = "jsonl-zst"
    elif zsts:
        data_format = "parquet+zst"
    else:
        data_format = "parquet"
    return {
        "root": str(root),
        "format": data_format,
        "trainpack_files": len(trainpacks),
        "parquet_files": len(parquets),
        "zst_files": len(zsts),
        "total_bytes": total_bytes,
        "manifest_sha256": digest.hexdigest(),
    }


def _tokenizer_runtime_signature(tokenizer) -> dict[str, Any]:
    backend_hash = "unavailable"
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        try:
            backend_hash = hashlib.sha256(backend.to_str().encode("utf-8")).hexdigest()
        except Exception:
            pass
    return {
        "class": type(tokenizer).__name__,
        "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
        "commit_hash": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "backend_sha256": backend_hash,
        "length": int(len(tokenizer)),
        "bos_token_id": int(tokenizer.bos_token_id),
        "eos_token_id": int(tokenizer.eos_token_id),
    }


def _longtrain_runtime_signature() -> dict[str, Any]:
    import sys
    ext_path = str(getattr(_ext, "__file__", ""))
    ext_hash = _sha256_file(ext_path) if ext_path and os.path.isfile(ext_path) else "unavailable"
    split_ext_path = str(getattr(_R29_SPLIT_CONV_EXT, "__file__", "")) if _R29_SPLIT_CONV_EXT is not None else ""
    split_ext_hash = (
        _sha256_file(split_ext_path)
        if split_ext_path and os.path.isfile(split_ext_path)
        else "disabled" if not _R29_SPLIT_CONV_BWD else "unavailable"
    )
    return {
        "python": sys.version,
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "triton": str(getattr(triton, "__version__", "unknown")),
        "transformer_engine": str(TE_VERSION),
        "fla_core": FLA_PACKAGE_VERSIONS.get("fla-core"),
        "flash_linear_attention": FLA_PACKAGE_VERSIONS.get("flash-linear-attention"),
        "tilelang": FLA_PACKAGE_VERSIONS.get("tilelang"),
        "cut_cross_entropy": CUT_CE_VERSION,
        "causal_conv1d": _distribution_version("causal-conv1d"),
        "datasets": _distribution_version("datasets"),
        "pyarrow": _distribution_version("pyarrow"),
        "tokenizers": _distribution_version("tokenizers"),
        "sm120_nvfp4_ext_path": os.path.realpath(ext_path) if ext_path else "unavailable",
        "sm120_nvfp4_ext_sha256": ext_hash,
        "r29_split_conv_ext_path": os.path.realpath(split_ext_path) if split_ext_path else ("disabled" if not _R29_SPLIT_CONV_BWD else "unavailable"),
        "r29_split_conv_ext_sha256": split_ext_hash,
        "r29_fc1_producer_policy": (
            "r29-triton-dot-scaled-bm128-bn128-bk256-bf16-boundary-silu-row-nvfp4-v1"
            if _R29_FUSED_FC1_SILU_FP4
            else "disabled"
        ),
        "landmark_training_sha256": _sha256_file(str(Path(__file__).resolve().parent / "speed" / "landmark" / "training.py")),
        "landmark_triton_exact_sha256": _sha256_file(str(Path(__file__).resolve().parent / "speed" / "landmark" / "triton_exact.py")),
        "landmark_triton_hisa_sha256": _sha256_file(str(Path(__file__).resolve().parent / "speed" / "landmark" / "triton_hisa.py")),
        "landmark_hisa_training_sha256": _sha256_file(str(Path(__file__).resolve().parent / "speed" / "landmark" / "hisa_training.py")),
        "train_sha256": _sha256_file(__file__),
        "hisa_enabled": os.environ.get("HISA_ENABLED", "1") == "1",
        "hisa_block_top_m": int(os.environ.get("HISA_BLOCK_TOP_M", "32")),
        "hisa_token_top_k": int(os.environ.get("HISA_TOKEN_TOP_K", "1024")),
        "landmark_remote_top_m": int(os.environ.get("LANDMARK_REMOTE_TOP_M", "32")),
        "landmark_remote_route_tile": int(os.environ.get("LANDMARK_REMOTE_ROUTE_TILE", "16")),
        "landmark_remote_route_query_chunk": int(os.environ.get("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK", "2048")),
    }


def build_checkpoint_config(config, tokenizer_name, sources):
    return {
        "loop_steps": int(getattr(config, "loop_steps", 1)),
        "loop_superblock_size": 4,
        "loop_runtime_schema": _LOOP_RUNTIME_SCHEMA,
        "loop_effective_layers": int(config.n_layer) * int(getattr(config, "loop_steps", 1)),
        "vocab_size": int(config.vocab_size),
        "vocab_size_requested": int(getattr(config, "vocab_size_requested", config.vocab_size)),
        "vocab_size_multiple": int(getattr(config, "vocab_size_multiple", 1)),
        "block_size": int(config.block_size),
        "training_real_context_size": int(getattr(config, "training_real_context_size", config.block_size)),
        "logical_context_size": int(getattr(config, "logical_context_size", config.block_size)),
        "logical_context_chunks": int(getattr(config, "logical_context_chunks", 1)),
        "logical_real_context_size": int(getattr(config, "logical_real_context_size", getattr(config, "training_real_context_size", config.block_size))),
        "logical_history_model_positions": int(getattr(config, "logical_history_model_positions", 0)),
        "landmark_enabled": bool(getattr(config, "landmark_enabled", False)),
        "landmark_backend": str(getattr(config, "landmark_backend", "triton")),
        "landmark_block_size": int(getattr(config, "landmark_block_size", 64)),
        "landmark_num_blocks": int(getattr(config, "landmark_num_blocks", 0)),
        "landmark_remote_top_m": int(getattr(config, "landmark_remote_top_m", 0)),
        "landmark_remote_route_tile": int(getattr(config, "landmark_remote_route_tile", 16)),
        "landmark_remote_route_query_chunk": int(getattr(config, "landmark_remote_route_query_chunk", 2048)),
        "hisa_enabled": bool(getattr(config, "hisa_enabled", False)),
        "hisa_block_top_m": int(getattr(config, "hisa_block_top_m", 32)),
        "hisa_token_top_k": int(getattr(config, "hisa_token_top_k", 1024)),
        "n_layer": int(config.n_layer),
        "n_head": int(config.n_head),
        "n_embd": int(config.n_embd),
        "kimi_linear_enabled": bool(config.kimi_linear_enabled),
        "kda_to_mla_ratio": int(config.kda_to_mla_ratio),
        "kda_head_dim": int(config.kda_head_dim),
        "kda_short_conv_kernel_size": int(config.kda_short_conv_kernel_size),
        "kda_chunk_size": int(config.kda_chunk_size),
        "kda_conv_backend": str(config.kda_conv_backend),
        "kda_use_causal_conv1d": bool(config.kda_use_causal_conv1d),
        "kda_fused_conv_l2norm_d128": bool(
            getattr(config, "kda_fused_conv_l2norm_d128", False)
        ),
        "kda_fuse_gate_beta": bool(config.kda_fuse_gate_beta),
        "kda_safe_gate": bool(getattr(config, "kda_safe_gate", False)),
        "kda_gate_lower_bound": float(getattr(config, "kda_gate_lower_bound", -5.0)),
        "kda_fuse_norm_gate": bool(config.kda_fuse_norm_gate),
        "kda_disable_internal_recompute": bool(getattr(config, "kda_disable_internal_recompute", False)),
        "mla_use_nope": bool(config.mla_use_nope),
        "mla_attention_backend": str(config.mla_attention_backend),
        "gated_attention_enabled": bool(getattr(config, "gated_attention_enabled", True)),
        "gated_attention_position": str(getattr(config, "gated_attention_position", "sdpa")),
        "gated_attention_granularity": str(getattr(config, "gated_attention_granularity", "elementwise")),
        "gated_attention_head_specific": bool(getattr(config, "gated_attention_head_specific", True)),
        "gated_attention_activation": str(getattr(config, "gated_attention_activation", "sigmoid")),
        "mla_kv_rank": int(config.mla_kv_rank),
        "mla_q_rank": int(config.mla_q_rank),
        "mla_qk_nope_head_dim": int(config.mla_qk_nope_head_dim),
        "mla_qk_rope_head_dim": int(config.mla_qk_rope_head_dim),
        "mla_v_head_dim": int(config.mla_v_head_dim),
        "tie_embeddings": bool(config.tie_embeddings),
        "init_std": float(config.init_std),
        "model_dtype": str(getattr(config, "model_dtype", "fp32")),
        "fp8_backend": "transformer_engine" if bool(getattr(config, "fp8_enabled", False)) else "off",
        "fp8_enabled": bool(getattr(config, "fp8_enabled", False)),
        "fp8_recipe": str(getattr(config, "fp8_recipe", "delayed")),
        "fp8_format": str(getattr(config, "fp8_format", "hybrid")),
        "fp8_margin": int(getattr(config, "fp8_margin", 0)),
        "fp8_amax_history_len": int(getattr(config, "fp8_amax_history_len", 16)),
        "fp8_amax_compute_algo": str(getattr(config, "fp8_amax_compute_algo", "max")),
        "fp8_scope": str(getattr(config, "fp8_scope", "mlp_mla_kda_qkv_o")),
        "fp8_cache_weights": bool(getattr(config, "fp8_cache_weights", True)),
        "fp8_include_mtp": bool(getattr(config, "fp8_include_mtp", False)),
        "rmsnorm_backend": str(TE_RMSNORM_BACKEND),
        "fused_mlp_enabled": bool(getattr(config, "fused_mlp_enabled", False)),
        "fused_mlp_backend": str(getattr(config, "fused_mlp_backend", "te")),
        "mla_fuse_qkv_rope_pack": bool(getattr(config, "mla_fuse_qkv_rope_pack", False)),
        "mla_fuse_gate_o_proj": bool(getattr(config, "mla_fuse_gate_o_proj", False)),
        "mtp_enabled": bool(getattr(config, "mtp_enabled", False)),
        "mtp_depth": int(getattr(config, "mtp_depth", 0)),
        "mtp_loss_weight": float(getattr(config, "mtp_loss_weight", 0.0)),
        "mtp_chain_mask": bool(getattr(config, "mtp_chain_mask", True)),
        "mtp_boundary_mask": bool(getattr(config, "mtp_boundary_mask", True)),
        "mtp_compile": bool(getattr(config, "mtp_compile", True)),
        "mtp_checkpoint_block": bool(getattr(config, "mtp_checkpoint_block", True)),
        "mtp_pad_to_multiple": int(getattr(config, "mtp_pad_to_multiple", 1)),
        "mtp_debug_validate_idx": bool(getattr(config, "mtp_debug_validate_idx", False)),
        "latent_moe_enabled": bool(getattr(config, "latent_moe_enabled", False)),
        "latent_moe_requested": bool(getattr(config, "latent_moe_requested", False)),
        "latent_moe_every_n": int(getattr(config, "latent_moe_every_n", 1)),
        "latent_moe_start_layer": int(getattr(config, "latent_moe_start_layer", 0)),
        "latent_moe_end_layer": int(getattr(config, "latent_moe_end_layer", getattr(config, "n_layer", 0))),
        "latent_moe_in_mtp": bool(getattr(config, "latent_moe_in_mtp", False)),
        "latent_moe_latent_dim": int(getattr(config, "latent_moe_latent_dim", 0)),
        "latent_moe_intermediate_multiple": int(getattr(config, "latent_moe_intermediate_multiple", 1)),
        "latent_moe_intermediate": int(getattr(config, "latent_moe_intermediate", 0)),
        "latent_moe_num_experts": int(getattr(config, "latent_moe_num_experts", 0)),
        "latent_moe_top_k": int(getattr(config, "latent_moe_top_k", 0)),
        "latent_moe_shared_experts": int(getattr(config, "latent_moe_shared_experts", 0)),
        "latent_moe_route": str(getattr(config, "latent_moe_route", "sparse")),
        "latent_moe_chunk_tokens": int(getattr(config, "latent_moe_chunk_tokens", 0)),
        "latent_moe_index_chunk_tokens": int(getattr(config, "latent_moe_index_chunk_tokens", 0)),
        "latent_moe_activation": str(getattr(config, "latent_moe_activation", "silu")),
        "latent_moe_router_norm": str(getattr(config, "latent_moe_router_norm", "full")),
        "latent_moe_aux_loss_weight": float(getattr(config, "latent_moe_aux_loss_weight", 0.0)),
        "latent_moe_jitter_eps": float(getattr(config, "latent_moe_jitter_eps", 0.0)),
        "deepseek_moe_enabled": bool(getattr(config, "deepseek_moe_enabled", False)),
        "deepseek_moe_requested": bool(getattr(config, "deepseek_moe_requested", False)),
        "deepseek_moe_every_n": int(getattr(config, "deepseek_moe_every_n", 1)),
        "deepseek_moe_start_layer": int(getattr(config, "deepseek_moe_start_layer", 1)),
        "deepseek_moe_end_layer": int(getattr(config, "deepseek_moe_end_layer", getattr(config, "n_layer", 0))),
        "deepseek_moe_in_mtp": bool(getattr(config, "deepseek_moe_in_mtp", False)),
        "deepseek_moe_num_routed_experts": int(getattr(config, "deepseek_moe_num_routed_experts", 0)),
        "deepseek_moe_top_k": int(getattr(config, "deepseek_moe_top_k", 0)),
        "deepseek_moe_shared_experts": int(getattr(config, "deepseek_moe_shared_experts", 0)),
        "deepseek_moe_intermediate": int(getattr(config, "deepseek_moe_intermediate", 0)),
        "deepseek_moe_route": str(getattr(config, "deepseek_moe_route", "sparse")),
        "deepseek_moe_router_norm_topk": bool(getattr(config, "deepseek_moe_router_norm_topk", False)),
        "deepseek_moe_aux_loss_alpha": float(getattr(config, "deepseek_moe_aux_loss_alpha", 0.0)),
        "deepseek_moe_device_aux_loss_alpha": float(getattr(config, "deepseek_moe_device_aux_loss_alpha", 0.0)),
        "deepseek_moe_num_device_groups": int(getattr(config, "deepseek_moe_num_device_groups", 1)),
        "deepseek_moe_jitter_eps": float(getattr(config, "deepseek_moe_jitter_eps", 0.0)),
        "deepseek_moe_chunk_tokens": int(getattr(config, "deepseek_moe_chunk_tokens", 0)),
        "deepseek_moe_index_chunk_tokens": int(getattr(config, "deepseek_moe_index_chunk_tokens", 0)),
        "deepseek_moe_overlap_shared": bool(getattr(config, "deepseek_moe_overlap_shared", True)),
        "activation_checkpoint_mode": str(config.activation_checkpoint_mode),
        "kda_block_checkpoint": bool(getattr(config, "kda_block_checkpoint", False)),
        "kda_checkpoint_scope": str(getattr(config, "kda_checkpoint_scope", "attention")),
        "kda_block_checkpoint_stride": int(getattr(config, "kda_block_checkpoint_stride", 1)),
        "kda_block_checkpoint_offset": int(getattr(config, "kda_block_checkpoint_offset", 0)),
        "kda_strided_uncheckpointed": bool(getattr(config, "kda_strided_uncheckpointed", True)),
        "mla_block_checkpoint": bool(getattr(config, "mla_block_checkpoint", True)),
        "fuse_rmsnorm": bool(config.fuse_rmsnorm),
        "tokenizer": tokenizer_name,
        "fim_tokens": {
            "prefix": config.fim_prefix_token,
            "suffix": config.fim_suffix_token,
            "middle": config.fim_middle_token,
        },
        "fim_loss_mode": str(config.fim_loss_mode),
        "fim_score_eos": bool(config.fim_score_eos),
        "data_sources": list(sources),
        "curriculum": {
            "boundary_fracs": [float(config.curriculum_boundary1_frac), float(config.curriculum_boundary2_frac)],
            "source_mix": "fixed_sbstruct1_code20_web55_math25",
            "phase0_fim": config.curriculum_phase0_fim,
            "phase1_fim": config.curriculum_phase1_fim,
            "phase2_fim": config.curriculum_phase2_fim,
        },
        "loss_backend": config.loss_backend,
    }

_R29_RESUME_TRAINING_DEFAULTS = {
    "r29_split_conv_bwd": False,
    "r29_fused_fc1_silu_fp4": False,
}
_R29_RESUME_RUNTIME_DEFAULTS = {
    "r29_split_conv_ext_path": "disabled",
    "r29_split_conv_ext_sha256": "disabled",
    "r29_fc1_producer_policy": "disabled",
}


def _r29_normalize_resume_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Add schema-compatible defaults for checkpoints written before R29.

    R28 schema-v3 checkpoints do not contain the three R29 runtime-signature
    fields or the two R29 training-policy fields.  Missing means exactly the
    R28 behavior (both new operators disabled), not recipe drift.
    """
    import copy as _copy
    out = _copy.deepcopy(cfg)
    training = out.get("training")
    if isinstance(training, dict):
        for key, value in _R29_RESUME_TRAINING_DEFAULTS.items():
            training.setdefault(key, value)
    runtime = out.get("runtime_signature")
    if isinstance(runtime, dict):
        for key, value in _R29_RESUME_RUNTIME_DEFAULTS.items():
            runtime.setdefault(key, value)
    return out


def _r29_mask_implementation_fields(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with only R29 implementation identity normalized to R28."""
    out = _r29_normalize_resume_config(cfg)
    training = out.get("training")
    if isinstance(training, dict):
        training.update(_R29_RESUME_TRAINING_DEFAULTS)
    runtime = out.get("runtime_signature")
    if isinstance(runtime, dict):
        runtime.update(_R29_RESUME_RUNTIME_DEFAULTS)
    return out


def _r29_gpu_qualification_stamp_matches_current() -> tuple[bool, str]:
    """Require the package-local 5090 qualification stamp for an R28->R29 upgrade."""
    import json as _json
    root = Path(__file__).resolve().parent
    stamp = root / "speed" / "lib" / "r29_gpu_qualification.json"
    if not stamp.is_file():
        return False, f"missing qualification stamp: {stamp}"
    try:
        payload = _json.loads(stamp.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid qualification stamp: {exc!r}"
    if payload.get("passed") is not True:
        return False, "qualification stamp does not contain passed=true"
    sig = payload.get("signature")
    if not isinstance(sig, dict):
        return False, "qualification stamp has no signature"

    split_bins = sorted((root / "speed" / "lib").glob("sm120_kda_split_conv_bwd_ext*.so"))
    split_bin = split_bins[0] if len(split_bins) == 1 else None
    cpp = root / "speed" / "src" / "split_conv" / "sm120_kda_split_conv_bwd.cpp"
    cu = root / "speed" / "src" / "split_conv" / "sm120_kda_split_conv_bwd.cu"
    expected = {
        "train_sha256": _longtrain_code_sha256(),
        "split_cpp_sha256": _sha256_file(str(cpp)) if cpp.is_file() else "unavailable",
        "split_cu_sha256": _sha256_file(str(cu)) if cu.is_file() else "unavailable",
        "split_binary_name": split_bin.name if split_bin is not None else None,
        "split_binary_sha256": _sha256_file(str(split_bin)) if split_bin is not None else None,
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cc": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    }
    if sig != expected:
        keys = sorted(set(sig) | set(expected))
        bad = [key for key in keys if sig.get(key) != expected.get(key)]
        return False, f"qualification signature mismatch: {bad[:8]}"
    return True, "ok"


def _r29_try_accept_resume_compat(saved: dict[str, Any], current: dict[str, Any]) -> str | None:
    """Return an acceptance reason for the two intentionally compatible R29 cases."""
    saved_n = _r29_normalize_resume_config(saved)
    current_n = _r29_normalize_resume_config(current)

    # Case 1: R28 checkpoint + R29 code with both new operators disabled.  This
    # is the exact same recipe; only the config schema gained additive fields.
    if saved_n == current_n:
        return "r29-schema-extension"

    saved_training = saved_n.get("training") if isinstance(saved_n.get("training"), dict) else {}
    current_training = current_n.get("training") if isinstance(current_n.get("training"), dict) else {}
    saved_flags = tuple(bool(saved_training.get(key, False)) for key in _R29_RESUME_TRAINING_DEFAULTS)
    current_flags = tuple(bool(current_training.get(key, False)) for key in _R29_RESUME_TRAINING_DEFAULTS)

    # Case 2: the only difference is upgrading from R28 implementation (both
    # flags false/missing) to one or both already-qualified R29 dataflow kernels.
    # Model/optimizer/data/FP4 persistent state remain schema-compatible, but the
    # kernel trajectory is not claimed to be bitwise identical to the old run.
    if saved_flags == (False, False) and any(current_flags):
        if _r29_mask_implementation_fields(saved_n) == _r29_mask_implementation_fields(current_n):
            ok, reason = _r29_gpu_qualification_stamp_matches_current()
            if not ok:
                raise RuntimeError(
                    "R28->R29 implementation upgrade was requested, but the package-local "
                    f"RTX 5090 qualification is not valid: {reason}. Run the full R29.1 "
                    "train.sh/r29_gpu_qualify.py before resuming."
                )
            return "r28-to-qualified-r29-implementation-upgrade"
    return None


def validate_longtrain_resume_config(saved: dict[str, Any], current: dict[str, Any]) -> None:
    if not _INTEGRATED_LONG_TRAIN:
        return
    if not isinstance(saved, dict):
        raise RuntimeError("long-train checkpoint has no valid config")
    if saved == current:
        return

    r29_compat = _r29_try_accept_resume_compat(saved, current)
    if r29_compat == "r29-schema-extension":
        print(
            "✅ Long-train R29.1 resume compatibility: pre-R29 checkpoint omitted only "
            "disabled R29 fields; exact R28 recipe continuation accepted."
        )
        return
    if r29_compat == "r28-to-qualified-r29-implementation-upgrade":
        print(
            "⚠️ Long-train R29.1 implementation upgrade accepted: R28 checkpoint -> "
            "qualified R29 dataflow kernels. Model/optimizer/data recipe is unchanged, "
            "but this transition is not claimed to be bitwise-identical to the old kernel trajectory."
        )
        return

    # Schema-v2 long-train checkpoints predate the stateless data plane. Allow
    # an explicit migration only when the *only* config delta is the new data
    # pipeline identity/seed. The dataset loader still requires
    # LONG_TRAIN_RESET_DATA_ON_LEGACY=1 because old HF worker-local shuffle state
    # cannot be inverted into exact Parquet cursors.
    if os.environ.get("LONG_TRAIN_ALLOW_LEGACY_RESUME", "0") == "1":
        import copy as _copy
        saved_legacy = _copy.deepcopy(saved)
        current_legacy = _copy.deepcopy(current)
        for cfg in (saved_legacy, current_legacy):
            training = cfg.get("training")
            if isinstance(training, dict):
                training.pop("data_pipeline", None)
                training.pop("data_pipeline_seed", None)
            runtime_signature = cfg.get("runtime_signature")
            if isinstance(runtime_signature, dict):
                # Added when the stateless Parquet/tokenizer worker contract
                # became checkpoint-relevant in schema v3.
                runtime_signature.pop("datasets", None)
                runtime_signature.pop("pyarrow", None)
                runtime_signature.pop("tokenizers", None)
        if saved_legacy == current_legacy:
            print(
                "⚠️ Long-train config migration accepted: only the data-pipeline "
                "identity changed from legacy HF streaming to stateless Parquet."
            )
            return

    # Keep the error actionable without dumping the full 100+ field config.
    keys = sorted(set(saved) | set(current))
    diffs = [
        f"{key}: saved={saved.get(key)!r} current={current.get(key)!r}"
        for key in keys
        if saved.get(key) != current.get(key)
    ]
    raise RuntimeError(
        "long-train resume recipe changed; exact continuation refused: "
        + "; ".join(diffs[:20])
    )


def save_checkpoint(model, optimizer, step, path="checkpoint.pt", dataset=None, checkpoint_config=None):
    # Checkpoints are committed only after a completed optimizer step.  Muon may
    # still have an asynchronous D2H tail, so complete it before exposing state.
    prepare_r17_muon_checkpoint(optimizer)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    if _INTEGRATED_LONG_TRAIN:
        _longtrain_require_te_state_export(raw)
        fp4_runtime = capture_sm120_fp4_training_state(raw)
        runtime_state = _longtrain_runtime_state(int(step), optimizer)
    else:
        fp4_runtime = None
        runtime_state = None
    payload = {
        'checkpoint_schema': LONGTRAIN_CHECKPOINT_SCHEMA if _INTEGRATED_LONG_TRAIN else 1,
        'step': int(step),
        'model': raw.state_dict(),
        'opt': optimizer.state_dict(),
        'rng': capture_rng_state(),
    }
    if _INTEGRATED_LONG_TRAIN:
        payload['fp4_runtime'] = fp4_runtime
        payload['runtime_state'] = runtime_state
        payload['code_sha256'] = _longtrain_code_sha256()
        payload['saved_unix_time'] = time.time()
    if dataset is not None:
        payload['dataset'] = dataset.state_dict()
    if checkpoint_config is not None:
        payload['config'] = checkpoint_config
    if _INTEGRATED_LONG_TRAIN:
        _atomic_torch_save(payload, path)
        _maybe_create_longtrain_milestone(path, int(step))
    else:
        torch.save(payload, path)
    print(f"💾 Step {step} saved atomically={int(_INTEGRATED_LONG_TRAIN)} -> {path}")


def _build_te_fp8_recipe(config):
    recipe_name = str(getattr(config, "fp8_recipe", "delayed")).lower()
    format_name = str(getattr(config, "fp8_format", "hybrid")).lower()
    if format_name in ("hybrid", "e4m3_e5m2"):
        fp8_format = TEFormat.HYBRID
    elif format_name in ("e4m3", "e4m3_only"):
        fp8_format = TEFormat.E4M3
    else:
        raise RuntimeError("TE_FP8_FORMAT must be one of: hybrid, e4m3")

    if recipe_name in ("delayed", "delayed_scaling", "hybrid", "tensorwise"):
        return TEDelayedScaling(
            margin=int(getattr(config, "fp8_margin", 0)),
            fp8_format=fp8_format,
            amax_history_len=max(1, int(getattr(config, "fp8_amax_history_len", 16))),
            amax_compute_algo=str(getattr(config, "fp8_amax_compute_algo", "max")),
        ), "delayed"
    if recipe_name in ("current", "current_scaling", "rowwise", "rowwise_with_gw_hp"):
        if TEFloat8CurrentScaling is None:
            raise RuntimeError("This Transformer Engine build does not provide Float8CurrentScaling")
        return TEFloat8CurrentScaling(fp8_format=fp8_format), "current"
    if recipe_name in ("mxfp8", "mx", "block32"):
        if TEMXFP8BlockScaling is None:
            raise RuntimeError("This Transformer Engine build does not provide MXFP8BlockScaling")
        return TEMXFP8BlockScaling(fp8_format=TEFormat.E4M3), "mxfp8"
    raise RuntimeError("TE_FP8_RECIPE must be one of: delayed, current, mxfp8")


def apply_fp8_training_if_enabled(model, config):
    """Replace selected nn.Linear modules with NVIDIA TE Linear modules."""
    global TE_FP8_RUNTIME_ENABLED, TE_FP8_RECIPE_OBJECT, TE_FP8_CACHE_WEIGHTS

    enabled = bool(getattr(config, "fp8_enabled", False))
    if not enabled:
        TE_FP8_RUNTIME_ENABLED = False
        print("🔢 TE FP8: disabled")
        return model
    if not USE_TE:
        raise RuntimeError(
            "FP8_ENABLED=1 requested, but NVIDIA Transformer Engine is unavailable. "
            "Install it with: pip install --no-build-isolation 'transformer_engine[pytorch]'. "
            f"Import error: {TE_IMPORT_ERROR}"
        )

    if hasattr(te, "is_fp8_available"):
        try:
            available, reason = te.is_fp8_available(return_reason=True)
        except TypeError:
            available, reason = bool(te.is_fp8_available()), ""
        if not available:
            raise RuntimeError(f"Transformer Engine FP8 is unavailable on this GPU/runtime: {reason}")
    if str(getattr(config, "fp8_recipe", "delayed")).lower() == "mxfp8" and hasattr(te, "is_mxfp8_available"):
        try:
            mx_available, mx_reason = te.is_mxfp8_available(return_reason=True)
        except TypeError:
            mx_available, mx_reason = bool(te.is_mxfp8_available()), ""
        if not mx_available:
            raise RuntimeError(f"Transformer Engine MXFP8 is unavailable on this GPU/runtime: {mx_reason}")

    scope = str(getattr(config, "fp8_scope", "mlp_mla_kda_qkv_o")).lower()
    valid_scopes = {
        "mlp", "mla_proj", "mlp_mla", "kda_qkv_o", "mlp_kda_qkv_o",
        "mlp_mla_kda_qkv_o", "attn_proj", "all_linear",
    }
    if scope not in valid_scopes:
        raise RuntimeError(f"FP8_SCOPE must be one of {sorted(valid_scopes)}, got {scope!r}")

    recipe, normalized_recipe_name = _build_te_fp8_recipe(config)
    config.fp8_recipe = normalized_recipe_name
    converted_names = []

    def _is_native_mla_linear_fqn(fqn):
        if ".attn." not in fqn:
            return False
        last = str(fqn).split(".")[-1]
        if last not in {"qkv_a_proj", "q_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "o_proj"}:
            return False
        try:
            parent = _parent_module_for_fqn(model, fqn)
        except Exception:
            return False
        return getattr(parent, "attention_kind", "") == "native_mla"

    def _is_kda_qkv_o_linear_fqn(fqn):
        if ".attn." not in fqn:
            return False
        last = str(fqn).split(".")[-1]
        if last not in {"qkv_proj", "o_proj"}:
            return False
        try:
            parent = _parent_module_for_fqn(model, fqn)
        except Exception:
            return False
        return getattr(parent, "attention_kind", "") == "kda"

    def _selected(fqn, mod):
        if not isinstance(mod, nn.Linear):
            return False
        if fqn == "lm_head" or fqn.startswith("transformer.wte"):
            return False
        if (not bool(getattr(config, "fp8_include_mtp", False))) and fqn.startswith("mtp_modules."):
            return False
        if bool(getattr(config, "mla_fuse_gate_o_proj", True)) and fqn.endswith(".attn.o_proj"):
            try:
                parent = _parent_module_for_fqn(model, fqn)
            except Exception:
                parent = None
            if getattr(parent, "attention_kind", "") == "native_mla":
                return False
        # TE FP8 GEMMs require both feature dimensions to be divisible by 16.
        if int(mod.in_features) % 16 != 0 or int(mod.out_features) % 16 != 0:
            return False
        if scope == "mlp":
            return ".mlp." in fqn
        if scope == "mla_proj":
            return _is_native_mla_linear_fqn(fqn)
        if scope == "mlp_mla":
            return (".mlp." in fqn) or _is_native_mla_linear_fqn(fqn)
        if scope == "kda_qkv_o":
            return _is_kda_qkv_o_linear_fqn(fqn)
        if scope == "mlp_kda_qkv_o":
            return (".mlp." in fqn) or _is_kda_qkv_o_linear_fqn(fqn)
        if scope == "mlp_mla_kda_qkv_o":
            return (".mlp." in fqn) or _is_native_mla_linear_fqn(fqn) or _is_kda_qkv_o_linear_fqn(fqn)
        if scope == "attn_proj":
            return ".mlp." in fqn or ".attn." in fqn
        return True

    for fqn, old in list(model.named_modules()):
        if not _selected(fqn, old):
            continue
        parent = _parent_module_for_fqn(model, fqn)
        child_name = str(fqn).split(".")[-1]
        kwargs = {
            "bias": old.bias is not None,
            "params_dtype": old.weight.dtype,
            "device": old.weight.device,
        }
        try:
            new = TEManagedLinear(old.in_features, old.out_features, **kwargs)
        except TypeError:
            # Compatibility with older TE releases lacking one of the newer kwargs.
            kwargs.pop("params_dtype", None)
            new = TEManagedLinear(old.in_features, old.out_features, **kwargs).to(dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight.copy_(old.weight)
            if old.bias is not None and new.bias is not None:
                new.bias.copy_(old.bias)
        new.weight.requires_grad_(old.weight.requires_grad)
        if old.bias is not None and new.bias is not None:
            new.bias.requires_grad_(old.bias.requires_grad)
        new.train(old.training)
        parent._modules[child_name] = new
        converted_names.append(fqn)

    already_fused_mlp = any(getattr(m, "is_fused_mlp", False) for m in model.modules())
    if not converted_names and not already_fused_mlp:
        raise RuntimeError("FP8_ENABLED=1 but no eligible Linear modules matched FP8_SCOPE")

    TE_FP8_RECIPE_OBJECT = recipe
    TE_FP8_CACHE_WEIGHTS = bool(getattr(config, "fp8_cache_weights", True))
    TE_FP8_RUNTIME_ENABLED = True
    set_te_first_microbatch(True)
    print(
        f"🔢 TE FP8: enabled | TE={TE_VERSION} | recipe={normalized_recipe_name} | "
        f"format={getattr(config, 'fp8_format', 'hybrid')} | scope={scope} | "
        f"cache_weights={TE_FP8_CACHE_WEIGHTS} | include_mtp={bool(getattr(config, 'fp8_include_mtp', False))} | "
        f"converted_linear={len(converted_names)}"
    )
    print("   TE FP8 sample modules: " + ", ".join(converted_names[:12]) + (" ..." if len(converted_names) > 12 else ""))
    return model


def build_optimizer(model, config, learning_rate, weight_decay):
    """Fixed optimizer: Muon for hidden 2D matrices + Lion8bit for aux params."""
    betas = (0.9, 0.99)
    muon_params, aux_params, muon_names, aux_names = split_muon_aux_params(model)
    if not muon_params:
        raise RuntimeError("Fixed Muon recipe requested but no Muon-eligible 2D hidden params were found")

    muon_opt = R17PinnedHostMuon(
        muon_params,
        param_names=muon_names,
        ns_callable=zeropower_via_newtonschulz5,
        lr=config.muon_lr,
        momentum=config.muon_momentum,
        weight_decay=config.muon_weight_decay,
        ns_steps=config.muon_ns_steps,
        nesterov=config.muon_nesterov,
    )
    for group in muon_opt.param_groups:
        group["base_lr"] = config.muon_lr
        group["role"] = "muon"

    if not aux_params:
        named_opts = [("muon", muon_opt)]
    else:
        if not USE_BNB:
            raise RuntimeError(
                f"Fixed Muon+Lion8bit recipe requires bitsandbytes Lion8bit, but import failed: {BNB_IMPORT_ERROR}."
            )
        if not hasattr(bnb.optim, "Lion8bit"):
            raise RuntimeError("bitsandbytes is installed, but bnb.optim.Lion8bit is unavailable.")
        aux_opt = bnb.optim.Lion8bit(
            aux_params,
            lr=learning_rate,
            betas=betas,
            weight_decay=config.muon_aux_weight_decay,
            min_8bit_size=config.bnb_min_8bit_size,
        )
        for group in aux_opt.param_groups:
            group["base_lr"] = learning_rate
            group["role"] = "aux_lion8bit"
        named_opts = [("muon", muon_opt), ("aux_lion8bit", aux_opt)]

    print(
        f"🧲 Optimizer fixed: Muon + Lion8bit aux | "
        f"muon_lr={config.muon_lr} | momentum={config.muon_momentum} | ns_steps={config.muon_ns_steps} | "
        f"muon_wd={config.muon_weight_decay} | aux_wd={config.muon_aux_weight_decay} | "
        f"bnb_min_8bit_size={config.bnb_min_8bit_size} | "
        f"muon_compile={_zeropower_via_newtonschulz5_compiled is not None} | "
        f"muon_ns_dtype={MUON_NS_DTYPE} | "
        f"fullgraph={MUON_COMPILE_FULLGRAPH} | max_autotune={MUON_COMPILE_MAX_AUTOTUNE} | "
        f"coordinate_descent={MUON_COMPILE_COORDINATE_DESCENT}"
    )
    print(
        f"   Muon params: {_param_count(muon_params)/1e6:.2f}M across {len(muon_params)} tensors | "
        f"Aux params: {_param_count(aux_params)/1e6:.2f}M across {len(aux_params)} tensors"
    )
    print("   Muon sample params: " + ", ".join(muon_names[:8]) + (" ..." if len(muon_names) > 8 else ""))
    return CompositeOptimizer(named_opts)

def grad_norm_for_name_patterns(model, patterns):
    """Return a device-side L2 grad norm without per-parameter CPU synchronizations."""
    total = None
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if any(pat in name for pat in patterns):
            g = p.grad.detach().float()
            term = torch.sum(g * g)
            total = term if total is None else total + term
    if total is None:
        # Keep the return type tensor-like so callers can defer the only host sync
        # until an actual logging step.
        device = next(model.parameters()).device
        return torch.zeros((), device=device, dtype=torch.float32)
    return torch.sqrt(total)


def load_matching_model_weights(model, state, skip_lm_head_if_tied=True):
    """Load only state_dict entries whose names and shapes match the current model.

    This is useful for model-only warm-starts where embeddings/MLPs/norms match but
    some MLA projection shapes changed. Optimizer state is intentionally not loaded
    by this helper.
    """
    old_kda_split_keys = [
        key for key in state
        if any(
            marker in key
            for marker in (
                ".attn.k_proj.",
                ".attn.v_proj.",
                ".attn.q_conv1d.",
                ".attn.k_conv1d.",
                ".attn.v_conv1d.",
            )
        )
    ]
    if old_kda_split_keys:
        raise RuntimeError(
            "MODEL_WARMSTART checkpoint uses old split KDA q/k/v projection or conv weights, "
            "which are intentionally incompatible with fused qkv_proj/qkv_conv1d. "
            f"Example keys: {old_kda_split_keys[:8]}"
        )

    target = model.state_dict()
    state = migrate_legacy_mlp_state_for_fusion(model, dict(state))
    migrated_fgb = []
    migrated_qkv_a = []
    for key in list(target.keys()):
        if not key.endswith(".attn.fgb_proj.weight") or key in state:
            continue
        prefix = key[:-len("fgb_proj.weight")]
        old_f_key = prefix + "f_a_proj.weight"
        old_b_key = prefix + "b_proj.weight"
        old_g_key = prefix + "g_a_proj.weight"
        if old_f_key in state and old_b_key in state and old_g_key in state:
            fused = torch.cat([state[old_f_key], state[old_b_key], state[old_g_key]], dim=0)
            if tuple(fused.shape) == tuple(target[key].shape):
                state[key] = fused
                migrated_fgb.append(key)
    for key in list(target.keys()):
        if not key.endswith(".attn.qkv_a_proj.weight") or key in state:
            continue
        prefix = key[:-len("qkv_a_proj.weight")]
        old_q_key = prefix + "q_a_proj.weight"
        old_kv_key = prefix + "kv_a_proj_with_mqa.weight"
        if old_q_key in state and old_kv_key in state:
            fused = torch.cat([state[old_q_key], state[old_kv_key]], dim=0)
            if tuple(fused.shape) == tuple(target[key].shape):
                state[key] = fused
                migrated_qkv_a.append(key)
        bias_key = prefix + "qkv_a_proj.bias"
        old_q_bias_key = prefix + "q_a_proj.bias"
        old_kv_bias_key = prefix + "kv_a_proj_with_mqa.bias"
        if bias_key in target and bias_key not in state and old_q_bias_key in state and old_kv_bias_key in state:
            fused_bias = torch.cat([state[old_q_bias_key], state[old_kv_bias_key]], dim=0)
            if tuple(fused_bias.shape) == tuple(target[bias_key].shape):
                state[bias_key] = fused_bias
    if migrated_fgb:
        print(f"   Migrated old KDA f_a/b/g_a warm-start weights into fgb_proj for {len(migrated_fgb)} layers.")
    if migrated_qkv_a:
        print(f"   Migrated old MLA q_a/kv_a warm-start weights into qkv_a_proj for {len(migrated_qkv_a)} layers.")

    # Warm-start compatibility for Gated Attention: enabling G1 expands qkv_a_proj
    # (low-rank MLA path) or q_proj (direct-Q path) by appending gate rows. If an
    # older checkpoint has the same input dimension but fewer output rows, copy the
    # pretrained rows into the current tensor and keep the newly initialized gate rows.
    partial_loaded = []
    for key in list(target.keys()):
        if not (key.endswith(".attn.qkv_a_proj.weight") or key.endswith(".attn.q_proj.weight")):
            continue
        if key not in state:
            continue
        old = state[key]
        cur = target[key]
        if (
            torch.is_tensor(old)
            and torch.is_tensor(cur)
            and old.ndim == 2
            and cur.ndim == 2
            and old.shape[1] == cur.shape[1]
            and old.shape[0] < cur.shape[0]
        ):
            merged = cur.detach().clone()
            merged[:old.shape[0]].copy_(old.to(dtype=merged.dtype, device=merged.device))
            state[key] = merged
            partial_loaded.append((key, tuple(old.shape), tuple(cur.shape)))
    if partial_loaded:
        print(
            f"   Partially warm-started {len(partial_loaded)} expanded Gated-Attention projection tensors; "
            "old query/KV rows were copied and new gate rows kept freshly initialized."
        )
        for key, old_shape, new_shape in partial_loaded[:8]:
            print(f"      {key}: {old_shape} -> {new_shape}")

    filtered = {}
    skipped = []

    for key, value in state.items():
        if skip_lm_head_if_tied and getattr(model.config, "tie_embeddings", False) and key == "lm_head.weight":
            shape = tuple(value.shape) if hasattr(value, "shape") else None
            skipped.append((key, shape, "tied_lm_head_skip"))
            continue
        # Transformer Engine modules may add non-tensor `_extra_state` entries
        # containing FP8 metadata. Model-only warm-start intentionally rebuilds
        # that metadata from the current TE version and recipe.
        if key.endswith("._extra_state") or not torch.is_tensor(value):
            skipped.append((key, None, "backend_extra_state_skip"))
            continue
        target_value = target.get(key)
        if torch.is_tensor(target_value) and tuple(target_value.shape) == tuple(value.shape):
            filtered[key] = value
        else:
            skipped.append((key, tuple(value.shape), "missing_or_shape_mismatch"))

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if getattr(model.config, "tie_embeddings", False):
        model.lm_head.weight = model.transformer.wte.weight
    return missing, unexpected, skipped


def migrate_legacy_mlp_state_for_fusion(model, state):
    """Map legacy ln_2 + Sequential MLP tensors into TE LayerNormMLP tensors."""
    global FUSED_MLP_STATE_MIGRATED
    target = model.state_dict()
    out = dict(state)
    migrated = []
    for prefix, module in model.named_modules():
        if not getattr(module, "is_fused_mlp", False):
            continue
        base = prefix + "." if prefix else ""
        target_candidates = {
            "norm": [k for k in target if k.startswith(base) and torch.is_tensor(target[k]) and target[k].ndim == 1 and target[k].numel() == module.hidden_size],
            "fc1": [k for k in target if k.startswith(base) and torch.is_tensor(target[k]) and target[k].ndim == 2 and tuple(target[k].shape) == (module.intermediate_size, module.hidden_size)],
            "fc2": [k for k in target if k.startswith(base) and torch.is_tensor(target[k]) and target[k].ndim == 2 and tuple(target[k].shape) == (module.hidden_size, module.intermediate_size)],
        }
        block_prefix = prefix.rsplit(".mlp", 1)[0]
        legacy = {
            "norm": block_prefix + ".ln_2.weight",
            "fc1": block_prefix + ".mlp.0.weight",
            "fc2": block_prefix + ".mlp.2.weight",
        }
        for role in ("norm", "fc1", "fc2"):
            candidates = target_candidates[role]
            src = legacy[role]
            if len(candidates) == 1 and candidates[0] not in out and src in out:
                out[candidates[0]] = out[src]
                migrated.append((src, candidates[0]))
            if src in out and src not in target:
                out.pop(src, None)
    if migrated:
        FUSED_MLP_STATE_MIGRATED = True
        print(f"   Migrated {len(migrated)} legacy RMSNorm/MLP tensors into fused TE LayerNormMLP.")
    return out


def load_model_state_for_resume(model, state, *, require_backend_state=False):
    """Load a resume checkpoint; schema-v2 long training requires backend state too."""
    state = migrate_legacy_mlp_state_for_fusion(model, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if require_backend_state:
        if missing or unexpected:
            raise RuntimeError(
                "Long-train checkpoint model/backend state is incomplete: "
                f"missing={missing[:20]}, unexpected={unexpected[:20]}"
            )
        return missing, unexpected

    bad_missing = [key for key in missing if not key.endswith("._extra_state")]
    bad_unexpected = [key for key in unexpected if not key.endswith("._extra_state")]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            "Checkpoint model state is incompatible with the current architecture: "
            f"missing={bad_missing[:20]}, unexpected={bad_unexpected[:20]}"
        )
    te_metadata_missing = [key for key in missing if key.endswith("._extra_state")]
    if te_metadata_missing:
        print(
            f"⚠️ Checkpoint has no Transformer Engine metadata for {len(te_metadata_missing)} modules; "
            "weights were restored, but FP8 scaling history starts fresh."
        )
    return missing, unexpected


def build_compile_options(use_compile_max_autotune, use_compile_cudagraphs, use_compile_coordinate_descent):
    return {
        "max_autotune": use_compile_max_autotune,
        "triton.cudagraphs": use_compile_cudagraphs,
        "shape_padding": True,
        "coordinate_descent_tuning": use_compile_coordinate_descent,
        "epilogue_fusion": True,
    }


def maybe_disable_torch_compile_lru_cache():
    try:
        torch._C._dynamo.eval_frame._set_lru_cache(False)
        return True
    except Exception as e:
        print(f"⚠️ Could not disable torch.compile LRU cache: {e!r}")
        return False


def compile_transformer_blocks_inplace(model, compile_options, compile_dynamic=False):
    compiled = 0
    for block in model.transformer.h:
        block.forward = torch.compile(
            block.forward,
            backend="inductor",
            dynamic=compile_dynamic,
            options=compile_options,
        )
        compiled += 1
    return compiled


def _looks_like_te_linear(module):
    """Return True for TE Linear or a subclass such as TEManagedLinear."""
    return bool(USE_TE and isinstance(module, te.Linear))


def _module_contains_te_linear(module):
    return any(_looks_like_te_linear(m) for m in module.modules())


def _parent_module_for_fqn(root, fqn):
    cur = root
    for part in str(fqn).split(".")[:-1]:
        modules = getattr(cur, "_modules", {})
        if part in modules:
            cur = modules[part]
        else:
            cur = getattr(cur, part)
    return cur


def compile_fp8_attention_linears_inplace(model, compile_options, compile_dynamic=False, scope="mla"):
    """Compile Transformer Engine FP8 attention projection Linear modules as independent graphs.

    This is intended for MLA FP8 experiments. It compiles only projection GEMMs,
    while leaving FlashAttention, RoPE, KDA kernels, cache logic, and whole-block
    checkpoint recompute outside AOTAutograd full-block capture.
    """
    if not hasattr(torch, "compile"):
        raise RuntimeError("COMPILE_FP8_ATTENTION_LINEARS=1 requested, but torch.compile is unavailable")
    scope = str(scope).lower()
    if scope not in ("mla", "kda_qkv_o", "mla_kda_qkv_o", "all_attn"):
        raise RuntimeError("COMPILE_FP8_ATTENTION_SCOPE must be one of: mla, kda_qkv_o, mla_kda_qkv_o, all_attn")

    compiled = 0
    samples = []
    for name, module in model.named_modules():
        if not _looks_like_te_linear(module):
            continue
        if ".attn." not in name:
            continue
        try:
            parent = _parent_module_for_fqn(model, name)
        except Exception:
            continue
        kind = getattr(parent, "attention_kind", "")
        last = str(name).split(".")[-1]
        is_kda_qkv_o = kind == "kda" and last in {"qkv_proj", "o_proj"}
        is_mla = kind == "native_mla"
        if scope == "mla" and not is_mla:
            continue
        if scope == "kda_qkv_o" and not is_kda_qkv_o:
            continue
        if scope == "mla_kda_qkv_o" and not (is_mla or is_kda_qkv_o):
            continue
        if scope == "all_attn" and kind not in ("native_mla", "kda"):
            continue
        module.forward = torch.compile(
            module.forward,
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=True,
            options=compile_options,
        )
        compiled += 1
        if len(samples) < 16:
            samples.append(name)
    return compiled, samples


def compile_dense_mlp_inplace(
    model,
    compile_options,
    compile_dynamic=False,
    fullgraph=True,
    include_mtp=False,
    fp8_policy="linears",
    static_tokens=0,
):
    """Compile Dense MLP modules while handling Transformer Engine FP8 safely.

    Important: Transformer Engine Linear + AOTAutograd/Inductor can mis-handle a graph
    that contains multiple low-precision Linear modules with different weight shapes, e.g.
    the two MLP projections [4C, C] and [C, 4C].  Instead of skipping FP8, the
    default `linears` policy compiles each TE Linear as its own graph.  This
    preserves compiled FP8 Linear training while preventing cross-linear fake/meta
    tensor mixups in the MLP Sequential graph.

    Policies:
      static_split: explicitly flatten [B,T,C] -> [B*T,C], compile fc1+SiLU and fc2 as separate static 2D graphs
      linears:      compile each Transformer Engine Linear forward separately; keep SiLU/eager
      skip:         keep FP8 MLP eager
      error:        fail fast if FP8 MLP compile would be requested
      allow:        compile whole MLP Sequential; only for testing newer torch/Transformer Engine
    """
    if not hasattr(torch, "compile"):
        raise RuntimeError("COMPILE_DENSE_MLP=1 requested, but torch.compile is unavailable")
    fp8_policy = str(fp8_policy).lower()
    if fp8_policy in ("static", "static-2d", "static_2d", "split", "split_static"):
        fp8_policy = "static_split"
    if fp8_policy not in ("static_split", "linears", "skip", "error", "allow"):
        raise RuntimeError("COMPILE_DENSE_MLP_FP8_POLICY must be one of: static_split, linears, skip, error, allow")
    static_tokens = int(static_tokens or 0)
    if static_tokens < 0:
        raise RuntimeError("COMPILE_DENSE_MLP_STATIC_TOKENS must be >= 0")

    compiled = 0
    compiled_fp8_linears = []
    sample_names = []
    skipped_fp8 = []

    def _compile_one_float8_linear(linear, name):
        nonlocal compiled, sample_names, compiled_fp8_linears
        linear.forward = torch.compile(
            linear.forward,
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=True,
            options=compile_options,
        )
        compiled += 1
        compiled_fp8_linears.append(name)
        if len(sample_names) < 8:
            sample_names.append(name)

    def _compile_fp8_linears_in_module(module, name):
        count = 0
        for child_name, child in module.named_modules():
            if _looks_like_te_linear(child):
                fq_name = f"{name}.{child_name}" if child_name else name
                _compile_one_float8_linear(child, fq_name)
                count += 1
        return count

    def _compile_static_split_mlp(mlp, name):
        """Compile a Transformer Engine FP8 MLP with a hard 2D activation boundary.

        This avoids compiling both opposite-shaped TE Linear modules in the
        same AOTAutograd graph. Unlike `linears`, it also forces the high-risk
        token activation to a deterministic contiguous [tokens, hidden] tensor
        before compiled FP8 GEMMs, and fuses SiLU with the first compiled stage.
        """
        nonlocal compiled, sample_names, compiled_fp8_linears, skipped_fp8
        try:
            fc1, act, fc2 = mlp[0], mlp[1], mlp[2]
        except Exception:
            n = _compile_fp8_linears_in_module(mlp, name)
            if n == 0:
                skipped_fp8.append(name)
            return
        if not (_looks_like_te_linear(fc1) and _looks_like_te_linear(fc2)):
            n = _compile_fp8_linears_in_module(mlp, name)
            if n == 0:
                skipped_fp8.append(name)
            return

        @torch.compile(
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=True,
            options=compile_options,
        )
        def _stage1(x2):
            return act(fc1(x2))

        @torch.compile(
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=True,
            options=compile_options,
        )
        def _stage2(h2):
            return fc2(h2)

        def _static_forward(x):
            orig_shape = tuple(x.shape)
            if len(orig_shape) < 2:
                raise RuntimeError(f"{name} static_split MLP expected at least 2D input, got {orig_shape}")
            hidden = int(orig_shape[-1])
            tokens = int(x.numel() // max(1, hidden))
            if static_tokens and tokens != static_tokens:
                raise RuntimeError(
                    f"{name} static_split expected flattened tokens={static_tokens}, "
                    f"got {tokens} from shape={orig_shape}. Set COMPILE_DENSE_MLP_STATIC_TOKENS=0 "
                    "or to MICRO_BATCH_SIZE*BLOCK_SIZE for this run."
                )
            x2 = x.reshape(tokens, hidden).contiguous()
            h2 = _stage1(x2)
            y2 = _stage2(h2.contiguous())
            return y2.reshape(*orig_shape[:-1], y2.size(-1))

        mlp.forward = _static_forward
        compiled += 2
        compiled_fp8_linears.extend([f"{name}.0(static2d+silu)", f"{name}.2(static2d)"])
        if len(sample_names) < 8:
            sample_names.append(f"{name}.static_split")

    def _compile_mlp_module(mlp, name):
        nonlocal compiled, sample_names, skipped_fp8
        has_fp8 = _module_contains_te_linear(mlp)
        if has_fp8 and fp8_policy == "error":
            raise RuntimeError(
                f"{name} contains Transformer Engine Linear. Use COMPILE_DENSE_MLP_FP8_POLICY=linears "
                "to compile each FP8 Linear separately, skip to keep FP8 eager, or allow to force whole-MLP compile."
            )
        if has_fp8 and fp8_policy == "skip":
            skipped_fp8.append(name)
            return
        if has_fp8 and fp8_policy == "static_split":
            _compile_static_split_mlp(mlp, name)
            return
        if has_fp8 and fp8_policy == "linears":
            n = _compile_fp8_linears_in_module(mlp, name)
            if n == 0:
                skipped_fp8.append(name)
            return
        mlp.forward = torch.compile(
            mlp.forward,
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=bool(fullgraph),
            options=compile_options,
        )
        compiled += 1
        if len(sample_names) < 8:
            sample_names.append(name)

    for i, block in enumerate(model.transformer.h):
        if hasattr(block, "mlp"):
            _compile_mlp_module(block.mlp, f"transformer.h.{i}.mlp")

    if include_mtp and hasattr(model, "mtp_modules"):
        for i, module in enumerate(model.mtp_modules):
            block = getattr(module, "block", None)
            if block is not None and hasattr(block, "mlp"):
                _compile_mlp_module(block.mlp, f"mtp_modules.{i}.block.mlp")

    return compiled, sample_names, skipped_fp8, compiled_fp8_linears


# BEGIN LOOP2 SCORE RUNTIME
# Weight banks are stored once. Only numerical runtime state is duplicated.
# Loopie-inspired KKKM superblock recurrence; not Loopie's original layer-loop.
import contextvars as _loop_contextvars
import weakref as _loop_weakref

_LOOP_DEPTH_CONTEXT = _loop_contextvars.ContextVar('loop2_effective_depth', default=None)

# KDA_GRAPH_PROBE=1: CUDA-graph feasibility probe.  Verifies (a) bank Parameter
# storage addresses never change within a run and (b) optimizer updates are
# in-place across steps.  Both are prerequisites for per-slot graph replay.
_LOOP_GRAPH_PROBE = os.environ.get('KDA_GRAPH_PROBE', '0') == '1'
_LOOP_PROBE = {'step_sig': None, 'steps': 0, 'slot_sigs': {}, 'step_boundary_changes': 0}


def _loop_probe_slot_check(bank, pass_index):
    sig = {
        name: (id(p), p.data_ptr(), str(p.dtype), tuple(p.shape))
        for name, p in bank.named_parameters()
    }
    key = (id(bank), int(bank._loop_bank_index), int(pass_index))
    current_step = _LOOP_PROBE['steps']
    entry = _LOOP_PROBE['slot_sigs'].get(key)
    if entry is None or entry['step'] != current_step:
        if entry is not None and entry['sig'] != sig:
            _LOOP_PROBE['step_boundary_changes'] += 1
        _LOOP_PROBE['slot_sigs'][key] = {'step': current_step, 'sig': sig}
        return
    if entry['sig'] != sig:
        added = sorted(set(sig) - set(entry['sig']))
        removed = sorted(set(entry['sig']) - set(sig))
        changed = [
            n for n in sig
            if n in entry['sig'] and entry['sig'][n] != sig[n]
        ]
        print(
            f"KDA_GRAPH_PROBE mutation | {key} | params appeared: {added} "
            f"| disappeared: {removed} | changed: {changed}"
        )
        for n in changed:
            old_id, old_ptr, _, _ = entry['sig'][n]
            new_id, new_ptr, new_dt, new_shape = sig[n]
            print(
                f"KDA_GRAPH_PROBE mutation | {key} {n}: "
                f"param_object {'REPLACED' if old_id != new_id else 'same, .data swapped'} "
                f"| ptr {old_ptr}->{new_ptr} | {new_dt} {new_shape}"
            )
        import traceback as _tb
        print("KDA_GRAPH_PROBE mutation site:\n" + "".join(_tb.format_stack()[-7:-1]))
        raise RuntimeError(f'KDA_GRAPH_PROBE: storage changed WITHIN step for {key}: appeared={added} removed={removed} changed={changed}')
_LOOP_FP4_CUDA_SELFTEST_DONE = False
_LOOP_RUNTIME_SCHEMA = 'kkkm_loop2_runtime_v1'


def _loop_slot_plan(stored_layers: int, loop_steps: int):
    """Return (parameter-bank layer, pass, effective layer) in causal depth order."""
    stored_layers, loop_steps = int(stored_layers), int(loop_steps)
    if stored_layers <= 0 or stored_layers % 4:
        raise ValueError('Looped KKKM requires a positive multiple of four stored layers')
    if loop_steps not in (1, 2):
        raise ValueError('LOOP_STEPS must be 1 (baseline) or 2 (score candidate)')
    result = []
    for first in range(0, stored_layers, 4):
        for pass_index in range(loop_steps):
            for bank_index in range(first, first + 4):
                result.append((bank_index, pass_index, len(result)))
    return tuple(result)


@contextlib.contextmanager
def _loop_depth_scope(slot):
    token = _LOOP_DEPTH_CONTEXT.set(slot)
    try:
        yield
    finally:
        _LOOP_DEPTH_CONTEXT.reset(token)


@contextlib.contextmanager
def _loop_combined_checkpoint_scope(phase, slot):
    with _loop_depth_scope(slot), phase:
        yield


def _loop_checkpoint_context_fn():
    # A backward worker does not inherit the forward thread's ContextVars.
    # Capture now, not when checkpoint later invokes the recomputation.
    slot = _LOOP_DEPTH_CONTEXT.get()
    if slot is None:
        return _r26_native_checkpoint_context_fn
    def contexts():
        original, replay = _r26_native_checkpoint_context_fn()
        return (_loop_combined_checkpoint_scope(original, slot),
                _loop_combined_checkpoint_scope(replay, slot))
    return contexts


def _loop_parameter_bank(owner):
    ref = getattr(owner, '_loop_bank_ref', None)
    if ref is None:
        return owner
    bank = ref()
    if bank is None:
        raise RuntimeError('Loop FP4 runtime outlived its parameter bank')
    return bank


def _loop_resolve_fp4_owner(bank):
    owners = getattr(bank, '_loop_runtime_owners', None)
    if owners is None:
        return bank
    slot = _LOOP_DEPTH_CONTEXT.get()
    if slot is None:
        raise RuntimeError('Loop2 FP4 invocation has no effective-depth context')
    bank_index, pass_index, _ = slot
    if bank_index != bank._loop_bank_index or not 0 <= pass_index < len(owners):
        raise RuntimeError(f'Loop2 FP4 slot mismatch: {slot}, bank={bank._loop_bank_index}')
    owner = owners[pass_index]
    # Python-only counters. They do not introduce scalar D2H synchronizations.
    owner._loop_forward_calls += 1
    if _LOOP_GRAPH_PROBE:
        _loop_probe_slot_check(bank, pass_index)
    return owner


def _loop_record_fp4_backward(owner):
    if hasattr(owner, '_loop_backward_calls'):
        owner._loop_backward_calls += 1


def _loop_install_mlp_observer(owner):
    """Install the mandatory custom-backward callback for a parameter-free slot.

    Original model banks retain the legacy R20 observer. This independent
    callback gives a new execution owner an auditable count, not a no-op.
    """
    if hasattr(owner, '_loop_mlp_observed_backwards'):
        return
    if callable(getattr(owner, '_r20_mlp_backward_observer', None)):
        raise RuntimeError('Refusing to replace an existing MLP backward observer')
    owner._loop_mlp_observed_backwards = 0
    ref = _loop_weakref.ref(owner)
    def observe():
        target = ref()
        if target is None:
            raise RuntimeError('MLP backward observer outlived its execution slot')
        target._loop_mlp_observed_backwards += 1
    owner._r20_mlp_backward_observer = observe


class _LoopBankView:
    """Legacy 32-bank audits see banks, not additional parameter-free owners.

    Runtime owners are independently audited by _loop_audit_runtime, and all
    owners are exported by capture_sm120_fp4_training_state. This adapter must
    never be used for runtime-state export.
    """
    def __init__(self, model):
        self._model = model
    def __getattr__(self, name):
        return getattr(self._model, name)
    def named_modules(self, *args, **kwargs):
        return ((name, module) for name, module in self._model.named_modules(*args, **kwargs)
                if not getattr(module, '_loop_is_replica', False))
    def modules(self):
        return (module for _, module in self.named_modules())


def _loop_bank_view(model):
    if isinstance(model, _LoopBankView):
        return model
    if getattr(model, '_loop_runtime_installed', False):
        return _LoopBankView(model)
    return model


def _loop_borrow_parameters(replica, bank):
    """Borrow references without registering duplicate model/optimizer entries."""
    values = dict(bank._parameters)
    replica._parameters.clear()
    for name, value in values.items():
        # nn.Module.__setattr__ would register a second Parameter owner.
        object.__setattr__(replica, name, value)
    object.__setattr__(replica, '_loop_bank_ref', _loop_weakref.ref(bank))
    replica._loop_is_replica = True
    if list(replica.parameters()):
        raise RuntimeError('Loop FP4 execution owner must not own Parameters')


def _loop_new_fp4_runtime(bank, pass_index: int):
    """Construct fresh quantizers on meta; no duplicate dense weight allocation."""
    if isinstance(bank, SM120ReleaseTrunkFP4MLP):
        replica = SM120ReleaseTrunkFP4MLP.__new__(SM120ReleaseTrunkFP4MLP)
        SM120TrunkFP4MLP.__init__(
            replica, bank.hidden_size, bank.intermediate_size,
            eps=bank.eps, device='meta', params_dtype=bank.fc1_weight.dtype,
            policy=bank.policy, manual_grad_accumulation=bank.manual_grad_accumulation,
            checkpoint_recomputed_fc2_input=bank.checkpoint_recomputed_fc2_input,
            recompute_fc1_for_backward=bank.recompute_fc1_for_backward,
        )
    elif isinstance(bank, SM120ReleaseKDAQKVFP4Linear):
        replica = SM120ReleaseKDAQKVFP4Linear(device='meta', params_dtype=bank.weight.dtype)
        replica.policy = bank.policy
        replica.manual_grad_accumulation = bank.manual_grad_accumulation
        replica.checkpoint_recomputed_input = bank.checkpoint_recomputed_input
    elif isinstance(bank, SM120ReleaseKDAOFP4Linear):
        replica = SM120ReleaseKDAOFP4Linear(device='meta', params_dtype=bank.weight.dtype)
        replica.policy = bank.policy
        replica.manual_grad_accumulation = bank.manual_grad_accumulation
        replica.checkpoint_recomputed_input = bank.checkpoint_recomputed_input
    else:
        raise TypeError(f'Unsupported loop runtime owner: {type(bank).__name__}')
    _loop_borrow_parameters(replica, bank)
    if isinstance(replica, SM120ReleaseTrunkFP4MLP):
        _loop_install_mlp_observer(replica)
    replica._sm120_last_audited_weight_cache_builds = 0
    replica._sm120_workspace_verified = False
    replica._sr_seed = int(bank._sr_seed + pass_index * (1 << 32))
    replica._loop_forward_calls = 0
    replica._loop_backward_calls = 0
    replica._loop_audited_backward_calls = 0
    replica.train(bank.training)
    return replica


def _loop_attach_owner_pair(bank, bank_index, replica):
    bank._loop_bank_index = int(bank_index)
    bank._loop_forward_calls = 0
    bank._loop_backward_calls = 0
    bank._loop_audited_backward_calls = 0
    # A plain tuple is intentional: self-reference must not register a module cycle.
    object.__setattr__(bank, '_loop_runtime_owners', (bank, replica))


def _loop_install_runtime(model):
    loops = int(getattr(model.config, 'loop_steps', 1))
    model._loop_execution_plan = _loop_slot_plan(len(model.transformer.h), loops)
    if loops == 1:
        return 0
    if getattr(model, '_loop_runtime_installed', False):
        raise RuntimeError('Loop2 runtime cannot be installed twice')
    before = {id(p): p.numel() for p in model.parameters()}
    owners = nn.ModuleDict()
    owner_pairs = []
    for bank_index, block in enumerate(model.transformer.h):
        components = [('mlp', block.mlp)]
        if block.is_kda_layer:
            components += [('qkv', block.attn.qkv_proj), ('o', block.attn.o_proj)]
        for suffix, bank in components:
            if bank._quant_buffers:
                raise RuntimeError('Install Loop2 before the first FP4 forward')
            replica = _loop_new_fp4_runtime(bank, 1)
            _loop_attach_owner_pair(bank, bank_index, replica)
            owners[f'L{bank_index:02d}_{suffix}_R1'] = replica
            owner_pairs.append((bank, replica))
    model.loop_fp4_slots = owners
    model._loop_fp4_owner_pairs = tuple(owner_pairs)
    model._loop_runtime_installed = True
    model._loop_topology_audited = False
    model._loop_forward_chunks = 0
    model._loop_audited_forward_chunks = 0
    after = {id(p): p.numel() for p in model.parameters()}
    if before != after:
        raise RuntimeError('Loop2 installation changed unique model Parameters')
    if len(owner_pairs) != 80:
        raise RuntimeError(f'Loop2 expects 32 MLP + 24 QKV + 24 O banks, got {len(owner_pairs)}')
    _loop_audit_runtime(model, check_buffers=False)
    print('Loop2 runtime installed | stored=32 effective=64 | KDA=48 MLA=16 | '
          'weight_banks=80 execution_owners=160 | unique_parameters_unchanged=True | '
          'shared_weight_cache=True shared_grad_accumulator=True')
    return len(owners)


def _loop_check_temporal_slots(memories):
    """Check the first logical span without transferring tensor contents to host."""
    storage_owner = {}
    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from tensors(item)
    for effective, memory in enumerate(memories):
        for value in tensors(memory):
            if value.requires_grad or value.grad_fn is not None:
                raise RuntimeError('Loop2 historical state must be detached at chunk boundaries')
            if not value.numel():
                continue
            key = (str(value.device), int(value.untyped_storage().data_ptr()))
            previous = storage_owner.setdefault(key, effective)
            if previous != effective:
                raise RuntimeError(f'Loop2 temporal memory aliases effective slots {previous}/{effective}')


def _loop_audit_runtime(model, *, check_buffers: bool):
    if int(getattr(model.config, 'loop_steps', 1)) == 1:
        return
    if not getattr(model, '_loop_runtime_installed', False):
        raise RuntimeError('Loop2 was configured but its runtime was not installed')
    plan = model._loop_execution_plan
    if plan != _loop_slot_plan(32, 2):
        raise RuntimeError('Loop2 effective-depth schedule drifted')
    all_amax = set()
    retained_o_columns = set()
    for bank, replica in model._loop_fp4_owner_pairs:
        if _loop_parameter_bank(replica) is not bank or list(replica.parameters()):
            raise RuntimeError('Loop2 parameter bank alias contract failed')
        for name, p in bank._parameters.items():
            if getattr(replica, name) is not p:
                raise RuntimeError(f'Loop2 Parameter reference was replaced: {name}')
        if bank._quant_buffers is replica._quant_buffers:
            raise RuntimeError('Loop2 amax/workspace dictionaries alias across depth')
        if bank._sr_offset_tensors is replica._sr_offset_tensors or bank._sr_seed == replica._sr_seed:
            raise RuntimeError('Loop2 stochastic-rounding state aliases across depth')
        if getattr(replica, '_cached_weight', None) is not None:
            raise RuntimeError('Loop2 replica owns a redundant quantized weight cache')
        if hasattr(replica, '_cached_w1') and (replica._cached_w1 is not None or replica._cached_w2 is not None):
            raise RuntimeError('Loop2 MLP replica owns redundant quantized weights')
        if getattr(replica, '_weight_grad_accumulator', None) is not None:
            raise RuntimeError('Loop2 replica owns a duplicate weight gradient')
        if getattr(replica, '_parameter_grad_accumulators', {}):
            raise RuntimeError('Loop2 MLP replica owns duplicate weight gradients')
        if not check_buffers:
            continue
        for owner in (bank, replica):
            expected = _longtrain_module_expected_slots(owner)
            if set(owner._quant_buffers) != expected:
                raise RuntimeError(f'Loop2 missing quantization slots: {type(owner).__name__}')
            for buffers in owner._quant_buffers.values():
                for name in ('row_amax', 'column_amax', 'row_amax_next', 'column_amax_next'):
                    p = int(getattr(buffers, name).data_ptr())
                    if p in all_amax:
                        raise RuntimeError('Loop2 delayed-amax storage aliases across owners/slots')
                    all_amax.add(p)
            if isinstance(owner, SM120ReleaseKDAOFP4Linear) and not owner.checkpoint_recomputed_input:
                buffers = owner._quant_buffers['input']
                pair = (int(buffers.column_data.data_ptr()), int(buffers.column_scale.data_ptr()))
                if any(p in retained_o_columns for p in pair):
                    raise RuntimeError('Loop2 retained O activation aliases another effective depth')
                retained_o_columns.update(pair)
    if check_buffers:
        model._loop_topology_audited = True


def _loop_audit_optimizer_boundary(model, microbatches: int):
    if int(getattr(model.config, 'loop_steps', 1)) == 1:
        return
    count = int(microbatches)
    if model._loop_forward_chunks - model._loop_audited_forward_chunks != count:
        raise RuntimeError('Loop2 did not execute exactly one 64-depth trunk per microbatch')
    for bank, replica in model._loop_fp4_owner_pairs:
        for owner in (bank, replica):
            observed = owner._loop_backward_calls - owner._loop_audited_backward_calls
            if observed != count:
                raise RuntimeError(
                    f'Loop2 missing/duplicate FP4 backward: {type(owner).__name__} '
                    f'bank={bank._loop_bank_index} observed={observed}, expected={count}'
                )
            if hasattr(owner, '_loop_mlp_observed_backwards') and owner._loop_mlp_observed_backwards != owner._loop_backward_calls:
                raise RuntimeError('Loop2 MLP callback and autograd invocation counts disagree')
            owner._loop_audited_backward_calls = owner._loop_backward_calls
    model._loop_audited_forward_chunks = model._loop_forward_chunks
    if not model._loop_topology_audited:
        _loop_audit_runtime(model, check_buffers=True)
        print('Loop2 first-step audit: PASS | each slot backward=grad_accum | '
              'no depth-state alias | one shared gradient per Parameter')


def _loop_validate_resume_architecture(saved_config, config):
    saved = saved_config or {}
    wanted = int(getattr(config, 'loop_steps', 1))
    old = int(saved.get('loop_steps', 1))
    if old != wanted:
        raise RuntimeError(
            f'Cannot resume LOOP_STEPS={old} checkpoint as LOOP_STEPS={wanted}. '
            'Use a NEW RUN_DIR; MODEL_WARMSTART allows explicit weights-only initialization.'
        )
    if wanted == 2 and saved.get('loop_runtime_schema') != _LOOP_RUNTIME_SCHEMA:
        raise RuntimeError('Loop2 resume requires matching effective-depth/runtime schema')


def _loop_validate_config(config):
    loops = int(getattr(config, 'loop_steps', 1))
    _loop_slot_plan(int(config.n_layer), loops)
    if loops == 1:
        return
    if (int(config.n_layer), int(config.n_head), int(config.n_embd)) != (32, 20, 1280):
        raise RuntimeError('Loop2 Score requires 32 stored layers / H20 / D1280')
    if not bool(config.landmark_enabled) or not bool(config.mla_use_nope):
        raise RuntimeError('Loop2 Score requires the NoPE Landmark backend')
    if bool(config.hisa_enabled):
        from speed.landmark.hisa_training import validate_hisa_config
        validate_hisa_config(config)
    if bool(config.fp8_enabled):
        raise RuntimeError('Loop2 FP8/TE CUDA Graph state sharing is not qualified')
    if os.environ.get('USE_TORCH_COMPILE', '0') == '1' or os.environ.get('CUDA_GRAPH_MODEL', '0') == '1':
        raise RuntimeError('Loop2 runtime requires eager execution, not compile/CUDA Graphs')
    if os.environ.get('CHECKPOINT_USE_REENTRANT', '0') == '1':
        raise RuntimeError('Loop2 requires non-reentrant checkpointing with captured depth context')
    if os.environ.get('KDA_STRICT_AUDIT', '0') == '1':
        raise RuntimeError('Legacy 32-invocation memo audit cannot certify Loop2; use the built-in Loop2 audits')
    if os.environ.get('SM120_FP4_MANUAL_GRAD_ACCUMULATION', '1') != '1':
        raise RuntimeError('Loop2 production requires shared-bank manual FP4 gradient accumulation')
    if os.environ.get('KDA_MODE', 'r29_fused') != 'r29_fused':
        raise RuntimeError('Loop2 Score is restricted to the validated r29_fused operator family')


def _loop_validate_fp4_cuda_once():
    """Target-device gate: two invocations vs independent FP4 owners.

    Uses the production 16384-row MLP/QKV/O shapes and real custom backwards.
    It checks cache reuse, bank-gradient summation and slot checkpoint replay.
    This is not a full-model convergence, memory-capacity or speed certificate.
    """
    global _LOOP_FP4_CUDA_SELFTEST_DONE
    if _LOOP_FP4_CUDA_SELFTEST_DONE:
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError('Loop2 FP4 CUDA self-test requires the target SM120 GPU')
    classes = (SM120TrunkFP4MLP, SM120KDAQKVFP4Linear, SM120KDAOFP4Linear)
    instance_counts = tuple(c._instance_counter for c in classes)
    errors = {}
    device = torch.cuda.current_device()
    try:
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(202609052)
            for kind in ('mlp', 'qkv', 'o'):
                def factory():
                    if kind == 'mlp':
                        m = SM120ReleaseTrunkFP4MLP(1280,5120,recompute_fc1_for_backward=True)
                        m = m.to(device='cuda', dtype=torch.bfloat16)
                        _loop_install_mlp_observer(m)
                        return m
                    cls = SM120ReleaseKDAQKVFP4Linear if kind == 'qkv' else SM120ReleaseKDAOFP4Linear
                    return cls(device=torch.device('cuda', device), params_dtype=torch.bfloat16)
                bank = factory()
                peer = _loop_new_fp4_runtime(bank, 1)
                _loop_attach_owner_pair(bank, 0, peer)
                references = (factory(), factory())
                names = tuple(bank._parameters)
                for reference, owner in zip(references, (bank, peer)):
                    with torch.no_grad():
                        for name in names:
                            getattr(reference, name).copy_(getattr(bank, name))
                    reference.manual_grad_accumulation = False
                    reference._sr_seed = owner._sr_seed
                def apply_one(m, x, slot):
                    with _loop_depth_scope((0, slot, slot)):
                        # QKV's shared packed input is only safe with its ordinary
                        # non-reentrant checkpoint recomputation ordering point.
                        if kind == 'qkv':
                            return activation_checkpoint(lambda a: m(a), x)
                        return m(x)
                def bridge(y):
                    if kind == 'qkv':
                        return y[..., :1280].contiguous()
                    if kind == 'o':
                        return torch.cat((y, y), dim=-1)
                    return y
                width = 2560 if kind == 'o' else 1280
                # Two microbatches: the second exercises initialized delayed
                # scales / the R29 producer AND accumulates into existing grads.
                for micro in range(2):
                    x0 = torch.randn((1,16384,width), device='cuda',dtype=torch.bfloat16)
                    x = x0.clone().requires_grad_(True)
                    r = x0.clone().requires_grad_(True)
                    # Two original forwards coexist before either backward.
                    y = apply_one(bank, bridge(apply_one(bank, x, 0)), 1)
                    z = apply_one(references[1], bridge(apply_one(references[0], r, 0)), 1)
                    probe = torch.randn_like(y) / math.sqrt(y.numel())
                    (y.float()*probe.float()).sum().backward()
                    (z.float()*probe.float()).sum().backward()
                    if kind == 'mlp':
                        bank.materialize_accumulated_parameter_grads()
                    else:
                        bank.materialize_accumulated_weight_grad()
                    checks = [('output', y, z), ('input_grad', x.grad, r.grad)]
                    for name in names:
                        if getattr(bank,name) is None:
                            continue
                        ga = getattr(references[0],name).grad
                        gb = getattr(references[1],name).grad
                        if ga is None or gb is None or getattr(bank,name).grad is None:
                            raise RuntimeError(f'Loop2 self-test missing gradient: {kind}/{name}')
                        checks.append((name, getattr(bank,name).grad, ga.float()+gb.float()))
                    for name, got, ref in checks:
                        if got is None or ref is None or not torch.isfinite(got).all() or not torch.isfinite(ref).all():
                            raise RuntimeError(f'Loop2 self-test nonfinite/missing tensor: {kind}/{name}')
                        rel = (got.float()-ref.float()).norm() / ref.float().norm().clamp_min(1e-8)
                        err = float(rel)
                        errors[f'{kind}/micro{micro}/{name}'] = err
                        tolerance = 0.025 if name != 'output' else 0.005
                        if err > tolerance:
                            raise RuntimeError(f'Loop2 FP4 self-test {kind}/{name}: relative L2 {err:.6g} > {tolerance}')
                    del y,z,probe,checks,x,r,x0,got,ref
                if bank.weight_cache_builds != 1 or peer.weight_cache_builds != 0:
                    raise RuntimeError('Loop2 self-test did not reuse the bank quantized-weight cache')
                if bank._loop_backward_calls != 2 or peer._loop_backward_calls != 2:
                    raise RuntimeError('Loop2 self-test did not backpropagate through both FP4 invocations')
                if kind == 'mlp':
                    bank.reset_accumulated_parameter_grads()
                else:
                    bank.reset_accumulated_weight_grad()
                del bank,peer,references
            torch.cuda.synchronize()
    finally:
        for cls, old in zip(classes, instance_counts):
            cls._instance_counter = old
    _LOOP_FP4_CUDA_SELFTEST_DONE = True
    print('Loop2 FP4 CUDA self-test: PASS | production_rows=16384 microbatches=2 | '
          'shared-gradient-sum + independent-slot-state + checkpoint-context + cache-reuse | '
          f'max_relative_l2={max(errors.values()):.6g}')
    print('Loop2 qualification boundary: full-model VRAM, throughput and convergence remain unmeasured.')
# END LOOP2 SCORE RUNTIME


def main():
    install_longtrain_signal_handlers()
    torch.set_float32_matmul_precision('high')
    seed_env = os.environ.get("SEED", "").strip()
    if seed_env:
        seed = int(seed_env)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print(f"🎲 Seed fixed: {seed}")

    config = GPTConfig()
    _loop_validate_config(config)
    production_locked_config = (
        int(config.bnb_min_8bit_size), float(config.init_std),
        int(config.vocab_size_multiple), int(config.vocab_size_requested),
        int(config.vocab_size), bool(config.mtp_chain_mask),
        bool(config.mtp_boundary_mask), bool(config.mla_use_nope),
        int(config.fim_min_tokens), float(config.fim_middle_min_frac),
        float(config.fim_middle_max_frac), config.fim_prefix_token,
        config.fim_suffix_token, config.fim_middle_token,
        str(config.loss_backend), float(config.loss_sanity_max),
        int(config.kda_short_conv_kernel_size), bool(config.kda_use_causal_conv1d),
        bool(config.kda_use_fla), str(config.kda_conv_backend),
        int(config.mla_kv_rank), int(config.mla_q_rank),
        int(config.mla_qk_nope_head_dim), int(config.mla_qk_rope_head_dim),
        int(config.mla_v_head_dim), bool(config.mtp_debug_validate_idx),
        bool(config.mtp_compile), str(config.fp8_scope),
        bool(config.landmark_enabled), str(config.landmark_backend),
        int(config.landmark_block_size), int(config.training_real_context_size),
        int(config.mtp_pad_to_multiple),
    )
    if production_locked_config != (
        4096, 0.02, 128, 65536, 65536, True, True, True,
        512, 0.10, 0.40, '<|fim_prefix|>',
        '<|fim_suffix|>', '<|fim_middle|>',
        'cut', 50.0, 4, True, True, 'dao', 256, 256, 48, 16, 64,
        False, False, 'mlp_mla_kda_qkv_o',
        True, 'triton', 64, 16128, 16384,
    ):
        raise RuntimeError(f'Production config drifted: {production_locked_config}')
    # Current production invariants are validated directly below; there is no
    # second legacy "formal recipe" mode.
    device = os.environ.get("DEVICE", "cuda")
    if device != 'cuda':
        raise RuntimeError('Production training requires DEVICE=cuda')
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda requested but CUDA is not available")
    model_dtype_env = os.environ.get("MODEL_DTYPE", "bf16" if str(device).startswith("cuda") else "fp32")
    model_dtype, model_dtype_label = resolve_model_dtype(model_dtype_env, device)
    config.model_dtype = model_dtype_label
    if config.loss_backend not in ("cut", "liger", "chunked"):
        raise RuntimeError("LOSS_BACKEND must be one of: cut, liger, chunked")
    if LOSS_REQUIRE_BACKEND:
        if config.loss_backend == "cut" and not USE_CUT_CE:
            raise RuntimeError(f"LOSS_BACKEND=cut is required but unavailable: {CUT_CE_IMPORT_ERROR}")
        if config.loss_backend == "liger" and not USE_LIGER_FLCE:
            raise RuntimeError(f"LOSS_BACKEND=liger is required but unavailable: {LIGER_FLCE_IMPORT_ERROR}")
    if config.loss_backend == "cut" and USE_CUT_CE:
        # Fail during startup instead of silently changing implementation or
        # filtering policy on a CutCE package upgrade.
        cutce_call_kwargs(ignore_index=-1, reduction="mean")

    if config.fla_expected_version:
        for distribution_name in ("fla-core", "flash-linear-attention"):
            actual_version = FLA_PACKAGE_VERSIONS.get(distribution_name)
            if actual_version != config.fla_expected_version:
                raise RuntimeError(
                    f"FLA_REQUIRE_VERSION={config.fla_expected_version}, but "
                    f"{distribution_name}={actual_version!r}"
                )
    if config.kda_require_fla:
        if not config.kda_use_fla:
            raise RuntimeError("KDA_REQUIRE_FLA=1 conflicts with KDA_USE_FLA=0")
        if not USE_FLA_KDA:
            raise RuntimeError(f"KDA_REQUIRE_FLA=1 but fla-core KDA import failed: {FLA_KDA_IMPORT_ERROR}")
    if config.kda_require_gate_beta_fusion:
        if not config.kda_fuse_gate_beta:
            raise RuntimeError("KDA_REQUIRE_GATE_BETA_FUSION=1 conflicts with KDA_FUSE_GATE_BETA=0")
        if not (USE_FLA_KDA and FLA_KDA_SUPPORTS_GATE_BETA_FUSION):
            raise RuntimeError(
                "KDA_REQUIRE_GATE_BETA_FUSION=1 but chunk_kda does not expose the required "
                f"explicit API; observed signature chain: {FLA_KDA_API_SIGNATURE}"
            )
    if config.kda_require_disable_recompute:
        if not config.kda_disable_internal_recompute:
            raise RuntimeError("KDA_REQUIRE_DISABLE_RECOMPUTE=1 requires KDA_DISABLE_INTERNAL_RECOMPUTE=1")
        if not FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE:
            raise RuntimeError("KDA_REQUIRE_DISABLE_RECOMPUTE=1 but chunk_kda lacks disable_recompute")
    if config.fla_require_tilelang:
        if FLA_BACKEND_DISPATCH_DISABLED:
            raise RuntimeError("FLA_REQUIRE_TILELANG=1 conflicts with FLA_DISABLE_BACKEND_DISPATCH=1")
        if not FLA_TILELANG_ENABLED:
            raise RuntimeError("FLA_REQUIRE_TILELANG=1 conflicts with FLA_TILELANG=0")
        if FLA_PACKAGE_VERSIONS.get("tilelang") is None:
            raise RuntimeError("FLA_REQUIRE_TILELANG=1 but the tilelang distribution is not installed")
        if not FLA_KDA_TILELANG_AVAILABLE:
            raise RuntimeError(
                "FLA_REQUIRE_TILELANG=1 but FLA reports the KDA TileLang backend unavailable; "
                f"detail={FLA_KDA_TILELANG_ERROR!r}. Check CUDA_HOME and nvcc."
            )

    print(
        "Strict backend requirements: "
        f"kda_fla={config.kda_require_fla} | "
        f"gate_beta_fusion={config.kda_require_gate_beta_fusion} | "
        f"tilelang={config.fla_require_tilelang} | "
        f"loss_backend={LOSS_REQUIRE_BACKEND}"
    )
    if TE_RMSNORM_BACKEND not in ("auto", "te", "triton", "eager"):
        raise RuntimeError("RMSNORM_BACKEND must be one of: auto, te, triton, eager")
    if TE_RMSNORM_BACKEND == "te" and not USE_TE:
        print("⚠️ RMSNORM_BACKEND=te requested but Transformer Engine is unavailable; using Triton RMSNorm fallback.")
    if config.activation_checkpoint_mode not in ("selective", "attention", "block", "off", "none", "false", "0"):
        raise RuntimeError("ACTIVATION_CHECKPOINT_MODE must be one of: selective, attention, block, off")
    if config.activation_checkpoint_mode in ("none", "false", "0"):
        config.activation_checkpoint_mode = "off"
    if config.kda_checkpoint_scope in ("attn", "attention-only", "attention_only"):
        config.kda_checkpoint_scope = "attention"
    if config.kda_checkpoint_scope in ("full", "full-block", "full_block"):
        config.kda_checkpoint_scope = "block"
    if config.kda_checkpoint_scope not in ("attention", "block", "mlp"):
        raise RuntimeError("KDA_CHECKPOINT_SCOPE must be one of: attention, block, mlp")
    if int(config.kda_block_checkpoint_stride) < 1:
        raise RuntimeError("KDA_BLOCK_CHECKPOINT_STRIDE must be >= 1")
    config.kda_block_checkpoint_stride = int(config.kda_block_checkpoint_stride)
    config.kda_block_checkpoint_offset = int(config.kda_block_checkpoint_offset) % int(config.kda_block_checkpoint_stride)
    if config.kda_conv_backend in ("causal_conv1d", "causal-conv1d"):
        config.kda_conv_backend = "dao"
    if config.kda_conv_backend in ("pytorch", "eager"):
        config.kda_conv_backend = "torch"
    if config.kda_conv_backend not in ("fla", "dao", "torch", "auto"):
        raise RuntimeError("KDA_CONV_BACKEND must be one of: fla, dao, torch, auto")
    if config.kda_require_fused_conv_l2norm_d128 and not config.kda_fused_conv_l2norm_d128:
        raise RuntimeError(
            "KDA_REQUIRE_FUSED_CONV_L2NORM_D128=1 requires KDA_FUSED_CONV_L2NORM_D128=1"
        )
    if config.kda_fused_conv_l2norm_d128:
        if not USE_KDA_FUSED_CONV_L2NORM_D128:
            raise RuntimeError(
                "KDA_FUSED_CONV_L2NORM_D128=1 but the operator import failed: "
                f"{KDA_FUSED_CONV_L2NORM_IMPORT_ERROR}"
            )
        expected = {
            "block_size": 16384,
            "n_head": 20,
            "kda_head_dim": 128,
            "kda_short_conv_kernel_size": 4,
        }
        mismatches = [
            f"{name}={getattr(config, name)!r} (expected {value!r})"
            for name, value in expected.items()
            if getattr(config, name) != value
        ]
        if mismatches:
            raise RuntimeError(
                "Fused KDA conv+L2Norm production-shape mismatch: " + "; ".join(mismatches)
            )
        if not str(device).startswith("cuda") or model_dtype != torch.bfloat16:
            raise RuntimeError("Fused KDA conv+L2Norm requires CUDA BF16 training")
        if not config.kda_use_fla or not USE_FLA_KDA:
            raise RuntimeError("Fused KDA conv+L2Norm requires the FLA KDA core")
        if not FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM:
            raise RuntimeError(
                "Fused KDA conv+L2Norm requires explicit FLA q_rstd_precomputed/"
                "k_rstd_precomputed support so FP32 KDA gradients are normalized before casting"
            )
        if config.kda_conv_backend not in ("dao", "auto") or not USE_CAUSAL_CONV1D:
            raise RuntimeError(
                "Fused KDA conv+L2Norm backward requires KDA_CONV_BACKEND=dao/auto "
                "and the Dao causal-conv1d extension"
            )
        print(
            "Verified fused KDA conv+L2Norm operator: "
            f"{KDA_FUSED_CONV_L2NORM_TUNING_ID}"
        )
    if config.mla_attention_backend not in ("flash", "sdpa", "auto"):
        raise RuntimeError("MLA_ATTENTION_BACKEND must be one of: flash, sdpa, auto")
    if config.landmark_enabled:
        if config.landmark_backend not in ("triton", "reference"):
            raise RuntimeError("LANDMARK_BACKEND must be one of: triton, reference")
        if int(config.block_size) % int(config.landmark_block_size):
            raise RuntimeError("BLOCK_SIZE must be divisible by LANDMARK_BLOCK_SIZE")
        if int(config.training_real_context_size) != 16128:
            raise RuntimeError(
                f"Production Landmark geometry drifted: real_context={config.training_real_context_size}"
            )
        if config.landmark_backend != "triton":
            raise RuntimeError("Production Landmark training requires LANDMARK_BACKEND=triton")
    if config.hisa_enabled:
        from speed.landmark.hisa_training import validate_hisa_config
        validate_hisa_config(config)
    if config.gated_attention_granularity in ("element", "element-wise", "element_wise"):
        config.gated_attention_granularity = "elementwise"
    if config.gated_attention_granularity in ("head", "head-wise", "head_wise"):
        config.gated_attention_granularity = "headwise"
    if config.gated_attention_activation in ("ns-sigmoid", "nonsparse_sigmoid", "non_sparse_sigmoid"):
        config.gated_attention_activation = "ns_sigmoid"
    if config.gated_attention_granularity not in ("elementwise", "headwise"):
        raise RuntimeError("GATED_ATTENTION_GRANULARITY must be one of: elementwise, headwise")
    if config.gated_attention_activation not in ("sigmoid", "ns_sigmoid"):
        raise RuntimeError("GATED_ATTENTION_ACTIVATION must be one of: sigmoid, ns_sigmoid")
    if config.fp8_recipe in ("tensorwise", "hybrid"):
        config.fp8_recipe = "delayed"
    if config.fp8_recipe in ("rowwise", "rowwise_with_gw_hp"):
        config.fp8_recipe = "current"
    if config.fused_mlp_backend not in ("te",):
        raise RuntimeError("FUSED_MLP_BACKEND must be 'te'")
    if config.fused_mlp_enabled and not USE_TE:
        raise RuntimeError(f"FUSED_MLP=1 requires Transformer Engine: {TE_IMPORT_ERROR}")
    if config.fp8_recipe not in ("delayed", "current", "mxfp8"):
        raise RuntimeError("TE_FP8_RECIPE must be one of: delayed, current, mxfp8")
    if config.fp8_format not in ("hybrid", "e4m3", "e4m3_e5m2", "e4m3_only"):
        raise RuntimeError("TE_FP8_FORMAT must be one of: hybrid, e4m3")
    if config.fp8_amax_compute_algo not in ("max", "most_recent"):
        raise RuntimeError("TE_FP8_AMAX_COMPUTE_ALGO must be one of: max, most_recent")
    if config.fp8_amax_history_len < 1:
        raise RuntimeError("TE_FP8_AMAX_HISTORY_LEN must be >= 1")
    if config.fp8_scope not in ("mlp", "mla_proj", "mlp_mla", "kda_qkv_o", "mlp_kda_qkv_o", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear"):
        raise RuntimeError("FP8_SCOPE must be one of: mlp, mla_proj, mlp_mla, kda_qkv_o, mlp_kda_qkv_o, mlp_mla_kda_qkv_o, attn_proj, all_linear")
    if config.compile_fp8_attention_scope in ("native_mla", "mla-only", "mla_only"):
        config.compile_fp8_attention_scope = "mla"
    if config.compile_fp8_attention_scope in ("kda", "kda-qkv-o", "kda_qkv_o_only"):
        config.compile_fp8_attention_scope = "kda_qkv_o"
    if config.compile_fp8_attention_scope in ("mla+kda", "mla_kda", "mla-kda-qkv-o"):
        config.compile_fp8_attention_scope = "mla_kda_qkv_o"
    if config.compile_fp8_attention_scope not in ("mla", "kda_qkv_o", "mla_kda_qkv_o", "all_attn"):
        raise RuntimeError("COMPILE_FP8_ATTENTION_SCOPE must be one of: mla, kda_qkv_o, mla_kda_qkv_o, all_attn")
    if config.mla_attention_backend == "flash" and not config.landmark_enabled:
        if not USE_FLASH_ATTN:
            raise RuntimeError(f"MLA_ATTENTION_BACKEND=flash requested but flash-attn is unavailable: {FLASH_ATTN_IMPORT_ERROR}")
        mla_q_head_dim = int(config.mla_qk_nope_head_dim) + int(config.mla_qk_rope_head_dim)
        if int(config.mla_v_head_dim) != mla_q_head_dim:
            raise RuntimeError(
                "MLA_ATTENTION_BACKEND=flash requires MLA_V_HEAD_DIM == "
                f"MLA_QK_NOPE_HEAD_DIM + MLA_QK_ROPE_HEAD_DIM ({config.mla_v_head_dim} != {mla_q_head_dim})"
            )
    if config.kimi_linear_enabled and device.startswith("cuda"):
        if config.kda_conv_backend == "fla" and not USE_FLA_CONV:
            raise RuntimeError(f"KDA_CONV_BACKEND=fla requested but fla-core causal_conv1d is unavailable: {FLA_CONV_IMPORT_ERROR}")
        if config.kda_conv_backend == "dao" and not USE_CAUSAL_CONV1D:
            raise RuntimeError(f"KDA_CONV_BACKEND=dao requested but Dao causal-conv1d is unavailable: {CAUSAL_CONV1D_IMPORT_ERROR}")
    if bool(getattr(config, "kda_disable_internal_recompute", False)) and not FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE:
        print(
            "⚠️ KDA_DISABLE_INTERNAL_RECOMPUTE=1 requested, but installed flash-linear-attention "
            "does not expose chunk_kda(disable_recompute=...). Keeping FLA internal recompute enabled."
        )
    if bool(getattr(config, "kda_fuse_gate_beta", True)) and USE_FLA_KDA and not FLA_KDA_SUPPORTS_GATE_BETA_FUSION:
        print(
            "⚠️ Installed flash-linear-attention lacks KDA in-kernel gate/beta fusion; "
            "raw gate/beta are being precomputed in PyTorch. Upgrade FLA for lower memory/overhead."
        )

    if config.mtp_depth < 0:
        raise RuntimeError("MTP_DEPTH must be >= 0")
    if config.mtp_enabled and config.mtp_depth <= 0:
        raise RuntimeError("MTP_ENABLED=1 requires MTP_DEPTH >= 1")
    if config.mtp_loss_weight < 0:
        raise RuntimeError("MTP_LOSS_WEIGHT must be >= 0")
    if int(config.mtp_pad_to_multiple) < 1:
        raise RuntimeError("MTP_PAD_TO_MULTIPLE must be >= 1")
    if config.latent_moe_enabled:
        if config.latent_moe_every_n <= 0:
            raise RuntimeError("LATENT_MOE_EVERY_N must be positive")
        if not (0 < config.latent_moe_latent_dim <= config.n_embd):
            raise RuntimeError("LATENT_MOE_LATENT_DIM must be in (0, N_EMBD]")
        if config.latent_moe_num_experts <= 0:
            raise RuntimeError("LATENT_MOE_NUM_EXPERTS must be positive")
        if not (1 <= config.latent_moe_top_k <= config.latent_moe_num_experts):
            raise RuntimeError("LATENT_MOE_TOP_K must satisfy 1 <= top_k <= num_experts")
        if config.latent_moe_shared_experts < 0:
            raise RuntimeError("LATENT_MOE_SHARED_EXPERTS must be >= 0")
        if config.latent_moe_router_norm not in ("full", "topk"):
            raise RuntimeError("LATENT_MOE_ROUTER_NORM must be 'full' or 'topk'")
        if config.latent_moe_route not in ("grouped", "packed_triton", "fused_top1", "indexed_bmm", "sparse", "dense_all"):
            raise RuntimeError("LATENT_MOE_ROUTE must be 'grouped', 'packed_triton', 'fused_top1', 'indexed_bmm', 'sparse' or 'dense_all'")
        if config.latent_moe_route == "grouped" and not hasattr(torch, "_grouped_mm"):
            raise RuntimeError("LATENT_MOE_ROUTE=grouped requires torch._grouped_mm")
        if config.latent_moe_route == "packed_triton" and not MOE_PERSISTENT_GROUPED_MM_AVAILABLE:
            raise RuntimeError(f"LATENT_MOE_ROUTE=packed_triton unavailable: {MOE_PERSISTENT_GROUPED_MM_IMPORT_ERROR}")
        if config.latent_moe_route == "fused_top1":
            if config.latent_moe_top_k != 1:
                raise RuntimeError("LATENT_MOE_ROUTE=fused_top1 requires LATENT_MOE_TOP_K=1")
            if config.latent_moe_activation not in ("silu", "swish"):
                raise RuntimeError("LATENT_MOE_ROUTE=fused_top1 currently requires LATENT_MOE_ACTIVATION=silu")
            if not MOE_TOP1_FUSED_AVAILABLE:
                raise RuntimeError(f"LATENT_MOE_ROUTE=fused_top1 unavailable: {MOE_TOP1_FUSED_IMPORT_ERROR}")
        if config.latent_moe_intermediate_multiple <= 0:
            raise RuntimeError("LATENT_MOE_INTERMEDIATE_MULTIPLE must be positive")
        if config.latent_moe_chunk_tokens < 0:
            raise RuntimeError("LATENT_MOE_CHUNK_TOKENS must be >= 0")
        if config.latent_moe_index_chunk_tokens <= 0:
            raise RuntimeError("LATENT_MOE_INDEX_CHUNK_TOKENS must be positive")
        if config.latent_moe_aux_loss_weight < 0:
            raise RuntimeError("LATENT_MOE_AUX_LOSS_WEIGHT must be >= 0")
    if config.deepseek_moe_enabled:
        if config.deepseek_moe_every_n <= 0:
            raise RuntimeError("DEEPSEEK_MOE_EVERY_N must be positive")
        if config.deepseek_moe_num_routed_experts <= 0:
            raise RuntimeError("DEEPSEEK_MOE_NUM_ROUTED_EXPERTS must be positive")
        if not (1 <= config.deepseek_moe_top_k <= config.deepseek_moe_num_routed_experts):
            raise RuntimeError("DEEPSEEK_MOE_TOP_K must satisfy 1 <= top_k <= routed experts")
        if config.deepseek_moe_shared_experts < 0:
            raise RuntimeError("DEEPSEEK_MOE_SHARED_EXPERTS must be >= 0")
        if config.deepseek_moe_intermediate <= 0:
            raise RuntimeError("DEEPSEEK_MOE_INTERMEDIATE must be positive")
        if config.deepseek_moe_route not in ("grouped", "packed_triton", "fused_top1", "indexed_bmm", "sparse", "dense_all"):
            raise RuntimeError("DEEPSEEK_MOE_ROUTE must be grouped|packed_triton|fused_top1|indexed_bmm|sparse|dense_all")
        if config.deepseek_moe_route == "grouped" and not hasattr(torch, "_grouped_mm"):
            raise RuntimeError("DEEPSEEK_MOE_ROUTE=grouped requires torch._grouped_mm")
        if config.deepseek_moe_route == "packed_triton" and not MOE_PERSISTENT_GROUPED_MM_AVAILABLE:
            raise RuntimeError(f"DEEPSEEK_MOE_ROUTE=packed_triton unavailable: {MOE_PERSISTENT_GROUPED_MM_IMPORT_ERROR}")
        if config.deepseek_moe_route == "fused_top1":
            if config.deepseek_moe_top_k != 1:
                raise RuntimeError("DEEPSEEK_MOE_ROUTE=fused_top1 requires DEEPSEEK_MOE_TOP_K=1")
            if config.deepseek_moe_activation not in ("silu", "swish"):
                raise RuntimeError("DEEPSEEK_MOE_ROUTE=fused_top1 currently requires SiLU")
            if not MOE_TOP1_FUSED_AVAILABLE:
                raise RuntimeError(f"DEEPSEEK_MOE_ROUTE=fused_top1 unavailable: {MOE_TOP1_FUSED_IMPORT_ERROR}")
        if config.deepseek_moe_aux_loss_alpha < 0 or config.deepseek_moe_device_aux_loss_alpha < 0:
            raise RuntimeError("DeepSeekMoE aux loss coefficients must be >= 0")
        if config.deepseek_moe_num_device_groups <= 0:
            raise RuntimeError("DEEPSEEK_MOE_DEVICE_GROUPS must be positive")
        if config.deepseek_moe_chunk_tokens < 0:
            raise RuntimeError("DEEPSEEK_MOE_CHUNK_TOKENS must be >= 0")
        if config.deepseek_moe_index_chunk_tokens <= 0:
            raise RuntimeError("DEEPSEEK_MOE_INDEX_CHUNK_TOKENS must be positive")

    # Core run-time knobs only.
    micro_batch_size = int(os.environ.get("MICRO_BATCH_SIZE", "2"))
    gradient_accumulation_steps = int(os.environ.get("GRAD_ACCUM_STEPS", "32"))
    max_steps = int(os.environ.get("MAX_STEPS", "50"))
    warmup_steps = int(os.environ.get("WARMUP_STEPS", "10"))
    checkpoint_interval = int(os.environ.get("CHECKPOINT_INTERVAL", "25"))
    save_final_checkpoint = os.environ.get("SAVE_FINAL_CHECKPOINT", "1") == "1"
    log_interval = int(os.environ.get("LOG_INTERVAL", "10"))
    learning_rate = float(os.environ.get("LEARNING_RATE", "1e-4"))
    min_lr = float(os.environ.get("MIN_LR", "1e-5"))
    # Read compile/graph controls before logical-context validation because
    # stateful streaming deliberately rejects both execution modes.
    use_torch_compile = os.environ.get("USE_TORCH_COMPILE", "1") == "1"
    use_cuda_graph_model = os.environ.get("CUDA_GRAPH_MODEL", "0") == "1"
    _KDA_SLOT_GRAPH = os.environ.get("KDA_SLOT_GRAPH", "0") == "1"

    logical_geometry = LogicalContextGeometry.from_total_model_positions(
        chunk_model_positions=int(config.block_size),
        chunk_real_tokens=int(config.training_real_context_size),
        total_model_positions=int(config.logical_context_size),
    )
    logical_geometry.validate_gradient_accumulation(gradient_accumulation_steps)
    logical_context_enabled = logical_geometry.enabled
    if logical_context_enabled:
        if micro_batch_size != 1:
            raise RuntimeError("Logical-context training is qualified only for MICRO_BATCH_SIZE=1")
        if not bool(config.landmark_enabled) or config.landmark_backend != "triton":
            raise RuntimeError("Logical-context training requires exact Triton Landmark Attention")
        if not bool(config.mla_use_nope):
            raise RuntimeError("Logical-context training currently requires MLA_USE_NOPE=1")
        if bool(config.hisa_enabled):
            from speed.landmark.hisa_training import validate_hisa_config
            validate_hisa_config(config)
        if use_torch_compile or use_cuda_graph_model:
            raise RuntimeError(
                "Logical-context stateful training requires USE_TORCH_COMPILE=0 and CUDA_GRAPH_MODEL=0"
            )
        if int(config.logical_history_model_positions) % int(config.landmark_block_size):
            raise RuntimeError("Logical-context history must be Landmark-block aligned")

        remote_top_m = int(getattr(config, "landmark_remote_top_m", 0))
        remote_route_tile = int(getattr(config, "landmark_remote_route_tile", 16))
        remote_route_query_chunk = int(getattr(config, "landmark_remote_route_query_chunk", 2048))
        if remote_top_m not in (0, 16, 32, 64):
            raise RuntimeError("LANDMARK_REMOTE_TOP_M must be one of: 0, 16, 32, 64")
        if remote_route_tile not in (16, 32, 64):
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must be one of: 16, 32, 64")
        if int(config.block_size) % remote_route_tile:
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must divide BLOCK_SIZE")
        if remote_route_query_chunk <= 0:
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK must be positive")
        if remote_top_m > 0:
            if os.environ.get("LANDMARK_BWD_IMPL", "split").lower() != "split":
                raise RuntimeError("Sparse remote Landmark requires LANDMARK_BWD_IMPL=split")
            if str(config.landmark_backend).lower() != "triton":
                raise RuntimeError("Sparse remote Landmark requires LANDMARK_BACKEND=triton")
            if int(config.landmark_block_size) != 64:
                raise RuntimeError("Sparse remote Landmark is qualified only for LANDMARK_BLOCK_SIZE=64")
            if not bool(config.mla_use_nope):
                raise RuntimeError("Sparse remote Landmark currently requires MLA_USE_NOPE=1")
            packed_qk_dim = int(config.mla_qk_nope_head_dim) + int(config.mla_qk_rope_head_dim)
            if packed_qk_dim != 64 or int(config.mla_v_head_dim) != 64:
                raise RuntimeError("Sparse remote Landmark requires packed Q/K and V head dimensions of 64")
            if bool(config.fp8_enabled):
                raise RuntimeError("Sparse remote Landmark is not qualified with FP8_ENABLED=1")
            if bool(config.hisa_enabled):
                validate_hisa_config(config)
            first_remote_blocks = int(config.block_size) // int(config.landmark_block_size)
            if remote_top_m > first_remote_blocks:
                raise RuntimeError(
                    f"LANDMARK_REMOTE_TOP_M={remote_top_m} exceeds the first remote prefix "
                    f"capacity of {first_remote_blocks} blocks"
                )
            if not str(device).startswith("cuda"):
                raise RuntimeError("Sparse remote Landmark requires DEVICE=cuda")
            _validate_sparse_remote_cuda_once(
                top_m=remote_top_m, route_tile=remote_route_tile
            )
    if config.fp8_enabled:
        main_linear_rows = int(micro_batch_size) * int(config.block_size)
        if main_linear_rows % 16 != 0:
            raise RuntimeError(
                "Transformer Engine FP8 requires the flattened Linear input rows to be divisible by 16; "
                f"MICRO_BATCH_SIZE*BLOCK_SIZE={main_linear_rows}."
            )
        if config.fp8_include_mtp and config.mtp_enabled:
            bad_depths = [
                depth for depth in range(1, int(config.mtp_depth) + 1)
                if (
                    int(micro_batch_size)
                    * (
                        (
                            int(config.block_size) - depth
                            + int(config.mtp_pad_to_multiple) - 1
                        )
                        // int(config.mtp_pad_to_multiple)
                        * int(config.mtp_pad_to_multiple)
                    )
                ) % 16 != 0
            ]
            if bad_depths:
                raise RuntimeError(
                    "FP8_INCLUDE_MTP=1 is incompatible with the padded MTP token counts at depths "
                    f"{bad_depths}; set MTP_PAD_TO_MULTIPLE to a TE-compatible value such as 16."
                )
    use_cuda_graph_mtp_cutce = os.environ.get("CUDA_GRAPH_MTP_CUTCE", "0") == "1"
    cuda_graph_cache_quantized_params = (
        os.environ.get("CUDA_GRAPH_CACHE_QUANTIZED_PARAMS", "0") == "1"
    )
    cuda_graph_warmup_iters = int(os.environ.get("CUDA_GRAPH_WARMUP_ITERS", "2"))
    if cuda_graph_warmup_iters < 1:
        raise RuntimeError("CUDA_GRAPH_WARMUP_ITERS must be >= 1")
    if use_cuda_graph_model:
        if device != "cuda":
            raise RuntimeError("CUDA_GRAPH_MODEL=1 requires DEVICE=cuda")
        if not (USE_TE and config.fp8_enabled):
            raise RuntimeError("CUDA_GRAPH_MODEL=1 requires Transformer Engine FP8")
        if use_torch_compile:
            raise RuntimeError("CUDA_GRAPH_MODEL=1 must be tested independently with USE_TORCH_COMPILE=0")
    if use_cuda_graph_mtp_cutce:
        if not use_cuda_graph_model:
            raise RuntimeError("CUDA_GRAPH_MTP_CUTCE=1 requires CUDA_GRAPH_MODEL=1")
        if not CUTCE_FUSE_MAIN_MTP:
            raise RuntimeError("CUDA_GRAPH_MTP_CUTCE=1 requires CUTCE_FUSE_MAIN_MTP=1")
        if not (config.mtp_enabled and config.mtp_depth == 1 and config.mtp_loss_weight > 0.0):
            raise RuntimeError(
                "CUDA_GRAPH_MTP_CUTCE=1 is restricted to the validated depth-1 MTP objective"
            )
    if cuda_graph_cache_quantized_params:
        if not use_cuda_graph_model:
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS=1 requires CUDA_GRAPH_MODEL=1"
            )
        if use_cuda_graph_mtp_cutce:
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS must be tested independently from "
                "the rejected MTP/CutCE graph path"
            )
        if not bool(TE_FP8_CACHE_WEIGHTS):
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS=1 requires TE_FP8_CACHE_WEIGHTS=1"
            )
        if TE_VERSION != "2.17.1" or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS is restricted to the validated "
                f"TE 2.17.1 / SM120 experiment, got TE={TE_VERSION} "
                f"capability={torch.cuda.get_device_capability()}"
            )
    torch_compile_granularity = os.environ.get("TORCH_COMPILE_GRANULARITY", "block").lower()
    if torch_compile_granularity in ("layer", "layers", "layerwise", "layer-wise", "blocks"):
        torch_compile_granularity = "block"
    if torch_compile_granularity in ("whole", "full", "module"):
        torch_compile_granularity = "model"
    if torch_compile_granularity not in ("block", "model"):
        raise RuntimeError("TORCH_COMPILE_GRANULARITY must be one of: block, model")
    use_compile_cudagraphs = os.environ.get("TORCH_COMPILE_CUDAGRAPHS", "1") == "1"
    use_compile_max_autotune = os.environ.get("TORCH_COMPILE_MAX_AUTOTUNE", "1") == "1"
    use_compile_coordinate_descent = os.environ.get("TORCH_COMPILE_COORDINATE_DESCENT", "1") == "1"
    use_compile_dynamic = os.environ.get("TORCH_COMPILE_DYNAMIC", "0") == "1"
    compile_dense_mlp = bool(getattr(config, "compile_dense_mlp", False))
    compile_dense_mlp_include_mtp = bool(getattr(config, "compile_dense_mlp_include_mtp", False))
    compile_dense_mlp_fullgraph = bool(getattr(config, "compile_dense_mlp_fullgraph", True))
    compile_dense_mlp_fp8_policy = str(getattr(config, "compile_dense_mlp_fp8_policy", "skip")).lower()
    compile_fp8_attention_linears = bool(getattr(config, "compile_fp8_attention_linears", False))
    compile_fp8_attention_scope = str(getattr(config, "compile_fp8_attention_scope", "mla")).lower()
    if compile_dense_mlp_fp8_policy in ("static", "static-2d", "static_2d", "split", "split_static"):
        compile_dense_mlp_fp8_policy = "static_split"
    if compile_dense_mlp_fp8_policy not in ("static_split", "linears", "skip", "error", "allow"):
        raise RuntimeError("COMPILE_DENSE_MLP_FP8_POLICY must be one of: static_split, linears, skip, error, allow")
    compile_dense_mlp_static_tokens = int(getattr(config, "compile_dense_mlp_static_tokens", 0))
    if compile_dense_mlp_static_tokens < 0:
        raise RuntimeError("COMPILE_DENSE_MLP_STATIC_TOKENS must be >= 0")
    disable_compile_lru_cache = os.environ.get("TORCH_COMPILE_DISABLE_LRU_CACHE", "1") == "1"
    pin_memory = device == "cuda" and os.environ.get("PIN_MEMORY", "1") == "1"
    non_blocking_transfer = device == "cuda" and os.environ.get("NON_BLOCKING_TRANSFER", "1") == "1"
    dataloader_num_workers = int(os.environ.get("DATALOADER_NUM_WORKERS", "4"))
    dataloader_prefetch_factor = max(1, int(os.environ.get("DATALOADER_PREFETCH_FACTOR", "2")))
    if not _INTEGRATED_LONG_TRAIN and (dataloader_num_workers, dataloader_prefetch_factor) != (4, 4):
        raise RuntimeError('R17 requires dataloader workers/prefetch=4/4')
    if _INTEGRATED_LONG_TRAIN and os.environ.get("LONG_TRAIN_EXACT_DATA", "1") == "1":
        if dataloader_num_workers < 1:
            raise RuntimeError("LONG_TRAIN_EXACT_DATA=1 requires at least one stateless data worker")
    dataloader_persistent_workers = os.environ.get("DATALOADER_PERSISTENT_WORKERS", "1") == "1"
    if dataloader_num_workers < 0:
        raise RuntimeError("DATALOADER_NUM_WORKERS must be >= 0")
    if use_compile_cudagraphs and config.activation_checkpoint_mode != "off":
        print(
            "⚠️ Disabling torch.compile CUDA Graphs because activation checkpointing "
            f"({config.activation_checkpoint_mode}) re-enters forward during backward and can overwrite graph outputs."
        )
        use_compile_cudagraphs = False

    precision_tag = (
        f"tefp8_{config.fp8_recipe}_{config.fp8_scope}"
        if config.fp8_enabled
        else f"{model_dtype_label}"
    )
    shape_tag = f"L{config.n_layer}_D{config.n_embd}_H{config.n_head}"
    if config.kimi_linear_enabled:
        recipe_tag = (
            f"kimi_kda{config.kda_to_mla_ratio}_hd{config.kda_head_dim}_"
            f"mla_r{config.mla_kv_rank}_nope{int(config.mla_use_nope)}_"
            f"gattn{int(config.gated_attention_enabled)}_{config.gated_attention_granularity}_"
            f"{shape_tag}_{precision_tag}_muon_currfim"
        )
    else:
        recipe_tag = (
            f"mla_r{config.mla_kv_rank}_qr{config.mla_q_rank}_"
            f"d{config.mla_qk_nope_head_dim}_{config.mla_qk_rope_head_dim}_"
            f"gattn{int(config.gated_attention_enabled)}_{config.gated_attention_granularity}_"
            f"{shape_tag}_{precision_tag}_muon_currfim"
        )
    checkpoint_path = os.environ.get(
        "CHECKPOINT_PATH",
        f"checkpoint_{recipe_tag}_chunk{config.block_size}_lctx{config.logical_context_size}_mb{micro_batch_size}.pt",
    )
    final_checkpoint_path = os.environ.get(
        "FINAL_CHECKPOINT_PATH",
        f"experiment_{recipe_tag}_chunk{config.block_size}_lctx{config.logical_context_size}_mb{micro_batch_size}.pt",
    )

    tokens_per_step = micro_batch_size * gradient_accumulation_steps * int(getattr(config, "training_real_context_size", config.block_size))

    print(f"🔧 Config: MicroBatch={micro_batch_size}, GradAccum={gradient_accumulation_steps}, LR={learning_rate}, MinLR={min_lr}")
    print(
        "🧠 Logical context: "
        f"total_model_pos={logical_geometry.total_model_positions} | "
        f"total_real_tok={logical_geometry.total_real_tokens} | "
        f"physical_chunk_model_pos={logical_geometry.chunk_model_positions} | "
        f"physical_chunk_real_tok={logical_geometry.chunk_real_tokens} | "
        f"chunks={logical_geometry.chunks} | "
        f"history_model_pos={logical_geometry.history_model_positions} | "
        f"tbptt={'detached-chunk' if logical_context_enabled else 'single-chunk'} | "
        f"remote_top_m={int(getattr(config, 'landmark_remote_top_m', 0))} | "
        f"remote_route_tile={int(getattr(config, 'landmark_remote_route_tile', 16))}"
    )
    kda_layers = sum(1 for i in range(config.n_layer) if is_kimi_kda_layer(config, i))
    mla_layers = config.n_layer - kda_layers
    kda_block_stride = max(1, int(getattr(config, "kda_block_checkpoint_stride", 1)))
    kda_block_offset = int(getattr(config, "kda_block_checkpoint_offset", 0)) % kda_block_stride
    kda_block_ckpt_layers = (
        sum(1 for i in range(kda_layers) if (i % kda_block_stride) == kda_block_offset)
        if bool(getattr(config, "kda_block_checkpoint", False))
        else 0
    )
    effective_kda_gate_beta_fusion = (
        bool(config.kda_fuse_gate_beta)
        and USE_FLA_KDA
        and FLA_KDA_SUPPORTS_GATE_BETA_FUSION
        and device.startswith("cuda")
    )
    effective_kda_norm_gate_fusion = (
        bool(config.kda_fuse_norm_gate)
        and device.startswith("cuda")
        and 0 < int(config.kda_head_dim) <= MAX_FUSED_NORM_GATE_COLS
    )
    effective_kda_causal_conv1d = (
        config.kda_conv_backend in ("dao", "auto")
        and bool(config.kda_use_causal_conv1d)
        and USE_CAUSAL_CONV1D
        and device.startswith("cuda")
        and int(config.kda_short_conv_kernel_size) in (2, 3, 4)
    )
    effective_kda_fused_conv_l2norm = (
        bool(getattr(config, "kda_fused_conv_l2norm_d128", False))
        and USE_KDA_FUSED_CONV_L2NORM_D128
        and device.startswith("cuda")
    )
    effective_kda_fla_conv = (
        config.kda_conv_backend in ("fla", "auto")
        and USE_FLA_CONV
        and device.startswith("cuda")
    )
    effective_kda_conv_backend = (
        "fla" if effective_kda_fla_conv
        else "dao" if effective_kda_causal_conv1d
        else "torch"
    )
    effective_mla_flash_attn = (
        config.mla_attention_backend in ("flash", "auto")
        and USE_FLASH_ATTN
        and device.startswith("cuda")
        and int(config.mla_v_head_dim) == int(config.mla_qk_nope_head_dim) + int(config.mla_qk_rope_head_dim)
    )
    effective_mla_attention_backend = (
        f"landmark_{config.landmark_backend}" if config.landmark_enabled
        else ("flash" if effective_mla_flash_attn else "sdpa")
    )
    max_rmsnorm_dim = max(int(config.n_embd), int(config.mla_kv_rank), int(config.mla_q_rank))
    effective_rmsnorm_backend = "eager"
    if bool(config.fuse_rmsnorm) and TE_RMSNORM_BACKEND != "eager" and device.startswith("cuda"):
        if USE_TE and TE_RMSNORM_BACKEND in ("te", "auto"):
            effective_rmsnorm_backend = "te"
        elif 0 < max_rmsnorm_dim <= MAX_FUSED_RMSNORM_COLS:
            effective_rmsnorm_backend = "triton"
    effective_rmsnorm_fusion = effective_rmsnorm_backend != "eager"
    print(
        f"🧠 Attention: Kimi Linear hybrid={config.kimi_linear_enabled} | KDA={kda_layers} | MLA={mla_layers} | "
        f"layers={config.n_layer} | n_head={config.n_head} | n_embd={config.n_embd} | "
        f"kda_head_dim={config.kda_head_dim} | kda_conv={config.kda_short_conv_kernel_size} | kda_chunk={config.kda_chunk_size} | "
        f"kda_conv_backend={config.kda_conv_backend} | kda_conv_effective={effective_kda_conv_backend} | "
        f"kda_dao_causal_conv1d={effective_kda_causal_conv1d} | "
        f"kda_fused_conv_l2norm={effective_kda_fused_conv_l2norm} | "
        f"kda_gate_beta_fuse={effective_kda_gate_beta_fusion} | "
        f"kda_norm_gate_fuse={effective_kda_norm_gate_fusion} | "
        f"kda_inner_recompute_disabled={bool(getattr(config, 'kda_disable_internal_recompute', False)) and FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE} | "
        f"rmsnorm={effective_rmsnorm_backend} | "
        f"activation_ckpt={config.activation_checkpoint_mode} | "
        f"kda_block_ckpt={kda_block_ckpt_layers}/{kda_layers} | "
        f"kda_ckpt_scope={config.kda_checkpoint_scope} | "
        f"kda_block_stride={kda_block_stride} | kda_block_offset={kda_block_offset} | "
        f"kda_strided_uncheckpointed={config.kda_strided_uncheckpointed} | "
        f"mla_attn_backend={config.mla_attention_backend} | mla_attn_effective={effective_mla_attention_backend} | "
        f"landmark={config.landmark_enabled}/{config.landmark_backend}/block{config.landmark_block_size} | "
        f"chunk_real_ctx={config.training_real_context_size}/chunk_model_pos={config.block_size} | "
        f"logical_real_ctx={config.logical_real_context_size}/logical_model_pos={config.logical_context_size} | "
        f"gated_attn={config.gated_attention_enabled} | gate={config.gated_attention_position}/"
        f"{config.gated_attention_granularity}/head_specific={config.gated_attention_head_specific}/"
        f"{config.gated_attention_activation} | "
        f"mla_nope={config.mla_use_nope} | mla_kv_rank={config.mla_kv_rank} | mla_q_rank={config.mla_q_rank} | "
        f"mla_qk_nope={config.mla_qk_nope_head_dim} | mla_qk_extra={config.mla_qk_rope_head_dim} | mla_v_dim={config.mla_v_head_dim}"
    )
    print(
        f"🔗 Weight tying: {config.tie_embeddings} | init_std={config.init_std} | "
        f"Vocab={config.vocab_size_requested}->{config.vocab_size} (multiple={config.vocab_size_multiple}) | "
        f"Loss backend={config.loss_backend} | fallback chunk={config.lm_head_chunk_size}"
    )
    print(
        "📚 Curriculum fixed: "
        "P0 0-20% W=45/35/20 FIM=0.50/0.00/0.25 | "
        "P1 20-50% W=50/30/20 FIM=0.75/0.00/0.50 | "
        "P2 50-100% W=50/25/25 FIM=1.00/0.00/1.00"
    )
    print(
        f"🧩 FIM fixed: enabled=True | loss_mode={config.fim_loss_mode} | score_eos={config.fim_score_eos} | "
        f"tokens={config.fim_prefix_token},{config.fim_suffix_token},{config.fim_middle_token}"
    )
    print(
        f"🔭 MTP: enabled={config.mtp_enabled} | depth={config.mtp_depth} | "
        f"weight={config.mtp_loss_weight} | chain_mask={config.mtp_chain_mask} | "
        f"boundary_mask={config.mtp_boundary_mask} | compile={config.mtp_compile} | "
        f"checkpoint_block={config.mtp_checkpoint_block} | pad_to_multiple={config.mtp_pad_to_multiple} | "
        f"debug_validate_idx={config.mtp_debug_validate_idx} | shared_embedding=True | shared_lm_head=True"
    )
    latent_alpha = float(config.n_embd) / max(1.0, float(config.latent_moe_latent_dim))
    latent_layers = sum(1 for i in range(config.n_layer) if is_latent_moe_layer(config, i))
    deepseek_moe_layers = sum(1 for i in range(config.n_layer) if is_deepseek_moe_layer(config, i))
    print(
        f"✂️ MoE: disabled | "
        f"LATENT_MOE requested={config.latent_moe_requested} ignored | "
        f"DEEPSEEK_MOE requested={config.deepseek_moe_requested} ignored"
    )
    print(
        f"🧱 MLA checkpoint: block={bool(getattr(config, 'mla_block_checkpoint', True))} | "
        f"MLA layers={mla_layers}"
    )
    print("🧲 Optimizer fixed: Muon + Lion8bit aux")
    print(f"🧮 Model main weight dtype: {model_dtype_label}")
    print(
        f"🔢 Transformer Engine: available={USE_TE} | version={TE_VERSION} | "
        f"FP8={config.fp8_enabled} | recipe={config.fp8_recipe}/{config.fp8_format} | "
        f"scope={config.fp8_scope} | cache_weights={config.fp8_cache_weights} | "
        f"include_mtp={config.fp8_include_mtp} | RMSNorm={effective_rmsnorm_backend}"
    )
    kda_o_memory_mode = (
        "shared-replay" if _R26_RECOMPUTE_KDA_O_INPUT
        else ("row-shared+column-retained" if _R28_KDA_O_WGRAD_ONLY else "private-full")
    )
    print(
        "🧠 R29 memory: "
        f"MLP_q_ln={'ephemeral' if _R26_EPHEMERAL_MLP_Q_LN else 'retained'} | "
        f"MLP_fc2={'shared-recompute' if _R26_EPHEMERAL_MLP_FC2_INPUT else 'legacy'} | "
        f"MLA_MLP_outer_ckpt={int(_R28_MLA_MLP_OUTER_CHECKPOINT)} | "
        f"KDA_O={kda_o_memory_mode} | "
        f"KDA_memo_cache={24-len(_R26_KDA_MEMO_RECOMPUTE_LAYERS)}/24/tri-packed(2080/4096) | "
        f"FP8={'off' if not config.fp8_enabled else 'on'}"
    )
    print(
        "⚡ R29 dataflow: "
        f"wgrad_lanes={_WGRAD_LANES} | weight_prefetch={int(_R22_FP4_WEIGHT_PREFETCH)} | "
        f"conv_bwd={'split-dqdkdv/no-dconv' if _R29_SPLIT_CONV_BWD else f'legacy-pack-BT{_BWD_BT}/W{_BWD_WARPS}'} | "
        f"fc1_producer={'dot_scaled+bf16+silu+fp4' if _R29_FUSED_FC1_SILU_FP4 else 'legacy-cublas+quant'} | "
        f"muon_schedule={os.environ.get('MUON_MATRIX_SCHEDULE', 'production')}/group={R22_MUON_GROUP_SIZE} | "
        "speculative_prefetch/grouped_muon/BT32=off"
    )
    print(
        f"🧬 Fusion islands: MLP={config.fused_mlp_enabled}:{config.fused_mlp_backend} | "
        f"MLA_QK_RoPE_pack={config.mla_fuse_qkv_rope_pack} | "
        f"MLA_gate_o_proj={config.mla_fuse_gate_o_proj}"
    )
    print(
        f"🧱 DenseMLP compile: enabled={compile_dense_mlp} | "
        f"include_mtp={compile_dense_mlp_include_mtp} | fullgraph={compile_dense_mlp_fullgraph} | "
        f"fp8_policy={compile_dense_mlp_fp8_policy} | "
        f"fp8_attn_compile={compile_fp8_attention_linears}:{compile_fp8_attention_scope}"
    )
    print(f"📦 Global Batch Size = {micro_batch_size * gradient_accumulation_steps}")
    print(f"Loop architecture | stored_layers={config.n_layer} | loop_steps={config.loop_steps} | "
          f"effective_layers={config.n_layer * config.loop_steps} | KDA={kda_layers * config.loop_steps} | "
          f"MLA={mla_layers * config.loop_steps} | MTP_calls=1 | depth_gradient=full | time_gradient=chunk_TBPTT")
    print(f"🧮 Tokens/Step = {tokens_per_step:,}")
    print(f"🎯 Target Steps: {max_steps}")
    if getattr(config, "latent_moe_requested", False) or getattr(config, "deepseek_moe_requested", False):
        print("✂️ MoE env vars were requested but are ignored in this no-MoE build.")


    if int(config.loop_steps) > 1:
        _loop_validate_fp4_cuda_once()
        if os.environ.get("LOOP_SELFTEST_ONLY", "0") == "1":
            print("Loop2 self-test-only run finished; no dataset or training checkpoint touched.")
            return
    model = GPT(config).to(device=device, dtype=model_dtype)
    install_sm120_kda_qkv_fp4(model, config)
    install_sm120_kda_o_fp4(model, config)
    configure_r20_exact_mla8_model(model, config)
    verify_sm120_trunk_fp4_model(model, config)
    verify_sm120_kda_qkv_fp4_model(model, config)
    verify_sm120_kda_o_fp4_model(model, config)
    actual_kda = sum(1 for block in model.transformer.h if getattr(block.attn, "attention_kind", "") == "kda")
    actual_mla = sum(1 for block in model.transformer.h if getattr(block.attn, "attention_kind", "") == "native_mla")
    actual_latent_moe = sum(1 for block in model.transformer.h if getattr(block, "is_latent_moe_layer", False))
    actual_deepseek_moe = sum(1 for block in model.transformer.h if getattr(block, "is_deepseek_moe_layer", False))
    if (actual_kda, actual_mla) != (24, 8):
        raise RuntimeError(
            f"Production attention layout mismatch: actual KDA/MLA={actual_kda}/{actual_mla}, expected 24/8"
        )
    print(f"🧠 Actual attention layers: KDA={actual_kda} | Native-MLA={actual_mla} / {config.n_layer}")
    print(f"🧱 Actual FFN layers: DenseMLP={config.n_layer} / {config.n_layer} | MoE=disabled")
    print(
        "🔬 Kimi Linear shape contract: "
        f"KDA q/k/v=[B,T,{config.n_head},{config.kda_head_dim}], state=[B,{config.n_head},{config.kda_head_dim},{config.kda_head_dim}] | "
        f"MLA q=[B,T,{config.n_head},{config.mla_qk_nope_head_dim + config.mla_qk_rope_head_dim}], "
        f"compressed_kv=[B,T,{config.mla_kv_rank}], "
        f"k_extra=[B,T,1,{config.mla_qk_rope_head_dim}], "
        f"v=[B,T,{config.n_head},{config.mla_v_head_dim}], NoPE={config.mla_use_nope}, "
        f"SDPA_G1_gate={'[B,T,H,Dv]' if config.gated_attention_granularity == 'elementwise' and config.gated_attention_head_specific else '[broadcast]'} "
        f"fused_into_query_side_projection=True"
    )

    model = apply_fp8_training_if_enabled(model, config)
    configure_r20_exact_mla8_model(model, config)
    verify_sm120_kda_qkv_fp4_model(model, config)
    verify_sm120_kda_o_fp4_model(model, config)
    _loop_install_runtime(model)
    if os.environ.get('SM120_FP4_MODEL_CONSTRUCTION_ONLY', '0') == '1':
        print('SM120 FP4 R17 exact-full post-FP8 model-construction smoke passed')
        return

    liger_flce_loss = build_liger_flce_loss(ignore_index=-1)
    if config.loss_backend == "liger" and liger_flce_loss is not None:
        liger_flce_loss = liger_flce_loss.to(device)
        print("🧩 Loss selected: Liger FusedLinearCrossEntropyLoss.")
    elif config.loss_backend == "cut" and USE_CUT_CE:
        print(
            "🧩 Loss selected: Cut Cross Entropy "
            f"version={CUT_CE_VERSION} | impl={CUTCE_IMPL} | filter_eps={CUTCE_FILTER_EPS} | "
            f"sm120_static={CUTCE_SM120_STATIC_TUNED}:{CUTCE_SM120_STATIC_TUNING_ID} | "
            f"fuse_main_mtp={CUTCE_FUSE_MAIN_MTP}."
        )
    else:
        print("🧩 Loss selected: safe eager chunked CE outside torch.compile.")

    optimizer = build_optimizer(model, config, learning_rate=learning_rate, weight_decay=0.0)
    verify_r17_optimizer_topology(optimizer)

    from speed.runtime_contracts import production_parameter_bounds
    n_params = sum(p.numel() for p in model.parameters())
    contract_low, contract_high = production_parameter_bounds(
        model.transformer.wte.num_embeddings,
        model.transformer.wte.embedding_dim,
        model.lm_head.weight is model.transformer.wte.weight,
    )
    if not (contract_low <= n_params <= contract_high):
        raise RuntimeError(
            f"Production parameter-count contract failed: {n_params:,} is outside "
            f"[{contract_low:,}, {contract_high:,}]"
        )
    remote_backend_tag = (
        "exact"
        if int(getattr(config, "landmark_remote_top_m", 0)) == 0
        else (
            f"sparse_top{int(config.landmark_remote_top_m)}_"
            f"tile{int(config.landmark_remote_route_tile)}"
        )
    )
    if config.hisa_enabled:
        remote_backend_tag = (f"hisa_blocks{config.hisa_block_top_m}_tokens{config.hisa_token_top_k}_"
                              f"tile{config.landmark_remote_route_tile}")
    print("Performance backends | landmark_bwd=" + os.environ.get("LANDMARK_BWD_IMPL", "split")
          + f" | landmark_remote={remote_backend_tag}"
          + f" | cutce_dense_ignore={CUTCE_DENSE_IGNORE} | filter_eps={CUTCE_FILTER_EPS}"
          + " | kda_logical_conv="
          + ("fused_l2norm+split_dao_bwd" if (_KDA_LOGICAL_FUSED_CONV and config.kda_fused_conv_l2norm_d128)
             else "dao+l2norm")
          + f" | kda_logical_a_memo={int(_KDA_LOGICAL_A_MEMO)}")
    print(f"📏 Parameters: {n_params/1e6:.2f}M")
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_dtype_counts = {}
    for p in model.parameters():
        param_dtype_counts[str(p.dtype).replace("torch.", "")] = param_dtype_counts.get(str(p.dtype).replace("torch.", ""), 0) + p.numel()
    param_dtype_s = ", ".join(f"{k}:{v/1e6:.2f}M" for k, v in sorted(param_dtype_counts.items()))
    print(f"📏 Parameter storage: {param_bytes/1024**3:.2f}GB | dtypes={param_dtype_s}")
    with torch.no_grad():
        emb_std = model.transformer.wte.weight.detach().float().std().item()
        emb_absmax = model.transformer.wte.weight.detach().float().abs().max().item()
        print(f"🔎 Embedding/lm_head stats before load: std={emb_std:.5f} | absmax={emb_absmax:.5f}")

    start_step = 0
    resume_ckpt = None
    checkpoint_available = os.path.exists(checkpoint_path) or (
        _INTEGRATED_LONG_TRAIN and os.path.exists(checkpoint_path + ".prev")
    )
    if checkpoint_available:
        # Raw Muon state must never be materialized on CUDA by torch.load.
        resume_ckpt = load_checkpoint(checkpoint_path, map_location='cpu')
        _loop_validate_resume_architecture(resume_ckpt.get('config'), config)
        schema = int(resume_ckpt.get('checkpoint_schema', 1))
        load_model_state_for_resume(
            model, resume_ckpt['model'],
            require_backend_state=(_INTEGRATED_LONG_TRAIN and schema >= LONGTRAIN_BACKEND_STATE_SCHEMA),
        )
        if FUSED_MLP_STATE_MIGRATED:
            raise RuntimeError(
                "This checkpoint predates fused TE LayerNormMLP. Model tensors were convertible, "
                "but optimizer parameter ordering is not guaranteed. Move it to MODEL_WARMSTART "
                "and start a new optimizer/checkpoint path."
            )
        optimizer.load_state_dict(resume_ckpt['opt'])
        start_step = int(resume_ckpt['step'])
        if _INTEGRATED_LONG_TRAIN and schema >= LONGTRAIN_BACKEND_STATE_SCHEMA:
            stage_sm120_fp4_training_state(model, resume_ckpt['fp4_runtime'])
            restore_longtrain_runtime_step(start_step, resume_ckpt.get('runtime_state'))
        elif _INTEGRATED_LONG_TRAIN:
            restore_longtrain_runtime_step(start_step, None)
            print(
                "⚠️ Legacy long-train resume: FP4 delayed-amax/SR state starts fresh; "
                "this migration is not bit-exact."
            )
        print(f"🔄 Resumed from {checkpoint_path} at step {start_step} schema={schema}")
        append_longtrain_metric({
            "event": "resume", "step": int(start_step), "schema": int(schema),
            "checkpoint": os.path.abspath(checkpoint_path),
        })
    else:
        model_warmstart = os.environ.get("MODEL_WARMSTART", "").strip()
        if model_warmstart:
            if not os.path.exists(model_warmstart):
                raise FileNotFoundError(f"MODEL_WARMSTART was set, but file does not exist: {model_warmstart}")
            # Model-only warm start must not materialize a full checkpoint optimizer on CUDA.
            ckpt = _torch_load_checkpoint_file(model_warmstart, map_location='cpu')
            state = ckpt.get("model", ckpt)
            missing, unexpected, skipped = load_matching_model_weights(model, state)
            print(f"🌱 Model-only warm-started matching weights from {model_warmstart}; optimizer state was intentionally reset.")
            print(f"   Loaded keys: {len(state) - len(skipped)} | Skipped keys: {len(skipped)}")
            if missing:
                print(f"   Missing keys during model warm-start: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
            if unexpected:
                print(f"   Unexpected keys during model warm-start: {unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}")
        else:
            print("🌱 Fresh init for fixed full-MLA Muon curriculum recipe.")

    with torch.no_grad():
        emb_std = model.transformer.wte.weight.detach().float().std().item()
        emb_absmax = model.transformer.wte.weight.detach().float().abs().max().item()
        print(f"🔎 Embedding/lm_head stats after load: std={emb_std:.5f} | absmax={emb_absmax:.5f}")
        if emb_std > 0.10:
            raise RuntimeError(
                f"Embedding std is too large for tied lm_head: std={emb_std:.5f}. "
                "This usually means an old untied checkpoint or bad initialization was loaded."
            )

    compile_options = build_compile_options(
        use_compile_max_autotune,
        use_compile_cudagraphs,
        use_compile_coordinate_descent,
    )
    compile_lru_cache_disabled = False
    if (use_torch_compile or compile_dense_mlp or compile_fp8_attention_linears) and disable_compile_lru_cache:
        compile_lru_cache_disabled = maybe_disable_torch_compile_lru_cache()

    compiled_fp8_attention_count = 0
    compiled_fp8_attention_samples = []
    if compile_fp8_attention_linears:
        local_attn_compile_options = dict(compile_options)
        local_attn_compile_options["triton.cudagraphs"] = False
        compiled_fp8_attention_count, compiled_fp8_attention_samples = compile_fp8_attention_linears_inplace(
            model,
            local_attn_compile_options,
            compile_dynamic=use_compile_dynamic,
            scope=compile_fp8_attention_scope,
        )
        print(
            "🧱 FP8 attention Linear compile: enabled | "
            f"scope={compile_fp8_attention_scope} | compiled_linears={compiled_fp8_attention_count} | "
            f"dynamic={use_compile_dynamic} | cuda_graphs=False | "
            f"max_autotune={use_compile_max_autotune} | coordinate_descent={use_compile_coordinate_descent}"
        )
        if compiled_fp8_attention_samples:
            print("   FP8 attention compiled sample modules: " + ", ".join(compiled_fp8_attention_samples[:16]) + (" ..." if len(compiled_fp8_attention_samples) > 16 else ""))
        if compiled_fp8_attention_count == 0:
            print("   ⚠️ FP8 attention Linear compile requested but no matching Transformer Engine Linear attention modules were found.")
    else:
        print("🧱 FP8 attention Linear compile: disabled")

    compiled_dense_mlp_count = 0
    compiled_dense_mlp_samples = []
    skipped_fp8_mlp_samples = []
    compiled_fp8_linear_samples = []
    if compile_dense_mlp:
        local_mlp_compile_options = dict(compile_options)
        local_mlp_compile_options["triton.cudagraphs"] = False
        compiled_dense_mlp_count, compiled_dense_mlp_samples, skipped_fp8_mlp_samples, compiled_fp8_linear_samples = compile_dense_mlp_inplace(
            model,
            local_mlp_compile_options,
            compile_dynamic=use_compile_dynamic,
            fullgraph=compile_dense_mlp_fullgraph,
            include_mtp=compile_dense_mlp_include_mtp,
            fp8_policy=compile_dense_mlp_fp8_policy,
            static_tokens=compile_dense_mlp_static_tokens,
        )
        print(
            "🧱 DenseMLP compile: enabled | "
            f"compiled_units={compiled_dense_mlp_count} | "
            f"compiled_fp8_linears={len(compiled_fp8_linear_samples)} | "
            f"skipped_fp8_mlp={len(skipped_fp8_mlp_samples)} | "
            f"fp8_policy={compile_dense_mlp_fp8_policy} | "
            f"static_tokens={compile_dense_mlp_static_tokens} | "
            f"include_mtp={compile_dense_mlp_include_mtp} | "
            f"fullgraph={compile_dense_mlp_fullgraph} | "
            f"dynamic={use_compile_dynamic} | "
            f"cuda_graphs=False | max_autotune={use_compile_max_autotune} | "
            f"coordinate_descent={use_compile_coordinate_descent}"
        )
        if compiled_dense_mlp_samples:
            print("   DenseMLP compile sample units: " + ", ".join(compiled_dense_mlp_samples))
        if compiled_fp8_linear_samples:
            print(
                "   DenseMLP compiled Transformer Engine Linear units: "
                + ", ".join(compiled_fp8_linear_samples[:8])
                + (" ..." if len(compiled_fp8_linear_samples) > 8 else "")
            )
        if skipped_fp8_mlp_samples:
            print(
                "   DenseMLP compile skipped Transformer Engine modules: "
                + ", ".join(skipped_fp8_mlp_samples[:8])
                + (" ..." if len(skipped_fp8_mlp_samples) > 8 else "")
            )
    else:
        print("🧱 DenseMLP compile: disabled")

    if use_torch_compile and torch_compile_granularity == "model":
        model_compiled = torch.compile(
            model,
            backend="inductor",
            dynamic=use_compile_dynamic,
            options=compile_options,
        )
        print(
            "🧱 torch.compile: enabled | granularity=model | "
            f"dynamic={use_compile_dynamic} | lru_cache_disabled={compile_lru_cache_disabled} | "
            f"cuda_graphs={use_compile_cudagraphs} | "
            f"max_autotune={use_compile_max_autotune} | "
            f"coordinate_descent={use_compile_coordinate_descent}"
        )
    elif use_torch_compile and torch_compile_granularity == "block":
        n_compiled_blocks = compile_transformer_blocks_inplace(
            model,
            compile_options,
            compile_dynamic=use_compile_dynamic,
        )
        model_compiled = model
        print(
            "🧱 torch.compile: enabled | granularity=block | "
            f"compiled_blocks={n_compiled_blocks} | "
            f"dynamic={use_compile_dynamic} | lru_cache_disabled={compile_lru_cache_disabled} | "
            f"cuda_graphs={use_compile_cudagraphs} | "
            f"max_autotune={use_compile_max_autotune} | "
            f"coordinate_descent={use_compile_coordinate_descent}"
        )
    else:
        model_compiled = model
        print("🧱 torch.compile: disabled; eager transformer body.")

    mtp_forward = model.compute_mtp_dense_targets
    use_mtp_compile = (
        bool(getattr(config, "mtp_enabled", False))
        and bool(getattr(config, "mtp_compile", True))
    )
    if use_mtp_compile:
        mtp_forward = torch.compile(
            model.compute_mtp_dense_targets,
            backend="inductor",
            dynamic=use_compile_dynamic,
            options=compile_options,
        )
    print(
        "🧱 MTP forward: "
        f"{'compiled' if use_mtp_compile else 'eager'} | "
        f"enabled={config.mtp_enabled} | "
        f"compile={getattr(config, 'mtp_compile', True)} | "
        f"debug_validate_idx={getattr(config, 'mtp_debug_validate_idx', False)}"
    )

    cuda_graph_captured = False
    _slot_graph = {
        'modules': None,
        'graphed': None,
        'captured': False,
    }
    model_eager_forward = None
    mtp_cutce_graph_module = None
    mtp_cutce_graphed = None
    if use_cuda_graph_model:
        if not hasattr(te, "make_graphed_callables"):
            raise RuntimeError("CUDA_GRAPH_MODEL=1 requested, but this Transformer Engine lacks make_graphed_callables")
        # Capture after one genuine optimizer step. That gives TE a normal
        # first-microbatch weight-cache refresh and avoids synthetic FP8 state.
        # The conservative path keeps the first microbatch eager.  TE 2.17.1's
        # cache_quantized_params path is tested separately and can select weight
        # refresh/reuse through a device-side flag in the same CUDA graph.
        model_eager_forward = model_compiled.forward
        planned_graph_microbatches = (
            gradient_accumulation_steps
            if cuda_graph_cache_quantized_params
            else max(0, gradient_accumulation_steps - 1)
        )
        print(
            "TE CUDA graph: armed after optimizer step 1 | "
            f"warmup_iters={cuda_graph_warmup_iters} | "
            f"planned_coverage={planned_graph_microbatches}/{gradient_accumulation_steps} | "
            f"cache_quantized_params={cuda_graph_cache_quantized_params} | "
            f"mtp_cutce={use_cuda_graph_mtp_cutce}"
        )
    else:
        print("TE CUDA graph: disabled")

    tokenizer_name = os.environ.get("TOKENIZER", "/home/zjr1236/data/tokenizer_64k/tokenizer.json")
    tokenizer_use_fast = os.environ.get("TOKENIZER_USE_FAST", "1") == "1"
    if not tokenizer_use_fast:
        raise RuntimeError("SBSTRUCT1 production requires TOKENIZER_USE_FAST=1")
    tokenizer_path = Path(tokenizer_name).expanduser().resolve()
    if tokenizer_path.is_file():
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_path),
            pad_token="<|pad|>", bos_token="<|bos|>", eos_token="<|eos|>", unk_token="<|unk|>",
        )
    elif tokenizer_path.is_dir():
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), use_fast=True, local_files_only=True)
    else:
        raise RuntimeError(f"Structured tokenizer path does not exist: {tokenizer_path}")
    if not bool(getattr(tokenizer, "is_fast", False)):
        raise RuntimeError("SBSTRUCT1 training requires the fast tokenizer backend")
    tokenizer.model_max_length = int(1e30)
    if tokenizer.pad_token is None: tokenizer.pad_token = "<|pad|>"
    if tokenizer.bos_token is None: tokenizer.bos_token = "<|bos|>"
    if tokenizer.eos_token is None: tokenizer.eos_token = "<|eos|>"
    if tokenizer.unk_token is None: tokenizer.unk_token = "<|unk|>"
    structured_special_ids = validate_tokenizer_contract(tokenizer)
    if len(tokenizer) != 65536 or int(config.vocab_size) != 65536:
        raise RuntimeError(
            f"Strict 64K tokenizer/model contract failed: tokenizer={len(tokenizer)} model_vocab={config.vocab_size}; expected 65536"
        )
    tokenizer_sha256 = _sha256_file(str(tokenizer_path)) if tokenizer_path.is_file() else hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode("utf-8")).hexdigest()
    print(
        f"🔤 Structured tokenizer vocab={len(tokenizer)} | model vocab={config.vocab_size} | "
        f"sha256={tokenizer_sha256[:16]}..."
    )

    fim_token_ids = {
        "prefix": resolve_single_token_id(tokenizer, config.fim_prefix_token, "FIM_PREFIX_TOKEN"),
        "suffix": resolve_single_token_id(tokenizer, config.fim_suffix_token, "FIM_SUFFIX_TOKEN"),
        "middle": resolve_single_token_id(tokenizer, config.fim_middle_token, "FIM_MIDDLE_TOKEN"),
    }
    expected_fim = {"prefix": 4, "middle": 5, "suffix": 6}
    for key, expected in expected_fim.items():
        if int(fim_token_ids[key]) != expected:
            raise RuntimeError(f"FIM special id drift for {key}: expected {expected}, got {fim_token_ids[key]}")
    print(
        "🧩 Online semantic FIM token ids | "
        f"prefix={fim_token_ids['prefix']} middle={fim_token_ids['middle']} suffix={fim_token_ids['suffix']}"
    )

    # Raw multi-source mode is the default data plane; set RAW_DATA_SOURCES=0
    # to require the SBSTRUCT1 structured loader.
    raw_data_env = os.environ.get("RAW_DATA_SOURCES", "1").strip()
    raw_mode = raw_data_env not in ("0", "false", "False")
    structured_data_path = str(Path(os.environ.get(
        "STRUCTURED_DATA_PATH", "/home/zjr1236/data/pretrain_semantic_structured_1b"
    )).expanduser().resolve())
    if raw_mode:
        # Original pre-structured datasets (order: code, web, math_nemotron, math_finemath, academic, wiki).
        sources = [
            "/mnt/D/data/stack-v3",
            "/mnt/D/data/fineweb-edu-ms-200B/sample/350BT",
            "/mnt/D/data/raw/Nemotron-CC-Math-v1/4plus_MIND",
            "/mnt/D/data/raw/finemath/finemath-3plus",
            "/mnt/D/data/raw/pes2o/data/v3",
            "/mnt/D/data/raw/wikipedia/snapshots/master/20231101.en",
        ]
        missing = [p for p in sources if not os.path.isdir(p)]
        if missing:
            raise RuntimeError(f"RAW_DATA_SOURCES directories missing: {missing}")
        raw_source_weights = [0.20, 0.45, 0.125, 0.125, 0.07, 0.03]
        print(f"Training data: RAW multi-source mode ({len(sources)} datasets, RAW_DATA_SOURCES=1)")
        for p in sources:
            print(f"  - {p}")
    else:
        if not os.path.isdir(structured_data_path):
            raise RuntimeError(f"STRUCTURED_DATA_PATH does not exist: {structured_data_path}")
        sources = [structured_data_path]
        print(f"Training data: SBSTRUCT1={structured_data_path}")

    validation_path = os.environ.get("LONG_TRAIN_VALIDATION_PATH", "").strip()
    if validation_path and raw_mode:
        print("⚠️ RAW_DATA_SOURCES mode: structured web-holdout validation unavailable; ignoring LONG_TRAIN_VALIDATION_PATH")
        validation_path = ""
    validation_info = None
    validation_groups = int(os.environ.get("LONG_TRAIN_VALIDATION_GROUPS", "4"))
    validation_seed = int(os.environ.get("LONG_TRAIN_VALIDATION_SEED", "1234"))
    if validation_path:
        if not _INTEGRATED_LONG_TRAIN or validation_groups <= 0:
            raise RuntimeError("holdout validation requires LONG_TRAIN=1 and positive validation groups")
        if os.environ.get("MODEL_WARMSTART", "").strip():
            raise RuntimeError("holdout validation requires fresh initialization, not a model warm-start")
        from speed.training_metrics import paired_web_holdout

        validation_path = str(Path(validation_path).expanduser().resolve())
        validation_info = paired_web_holdout(structured_data_path, validation_path)
        if validation_info["validation_base_tokens"] < validation_groups * logical_geometry.total_real_tokens:
            raise RuntimeError("holdout has fewer base tokens than the requested full logical groups")
        validation_info["dataset_manifest"] = _dataset_manifest_signature(validation_path)
        validation_info["logical_groups"] = validation_groups
        validation_info["data_seed"] = validation_seed
        print(
            f"Fixed web-only holdout: split={validation_info['split_id'][:12]} "
            f"groups={validation_groups} tokens~={validation_groups * logical_geometry.total_real_tokens:,} "
            f"path={validation_path}"
        )

    # Source token mix is frozen by the validated dataset (code/web/math = 20/55/25).
    # R24 keeps only its FIM curriculum: code/web/math FIM probabilities evolve by phase.
    curriculum_fim_ratios = [
        parse_csv_floats(config.curriculum_phase0_fim, 3, "CURRICULUM_PHASE0_FIM"),
        parse_csv_floats(config.curriculum_phase1_fim, 3, "CURRICULUM_PHASE1_FIM"),
        parse_csv_floats(config.curriculum_phase2_fim, 3, "CURRICULUM_PHASE2_FIM"),
    ]
    if raw_mode:
        # Map (code, web, math) phase ratios onto the six raw sources
        # (code, web, math_nemotron, math_finemath, academic, wiki).
        curriculum_fim_ratios = [[c, w, m, m, 0.0, 0.0] for c, w, m in curriculum_fim_ratios]
    checkpoint_config = build_checkpoint_config(config, str(tokenizer_path), sources)
    if raw_mode:
        checkpoint_config["structured_data"] = {
            "schema": "RAW_MULTISOURCE_V1",
            "fim_policy": "online_training",
            "source_mix": "rebuild250b_quotas_code20_web45_math25_acad7_wiki3",
            "tokenizer_sha256": tokenizer_sha256,
            "special_token_ids": {k: int(v) for k, v in structured_special_ids.items()},
        }
    else:
        checkpoint_config["structured_data"] = {
            "schema": "SBSTRUCT1",
            "fim_policy": "online_training",
            "source_mix": "fixed_dataset_code20_web55_math25",
            "tokenizer_sha256": tokenizer_sha256,
            "special_token_ids": {k: int(v) for k, v in structured_special_ids.items()},
        }
    checkpoint_config["training"] = {
        "micro_batch_size": int(micro_batch_size),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "max_steps": int(max_steps),
        "learning_rate": float(learning_rate),
        "min_lr": float(min_lr),
        "warmup_steps": int(warmup_steps),
        "muon_lr": float(config.muon_lr),
        "muon_momentum": float(config.muon_momentum),
        "muon_ns_steps": int(config.muon_ns_steps),
        "muon_nesterov": bool(config.muon_nesterov),
        "muon_weight_decay": float(config.muon_weight_decay),
        "muon_aux_weight_decay": float(config.muon_aux_weight_decay),
        "bnb_min_8bit_size": int(config.bnb_min_8bit_size),
        "r22_muon_group_size": int(R22_MUON_GROUP_SIZE),
        "r22_muon_group_max_min_dim": int(R22_MUON_GROUP_MAX_MIN_DIM),
        "r22_fp4_wgrad_lanes": int(_WGRAD_LANES),
        "r22_fp4_weight_prefetch": bool(_R22_FP4_WEIGHT_PREFETCH),
        "r22_fp4_wgrad_gemm_accum": bool(_R22_FP4_WGRAD_GEMM_ACCUM),
        "r22_kda_conv_pack_bt": int(_BWD_BT),
        "r22_kda_conv_pack_warps": int(_BWD_WARPS),
        "r26_ephemeral_mlp_q_ln": bool(_R26_EPHEMERAL_MLP_Q_LN),
        "r26_ephemeral_mlp_fc2_input": bool(_R26_EPHEMERAL_MLP_FC2_INPUT),
        "r26_recompute_kda_o_input": bool(_R26_RECOMPUTE_KDA_O_INPUT),
        "r28_kda_o_wgrad_only": bool(_R28_KDA_O_WGRAD_ONLY),
        "r28_mla_mlp_outer_checkpoint": bool(_R28_MLA_MLP_OUTER_CHECKPOINT),
        "r29_split_conv_bwd": bool(_R29_SPLIT_CONV_BWD),
        "r29_fused_fc1_silu_fp4": bool(_R29_FUSED_FC1_SILU_FP4),
        "r26_kda_memo_recompute_layers": tuple(sorted(_R26_KDA_MEMO_RECOMPUTE_LAYERS)),
        "r27_kda_triangle_memo": bool(_R27_PACK_KDA_TRI_MEMO),
        "r27_kda_triangle_values": int(_R27_KDA_TRI),
        "fp8_enabled": bool(os.environ.get("FP8_ENABLED", "0") == "1"),
        "long_train_exact_data": True,
        "data_pipeline": LegacyMultiSourceDataset.PIPELINE_ID if raw_mode else StructuredOnlinePacker.PIPELINE_ID,
    }
    data_pipeline_seed = int(os.environ.get("LONG_TRAIN_DATA_SEED", os.environ.get("SEED", "42")))
    checkpoint_config["training"]["data_pipeline_seed"] = int(data_pipeline_seed)
    checkpoint_config["tokenizer_runtime"] = _tokenizer_runtime_signature(tokenizer)
    checkpoint_config["tokenizer_runtime"]["fim_token_ids"] = {key: int(value) for key, value in fim_token_ids.items()}
    checkpoint_config["tokenizer_runtime"]["structured_special_token_ids"] = {k: int(v) for k, v in structured_special_ids.items()}
    if _INTEGRATED_LONG_TRAIN:
        checkpoint_config["data_manifest"] = [_dataset_manifest_signature(p) for p in sources]
        run_data_manifest_sha256 = (
            hashlib.sha256(json.dumps(checkpoint_config["data_manifest"], sort_keys=True).encode("utf-8")).hexdigest()
            if raw_mode
            else None
        )
        checkpoint_config["runtime_signature"] = _longtrain_runtime_signature()
        if validation_info is not None:
            checkpoint_config["holdout_validation"] = validation_info
    if resume_ckpt is not None and _INTEGRATED_LONG_TRAIN:
        validate_longtrain_resume_config(resume_ckpt.get("config"), checkpoint_config)

    use_stateless_data_pipeline = True
    data_block_size = int(getattr(config, "training_real_context_size", config.block_size))
    if raw_mode:
        dataset = LegacyMultiSourceDataset(
            tokenizer,
            data_block_size,
            sources,
            raw_source_weights,
            start_step=start_step,
            fim_enabled=True,
            fim_ratios=curriculum_fim_ratios[0],
            fim_token_ids=fim_token_ids,
            fim_debug_samples=config.fim_debug_samples,
            fim_loss_mode=config.fim_loss_mode,
            fim_score_eos=config.fim_score_eos,
            curriculum_enabled=True,
            curriculum_max_steps=max_steps,
            curriculum_boundary_fracs=(config.curriculum_boundary1_frac, config.curriculum_boundary2_frac),
            curriculum_weights=[list(raw_source_weights) for _ in range(3)],
            curriculum_fim_ratios=curriculum_fim_ratios,
        )
        # Main-process counters must stay exact for long-train logging; multi-worker
        # DataLoader would move them into worker processes.
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=micro_batch_size,
            num_workers=0,
            pin_memory=pin_memory,
        )
        print(
            f"🧱 Raw-source dataset: block={data_block_size} | micro_batch={micro_batch_size} | "
            f"workers=0 (exact counters) | logical_continuation unsupported in raw mode"
        )
    else:
        dataset = StructuredOnlinePacker(
            tokenizer,
            data_block_size,
            structured_data_path,
            micro_batch_size=micro_batch_size,
            num_workers=dataloader_num_workers,
            prefetch_factor=dataloader_prefetch_factor,
            pin_memory=pin_memory,
            start_step=start_step,
            data_seed=data_pipeline_seed,
            tokenizer_sha256=tokenizer_sha256,
            fim_loss_mode=config.fim_loss_mode,
            fim_score_eos=config.fim_score_eos,
            curriculum_max_steps=max_steps,
            curriculum_boundary_fracs=(config.curriculum_boundary1_frac, config.curriculum_boundary2_frac),
            curriculum_fim_ratios=curriculum_fim_ratios,
            fim_debug_samples=config.fim_debug_samples,
            logical_continuation=logical_context_enabled,
        )
        dataloader = dataset

    if resume_ckpt is not None:
        dataset_state = resume_ckpt.get('dataset')
        if dataset_state is not None:
            dataset.load_state_dict(dataset_state)
        else:
            if use_stateless_data_pipeline:
                raise RuntimeError(
                    "exact stateless data resume requires checkpoint dataset state"
                )
            print("Checkpoint has no dataset state; falling back to legacy inexact data resume.")
            dataset.set_train_step(start_step)
        restore_rng_state(resume_ckpt.get('rng'))
        # Drop pageable checkpoint tensors after raw Muon state was copied
        # into its production pinned-host inventory.
        resume_ckpt = None
        gc.collect()
    else:
        dataset.set_train_step(start_step)

    from speed.training_metrics import chunk_loss_metrics, dataset_counters, dataset_step_counts

    previous_data_counters = dataset_counters(dataset) if _INTEGRATED_LONG_TRAIN else None
    hisa_stats = None
    if _INTEGRATED_LONG_TRAIN and config.hisa_enabled:
        from speed.landmark.hisa_training import get_hisa_runtime_stats

        hisa_stats = get_hisa_runtime_stats
        hisa_stats(reset=True)
    if _INTEGRATED_LONG_TRAIN:
        append_longtrain_metric({
            "event": "run_start",
            "step": int(start_step),
            "config": {
                "code_sha256": _longtrain_code_sha256(),
                "dataset_manifest_sha256": (
                    run_data_manifest_sha256 if raw_mode else dataset.index.manifest_sha256
                ),
                "tokenizer_sha256": tokenizer_sha256,
                "model_seed": int(os.environ["SEED"]),
                "data_seed": int(data_pipeline_seed),
                "max_steps": int(max_steps),
                "warmup_steps": int(warmup_steps),
                "learning_rate": float(learning_rate),
                "min_lr": float(min_lr),
                "muon_lr": float(config.muon_lr),
                "mtp_loss_weight": float(config.mtp_loss_weight),
                "micro_batch_size": int(micro_batch_size),
                "grad_accum_steps": int(gradient_accumulation_steps),
                "raw_tokens_per_step": int(tokens_per_step),
                "physical_model_positions": int(logical_geometry.chunk_model_positions),
                "physical_real_tokens": int(logical_geometry.chunk_real_tokens),
                "logical_model_positions": int(logical_geometry.total_model_positions),
                "logical_real_tokens": int(logical_geometry.total_real_tokens),
                "logical_chunks": int(logical_geometry.chunks),
                "hisa_enabled": bool(config.hisa_enabled),
                "hisa_block_top_m": int(config.hisa_block_top_m),
                "hisa_token_top_k": int(config.hisa_token_top_k),
                "kda_logical_fused_conv": bool(_KDA_LOGICAL_FUSED_CONV),
                "kda_logical_a_memo": bool(_KDA_LOGICAL_A_MEMO),
                "step_timing": os.environ.get("STEP_TIMING", "0") == "1",
                "model_warmstart": os.environ.get("MODEL_WARMSTART", "").strip() or None,
                "holdout_validation": validation_info,
            },
            "data_counters": previous_data_counters,
        })

    if use_stateless_data_pipeline:
        import atexit as _data_atexit
        _data_atexit.register(dataset.close)

    step = start_step
    micro_step = 0
    logical_train_state = None
    ema_beta = 0.95
    ema_loss = None
    train_loss_accum = None
    main_loss_accum = None
    mtp_loss_accum = None
    latent_moe_aux_loss_accum = None
    mtp_valid_tokens_accum = None
    valid_loss_tokens_accum = 0
    fim_valid_tokens_accum = 0
    normal_valid_tokens_accum = 0
    chunk_main_loss_accum = [None] * logical_geometry.chunks if _INTEGRATED_LONG_TRAIN else []
    chunk_mtp_loss_accum = [None] * logical_geometry.chunks if _INTEGRATED_LONG_TRAIN else []
    chunk_valid_tokens_accum = [0] * logical_geometry.chunks if _INTEGRATED_LONG_TRAIN else []
    chunk_fim_tokens_accum = [0] * logical_geometry.chunks if _INTEGRATED_LONG_TRAIN else []
    chunk_normal_tokens_accum = [0] * logical_geometry.chunks if _INTEGRATED_LONG_TRAIN else []
    opt_steps_since_log = 0
    loss_tokens_since_log = 0
    last_log_time = time.time()
    r20_step_wall_start = last_log_time

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)
    prefetch_sm120_fp4_weight_caches(model)
    # Production numerical guard: one finite check at each optimizer boundary.
    # Per-microbatch loss ledgers and arbitrary loss-value ceilings are debug-only.
    step_timing = os.environ.get("STEP_TIMING", "0") == "1"
    timing_accum = {
        "data": 0.0,
        "transfer": 0.0,
        "forward": 0.0,
        "main_loss": 0.0,
        "mtp": 0.0,
        "stats": 0.0,
        "backward": 0.0,
        "grad": 0.0,
        "optim": 0.0,
    }

    def timing_now():
        if step_timing and device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    nsys_capture_active = False
    nsys_micro_range_active = False
    nsys_capture_n = min(NSYS_CAPTURE_MICROBATCHES, gradient_accumulation_steps)
    nsys_capture_start_slot = gradient_accumulation_steps - nsys_capture_n
    if NSYS_CAPTURE:
        print(
            f"Nsight capture armed: optimizer_step={NSYS_PROFILE_OPT_STEP} | "
            f"final_microbatches={nsys_capture_n}/{gradient_accumulation_steps} | "
            f"NVTX={NSYS_NVTX}"
        )

    torch_profile_active = False
    torch_profile_done = False
    torch_profiler = None
    torch_profile_n = min(TORCH_PROFILE_MICROBATCHES, gradient_accumulation_steps)
    torch_profile_start_slot = gradient_accumulation_steps - torch_profile_n
    if TORCH_PROFILE:
        print(
            f"Torch profiler armed: optimizer_step={TORCH_PROFILE_OPT_STEP} | "
            f"final_microbatches={torch_profile_n}/{gradient_accumulation_steps} | "
            f"output={TORCH_PROFILE_OUTPUT}"
        )

    print("🚀 Training Started... | MoE disabled")
    print(
        f"📊 Logging: every {log_interval} optimizer steps | "
        f"tokens/step={tokens_per_step:,} | micro_batch={micro_batch_size} | grad_accum={gradient_accumulation_steps} | "
        f"attn=KimiLinear(KDA={kda_layers}, MLA={mla_layers}, heads={config.n_head}, kda_d={config.kda_head_dim}, "
        f"kda_conv={effective_kda_conv_backend}, "
        f"kda_dao_causal_conv1d={effective_kda_causal_conv1d}, "
        f"kda_fused_conv_l2norm={effective_kda_fused_conv_l2norm}, "
        f"kda_gate_beta_fuse={effective_kda_gate_beta_fusion}, "
        f"kda_norm_gate_fuse={effective_kda_norm_gate_fusion}, "
        f"rmsnorm={effective_rmsnorm_backend}, "
        f"activation_ckpt={config.activation_checkpoint_mode}, "
        f"kda_block_ckpt={kda_block_ckpt_layers}/{kda_layers}, "
        f"kda_ckpt_scope={config.kda_checkpoint_scope}, "
        f"kda_block_stride={kda_block_stride}, "
        f"kda_strided_uncheckpointed={config.kda_strided_uncheckpointed}, "
        f"mla_attn={effective_mla_attention_backend}, "
        f"mla_kv_rank={config.mla_kv_rank}, mla_nope={config.mla_use_nope}, "
        f"gated_attn={config.gated_attention_enabled}:{config.gated_attention_granularity}:"
        f"head_specific={config.gated_attention_head_specific}) | "
        f"mtp=enabled:{config.mtp_enabled},depth:{config.mtp_depth},weight:{config.mtp_loss_weight},"
        f"compile:{use_mtp_compile},ckpt:{config.mtp_checkpoint_block} | "
        f"latent_moe=enabled:{config.latent_moe_enabled},layers:{latent_layers},l:{config.latent_moe_latent_dim},E:{config.latent_moe_num_experts},K:{config.latent_moe_top_k},I:{config.latent_moe_intermediate},route:{config.latent_moe_route},chunk:{config.latent_moe_chunk_tokens},aux:{config.latent_moe_aux_loss_weight} | "
        f"deepseek_moe=enabled:{config.deepseek_moe_enabled},layers:{deepseek_moe_layers},routed:{config.deepseek_moe_num_routed_experts},K:{config.deepseek_moe_top_k},shared:{config.deepseek_moe_shared_experts},I:{config.deepseek_moe_intermediate},route:{config.deepseek_moe_route},aux:{config.deepseek_moe_aux_loss_alpha}/{config.deepseek_moe_device_aux_loss_alpha},overlap:{config.deepseek_moe_overlap_shared},grouped_mlp:{grouped_swiglu_mlp_label()},dispatch:{moe_dispatch_label()},topk_combine:{moe_topk_combine_label()} | "
        f"optimizer=Muon+Lion8bitAux | fim_loss_mode={config.fim_loss_mode} | loss_backend={config.loss_backend} | "
        f"fallback_chunk={config.lm_head_chunk_size} | pin_memory={pin_memory} | "
        f"non_blocking_transfer={non_blocking_transfer} | "
        f"ckpt_reentrant={CHECKPOINT_USE_REENTRANT} | "
        f"ckpt_determinism={CHECKPOINT_DETERMINISM_CHECK} | "
        f"ckpt_preserve_rng={CHECKPOINT_PRESERVE_RNG_STATE} | "
        f"dataloader_workers={dataloader_num_workers} | "
        f"prefetch={dataloader_prefetch_factor if dataloader_num_workers > 0 else 0} | "
        f"persistent_workers={dataloader_persistent_workers if dataloader_num_workers > 0 else False} | "
        f"compile_granularity={torch_compile_granularity if use_torch_compile else 'off'} | "
        f"compile_dynamic={use_compile_dynamic if use_torch_compile else False} | "
        f"compile_disable_lru_cache={disable_compile_lru_cache if use_torch_compile else False} | "
        f"compile_cudagraphs={use_compile_cudagraphs if use_torch_compile else False} | "
        f"compile_max_autotune={use_compile_max_autotune if use_torch_compile else False} | "
        f"te_cuda_graph={use_cuda_graph_model}:warmup={cuda_graph_warmup_iters if use_cuda_graph_model else 0}:"
        f"cache_quantized_params={cuda_graph_cache_quantized_params}:"
        f"mtp_cutce={use_cuda_graph_mtp_cutce}"
    )

    # Capture the four logical chunk slots before any eager training step so
    # the CUDA-graph pool never coexists with peak eager activations.  A dummy
    # token tensor suffices: the structure templates only depend on shapes.
    if _KDA_SLOT_GRAPH and logical_context_enabled and not _slot_graph['captured']:
        _slot_dummy_x = torch.zeros(
            (1, int(getattr(config, "training_real_context_size", config.block_size))),
            dtype=torch.long,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        set_te_first_microbatch(False)
        torch.cuda.synchronize()
        _slot_capture_started = time.time()
        # Eager template pass: one full chunk sequence records each slot's
        # incoming state-tree structure and provides flattened sample args.
        # Grad disabled: only the tree structure and detached state tensors
        # matter; retaining four chunk autograd graphs would OOM.  The forward
        # consumes its input tree in place (layers entries -> None), so each
        # output tree must be flattened immediately.  The KDA A-memo scope is
        # cleared: memos created here have no backward to release them and
        # would retain ~1GB packed slabs per chunk.
        _slot_state = None
        _slot_input_templates = [None] * logical_geometry.chunks
        _slot_flat_inputs = [None] * logical_geometry.chunks
        _memo_scope_reset = _LOGICAL_KDA_MEMO_SCOPE.set(None)
        try:
            with torch.no_grad():
                for _slot_i in range(logical_geometry.chunks):
                    _slot_hidden, _slot_state = model.forward_logical_chunk(
                        _slot_dummy_x, state=_slot_state, is_first_microbatch=False
                    )
                    if _slot_i + 1 < logical_geometry.chunks:
                        _slot_input_templates[_slot_i + 1] = _state_tree_template(_slot_state)
                        _flat_next = []
                        _flatten_state_tensors(_slot_state, _flat_next)
                        _slot_flat_inputs[_slot_i + 1] = _flat_next
        finally:
            _LOGICAL_KDA_MEMO_SCOPE.reset(_memo_scope_reset)
        del _slot_hidden, _slot_state
        _slot_graph['modules'] = [
            GraphedSlotChunk(model, _slot_i, _slot_input_templates[_slot_i])
            for _slot_i in range(logical_geometry.chunks)
        ]
        _slot_sample_args = []
        for _slot_i in range(logical_geometry.chunks):
            _args = [_slot_dummy_x]
            if _slot_i > 0:
                _args += _slot_flat_inputs[_slot_i]
            _slot_sample_args.append(tuple(_args))
        del _slot_flat_inputs
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True, cache_enabled=False):
            _slot_graph['graphed'] = te.make_graphed_callables(
                tuple(_slot_graph['modules']),
                tuple(_slot_sample_args),
                num_warmup_iters=cuda_graph_warmup_iters,
                allow_unused_input=False,
                enabled=True,
                recipe=TE_FP8_RECIPE_OBJECT,
                cache_quantized_params=False,
            )
        optimizer.zero_grad(set_to_none=True)
        reset_sm120_fp4_accumulated_grads(model)
        torch.cuda.synchronize()
        _slot_graph['captured'] = True
        print(
            f"Slot graph: captured {logical_geometry.chunks} chunk slots fwd+bwd (shared pool) "
            f"| warmup={cuda_graph_warmup_iters} | capture_s={time.time() - _slot_capture_started:.2f}"
        )

    for batch in dataloader:
        if step >= max_steps:
            break
        if step_timing and use_stateless_data_pipeline:
            timing_accum["data"] += float(dataset.last_batch_build_seconds)

        accum_slot = micro_step % gradient_accumulation_steps
        target_opt_step = step + 1
        if (
            TORCH_PROFILE
            and (not torch_profile_active)
            and (not torch_profile_done)
            and target_opt_step == TORCH_PROFILE_OPT_STEP
            and accum_slot == torch_profile_start_slot
        ):
            print(
                f"Torch profiler START: optimizer_step={target_opt_step} | "
                f"micro_slot={accum_slot + 1}/{gradient_accumulation_steps}"
            )
            torch_profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            torch_profiler.start()
            torch_profile_active = True
        if (
            NSYS_CAPTURE
            and (not nsys_capture_active)
            and target_opt_step == NSYS_PROFILE_OPT_STEP
            and accum_slot == nsys_capture_start_slot
        ):
            print(
                f"Nsight capture START: optimizer_step={target_opt_step} | "
                f"micro_slot={accum_slot + 1}/{gradient_accumulation_steps}"
            )
            nsys_profiler_start()
            nsys_capture_active = True

        if NSYS_NVTX and nsys_capture_active:
            torch.cuda.nvtx.range_push(
                f"OPT{target_opt_step:04d}/MICRO{accum_slot + 1:03d}_OF_{gradient_accumulation_steps:03d}"
            )
            nsys_micro_range_active = True

        timing_t0 = timing_now()

        if len(batch) == 2:
            X, Y = batch
            valid_count = (Y != -1).sum(dim=1)
            fim_valid_count = torch.zeros_like(valid_count)
            normal_valid_count = valid_count.clone()
        else:
            X, Y, valid_count, fim_valid_count, normal_valid_count = batch

        batch_valid_tokens = int(valid_count.sum().item())
        batch_fim_valid_tokens = int(fim_valid_count.sum().item())
        batch_normal_valid_tokens = int(normal_valid_count.sum().item())
        if batch_valid_tokens <= 0:
            continue

        with nvtx_range("DATA/H2D_TRANSFER"):
            X = X.to(device, non_blocking=non_blocking_transfer)
            Y = Y.to(device, non_blocking=non_blocking_transfer)
            # valid/fim/normal counts are only consumed as host ints below; no
            # device-side consumer exists, so they are not transferred.
        timing_t1 = timing_now()
        if step_timing:
            timing_accum["transfer"] += timing_t1 - timing_t0

        if (
            use_cuda_graph_model
            and (not cuda_graph_captured)
            and step >= 1
            and accum_slot == 0
        ):
            optimizer.zero_grad(set_to_none=True)
            # The previous eager step's local tensors can keep AccumulateGrad
            # nodes alive on the legacy stream. Drop every graph-bearing local
            # before TE begins capture on its private stream.
            hidden = main_loss = mtp_loss = mtp_loss_sum = None
            mtp_hidden = latent_moe_aux_loss = loss = None
            loss_detached = main_loss_detached = mtp_loss_detached = latent_aux_detached = None
            model._mtp_cached_tok_emb = None
            gc.collect()
            set_te_first_microbatch(False)
            torch.cuda.synchronize()
            verify_sm120_fp4_workspace_topology(model)
            sm120_fp4_capture_state = snapshot_sm120_fp4_capture_state(model)
            graph_capture_started = time.time()
            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=True,
                cache_enabled=False,
            ):
                model_compiled = te.make_graphed_callables(
                    model_compiled,
                    (X,),
                    num_warmup_iters=cuda_graph_warmup_iters,
                    allow_unused_input=False,
                    enabled=True,
                    recipe=TE_FP8_RECIPE_OBJECT,
                    cache_quantized_params=cuda_graph_cache_quantized_params,
                )
                if use_cuda_graph_mtp_cutce:
                    # The second graph consumes the trunk graph's BF16 hidden
                    # output.  A standalone leaf with the exact fixed shape is
                    # sufficient for capture and ensures dHidden is returned to
                    # the trunk graph during replay.
                    sample_hidden = torch.zeros(
                        (X.size(0), X.size(1), config.n_embd),
                        device=X.device,
                        dtype=torch.bfloat16,
                        requires_grad=True,
                    )
                    mtp_cutce_graph_module = GraphedMTPAndCutCELoss(
                        model,
                        bos_token_id=tokenizer.bos_token_id,
                        ignore_index=-1,
                        sanity_max=config.loss_sanity_max,
                    )
                    mtp_cutce_graphed = te.make_graphed_callables(
                        mtp_cutce_graph_module,
                        (X, sample_hidden, Y),
                        num_warmup_iters=cuda_graph_warmup_iters,
                        allow_unused_input=False,
                        enabled=True,
                        recipe=TE_FP8_RECIPE_OBJECT,
                        cache_quantized_params=False,
                    )
                    sample_hidden = None
            optimizer.zero_grad(set_to_none=True)
            restore_sm120_fp4_capture_state(model, sm120_fp4_capture_state)
            reset_sm120_fp4_accumulated_grads(model)
            torch.cuda.synchronize()
            graph_capture_elapsed = time.time() - graph_capture_started
            # Capture is one-time setup, not optimizer-step work.
            last_log_time += graph_capture_elapsed
            cuda_graph_captured = True
            captured_graph_microbatches = (
                gradient_accumulation_steps
                if cuda_graph_cache_quantized_params
                else max(0, gradient_accumulation_steps - 1)
            )
            print(
                "TE CUDA graph: captured model forward/backward"
                f"{' + MTP/CutCE forward/backward' if use_cuda_graph_mtp_cutce else ''} | "
                f"warmup_iters={cuda_graph_warmup_iters} | "
                f"coverage={captured_graph_microbatches}/{gradient_accumulation_steps} | "
                f"cache_quantized_params={cuda_graph_cache_quantized_params} | "
                f"capture_s={graph_capture_elapsed:.2f}"
            )

        if use_torch_compile and use_compile_cudagraphs and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()


        set_te_first_microbatch((micro_step % gradient_accumulation_steps) == 0)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            with te_fp8_autocast_context():
                timing_t2 = timing_now()
                with nvtx_range("TRAIN/MODEL_FORWARD"):
                    logical_chunk_slot = accum_slot % logical_geometry.chunks
                    if logical_context_enabled:
                        if logical_chunk_slot == 0:
                            logical_train_state = None
                        with nvtx_range(
                            f"LOGICAL/CHUNK_{logical_chunk_slot + 1:02d}_OF_{logical_geometry.chunks:02d}"
                        ):
                            if (
                                _KDA_SLOT_GRAPH
                                and _slot_graph['captured']
                                and accum_slot != 0
                            ):
                                _replay_args = [X]
                                if logical_chunk_slot > 0:
                                    _flat_state = []
                                    _flatten_state_tensors(logical_train_state, _flat_state)
                                    _tmpl = _slot_graph['modules'][logical_chunk_slot]._input_template
                                    def _count_template(t):
                                        if t is None: return 1
                                        if isinstance(t, dict): return sum(_count_template(v) for v in t.values())
                                        if isinstance(t, (list, tuple)): return sum(_count_template(v) for v in t)
                                        return 0
                                    _need = _count_template(_tmpl)
                                    if len(_flat_state) != _need:
                                        raise RuntimeError(
                                            f"Slot graph state mismatch at slot {logical_chunk_slot}: "
                                            f"template wants {_need} tensors, got {len(_flat_state)}"
                                        )
                                    _replay_args += _flat_state
                                _replay_outs = _slot_graph['graphed'][logical_chunk_slot](*_replay_args)
                                hidden = _replay_outs[0]
                                logical_train_state = _slot_graph['modules'][logical_chunk_slot].output_tree
                                del _replay_args, _replay_outs
                            else:
                                hidden, logical_train_state = model.forward_logical_chunk(
                                    X,
                                    state=logical_train_state,
                                    is_first_microbatch=(accum_slot == 0),
                                )
                    elif (
                        use_cuda_graph_model
                        and cuda_graph_captured
                        and cuda_graph_cache_quantized_params
                    ):
                        hidden = model_compiled(
                            X,
                            is_first_microbatch=(accum_slot == 0),
                        )
                    elif use_cuda_graph_model and cuda_graph_captured and accum_slot == 0:
                        hidden = model_eager_forward(X, is_first_microbatch=True)
                    else:
                        hidden = model_compiled(X)
                timing_t3 = timing_now()
                if step_timing:
                    timing_accum["forward"] += timing_t3 - timing_t2
                mtp_loss = hidden.new_zeros(())
                mtp_valid_tokens = torch.zeros((), device=hidden.device, dtype=torch.long)
                mtp_active = (
                    bool(getattr(config, "mtp_enabled", False))
                    and float(getattr(config, "mtp_loss_weight", 0.0)) > 0.0
                )
                if not mtp_active:
                    model._mtp_cached_tok_emb = None
                replay_mtp_cutce_graph = (
                    use_cuda_graph_mtp_cutce
                    and cuda_graph_captured
                    and accum_slot != 0
                )
                if replay_mtp_cutce_graph:
                    if mtp_cutce_graphed is None:
                        raise RuntimeError("MTP/CutCE CUDA graph was enabled but not captured")
                    with nvtx_range("MTP_CUTCE_GRAPH/FORWARD"):
                        (
                            loss,
                            main_loss,
                            mtp_loss,
                            latent_moe_aux_loss,
                            mtp_valid_tokens,
                        ) = mtp_cutce_graphed(X, hidden, Y)
                    timing_t5 = timing_now()
                    if step_timing:
                        timing_accum["main_loss"] += timing_t5 - timing_t3
                else:
                    if CUTCE_FUSE_MAIN_MTP:
                        if not mtp_active:
                            raise RuntimeError(
                                "CUTCE_FUSE_MAIN_MTP=1 requires enabled MTP with positive loss weight"
                            )
                        with nvtx_range("MTP/FORWARD"):
                            mtp_hidden, mtp_targets, mtp_valid_tokens = mtp_forward(
                                X,
                                hidden,
                                Y,
                                ignore_index=-1,
                                bos_token_id=tokenizer.bos_token_id,
                            )
                        timing_mtp_forward_done = timing_now()
                        if mtp_targets.numel() == 0:
                            raise RuntimeError("CUTCE_FUSE_MAIN_MTP=1 produced empty MTP targets")
                        with nvtx_range("LOSS/MAIN_MTP_CUTCE"):
                            main_loss, mtp_loss = compute_main_mtp_cutce_eager(
                                model,
                                hidden,
                                Y,
                                mtp_hidden,
                                mtp_targets,
                                loss_backend=config.loss_backend,
                                liger_flce_loss=liger_flce_loss,
                                ignore_index=-1,
                                sanity_max=config.loss_sanity_max,
                            )
                        timing_t5 = timing_now()
                        if step_timing:
                            timing_accum["mtp"] += timing_mtp_forward_done - timing_t3
                            timing_accum["main_loss"] += timing_t5 - timing_mtp_forward_done
                    else:
                        with nvtx_range("LOSS/MAIN_CUTCE"):
                            main_loss = compute_lm_loss_eager(
                                model,
                                hidden,
                                Y,
                                loss_backend=config.loss_backend,
                                liger_flce_loss=liger_flce_loss,
                                ignore_index=-1,
                                sanity_max=config.loss_sanity_max,
                            )
                        timing_t4 = timing_now()
                        if step_timing:
                            timing_accum["main_loss"] += timing_t4 - timing_t3
                        if mtp_active:
                            with nvtx_range("MTP/FORWARD"):
                                mtp_hidden, mtp_targets, mtp_valid_tokens = mtp_forward(
                                    X,
                                    hidden,
                                    Y,
                                    ignore_index=-1,
                                    bos_token_id=tokenizer.bos_token_id,
                                )
                            if mtp_targets.numel() > 0:
                                with nvtx_range("MTP/CUTCE"):
                                    mtp_loss_sum = compute_lm_loss_eager(
                                        model,
                                        mtp_hidden,
                                        mtp_targets,
                                        loss_backend=config.loss_backend,
                                        liger_flce_loss=liger_flce_loss,
                                        ignore_index=-1,
                                        sanity_max=config.loss_sanity_max,
                                        reduction="sum",
                                    )
                                mtp_loss = mtp_loss_sum / mtp_valid_tokens.clamp_min(1).to(mtp_loss_sum.dtype)
                        timing_t5 = timing_now()
                        if step_timing:
                            timing_accum["mtp"] += timing_t5 - timing_t4
                    latent_moe_aux_loss = model.latent_moe_aux_loss()
                    loss = main_loss + float(getattr(config, "mtp_loss_weight", 0.0)) * mtp_loss + latent_moe_aux_loss

        loss_weight = float(batch_valid_tokens)
        loss_detached = loss.detach().float() * loss_weight
        main_loss_detached = main_loss.detach().float() * loss_weight
        mtp_loss_detached = mtp_loss.detach().float() * loss_weight
        latent_aux_detached = latent_moe_aux_loss.detach().float() * loss_weight
        if _INTEGRATED_LONG_TRAIN:
            chunk_main_loss_accum[logical_chunk_slot] = (
                main_loss_detached if chunk_main_loss_accum[logical_chunk_slot] is None
                else chunk_main_loss_accum[logical_chunk_slot] + main_loss_detached
            )
            chunk_mtp_loss_accum[logical_chunk_slot] = (
                mtp_loss_detached if chunk_mtp_loss_accum[logical_chunk_slot] is None
                else chunk_mtp_loss_accum[logical_chunk_slot] + mtp_loss_detached
            )
            chunk_valid_tokens_accum[logical_chunk_slot] += batch_valid_tokens
            chunk_fim_tokens_accum[logical_chunk_slot] += batch_fim_valid_tokens
            chunk_normal_tokens_accum[logical_chunk_slot] += batch_normal_valid_tokens
        train_loss_accum = loss_detached if train_loss_accum is None else train_loss_accum + loss_detached
        main_loss_accum = main_loss_detached if main_loss_accum is None else main_loss_accum + main_loss_detached
        mtp_loss_accum = mtp_loss_detached if mtp_loss_accum is None else mtp_loss_accum + mtp_loss_detached
        latent_moe_aux_loss_accum = latent_aux_detached if latent_moe_aux_loss_accum is None else latent_moe_aux_loss_accum + latent_aux_detached
        timing_t6 = timing_now()
        if step_timing:
            timing_accum["stats"] += timing_t6 - timing_t5
        mtp_valid_detached = mtp_valid_tokens.detach()
        mtp_valid_tokens_accum = (
            mtp_valid_detached
            if mtp_valid_tokens_accum is None
            else mtp_valid_tokens_accum + mtp_valid_detached
        )
        valid_loss_tokens_accum += batch_valid_tokens
        fim_valid_tokens_accum += batch_fim_valid_tokens
        normal_valid_tokens_accum += batch_normal_valid_tokens
        loss = loss * float(batch_valid_tokens)
        with nvtx_range("TRAIN/BACKWARD"):
            loss.backward()
        if logical_context_enabled and logical_chunk_slot == logical_geometry.chunks - 1:
            # The next physical chunk starts a new logical sequence.  Drop the
            # detached remote memory now so optimizer/metric work does not carry
            # several GiB of stale K/V unnecessarily.
            logical_train_state = None
        assert_fla_tilelang_dispatch_once()
        timing_t7 = timing_now()
        if step_timing:
            timing_accum["backward"] += timing_t7 - timing_t6

        micro_step += 1

        if micro_step % gradient_accumulation_steps == 0:
            timing_t8 = timing_now()
            _loop_audit_optimizer_boundary(model, gradient_accumulation_steps)
            materialize_sm120_fp4_accumulated_grads(model)
            verify_sm120_fp4_workspace_topology_once(model)
            audit_r20_mlp_checkpoint_state(model)
            audit_r20_exact_mla8_optimizer_step()
            grad_denom = max(1, valid_loss_tokens_accum)
            inv_grad_denom = 1.0 / float(grad_denom)
            will_log_this_step = ((step + 1) % log_interval == 0)
            attn_name_patterns = (
                "attn.qkv_a_proj", "attn.q_b_proj", "attn.kv_b_proj", "attn.o_proj",
                "attn.qkv_proj", "attn.qkv_conv1d", "attn.fgb_proj", "attn.f_b_proj", "attn.g_b_proj",
            )
            grad_groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
            grad_group_names: dict[tuple[torch.device, torch.dtype], list[str]] = {}
            for name, p in model.named_parameters():
                if p.grad is not None:
                    key = (p.grad.device, p.grad.dtype)
                    grad_groups.setdefault(key, []).append(p.grad)
                    grad_group_names.setdefault(key, []).append(name)

            with nvtx_range("TRAIN/GRAD_CLIP_PREP"):
                all_norms: list[torch.Tensor] = []
                attn_norms: list[torch.Tensor] = []
                for key, grads_for_foreach in grad_groups.items():
                    if hasattr(torch, "_foreach_norm"):
                        group_norms = torch._foreach_norm(grads_for_foreach, 2)
                    else:
                        group_norms = tuple(
                            torch.linalg.vector_norm(g.detach().float())
                            for g in grads_for_foreach
                        )
                    for p_name, g_norm in zip(grad_group_names[key], group_norms):
                        n_fp32 = g_norm.detach().float()
                        all_norms.append(n_fp32)
                        if will_log_this_step and any(pat in p_name for pat in attn_name_patterns):
                            attn_norms.append(n_fp32)
                if all_norms:
                    grad_norm = torch.linalg.vector_norm(torch.stack(all_norms)) * inv_grad_denom
                else:
                    grad_norm = torch.zeros((), device=device, dtype=torch.float32)
                native_mla_grad_norm = (
                    torch.linalg.vector_norm(torch.stack(attn_norms)) * inv_grad_denom
                    if (will_log_this_step and attn_norms)
                    else None
                )
                clip_coef = torch.clamp(1.0 / (grad_norm + 1e-6), max=1.0)
                combined_scale = clip_coef * inv_grad_denom
                for grads_for_foreach in grad_groups.values():
                    if hasattr(torch, "_foreach_mul_"):
                        torch._foreach_mul_(grads_for_foreach, combined_scale)
                    else:
                        for grad_tensor in grads_for_foreach:
                            grad_tensor.mul_(combined_scale)
            if train_loss_accum is None or main_loss_accum is None or mtp_loss_accum is None or latent_moe_aux_loss_accum is None:
                raise RuntimeError("R22 optimizer boundary reached without complete loss accumulators")
            mean_train_loss_device = train_loss_accum.detach().float() / float(grad_denom)
            bad_training_state = (~torch.isfinite(mean_train_loss_device)) | (~torch.isfinite(grad_norm))
            zero_metric = grad_norm.detach().new_zeros((), dtype=torch.float32)
            attn_metric = (
                native_mla_grad_norm.detach().float()
                if native_mla_grad_norm is not None else zero_metric
            )
            mtp_valid_metric = (
                mtp_valid_tokens_accum.detach().float()
                if mtp_valid_tokens_accum is not None else zero_metric
            )
            chunk_main_metrics = []
            chunk_mtp_metrics = []
            for valid, chunk_main, chunk_mtp in zip(
                chunk_valid_tokens_accum, chunk_main_loss_accum, chunk_mtp_loss_accum
            ):
                if valid and (chunk_main is None or chunk_mtp is None):
                    raise RuntimeError("logical chunk has valid tokens but no loss accumulator")
                chunk_main_metrics.append(
                    (chunk_main / float(valid)).detach().float() if valid else zero_metric
                )
                chunk_mtp_metrics.append(
                    (chunk_mtp / float(valid)).detach().float() if valid else zero_metric
                )
            # One compact D2H packet is the only mandatory per-step host decision.
            # It carries both numerical safety and every scalar needed by logging,
            # so optimizer completion is not followed by a series of .item() stalls.
            metric_packet = torch.stack((
                bad_training_state.to(torch.float32),
                mean_train_loss_device,
                (main_loss_accum / float(grad_denom)).detach().float(),
                (mtp_loss_accum / float(grad_denom)).detach().float(),
                (latent_moe_aux_loss_accum / float(grad_denom)).detach().float(),
                grad_norm.detach().float(),
                mtp_valid_metric,
                attn_metric,
                *chunk_main_metrics,
                *chunk_mtp_metrics,
            ))
            # Start Muon's initial 3-slab H2D prefetch on _h2d_stream before the
            # host sync so PCIe transfers overlap with backward/clip tail & D2H.
            if device == "cuda":
                prefetch_r17_muon_h2d(optimizer)
            metric_host = metric_packet.cpu()
            step_bad_state = bool(metric_host[0].item())
            step_train_loss = float(metric_host[1].item())
            step_main_loss = float(metric_host[2].item())
            step_mtp_loss = float(metric_host[3].item())
            step_aux_loss = float(metric_host[4].item())
            step_grad_norm = float(metric_host[5].item())
            step_mtp_valid_tokens_host = int(metric_host[6].item())
            step_attn_grad = float(metric_host[7].item())
            step_chunk_main_losses = [
                float(metric_host[8 + i].item()) if valid else None
                for i, valid in enumerate(chunk_valid_tokens_accum)
            ]
            step_chunk_mtp_losses = [
                float(metric_host[8 + logical_geometry.chunks + i].item()) if valid else None
                for i, valid in enumerate(chunk_valid_tokens_accum)
            ]
            if step_bad_state:
                raise RuntimeError(
                    "Non-finite training state before optimizer step: "
                    f"loss={step_train_loss!r} grad_norm={step_grad_norm!r}. "
                    "Optimizer update was not applied."
                )
            timing_t9 = timing_now()
            if step_timing:
                timing_accum["grad"] += timing_t9 - timing_t8

            lr = get_lr(step, max_steps, learning_rate=learning_rate, min_lr=min_lr, warmup_steps=warmup_steps)
            optimizer.set_lr_from_schedule(lr, learning_rate)

            with nvtx_range("TRAIN/OPTIMIZER_MUON_LION8BIT"):
                optimizer.step()
                audit_and_invalidate_sm120_fp4_weight_caches(model)
                optimizer.zero_grad(set_to_none=True)
                reset_sm120_fp4_accumulated_grads(model)
                prefetch_sm120_fp4_weight_caches(model)
                if _LOOP_GRAPH_PROBE:
                    _sig = tuple(_p.data_ptr() for _p in model.parameters())
                    if _LOOP_PROBE['step_sig'] is None:
                        _LOOP_PROBE['step_sig'] = _sig
                    elif _sig != _LOOP_PROBE['step_sig']:
                        raise RuntimeError('KDA_GRAPH_PROBE: Parameter storage addresses changed across optimizer steps (update is not in-place)')
                    _LOOP_PROBE['steps'] += 1
                    _LOOP_PROBE['warmup_done'] = True
                # Metrics only: no allocator-envelope/leak guard in production.
                memory_report = sample_r20_memory_budget_light()
            timing_t10 = timing_now()
            if step_timing:
                timing_accum["optim"] += timing_t10 - timing_t9

            completed_opt_step = step + 1
            if nsys_micro_range_active:
                torch.cuda.nvtx.range_pop()
                nsys_micro_range_active = False
            if NSYS_CAPTURE and nsys_capture_active and completed_opt_step == NSYS_PROFILE_OPT_STEP:
                nsys_profiler_stop()
                nsys_capture_active = False
                print(
                    f"Nsight capture STOP: optimizer_step={completed_opt_step} | "
                    f"captured_final_microbatches={nsys_capture_n}"
                )
            if (
                TORCH_PROFILE
                and torch_profile_active
                and completed_opt_step == TORCH_PROFILE_OPT_STEP
            ):
                assert torch_profiler is not None
                torch_profiler.stop()
                output_prefix = os.path.abspath(TORCH_PROFILE_OUTPUT)
                os.makedirs(os.path.dirname(output_prefix), exist_ok=True)
                torch_profiler.export_chrome_trace(output_prefix + ".json")
                with open(output_prefix + "-table.txt", "w", encoding="utf-8") as profile_file:
                    profile_file.write(
                        torch_profiler.key_averages().table(
                            sort_by="self_cuda_time_total",
                            row_limit=250,
                        )
                    )
                torch_profile_active = False
                torch_profile_done = True
                print(
                    f"Torch profiler STOP: optimizer_step={completed_opt_step} | "
                    f"captured_final_microbatches={torch_profile_n} | output={output_prefix}"
                )

            step += 1
            if _INTEGRATED_LONG_TRAIN:
                _, fim_ratios_used, curriculum_phase_used = dataset.current_weights_and_fim_ratios()
            dataset.set_train_step(step)
            opt_steps_since_log += 1

            denom = max(1, valid_loss_tokens_accum)
            train_loss = step_train_loss
            train_main_loss = step_main_loss
            train_mtp_loss = step_mtp_loss
            train_latent_moe_aux_loss = step_aux_loss
            if not math.isfinite(train_loss):
                raise RuntimeError(f"Non-finite loss before log: {train_loss!r}")
            train_loss_accum = None
            main_loss_accum = None
            mtp_loss_accum = None
            latent_moe_aux_loss_accum = None
            step_valid_loss_tokens = valid_loss_tokens_accum
            step_mtp_valid_tokens = step_mtp_valid_tokens_host
            step_fim_valid_tokens = fim_valid_tokens_accum
            step_normal_valid_tokens = normal_valid_tokens_accum
            if _INTEGRATED_LONG_TRAIN:
                step_chunks = chunk_loss_metrics(
                    chunk_valid_tokens_accum, chunk_fim_tokens_accum,
                    chunk_normal_tokens_accum, step_chunk_main_losses, step_chunk_mtp_losses,
                    step_valid_tokens=step_valid_loss_tokens,
                )
            valid_loss_tokens_accum = 0
            mtp_valid_tokens_accum = None
            fim_valid_tokens_accum = 0
            normal_valid_tokens_accum = 0
            if _INTEGRATED_LONG_TRAIN:
                chunk_main_loss_accum = [None] * logical_geometry.chunks
                chunk_mtp_loss_accum = [None] * logical_geometry.chunks
                chunk_valid_tokens_accum = [0] * logical_geometry.chunks
                chunk_fim_tokens_accum = [0] * logical_geometry.chunks
                chunk_normal_tokens_accum = [0] * logical_geometry.chunks
            loss_token_ratio = step_valid_loss_tokens / max(1, tokens_per_step)
            loss_tokens_since_log += step_valid_loss_tokens
            ema_loss = train_loss if ema_loss is None else ema_beta * ema_loss + (1.0 - ema_beta) * train_loss

            just_logged = False
            interval_metrics = None
            if step % log_interval == 0:
                if device == "cuda":
                    torch.cuda.synchronize()
                now = time.time()
                dt = now - last_log_time
                tokens_processed = tokens_per_step * opt_steps_since_log
                tps = tokens_processed / (dt + 1e-6)
                loss_tps = loss_tokens_since_log / (dt + 1e-6)
                sec_per_step = dt / max(1, opt_steps_since_log)

                if device == "cuda":
                    mem_alloc = torch.cuda.memory_allocated() / 1024**3
                    mem_reserved = torch.cuda.memory_reserved() / 1024**3
                    max_mem_alloc = torch.cuda.max_memory_allocated() / 1024**3
                    max_mem_reserved = torch.cuda.max_memory_reserved() / 1024**3
                    driver_free_b, driver_total_b = torch.cuda.mem_get_info()
                    driver_free_gib = driver_free_b / 1024**3
                    driver_total_gib = driver_total_b / 1024**3
                    driver_used_gib = driver_total_gib - driver_free_gib
                    mem_s = (
                        f"Mem {mem_alloc:.1f}/{mem_reserved:.1f}GB | "
                        f"Peak {max_mem_alloc:.1f}GB | PeakRes {max_mem_reserved:.1f}GB | "
                        f"GPUUsed {driver_used_gib:.1f}/{driver_total_gib:.1f}GB | "
                        f"GPUFree {driver_free_gib:.1f}GB"
                    )
                else:
                    mem_s = "Mem n/a"

                if use_stateless_data_pipeline or dataloader_num_workers == 0:
                    fim_stats = f" | FIM {dataset.fim_docs}/{dataset.fim_docs + dataset.normal_docs}"
                    token_mix_stats = " | " + dataset.source_token_mix_string()
                else:
                    fim_stats = " | FIM worker-local"
                    token_mix_stats = " | TokMix worker-local"
                curriculum_stats = " | " + dataset.curriculum_status_string()
                ds_moe_stats = ""

                timing_stats = ""
                timing_breakdown = None
                if step_timing:
                    timing_denom = max(1, opt_steps_since_log)
                    timing_breakdown = {
                        name: seconds / timing_denom
                        for name, seconds in timing_accum.items()
                    }
                    timing_stats = (
                        " | Time "
                        f"data={timing_accum['data'] / timing_denom:.2f}s "
                        f"xfer={timing_accum['transfer'] / timing_denom:.2f}s "
                        f"fwd={timing_accum['forward'] / timing_denom:.2f}s "
                        f"mainCE={timing_accum['main_loss'] / timing_denom:.2f}s "
                        f"mtp={timing_accum['mtp'] / timing_denom:.2f}s "
                        f"stats={timing_accum['stats'] / timing_denom:.2f}s "
                        f"bwd={timing_accum['backward'] / timing_denom:.2f}s "
                        f"grad={timing_accum['grad'] / timing_denom:.2f}s "
                        f"opt={timing_accum['optim'] / timing_denom:.2f}s"
                    )

                attn_grad_value = step_attn_grad
                print(
                    f"Step {step}/{max_steps} | "
                    f"TrainLoss {train_loss:.4f} | "
                    f"MainLoss {train_main_loss:.4f} | "
                    f"MTPLoss {train_mtp_loss:.4f} | "
                    f"Aux0 {train_latent_moe_aux_loss:.4e} | "
                    f"EMA {ema_loss:.4f} | "
                    f"LR {lr:.2e} | "
                    f"GradNorm {step_grad_norm:.2f} | "
                    f"AttnGrad {attn_grad_value:.3e} | "
                    f"ValidTok {step_valid_loss_tokens:,} | "
                    f"LossTokRatio {loss_token_ratio:.2%} | "
                    f"MTPValid {step_mtp_valid_tokens:,} | "
                    f"FIMValid {step_fim_valid_tokens:,} | "
                    f"NormalValid {step_normal_valid_tokens:,} | "
                    f"{tps:,.0f} raw tok/s | "
                    f"{loss_tps:,.0f} loss tok/s | "
                    f"{sec_per_step:.2f}s/step | "
                    f"{mem_s}"
                    f"{ds_moe_stats}"
                    f"{timing_stats}"
                    f"{fim_stats}"
                    f"{curriculum_stats}"
                    f"{token_mix_stats}"
                )

                interval_metrics = {
                    "steps": int(opt_steps_since_log),
                    "elapsed_seconds": float(dt),
                    "seconds_per_step": float(sec_per_step),
                    "raw_tokens_per_second": float(tps),
                    "valid_loss_tokens_per_second": float(loss_tps),
                    "driver_free_gib": float(driver_free_gib) if device == "cuda" else None,
                    "driver_used_gib": float(driver_used_gib) if device == "cuda" else None,
                }
                if timing_breakdown is not None:
                    interval_metrics["timing_seconds_per_step"] = timing_breakdown
                opt_steps_since_log = 0
                loss_tokens_since_log = 0
                last_log_time = time.time()
                if step_timing:
                    for key in timing_accum:
                        timing_accum[key] = 0.0
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                just_logged = True

            if _INTEGRATED_LONG_TRAIN:
                assert previous_data_counters is not None
                current_data_counters = dataset_counters(dataset)
                data_counts = dataset_step_counts(previous_data_counters, current_data_counters)
                previous_data_counters = current_data_counters
                if data_counts["valid_loss_tokens"] != step_valid_loss_tokens:
                    raise RuntimeError("logged dataset valid tokens disagree with optimizer step")
                append_longtrain_metric({
                    "event": "optimizer_step",
                    "step": int(step),
                    "max_steps": int(max_steps),
                    "train_loss": float(train_loss),
                    "main_loss": float(train_main_loss),
                    "mtp_loss": float(train_mtp_loss),
                    "weighted_mtp_loss": float(config.mtp_loss_weight * train_mtp_loss),
                    "aux_loss": float(train_latent_moe_aux_loss),
                    "ema_loss": float(ema_loss),
                    "lr": float(lr),
                    "optimizer_group_lrs": {
                        name: [float(group["lr"]) for group in opt.param_groups]
                        for name, opt in optimizer.named_optimizers
                    },
                    "grad_norm": float(step_grad_norm),
                    "attn_grad": float(step_attn_grad) if just_logged else None,
                    "raw_tokens": int(tokens_per_step),
                    "valid_loss_tokens": int(step_valid_loss_tokens),
                    "mtp_valid_tokens": int(step_mtp_valid_tokens),
                    "fim_valid_tokens": int(step_fim_valid_tokens),
                    "normal_valid_tokens": int(step_normal_valid_tokens),
                    "loss_token_ratio": float(loss_token_ratio),
                    "cumulative_raw_tokens": int(step * tokens_per_step),
                    "cumulative_valid_loss_tokens": int(current_data_counters["valid_loss_tokens"]),
                    "curriculum_phase_used": int(curriculum_phase_used),
                    "fim_ratios_used": {
                        name: float(value)
                        for name, value in zip(("code", "web", "math"), fim_ratios_used)
                    },
                    "logical_chunks": step_chunks,
                    "data_step": data_counts,
                    "data_total": current_data_counters,
                    "hisa_calls": hisa_stats(reset=True) if hisa_stats is not None else None,
                    "current_allocated_gib": float(memory_report["current_allocated_gib"]),
                    "current_reserved_gib": float(memory_report["current_reserved_gib"]),
                    "peak_allocated_gib": float(memory_report["peak_allocated_gib"]),
                    "peak_reserved_gib": float(memory_report["peak_reserved_gib"]),
                    "interval": interval_metrics,
                })

            checkpointed_this_step = False
            if step > 0 and step % checkpoint_interval == 0:
                save_checkpoint(model, optimizer, step, checkpoint_path, dataset=dataset, checkpoint_config=checkpoint_config)
                checkpointed_this_step = True
                if just_logged and device == "cuda":
                    torch.cuda.synchronize()
                    last_log_time = time.time()
                    torch.cuda.reset_peak_memory_stats()
            if _INTEGRATED_LONG_TRAIN and _LONGTRAIN_STOP_REQUESTED:
                if not checkpointed_this_step:
                    save_checkpoint(
                        model, optimizer, step, checkpoint_path,
                        dataset=dataset, checkpoint_config=checkpoint_config,
                    )
                append_longtrain_metric({
                    "event": "graceful_stop", "step": int(step),
                    "signal": _LONGTRAIN_STOP_SIGNAL,
                })
                print(
                    f"long-train graceful stop committed at optimizer step {step}; "
                    f"signal={_LONGTRAIN_STOP_SIGNAL}"
                )
                if use_stateless_data_pipeline:
                    dataset.close()
                return
            # Qualification runs retain a synchronized per-step wall clock.  Long
            # training deliberately leaves Muon's tail D2H outstanding so it can
            # overlap the next model step; log/checkpoint paths already synchronize
            # when an exact wall-clock or durable state is required.
            step_wall_sync = (
                not _INTEGRATED_LONG_TRAIN
                or os.environ.get("R22_STEP_WALL_SYNC", "0") == "1"
            )
            if step_wall_sync:
                if device == 'cuda':
                    torch.cuda.synchronize()
                r20_step_wall_end = time.time()
                print(
                    f'R20 step wall | step={step}/{max_steps} '
                    f'seconds={r20_step_wall_end - r20_step_wall_start:.6f}'
                )
                r20_step_wall_start = time.time()

        if nsys_micro_range_active:
            torch.cuda.nvtx.range_pop()
            nsys_micro_range_active = False

    if _LOOP_GRAPH_PROBE:
        print(
            f"KDA_GRAPH_PROBE verdict | optimizer_steps={_LOOP_PROBE['steps']} "
            f"| distinct_slot_banks={len(_LOOP_PROBE['slot_sigs'])} "
            f"| storage changes at step boundaries: {_LOOP_PROBE['step_boundary_changes']} "
            f"| within-step changes: 0 (would have raised)"
        )

    if _INTEGRATED_LONG_TRAIN and step != max_steps:
        raise RuntimeError(f"long-train data stream ended at step {step} before target {max_steps}")
    if save_final_checkpoint:
        save_checkpoint(model, optimizer, step, final_checkpoint_path, dataset=dataset, checkpoint_config=checkpoint_config)
    else:
        print("Final checkpoint skipped by SAVE_FINAL_CHECKPOINT=0 (benchmark-only mode).")
    if use_stateless_data_pipeline:
        dataset.close()
    if validation_info is not None:
        from speed.training_metrics import paired_web_holdout

        if paired_web_holdout(structured_data_path, validation_path) != {
            key: validation_info[key]
            for key in ("split_id", "validation_trainpack_sha256", "validation_base_tokens", "validation_records")
        }:
            raise RuntimeError("holdout split changed during training")
        result = evaluate_logical_holdout(
            model, config, tokenizer, validation_path, tokenizer_sha256,
            logical_geometry=logical_geometry, groups=validation_groups,
            seed=validation_seed, max_steps=max_steps,
            curriculum_fim_ratios=curriculum_fim_ratios,
        )
        append_longtrain_metric({
            "event": "validation", "step": int(step), **result,
            "split_id": validation_info["split_id"],
            "validation_trainpack_sha256": validation_info["validation_trainpack_sha256"],
        })
        print(
            f"Holdout step {step} | val_main_loss={result['val_main_loss']:.6f} | "
            f"valid_tokens={result['valid_loss_tokens']:,} | "
            f"logical_groups={validation_groups}"
        )
    append_longtrain_metric({
        "event": "run_end",
        "step": int(step),
        "max_steps": int(max_steps),
        "checkpoint": os.path.abspath(final_checkpoint_path) if save_final_checkpoint else None,
    })

def _install_production_kda_intra():
    """Bind the qualified SM120 intra implementation from this project."""
    import hashlib
    import importlib
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parent
    os.environ.setdefault('KDA_REPLAY_REUSE', '1')
    os.environ.setdefault('LANDMARK_SPLIT_TUNING', 'optimized')
    if os.environ.get('KDA_SAFE_GATE', '0') == '1':
        # The qualified Gluon control layout rejects safe_gate; the native
        # Triton intra is the official SAFE_GATE M=16 TensorCore path.
        return {'implementation': 'triton_safe_gate',
                'replay_reuse': os.environ['KDA_REPLAY_REUSE'],
                'landmark_tuning': os.environ['LANDMARK_SPLIT_TUNING']}
    if os.environ.get('KDA_INTRA_GLUON_MODE', 'control') != 'control':
        raise RuntimeError('Production KDA intra supports the qualified control layout only')
    path = root / 'speed/overlays/fla/fla/ops/kda/chunk_intra_gluon.py'
    expected = '2d4dac9628acbdc6e97b813a63106a4e905e839148bc14267222203a1b3dbb55'
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Production KDA intra does not match its qualified source')
    kda = importlib.import_module('fla.ops.kda.chunk_bwd')
    native = importlib.import_module('fla.ops.kda.chunk_intra')
    optimized = importlib.import_module('fla.ops.kda.chunk_intra_gluon')
    if not all(Path(m.__file__).resolve().is_relative_to(root)
               for m in (kda, native, optimized)):
        raise RuntimeError('KDA modules must resolve to this training project')
    if Path(optimized.__file__).resolve() != path:
        raise RuntimeError('Production KDA intra resolved to another project')
    if kda.chunk_kda_bwd_intra not in (native.chunk_kda_bwd_intra,
                                      optimized.chunk_kda_bwd_intra):
        raise RuntimeError('Unexpected existing KDA intra replacement')
    kda.chunk_kda_bwd_intra = optimized.chunk_kda_bwd_intra
    return {'implementation': 'gluon_control', 'kernel_sha256': expected,
            'kernel_path': str(path), 'consumer_module': str(Path(kda.__file__).resolve()),
            'replay_reuse': os.environ['KDA_REPLAY_REUSE'],
            'landmark_tuning': os.environ['LANDMARK_SPLIT_TUNING']}


if __name__ == "__main__":
    print("KDA intra installed | " + repr(_install_production_kda_intra()), flush=True)
    main()
