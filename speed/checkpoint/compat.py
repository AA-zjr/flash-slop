"""Checkpoint config serialization and long-train resume compatibility checks."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from speed.runtime.logging import log_rank0

_MISSING = object()

# Core config schema serialized into every checkpoint: (attr_name, cast, default_or_MISSING).
# Fields with _MISSING are required on config; others fall back to schema defaults for
# lightweight test configs.
_CORE_FIELDS: tuple[tuple[str, type, Any], ...] = (
    ("vocab_size", int, _MISSING),
    ("vocab_size_requested", int, None),
    ("vocab_size_multiple", int, 1),
    ("block_size", int, _MISSING),
    ("training_real_context_size", int, None),
    ("logical_context_size", int, None),
    ("logical_context_chunks", int, 1),
    ("logical_real_context_size", int, None),
    ("logical_history_model_positions", int, 0),
    ("landmark_enabled", bool, False),
    ("landmark_backend", str, "triton"),
    ("landmark_block_size", int, 64),
    ("landmark_num_blocks", int, 0),
    ("landmark_remote_top_m", int, 0),
    ("landmark_remote_route_tile", int, 64),
    ("landmark_remote_route_query_chunk", int, 2048),
    ("hisa_enabled", bool, False),
    ("hisa_block_top_m", int, 32),
    ("hisa_token_top_k", int, 0),
    ("n_layer", int, _MISSING),
    ("n_head", int, _MISSING),
    ("n_embd", int, _MISSING),
    ("kimi_linear_enabled", bool, _MISSING),
    ("kda_to_mla_ratio", int, _MISSING),
    ("kda_head_dim", int, _MISSING),
    ("kda_short_conv_kernel_size", int, _MISSING),
    ("kda_chunk_size", int, _MISSING),
    ("kda_conv_backend", str, _MISSING),
    ("kda_use_causal_conv1d", bool, _MISSING),
    ("kda_fused_conv_l2norm_d128", bool, False),
    ("kda_fuse_gate_beta", bool, _MISSING),
    ("kda_safe_gate", bool, False),
    ("kda_gate_lower_bound", float, -5.0),
    ("kda_fuse_norm_gate", bool, _MISSING),
    ("kda_disable_internal_recompute", bool, False),
    ("mla_use_nope", bool, _MISSING),
    ("mla_attention_backend", str, _MISSING),
    ("gated_attention_enabled", bool, True),
    ("gated_attention_position", str, "sdpa"),
    ("gated_attention_granularity", str, "elementwise"),
    ("gated_attention_head_specific", bool, True),
    ("gated_attention_activation", str, "sigmoid"),
    ("mla_kv_rank", int, _MISSING),
    ("mla_q_rank", int, _MISSING),
    ("mla_qk_nope_head_dim", int, _MISSING),
    ("mla_qk_rope_head_dim", int, _MISSING),
    ("mla_v_head_dim", int, _MISSING),
    ("tie_embeddings", bool, _MISSING),
    ("init_std", float, _MISSING),
    ("model_dtype", str, "fp32"),
    ("fp8_enabled", bool, False),
    ("fp8_recipe", str, "delayed"),
    ("fp8_format", str, "hybrid"),
    ("fp8_margin", int, 0),
    ("fp8_amax_history_len", int, 16),
    ("fp8_amax_compute_algo", str, "max"),
    ("fp8_scope", str, "mlp_kda_qkv_o"),
    ("fp8_cache_weights", bool, True),
    ("fp8_include_mtp", bool, False),
    ("fused_mlp_enabled", bool, False),
    ("fused_mlp_backend", str, "te"),
    ("mla_fuse_qkv_rope_pack", bool, False),
    ("mla_fuse_gate_o_proj", bool, False),
    ("mtp_enabled", bool, False),
    ("mtp_depth", int, 0),
    ("mtp_loss_weight", float, 0.0),
    ("mtp_chain_mask", bool, True),
    ("mtp_boundary_mask", bool, True),
    ("mtp_compile", bool, True),
    ("mtp_checkpoint_block", bool, True),
    ("mtp_pad_to_multiple", int, 1),
    ("mtp_debug_validate_idx", bool, False),
    ("activation_checkpoint_mode", str, _MISSING),
    ("kda_block_checkpoint", bool, False),
    ("kda_checkpoint_scope", str, "attention"),
    ("kda_block_checkpoint_stride", int, 1),
    ("kda_block_checkpoint_offset", int, 0),
    ("kda_strided_uncheckpointed", bool, True),
    ("mla_block_checkpoint", bool, True),
    ("fuse_rmsnorm", bool, _MISSING),
    ("fim_loss_mode", str, _MISSING),
    ("fim_score_eos", bool, _MISSING),
    ("loss_backend", str, _MISSING),
)

_GDN2_FIELDS: tuple[tuple[str, type, Any], ...] = (
    ("gdn2_head_dim", int, 128),
    ("gdn2_expand_v", float, 1.0),
    ("gdn2_num_v_heads", int, 0),
    ("gdn2_short_conv_kernel_size", int, 4),
    ("gdn2_use_short_conv", bool, True),
    ("gdn2_allow_neg_eigval", bool, False),
    ("gdn2_safe_gate", bool, False),
    ("gdn2_gate_lower_bound", float, -5.0),
    ("gdn2_fused", bool, True),
    ("gdn2_fuse_in_norm", bool, True),
)

_GDN2_FP8_FIELDS: tuple[tuple[str, type, Any], ...] = (
    ("gdn2_decay_precision", str, "bf16"),
    ("gdn2_bw_precision", str, "fp8"),
    ("gdn2_out_gate_precision", str, "bf16"),
    ("gdn2_fgbw_down_precision", str, "bf16"),
)

_CTX_TRANSITION_KEYS: tuple[str, ...] = (
    "block_size",
    "training_real_context_size",
    "logical_context_size",
    "logical_context_chunks",
    "logical_real_context_size",
    "logical_history_model_positions",
    "landmark_num_blocks",
    "landmark_remote_top_m",
    "hisa_enabled",
    "hisa_block_top_m",
    "mtp_pad_to_multiple",
)

_UMOLT_TRANSITION_KEYS: tuple[str, ...] = (
    "umolt_enabled",
    "umolt_encoder_layers",
    "umolt_num_loops",
    "umolt_loop_loss_weights",
    "umolt_detach_loop_feedback",
    "umolt_qk_norm",
    "umolt_depth_sources",
    "umolt_decoder_gdn2_mode",
)

_RECOMPUTE_KEYS: tuple[str, ...] = (
    "kda_block_checkpoint",
    "kda_block_checkpoint_stride",
    "kda_block_checkpoint_offset",
    "mtp_checkpoint_block",
)

_STAGE_TRAINING_KEYS: tuple[str, ...] = (
    "micro_batch_size",
    "grad_accum_steps",
    "gradient_accumulation_steps",
    "global_gradient_accumulation_steps",
    "world_size",
    "max_steps",
    "long_train_total_steps",
    "lr_schedule",
    "lr_decay_frac",
    "lr_decay_steps",
    "warmup_steps",
    "lr_rewarmup_start_step",
    "lr_rewarmup_steps",
    "checkpoint_path",
)


def _extract_fields(config: Any, specs: tuple[tuple[str, type, Any], ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, cast, default in specs:
        if default is _MISSING:
            val = getattr(config, name)
        else:
            val = getattr(config, name, default)
        if val is None:
            continue
        out[name] = cast(val)
    return out


def build_checkpoint_config(
    config,
    tokenizer_name,
    sources,
    *,
    loop_metadata: Mapping[str, Any] | None = None,
    rmsnorm_backend: str | None = None,
) -> dict[str, Any]:
    if loop_metadata is None:
        from speed.model.checkpoint import build_architecture_checkpoint_metadata

        loop_metadata = build_architecture_checkpoint_metadata(config)
    if rmsnorm_backend is None:
        from speed.rmsnorm import TE_RMSNORM_BACKEND

        rmsnorm_backend = str(TE_RMSNORM_BACKEND)

    cfg: dict[str, Any] = dict(loop_metadata)
    cfg.update(_extract_fields(config, _CORE_FIELDS))

    # Derive dependent context defaults when omitted on minimal test configs.
    cfg.setdefault("vocab_size_requested", cfg["vocab_size"])
    cfg.setdefault("training_real_context_size", cfg["block_size"])
    cfg.setdefault("logical_context_size", cfg["block_size"])
    cfg.setdefault("logical_real_context_size", cfg["training_real_context_size"])

    fp8_enabled = bool(cfg["fp8_enabled"])
    cfg["fp8_backend"] = "transformer_engine" if fp8_enabled else "off"
    cfg["rmsnorm_backend"] = str(rmsnorm_backend)
    cfg["tokenizer"] = tokenizer_name
    cfg["fim_tokens"] = {
        "prefix": config.fim_prefix_token,
        "suffix": config.fim_suffix_token,
        "middle": config.fim_middle_token,
    }
    cfg["data_sources"] = list(sources)
    cfg["curriculum"] = {
        "source_sampling": str(getattr(config, "curriculum_source_sampling", "weighted")),
        "boundary_fracs": [
            float(x.strip())
            for x in str(getattr(config, "curriculum_boundary_fracs", "0.75")).split(",")
            if x.strip()
        ],
        "transition_frac": float(getattr(config, "curriculum_transition_frac", 0.05)),
        "phase_weights": [
            str(getattr(config, "curriculum_phase0_weights", "38,40,22")),
            str(getattr(config, "curriculum_phase1_weights", "41,26,33")),
            str(getattr(config, "curriculum_phase2_weights", "41,26,33")),
            str(getattr(config, "curriculum_phase3_weights", "41,26,33")),
        ],
        "phase0_fim": config.curriculum_phase0_fim,
        "phase1_fim": config.curriculum_phase1_fim,
        "phase2_fim": config.curriculum_phase2_fim,
        "phase3_fim": str(getattr(config, "curriculum_phase3_fim", "0.75,0.00,0.70")),
    }

    if str(getattr(config, "kda_mixer", "kda")).lower() == "gdn2":
        cfg["kda_mixer"] = "gdn2"
        cfg.update(_extract_fields(config, _GDN2_FIELDS))
        bw_rank = int(getattr(config, "gdn2_bw_rank", 0))
        if bw_rank > 0:
            cfg["gdn2_bw_rank"] = bw_rank
        if bool(getattr(config, "gdn2_beta_guard", False)):
            cfg["gdn2_beta_guard"] = True
            cfg["gdn2_beta_guard_margin"] = float(getattr(config, "gdn2_beta_guard_margin", 1.0))
        if fp8_enabled:
            cfg.update(_extract_fields(config, _GDN2_FP8_FIELDS))

    if bool(getattr(config, "umolt_enabled", False)):
        cfg["umolt_enabled"] = True
        cfg["umolt_encoder_layers"] = int(getattr(config, "umolt_encoder_layers", cfg["n_layer"] // 2))
        cfg["umolt_num_loops"] = int(getattr(config, "umolt_num_loops", 2))
        cfg["umolt_loop_loss_weights"] = [
            float(w) for w in getattr(config, "umolt_loop_loss_weights", (1.0, 2.0))
        ]
        cfg["umolt_detach_loop_feedback"] = bool(getattr(config, "umolt_detach_loop_feedback", True))
        cfg["umolt_qk_norm"] = bool(getattr(config, "umolt_qk_norm", True))
        cfg["umolt_depth_sources"] = str(getattr(config, "umolt_depth_sources", "all"))
        cfg["umolt_decoder_gdn2_mode"] = str(getattr(config, "umolt_decoder_gdn2_mode", "ct1"))

    if fp8_enabled:
        cfg["mla_qkv_a_precision"] = str(getattr(config, "mla_qkv_a_precision", "bf16"))
        cfg["sm120_fp8_gemm"] = os.environ.get("SM120_FP8_GEMM", "0").strip().lower()
        cfg["sm120_fp8_gemm_mode"] = os.environ.get("SM120_FP8_GEMM_MODE", "p8_k256").strip().lower()
        cfg["sm120_fp8_split_k"] = os.environ.get("SM120_FP8_SPLIT_K", "1").strip()
    return cfg


def _normalize_resume_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Backfill schema defaults for older checkpoints omitting newer optional FP8/GDN-2/curriculum keys."""
    out = copy.deepcopy(cfg)
    cur_blk = out.get("curriculum")
    if isinstance(cur_blk, dict):
        cur_blk.setdefault("transition_frac", 0.0)
    sd_blk = out.get("structured_data")
    if isinstance(sd_blk, dict) and sd_blk.get("schema") == "SBSTRUCT1":
        sd_blk.setdefault("curriculum_transition_frac", 0.0)
    if bool(out.get("fp8_enabled", False)):
        if str(out.get("kda_mixer", "kda")).lower() == "gdn2":
            out.setdefault("gdn2_fgbw_down_precision", "bf16")
        out.setdefault("sm120_fp8_gemm", "0")
        out.setdefault("sm120_fp8_gemm_mode", "p8_k256")
        out.setdefault("sm120_fp8_split_k", "1")
    rs_blk = out.get("runtime_signature")
    if isinstance(rs_blk, dict):
        # Match top-level code_sha256 policy: retain train_sha256 on disk for provenance
        # without blocking resume after a non-recipe bugfix in train.py.
        rs_blk.pop("train_sha256", None)
    return out


def validate_resume_config(
    saved: dict[str, Any],
    current: dict[str, Any],
    *,
    long_train: bool = False,
    code_sha256: str | Callable[[], str] | None = None,
    repo_root: str | Path | None = None,
) -> None:
    _ = (code_sha256, repo_root)
    if not long_train:
        return
    if not isinstance(saved, dict):
        raise RuntimeError("long-train checkpoint has no valid config")
    if saved == current:
        return

    if _normalize_resume_config(saved) == _normalize_resume_config(current):
        return

    allow_ctx_ext = os.environ.get("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0") == "1"
    allow_umolt_adapt = os.environ.get("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "0") == "1"
    if allow_ctx_ext or allow_umolt_adapt:
        saved_ext = _normalize_resume_config(saved)
        current_ext = _normalize_resume_config(current)
        for cfg in (saved_ext, current_ext):
            if allow_ctx_ext:
                for k in _CTX_TRANSITION_KEYS:
                    cfg.pop(k, None)
            if allow_umolt_adapt:
                for k in _UMOLT_TRANSITION_KEYS:
                    cfg.pop(k, None)
            for k in _RECOMPUTE_KEYS:
                cfg.pop(k, None)
            tr = cfg.get("training")
            if isinstance(tr, dict):
                for k in _STAGE_TRAINING_KEYS:
                    tr.pop(k, None)
            rs = cfg.get("runtime_signature")
            if isinstance(rs, dict) and allow_ctx_ext:
                for k in ("hisa_enabled", "hisa_block_top_m", "landmark_remote_top_m"):
                    rs.pop(k, None)
        if saved_ext == current_ext:
            tags = []
            if allow_ctx_ext:
                tags.append(
                    f"context({saved.get('block_size')}->{current.get('block_size')}, "
                    f"logical={saved.get('logical_context_size')}->{current.get('logical_context_size')})"
                )
            if allow_umolt_adapt:
                tags.append(
                    f"umolt({bool(saved.get('umolt_enabled', False))}->{bool(current.get('umolt_enabled', False))}, "
                    f"enc={current.get('umolt_encoder_layers')}, loops={current.get('umolt_num_loops')})"
                )
            log_rank0("Long-train progressive stage transition accepted: " + " + ".join(tags))
            return

    if os.environ.get("LONG_TRAIN_ALLOW_LEGACY_RESUME", "0") == "1":
        saved_legacy = copy.deepcopy(saved)
        current_legacy = copy.deepcopy(current)
        for cfg in (saved_legacy, current_legacy):
            training = cfg.get("training")
            if isinstance(training, dict):
                training.pop("data_pipeline", None)
                training.pop("data_pipeline_seed", None)
            runtime_signature = cfg.get("runtime_signature")
            if isinstance(runtime_signature, dict):
                for k in ("datasets", "pyarrow", "tokenizers"):
                    runtime_signature.pop(k, None)
        if saved_legacy == current_legacy:
            log_rank0("Long-train config migration accepted: data pipeline migrated to stateless Parquet.")
            return

    keys = sorted(set(saved) | set(current))
    diffs = [
        f"{key}: saved={saved.get(key)!r} current={current.get(key)!r}"
        for key in keys
        if saved.get(key) != current.get(key)
    ]
    raise RuntimeError(
        "long-train resume recipe changed; exact continuation refused: " + "; ".join(diffs[:20])
    )
