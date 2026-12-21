"""Checkpoint config serialization and long-train exact-resume compatibility checks."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from .io import sha256_file

_R29_RESUME_TRAINING_DEFAULTS = {
    "r29_split_conv_bwd": False,
    "r29_fused_fc1_silu_fp4": False,
}
_R29_RESUME_RUNTIME_DEFAULTS = {
    "r29_split_conv_ext_path": "disabled",
    "r29_split_conv_ext_sha256": "disabled",
    "r29_fc1_producer_policy": "disabled",
}


def build_checkpoint_config(
    config,
    tokenizer_name,
    sources,
    *,
    loop_metadata: Mapping[str, Any] | None = None,
    rmsnorm_backend: str | None = None,
) -> dict[str, Any]:
    if loop_metadata is None:
        from speed.loop2 import loop_checkpoint_metadata

        loop_metadata = loop_checkpoint_metadata(config)
    if rmsnorm_backend is None:
        from speed.rmsnorm import TE_RMSNORM_BACKEND

        rmsnorm_backend = str(TE_RMSNORM_BACKEND)

    cfg: dict[str, Any] = {
        **dict(loop_metadata),
        "vocab_size": int(config.vocab_size),
        "vocab_size_requested": int(getattr(config, "vocab_size_requested", config.vocab_size)),
        "vocab_size_multiple": int(getattr(config, "vocab_size_multiple", 1)),
        "block_size": int(config.block_size),
        "training_real_context_size": int(
            getattr(config, "training_real_context_size", config.block_size)
        ),
        "logical_context_size": int(getattr(config, "logical_context_size", config.block_size)),
        "logical_context_chunks": int(getattr(config, "logical_context_chunks", 1)),
        "logical_real_context_size": int(
            getattr(
                config,
                "logical_real_context_size",
                getattr(config, "training_real_context_size", config.block_size),
            )
        ),
        "logical_history_model_positions": int(
            getattr(config, "logical_history_model_positions", 0)
        ),
        "landmark_enabled": bool(getattr(config, "landmark_enabled", False)),
        "landmark_backend": str(getattr(config, "landmark_backend", "triton")),
        "landmark_block_size": int(getattr(config, "landmark_block_size", 64)),
        "landmark_num_blocks": int(getattr(config, "landmark_num_blocks", 0)),
        "landmark_remote_top_m": int(getattr(config, "landmark_remote_top_m", 0)),
        "landmark_remote_route_tile": int(getattr(config, "landmark_remote_route_tile", 64)),
        "landmark_remote_route_query_chunk": int(
            getattr(config, "landmark_remote_route_query_chunk", 2048)
        ),
        "hisa_enabled": bool(getattr(config, "hisa_enabled", False)),
        "hisa_block_top_m": int(getattr(config, "hisa_block_top_m", 32)),
        "hisa_token_top_k": int(getattr(config, "hisa_token_top_k", 0)),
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
        "kda_fused_conv_l2norm_d128": bool(getattr(config, "kda_fused_conv_l2norm_d128", False)),
        "kda_fuse_gate_beta": bool(config.kda_fuse_gate_beta),
        "kda_safe_gate": bool(getattr(config, "kda_safe_gate", False)),
        "kda_gate_lower_bound": float(getattr(config, "kda_gate_lower_bound", -5.0)),
        "kda_fuse_norm_gate": bool(config.kda_fuse_norm_gate),
        "kda_disable_internal_recompute": bool(
            getattr(config, "kda_disable_internal_recompute", False)
        ),
        "mla_use_nope": bool(config.mla_use_nope),
        "mla_attention_backend": str(config.mla_attention_backend),
        "gated_attention_enabled": bool(getattr(config, "gated_attention_enabled", True)),
        "gated_attention_position": str(getattr(config, "gated_attention_position", "sdpa")),
        "gated_attention_granularity": str(
            getattr(config, "gated_attention_granularity", "elementwise")
        ),
        "gated_attention_head_specific": bool(
            getattr(config, "gated_attention_head_specific", True)
        ),
        "gated_attention_activation": str(
            getattr(config, "gated_attention_activation", "sigmoid")
        ),
        "mla_kv_rank": int(config.mla_kv_rank),
        "mla_q_rank": int(config.mla_q_rank),
        "mla_qk_nope_head_dim": int(config.mla_qk_nope_head_dim),
        "mla_qk_rope_head_dim": int(config.mla_qk_rope_head_dim),
        "mla_v_head_dim": int(config.mla_v_head_dim),
        "tie_embeddings": bool(config.tie_embeddings),
        "init_std": float(config.init_std),
        "model_dtype": str(getattr(config, "model_dtype", "fp32")),
        "fp8_backend": (
            "transformer_engine" if bool(getattr(config, "fp8_enabled", False)) else "off"
        ),
        "fp8_enabled": bool(getattr(config, "fp8_enabled", False)),
        "fp8_recipe": str(getattr(config, "fp8_recipe", "delayed")),
        "fp8_format": str(getattr(config, "fp8_format", "hybrid")),
        "fp8_margin": int(getattr(config, "fp8_margin", 0)),
        "fp8_amax_history_len": int(getattr(config, "fp8_amax_history_len", 16)),
        "fp8_amax_compute_algo": str(getattr(config, "fp8_amax_compute_algo", "max")),
        "fp8_scope": str(getattr(config, "fp8_scope", "mlp_kda_qkv_o")),
        "fp8_cache_weights": bool(getattr(config, "fp8_cache_weights", True)),
        "fp8_include_mtp": bool(getattr(config, "fp8_include_mtp", False)),
        "rmsnorm_backend": str(rmsnorm_backend),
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
            "source_sampling": str(getattr(config, "curriculum_source_sampling", "weighted")),
            "boundary_fracs": [
                float(x.strip())
                for x in str(getattr(config, "curriculum_boundary_fracs", "0.33,0.66,0.85")).split(",")
                if x.strip()
            ],
            "phase_weights": [
                str(getattr(config, "curriculum_phase0_weights", "15,75,10")),
                str(getattr(config, "curriculum_phase1_weights", "75,15,10")),
                str(getattr(config, "curriculum_phase2_weights", "20,10,70")),
                str(getattr(config, "curriculum_phase3_weights", "35,33,32")),
            ],
            "phase0_fim": config.curriculum_phase0_fim,
            "phase1_fim": config.curriculum_phase1_fim,
            "phase2_fim": config.curriculum_phase2_fim,
            "phase3_fim": str(getattr(config, "curriculum_phase3_fim", "0.80,0.00,0.80")),
        },
        "loss_backend": config.loss_backend,
    }
    if str(getattr(config, "kda_mixer", "kda")).lower() == "gdn2":
        cfg["kda_mixer"] = "gdn2"
        cfg["gdn2_head_dim"] = int(getattr(config, "gdn2_head_dim", 128))
        cfg["gdn2_expand_v"] = float(getattr(config, "gdn2_expand_v", 1.0))
        cfg["gdn2_num_v_heads"] = int(getattr(config, "gdn2_num_v_heads", 0))
        if int(getattr(config, "gdn2_bw_rank", 0)) > 0:
            cfg["gdn2_bw_rank"] = int(getattr(config, "gdn2_bw_rank", 0))
        cfg["gdn2_short_conv_kernel_size"] = int(
            getattr(config, "gdn2_short_conv_kernel_size", 4)
        )
        cfg["gdn2_use_short_conv"] = bool(getattr(config, "gdn2_use_short_conv", True))
        cfg["gdn2_allow_neg_eigval"] = bool(getattr(config, "gdn2_allow_neg_eigval", False))
        cfg["gdn2_safe_gate"] = bool(getattr(config, "gdn2_safe_gate", False))
        cfg["gdn2_gate_lower_bound"] = float(getattr(config, "gdn2_gate_lower_bound", -5.0))
        if bool(getattr(config, "gdn2_beta_guard", False)):
            cfg["gdn2_beta_guard"] = True
            cfg["gdn2_beta_guard_margin"] = float(
                getattr(config, "gdn2_beta_guard_margin", 1.0)
            )
        cfg["gdn2_fused"] = bool(getattr(config, "gdn2_fused", True))
        cfg["gdn2_fuse_in_norm"] = bool(getattr(config, "gdn2_fuse_in_norm", True))
        if bool(getattr(config, "fp8_enabled", False)):
            cfg["gdn2_decay_precision"] = str(getattr(config, "gdn2_decay_precision", "bf16"))
            cfg["gdn2_bw_precision"] = str(getattr(config, "gdn2_bw_precision", "fp8"))
            cfg["gdn2_out_gate_precision"] = str(getattr(config, "gdn2_out_gate_precision", "bf16"))
            cfg["gdn2_fgbw_down_precision"] = str(
                getattr(config, "gdn2_fgbw_down_precision", "bf16")
            )
    if bool(getattr(config, "umolt_enabled", False)):
        cfg["umolt_enabled"] = True
        cfg["umolt_encoder_layers"] = int(
            getattr(config, "umolt_encoder_layers", int(config.n_layer) // 2)
        )
        cfg["umolt_num_loops"] = int(getattr(config, "umolt_num_loops", 2))
        cfg["umolt_loop_loss_weights"] = [
            float(w) for w in getattr(config, "umolt_loop_loss_weights", (1.0, 2.0))
        ]
        cfg["umolt_detach_loop_feedback"] = bool(
            getattr(config, "umolt_detach_loop_feedback", True)
        )
        cfg["umolt_qk_norm"] = bool(getattr(config, "umolt_qk_norm", True))
        cfg["umolt_depth_sources"] = str(getattr(config, "umolt_depth_sources", "all"))
        cfg["umolt_decoder_gdn2_mode"] = str(getattr(config, "umolt_decoder_gdn2_mode", "ct1"))
    if bool(getattr(config, "fp8_enabled", False)):
        cfg["mla_qkv_a_precision"] = str(getattr(config, "mla_qkv_a_precision", "bf16"))
        cfg["sm120_fp8_gemm"] = os.environ.get("SM120_FP8_GEMM", "0").strip().lower()
        cfg["sm120_fp8_gemm_mode"] = os.environ.get("SM120_FP8_GEMM_MODE", "p8_k256").strip().lower()
        cfg["sm120_fp8_split_k"] = os.environ.get("SM120_FP8_SPLIT_K", "1").strip()
    return cfg


def _r29_normalize_resume_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Add schema-compatible defaults for checkpoints written before R29 / SM120 FP8 / Sandwich extensions."""
    out = copy.deepcopy(cfg)
    n_layer = int(out.get("n_layer", 0) or 0)
    if n_layer > 0:
        out.setdefault("loop_core_start", 0)
        out.setdefault("loop_core_end", n_layer)
        out.setdefault("loop_residual_gate", False)
    if bool(out.get("fp8_enabled", False)):
        if str(out.get("kda_mixer", "kda")).lower() == "gdn2":
            out.setdefault("gdn2_fgbw_down_precision", "bf16")
        out.setdefault("sm120_fp8_gemm", "0")
        out.setdefault("sm120_fp8_gemm_mode", "p8_k256")
        out.setdefault("sm120_fp8_split_k", "1")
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


def _r29_gpu_qualification_stamp_matches_current(
    *, repo_root: Path, code_sha256: str
) -> tuple[bool, str]:
    """Require the package-local 5090 qualification stamp for an R28->R29 upgrade."""
    root = Path(repo_root).resolve()
    stamp = root / "speed" / "lib" / "r29_gpu_qualification.json"
    if not stamp.is_file():
        return False, f"missing qualification stamp: {stamp}"
    try:
        payload = json.loads(stamp.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid qualification stamp: {exc!r}"
    if payload.get("passed") is not True:
        return False, "qualification stamp does not contain passed=true"
    sig = payload.get("signature")
    if not isinstance(sig, dict):
        return False, "qualification stamp has no signature"

    expected = {
        "train_sha256": str(code_sha256),
        "split_cpp_sha256": "unavailable",
        "split_cu_sha256": "unavailable",
        "split_binary_name": None,
        "split_binary_sha256": None,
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


def _r29_try_accept_resume_compat(
    saved: dict[str, Any],
    current: dict[str, Any],
    *,
    code_sha256: str | Callable[[], str] | None = None,
    repo_root: Path | None = None,
) -> str | None:
    """Return an acceptance reason for the two intentionally compatible R29 cases."""
    saved_n = _r29_normalize_resume_config(saved)
    current_n = _r29_normalize_resume_config(current)

    # Case 1: R28 checkpoint + R29 code with both new operators disabled.
    if saved_n == current_n:
        return "r29-schema-extension"

    saved_training = saved_n.get("training") if isinstance(saved_n.get("training"), dict) else {}
    current_training = (
        current_n.get("training") if isinstance(current_n.get("training"), dict) else {}
    )
    saved_flags = tuple(
        bool(saved_training.get(key, False)) for key in _R29_RESUME_TRAINING_DEFAULTS
    )
    current_flags = tuple(
        bool(current_training.get(key, False)) for key in _R29_RESUME_TRAINING_DEFAULTS
    )

    # Case 2: upgrading from R28 implementation (both flags false/missing) to
    # one or both already-qualified R29 dataflow kernels.
    if saved_flags == (False, False) and any(current_flags):
        if _r29_mask_implementation_fields(saved_n) == _r29_mask_implementation_fields(current_n):
            root = (
                Path(repo_root).resolve()
                if repo_root is not None
                else Path(__file__).resolve().parents[2]
            )
            resolved_sha = (
                code_sha256()
                if callable(code_sha256)
                else (str(code_sha256) if code_sha256 is not None else "unavailable")
            )
            ok, reason = _r29_gpu_qualification_stamp_matches_current(
                repo_root=root, code_sha256=resolved_sha
            )
            if not ok:
                raise RuntimeError(
                    "R28->R29 implementation upgrade was requested, but the package-local "
                    f"RTX 5090 qualification is not valid: {reason}. Run the full R29.1 "
                    "train.sh/r29_gpu_qualify.py before resuming."
                )
            return "r28-to-qualified-r29-implementation-upgrade"
    return None


def validate_resume_config(
    saved: dict[str, Any],
    current: dict[str, Any],
    *,
    long_train: bool = False,
    code_sha256: str | Callable[[], str] | None = None,
    repo_root: str | Path | None = None,
) -> None:
    if not long_train:
        return
    if not isinstance(saved, dict):
        raise RuntimeError("long-train checkpoint has no valid config")
    if saved == current:
        return

    r29_compat = _r29_try_accept_resume_compat(
        saved,
        current,
        code_sha256=code_sha256,
        repo_root=Path(repo_root) if repo_root is not None else None,
    )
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

    allow_ctx_ext = os.environ.get("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0") == "1"
    allow_loop_exp = os.environ.get("LONG_TRAIN_ALLOW_LOOP_EXPANSION", "0") == "1"
    allow_umolt_adapt = os.environ.get("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "0") == "1"
    if allow_ctx_ext or allow_loop_exp or allow_umolt_adapt:
        # Progressive stage transitions (context extension 4K -> 16K/64K, Stage-1 loop=1 ->
        # Stage-2 Sandwich Loop-2 upcycling, or Stage-1 loop=1 -> U-MoLT-CT1 adaptation):
        # allow ONLY stage-transition keys while strictly failing closed on ANY
        # n_layer/n_embd/n_head/vocab/tokenizer/data drift.
        saved_ext = _r29_normalize_resume_config(saved)
        current_ext = _r29_normalize_resume_config(current)
        _ctx_top_keys = (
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
        _loop_top_keys = (
            "loop_steps",
            "loop_core_start",
            "loop_core_end",
            "loop_effective_layers",
            "loop_residual_gate",
        )
        _umolt_top_keys = (
            "umolt_enabled",
            "umolt_encoder_layers",
            "umolt_num_loops",
            "umolt_loop_loss_weights",
            "umolt_detach_loop_feedback",
            "umolt_qk_norm",
            "umolt_depth_sources",
            "umolt_decoder_gdn2_mode",
        )
        _recomp_top_keys = (
            "kda_block_checkpoint",
            "kda_block_checkpoint_stride",
            "kda_block_checkpoint_offset",
            "mtp_checkpoint_block",
        )
        _stage_training_keys = (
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
        for cfg in (saved_ext, current_ext):
            if allow_ctx_ext:
                for k in _ctx_top_keys:
                    cfg.pop(k, None)
            if allow_loop_exp:
                for k in _loop_top_keys:
                    cfg.pop(k, None)
            if allow_umolt_adapt:
                for k in _umolt_top_keys:
                    cfg.pop(k, None)
            for k in _recomp_top_keys:
                cfg.pop(k, None)
            tr = cfg.get("training")
            if isinstance(tr, dict):
                for k in _stage_training_keys:
                    tr.pop(k, None)
            rs = cfg.get("runtime_signature")
            if isinstance(rs, dict) and allow_ctx_ext:
                rs.pop("hisa_enabled", None)
                rs.pop("hisa_block_top_m", None)
                rs.pop("landmark_remote_top_m", None)
        if saved_ext == current_ext:
            tags = []
            if allow_ctx_ext:
                tags.append(
                    f"context({saved.get('block_size')}->{current.get('block_size')}, "
                    f"logical={saved.get('logical_context_size')}->{current.get('logical_context_size')})"
                )
            if allow_loop_exp:
                tags.append(
                    f"loop({saved.get('loop_steps', 1)}->{current.get('loop_steps', 1)}, "
                    f"core=[{current.get('loop_core_start', 0)}:{current.get('loop_core_end', current.get('n_layer'))}), "
                    f"gate={current.get('loop_residual_gate', False)})"
                )
            if allow_umolt_adapt:
                tags.append(
                    f"umolt({bool(saved.get('umolt_enabled', False))}->{bool(current.get('umolt_enabled', False))}, "
                    f"enc={current.get('umolt_encoder_layers')}, loops={current.get('umolt_num_loops')})"
                )
            print("🔄 Long-train progressive stage transition accepted: " + " + ".join(tags) + ".")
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
                runtime_signature.pop("datasets", None)
                runtime_signature.pop("pyarrow", None)
                runtime_signature.pop("tokenizers", None)
        if saved_legacy == current_legacy:
            print(
                "⚠️ Long-train config migration accepted: only the data-pipeline "
                "identity changed from legacy HF streaming to stateless Parquet."
            )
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
