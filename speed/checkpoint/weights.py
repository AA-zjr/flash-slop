"""Model weight loading, warm-start compatibility, and legacy fused-MLP migration."""

from __future__ import annotations

import torch

_LAST_FUSED_MLP_MIGRATED = False


def was_fused_mlp_state_migrated() -> bool:
    return bool(_LAST_FUSED_MLP_MIGRATED)


def migrate_legacy_mlp_state_for_fusion(model, state):
    """Map legacy ln_2 + Sequential MLP tensors into TE LayerNormMLP tensors."""
    global _LAST_FUSED_MLP_MIGRATED
    _LAST_FUSED_MLP_MIGRATED = False
    target = model.state_dict()
    out = dict(state)
    migrated = []
    for prefix, module in model.named_modules():
        if not getattr(module, "is_fused_mlp", False):
            continue
        base = prefix + "." if prefix else ""
        target_candidates = {
            "norm": [
                k
                for k in target
                if k.startswith(base)
                and torch.is_tensor(target[k])
                and target[k].ndim == 1
                and target[k].numel() == module.hidden_size
            ],
            "fc1": [
                k
                for k in target
                if k.startswith(base)
                and torch.is_tensor(target[k])
                and target[k].ndim == 2
                and tuple(target[k].shape) == (module.intermediate_size, module.hidden_size)
            ],
            "fc2": [
                k
                for k in target
                if k.startswith(base)
                and torch.is_tensor(target[k])
                and target[k].ndim == 2
                and tuple(target[k].shape) == (module.hidden_size, module.intermediate_size)
            ],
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
        _LAST_FUSED_MLP_MIGRATED = True
        print(f"   Migrated {len(migrated)} legacy RMSNorm/MLP tensors into fused TE LayerNormMLP.")
    return out


def load_matching_model_weights(model, state, skip_lm_head_if_tied=True):
    """Load only state_dict entries whose names and shapes match the current model.

    This is useful for model-only warm-starts where embeddings/MLPs/norms match but
    some MLA projection shapes changed. Optimizer state is intentionally not loaded
    by this helper.
    """
    old_kda_split_keys = [
        key
        for key in state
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
        prefix = key[: -len("fgb_proj.weight")]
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
        prefix = key[: -len("qkv_a_proj.weight")]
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
        if (
            bias_key in target
            and bias_key not in state
            and old_q_bias_key in state
            and old_kv_bias_key in state
        ):
            fused_bias = torch.cat([state[old_q_bias_key], state[old_kv_bias_key]], dim=0)
            if tuple(fused_bias.shape) == tuple(target[bias_key].shape):
                state[bias_key] = fused_bias
    if migrated_fgb:
        print(
            f"   Migrated old KDA f_a/b/g_a warm-start weights into fgb_proj for {len(migrated_fgb)} layers."
        )
    if migrated_qkv_a:
        print(
            f"   Migrated old MLA q_a/kv_a warm-start weights into qkv_a_proj for {len(migrated_qkv_a)} layers."
        )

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
            merged[: old.shape[0]].copy_(old.to(dtype=merged.dtype, device=merged.device))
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
        if (
            skip_lm_head_if_tied
            and getattr(model.config, "tie_embeddings", False)
            and key == "lm_head.weight"
        ):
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


def load_model_state_for_resume(
    model,
    state,
    *,
    require_backend_state: bool = False,
    forbid_fused_mlp_migration: bool = False,
    allow_new_loop_gate: bool = False,
):
    """Load a resume checkpoint; schema-v2+ long training requires backend state too."""
    state = migrate_legacy_mlp_state_for_fusion(model, state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_new_keys: set[str] = set()
    if allow_new_loop_gate and "loop_residual_gate" in missing:
        gate_param = getattr(model, "loop_residual_gate", None)
        if gate_param is not None:
            with torch.no_grad():
                gate_param.zero_()
            allowed_new_keys.add("loop_residual_gate")
            print(
                "🔄 Loop expansion resume: initialized new 'loop_residual_gate' to exact zeros "
                "(alpha=tanh(0)=0 -> bitwise Stage-1 identity at step 0)."
            )
    eff_missing = [k for k in missing if k not in allowed_new_keys]
    if require_backend_state:
        if eff_missing or unexpected:
            raise RuntimeError(
                "Long-train checkpoint model/backend state is incomplete: "
                f"missing={eff_missing[:20]}, unexpected={unexpected[:20]}"
            )
    else:
        bad_missing = [key for key in eff_missing if not key.endswith("._extra_state")]
        bad_unexpected = [key for key in unexpected if not key.endswith("._extra_state")]
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                "Checkpoint model state is incompatible with the current architecture: "
                f"missing={bad_missing[:20]}, unexpected={bad_unexpected[:20]}"
            )
        te_metadata_missing = [key for key in eff_missing if key.endswith("._extra_state")]
        if te_metadata_missing:
            print(
                f"⚠️ Checkpoint has no Transformer Engine metadata for {len(te_metadata_missing)} modules; "
                "weights were restored, but FP8 scaling history starts fresh."
            )

    if forbid_fused_mlp_migration and was_fused_mlp_state_migrated():
        raise RuntimeError(
            "This checkpoint predates fused TE LayerNormMLP. Model tensors were convertible, "
            "but optimizer parameter ordering is not guaranteed. Move it to MODEL_WARMSTART "
            "and start a new optimizer/checkpoint path."
        )
    return missing, unexpected
