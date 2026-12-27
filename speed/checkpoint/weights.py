"""Model weight loading, warm-start compatibility, and legacy fused-MLP migration."""

from __future__ import annotations

import torch

from speed.runtime.logging import log_rank0, log_verbose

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
        log_rank0(f"   Migrated {len(migrated)} legacy RMSNorm/MLP tensors into fused TE LayerNormMLP.")
    return out


def load_matching_model_weights(model, state, skip_lm_head_if_tied=True):
    """Load only state_dict entries whose names and shapes match the current model.

    This is useful for model-only warm-starts where embeddings/MLPs/norms match but
    some MLA projection shapes changed. Optimizer state is intentionally not loaded
    by this helper.
    """
    target = model.state_dict()
    old_kda_split_keys = [
        key
        for key in state
        if key not in target
        and any(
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

    state = migrate_legacy_mlp_state_for_fusion(model, dict(state))
    if bool(getattr(model, "umolt_enabled", False)):
        state, _ = adapt_loop1_state_dict_to_umolt(model, state)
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
        log_rank0(
            f"   Migrated old KDA f_a/b/g_a warm-start weights into fgb_proj for {len(migrated_fgb)} layers."
        )
    if migrated_qkv_a:
        log_rank0(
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
        log_rank0(
            f"   Partially warm-started {len(partial_loaded)} expanded Gated-Attention projection tensors; "
            "old query/KV rows were copied and new gate rows kept freshly initialized."
        )
        for key, old_shape, new_shape in partial_loaded[:8]:
            log_verbose(f"      {key}: {old_shape} -> {new_shape}")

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
    try:
        from speed.fp8.scale_inv_cache import invalidate_fp8_scale_inv_cache

        invalidate_fp8_scale_inv_cache()
    except Exception:
        pass
    if getattr(model.config, "tie_embeddings", False):
        model.lm_head.weight = model.transformer.wte.weight
    return missing, unexpected, skipped


def adapt_loop1_state_dict_to_umolt(model, state):
    """Adapt a Stage-1 (loop=1) checkpoint state_dict into a U-MoLT-CT1 model.

    - Encoder MLA layers: initialize kv_mem_a/norm/b by copying Local KV slices, and QK norms to ones.
    - Decoder MLA layers: split fused qkv_a_proj into q_a_proj + kv_a_proj_with_mqa, and QK norms to ones.
    - Model-level umolt_loop_output_norm: initialize to ones.
    Returns ``(adapted_state, allowed_new_extra_state_keys)``.
    """
    if not bool(getattr(model, "umolt_enabled", False)):
        return state, set()
    target = model.state_dict()
    out = dict(state)
    allowed_new_extra: set[str] = set()
    adapted_enc = 0
    adapted_dec = 0

    def _fit_rows(src_t: torch.Tensor, dst_template: torch.Tensor) -> torch.Tensor:
        dst = torch.zeros_like(dst_template, device=src_t.device, dtype=src_t.dtype)
        rows = min(int(src_t.size(0)), int(dst.size(0)))
        dst[:rows].copy_(src_t[:rows])
        return dst

    if "umolt_loop_output_norm.weight" in target and "umolt_loop_output_norm.weight" not in out:
        out["umolt_loop_output_norm.weight"] = torch.ones_like(target["umolt_loop_output_norm.weight"])
        if "umolt_loop_output_norm._extra_state" in target and "umolt_loop_output_norm._extra_state" not in out:
            allowed_new_extra.add("umolt_loop_output_norm._extra_state")

    transformer = getattr(model, "transformer", None)
    blocks = getattr(transformer, "h", ()) if transformer is not None else ()
    for idx, block in enumerate(blocks):
        attn = getattr(block, "attn", None)
        role = getattr(attn, "umolt_role", "none")
        if role not in ("encoder", "decoder"):
            continue
        prefix = f"transformer.h.{idx}.attn."
        q_rank = int(getattr(attn, "q_rank", 0))
        kv_rank = int(getattr(attn, "kv_rank", 0))
        rope_dim = int(getattr(attn, "qk_rope_head_dim", 0))
        gate_dim = int(getattr(attn, "sdpa_output_gate_dim", 0))

        # Initialize newly added per-head QK RMSNorm weights to identity (1.0).
        for qk_base in ("q_qk_norm", "k_loc_qk_norm", "k_mem_qk_norm", "k_enc_qk_norm"):
            k = prefix + f"{qk_base}.weight"
            if k in target and k not in out:
                out[k] = torch.ones_like(target[k])
                ek = prefix + f"{qk_base}._extra_state"
                if ek in target and ek not in out:
                    allowed_new_extra.add(ek)

        if role == "encoder":
            kv_mem_a_k = prefix + "kv_mem_a_proj.weight"
            if kv_mem_a_k in target and kv_mem_a_k not in out:
                src_qkv = out.get(prefix + "qkv_a_proj.weight")
                src_kva = out.get(prefix + "kv_a_proj_with_mqa.weight")
                if torch.is_tensor(src_qkv) and q_rank > 0:
                    kv_slice = src_qkv[q_rank : q_rank + kv_rank + rope_dim]
                    out[kv_mem_a_k] = _fit_rows(kv_slice, target[kv_mem_a_k])
                elif torch.is_tensor(src_kva):
                    out[kv_mem_a_k] = _fit_rows(src_kva[: kv_rank + rope_dim], target[kv_mem_a_k])
                if prefix + "kv_mem_a_proj._extra_state" in target:
                    allowed_new_extra.add(prefix + "kv_mem_a_proj._extra_state")
                adapted_enc += 1
            kv_mem_ln_k = prefix + "kv_mem_a_layernorm.weight"
            if kv_mem_ln_k in target and kv_mem_ln_k not in out:
                src_ln = out.get(prefix + "kv_a_layernorm.weight")
                out[kv_mem_ln_k] = (
                    src_ln.detach().clone() if torch.is_tensor(src_ln) else torch.ones_like(target[kv_mem_ln_k])
                )
                ek = prefix + "kv_mem_a_layernorm._extra_state"
                if ek in target and ek not in out:
                    allowed_new_extra.add(ek)
            kv_mem_b_k = prefix + "kv_mem_b_proj.weight"
            if kv_mem_b_k in target and kv_mem_b_k not in out:
                src_kvb = out.get(prefix + "kv_b_proj.weight")
                if torch.is_tensor(src_kvb):
                    out[kv_mem_b_k] = _fit_rows(src_kvb, target[kv_mem_b_k])
                if prefix + "kv_mem_b_proj._extra_state" in target:
                    allowed_new_extra.add(prefix + "kv_mem_b_proj._extra_state")

        elif role == "decoder":
            qa_k = prefix + "q_a_proj.weight"
            kva_k = prefix + "kv_a_proj_with_mqa.weight"
            qkv_k = prefix + "qkv_a_proj.weight"
            if (qa_k in target and qa_k not in out) and (kva_k in target and kva_k not in out) and qkv_k in out:
                old_qkv = out.pop(qkv_k)
                out.pop(prefix + "qkv_a_proj._extra_state", None)
                q_part = old_qkv[:q_rank]
                kv_part = old_qkv[q_rank : q_rank + kv_rank + rope_dim]
                gate_part = old_qkv[q_rank + kv_rank + rope_dim : q_rank + kv_rank + rope_dim + gate_dim]
                qa_src = torch.cat((q_part, gate_part), dim=0) if gate_dim > 0 else q_part
                out[qa_k] = _fit_rows(qa_src, target[qa_k])
                out[kva_k] = _fit_rows(kv_part, target[kva_k])
                if prefix + "q_a_proj._extra_state" in target:
                    allowed_new_extra.add(prefix + "q_a_proj._extra_state")
                if prefix + "kv_a_proj_with_mqa._extra_state" in target:
                    allowed_new_extra.add(prefix + "kv_a_proj_with_mqa._extra_state")
                adapted_dec += 1

    if adapted_enc or adapted_dec:
        log_rank0(
            f"🔄 U-MoLT-CT1 adaptation: initialized {adapted_enc} Encoder MLA Memory-KV blocks "
            f"(from Local KV) and split {adapted_dec} Decoder MLA qkv_a_proj blocks into Q/KV cross-attn."
        )
    return out, allowed_new_extra


def load_model_state_for_resume(
    model,
    state,
    *,
    require_backend_state: bool = False,
    forbid_fused_mlp_migration: bool = False,
    allow_umolt_adaptation: bool = False,
):
    """Load a resume checkpoint; schema-v2+ long training requires backend state too."""
    state = migrate_legacy_mlp_state_for_fusion(model, state)
    allowed_new_keys: set[str] = set()
    if allow_umolt_adaptation:
        state, umolt_extra_keys = adapt_loop1_state_dict_to_umolt(model, state)
        allowed_new_keys.update(umolt_extra_keys)
    missing, unexpected = model.load_state_dict(state, strict=False)
    try:
        from speed.fp8.scale_inv_cache import invalidate_fp8_scale_inv_cache

        invalidate_fp8_scale_inv_cache()
    except Exception:
        pass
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
            log_rank0(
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
