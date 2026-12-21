"""Pure-native GPT language model with Loop2, Landmark, MTP, and KV-cache support."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from speed.common import (
    autocast_context_for_tensor as _autocast_context_for_tensor,
    validate_cache_capacity as _validate_cache_capacity,
)
from speed.landmark.training import (
    augment_training_sequence,
    gather_training_real_states,
)
from speed.loop2 import (
    _loop_slot_plan,
    activation_checkpoint,
    finalize_loop_logical_state,
    require_non_looped_cached_decode,
    resolve_loop_core_bounds,
    run_loop_logical_blocks,
    validate_loop_logical_state,
)
from speed.mtp import (
    build_mtp_modules,
    compute_mtp_dense_targets as _compute_mtp_dense_targets,
    compute_mtp_loss as _compute_mtp_loss,
)
from speed.rmsnorm.native import NativeRMSNorm

from .block import Block


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self._r28_mla_mlp_outer_checkpoint = (
            os.environ.get("R28_MLA_MLP_OUTER_CHECKPOINT", "0") == "1"
        )
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config, layer_idx=i) for i in range(config.n_layer)]),
            ln_f=NativeRMSNorm(config.n_embd, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True))),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.landmark_embedding = (
            nn.Parameter(torch.empty(config.n_embd))
            if bool(getattr(config, "landmark_enabled", False))
            else None
        )
        mtp_init_rng_state = torch.get_rng_state()
        self.mtp_modules = build_mtp_modules(
            config,
            block_cls=Block,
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
            if hasattr(module, "reset_fused_parameters"):
                module.reset_fused_parameters(self.config.init_std)
        if self.landmark_embedding is not None:
            nn.init.normal_(self.landmark_embedding, mean=0.0, std=self.config.init_std)

        # Weight tying: saves ~vocab_size * n_embd parameters and optimizer state.
        if config.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight

        # Zero-initialized per-channel residual gate for Stage-1->Stage-2 loop expansion
        # (UpLoop / LoopUS): alpha = tanh(gate) starts at 0 so pass 1 is an exact identity
        # at step 0 and smoothly opens as gradients flow through subsequent loop passes.
        if bool(getattr(config, "loop_residual_gate", False)) and int(getattr(config, "loop_steps", 1)) > 1:
            self.loop_residual_gate: nn.Parameter | None = nn.Parameter(
                torch.zeros(int(config.n_embd))
            )
        else:
            self.loop_residual_gate = None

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
        loops = int(getattr(self.config, "loop_steps", 1))
        ckpt_mode = str(getattr(self.config, "activation_checkpoint_mode", "block")).lower()
        use_unified_logical = loops > 1 or (
            bool(getattr(self.config, "landmark_enabled", False))
            and bool(getattr(self.config, "mla_use_nope", False))
            and str(getattr(self.config, "kda_mixer", "gdn2")).lower() == "gdn2"
            and len(self.transformer.h) % 4 == 0
            and ckpt_mode in ("block", "off", "none", "false", "0")
        )
        if use_unified_logical:
            hidden, _ = self.forward_logical_chunk(
                idx, state=None, is_first_microbatch=is_first_microbatch
            )
            return hidden
        # Transformer Engine's CUDA-graph wrapper requires this model-level
        # keyword so it can refresh quantized weights on the first accumulation
        # microbatch and reuse them on the remaining microbatches.  Ordinary
        # eager callers omit it and retain the existing external control path.
        if is_first_microbatch is not None:
            from speed.fp8.runtime import set_te_first_microbatch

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
                        kda_stride = max(1, int(getattr(self.config, "kda_block_checkpoint_stride", 1)))
                        kda_block_checkpoint = bool(block.is_linear_attn_checkpointed())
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
                            # Attention checkpoint disabled for this layer; FP8 MLP checkpoint
                            # (if any) is governed independently by Block._should_checkpoint_fp8_mlp.
                            x = block(x)
                    else:
                        if bool(getattr(self.config, "mla_block_checkpoint", True)):
                            raise RuntimeError("R20 forbids whole-MLA-block checkpointing")
                        x = block(
                            x,
                            checkpoint_attention=False,
                            checkpoint_mlp=self._r28_mla_mlp_outer_checkpoint,
                        )
                elif checkpoint_mode in ("selective", "attention"):
                    # Selective mode: checkpoint memory-heavy MLA attention and every MLP.
                    # KDA attention is backed by the recurrent/chunk kernel and is cheap enough
                    # to keep out of recompute.
                    x = block(
                        x,
                        checkpoint_attention=not block.is_kda_layer,
                        checkpoint_mlp=(
                            True if block.is_kda_layer else self._r28_mla_mlp_outer_checkpoint
                        ),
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
            from speed.fp8.runtime import set_te_first_microbatch

            set_te_first_microbatch(bool(is_first_microbatch))
        chunks = int(getattr(self.config, "logical_context_chunks", 1))
        loops = int(getattr(self.config, "loop_steps", 1))
        if chunks < 1:
            raise RuntimeError(f"forward_logical_chunk requires logical_context_chunks >= 1, got {chunks}")
        core_start, core_end = resolve_loop_core_bounds(
            len(self.transformer.h),
            getattr(self.config, "loop_core_start", 0),
            getattr(self.config, "loop_core_end", None),
        )
        plan = _loop_slot_plan(
            len(self.transformer.h),
            loops,
            core_start=core_start,
            core_end=core_end,
            whole_core=(self.loop_residual_gate is not None),
        )
        if not bool(getattr(self.config, "landmark_enabled", False)):
            raise RuntimeError("logical-context training requires Landmark Attention")
        expected_real = int(getattr(self.config, "training_real_context_size", idx.size(1)))
        if idx.ndim != 2 or idx.size(1) != expected_real:
            raise RuntimeError(
                f"logical-context chunk expects idx [B,{expected_real}], got {tuple(idx.shape)}"
            )

        layer_memories, chunks_seen = validate_loop_logical_state(
            self, state, plan=plan, loops=loops
        )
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

        is_final_logical_chunk = (chunks_seen + 1) >= chunks
        max_history_tokens = (
            0
            if is_final_logical_chunk
            else int(getattr(self.config, "logical_history_model_positions", 0))
        )
        x, new_memories = run_loop_logical_blocks(
            self.transformer.h,
            x,
            layer_memories,
            plan=plan,
            loops=loops,
            max_history_tokens=max_history_tokens,
            output_final_state=not is_final_logical_chunk,
            core_start=core_start,
            core_end=core_end,
            loop_residual_gate=self.loop_residual_gate,
        )

        out_state = finalize_loop_logical_state(
            self,
            new_memories,
            chunks_seen=chunks_seen,
            chunks=chunks,
            loops=loops,
        )
        x = self.transformer.ln_f(x)
        x = gather_training_real_states(x, block_size=int(self.config.landmark_block_size))
        return x, out_state

    def compute_mtp_dense_targets(
        self,
        idx,
        base_hidden,
        targets,
        ignore_index=-1,
        bos_token_id=None,
    ):
        """Return dense MTP hidden states and ignore-index masked targets."""
        return _compute_mtp_dense_targets(
            self,
            idx,
            base_hidden,
            targets,
            ignore_index=ignore_index,
            bos_token_id=bos_token_id,
        )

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
        return _compute_mtp_loss(
            self,
            idx,
            base_hidden,
            targets,
            loss_backend=loss_backend,
            liger_flce_loss=liger_flce_loss,
            ignore_index=ignore_index,
            sanity_max=sanity_max,
            bos_token_id=bos_token_id,
        )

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
        """Run full prompt prefill and return logits plus per-layer KV cache."""
        require_non_looped_cached_decode(self.config, context="prefill")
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
        """Decode one token using an existing per-layer KV cache."""
        require_non_looped_cached_decode(self.config, context="decode")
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
        """Return cache stats for inference memory checks."""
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
        """Simple inference smoke-test generator using the KV cache path."""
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
        """Debug helper: compare full forward logits with prefill+decode logits."""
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
