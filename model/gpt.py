"""The reference GPT skeleton: embedding -> blocks -> final norm -> tied head.

Loss is computed outside the model so a fused/cut cross-entropy backend never
triggers Inductor autotune on huge vocab matmuls; see ``train.cutce.dispatch``.

This skeleton deliberately does not enforce the production R20/R28/R29
checkpoint-policy contracts, the Transformer Engine first-microbatch protocol,
or the Loop2 FP4 execution-owner installation. Those are optimization-layer
concerns; ``train.loop.optimized`` carries the portable part of Loop2.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..mla.landmark.training import augment_training_sequence, gather_training_real_states

from ..common import (
    autocast_context_for_tensor,
    detach_state_tree,
    validate_cache_capacity,
)
from ..cutce.dispatch import compute_lm_loss_eager
from ..loop import LOOP_RUNTIME_SCHEMA, check_temporal_slots, run_depth_loop, slot_plan
from ..loop import validate_config as validate_loop_config
from ..rmsnorm import RMSNorm
from .block import Block
from .checkpointing import activation_checkpoint, nvtx_range
from .mtp import MTPModule


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config, layer_idx=i) for i in range(config.n_layer)]),
            ln_f=RMSNorm(config.n_embd),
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
            if hasattr(module, "reset_fused_parameters"):
                module.reset_fused_parameters(self.config.init_std)
        if self.landmark_embedding is not None:
            nn.init.normal_(self.landmark_embedding, mean=0.0, std=self.config.init_std)

        # Weight tying: saves ~vocab_size * n_embd parameters and optimizer state.
        if config.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight

        if int(getattr(config, "loop_steps", 1)) > 1:
            validate_loop_config(config)

    def _install_loop_bookkeeping(self):
        """Track the depth-loop schedule without FP4 execution owners.

        The reference model carries no per-pass quantization state, so the
        parameter banks themselves execute both depth passes. When FP4 modules
        are present, ``train.loop.optimized.install_runtime`` instead attaches
        one parameter-free execution owner per depth pass and owns these flags.
        """
        loops = int(getattr(self.config, "loop_steps", 1))
        self._loop_execution_plan = slot_plan(len(self.transformer.h), loops)
        self._loop_runtime_installed = True
        self._loop_forward_chunks = 0
        self._loop_audited_forward_chunks = 0

    def _loop_memory_ops(self):
        """Return the fused cross-chunk K/V window ops, or ``None`` to stay eager.

        ``train.loop.triton`` is opt-in: it is only wired in when Triton is
        importable and ``LOOP_TRITON=1``. Without it the reference path keeps
        building its window inline, so the numerical behaviour never depends on
        whether this hook fired.
        """
        if self.__dict__.get("_loop_memory_ops_resolved", False):
            return self._loop_memory_ops_cache
        from ..loop.triton import build_logical_memory_ops

        ops = build_logical_memory_ops()
        self._loop_memory_ops_cache = ops if ops.fused else None
        self._loop_memory_ops_resolved = True
        return self._loop_memory_ops_cache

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

    def _embed(self, idx):
        x = self.transformer.wte(idx)
        if not bool(getattr(self.config, "landmark_enabled", False)):
            return x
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
        return x

    def forward(self, idx):
        """Return final hidden states only."""
        if int(getattr(self.config, "loop_steps", 1)) > 1:
            hidden, _ = self.forward_logical_chunk(idx, state=None)
            return hidden

        x = self._embed(idx)
        landmark_active = bool(getattr(self.config, "landmark_enabled", False))
        checkpoint_mode = str(getattr(self.config, "activation_checkpoint_mode", "block")).lower()
        if checkpoint_mode not in ("block", "selective", "attention", "off", "none", "false", "0"):
            raise RuntimeError(
                "ACTIVATION_CHECKPOINT_MODE must be one of: selective, attention, block, off"
            )

        kda_seen = 0
        for block in self.transformer.h:
            kda_ordinal = None
            if block.is_kda_layer:
                kda_ordinal = kda_seen
                kda_seen += 1
            if not self.training or checkpoint_mode in ("off", "none", "false", "0"):
                x = block(x)
            elif checkpoint_mode == "block":
                if block.is_kda_layer:
                    kda_block_checkpoint = bool(getattr(self.config, "kda_block_checkpoint", False))
                    kda_stride = max(1, int(getattr(self.config, "kda_block_checkpoint_stride", 1)))
                    kda_offset = int(getattr(self.config, "kda_block_checkpoint_offset", 0)) % kda_stride
                    if kda_block_checkpoint and kda_stride > 1:
                        kda_block_checkpoint = (int(kda_ordinal) % kda_stride) == kda_offset
                    if kda_block_checkpoint:
                        checkpoint_scope = str(getattr(self.config, "kda_checkpoint_scope", "attention")).lower()
                        if checkpoint_scope == "block":
                            x = activation_checkpoint(block, x)
                        elif checkpoint_scope in ("attention", "mlp"):
                            x = block(
                                x,
                                checkpoint_attention=(checkpoint_scope == "attention"),
                                checkpoint_mlp=(checkpoint_scope == "mlp"),
                            )
                        else:
                            raise RuntimeError(
                                "KDA_CHECKPOINT_SCOPE must be one of: attention, block, mlp"
                            )
                    elif bool(getattr(self.config, "kda_strided_uncheckpointed", True)) and kda_stride > 1:
                        x = block(x)
                    else:
                        # KDA attention already uses an exact recurrence; keep only
                        # its MLP in recompute.
                        x = block(x, checkpoint_attention=False, checkpoint_mlp=True)
                else:
                    x = block(
                        x,
                        checkpoint_attention=False,
                        checkpoint_mlp=bool(getattr(self.config, "mla_block_checkpoint", True)),
                    )
            else:
                # selective/attention: checkpoint memory-heavy MLA attention and
                # every MLP; KDA attention is cheap enough to keep out of recompute.
                x = block(
                    x,
                    checkpoint_attention=not block.is_kda_layer,
                    checkpoint_mlp=block.is_kda_layer,
                )

        x = self.transformer.ln_f(x)
        if landmark_active:
            x = gather_training_real_states(x, block_size=int(self.config.landmark_block_size))
        return x

    def forward_logical_chunk(self, idx, state=None):
        """Train one fixed physical chunk inside a larger logical context.

        The model-visible history is carried by separate effective-depth KDA
        states and Landmark memory. History is detached across chunks, never
        across the two depth passes.
        """
        chunks = int(getattr(self.config, "logical_context_chunks", 1))
        loops = int(getattr(self.config, "loop_steps", 1))
        if chunks <= 1 and loops == 1:
            raise RuntimeError("forward_logical_chunk requires LOGICAL_CONTEXT_SIZE > BLOCK_SIZE")
        if loops > 1 and not getattr(self, "_loop_runtime_installed", False):
            self._install_loop_bookkeeping()
        plan = slot_plan(len(self.transformer.h), loops)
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
            if loops > 1 and (state.get("loop_runtime_schema") != LOOP_RUNTIME_SCHEMA
                              or state.get("loop_steps") != loops):
                raise RuntimeError("Logical memory belongs to a different depth-loop architecture")
            layer_memories = state.get("layers")
            chunks_seen = int(state.get("chunks_seen", 0))
            if not isinstance(layer_memories, list) or len(layer_memories) != len(plan):
                raise RuntimeError("logical-context state has incompatible layer memory")
        if chunks_seen >= chunks:
            raise RuntimeError("logical-context state exceeded configured chunk count; reset state")

        x = self._embed(idx)
        is_final_logical_chunk = (chunks_seen + 1) >= chunks
        max_history_tokens = (
            0
            if is_final_logical_chunk
            else int(getattr(self.config, "logical_history_model_positions", 0))
        )

        memory_ops = self._loop_memory_ops()

        if loops == 1:
            new_memories = []
            for layer_idx, (block, memory) in enumerate(zip(self.transformer.h, layer_memories)):
                x, new_memory = block.forward_logical_chunk(
                    x,
                    memory=memory,
                    max_history_tokens=max_history_tokens,
                    memory_ops=memory_ops,
                )
                new_memories.append(detach_state_tree(new_memory))
                layer_memories[layer_idx] = None
        else:
            x, new_memories = run_depth_loop(
                self.transformer.h,
                x,
                layer_memories,
                plan,
                max_history_tokens=max_history_tokens,
                detach_memory=detach_state_tree,
                memory_ops=memory_ops,
                nvtx=nvtx_range,
            )
            if self._loop_forward_chunks < chunks:
                check_temporal_slots(new_memories)
            self._loop_forward_chunks += 1

        x = self.transformer.ln_f(x)
        x = gather_training_real_states(x, block_size=int(self.config.landmark_block_size))
        return x, {
            "layers": new_memories,
            "chunks_seen": chunks_seen + 1,
            "loop_steps": loops,
            "loop_runtime_schema": LOOP_RUNTIME_SCHEMA,
        }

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

        Inference-only helper; training still calls :meth:`forward`. Each layer
        cache stores compressed_kv and rotated k_rope only, not expanded K/V.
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
        max_cache_len = validate_cache_capacity(max_cache_len, T, self.config.block_size, "GPT KV cache")

        was_training = self.training
        self.eval()
        with autocast_context_for_tensor(idx, inference_dtype):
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
            logits = self.lm_head(hidden[:, -1:, :]) if logits_last_only else self.lm_head(hidden)
        if was_training:
            self.train()
        return logits, kv_cache

    @torch.no_grad()
    def decode_step(self, idx, kv_cache, inference_dtype=None):
        """Decode one token using an existing per-layer KV cache."""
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
        with autocast_context_for_tensor(idx, inference_dtype):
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
        prefix marked by seq_len.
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
            "gdn2": ("recurrent_state",),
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
                live = value if (kind in ("kda", "gdn2") and key == "recurrent_state") else value[:, :layer_seq_len]
                used_numel += live.numel()
                used_bytes += live.numel() * live.element_size()
            if kind in ("kda", "gdn2"):
                conv = layer_cache.get("conv")
                conv_tensors = conv.values() if isinstance(conv, dict) else (conv,)
                for value in conv_tensors:
                    if not torch.is_tensor(value):
                        continue
                    n = value.numel()
                    b = n * value.element_size()
                    allocated_numel += n
                    allocated_bytes += b
                    used_numel += n
                    used_bytes += b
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
        """Debug helper: compare full forward logits with prefill+decode logits.

        Intentionally not called by training. Use it after changing cache code.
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
        with autocast_context_for_tensor(idx, inference_dtype):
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
