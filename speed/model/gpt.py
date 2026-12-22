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

        # U-MoLT-CT1 (arXiv:2611.34923): normalized encoder output z^r shared across
        # Encoder Memory KV (next loop) and Decoder re-proj Cross-Attention (current loop).
        self.umolt_enabled = bool(getattr(config, "umolt_enabled", False))
        if self.umolt_enabled:
            enc_l = int(getattr(config, "umolt_encoder_layers", 0)) or (int(config.n_layer) // 2)
            if not (1 <= enc_l < int(config.n_layer)):
                raise RuntimeError(
                    f"umolt_encoder_layers={enc_l} must satisfy 1 <= L_E < n_layer={config.n_layer}"
                )
            self.umolt_encoder_layers = enc_l
            self.umolt_loop_output_norm: nn.Module | None = NativeRMSNorm(
                config.n_embd, fuse_rmsnorm=bool(getattr(config, "fuse_rmsnorm", True))
            )
        else:
            self.umolt_encoder_layers = 0
            self.umolt_loop_output_norm = None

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
        if self.umolt_enabled:
            num_loops = int(getattr(self.config, "umolt_num_loops", 2))
            prev_z = None
            hidden = None
            for r in range(num_loops):
                run_dec = r == num_loops - 1
                hidden_r, z_curr, _ = self.forward_umolt_loop(
                    idx,
                    loop_idx=r,
                    prev_z=prev_z,
                    loop_state=None,
                    chunks_seen=0,
                    total_chunks=1,
                    is_first_microbatch=is_first_microbatch,
                    run_decoder=run_dec,
                    is_first_decoder_pass=run_dec,
                    cache_tok_emb_for_mtp=run_dec,
                )
                prev_z = (
                    z_curr.detach()
                    if bool(getattr(self.config, "umolt_detach_loop_feedback", True))
                    else z_curr
                )
                if run_dec:
                    hidden = hidden_r
            assert hidden is not None
            return hidden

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
        if self.umolt_enabled:
            chunks = int(getattr(self.config, "logical_context_chunks", 1))
            num_loops = int(getattr(self.config, "umolt_num_loops", 2))
            if state is None:
                chunks_seen = 0
                loop_states = [None] * num_loops
            else:
                if not state.get("umolt", False) or len(state.get("loop_states", ())) != num_loops:
                    raise RuntimeError("U-MoLT logical state mismatch")
                chunks_seen = int(state.get("chunks_seen", 0))
                loop_states = list(state["loop_states"])
            if chunks_seen >= chunks:
                raise RuntimeError("U-MoLT logical state exceeded configured chunk count; reset state")
            prev_z = None
            new_loop_states: list[Any] = []
            hidden = None
            for r in range(num_loops):
                run_dec = r == num_loops - 1
                hidden_r, z_curr, next_ls = self.forward_umolt_loop(
                    idx,
                    loop_idx=r,
                    prev_z=prev_z,
                    loop_state=loop_states[r],
                    chunks_seen=chunks_seen,
                    total_chunks=chunks,
                    is_first_microbatch=is_first_microbatch,
                    run_decoder=run_dec,
                    is_first_decoder_pass=run_dec,
                    cache_tok_emb_for_mtp=run_dec,
                )
                loop_states[r] = None
                new_loop_states.append(next_ls)
                prev_z = (
                    z_curr.detach()
                    if bool(getattr(self.config, "umolt_detach_loop_feedback", True))
                    else z_curr
                )
                if run_dec:
                    hidden = hidden_r
            assert hidden is not None
            out_state = {
                "umolt": True,
                "chunks_seen": chunks_seen + 1,
                "loop_states": new_loop_states,
            }
            return hidden, out_state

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

    # =========================================================================
    # U-MoLT-CT1 Loop Forcing Training & Single-Traversal MoL/MoL-Hybrid Decode
    # =========================================================================

    def forward_umolt_loop(
        self,
        idx: torch.Tensor,
        *,
        loop_idx: int,
        prev_z: torch.Tensor | None = None,
        loop_state: list[Any] | None = None,
        chunks_seen: int = 0,
        total_chunks: int = 1,
        is_first_microbatch: bool | None = None,
        run_decoder: bool = True,
        is_first_decoder_pass: bool | None = None,
        cache_tok_emb_for_mtp: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor, list[Any]]:
        """Execute a single U-MoLT-CT1 loop pass (Encoder 0..L_E-1 + optional Decoder L_E..L-1).

        Used directly by ``train.py`` for Loop Forcing: when ``umolt_detach_loop_feedback=True``,
        the caller runs ``loss_r.backward()`` immediately after each loop before starting loop
        ``r + 1``, keeping peak activation VRAM at 1x single-loop depth (32L instead of 64L).
        """
        if not self.umolt_enabled or self.umolt_loop_output_norm is None:
            raise RuntimeError("forward_umolt_loop requires UMOLT_ENABLED=1")

        from speed.common import detach_state_tree

        set_te_fn = None
        root_first = None
        eff_root_first: bool | None = None
        if is_first_microbatch is not None:
            from speed.fp8.runtime import get_te_root_first_microbatch, set_te_first_microbatch

            set_te_fn = set_te_first_microbatch
            root_first = get_te_root_first_microbatch()
            eff_root_first = bool(is_first_microbatch)
            set_te_first_microbatch(eff_root_first and int(loop_idx) == 0, update_root=False)
        else:
            from speed.fp8.runtime import get_te_root_first_microbatch

            eff_root_first = get_te_root_first_microbatch()

        # Encoder Memory-KV projections (kv_mem_a_proj, kv_mem_b_proj) are skipped on loop_idx==0
        # (prev_z is None) and first executed on loop_idx==1; refresh their TE FP8 weight cache
        # on loop_idx==1 of the first microbatch so they never freeze at Step-0 weights.
        is_first_mem_kv = (
            (bool(eff_root_first) and int(loop_idx) == 1)
            if eff_root_first is not None
            else None
        )

        try:
            n_layer = len(self.transformer.h)
            enc_l = self.umolt_encoder_layers
            landmark_active = bool(getattr(self.config, "landmark_enabled", False))
            depth_sources = str(getattr(self.config, "umolt_depth_sources", "all")).lower()

            if loop_state is None:
                layer_memories: list[Any] = [None] * n_layer
            else:
                if len(loop_state) != n_layer:
                    raise RuntimeError(
                        f"U-MoLT loop_state expected {n_layer} entries, got {len(loop_state)}"
                    )
                layer_memories = list(loop_state)

            tok_emb = self.transformer.wte(idx)
            if (
                cache_tok_emb_for_mtp
                and self.mtp_modules
                and not (tok_emb.is_cuda and torch.cuda.is_current_stream_capturing())
            ):
                self._mtp_cached_tok_emb = (idx, tok_emb)
            else:
                self._mtp_cached_tok_emb = None

            if landmark_active:
                expected_real = int(getattr(self.config, "training_real_context_size", idx.size(1)))
                if idx.size(1) != expected_real:
                    raise RuntimeError(
                        f"U-MoLT Landmark expects {expected_real} real tokens, got {idx.size(1)}"
                    )
                x = augment_training_sequence(
                    tok_emb,
                    self.landmark_embedding,
                    block_size=int(self.config.landmark_block_size),
                )
            else:
                x = tok_emb

            is_final_chunk = (int(chunks_seen) + 1) >= max(1, int(total_chunks))
            max_history_tokens = (
                0
                if is_final_chunk
                else int(getattr(self.config, "logical_history_model_positions", 0))
            )
            output_final_state = not is_final_chunk

            new_memories: list[Any] = [None] * n_layer
            depth_kv_bank: list[tuple[torch.Tensor, torch.Tensor]] = []

            # 1. U-MoLT Encoder: layers 0 .. L_E - 1
            last_enc_mla_idx = -1
            for _j in range(enc_l - 1, -1, -1):
                if self.transformer.h[_j].mixer_kind == "MLA":
                    last_enc_mla_idx = _j
                    break
            for i in range(enc_l):
                block = self.transformer.h[i]
                mem_i = layer_memories[i]
                layer_memories[i] = None
                use_depth_pt = bool(
                    block.mixer_kind == "MLA"
                    and i < last_enc_mla_idx
                    and depth_sources == "all"
                    and self.training
                    and torch.is_grad_enabled()
                )
                x, own_or_bank, new_mem = block.forward_umolt_encoder_chunk(
                    x,
                    prev_z=prev_z,
                    prev_depth_kv=depth_kv_bank,
                    depth_sources=depth_sources,
                    memory=mem_i,
                    max_history_tokens=max_history_tokens,
                    output_final_state=output_final_state,
                    is_first_mem_kv=is_first_mem_kv,
                    return_updated_depth_bank=use_depth_pt,
                )
                if use_depth_pt:
                    depth_kv_bank = list(own_or_bank)
                elif own_or_bank is not None:
                    depth_kv_bank.append(own_or_bank)
                new_memories[i] = detach_state_tree(new_mem)

            enc_residual = x
            z_curr = self.umolt_loop_output_norm(enc_residual)

            if not run_decoder:
                return None, z_curr, new_memories

            # 2. U-MoLT-CT1 Decoder: layers L_E .. n_layer - 1
            if set_te_fn is not None and eff_root_first is not None:
                dec_first = (
                    (int(loop_idx) == 0)
                    if is_first_decoder_pass is None
                    else bool(is_first_decoder_pass)
                )
                set_te_fn(bool(eff_root_first) and dec_first, update_root=False)
            y = enc_residual
            for i in range(enc_l, n_layer):
                block = self.transformer.h[i]
                mem_i = layer_memories[i]
                layer_memories[i] = None
                y, new_mem = block.forward_umolt_decoder_chunk(
                    y,
                    z_curr,
                    memory=mem_i,
                    max_history_tokens=max_history_tokens,
                    output_final_state=output_final_state,
                )
                new_memories[i] = detach_state_tree(new_mem)

            hidden = self.transformer.ln_f(y)
            if landmark_active:
                hidden = gather_training_real_states(
                    hidden, block_size=int(self.config.landmark_block_size)
                )
            return hidden, z_curr, new_memories
        finally:
            if set_te_fn is not None:
                set_te_fn(root_first, update_root=False)

    def _require_umolt_decode(self) -> None:
        if not self.umolt_enabled or self.umolt_loop_output_norm is None:
            raise RuntimeError("U-MoLT decode methods require UMOLT_ENABLED=1")

    def _umolt_publish_memory_kv(
        self,
        z_curr: torch.Tensor,
        enc_cache_list: list[Any],
        start_pos: int,
    ) -> None:
        """Append Encoder MLA Memory KV projected from z_curr into enc_cache_list."""
        for i in range(self.umolt_encoder_layers):
            block = self.transformer.h[i]
            if block.mixer_kind != "MLA":
                continue
            k_mem, v_mem, _, _ = block.attn.project_umolt_memory_kv(z_curr, start_pos=start_pos)
            prev = enc_cache_list[i]
            if prev is None:
                enc_cache_list[i] = (k_mem, v_mem)
            else:
                enc_cache_list[i] = (
                    torch.cat((prev[0], k_mem), dim=1),
                    torch.cat((prev[1], v_mem), dim=1),
                )

    def new_umolt_fixed_loop_state(self, num_loops: int | None = None) -> dict[str, Any]:
        self._require_umolt_decode()
        loops = int(getattr(self.config, "umolt_num_loops", 2)) if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")
        enc_l = self.umolt_encoder_layers
        dec_l = len(self.transformer.h) - enc_l
        return {
            "kind": "umolt_fixed_loop",
            "position": 0,
            "num_loops": loops,
            "encoder": [[None] * enc_l for _ in range(loops)],
            "decoder": [None] * dec_l,
        }

    def new_umolt_mol_state(self) -> dict[str, Any]:
        self._require_umolt_decode()
        enc_l = self.umolt_encoder_layers
        dec_l = len(self.transformer.h) - enc_l
        return {
            "kind": "umolt_mol",
            "position": 0,
            "encoder": [None] * enc_l,
            "decoder": [None] * dec_l,
        }

    def _run_umolt_encoder_cached(
        self,
        embeddings: torch.Tensor,
        enc_cache_list: list[Any],
        *,
        start_pos: int,
        first_loop: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.umolt_loop_output_norm is not None
        depth_sources = str(getattr(self.config, "umolt_depth_sources", "all")).lower()
        x = embeddings
        depth_kv_bank: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(self.umolt_encoder_layers):
            block = self.transformer.h[i]
            x, own_kv, new_cache = block.forward_umolt_encoder_cached(
                x,
                cache=enc_cache_list[i],
                prev_depth_kv=depth_kv_bank,
                depth_sources=depth_sources,
                start_pos=start_pos,
                first_loop=first_loop,
            )
            enc_cache_list[i] = new_cache
            if own_kv is not None:
                depth_kv_bank.append(own_kv)
        return x, self.umolt_loop_output_norm(x)

    def _run_umolt_decoder_cached(
        self,
        enc_residual: torch.Tensor,
        z_curr: torch.Tensor,
        dec_cache_list: list[Any],
        *,
        start_pos: int,
    ) -> torch.Tensor:
        y = enc_residual
        enc_l = self.umolt_encoder_layers
        for offset, block in enumerate(self.transformer.h[enc_l:]):
            y, new_cache = block.forward_umolt_decoder_cached(
                y,
                z_curr,
                cache=dec_cache_list[offset],
                start_pos=start_pos,
            )
            dec_cache_list[offset] = new_cache
        return y

    @torch.no_grad()
    def umolt_fixed_loop_step(
        self,
        idx: torch.Tensor,
        state: dict[str, Any] | None = None,
        *,
        last_token_only: bool = False,
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Fixed-loop N-pass cached prefill/continuation matching training forward."""
        self._require_umolt_decode()
        if state is None:
            state = self.new_umolt_fixed_loop_state(num_loops=num_loops)
        start_pos = int(state["position"])
        embeddings = self.transformer.wte(idx)
        z_curr: torch.Tensor | None = None
        enc_res: torch.Tensor | None = None
        for r, enc_cache in enumerate(state["encoder"]):
            if r > 0:
                assert z_curr is not None
                self._umolt_publish_memory_kv(z_curr, enc_cache, start_pos=start_pos)
            enc_res, z_curr = self._run_umolt_encoder_cached(
                embeddings,
                enc_cache,
                start_pos=start_pos,
                first_loop=(r == 0),
            )
        assert enc_res is not None and z_curr is not None
        y = self._run_umolt_decoder_cached(enc_res, z_curr, state["decoder"], start_pos=start_pos)
        hidden = self.transformer.ln_f(y[:, -1:] if last_token_only else y)
        state["position"] = start_pos + int(idx.size(1))
        return self.lm_head(hidden), state

    @torch.no_grad()
    def umolt_mol_step(
        self,
        token: torch.Tensor,
        state: dict[str, Any] | None = None,
        *,
        emit_logits: bool = True,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        """Single-traversal 1x MoL decode step (1x Encoder + publish Memory KV + 1x Decoder)."""
        self._require_umolt_decode()
        if state is None:
            state = self.new_umolt_mol_state()
        if token.ndim == 1:
            token = token[:, None]
        if token.ndim != 2 or token.size(1) != 1:
            raise ValueError(f"umolt_mol_step expects [B, 1] token, got {tuple(token.shape)}")
        start_pos = int(state["position"])
        emb = self.transformer.wte(token)
        # Encoder reads existing strict-prefix Memory KV (0..t-1) + own/depth Local KV at t.
        enc_res, z_curr = self._run_umolt_encoder_cached(
            emb,
            state["encoder"],
            start_pos=start_pos,
            first_loop=False,
        )
        # Publish Memory KV from z_t ONLY AFTER Encoder finishes so token t+1 sees z_t.
        self._umolt_publish_memory_kv(z_curr, state["encoder"], start_pos=start_pos)
        y = self._run_umolt_decoder_cached(enc_res, z_curr, state["decoder"], start_pos=start_pos)
        state["position"] = start_pos + 1
        if not emit_logits:
            return None, state
        return self.lm_head(self.transformer.ln_f(y)), state

    @torch.no_grad()
    def forward_umolt_mol(
        self,
        idx: torch.Tensor,
        state: dict[str, Any] | None = None,
        *,
        last_token_only: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run pure single-traversal MoL decoding token-by-token over idx."""
        self._require_umolt_decode()
        logits_list: list[torch.Tensor] = []
        T = int(idx.size(1))
        for i in range(T):
            tok = idx[:, i : i + 1]
            emit = (not last_token_only) or (i == T - 1)
            out, state = self.umolt_mol_step(tok, state=state, emit_logits=emit)
            if out is not None:
                logits_list.append(out)
        return torch.cat(logits_list, dim=1), state

    @torch.no_grad()
    def prefill_umolt_mol_hybrid(
        self,
        idx: torch.Tensor,
        *,
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """MoL-Hybrid-N prefill: N parallel loops over prompt, then 1x single-traversal MoL decode."""
        self._require_umolt_decode()
        fl_state = self.new_umolt_fixed_loop_state(num_loops=num_loops)
        embeddings = self.transformer.wte(idx)
        z_curr: torch.Tensor | None = None
        enc_res: torch.Tensor | None = None
        for r, enc_cache in enumerate(fl_state["encoder"]):
            if r > 0:
                assert z_curr is not None
                self._umolt_publish_memory_kv(z_curr, enc_cache, start_pos=0)
            enc_res, z_curr = self._run_umolt_encoder_cached(
                embeddings,
                enc_cache,
                start_pos=0,
                first_loop=(r == 0),
            )
        assert enc_res is not None and z_curr is not None
        y = self._run_umolt_decoder_cached(enc_res, z_curr, fl_state["decoder"], start_pos=0)
        last_logits = self.lm_head(self.transformer.ln_f(y[:, -1:]))

        # Build single persistent 1x MoL state: keep final-loop GDN-2 states and replace
        # Encoder MLA caches with Memory KV projected from final z^N.
        mol_state = self.new_umolt_mol_state()
        mol_state["position"] = int(idx.size(1))
        mol_state["decoder"] = fl_state["decoder"]
        final_enc = fl_state["encoder"][-1]
        for i in range(self.umolt_encoder_layers):
            block = self.transformer.h[i]
            if block.mixer_kind == "MLA":
                k_mem, v_mem, _, _ = block.attn.project_umolt_memory_kv(z_curr, start_pos=0)
                mol_state["encoder"][i] = (k_mem, v_mem)
            else:
                mol_state["encoder"][i] = final_enc[i]
        return last_logits, mol_state

    @torch.no_grad()
    def generate_umolt(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        schedule: str = "mol_hybrid",
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """Generate with Fixed-Loop, pure MoL (1x), or MoL-Hybrid (N-loop prefill + 1x decode)."""
        self._require_umolt_decode()
        if schedule not in ("fixed_loop", "mol", "mol_hybrid"):
            raise ValueError(f"schedule must be fixed_loop|mol|mol_hybrid, got {schedule!r}")
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            return idx
        was_training = self.training
        self.eval()
        try:
            if schedule == "fixed_loop":
                logits, state = self.umolt_fixed_loop_step(
                    idx, last_token_only=True, num_loops=num_loops
                )
            elif schedule == "mol":
                logits, state = self.forward_umolt_mol(idx, last_token_only=True)
            else:
                logits, state = self.prefill_umolt_mol_hybrid(idx, num_loops=num_loops)

            out_tokens = [idx]
            for step_i in range(max_new_tokens):
                scores = logits[:, -1, :]
                if temperature is None or float(temperature) <= 0.0:
                    next_tok = torch.argmax(scores, dim=-1, keepdim=True)
                else:
                    scores = scores / float(temperature)
                    if top_k is not None and int(top_k) > 0:
                        k = min(int(top_k), scores.size(-1))
                        cutoff = torch.topk(scores, k).values[:, -1:]
                        scores = scores.masked_fill(scores < cutoff, -float("inf"))
                    next_tok = torch.multinomial(F.softmax(scores.float(), dim=-1), num_samples=1)
                out_tokens.append(next_tok)
                if eos_token_id is not None and bool((next_tok == int(eos_token_id)).all().item()):
                    break
                if step_i + 1 < max_new_tokens:
                    if schedule == "fixed_loop":
                        logits, state = self.umolt_fixed_loop_step(
                            next_tok, state=state, last_token_only=True
                        )
                    else:
                        logits, state = self.umolt_mol_step(next_tok, state=state)
            return torch.cat(out_tokens, dim=1)
        finally:
            self.train(was_training)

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
