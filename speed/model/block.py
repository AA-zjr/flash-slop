"""Pure-native Transformer block supporting KDA, GDN-2, and Native MLA mixers."""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from speed.common import is_kimi_kda_layer, nvtx_range
from speed.gdn2.native import GDN2Attention
from .checkpoint import activation_checkpoint
from speed.mla.native import NativeMLASelfAttention
from speed.model.residual_passthrough import (
    residual_passthrough_enabled,
    residual_passthrough_scope,
    resolve_residual,
)
from speed.rmsnorm.native import NativeRMSNorm


_EXCLUDE_O_MIN_VRAM_BYTES: int = 20 << 30
_FP8_MLP_CKPT_COMPRESSED_VRAM_BYTES: int = 24 << 30
_FP8_MLP_CKPT_UNCOMPRESSED_VRAM_BYTES: int = 40 << 30


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_kda_layer = is_kimi_kda_layer(config, layer_idx)
        self.is_mtp_block = self.layer_idx >= int(getattr(config, "n_layer", 0))
        self._uses_sm120_fp4 = bool(getattr(config, "sm120_fp4_enabled", True)) and not bool(
            getattr(config, "fp8_enabled", False)
        )
        self._fp8_mlp_checkpoint_policy = str(getattr(config, "fp8_mlp_checkpoint", "auto")).lower()
        _fp8_mlp_outer_blocks = getattr(config, "fp8_mlp_outer_ckpt_blocks", None)
        self._fp8_mlp_outer_ckpt: bool | None = (
            None
            if (_fp8_mlp_outer_blocks is None or self.is_mtp_block)
            else (self.layer_idx in set(int(i) for i in _fp8_mlp_outer_blocks))
        )
        _ao_mlp_blocks = getattr(config, "act_offload_mlp_blocks", None)
        _ao_mlp_set = frozenset(int(i) for i in _ao_mlp_blocks) if _ao_mlp_blocks else frozenset()
        self._act_offload_mlp: bool = bool((not self.is_mtp_block) and (self.layer_idx in _ao_mlp_set))
        _ao_horizon = max(1, int(getattr(config, "act_offload_prefetch_horizon", 2)))
        _n_trunk = int(getattr(config, "n_layer", 0))
        _ao_trigger_idx = (
            min(_n_trunk - 1, max(_ao_mlp_set) + _ao_horizon)
            if (_ao_mlp_set and _n_trunk > 0)
            else -1
        )
        self._act_offload_tail_trigger: bool = bool(
            (not self.is_mtp_block) and (_ao_trigger_idx >= 0) and (self.layer_idx == _ao_trigger_idx)
        )
        self._fp8_enabled = bool(getattr(config, "fp8_enabled", False))
        self._loop_steps = int(getattr(config, "loop_steps", 1))
        self._activation_checkpoint_mode = str(
            getattr(config, "activation_checkpoint_mode", "block")
        ).lower()
        self._kda_block_checkpoint = bool(getattr(config, "kda_block_checkpoint", True))
        self._kda_block_checkpoint_stride = max(
            1, int(getattr(config, "kda_block_checkpoint_stride", 1))
        )
        self._kda_block_checkpoint_offset = (
            int(getattr(config, "kda_block_checkpoint_offset", 0))
            % self._kda_block_checkpoint_stride
        )
        self._kda_ordinal = (
            sum(1 for i in range(self.layer_idx) if is_kimi_kda_layer(config, i))
            if self.is_kda_layer and not self.is_mtp_block
            else -1
        )
        self._gdn2_ckpt_exclude_o_policy = str(
            getattr(config, "gdn2_checkpoint_exclude_o_proj", "auto")
        ).lower()
        _outer_ords = getattr(config, "gdn2_outer_ckpt_ordinals", None)
        self._gdn2_outer_ckpt_ordinals = (
            frozenset(int(i) for i in _outer_ords) if _outer_ords is not None else None
        )
        self._gdn2_outer_save_o_policy = str(
            getattr(config, "gdn2_outer_save_o_for_replay", "auto") or "auto"
        ).strip().lower()
        _save_o_ords = getattr(config, "gdn2_outer_save_o_ordinals", None)
        self._gdn2_outer_save_o_ordinals = (
            frozenset(int(i) for i in _save_o_ords) if _save_o_ords is not None else None
        )
        _mlp_fc1_blocks = getattr(config, "mlp_recompute_fc1_blocks", None)
        if _mlp_fc1_blocks is not None:
            self._mlp_recompute_fc1 = self.layer_idx in set(int(i) for i in _mlp_fc1_blocks)
        else:
            self._mlp_recompute_fc1 = str(
                getattr(config, "mlp_recompute_fc1", "auto")
            ).strip().lower() in ("1", "true")

        self.mixer_kind = "MLA"
        if self.is_kda_layer and str(getattr(config, "kda_mixer", "kda")).lower() == "gdn2":
            self.mixer_kind = "GDN2"
            self.attn = GDN2Attention(config, layer_idx)
        elif self.is_kda_layer:
            raise RuntimeError(
                "Legacy KDA mixer is removed from main (preserved on git branch 'archive' under archive/kda/speed_kda/; set KDA_MIXER=gdn2."
            )
        else:
            self.attn = NativeMLASelfAttention(config, layer_idx=layer_idx)

        fuse_rmsnorm = bool(getattr(config, "fuse_rmsnorm", True))
        self.attn_fuses_norm = False
        self.ln_1 = NativeRMSNorm(config.n_embd, fuse_rmsnorm=fuse_rmsnorm)
        self.mlp_fuses_norm = False
        self.ln_2 = NativeRMSNorm(config.n_embd, fuse_rmsnorm=fuse_rmsnorm)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=False),
            nn.SiLU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=False),
        )

    def is_linear_attn_checkpointed(self) -> bool:
        """Pure topology check (independent of .training) for linear-attn block checkpointing."""
        if not (self.is_kda_layer and not self.is_mtp_block):
            return False
        if self._activation_checkpoint_mode in ("off", "none", "false", "0"):
            return False
        if not self._kda_block_checkpoint:
            return False
        if self._gdn2_outer_ckpt_ordinals is not None and self._kda_block_checkpoint_stride <= 1:
            return self._kda_ordinal in self._gdn2_outer_ckpt_ordinals
        if self._kda_block_checkpoint_stride > 1 and self._kda_ordinal >= 0:
            return (self._kda_ordinal % self._kda_block_checkpoint_stride) == self._kda_block_checkpoint_offset
        return True

    def _should_checkpoint_linear_attn(self) -> bool:
        return bool(self.training and self.is_linear_attn_checkpointed())

    def _should_exclude_gdn2_o_proj_from_ckpt(self, x: torch.Tensor) -> bool:
        p = self._gdn2_ckpt_exclude_o_policy
        if p in ("1", "true", "yes"):
            return True
        if p in ("0", "false", "no"):
            return False
        if p != "auto":
            raise RuntimeError(f"GDN2_CHECKPOINT_EXCLUDE_O_PROJ must be auto|0|1, got {p!r}")
        if x.is_cuda and torch.cuda.is_available():
            total_mem = torch.cuda.get_device_properties(x.device).total_memory
            if total_mem >= _EXCLUDE_O_MIN_VRAM_BYTES and self._loop_steps <= 1:
                return True
        return bool(self._fp8_enabled and self._loop_steps <= 1)

    def _should_save_o_for_gdn2_replay(self, x: torch.Tensor) -> bool:
        p = self._gdn2_outer_save_o_policy
        if p in ("0", "false", "no"):
            return False
        if p in ("1", "true", "yes"):
            return bool(x.is_cuda)
        if p != "auto":
            raise RuntimeError(
                f"GDN2_OUTER_SAVE_O_FOR_REPLAY must be auto|0|1, got {p!r}"
            )
        return bool(
            x.is_cuda
            and self._gdn2_outer_save_o_ordinals is not None
            and self._kda_ordinal in self._gdn2_outer_save_o_ordinals
        )

    def _profile_prefix(self):
        kind = self.mixer_kind
        if self.is_mtp_block:
            kind = "MTP_" + kind
        return f"L{self.layer_idx:02d}/{kind}"

    def _attn_residual(self, x):
        with nvtx_range(self._profile_prefix() + "/ATTN"):
            inp = x if self.attn_fuses_norm else self.ln_1(x)
            return x + self.attn(inp)

    def _run_mlp(self, h):
        from speed.mlp import can_fuse_silu_mlp, fused_silu_mlp

        if not self.mlp_fuses_norm and can_fuse_silu_mlp(self.mlp):
            return fused_silu_mlp(
                h,
                self.mlp[0].weight,
                self.mlp[2].weight,
                recompute_fc1=bool(self.training and self._mlp_recompute_fc1),
            )
        return self.mlp(h)

    def _mlp_residual_body(self, x, attn_delta=None):
        if self.mlp_fuses_norm:
            if (
                hasattr(self.mlp, "can_fuse_residual_add")
                and self.mlp.can_fuse_residual_add(x, attn_delta)
            ):
                return self.mlp.forward_residual(x, attn_delta)
            if attn_delta is not None:
                x = x + attn_delta
            return x + self.mlp(x)
        if attn_delta is not None:
            if (
                hasattr(self.ln_2, "forward_add")
                and self.ln_2.can_fuse_residual_add(x, attn_delta)
            ):
                x_sum, h = self.ln_2.forward_add(x, attn_delta)
                return x_sum + self._run_mlp(h)
            x = x + attn_delta
        return x + self._run_mlp(self.ln_2(x))

    def _mlp_residual(self, x, attn_delta=None):
        with nvtx_range(self._profile_prefix() + "/MLP"):
            if (
                self.training
                and self._act_offload_mlp
                and self.mlp_fuses_norm
                and x.is_cuda
                and torch.is_grad_enabled()
            ):
                from speed.runtime.act_offload import get_activation_offloader

                with get_activation_offloader(x.device).offload_scope(
                    enabled=True, strict_allowlist=True
                ):
                    return self._mlp_residual_body(x, attn_delta)
            out = self._mlp_residual_body(x, attn_delta)
            if (
                self.training
                and self._act_offload_tail_trigger
                and x.is_cuda
                and torch.is_grad_enabled()
            ):
                from speed.runtime.act_offload import get_activation_offloader

                get_activation_offloader(x.device).register_tail_prefetch_hook(out)
            return out

    def _should_use_residual_passthrough(self, x: torch.Tensor) -> bool:
        if not (
            self.attn_fuses_norm
            and torch.is_grad_enabled()
            and x.requires_grad
            and x.is_cuda
            and residual_passthrough_enabled()
        ):
            return False
        if self.mixer_kind == "GDN2":
            return bool(self._fp8_enabled and getattr(self.attn, "fused", False))
        return self.mixer_kind == "MLA"

    def _should_checkpoint_fp8_mlp(self, x):
        if self._act_offload_mlp:
            return False
        if not (self._fp8_enabled and self.training and not self.is_mtp_block):
            return False
        policy = self._fp8_mlp_checkpoint_policy
        if policy == "1":
            return True
        if policy == "auto" and x.is_cuda:
            if self._fp8_mlp_outer_ckpt is not None:
                return bool(self._fp8_mlp_outer_ckpt)
            if self.mlp_fuses_norm and (os.environ.get("FP8_MLP_COMPRESS_ACT", "1") == "1"):
                return torch.cuda.get_device_properties(x.device).total_memory < _FP8_MLP_CKPT_COMPRESSED_VRAM_BYTES
            return torch.cuda.get_device_properties(x.device).total_memory < _FP8_MLP_CKPT_UNCOMPRESSED_VRAM_BYTES
        return False

    def forward(self, x, checkpoint_attention=False, checkpoint_mlp=False):
        if checkpoint_attention and self.training:
            x = activation_checkpoint(self._attn_residual, x)
            attn_out = None
        else:
            with nvtx_range(self._profile_prefix() + "/ATTN"):
                use_res_pt = self._should_use_residual_passthrough(x)
                with residual_passthrough_scope(x, enabled=use_res_pt) as res_req:
                    inp = x if self.attn_fuses_norm else self.ln_1(x)
                    attn_out = self.attn(inp)
                x = resolve_residual(res_req, x, where=f"{self._profile_prefix()}/forward")

        if checkpoint_mlp and self.training:
            raise RuntimeError("Whole-MLA-MLP outer checkpointing is disabled in production")
        elif self._should_checkpoint_fp8_mlp(x):
            if attn_out is not None:
                x = x + attn_out
            x = activation_checkpoint(self._mlp_residual, x)
        else:
            x = self._mlp_residual(x, attn_out)
        return x

    def forward_logical_chunk(
        self,
        x,
        memory=None,
        max_history_tokens=0,
        *,
        output_final_state: bool = True,
    ):
        x_for_mlp = x
        with nvtx_range(self._profile_prefix() + "/ATTN_LOGICAL"):
            ckpt_linear = self._should_checkpoint_linear_attn()
            if self.mixer_kind == "GDN2" and ckpt_linear:
                use_conv = bool(getattr(self.attn, "use_short_conv", True))
                exclude_o = self._should_exclude_gdn2_o_proj_from_ckpt(x)
                save_o = exclude_o and self._should_save_o_for_gdn2_replay(x)
                need_state = bool(output_final_state)
                use_res_pt = self._should_use_residual_passthrough(x)

                def _logical_gdn2_checkpoint(inp):
                    run_pt_scope = bool(use_res_pt and torch.is_grad_enabled())
                    with residual_passthrough_scope(inp, enabled=run_pt_scope) as res_req:
                        inp_norm = inp if self.attn_fuses_norm else self.ln_1(inp)
                        if exclude_o:
                            out_t, checkpoint_memory = self.attn.forward_pre_o_logical_chunk(
                                inp_norm,
                                memory=memory,
                                outer_ckpt_exclude_o=True,
                                save_o_for_replay=save_o,
                                output_final_state=need_state,
                                packed_conv_cache=True,
                                fuse_o_proj_fp8=True,
                            )
                        else:
                            out_t, checkpoint_memory = self.attn.forward_logical_chunk(
                                inp_norm,
                                memory=memory,
                                output_final_state=need_state,
                                packed_conv_cache=True,
                            )
                    if run_pt_scope:
                        x_res = resolve_residual(
                            res_req, inp, where=f"{self._profile_prefix()}/gdn2_ckpt"
                        )
                    elif use_res_pt:
                        x_res = inp.view_as(inp)
                    else:
                        x_res = None
                    if not need_state:
                        return (out_t, x_res) if use_res_pt else out_t
                    rec_state = checkpoint_memory["recurrent_state"]
                    if not use_conv:
                        return (out_t, x_res, rec_state) if use_res_pt else (out_t, rec_state)
                    conv = checkpoint_memory.get("conv") or {}
                    conv_qkv = conv.get("qkv")
                    if conv_qkv is None:
                        raise RuntimeError("logical GDN-2 checkpoint did not return packed qkv conv state")
                    return (
                        (out_t, x_res, rec_state, conv_qkv)
                        if use_res_pt
                        else (out_t, rec_state, conv_qkv)
                    )

                if not need_state:
                    if use_res_pt:
                        out_t, x_for_mlp = activation_checkpoint(_logical_gdn2_checkpoint, x)
                    else:
                        out_t = activation_checkpoint(_logical_gdn2_checkpoint, x)
                    new_memory = {"conv": None, "recurrent_state": None}
                elif use_conv:
                    if use_res_pt:
                        out_t, x_for_mlp, recurrent_state, conv_qkv = activation_checkpoint(
                            _logical_gdn2_checkpoint, x
                        )
                    else:
                        out_t, recurrent_state, conv_qkv = activation_checkpoint(
                            _logical_gdn2_checkpoint, x
                        )
                    new_memory = {
                        "conv": {"qkv": conv_qkv.detach()},
                        "recurrent_state": recurrent_state.detach(),
                    }
                else:
                    if use_res_pt:
                        out_t, x_for_mlp, recurrent_state = activation_checkpoint(
                            _logical_gdn2_checkpoint, x
                        )
                    else:
                        out_t, recurrent_state = activation_checkpoint(_logical_gdn2_checkpoint, x)
                    new_memory = {
                        "conv": None,
                        "recurrent_state": recurrent_state.detach(),
                    }
                try:
                    attn_out = self.attn.o_proj(out_t) if exclude_o else out_t
                finally:
                    if getattr(self.attn.o_proj, "_pending_fused_fp8_inp", None) is not None:
                        self.attn.o_proj._pending_fused_fp8_inp = None
            elif self.mixer_kind == "GDN2":
                use_res_pt = self._should_use_residual_passthrough(x)
                with residual_passthrough_scope(x, enabled=use_res_pt) as res_req:
                    attn_out, new_memory = self.attn.forward_logical_chunk(
                        x if self.attn_fuses_norm else self.ln_1(x),
                        memory=memory,
                        output_final_state=output_final_state,
                        packed_conv_cache=True,
                    )
                x_for_mlp = resolve_residual(res_req, x, where=f"{self._profile_prefix()}/gdn2")
            elif self.is_kda_layer:
                attn_out, new_memory = self.attn.forward_logical_chunk(
                    x if self.attn_fuses_norm else self.ln_1(x), memory=memory
                )
            else:
                use_res_pt = self._should_use_residual_passthrough(x)
                with residual_passthrough_scope(x, enabled=use_res_pt) as res_req:
                    attn_out, new_memory = self.attn.forward_logical_chunk(
                        x if self.attn_fuses_norm else self.ln_1(x),
                        memory=memory,
                        max_history_tokens=max_history_tokens,
                    )
                x_for_mlp = resolve_residual(res_req, x, where=f"{self._profile_prefix()}/mla")
        if self._should_checkpoint_fp8_mlp(x_for_mlp):
            x = x_for_mlp + attn_out
            x = activation_checkpoint(self._mlp_residual, x)
        else:
            x = self._mlp_residual(x_for_mlp, attn_out)
        return x, new_memory

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        attn_out, cache = self.attn.forward_prefill(
            self.ln_1(x),
            max_cache_len=max_cache_len,
            cache_dtype=cache_dtype,
        )
        x = self._mlp_residual(x, attn_out)
        return x, cache

    def decode_step(self, x, cache=None):
        attn_out, cache = self.attn.decode_step(self.ln_1(x), cache=cache)
        x = self._mlp_residual(x, attn_out)
        return x, cache

    # =========================================================================
    # U-MoLT-CT1 Encoder & Decoder Execution (Training + Cached Inference)
    # =========================================================================

    def forward_umolt_encoder_chunk(
        self,
        x,
        *,
        prev_z=None,
        prev_depth_kv=(),
        depth_sources: str = "all",
        memory=None,
        max_history_tokens: int = 0,
        output_final_state: bool = True,
        is_first_mem_kv: bool | None = None,
        return_updated_depth_bank: bool = False,
    ):
        if self.mixer_kind == "GDN2":
            x_out, new_memory = self.forward_logical_chunk(
                x,
                memory=memory,
                max_history_tokens=0,
                output_final_state=output_final_state,
            )
            return x_out, None, new_memory
        with nvtx_range(self._profile_prefix() + "/UMOLT_ENC_MLA"):
            use_res_pt = self._should_use_residual_passthrough(x)
            with residual_passthrough_scope(x, enabled=use_res_pt) as res_req:
                inp = x if self.attn_fuses_norm else self.ln_1(x)
                attn_out, own_kv, new_memory = self.attn.forward_umolt_encoder(
                    inp,
                    prev_z=prev_z,
                    prev_depth_kv=prev_depth_kv,
                    depth_sources=depth_sources,
                    memory=memory,
                    max_history_tokens=max_history_tokens,
                    is_first_mem_kv=is_first_mem_kv,
                    return_updated_depth_bank=return_updated_depth_bank,
                )
            x_for_mlp = resolve_residual(res_req, x, where=f"{self._profile_prefix()}/umolt_enc_mla")
        if self._should_checkpoint_fp8_mlp(x_for_mlp):
            x_sum = x_for_mlp + attn_out
            x_out = activation_checkpoint(self._mlp_residual, x_sum)
        else:
            x_out = self._mlp_residual(x_for_mlp, attn_out)
        return x_out, own_kv, new_memory

    def forward_umolt_decoder_chunk(
        self,
        y,
        z_curr,
        *,
        memory=None,
        max_history_tokens: int = 0,
        output_final_state: bool = True,
    ):
        if self.mixer_kind == "GDN2":
            # U-MoLT-CT1: Decoder GDN-2 keeps its own residual stream (Table 8 winner).
            return self.forward_logical_chunk(
                y,
                memory=memory,
                max_history_tokens=0,
                output_final_state=output_final_state,
            )
        with nvtx_range(self._profile_prefix() + "/UMOLT_DEC_MLA"):
            use_res_pt = self._should_use_residual_passthrough(y)
            with residual_passthrough_scope(y, enabled=use_res_pt) as res_req:
                inp = y if self.attn_fuses_norm else self.ln_1(y)
                attn_out, new_memory = self.attn.forward_umolt_decoder(
                    inp,
                    z_curr,
                    memory=memory,
                    max_history_tokens=max_history_tokens,
                )
            y_for_mlp = resolve_residual(res_req, y, where=f"{self._profile_prefix()}/umolt_dec_mla")
        if self._should_checkpoint_fp8_mlp(y_for_mlp):
            y_sum = y_for_mlp + attn_out
            y_out = activation_checkpoint(self._mlp_residual, y_sum)
        else:
            y_out = self._mlp_residual(y_for_mlp, attn_out)
        return y_out, new_memory

    def forward_umolt_encoder_cached(
        self,
        x,
        *,
        cache=None,
        prev_depth_kv=(),
        depth_sources: str = "all",
        start_pos: int = 0,
        first_loop: bool = False,
    ):
        if self.mixer_kind == "GDN2":
            inp = x if self.attn_fuses_norm else self.ln_1(x)
            attn_out, new_cache = self.attn.forward_logical_chunk(
                inp, memory=cache, output_final_state=True, packed_conv_cache=False
            )
            return self._mlp_residual(x, attn_out), None, new_cache
        inp = x if self.attn_fuses_norm else self.ln_1(x)
        attn_out, own_kv, new_cache = self.attn.forward_umolt_encoder_cached(
            inp,
            seq_cache=cache,
            prev_depth_kv=prev_depth_kv,
            depth_sources=depth_sources,
            start_pos=start_pos,
            first_loop=first_loop,
        )
        return self._mlp_residual(x, attn_out), own_kv, new_cache

    def forward_umolt_decoder_cached(
        self,
        y,
        z_curr,
        *,
        cache=None,
        start_pos: int = 0,
    ):
        if self.mixer_kind == "GDN2":
            inp = y if self.attn_fuses_norm else self.ln_1(y)
            attn_out, new_cache = self.attn.forward_logical_chunk(
                inp, memory=cache, output_final_state=True, packed_conv_cache=False
            )
            return self._mlp_residual(y, attn_out), new_cache
        inp = y if self.attn_fuses_norm else self.ln_1(y)
        attn_out, new_cache = self.attn.forward_umolt_decoder_cached(
            inp,
            z_curr,
            dec_cache=cache,
            start_pos=start_pos,
            last_token_only=False,
            project_only=False,
        )
        assert attn_out is not None
        return self._mlp_residual(y, attn_out), new_cache
