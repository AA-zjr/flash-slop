"""One Transformer block: pre-norm token mixer + pre-norm SwiGLU MLP."""

from __future__ import annotations

import torch.nn as nn

from ..gdn2 import GDN2Attention
from ..kda import KDAAttention
from ..mla import MLAAttention
from ..rmsnorm import RMSNorm
from .checkpointing import activation_checkpoint, nvtx_range
from .config import is_kimi_kda_layer


FUSED_MLP_BACKENDS = ("bf16_gemm",)


class Block(nn.Module):
    """Residual block selecting the token mixer by the Kimi Linear schedule."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_kda_layer = is_kimi_kda_layer(config, layer_idx)
        self.is_mtp_block = self.layer_idx >= int(getattr(config, "n_layer", 0))
        self.mixer_kind = "MLA"
        if self.is_kda_layer and str(getattr(config, "kda_mixer", "kda")).lower() == "gdn2":
            # GDN-2 fills the KDA schedule slots; it implements the same
            # fixed-state logical-chunk/prefill/decode protocol.
            self.mixer_kind = "GDN2"
            self.attn = GDN2Attention(config, layer_idx)
        elif self.is_kda_layer:
            self.mixer_kind = "KDA"
            self.attn = KDAAttention(config, layer_idx)
        else:
            self.attn = MLAAttention(config, layer_idx=layer_idx)
        self.attn_fuses_norm = bool(getattr(self.attn, "fuses_in_norm", False))
        self.ln_1 = nn.Identity() if self.attn_fuses_norm else RMSNorm(config.n_embd)
        self.mlp_fuses_norm = (
            bool(getattr(config, "fused_mlp_enabled", False)) and not self.is_mtp_block
        )
        if self.mlp_fuses_norm:
            backend = str(getattr(config, "fused_mlp_backend", "bf16_gemm")).lower()
            if backend not in FUSED_MLP_BACKENDS:
                raise RuntimeError(
                    f"FUSED_MLP_BACKEND must be one of: {', '.join(FUSED_MLP_BACKENDS)}; got {backend!r}"
                )
            # Imported here so the unfused reference path stays free of any
            # third-party GEMM dependency.
            from ..bf16_gemm import build_bf16_trunk_mlp

            self.ln_2 = nn.Identity()
            self.mlp = build_bf16_trunk_mlp(config=config, layer_idx=self.layer_idx)
        else:
            self.ln_2 = RMSNorm(config.n_embd)
            self.mlp = nn.Sequential(
                nn.Linear(config.n_embd, 4 * config.n_embd, bias=False),
                nn.SiLU(),
                nn.Linear(4 * config.n_embd, config.n_embd, bias=False),
            )

    def _profile_prefix(self):
        kind = self.mixer_kind
        if self.is_mtp_block:
            kind = "MTP_" + kind
        return f"L{self.layer_idx:02d}/{kind}"

    def _attn_residual(self, x):
        with nvtx_range(self._profile_prefix() + "/ATTN"):
            return x + self.attn(self.ln_1(x))

    def _mlp_residual(self, x):
        with nvtx_range(self._profile_prefix() + "/MLP"):
            if self.mlp_fuses_norm:
                # The pre-MLP RMSNorm is inside the fused module; ln_2 is Identity.
                return x + self.mlp(x)
            return x + self.mlp(self.ln_2(x))

    def forward(self, x, checkpoint_attention=False, checkpoint_mlp=False):
        if checkpoint_attention and self.training:
            x = activation_checkpoint(self._attn_residual, x)
        else:
            x = self._attn_residual(x)

        # Recompute MLPs already save only (x, rsigma) and recompute Norm+FC1 internally.
        if checkpoint_mlp and self.training and not getattr(self.mlp, "is_recompute_mlp", False):
            x = activation_checkpoint(self._mlp_residual, x)
        else:
            x = self._mlp_residual(x)
        return x

    def forward_logical_chunk(self, x, memory=None, max_history_tokens=0, memory_ops=None):
        """Run one physical chunk, carrying and re-detaching per-layer memory.

        Checkpointing this residual would only change the memory envelope, not
        the math, so the reference always runs it eagerly.

        ``memory_ops`` carries the opt-in cross-chunk memory implementation down
        to the MLA token mixer; KDA carries a fixed-shape recurrent state and
        never rebuilds a window, so it takes no such hook.
        """
        with nvtx_range(self._profile_prefix() + "/ATTN_LOGICAL"):
            if self.is_kda_layer:
                attn_out, new_memory = self.attn.forward_logical_chunk(
                    self.ln_1(x), memory=memory
                )
            else:
                attn_out, new_memory = self.attn.forward_logical_chunk(
                    self.ln_1(x),
                    memory=memory,
                    max_history_tokens=max_history_tokens,
                    memory_ops=memory_ops,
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
