"""TE fused RMSNorm -> FC1 -> SiLU -> FC2 trunk MLP.

The BF16 GEMM the production trunk actually runs today.  Fusing the pre-MLP
RMSNorm into the MLP deletes one elementwise pass over the largest activation
in the block, which is why ``Block.ln_2`` becomes ``nn.Identity`` when this
module is installed.

Parameter names (``layer_norm_weight`` / ``fc1_weight`` / ``fc2_weight``) match
``train.bf16_gemm.native.TorchRMSNormSiLUMLP``, so the two share a state dict;
``copy_from_reference`` migrates weights from a plain
``RMSNorm + Sequential(Linear, SiLU, Linear)`` triplet.

``None`` when Transformer Engine is unavailable — callers must check.
"""

from __future__ import annotations

import torch

from . import te_backend
from .te_backend import USE_TE, te

if USE_TE:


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
            first_microbatch = te_backend.TE_FIRST_MICROBATCH if self.training else None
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
    FusedRMSNormSiLUMLP = None
