from __future__ import annotations

import torch
import torch.nn.functional as F

from . import te_backend
from .te_backend import USE_TE, te

if USE_TE:

    class TEManagedLinear(te.Linear):
        def forward(self, inp):
            first = te_backend.TE_FIRST_MICROBATCH if self.training else None
            return super().forward(inp, is_first_microbatch=first)


    if hasattr(te, "LayerNormLinear"):

        class FusedRMSNormLinear(te.LayerNormLinear):
            is_fused_norm_linear = True

            def __init__(self, in_features: int, out_features: int, eps: float = 1e-5, bias: bool = False):
                super().__init__(
                    int(in_features),
                    int(out_features),
                    eps=float(eps),
                    bias=bool(bias),
                    normalization="RMSNorm",
                    return_bias=False,
                    return_layernorm_output=False,
                    device="cpu",
                    params_dtype=torch.float32,
                )
                self.eps = float(eps)

            def _norm_weight_parameter(self) -> torch.nn.Parameter:
                for name in ("layer_norm_weight", "layernorm_weight", "norm_weight"):
                    p = getattr(self, name, None)
                    if isinstance(p, torch.nn.Parameter):
                        return p
                names = [name for name, _ in self.named_parameters(recurse=False)]
                raise RuntimeError(
                    f"Transformer Engine LayerNormLinear norm parameter not found; direct parameters={names}"
                )

            def forward(self, inp):
                if not inp.is_cuda:
                    try:
                        from ...rmsnorm.native import rmsnorm
                    except ImportError:
                        from rmsnorm.native import rmsnorm

                    normed = rmsnorm(inp, weight=self._norm_weight_parameter(), eps=self.eps)
                    w = self.weight if self.weight.dtype == normed.dtype else self.weight.to(normed.dtype)
                    raw_bias = getattr(self, "bias", None)
                    b = (
                        raw_bias
                        if isinstance(raw_bias, torch.Tensor) and raw_bias.numel() > 0
                        else None
                    )
                    if b is not None and b.dtype != normed.dtype:
                        b = b.to(normed.dtype)
                    return F.linear(normed, w, b)
                first = te_backend.TE_FIRST_MICROBATCH if self.training else None
                out = super().forward(inp, is_first_microbatch=first)
                return out[0] if isinstance(out, (tuple, list)) else out

            @torch.no_grad()
            def reset_fused_parameters(self, std: float) -> None:
                self._norm_weight_parameter().fill_(1.0)
                torch.nn.init.normal_(self.weight, mean=0.0, std=float(std))
                b = getattr(self, "bias", None)
                if isinstance(b, torch.Tensor) and b.numel() > 0:
                    b.zero_()

    else:
        FusedRMSNormLinear = None


else:
    TEManagedLinear = None
    FusedRMSNormLinear = None
