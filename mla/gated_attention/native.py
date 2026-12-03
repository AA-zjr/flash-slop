"""Original (reference) SDPA-output context gate — Gated Attention (Qiu et al., 2025).

Pure PyTorch, no third-party operator dependency. This is the numerical gold
standard for ``train.mla.gated_attention.triton.gate_linear``.

A query-dependent, head-specific, multiplicative sigmoid gate applied
immediately after the SDPA value aggregation and before ``Wo``::

    y_gated = y * activation(X @ W_theta)

The gate input is the attention module's pre-normalized hidden state ``X``
(``Block`` passes ``ln_1(x)`` into attention), which is why this is a *context*
gate rather than a value gate. ``W_theta`` is not a separate projection: its
output rows are appended to the query-side projection, which is exactly
equivalent because the added rows are independent parameters.

``position`` is fixed to ``"sdpa"`` — the paper's G1 placement. Any other value
is rejected at construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

GRANULARITY_ALIASES = {
    "element": "elementwise",
    "element-wise": "elementwise",
    "element_wise": "elementwise",
    "head": "headwise",
    "head-wise": "headwise",
    "head_wise": "headwise",
}

ACTIVATION_ALIASES = {
    "ns-sigmoid": "ns_sigmoid",
    "nonsparse_sigmoid": "ns_sigmoid",
    "non_sparse_sigmoid": "ns_sigmoid",
}


@dataclass(frozen=True)
class GateSpec:
    """Fully validated SDPA-output gate configuration.

    Not an ``nn.Module``: the gate owns no parameters of its own, since
    ``W_theta`` lives inside the MLA query-side projection.
    """

    n_head: int
    v_head_dim: int
    granularity: str = "elementwise"
    head_specific: bool = True
    activation: str = "sigmoid"
    position: str = "sdpa"

    @classmethod
    def from_config(cls, config, n_head: int, v_head_dim: int) -> "GateSpec | None":
        """Build the spec from a model config, or None when the gate is off."""
        if not bool(getattr(config, "gated_attention_enabled", True)):
            return None

        granularity = str(getattr(config, "gated_attention_granularity", "elementwise")).lower()
        granularity = GRANULARITY_ALIASES.get(granularity, granularity)
        activation = str(getattr(config, "gated_attention_activation", "sigmoid")).lower()
        activation = ACTIVATION_ALIASES.get(activation, activation)
        position = str(getattr(config, "gated_attention_position", "sdpa")).lower()

        if position != "sdpa":
            raise RuntimeError(
                "GATED_ATTENTION implements the paper's G1 SDPA-output gate; position must be 'sdpa'"
            )
        if granularity not in ("elementwise", "headwise"):
            raise RuntimeError("GATED_ATTENTION_GRANULARITY must be one of: elementwise, headwise")
        if activation not in ("sigmoid", "ns_sigmoid"):
            raise RuntimeError("GATED_ATTENTION_ACTIVATION must be one of: sigmoid, ns_sigmoid")

        return cls(
            n_head=int(n_head),
            v_head_dim=int(v_head_dim),
            granularity=granularity,
            head_specific=bool(getattr(config, "gated_attention_head_specific", True)),
            activation=activation,
            position=position,
        )

    @property
    def output_dim(self) -> int:
        """Extra output rows the query-side projection must produce for W_theta."""
        if self.granularity == "headwise":
            return self.n_head if self.head_specific else 1
        return self.n_head * self.v_head_dim if self.head_specific else self.v_head_dim

    def shape_score(self, gate_score, batch: int, seq: int):
        """Reshape the flat ``W_theta`` output to broadcast against ``y``."""
        if gate_score is None:
            return None
        if self.granularity == "headwise":
            if self.head_specific:
                return gate_score.view(batch, seq, self.n_head, 1)
            return gate_score.view(batch, seq, 1, 1)
        if self.head_specific:
            return gate_score.view(batch, seq, self.n_head, self.v_head_dim)
        return gate_score.view(batch, seq, 1, self.v_head_dim)

    def activate(self, gate_score, dtype):
        if gate_score is None:
            return None
        if self.activation == "sigmoid":
            return torch.sigmoid(gate_score).to(dtype=dtype)
        # Paper Sec. 4.2 ablation: NS-sigmoid(x) = 0.5 + 0.5 * sigmoid(x).
        return (0.5 + 0.5 * torch.sigmoid(gate_score)).to(dtype=dtype)

    def apply(self, y, gate_score):
        """Multiply the SDPA output ``[B, T, H, v_head_dim]`` by the gate."""
        if gate_score is None:
            return y
        B, T, H, D = y.shape
        if H != self.n_head or D != self.v_head_dim:
            raise RuntimeError(
                f"SDPA gate expected y [B,T,{self.n_head},{self.v_head_dim}], got {tuple(y.shape)}"
            )
        if gate_score.shape[:-1] != (B, T, H) and gate_score.shape[:-1] != (B, T, 1):
            raise RuntimeError(f"Bad SDPA gate shape {tuple(gate_score.shape)} for y {tuple(y.shape)}")
        if gate_score.size(-1) not in (1, D):
            raise RuntimeError(f"Bad SDPA gate last dim {gate_score.size(-1)}; expected 1 or {D}")
        return y * self.activate(gate_score, y.dtype)
