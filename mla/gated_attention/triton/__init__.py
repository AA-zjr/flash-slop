"""Context-gate Triton optimization layer. Import explicitly to opt in."""

from .gate_linear import FusedGateLinearFunc, fused_gate_linear

__all__ = ["fused_gate_linear", "FusedGateLinearFunc"]
