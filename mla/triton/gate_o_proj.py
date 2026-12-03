"""MLA-side fused context gate + O projection.

This is the *caller*: it owns the eligibility guard and the ``o_proj`` reshape,
and delegates the fused kernel to the MLA-private
``train.mla.gated_attention.triton``. Nothing outside MLA should import either.

Complements ``MLAAttention._project_gated_output``, which is the eager
reference; this falls back to it whenever the fused path is not eligible.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..gated_attention.triton import fused_gate_linear


def can_fuse_gate_o_proj(attn, y, gate_score) -> bool:
    """Fused gate+GEMM is qualified for bf16 CUDA tensors with a plain Linear Wo."""
    gate = getattr(attn, "output_gate", None)
    return (
        gate_score is not None
        and gate is not None
        and y.is_cuda
        and isinstance(attn.o_proj, nn.Linear)
        and y.dtype == torch.bfloat16
        and attn.o_proj.weight.dtype == torch.bfloat16
    )


def fused_gate_o_proj(attn, y, gate_score):
    """Drop-in replacement for ``MLAAttention._project_gated_output``."""
    if not can_fuse_gate_o_proj(attn, y, gate_score):
        return attn._project_gated_output(y, gate_score)
    gate = attn.output_gate
    return fused_gate_linear(
        y,
        gate_score,
        attn.o_proj,
        gate.n_head,
        gate.v_head_dim,
        gate.granularity,
        gate.head_specific,
        gate.activation,
    )
