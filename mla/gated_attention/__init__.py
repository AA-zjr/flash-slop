"""SDPA-output context gate — MLA-private capability layer.

Gated Attention (Qiu et al., 2025): a query-dependent, head-specific,
multiplicative sigmoid gate on the SDPA output, driven by the attention module's
pre-normalized hidden state (the *context*), applied before ``Wo``.

This subpackage is **not** part of ``train.mla``'s public interface and is not
re-exported by ``train/mla/__init__.py`` or ``train/__init__.py``. It exists so
the context gate is separated out of the MLA architecture instead of being
inlined into it, while staying callable only from MLA.

Sanctioned callers
------------------
``train.mla.native``
    Holds one :class:`~train.mla.gated_attention.native.GateSpec` as
    ``output_gate`` and calls ``shape_score`` / ``apply``.
``train.mla.triton.gate_o_proj``
    The fused gate + O-projection caller.

Everything else must go through ``train.mla.MLAAttention``.

Follows the package-wide two-layer contract: ``native.py`` is the pure-PyTorch
reference, ``triton/`` holds the optimization and is opt-in.
"""

from .native import ACTIVATION_ALIASES, GRANULARITY_ALIASES, GateSpec

__all__ = ["GateSpec", "GRANULARITY_ALIASES", "ACTIVATION_ALIASES"]
