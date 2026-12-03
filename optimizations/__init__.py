"""Optimizations from ``train.py`` that have no owning architecture module.

Everything here is **unwired**: nothing in ``train.mla``, ``train.kda``,
``train.model`` or any ``native`` reference implementation imports this
package. It is a library of extracted optimizations, one module per
optimization, named after it, kept byte-faithful to the original code.

Optimizations that *do* have an owning module live there instead:

===========================  ==========================================
RoPE                         ``train.rope.triton``
RMSNorm                      ``train.rmsnorm.triton``
cut cross entropy            ``train.cutce.triton``
depth-loop weight bank       ``train.loop.optimized``
MLA pack kernels             ``train.mla.triton``
Landmark + HISA              ``train.mla.landmark`` (MLA-private)
SDPA-output context gate     ``train.mla.gated_attention`` (MLA-private)
KDA chunk/conv/norm kernels  ``train.kda.triton``
NVFP4 GEMM family            ``train.nvfp4_gemm``
Muon + Lion-8bit             ``train.optimizer`` (``native`` + ``optimized/``)
===========================  ==========================================

Modules
-------
``exact_memo_chunk_kda``   R20 fail-closed exact KDA replay + 8 MLA-MLP checkpoints
``logical_kda_a_memo``     logical-context KDA A-memo (carried recurrent state)
``te_fp8_backend``         Transformer Engine FP8 Linear / fused LayerNormMLP
``torch_compile_islands``  local ``torch.compile`` islands
``cuda_graph_islands``     CUDA-graph capture islands
``flash_attn_mla``         FlashAttention backend probe for MLA
``runtime_audit``          CUDA allocator / driver memory envelope audit

Submodules are lazy: ``import train.optimizations`` pulls in nothing. Import the
specific optimization you want. Several modules probe optional third-party
packages at import time and print their availability, exactly as the original
code did.
"""

from __future__ import annotations

_SUBMODULES = (
    "exact_memo_chunk_kda",
    "logical_kda_a_memo",
    "te_fp8_backend",
    "torch_compile_islands",
    "cuda_graph_islands",
    "flash_attn_mla",
    "runtime_audit",
)

__all__ = list(_SUBMODULES)


def __getattr__(name: str):
    if name in _SUBMODULES:
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
