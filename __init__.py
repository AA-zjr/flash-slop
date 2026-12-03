"""Reference architecture package.

Layout contract
---------------
Every architecture and shared operator lives in its own subpackage and follows
the same two-layer split:

``<module>/native.py``
    The original implementation. Pure PyTorch — no triton, fla, Transformer
    Engine, flash-attn or causal-conv1d. This is the numerical gold standard.

``<module>/triton/``
    Optimization layer, one file per optimization, named after it. Moved
    verbatim from the former monolithic ``train.py``. Never imported by
    ``native.py``; you opt in explicitly and it complements the reference.

``<module>/__init__.py``
    Exposes exactly one public call interface, which always resolves to the
    original implementation.

Subpackages
-----------
``mla``           Multi-head Latent Attention (decoupled RoPE + joint KV latent)
``kda``           Kimi Delta Attention (gated delta-rule linear attention)
``gdn2``          Gated DeltaNet 2 (channel-wise erase/write gated delta-rule)
``model``         GPTConfig / Block / MTPModule / GPT skeleton
``rope``          Rotary position embedding
``rmsnorm``       RMS normalization
``cutce``         Large-vocab fused linear cross entropy
``loop``          Two-pass KKKM weight-bank depth recurrence
``bf16_gemm``     SM120 BF16 GEMM operator family (self-contained, opt-in)
``bf16_gemm``     SM120 BF16 GEMM operator family — **the live compute mainline**
``nvfp4_gemm``    SM120 NVFP4 GEMM operator family — **retired, parked; do not re-wire**
``optimizer``     Muon + Lion-8bit recipe: reference in ``native``, opt-in ``optimized/``
``optimizations`` Optimizations with no owning architecture module (opt-in, unwired)
``bench``          Operator benchmark framework (NVTX two-tier drill-down, roofline)

``mla/landmark`` and ``mla/gated_attention`` are MLA-private: Landmark
Attention + HISA and the SDPA-output context gate. Both are callable only from
MLA (plus the model skeleton's sequence-layout code, for landmark geometry
only). Neither is exported anywhere.

Still inlined in ``train.py``: the R20/R26 exact-memo chunk-KDA router wiring
into the training loop, and the main() driver itself.
"""

from __future__ import annotations

from ._bootstrap import install_overlay_paths

# The triton optimization layers resolve several backends from project-local
# overlays rather than site-packages; install them before any subpackage import.
install_overlay_paths()

__all__ = [
    "mla",
    "kda",
    "gdn2",
    "model",
    "rope",
    "rmsnorm",
    "cutce",
    "loop",
    "bf16_gemm",
    "nvfp4_gemm",
    "optimizer",
    "optimizations",
    "bench",
]


def __getattr__(name: str):
    """Lazily resolve subpackages so ``import train`` stays cheap."""
    if name in __all__:
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
