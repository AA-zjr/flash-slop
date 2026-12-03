"""Fused chunk-KDA core — optimization layer for ``KDAAttention._kda_core``.

Standalone optimized function layer, per the package's layering rule: the
interface selects an implementation and never reimplements the math, and
``train.kda.native`` does not import this module. Bind it onto a built model with
:func:`install_chunk_kda_core`.

Why this exists: the reference ``kda_recurrent_reference`` is an explicit O(T)
Python loop, which is correct and readable but catastrophic for a long prefill.
Measured on the 5090 at production geometry (B1/H20/D128, bf16) it is ~227x
slower than ``chunk_kda`` at T=16384.

By default only the inference paths change: a module in ``self.training`` keeps
the eager reference, so ``prefill_kv_cache`` / ``generate`` / holdout evaluation
get the fast path while training math stays exactly what was validated. Pass
``inference_only=False`` to accelerate the training forward too.

``decode_step`` is deliberately untouched: at T=1 the recurrence is one step and
the chunked kernel buys nothing there.
"""

from __future__ import annotations

import types

import torch

from ..native import KDAAttention, kda_recurrent_reference
from .chunk_kda import FLA_KDA_SUPPORTS_GATE_BETA_FUSION, USE_FLA_KDA, fla_chunk_kda


def _eager_core(self, q, k, v, raw_g, beta_logits, initial_state, output_final_state):
    g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
    return kda_recurrent_reference(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        scale=self.head_dim ** -0.5,
    )


def chunk_kda_core(self, q, k, v, raw_g, beta_logits, initial_state=None, output_final_state=False):
    """Drop-in replacement for ``KDAAttention._kda_core`` on the chunked kernel.

    Same signature, same ``(o, final_state)`` return, same ``[B, H, K, V]``
    state layout as the reference recurrence.
    """
    inference_only = bool(getattr(self, "_kda_core_inference_only", True))
    if inference_only and self.training:
        return _eager_core(self, q, k, v, raw_g, beta_logits, initial_state, output_final_state)
    if not USE_FLA_KDA:
        raise RuntimeError(
            "install_chunk_kda_core requires the fla-core chunk_kda backend; "
            "see train.kda.triton.chunk_kda.FLA_KDA_IMPORT_ERROR"
        )
    if not q.is_cuda:
        return _eager_core(self, q, k, v, raw_g, beta_logits, initial_state, output_final_state)

    chunk_size = int(getattr(self, "chunk_size", 64))
    fuse = bool(getattr(self, "fuse_gate_beta", True)) and FLA_KDA_SUPPORTS_GATE_BETA_FUSION
    if fuse:
        # raw g / beta logits in; gate activation, beta sigmoid and q/k L2 norm
        # all happen inside the kernel.
        return fla_chunk_kda(
            q=q,
            k=k,
            v=v,
            g=raw_g,
            beta=beta_logits,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=self.head_dim ** -0.5,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            chunk_size=chunk_size,
        )
    g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
    return fla_chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=self.head_dim ** -0.5,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        safe_gate=self.safe_gate,
        lower_bound=self.lower_bound,
        chunk_size=chunk_size,
    )


def iter_kda_modules(root) -> list:
    if isinstance(root, KDAAttention):
        return [root]
    found = [module for _, module in root.named_modules() if isinstance(module, KDAAttention)]
    if not found:
        raise RuntimeError("install_chunk_kda_core found no KDAAttention modules to bind")
    return found


def install_chunk_kda_core(
    root,
    *,
    chunk_size: int = 64,
    fuse_gate_beta: bool = True,
    inference_only: bool = True,
) -> int:
    """Bind :func:`chunk_kda_core` onto every KDA attention under ``root``.

    Returns the number of bound modules. Idempotent.
    """
    if chunk_size not in (32, 64):
        raise RuntimeError("fla-core chunk_kda only supports chunk_size 32 or 64")
    if not USE_FLA_KDA:
        raise RuntimeError(
            "install_chunk_kda_core requires fla-core chunk_kda; "
            "see train.kda.triton.chunk_kda.FLA_KDA_IMPORT_ERROR"
        )
    modules = iter_kda_modules(root)
    for attn in modules:
        attn.chunk_size = int(chunk_size)
        attn.fuse_gate_beta = bool(fuse_gate_beta)
        attn._kda_core_inference_only = bool(inference_only)
        attn._kda_core = types.MethodType(chunk_kda_core, attn)
    return len(modules)


def restore_reference_core(root) -> int:
    """Undo :func:`install_chunk_kda_core`, falling back to the eager reference."""
    modules = iter_kda_modules(root)
    for attn in modules:
        attn.__dict__.pop("_kda_core", None)
    return len(modules)
