# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# MIT license; adapted from FLA v0.5.1 for the project-local D128 backend.

"""TileLang backend for the fixed KDA D128 training shape."""
from __future__ import annotations

import os
from pathlib import Path

_source = os.environ.get("SOURCE_SITE")
if _source:
    _p = str(Path(_source) / "fla" / "ops" / "kda" / "backends" / "tilelang")
    if _p not in __path__:
        __path__.append(_p)
_bundled = Path(__file__).resolve().parents[8] / "fla" / "fla" / "ops" / "kda" / "backends" / "tilelang"
if _bundled.is_dir():
    _bp = str(_bundled)
    if _bp not in __path__:
        __path__.append(_bp)

import torch
try:
    from fla.ops.backends import BaseBackend
except ModuleNotFoundError:
    from fla.backends import BaseBackend


class KDATileLangBackend(BaseBackend):
    backend_type = "tilelang"
    package_name = "tilelang"
    env_var = "FLA_TILELANG"

    @classmethod
    def is_available(cls) -> bool:
        # Match FLA v0.5.1's public availability contract.  The standalone
        # environment validator performs the stricter CUDA_HOME/nvcc checks.
        try:
            import tilelang  # noqa: F401
            return True
        except ImportError:
            return False

    def chunk_kda_bwd_wy_dqkg_fused_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v_new: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        h: torch.Tensor,
        do: torch.Tensor,
        dh: torch.Tensor,
        dv: torch.Tensor,
        scale: float | None = None,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 64,
        chunk_indices: torch.LongTensor | None = None,
    ) -> tuple[bool, str | None]:
        if v.shape[2] != k.shape[2]:
            return False, (
                "TileLang backend does not support GQA (v has more heads than k); "
                "use repeat_interleave on k/q to match v's head count, or fall back to Triton"
            )
        return True, None

    def chunk_kda_bwd_wy_dqkg_fused(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v_new: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        h: torch.Tensor,
        do: torch.Tensor,
        dh: torch.Tensor,
        dv: torch.Tensor,
        scale: float | None = None,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 64,
        chunk_indices: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from fla.ops.kda.backends.tilelang.chunk_bwd_dqkg import (
            chunk_kda_bwd_wy_dqkg_fused_tilelang,
        )
        return chunk_kda_bwd_wy_dqkg_fused_tilelang(
            q=q, k=k, v=v, v_new=v_new, g=g, beta=beta, A=A,
            h=h, do=do, dh=dh, dv=dv,
            scale=scale, cu_seqlens=cu_seqlens,
            chunk_size=chunk_size, chunk_indices=chunk_indices,
            state_v_first=state_v_first,
        )
