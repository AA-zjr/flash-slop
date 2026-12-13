"""Residual-gradient pass-through: fold the block residual fan-out add into the in-norm backward.

In a pre-norm block ``x -> attn(norm(x)); y = MLP(x, attn_out)`` the residual stream ``x``
has two autograd consumers (the attention in-norm and the MLP residual input), so autograd
materializes ``dx = dx_mlp + dx_attn`` with a separate BF16 ``CUDAFunctor_add`` pass
(``[T, C]`` read twice + written once per block pass).

When the attention mixer fuses the block in-norm into its own autograd Function, it can instead
return an extra *pass-through* output ``x_res`` (its input, re-emitted as an autograd output).
The block feeds ``x_res`` to the MLP, so ``x`` keeps a single consumer and the MLP residual
gradient arrives as ``grad(x_res)`` inside the attention Function's backward, where it is added
by the in-norm backward kernel (``HAS_DX_SUM``) for one extra read instead of a full add pass.

Protocol (fail-closed):
  * The block opens :func:`residual_passthrough_scope` around the attention call with the exact
    residual tensor ``x``.
  * A fused mixer calls :func:`claim_residual_passthrough` with the tensor it received; the claim
    only succeeds for the identical tensor object, with grad enabled, and at most once per scope.
    On success the mixer must return ``x_res`` via :func:`ResidualPassthroughRequest.publish`.
  * The block calls :func:`resolve_residual` to obtain ``x_res`` (fast path) or ``x`` (fallback,
    counted with a reason; raises under ``REQUIRE_RESIDUAL_GRAD_PASSTHROUGH=1``).
"""

from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from typing import Any, Iterator

import torch

PASSTHROUGH_ENV = "RESIDUAL_GRAD_PASSTHROUGH"
REQUIRE_PASSTHROUGH_ENV = "REQUIRE_RESIDUAL_GRAD_PASSTHROUGH"

_ACTIVE: contextvars.ContextVar["ResidualPassthroughRequest | None"] = contextvars.ContextVar(
    "residual_grad_passthrough", default=None
)

_STATS: dict[str, Any] = {
    "scopes": 0,
    "fast_path_hits": 0,
    "fallback_hits": 0,
    "bwd_fused_hits": 0,
    "claims_by_owner": {},
    "last_fallback_reason": None,
}


def residual_passthrough_enabled() -> bool:
    v = os.environ.get(PASSTHROUGH_ENV, "1").strip().lower()
    if v not in ("0", "1"):
        raise RuntimeError(f"{PASSTHROUGH_ENV} must be 0|1, got {v!r}")
    return v == "1"


def residual_passthrough_required() -> bool:
    v = os.environ.get(REQUIRE_PASSTHROUGH_ENV, "0").strip().lower()
    if v not in ("0", "1"):
        raise RuntimeError(f"{REQUIRE_PASSTHROUGH_ENV} must be 0|1, got {v!r}")
    return v == "1"


def get_residual_passthrough_stats(reset: bool = False) -> dict[str, Any]:
    out = dict(_STATS)
    out["claims_by_owner"] = dict(_STATS["claims_by_owner"])
    if reset:
        _STATS.update(
            scopes=0,
            fast_path_hits=0,
            fallback_hits=0,
            bwd_fused_hits=0,
            claims_by_owner={},
            last_fallback_reason=None,
        )
    return out


def record_residual_bwd_fused() -> None:
    """Called by a mixer backward when ``grad(x_res)`` was folded into its in-norm bwd kernel."""
    _STATS["bwd_fused_hits"] += 1


class ResidualPassthroughRequest:
    __slots__ = ("x", "x_res", "owner")

    def __init__(self, x: torch.Tensor) -> None:
        self.x = x
        self.x_res: torch.Tensor | None = None
        self.owner: str | None = None

    def publish(self, x_res: torch.Tensor) -> None:
        if self.x_res is not None:
            raise RuntimeError(
                f"residual pass-through published twice (owner={self.owner!r})"
            )
        if x_res.shape != self.x.shape or x_res.dtype != self.x.dtype:
            raise RuntimeError(
                "residual pass-through output mismatch: "
                f"x_res={tuple(x_res.shape)}/{x_res.dtype} vs x={tuple(self.x.shape)}/{self.x.dtype}"
            )
        if x_res.grad_fn is None:
            raise RuntimeError(
                f"residual pass-through output from {self.owner!r} is not attached to autograd"
            )
        self.x_res = x_res


def claim_residual_passthrough(x: torch.Tensor, owner: str) -> ResidualPassthroughRequest | None:
    """Return the active request iff ``x`` is the scoped residual tensor and grad flows to it."""
    req = _ACTIVE.get()
    if req is None or req.owner is not None or req.x is not x:
        return None
    if not (torch.is_grad_enabled() and x.requires_grad):
        return None
    req.owner = str(owner)
    return req


@contextmanager
def residual_passthrough_scope(
    x: torch.Tensor, *, enabled: bool
) -> Iterator[ResidualPassthroughRequest | None]:
    if not enabled:
        yield None
        return
    req = ResidualPassthroughRequest(x)
    token = _ACTIVE.set(req)
    _STATS["scopes"] += 1
    try:
        yield req
    finally:
        _ACTIVE.reset(token)


def record_residual_resolution(owner: str | None, published: bool, *, where: str) -> None:
    """Count one block-level resolution (fast path iff a mixer published ``x_res``)."""
    if published:
        _STATS["fast_path_hits"] += 1
        key = str(owner)
        _STATS["claims_by_owner"][key] = int(_STATS["claims_by_owner"].get(key, 0)) + 1
        return
    reason = f"{where}: no fused mixer published the residual (owner={owner!r})"
    _STATS["fallback_hits"] += 1
    _STATS["last_fallback_reason"] = reason
    if residual_passthrough_required():
        raise RuntimeError(f"{REQUIRE_PASSTHROUGH_ENV}=1 but {reason}")


def resolve_residual(
    req: ResidualPassthroughRequest | None, x: torch.Tensor, *, where: str
) -> torch.Tensor:
    """Return the pass-through residual (fast path) or ``x`` (counted fallback)."""
    if req is None:
        return x
    record_residual_resolution(req.owner, req.x_res is not None, where=where)
    return req.x_res if req.x_res is not None else x
