"""Newton-Schulz quintic orthogonalization (single-matrix and batched) for Muon."""

from __future__ import annotations

import os

import torch

MUON_COMPILE = os.environ.get("MUON_COMPILE", "1") == "1"
MUON_COMPILE_FULLGRAPH = os.environ.get("MUON_COMPILE_FULLGRAPH", "1") == "1"
MUON_COMPILE_DYNAMIC = os.environ.get("MUON_COMPILE_DYNAMIC", "0") == "1"
MUON_COMPILE_MAX_AUTOTUNE = (
    os.environ.get(
        "MUON_COMPILE_MAX_AUTOTUNE",
        os.environ.get("TORCH_COMPILE_MAX_AUTOTUNE", "1"),
    )
    == "1"
)
MUON_COMPILE_COORDINATE_DESCENT = (
    os.environ.get(
        "MUON_COMPILE_COORDINATE_DESCENT",
        os.environ.get("TORCH_COMPILE_COORDINATE_DESCENT", "1"),
    )
    == "1"
)
MUON_COMPILE_RECOMPILE_LIMIT = int(os.environ.get("MUON_COMPILE_RECOMPILE_LIMIT", "256"))
MUON_NS_DTYPE = os.environ.get("MUON_NS_DTYPE", "bf16").lower()
if MUON_NS_DTYPE not in ("tf32", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"):
    raise RuntimeError("MUON_NS_DTYPE must be one of: tf32, bf16, fp16, fp32")
if MUON_NS_DTYPE == "tf32":
    torch.set_float32_matmul_precision("high")
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass
if MUON_COMPILE and hasattr(torch, "_dynamo"):
    try:
        torch._dynamo.config.recompile_limit = max(
            int(torch._dynamo.config.recompile_limit),
            MUON_COMPILE_RECOMPILE_LIMIT,
        )
        if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
            torch._dynamo.config.accumulated_recompile_limit = max(
                int(torch._dynamo.config.accumulated_recompile_limit),
                MUON_COMPILE_RECOMPILE_LIMIT * 4,
            )
    except Exception:
        pass


def _resolve_muon_ns_dtype() -> str:
    ns_dtype = os.environ.get("MUON_NS_DTYPE", MUON_NS_DTYPE).lower()
    if ns_dtype not in ("tf32", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"):
        raise RuntimeError(
            f"MUON_NS_DTYPE must be one of: tf32, bf16, fp16, fp32; got {ns_dtype!r}"
        )
    return ns_dtype


def _muon_ns_cast_input(G: torch.Tensor) -> torch.Tensor:
    if not G.is_cuda:
        return G.float()
    ns_dtype = _resolve_muon_ns_dtype()
    if ns_dtype in ("bf16", "bfloat16"):
        return G.bfloat16()
    if ns_dtype in ("fp16", "float16"):
        return G.half()
    return G.float()


def _zeropower_via_newtonschulz5_impl(
    G: torch.Tensor, steps: int = 5, eps: float = 1e-7, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Approximate matrix orthogonalization used by Muon (2D input)."""
    target_dtype = G.dtype if out_dtype is None else out_dtype
    X = _muon_ns_cast_input(G)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = (X / (X.norm() + eps)).contiguous()
    # Coefficients used by the public Muon implementation for a quintic NS iteration.
    a, b, c = 3.4445, -4.7750, 2.0315
    n_steps = int(steps)
    if n_steps > 0 and X.is_cuda:
        m = X.shape[0]
        A = torch.empty((m, m), device=X.device, dtype=X.dtype)
        B = torch.empty((m, m), device=X.device, dtype=X.dtype)
        X_next = torch.empty_like(X)
        for _ in range(n_steps):
            torch.mm(X, X.T, out=A)
            torch.addmm(A, A, A, beta=b, alpha=c, out=B)
            torch.addmm(X, B, X, beta=a, alpha=1.0, out=X_next)
            X, X_next = X_next, X
    else:
        for _ in range(n_steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    if transposed:
        X = X.T
    return X if X.dtype == target_dtype else X.to(dtype=target_dtype)


if MUON_COMPILE and hasattr(torch, "compile"):
    _zeropower_via_newtonschulz5_compiled = torch.compile(
        _zeropower_via_newtonschulz5_impl,
        backend="inductor",
        fullgraph=MUON_COMPILE_FULLGRAPH,
        dynamic=MUON_COMPILE_DYNAMIC,
        options={
            "max_autotune": MUON_COMPILE_MAX_AUTOTUNE,
            "shape_padding": True,
            "coordinate_descent_tuning": MUON_COMPILE_COORDINATE_DESCENT,
            "epilogue_fusion": True,
            # Optimizer.step is already outside the model CUDA graph. Capturing
            # per-parameter NS5 graphs here risks replay-lifetime surprises.
            "triton.cudagraphs": False,
        },
    )
else:
    _zeropower_via_newtonschulz5_compiled = None


def zeropower_via_newtonschulz5(
    G: torch.Tensor, steps: int = 5, eps: float = 1e-7, *, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    assert G.ndim == 2, f"Muon zeropower expects a 2D tensor, got {tuple(G.shape)}"
    if _zeropower_via_newtonschulz5_compiled is not None and G.is_cuda:
        return _zeropower_via_newtonschulz5_compiled(G, steps=steps, eps=eps, out_dtype=out_dtype)
    return _zeropower_via_newtonschulz5_impl(G, steps=steps, eps=eps, out_dtype=out_dtype)


def batched_zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Batched equivalent of the frozen per-matrix NS5 implementation."""
    if G.ndim != 3:
        raise RuntimeError(f"R22 batched Muon expects [B,M,N], got {tuple(G.shape)}")
    target_dtype = G.dtype if out_dtype is None else out_dtype
    X = _muon_ns_cast_input(G)
    transposed = False
    if X.shape[-2] > X.shape[-1]:
        X = X.transpose(-2, -1)
        transposed = True
    norm = torch.linalg.vector_norm(X, dim=(-2, -1), keepdim=True)
    X = (X / (norm + eps)).contiguous()
    a, b, c = 3.4445, -4.7750, 2.0315
    n_steps = int(steps)
    if n_steps > 0 and X.is_cuda:
        bsz, m, _ = X.shape
        A = torch.empty((bsz, m, m), device=X.device, dtype=X.dtype)
        B = torch.empty((bsz, m, m), device=X.device, dtype=X.dtype)
        X_next = torch.empty_like(X)
        for _ in range(n_steps):
            torch.bmm(X, X.transpose(1, 2), out=A)
            torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
            torch.baddbmm(X, B, X, beta=a, alpha=1.0, out=X_next)
            X, X_next = X_next, X
    else:
        for _ in range(n_steps):
            A = torch.bmm(X, X.transpose(1, 2))
            B = b * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X if X.dtype == target_dtype else X.to(dtype=target_dtype)
