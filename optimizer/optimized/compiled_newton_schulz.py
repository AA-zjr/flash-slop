"""``torch.compile``d Newton-Schulz5 with a configurable input dtype.

Optimization layer for ``train.optimizer.native``. Exports
``zeropower_via_newtonschulz5`` under the *same name* as the reference, so it is
a drop-in replacement: same signature, same math (it calls
``native.newton_schulz5``), plus two differences the reference deliberately
does not have:

  * ``MUON_NS_DTYPE`` may cast the iteration input to bf16, and ``tf32`` (the
    default) raises global matmul precision to ``high``;
  * ``MUON_COMPILE`` wraps the iteration in an Inductor graph with max-autotune
    and shape padding. CUDA-graph capture is explicitly disabled here because
    ``Optimizer.step`` already runs outside the model graph, and capturing
    per-parameter NS5 graphs risks replay-lifetime surprises.

Importing this module mutates global torch matmul-precision and dynamo
recompile-limit settings, exactly as the original inline code did. Import it
only when you want the optimized optimizer path.
"""

from __future__ import annotations

import os

import torch

from ..native import newton_schulz5

MUON_COMPILE = os.environ.get("MUON_COMPILE", "1") == "1"
MUON_COMPILE_FULLGRAPH = os.environ.get("MUON_COMPILE_FULLGRAPH", "1") == "1"
MUON_COMPILE_DYNAMIC = os.environ.get("MUON_COMPILE_DYNAMIC", "0") == "1"
MUON_COMPILE_MAX_AUTOTUNE = os.environ.get(
    "MUON_COMPILE_MAX_AUTOTUNE",
    os.environ.get("TORCH_COMPILE_MAX_AUTOTUNE", "1"),
) == "1"
MUON_COMPILE_COORDINATE_DESCENT = os.environ.get(
    "MUON_COMPILE_COORDINATE_DESCENT",
    os.environ.get("TORCH_COMPILE_COORDINATE_DESCENT", "1"),
) == "1"
MUON_COMPILE_RECOMPILE_LIMIT = int(os.environ.get("MUON_COMPILE_RECOMPILE_LIMIT", "256"))
MUON_NS_DTYPE = os.environ.get("MUON_NS_DTYPE", "tf32").lower()
if MUON_NS_DTYPE not in ("tf32", "bf16", "bfloat16", "fp32", "float32"):
    raise RuntimeError("MUON_NS_DTYPE must be one of: tf32, bf16, fp32")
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


def _muon_ns_cast_input(G):
    if not G.is_cuda:
        return G.float()
    if MUON_NS_DTYPE in ("bf16", "bfloat16"):
        return G.bfloat16()
    return G.float()


def _zeropower_via_newtonschulz5_impl(G, steps=5, eps=1e-7, out_dtype=None):
    """The reference iteration with this module's input-dtype policy and fused addmm."""
    target_dtype = G.dtype if out_dtype is None else out_dtype
    X = _muon_ns_cast_input(G)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = (X / (X.norm() + eps)).contiguous()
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


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7, *, out_dtype=None):
    """Drop-in replacement for ``train.optimizer.native.zeropower_via_newtonschulz5``."""
    assert G.ndim == 2, f"Muon zeropower expects a 2D tensor, got {tuple(G.shape)}"
    if _zeropower_via_newtonschulz5_compiled is not None and G.is_cuda:
        return _zeropower_via_newtonschulz5_compiled(G, steps=steps, eps=eps, out_dtype=out_dtype)
    return _zeropower_via_newtonschulz5_impl(G, steps=steps, eps=eps, out_dtype=out_dtype)
