"""Newton-Schulz quintic orthogonalization (single-matrix and batched) + fused Triton Muon kernels."""

from __future__ import annotations

import os
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
    _TRITON_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - CPU-only hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False
    _TRITON_IMPORT_ERROR = repr(_exc)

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


_MUON_TRITON_STATS: dict[str, Any] = {
    "fused_step_2d_hits": 0,
    "fused_prep_hits": 0,
    "fused_update_hits": 0,
    "ns5_calls": 0,
    "polar_express_calls": 0,
    "turbo_aol_calls": 0,
    "aol_triton_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}

# Classic Muon fixed quintic coefficients (5 steps = 15 GEMMs; sv in [0.68, 1.15]).
_NS5_COEFF: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# Minimax-optimal per-step Polar Express quintic coefficients (Amsel et al. 2025,
# damped by 1.01 on intermediate steps for BF16 robustness):
# - 3-step (l0=0.020, paired with AOL preconditioning -> 9 GEMMs, -40% FLOPs, ±9.7% on [0.02,1])
# - 4-step (l0=0.005 -> 12 GEMMs, -20% FLOPs, ±8.8% on [0.005,1], beats NS5 even at cond=50)
# - 5-step (l0=0.002 -> 15 GEMMs, ±2.4% on [0.002,1] -> ~9x tighter than NS5)
_POLAR_EXPRESS_COEFFS: dict[int, tuple[tuple[float, float, float], ...]] = {
    3: (
        (7.634623, -21.463393, 15.460121),
        (3.192899, -2.350815, 0.479367),
        (2.234478, -1.615297, 0.416623),
    ),
    4: (
        (8.216538, -23.712001, 17.212304),
        (3.880285, -2.839071, 0.532864),
        (3.159825, -2.326458, 0.476717),
        (2.210204, -1.592955, 0.414322),
    ),
    5: (
        (8.343354, -24.202766, 17.594972),
        (4.072648, -2.970844, 0.547382),
        (3.687972, -2.705460, 0.518168),
        (2.780396, -2.039159, 0.445697),
        (2.010546, -1.399989, 0.394877),
    ),
}


def resolve_muon_ns_plan(requested_steps: int = 5) -> tuple[str, tuple[tuple[float, float, float], ...], bool]:
    """Resolve ``(algo, per_step_coeffs, use_aol)`` from ``MUON_NS_ALGO`` & ``MUON_TURBO_STEPS``."""
    algo = os.environ.get("MUON_NS_ALGO", "turbo_aol").strip().lower()
    if algo not in ("ns5", "polar_express", "turbo_aol"):
        raise RuntimeError(
            f"MUON_NS_ALGO must be one of: ns5, polar_express, turbo_aol; got {algo!r}"
        )
    req_steps = max(0, int(requested_steps))
    if algo == "ns5":
        return "ns5", (_NS5_COEFF,) * req_steps, False

    raw_ts = os.environ.get("MUON_TURBO_STEPS", "auto").strip().lower()
    if raw_ts in ("", "auto"):
        eff_steps = 3 if algo == "turbo_aol" else 4
    else:
        try:
            eff_steps = int(raw_ts)
        except ValueError as exc:
            raise RuntimeError(
                f"MUON_TURBO_STEPS must be auto|3|4|5, got {raw_ts!r}"
            ) from exc
        if eff_steps not in (3, 4, 5):
            raise RuntimeError(f"MUON_TURBO_STEPS must be auto|3|4|5, got {eff_steps}")
    if req_steps <= 0:
        return algo, (), False
    eff_steps = min(eff_steps, req_steps) if req_steps < 3 else eff_steps
    if eff_steps not in _POLAR_EXPRESS_COEFFS:
        return algo, _POLAR_EXPRESS_COEFFS[3][:eff_steps], (algo == "turbo_aol")
    return algo, _POLAR_EXPRESS_COEFFS[eff_steps], (algo == "turbo_aol")


def get_muon_triton_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_MUON_TRITON_STATS)
    if reset:
        for k in list(_MUON_TRITON_STATS):
            _MUON_TRITON_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def _record_muon_fallback(reason: str) -> None:
    _MUON_TRITON_STATS["fallback_hits"] += 1
    _MUON_TRITON_STATS["last_fallback_reason"] = reason
    if os.environ.get("MUON_REQUIRE_TRITON_FUSED", "0") == "1":
        raise RuntimeError(
            f"MUON_REQUIRE_TRITON_FUSED=1 but Triton Muon fast path bypassed: {reason}"
        )


def _muon_triton_enabled() -> bool:
    return os.environ.get("MUON_TRITON_FUSED", "1") == "1"


def _resolve_muon_ns_dtype() -> str:
    ns_dtype = os.environ.get("MUON_NS_DTYPE", MUON_NS_DTYPE).lower()
    if ns_dtype not in ("tf32", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"):
        raise RuntimeError(
            f"MUON_NS_DTYPE must be one of: tf32, bf16, fp16, fp32; got {ns_dtype!r}"
        )
    return ns_dtype


def _muon_ns_torch_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    ns_dtype = _resolve_muon_ns_dtype()
    if ns_dtype in ("bf16", "bfloat16"):
        return torch.bfloat16
    if ns_dtype in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def _muon_ns_cast_input(G: torch.Tensor) -> torch.Tensor:
    target = _muon_ns_torch_dtype(G.device)
    return G if G.dtype == target else G.to(dtype=target)


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "N", "n_tiles_n", "momentum"])
    def _muon_momentum_nesterov_prep_2d_kernel(
        grad_ptr,
        buf_ptr,
        x_out_ptr,
        partial_sq_ptr,
        M,
        N,
        n_tiles_n,
        momentum,
        BM: tl.constexpr,
        BN: tl.constexpr,
        NESTEROV: tl.constexpr,
        TRANSPOSE: tl.constexpr,
    ):
        """Fused momentum update + optional Nesterov + cast + 2D coalesced transpose + CTA sqnorm."""
        pid = tl.program_id(0)
        tile_m = pid // n_tiles_n
        tile_n = pid % n_tiles_n
        offs_m = (tile_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (tile_n * BN + tl.arange(0, BN)).to(tl.int64)
        mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        idx_mn = offs_m[:, None] * N + offs_n[None, :]

        g = tl.load(grad_ptr + idx_mn, mask=mask_mn, other=0.0).to(tl.float32)
        b = tl.load(buf_ptr + idx_mn, mask=mask_mn, other=0.0).to(tl.float32)
        b_new = momentum * b + g
        tl.store(buf_ptr + idx_mn, b_new.to(buf_ptr.dtype.element_ty), mask=mask_mn)

        u = (g + momentum * b_new) if NESTEROV else b_new
        u_cast = u.to(x_out_ptr.dtype.element_ty)
        u_f = tl.where(mask_mn, u_cast.to(tl.float32), 0.0)
        sq = tl.sum(u_f * u_f)
        tl.store(partial_sq_ptr + pid, sq)

        if TRANSPOSE:
            # Coalesced write to [N, M] via register transpose
            idx_nm = offs_n[:, None] * M + offs_m[None, :]
            mask_nm = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            tl.store(x_out_ptr + idx_nm, tl.trans(u_cast), mask=mask_nm)
        else:
            tl.store(x_out_ptr + idx_mn, u_cast, mask=mask_mn)

    @triton.jit(do_not_specialize=["M", "N", "n_tiles_n", "n_tiles_total"])
    def _muon_cast_transpose_sqnorm_3d_kernel(
        g_ptr,
        x_out_ptr,
        partial_sq_ptr,
        M,
        N,
        n_tiles_n,
        n_tiles_total,
        BM: tl.constexpr,
        BN: tl.constexpr,
        TRANSPOSE: tl.constexpr,
    ):
        """Fused cast + 2D coalesced transpose + CTA sqnorm for standalone [B, M, N] NS5."""
        pid = tl.program_id(0)
        b_idx = tl.program_id(1).to(tl.int64)
        tile_m = pid // n_tiles_n
        tile_n = pid % n_tiles_n
        offs_m = (tile_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (tile_n * BN + tl.arange(0, BN)).to(tl.int64)
        mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        mn = M.to(tl.int64) * N.to(tl.int64)
        base_b = b_idx * mn

        idx_mn = base_b + offs_m[:, None] * N + offs_n[None, :]
        g = tl.load(g_ptr + idx_mn, mask=mask_mn, other=0.0)
        u_cast = g.to(x_out_ptr.dtype.element_ty)
        u_f = tl.where(mask_mn, u_cast.to(tl.float32), 0.0)
        sq = tl.sum(u_f * u_f)
        tl.store(partial_sq_ptr + b_idx * n_tiles_total + pid, sq)

        if TRANSPOSE:
            idx_nm = base_b + offs_n[:, None] * M + offs_m[None, :]
            mask_nm = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            tl.store(x_out_ptr + idx_nm, tl.trans(u_cast), mask=mask_nm)
        else:
            tl.store(x_out_ptr + idx_mn, u_cast, mask=mask_mn)

    @triton.jit(do_not_specialize=["n_partials", "eps"])
    def _muon_finalize_inv_norm_kernel(
        partial_sq_ptr,
        inv_norm_ptr,
        n_partials,
        eps,
        BLOCK: tl.constexpr,
    ):
        """1 CTA per batch item: sum partial sqnorms -> store 1 / (sqrt(sum) + eps)."""
        b_idx = tl.program_id(0).to(tl.int64)
        base = b_idx * n_partials
        acc = 0.0
        for off in range(0, n_partials, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            vals = tl.load(partial_sq_ptr + base + cols, mask=cols < n_partials, other=0.0)
            acc += tl.sum(vals)
        inv = 1.0 / (tl.sqrt(acc) + eps)
        tl.store(inv_norm_ptr + b_idx, inv)

    @triton.jit(do_not_specialize=["numel"])
    def _muon_scale_inplace_3d_kernel(
        x_ptr,
        inv_norm_ptr,
        numel,
        BLOCK: tl.constexpr,
    ):
        """In-place vectorized X[b] *= inv_norm[b] (1 scalar load per CTA)."""
        pid = tl.program_id(0).to(tl.int64)
        b_idx = tl.program_id(1).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < numel
        inv = tl.load(inv_norm_ptr + b_idx).to(tl.float32)
        ptr = x_ptr + b_idx * numel + offs
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        tl.store(ptr, (x * inv).to(x_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["M", "N", "n_tiles_n", "wd_mul", "step_alpha"])
    def _muon_param_update_2d_kernel(
        param_ptr,
        x_ns_ptr,
        M,
        N,
        n_tiles_n,
        wd_mul,
        step_alpha,
        BM: tl.constexpr,
        BN: tl.constexpr,
        TRANSPOSE: tl.constexpr,
        HAS_WD: tl.constexpr,
    ):
        """Coalesced 2D tiled parameter update: param = param * wd_mul + step_alpha * X_ns(^T)."""
        pid = tl.program_id(0)
        tile_m = pid // n_tiles_n
        tile_n = pid % n_tiles_n
        offs_m = (tile_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (tile_n * BN + tl.arange(0, BN)).to(tl.int64)
        mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        idx_mn = offs_m[:, None] * N + offs_n[None, :]

        if TRANSPOSE:
            # Read [BN, BM] from contiguous X_ns [N, M], transpose in registers to [BM, BN]
            idx_nm = offs_n[:, None] * M + offs_m[None, :]
            mask_nm = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            u_t = tl.load(x_ns_ptr + idx_nm, mask=mask_nm, other=0.0).to(tl.float32)
            u = tl.trans(u_t)
        else:
            u = tl.load(x_ns_ptr + idx_mn, mask=mask_mn, other=0.0).to(tl.float32)

        p = tl.load(param_ptr + idx_mn, mask=mask_mn, other=0.0).to(tl.float32)
        if HAS_WD:
            p = p * wd_mul
        p_new = p + step_alpha * u
        tl.store(param_ptr + idx_mn, p_new.to(param_ptr.dtype.element_ty), mask=mask_mn)

    @triton.jit(do_not_specialize=["R", "eps"])
    def _muon_aol_row_scale_3d_kernel(
        a_ptr,
        s_ptr,
        R,
        eps,
        BLOCK: tl.constexpr,
    ):
        """Gershgorin AOL row scaling: s[b, i] = rsqrt(sum_j |A[b, i, j]| + eps)."""
        row = tl.program_id(0).to(tl.int64)
        b_idx = tl.program_id(1).to(tl.int64)
        r64 = R.to(tl.int64)
        base = (b_idx * r64 + row) * r64
        acc = 0.0
        for off in range(0, R, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            vals = tl.load(a_ptr + base + cols, mask=cols < R, other=0.0).to(tl.float32)
            acc += tl.sum(tl.abs(vals))
        s_val = tl.math.rsqrt(acc + eps)
        tl.store(s_ptr + b_idx * r64 + row, s_val)

    @triton.jit(do_not_specialize=["R", "n_tiles_r"])
    def _muon_aol_apply_A_3d_kernel(
        a_ptr,
        s_ptr,
        R,
        n_tiles_r,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """In-place congruence rescaling: A[b, i, j] *= s[b, i] * s[b, j]."""
        pid = tl.program_id(0)
        b_idx = tl.program_id(1).to(tl.int64)
        tm = pid // n_tiles_r
        tn = pid % n_tiles_r
        offs_m = (tm * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (tn * BN + tl.arange(0, BN)).to(tl.int64)
        mask = (offs_m[:, None] < R) & (offs_n[None, :] < R)
        r64 = R.to(tl.int64)
        s_base = b_idx * r64
        sm = tl.load(s_ptr + s_base + offs_m, mask=offs_m < R, other=0.0)
        sn = tl.load(s_ptr + s_base + offs_n, mask=offs_n < R, other=0.0)
        idx = b_idx * (r64 * r64) + offs_m[:, None] * r64 + offs_n[None, :]
        a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        tl.store(a_ptr + idx, (a * (sm[:, None] * sn[None, :])).to(a_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["R", "C", "n_tiles_c"])
    def _muon_aol_apply_X_3d_kernel(
        x_ptr,
        s_ptr,
        R,
        C,
        n_tiles_c,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """In-place left row rescaling: X[b, i, j] *= s[b, i]."""
        pid = tl.program_id(0)
        b_idx = tl.program_id(1).to(tl.int64)
        tm = pid // n_tiles_c
        tn = pid % n_tiles_c
        offs_m = (tm * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (tn * BN + tl.arange(0, BN)).to(tl.int64)
        mask = (offs_m[:, None] < R) & (offs_n[None, :] < C)
        r64 = R.to(tl.int64)
        c64 = C.to(tl.int64)
        sm = tl.load(s_ptr + b_idx * r64 + offs_m, mask=offs_m < R, other=0.0)
        idx = b_idx * (r64 * c64) + offs_m[:, None] * c64 + offs_n[None, :]
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        tl.store(x_ptr + idx, (x * sm[:, None]).to(x_ptr.dtype.element_ty), mask=mask)


def _apply_aol_precondition_3d(
    X: torch.Tensor,
    A: torch.Tensor,
    eps: float,
) -> None:
    """In-place Gershgorin AOL rescaling of (X [B,R,C], A=X@X^T [B,R,R]) with ZERO extra GEMMs."""
    B, R, C = X.shape
    if _HAS_TRITON and _muon_triton_enabled() and X.is_cuda and X.is_contiguous() and A.is_contiguous():
        s = torch.empty((B, R), device=X.device, dtype=torch.float32)
        bm, bn = 64, 64
        nt_r = triton.cdiv(R, bm)
        nt_c = triton.cdiv(C, bn)
        with torch.cuda.device(X.device):
            _muon_aol_row_scale_3d_kernel[(R, B)](
                A, s, R, float(eps), BLOCK=256, num_warps=4,
            )
            _muon_aol_apply_A_3d_kernel[(nt_r * nt_r, B)](
                A, s, R, nt_r, BM=bm, BN=bn, num_warps=4,
            )
            _muon_aol_apply_X_3d_kernel[(nt_r * nt_c, B)](
                X, s, R, C, nt_c, BM=bm, BN=bn, num_warps=4,
            )
        _MUON_TRITON_STATS["aol_triton_hits"] += 1
    else:
        s = torch.rsqrt(A.float().abs().sum(dim=-1) + float(eps))
        A.copy_((A.float() * s.unsqueeze(-1) * s.unsqueeze(-2)).to(A.dtype))
        X.copy_((X.float() * s.unsqueeze(-1)).to(X.dtype))


def _triton_prepare_ns5_3d(
    G: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, bool] | None:
    """Fused cast + optional 2D coalesced transpose + Frobenius normalize for [B, M, N] on CUDA."""
    if not _muon_triton_enabled():
        _record_muon_fallback("env_disabled:MUON_TRITON_FUSED=0")
        return None
    if not (_HAS_TRITON and G.is_cuda and G.is_contiguous()):
        _record_muon_fallback(
            f"unsupported_tensor:triton={_HAS_TRITON},cuda={G.is_cuda},contig={G.is_contiguous()}"
        )
        return None
    B, M, N = G.shape
    if B <= 0 or M <= 0 or N <= 0:
        _record_muon_fallback(f"empty_shape:{tuple(G.shape)}")
        return None
    ns_dtype = _muon_ns_torch_dtype(G.device)
    transposed = M > N
    out_shape = (B, N, M) if transposed else (B, M, N)
    X = torch.empty(out_shape, device=G.device, dtype=ns_dtype)
    bm, bn = 64, 64
    nt_m = triton.cdiv(M, bm)
    nt_n = triton.cdiv(N, bn)
    n_tiles = nt_m * nt_n
    partial_sq = torch.empty((B, n_tiles), device=G.device, dtype=torch.float32)
    inv_norm = torch.empty((B,), device=G.device, dtype=torch.float32)
    with torch.cuda.device(G.device):
        _muon_cast_transpose_sqnorm_3d_kernel[(n_tiles, B)](
            G,
            X,
            partial_sq,
            M,
            N,
            nt_n,
            n_tiles,
            BM=bm,
            BN=bn,
            TRANSPOSE=transposed,
            num_warps=4,
        )
        _muon_finalize_inv_norm_kernel[(B,)](
            partial_sq,
            inv_norm,
            n_tiles,
            float(eps),
            BLOCK=1024,
            num_warps=4,
        )
        numel = M * N
        _muon_scale_inplace_3d_kernel[(triton.cdiv(numel, 1024), B)](
            X,
            inv_norm,
            numel,
            BLOCK=1024,
            num_warps=4,
        )
    _MUON_TRITON_STATS["fused_prep_hits"] += 1
    return X, transposed


def _run_ns5_iterations_2d(
    X: torch.Tensor,
    n_steps: int,
    eps: float = 1e-7,
    *,
    plan: tuple[str, tuple[tuple[float, float, float], ...], bool] | None = None,
    record_stats: bool = True,
) -> torch.Tensor:
    """Run quintic orthogonalization (NS5 / Polar Express / Turbo-Muon AOL) on 2D X [r, c]."""
    algo, coeffs, use_aol = resolve_muon_ns_plan(n_steps) if plan is None else plan
    is_compiling = torch.compiler.is_compiling() if hasattr(torch, "compiler") else False
    if record_stats and not is_compiling:
        if algo == "ns5":
            _MUON_TRITON_STATS["ns5_calls"] += 1
        elif algo == "polar_express":
            _MUON_TRITON_STATS["polar_express_calls"] += 1
        else:
            _MUON_TRITON_STATS["turbo_aol_calls"] += 1

    if not coeffs:
        return X

    if X.is_cuda and not is_compiling:
        m = X.shape[0]
        A = torch.empty((m, m), device=X.device, dtype=X.dtype)
        B_mat = torch.empty((m, m), device=X.device, dtype=X.dtype)
        X_next = torch.empty_like(X)
        for step_idx, (a, b, c) in enumerate(coeffs):
            if step_idx == 0 and use_aol:
                torch.mm(X, X.T, out=A)
                _apply_aol_precondition_3d(X.unsqueeze(0), A.unsqueeze(0), eps)
            else:
                torch.mm(X, X.T, out=A)
            torch.addmm(A, A, A, beta=b, alpha=c, out=B_mat)
            torch.addmm(X, B_mat, X, beta=a, alpha=1.0, out=X_next)
            X, X_next = X_next, X
    else:
        for step_idx, (a, b, c) in enumerate(coeffs):
            A = X @ X.T
            if step_idx == 0 and use_aol:
                s = torch.rsqrt(A.float().abs().sum(dim=-1) + float(eps))
                A = (A.float() * s.unsqueeze(-1) * s.unsqueeze(-2)).to(X.dtype)
                X = (X.float() * s.unsqueeze(-1)).to(X.dtype)
            B_mat = torch.addmm(A, A, A, beta=b, alpha=c)
            X = torch.addmm(X, B_mat, X, beta=a, alpha=1.0)
    return X


def _zeropower_via_newtonschulz5_impl(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    out_dtype: torch.dtype | None = None,
    plan: tuple[str, tuple[tuple[float, float, float], ...], bool] | None = None,
) -> torch.Tensor:
    """Approximate matrix orthogonalization used by Muon (2D input)."""
    target_dtype = G.dtype if out_dtype is None else out_dtype
    n_steps = int(steps)
    is_compiling = torch.compiler.is_compiling() if hasattr(torch, "compiler") else False
    prepared = None
    if G.is_cuda and not is_compiling:
        g_c = G if G.is_contiguous() else G.contiguous()
        prepared = _triton_prepare_ns5_3d(g_c.unsqueeze(0), eps)
    if prepared is not None:
        X_3d, transposed = prepared
        X = _run_ns5_iterations_2d(X_3d[0], n_steps, eps=eps, plan=plan, record_stats=(plan is None))
    else:
        X = _muon_ns_cast_input(G)
        transposed = False
        if X.shape[0] > X.shape[1]:
            X = X.T
            transposed = True
        norm = X.float().norm()
        X = (X.float() / (norm + eps)).to(dtype=X.dtype).contiguous()
        X = _run_ns5_iterations_2d(X, n_steps, eps=eps, plan=plan, record_stats=(plan is None))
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
    if _zeropower_via_newtonschulz5_compiled is not None and G.is_cuda and not _muon_triton_enabled():
        plan = resolve_muon_ns_plan(int(steps))
        algo = plan[0]
        if algo == "ns5":
            _MUON_TRITON_STATS["ns5_calls"] += 1
        elif algo == "polar_express":
            _MUON_TRITON_STATS["polar_express_calls"] += 1
        else:
            _MUON_TRITON_STATS["turbo_aol_calls"] += 1
        return _zeropower_via_newtonschulz5_compiled(
            G, steps=steps, eps=eps, out_dtype=out_dtype, plan=plan
        )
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
    if G.shape[0] == 1:
        return zeropower_via_newtonschulz5(G[0], steps=steps, eps=eps, out_dtype=out_dtype).unsqueeze(0)
    target_dtype = G.dtype if out_dtype is None else out_dtype
    n_steps = int(steps)
    prepared = None
    if G.is_cuda:
        g_c = G if G.is_contiguous() else G.contiguous()
        prepared = _triton_prepare_ns5_3d(g_c, eps)
    if prepared is not None:
        X, transposed = prepared
    else:
        X = _muon_ns_cast_input(G)
        transposed = False
        if X.shape[-2] > X.shape[-1]:
            X = X.transpose(-2, -1)
            transposed = True
        norm = torch.linalg.vector_norm(X.float(), dim=(-2, -1), keepdim=True)
        X = (X.float() / (norm + eps)).to(dtype=X.dtype).contiguous()
    algo, coeffs, use_aol = resolve_muon_ns_plan(n_steps)
    if algo == "ns5":
        _MUON_TRITON_STATS["ns5_calls"] += 1
    elif algo == "polar_express":
        _MUON_TRITON_STATS["polar_express_calls"] += 1
    else:
        _MUON_TRITON_STATS["turbo_aol_calls"] += 1

    if coeffs and X.is_cuda:
        bsz, m, _ = X.shape
        A = torch.empty((bsz, m, m), device=X.device, dtype=X.dtype)
        B_mat = torch.empty((bsz, m, m), device=X.device, dtype=X.dtype)
        X_next = torch.empty_like(X)
        for step_idx, (a, b, c) in enumerate(coeffs):
            torch.bmm(X, X.transpose(1, 2), out=A)
            if step_idx == 0 and use_aol:
                _apply_aol_precondition_3d(X, A, eps)
            torch.baddbmm(A, A, A, beta=b, alpha=c, out=B_mat)
            torch.baddbmm(X, B_mat, X, beta=a, alpha=1.0, out=X_next)
            X, X_next = X_next, X
    else:
        for step_idx, (a, b, c) in enumerate(coeffs):
            A = torch.bmm(X, X.transpose(1, 2))
            if step_idx == 0 and use_aol:
                s = torch.rsqrt(A.float().abs().sum(dim=-1) + float(eps))
                A = (A.float() * s.unsqueeze(-1) * s.unsqueeze(-2)).to(X.dtype)
                X = (X.float() * s.unsqueeze(-1)).to(X.dtype)
            B_mat = torch.baddbmm(A, A, A, beta=b, alpha=c)
            X = torch.baddbmm(X, B_mat, X, beta=a, alpha=1.0)
    if transposed:
        X = X.transpose(-2, -1)
    return X if X.dtype == target_dtype else X.to(dtype=target_dtype)


@torch.no_grad()
def fused_muon_step_2d(
    parameter: torch.Tensor,
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    *,
    lr: float,
    momentum: float,
    weight_decay: float = 0.0,
    nesterov: bool = True,
    steps: int = 5,
    eps: float = 1e-7,
) -> bool:
    """End-to-end fused 2D Muon update (Triton pre-NS5 + cuBLAS NS5 + Triton post-NS5 update).

    Replaces 7-8 pre-NS5 elementwise/copy/norm/transpose passes with 3 lightweight Triton
    launches and fuses optional weight decay + coalesced transposed parameter update after NS5.
    Updates ``momentum_buffer`` and ``parameter`` in-place. Returns True when Triton fast path ran.
    """
    if not _muon_triton_enabled():
        _record_muon_fallback("env_disabled:MUON_TRITON_FUSED=0")
        return False
    if not (
        _HAS_TRITON
        and parameter.is_cuda
        and grad.is_cuda
        and momentum_buffer.is_cuda
        and parameter.ndim == 2
        and grad.shape == parameter.shape
        and momentum_buffer.shape == parameter.shape
        and parameter.is_contiguous()
        and grad.is_contiguous()
        and momentum_buffer.is_contiguous()
    ):
        _record_muon_fallback(
            f"unsupported_step_2d:triton={_HAS_TRITON},cuda={parameter.is_cuda},"
            f"shape={tuple(parameter.shape)},contig=({parameter.is_contiguous()},{grad.is_contiguous()},{momentum_buffer.is_contiguous()})"
        )
        return False

    M, N = parameter.shape
    if M <= 0 or N <= 0:
        _record_muon_fallback(f"empty_shape:{tuple(parameter.shape)}")
        return False

    ns_dtype = _muon_ns_torch_dtype(parameter.device)
    transposed = M > N
    x_shape = (N, M) if transposed else (M, N)
    X = torch.empty(x_shape, device=parameter.device, dtype=ns_dtype)

    bm, bn = 64, 64
    nt_m = triton.cdiv(M, bm)
    nt_n = triton.cdiv(N, bn)
    n_tiles = nt_m * nt_n
    partial_sq = torch.empty((n_tiles,), device=parameter.device, dtype=torch.float32)
    inv_norm = torch.empty((1,), device=parameter.device, dtype=torch.float32)

    with torch.cuda.device(parameter.device):
        _muon_momentum_nesterov_prep_2d_kernel[(n_tiles,)](
            grad,
            momentum_buffer,
            X,
            partial_sq,
            M,
            N,
            nt_n,
            float(momentum),
            BM=bm,
            BN=bn,
            NESTEROV=bool(nesterov),
            TRANSPOSE=transposed,
            num_warps=4,
        )
        _muon_finalize_inv_norm_kernel[(1,)](
            partial_sq,
            inv_norm,
            n_tiles,
            float(eps),
            BLOCK=1024,
            num_warps=4,
        )
        numel = M * N
        _muon_scale_inplace_3d_kernel[(triton.cdiv(numel, 1024), 1)](
            X,
            inv_norm,
            numel,
            BLOCK=1024,
            num_warps=4,
        )

    X = _run_ns5_iterations_2d(X, int(steps), eps=eps)

    aspect = max(1.0, M / max(1, N)) ** 0.5
    step_alpha = -float(lr) * aspect
    has_wd = float(weight_decay) != 0.0
    wd_mul = 1.0 - float(lr) * float(weight_decay)

    with torch.cuda.device(parameter.device):
        _muon_param_update_2d_kernel[(n_tiles,)](
            parameter,
            X,
            M,
            N,
            nt_n,
            float(wd_mul),
            float(step_alpha),
            BM=bm,
            BN=bn,
            TRANSPOSE=transposed,
            HAS_WD=has_wd,
            num_warps=4,
        )

    _MUON_TRITON_STATS["fused_step_2d_hits"] += 1
    _MUON_TRITON_STATS["fused_prep_hits"] += 1
    _MUON_TRITON_STATS["fused_update_hits"] += 1
    return True
