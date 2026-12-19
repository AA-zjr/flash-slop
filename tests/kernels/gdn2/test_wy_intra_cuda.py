"""Phase 1 M1a Pure CUDA Fused WY + Intra-Gate Backward & Bug 1/2/3 Tests.

Covers:
  - L0 CPU: `can_use_cuda_wy_intra_bwd` & `can_skip_v_new_for_cuda_wy_intra` disabled,
    `auto` yielding to `GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1`, and CPU fail-closed.
  - L1 GPU (M1a): direct `run_cuda_wy_intra_gate_bwd` and end-to-end `chunk_gdn2_bwd`
    parity against an independent pure-PyTorch FP32 recurrent autograd oracle across
    `K in (32, 64)`, `V in (64, 128)`, `T in (17, 64, 197, 256, 512)`, `B in (1, 2)`,
    `has_bias in (False, True)`, `lower_bound in (-5.0, None)`, all 4
    `(fuse_bw_sigmoid, fuse_w_sigmoid)` combinations, and `A_log/dt_bias in (fp32, bf16)`
    under realistic mixed strong/weak decay distributions.
  - L1 GPU fail-closed & counters: `wy_intra_bwd_hits`, `wy_intra_cuda_fused_hits`,
    `wy_intra_bwd_fallback_hits == 0`, fail-closed `RuntimeError` on `K=128` and
    `state_v_first=True`, and `cuobjdump` resource audit (`LOCAL==0, STACK==0, SHARED<=48 KiB`).
  - L2 GPU Bug 1: `GDN2Attention` with `recompute_lowrank_gates=True` skips `v_new`
    (`save_v_new=False`, returned `v_new is None`) when CUDA WY+intra is active while
    matching Triton reference gradients.
  - L1/L2 GPU Bug 2: `chunk_gdn2_bwd` with `disable_recompute=False` (`T=256` and ragged
    `T=197`) compacts `g -> g_last` (`bwd_core_recomp_g_compact_hits > 0`,
    `bwd_g_last_only_hits > 0`, `wy_intra_cuda_fused_hits > 0`) with full FP32 parity.
  - L1 GPU Bug 3: on Blackwell (`major >= 12`), `chunk_gated_delta_rule_fwd_h` routes
    `K=64, V=128` to the 4-warp kernel (`blackwell_fwd_h_4warp_hits > 0`) and leaves
    KDA `K=128` untouched (`blackwell_fwd_h_4warp_hits == 0`), matching FP32 oracle.
"""

from __future__ import annotations

from contextlib import contextmanager
import os

import pytest
import torch
import torch.nn.functional as F

from tests.helpers import (
    assert_grad_parity,
    assert_parity,
    compute_parity_metrics,
    poison_cuda_allocator,
    require_cuda,
    require_triton,
)


@contextmanager
def _temp_env(overrides: dict[str, str | None]):
    prev = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_realistic_gdn2_inputs(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    *,
    device: torch.device,
    has_bias: bool,
    lower_bound: float | None,
    fuse_b: bool,
    fuse_w: bool,
    b_scale: float,
    param_dtype: torch.dtype,
    seed: int,
) -> dict[str, torch.Tensor | None]:
    """Generate realistic mixed-decay GDN-2 inputs (Rule 5: ~70% strong, ~30% weak decay heads)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # L2-normalized q and k (matching real post-ShortConv+L2Norm GDN-2 inputs)
    q_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    k_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    q = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k = (k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    v = (torch.randn((B, T, H, V), device=device, generator=gen, dtype=torch.float32) * 0.4).to(
        torch.bfloat16
    )

    # Realistic mixed decay heads: first ~70% strong decay, remaining ~30% weak decay
    n_weak = max(1, round(H * 0.3))
    n_strong = max(1, H - n_weak)
    a_log_vals = torch.empty((H,), device=device, dtype=torch.float32)
    g_org_f32 = torch.empty((B, T, H, K), device=device, dtype=torch.float32)

    if lower_bound is not None:
        a_log_vals[:n_strong] = torch.linspace(0.65, 1.2, n_strong, device=device)
        a_log_vals[n_strong:] = torch.linspace(-0.85, -0.25, H - n_strong, device=device)
        g_org_f32[:, :, :n_strong, :] = (
            torch.randn((B, T, n_strong, K), device=device, generator=gen, dtype=torch.float32) * 0.6
            - 0.35
        )
        g_org_f32[:, :, n_strong:, :] = (
            torch.randn((B, T, H - n_strong, K), device=device, generator=gen, dtype=torch.float32) * 0.5
            - 2.6
        )
    else:
        a_log_vals[:n_strong] = torch.linspace(0.35, 1.0, n_strong, device=device)
        a_log_vals[n_strong:] = torch.linspace(-1.4, -0.75, H - n_strong, device=device)
        g_org_f32[:, :, :n_strong, :] = (
            torch.randn((B, T, n_strong, K), device=device, generator=gen, dtype=torch.float32) * 0.5
            - 0.7
        )
        g_org_f32[:, :, n_strong:, :] = (
            torch.randn((B, T, H - n_strong, K), device=device, generator=gen, dtype=torch.float32) * 0.4
            - 2.2
        )

    A_log = a_log_vals.to(param_dtype).contiguous()
    if has_bias:
        dt_bias = (
            torch.randn((H * K,), device=device, generator=gen, dtype=torch.float32) * 0.35 - 0.15
        ).to(param_dtype).contiguous()
    else:
        dt_bias = None
    g_org = g_org_f32.to(torch.bfloat16).contiguous()

    b_logits = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32) * 0.7 - 0.5
    w_logits = torch.randn((B, T, H, V), device=device, generator=gen, dtype=torch.float32) * 0.75
    b = (
        b_logits.to(torch.bfloat16)
        if fuse_b
        else (torch.sigmoid(b_logits) * float(b_scale)).to(torch.bfloat16)
    ).contiguous()
    w_gate = (
        w_logits.to(torch.bfloat16) if fuse_w else torch.sigmoid(w_logits).to(torch.bfloat16)
    ).contiguous()

    h0 = (torch.randn((B, H, K, V), device=device, generator=gen, dtype=torch.float32) * 0.2).contiguous()
    do = (torch.randn((B, T, H, V), device=device, generator=gen, dtype=torch.float32) * 0.35).to(
        torch.bfloat16
    ).contiguous()
    dht = (torch.randn((B, H, K, V), device=device, generator=gen, dtype=torch.float32) * 0.25).contiguous()

    return {
        "q": q,
        "k": k,
        "v": v,
        "b": b,
        "w_gate": w_gate,
        "g_org": g_org,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "h0": h0,
        "do": do,
        "dht": dht,
    }


def _golden_gdn2_recurrent_autograd_fp32(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    g_org: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    scale: float,
    lower_bound: float | None,
    b_scale: float,
    fuse_b: bool,
    fuse_w: bool,
) -> dict[str, torch.Tensor | None]:
    """100% independent pure-PyTorch FP32 recurrent GDN-2 forward + autograd backward oracle."""
    B, T, H, K = q.shape
    V = v.shape[-1]

    qf = q.detach().float().requires_grad_(True)
    kf = k.detach().float().requires_grad_(True)
    vf = v.detach().float().requires_grad_(True)
    bf = b.detach().float().requires_grad_(True)
    wf = w_gate.detach().float().requires_grad_(True)
    gf = g_org.detach().float().requires_grad_(True)
    Af = A_log.detach().float().requires_grad_(True)
    dtf = dt_bias.detach().float().requires_grad_(True) if dt_bias is not None else None
    h0f = (
        initial_state.detach().float().requires_grad_(True)
        if initial_state is not None
        else torch.zeros((B, H, K, V), device=q.device, dtype=torch.float32, requires_grad=True)
    )

    gs = gf if dtf is None else (gf + dtf.view(1, 1, H, K))
    a_exp = Af.view(1, 1, H, 1).exp()
    if lower_bound is not None:
        g_step = float(lower_bound) * torch.sigmoid(a_exp * gs)
    else:
        g_step = -a_exp * F.softplus(gs)

    b_act = torch.sigmoid(bf) * float(b_scale) if fuse_b else bf
    w_act = torch.sigmoid(wf) if fuse_w else wf

    state = h0f
    outs = []
    q_scaled = qf * float(scale)
    for t in range(T):
        q_t = q_scaled[:, t]
        k_t = kf[:, t]
        v_t = vf[:, t]
        g_t = g_step[:, t]
        b_t = b_act[:, t]
        w_t = w_act[:, t]
        state = state * g_t.exp().unsqueeze(-1)
        erase = torch.einsum("bhk,bhkv->bhv", b_t * k_t, state)
        state = state + k_t.unsqueeze(-1) * (w_t * v_t - erase).unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", q_t, state))

    o = torch.stack(outs, dim=1)
    ht = state
    loss = (o * do.detach().float()).sum()
    if dht is not None:
        loss = loss + (ht * dht.detach().float()).sum()

    grad_targets = [qf, kf, vf, bf, wf, gf, h0f, Af]
    if dtf is not None:
        grad_targets.append(dtf)
    grads = torch.autograd.grad(loss, grad_targets)
    return {
        "o": o.detach(),
        "ht": ht.detach(),
        "dq": grads[0].detach(),
        "dk": grads[1].detach(),
        "dv": grads[2].detach(),
        "db": grads[3].detach(),
        "dw": grads[4].detach(),
        "dg": grads[5].detach(),
        "dh0": grads[6].detach() if initial_state is not None else None,
        "dA_log": grads[7].detach().view_as(A_log),
        "dt_bias": grads[8].detach().view_as(dt_bias) if dtf is not None and dt_bias is not None else None,
    }


def _make_realistic_delta_h_inputs(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    *,
    device: torch.device,
    gk_is_last_only: bool,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic WY-consistent contractive inputs (kg, w_wy, u_wy, gk, h0) for chunk_delta_h.

    Matches real GDN-2 training distribution (Rule 5): L2-normalized keys, mixed ~75% strong / ~25%
    weak per-step log2 decays, and exact chunkwise WY factorization ``A_kk = (I + strict_tril(M))^-1``
    so the inter-chunk state transition remains contractive (``|h| ~ O(1)`` instead of exploding).
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    k_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    k_unit = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
    groups = HV // H
    k_hv = k_unit.repeat_interleave(groups, dim=2) if groups > 1 else k_unit

    n_strong = max(1, (HV * 3) // 4)
    g_step = torch.empty((B, T, HV, K), device=device, dtype=torch.float32)
    g_step[:, :, :n_strong, :] = (
        -torch.rand((B, T, n_strong, K), device=device, generator=gen, dtype=torch.float32) * 0.06 - 0.02
    )
    g_step[:, :, n_strong:, :] = (
        -torch.rand((B, T, HV - n_strong, K), device=device, generator=gen, dtype=torch.float32) * 0.012 - 0.002
    )

    beta = torch.sigmoid(
        torch.randn((B, T, HV, K), device=device, generator=gen, dtype=torch.float32) * 0.7 - 0.5
    ) * 1.5
    v_in = torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.35

    NT = (T + 63) // 64
    gk_full = torch.empty_like(g_step)
    gk_last_chunks: list[torch.Tensor] = []
    kg_chunks: list[torch.Tensor] = []
    w_chunks: list[torch.Tensor] = []
    u_chunks: list[torch.Tensor] = []

    for c in range(NT):
        t0 = c * 64
        t1 = min(T, t0 + 64)
        L = t1 - t0
        gc = g_step[:, t0:t1].cumsum(dim=1)
        gk_full[:, t0:t1] = gc
        g_end = gc[:, -1]
        gk_last_chunks.append(g_end)

        kc = k_hv[:, t0:t1]
        bc = beta[:, t0:t1]
        g_diff = (gc.unsqueeze(2) - gc.unsqueeze(1)).clamp(max=0.0)
        strict_tril = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool), diagonal=-1).view(1, 1, L, L)
        M = torch.einsum("bihk,bijhk,bjhk->bhij", kc * bc, torch.exp2(g_diff), kc)
        M = M.masked_fill(~strict_tril, 0.0)
        eye = torch.eye(L, device=device, dtype=torch.float32).view(1, 1, L, L)
        Akk = torch.linalg.solve_triangular(eye + M, eye.expand_as(M), upper=False)

        w_c = torch.einsum("bhij,bjhk->bihk", Akk, kc * bc * torch.exp2(gc))
        u_c = torch.einsum("bhij,bjhv->bihv", Akk, v_in[:, t0:t1])
        kg_c = k_unit[:, t0:t1] * torch.exp2(g_end[:, :H].unsqueeze(1) - gc[:, :, :H])
        w_chunks.append(w_c)
        u_chunks.append(u_c)
        kg_chunks.append(kg_c)

    k_bf = torch.cat(kg_chunks, dim=1).to(torch.bfloat16).contiguous()
    w_bf = torch.cat(w_chunks, dim=1).to(torch.bfloat16).contiguous()
    u_bf = torch.cat(u_chunks, dim=1).to(torch.bfloat16).contiguous()
    gk_out = (torch.stack(gk_last_chunks, dim=1) if gk_is_last_only else gk_full).contiguous()
    h0 = (torch.randn((B, HV, K, V), device=device, generator=gen, dtype=torch.float32) * 0.2).contiguous()
    return k_bf, w_bf, u_bf, gk_out, h0


def _golden_chunk_delta_h_fp32(
    *,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    chunk_size: int = 64,
    gk_is_last_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch FP32 chunked delta-rule state recurrence (log2 gk)."""
    B, T, H, K = k.shape
    HV, V = u.shape[2], u.shape[3]
    groups = HV // H
    NT = (T + chunk_size - 1) // chunk_size

    kf = k.float().repeat_interleave(groups, dim=2) if groups > 1 else k.float()
    wf = w.float()
    uf = u.float()
    gkf = gk.float()

    state = (
        torch.zeros((B, HV, K, V), device=k.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.float().clone()
    )
    h_chunks = []
    v_new_chunks = []
    for c in range(NT):
        t0 = c * chunk_size
        t1 = min(T, t0 + chunk_size)
        h_chunks.append(state.clone())
        v_new_c = uf[:, t0:t1] - torch.einsum("blhk,bhkv->blhv", wf[:, t0:t1], state)
        v_new_chunks.append(v_new_c)
        gk_last_c = gkf[:, c] if gk_is_last_only else gkf[:, t1 - 1]
        state = state * torch.exp2(gk_last_c).unsqueeze(-1) + torch.einsum(
            "blhk,blhv->bhkv", kf[:, t0:t1], v_new_c
        )
    return torch.stack(h_chunks, dim=1), torch.cat(v_new_chunks, dim=1), state


@pytest.mark.cpu
def test_cuda_wy_intra_yielding_and_eligibility_cpu() -> None:
    """L0 CPU: verify wy_intra disabled, auto yielding to TileLang, and CPU fail-closed."""
    from speed.gdn2 import cuda_kernels as mod

    clean_env = {
        "GDN2_CUDA_WY_INTRA_BWD": None,
        "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": None,
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": None,
        "GDN2_BWD_FACTORED_WY": "1",
        "GDN2_FUSED_BWD_INTRA_GATE": "1",
        "GDN2_BWD_FUSE_DAV": "1",
        "GDN2_BWD_INTERMEDIATE_BF16": "1",
        "GDN2_BWD_DA_BF16": "1",
    }
    B, T, H, K, V, BT = 1, 64, 4, 64, 128, 64
    q = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    v = torch.randn((B, T, H, V), dtype=torch.bfloat16)
    b = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    w_gate = torch.randn((B, T, H, V), dtype=torch.bfloat16)
    g_org = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    Akk = torch.randn((B, T, H, BT), dtype=torch.bfloat16)
    h = torch.randn((B, 1, H, K, V), dtype=torch.bfloat16)
    do = torch.randn((B, T, H, V), dtype=torch.bfloat16)
    dh = torch.randn_like(h)
    dv = torch.randn_like(v)
    A_log = torch.randn((H,), dtype=torch.float32)
    dt_bias = torch.randn((H * K,), dtype=torch.float32)

    can_kwargs = dict(
        q=q,
        k=k,
        v=v,
        b=b,
        w_gate=w_gate,
        g_org=g_org,
        Akk=Akk,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=None,
        BT=BT,
        K=K,
        V=V,
        state_v_first=False,
        safe_gate=True,
        inter_dtype=torch.bfloat16,
        dA_dtype=torch.bfloat16,
    )
    skip_kwargs = dict(
        q=q,
        k=k,
        v=v,
        b=b,
        w_gate=w_gate,
        g_org=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=None,
        BT=BT,
        K=K,
        V=V,
        state_v_first=False,
        safe_gate=True,
        use_gate_in_kernel=True,
        cp_context=None,
    )

    with _temp_env({**clean_env, "GDN2_CUDA_WY_INTRA_BWD": "0"}):
        ok, reason = mod.can_use_cuda_wy_intra_bwd(**can_kwargs)
        assert not ok and reason == "disabled"
        assert mod.can_skip_v_new_for_cuda_wy_intra(**skip_kwargs) is False

    with _temp_env(
        {
            **clean_env,
            "GDN2_CUDA_WY_INTRA_BWD": "auto",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "1",
        }
    ):
        ok, reason = mod.can_use_cuda_wy_intra_bwd(**can_kwargs)
        assert not ok and reason == "yielded_to_require_tilelang"
        assert mod.can_skip_v_new_for_cuda_wy_intra(**skip_kwargs) is False

    with _temp_env(
        {
            **clean_env,
            "GDN2_CUDA_WY_INTRA_BWD": "1",
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "1",
        }
    ):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_WY_INTRA_BWD=1"):
            mod.can_use_cuda_wy_intra_bwd(**can_kwargs)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,B,T,H,K,V,has_bias,lower_bound,fuse_b,fuse_w,b_scale,param_dtype",
    [
        ("K64_V128_T17_lb_b1_sig11_fp32", 1, 17, 4, 64, 128, True, -5.0, True, True, 2.0, torch.float32),
        ("K64_V128_T64_nolb_b0_sig00_bf16", 2, 64, 4, 64, 128, False, None, False, False, 1.0, torch.bfloat16),
        ("K64_V128_T197_lb_b1_sig01_fp32", 2, 197, 4, 64, 128, True, -5.0, False, True, 1.0, torch.float32),
        ("K64_V64_T256_lb_b1_sig10_bf16", 1, 256, 4, 64, 64, True, -5.0, True, False, 2.0, torch.bfloat16),
        ("K32_V64_T197_nolb_b1_sig11_fp32", 2, 197, 4, 32, 64, True, None, True, True, 2.0, torch.float32),
        ("K32_V128_T256_lb_b0_sig11_bf16", 1, 256, 4, 32, 128, False, -5.0, True, True, 1.0, torch.bfloat16),
        ("K64_V128_T512_lb_b1_sig11_fp32", 1, 512, 4, 64, 128, True, -5.0, True, True, 2.0, torch.float32),
    ],
)
def test_cuda_wy_intra_gate_bwd_direct_and_chunk_bwd_parity_gpu(
    tag: str,
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    has_bias: bool,
    lower_bound: float | None,
    fuse_b: bool,
    fuse_w: bool,
    b_scale: float,
    param_dtype: torch.dtype,
) -> None:
    """L1 parity of run_cuda_wy_intra_gate_bwd & chunk_gdn2_bwd vs independent FP32 recurrent oracle."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd, get_gdn2_bwd_stats
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats, run_cuda_wy_intra_gate_bwd

    poison_cuda_allocator(device)
    scale = K ** -0.5
    inp = _make_realistic_gdn2_inputs(
        B,
        T,
        H,
        K,
        V,
        device=device,
        has_bias=has_bias,
        lower_bound=lower_bound,
        fuse_b=fuse_b,
        fuse_w=fuse_w,
        b_scale=b_scale,
        param_dtype=param_dtype,
        seed=4100 + B * 31 + T * 7 + K * 3 + V + int(fuse_b) * 2 + int(fuse_w),
    )
    q = inp["q"]
    k = inp["k"]
    v = inp["v"]
    b = inp["b"]
    w_gate = inp["w_gate"]
    g_org = inp["g_org"]
    A_log = inp["A_log"]
    dt_bias = inp["dt_bias"]
    h0 = inp["h0"]
    do = inp["do"]
    dht = inp["dht"]
    assert q is not None and k is not None and v is not None and b is not None
    assert w_gate is not None and g_org is not None and A_log is not None
    assert h0 is not None and do is not None and dht is not None

    ref = _golden_gdn2_recurrent_autograd_fp32(
        q=q,
        k=k,
        v=v,
        b=b,
        w_gate=w_gate,
        g_org=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=h0,
        do=do,
        dht=dht,
        scale=scale,
        lower_bound=lower_bound,
        b_scale=b_scale,
        fuse_b=fuse_b,
        fuse_w=fuse_w,
    )

    cuda_env = {
        "GDN2_CUDA_WY_INTRA_BWD": "1",
        "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "1",
        "GDN2_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_BWD_FACTORED_WY": "1",
        "GDN2_FUSED_BWD_INTRA_GATE": "1",
        "GDN2_BWD_FUSE_DAV": "1",
        "GDN2_BWD_INTERMEDIATE_BF16": "1",
        "GDN2_BWD_DA_BF16": "1",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }

    with _temp_env(cuda_env):
        o, ht, g_fwd, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = chunk_gdn2_fwd(
            q=q,
            k=k,
            v=v,
            g=g_org,
            b=b,
            w_gate=w_gate,
            scale=scale,
            initial_state=h0,
            output_final_state=True,
            chunk_size=64,
            safe_gate=True,
            lower_bound=lower_bound,
            use_gate_in_kernel=True,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=True,
            use_bw_sigmoid_in_kernel=fuse_b,
            use_w_sigmoid_in_kernel=fuse_w,
            b_scale=b_scale,
        )

        # 1. End-to-end chunk_gdn2_bwd with strict fail-closed counters
        get_gdn2_cuda_stats(reset=True)
        get_gdn2_bwd_stats(reset=True)
        dq_cu, dk_cu, dv_cu, db_cu, dw_cu, dg_cu, dh0_cu, dA_cu, dbias_cu = chunk_gdn2_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            w_gate=w_gate,
            Aqk=Aqk,
            Akk=Akk,
            scale=scale,
            initial_state=init_s,
            do=do,
            dht=dht,
            g=g_fwd,
            g_org=g_org,
            chunk_size=64,
            safe_gate=True,
            lower_bound=lower_bound,
            use_gate_in_kernel=True,
            A_log=A_log,
            dt_bias=dt_bias,
            w_wy=w_wy,
            u_wy=u_wy,
            qg=qg,
            kg=kg,
            v_new=None,
            h=h,
            disable_recompute=True,
            use_bw_sigmoid_in_kernel=fuse_b,
            use_w_sigmoid_in_kernel=fuse_w,
            b_scale=b_scale,
        )
        cu_st = get_gdn2_cuda_stats()
        bwd_st = get_gdn2_bwd_stats()

        assert cu_st["wy_intra_bwd_hits"] == 1, f"{tag}: expected wy_intra_bwd_hits==1, got {cu_st}"
        assert cu_st["wy_intra_bwd_fallback_hits"] == 0, f"{tag}: unexpected CUDA fallback: {cu_st}"
        assert bwd_st["wy_intra_cuda_fused_hits"] == 1, f"{tag}: expected wy_intra_cuda_fused_hits==1, got {bwd_st}"
        assert bwd_st["wy_intra_cuda_fused_fallbacks"] == 0, f"{tag}: unexpected bwd fallback: {bwd_st}"

        # 2. Direct standalone run_cuda_wy_intra_gate_bwd call with bwd_dhu outputs
        dh_dir, _, dv_inter = chunk_gated_delta_rule_bwd_dhu(
            q=qg,
            k=kg,
            w=w_wy,
            gk=g_fwd,
            h0=init_s,
            dht=dht,
            do=do,
            dv=None,
            A=Aqk,
            scale=scale,
            chunk_size=64,
            state_v_first=False,
        )
        dv_dir, dw_dir, dq_dir, dk_dir, db_dir, dg_dir, dA_dir, dbias_dir = run_cuda_wy_intra_gate_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            w_gate=w_gate,
            g_org=g_org,
            Akk=Akk,
            h=h,
            do=do,
            dh=dh_dir,
            dv=dv_inter,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            lower_bound=lower_bound,
            b_scale=b_scale,
            fuse_bw_sigmoid=fuse_b,
            fuse_w_sigmoid=fuse_w,
        )

    # Forward sanity check vs independent FP32 recurrent oracle
    assert_parity(o, ref["o"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.fwd.o")
    assert_parity(ht, ref["ht"], atol=4e-2, rtol=4e-2, min_cos=0.999, dtype="fp32", name=f"{tag}.fwd.ht")

    # Direct kernel API must match end-to-end chunk_gdn2_bwd closely (same CUDA kernel; atomicAdd order may vary by <=1e-5)
    for nm, t_dir, t_e2e in (
        ("dq", dq_dir, dq_cu),
        ("dk", dk_dir, dk_cu),
        ("dv", dv_dir, dv_cu),
        ("db", db_dir, db_cu),
        ("dw", dw_dir, dw_cu),
        ("dg", dg_dir, dg_cu),
    ):
        assert torch.equal(t_dir, t_e2e), f"{tag}.{nm}: direct run_cuda_wy_intra_gate_bwd != chunk_gdn2_bwd"
    assert dA_dir.dtype == A_log.dtype and dA_dir.shape == A_log.shape
    assert_parity(dA_dir, dA_cu, atol=2e-3, rtol=2e-3, min_cos=0.99999, dtype="bf16", name=f"{tag}.dir_vs_e2e.dA")
    if has_bias:
        assert dbias_dir is not None and dbias_cu is not None and dt_bias is not None
        assert dbias_dir.dtype == dt_bias.dtype and dbias_dir.shape == dt_bias.shape
        assert_parity(
            dbias_dir, dbias_cu, atol=2e-3, rtol=2e-3, min_cos=0.99999, dtype="bf16", name=f"{tag}.dir_vs_e2e.dbias"
        )
    else:
        assert dbias_dir is None and dbias_cu is None

    # Full gradient parity against 100% independent FP32 recurrent autograd oracle
    for nm, act, g_ref in (
        ("dq", dq_cu, ref["dq"]),
        ("dk", dk_cu, ref["dk"]),
        ("dv", dv_cu, ref["dv"]),
        ("db", db_cu, ref["db"]),
        ("dw", dw_cu, ref["dw"]),
        ("dg", dg_cu, ref["dg"]),
    ):
        assert g_ref is not None
        assert_grad_parity(
            act,
            g_ref,
            atol=5e-2,
            rtol=5e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            dtype="bf16",
            name=f"{tag}.{nm}",
        )
    assert dh0_cu is not None and ref["dh0"] is not None
    assert_grad_parity(
        dh0_cu, ref["dh0"], atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=3e-2, dtype="fp32", name=f"{tag}.dh0"
    )
    p_prec = "bf16" if param_dtype == torch.bfloat16 else "fp32"
    assert dA_cu is not None and ref["dA_log"] is not None
    assert_grad_parity(
        dA_cu,
        ref["dA_log"],
        atol=6e-2,
        rtol=6e-2,
        min_cos=0.998,
        max_rel_l2=3e-2,
        dtype=p_prec,
        name=f"{tag}.dA_log",
    )
    if has_bias:
        assert dbias_cu is not None and ref["dt_bias"] is not None
        assert_grad_parity(
            dbias_cu,
            ref["dt_bias"],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            dtype=p_prec,
            name=f"{tag}.dt_bias",
        )

    # Cross-check against Triton factored reference on ragged T=197 and multi-chunk T=512
    if T in (197, 512) and K == 64:
        triton_env = {
            **cuda_env,
            "GDN2_CUDA_WY_INTRA_BWD": "0",
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "0",
        }
        with _temp_env(triton_env):
            dq_tr, dk_tr, dv_tr, db_tr, dw_tr, dg_tr, dh0_tr, dA_tr, dbias_tr = chunk_gdn2_bwd(
                q=q,
                k=k,
                v=v,
                b=b,
                w_gate=w_gate,
                Aqk=Aqk,
                Akk=Akk,
                scale=scale,
                initial_state=init_s,
                do=do,
                dht=dht,
                g=g_fwd,
                g_org=g_org,
                chunk_size=64,
                safe_gate=True,
                lower_bound=lower_bound,
                use_gate_in_kernel=True,
                A_log=A_log,
                dt_bias=dt_bias,
                w_wy=w_wy,
                u_wy=u_wy,
                qg=qg,
                kg=kg,
                v_new=v_new,
                h=h,
                disable_recompute=True,
                use_bw_sigmoid_in_kernel=fuse_b,
                use_w_sigmoid_in_kernel=fuse_w,
                b_scale=b_scale,
            )
        triton_pairs: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = [
            ("dq", dq_cu, dq_tr, ref["dq"]),
            ("dk", dk_cu, dk_tr, ref["dk"]),
            ("dv", dv_cu, dv_tr, ref["dv"]),
            ("db", db_cu, db_tr, ref["db"]),
            ("dw", dw_cu, dw_tr, ref["dw"]),
            ("dg", dg_cu, dg_tr, ref["dg"]),
            ("dA_log", dA_cu, dA_tr, ref["dA_log"]),
        ]
        if has_bias:
            assert dbias_cu is not None and dbias_tr is not None and ref["dt_bias"] is not None
            triton_pairs.append(("dt_bias", dbias_cu, dbias_tr, ref["dt_bias"]))

        # Accuracy-monotonic & triangle-inequality cross-check against Triton factored reference:
        # CUDA keeps dq_raw/dk_raw/dw_flow in FP32 registers and can be substantially closer to
        # the pure FP32 oracle than Triton (which truncates intermediates to BF16). Never penalize
        # CUDA for Triton's own drift vs FP32, while strictly ensuring CUDA is at least as accurate
        # as Triton and agrees with Triton within their combined FP32 errors.
        for nm, act, tr, g_ref in triton_pairs:
            assert g_ref is not None
            m_cu_fp32 = compute_parity_metrics(act, g_ref)
            m_tr_fp32 = compute_parity_metrics(tr, g_ref)
            m_cu_tr = compute_parity_metrics(act, tr)
            assert m_cu_tr["actual_finite"] == 1.0 and m_cu_tr["ref_finite"] == 1.0, (
                f"{tag}.vs_triton.{nm}: non-finite values detected (cu={m_cu_tr['actual_finite']}, tr={m_cu_tr['ref_finite']})"
            )
            assert m_cu_fp32["rel_l2"] <= m_tr_fp32["rel_l2"] + 1e-2, (
                f"{tag}.vs_triton.{nm}: CUDA regressed vs Triton against FP32 oracle "
                f"(cuda_vs_fp32 rel_l2={m_cu_fp32['rel_l2']:.6g} > triton_vs_fp32 rel_l2={m_tr_fp32['rel_l2']:.6g} + 0.01)"
            )
            allowed_cu_tr = max(
                2e-2,
                1.15 * (m_cu_fp32["rel_l2"] + m_tr_fp32["rel_l2"]) + 5e-3,
            )
            assert m_cu_tr["rel_l2"] <= allowed_cu_tr, (
                f"{tag}.vs_triton.{nm}: cuda_vs_triton rel_l2={m_cu_tr['rel_l2']:.6g} > "
                f"triangle bound {allowed_cu_tr:.6g} "
                f"(cuda_vs_fp32={m_cu_fp32['rel_l2']:.6g}, triton_vs_fp32={m_tr_fp32['rel_l2']:.6g})"
            )
            min_cu_tr_cos = max(0.90, min(0.999, m_tr_fp32["cos_sim"] - 5e-3))
            assert m_cu_tr["cos_sim"] >= min_cu_tr_cos, (
                f"{tag}.vs_triton.{nm}: cuda_vs_triton cos_sim={m_cu_tr['cos_sim']:.6f} < "
                f"{min_cu_tr_cos:.6f} (cuda_vs_fp32 cos={m_cu_fp32['cos_sim']:.6f}, "
                f"triton_vs_fp32 cos={m_tr_fp32['cos_sim']:.6f})"
            )


@pytest.mark.gpu
def test_cuda_wy_intra_fail_closed_gpu() -> None:
    """L1 fail-closed: GDN2_REQUIRE_CUDA_WY_INTRA_BWD=1 must raise on K=128 and state_v_first=True."""
    device = require_cuda()
    require_triton()

    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_kernels import can_use_cuda_wy_intra_bwd

    req_env = {
        "GDN2_CUDA_WY_INTRA_BWD": "1",
        "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "1",
        "GDN2_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_BWD_FACTORED_WY": "1",
        "GDN2_FUSED_BWD_INTRA_GATE": "1",
        "GDN2_BWD_FUSE_DAV": "1",
        "GDN2_BWD_INTERMEDIATE_BF16": "1",
        "GDN2_BWD_DA_BF16": "1",
        "GDN2_INTRACARD_CP": "0",
    }

    # Case 1: Unsupported K=128 (both capability gate AND end-to-end chunk_gdn2_bwd)
    inp128 = _make_realistic_gdn2_inputs(
        1, 64, 4, 128, 128, device=device, has_bias=True, lower_bound=-5.0, fuse_b=True, fuse_w=True, b_scale=2.0, param_dtype=torch.float32, seed=4201
    )
    q128, k128, v128 = inp128["q"], inp128["k"], inp128["v"]
    b128, w128, g128 = inp128["b"], inp128["w_gate"], inp128["g_org"]
    A128, dt128, do128 = inp128["A_log"], inp128["dt_bias"], inp128["do"]
    assert q128 is not None and k128 is not None and v128 is not None
    assert b128 is not None and w128 is not None and g128 is not None
    assert A128 is not None and do128 is not None

    with _temp_env(req_env):
        Akk128 = torch.zeros((1, 64, 4, 64), device=device, dtype=torch.bfloat16)
        h128 = torch.zeros((1, 1, 4, 128, 128), device=device, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="unsupported_K=128"):
            can_use_cuda_wy_intra_bwd(
                q=q128,
                k=k128,
                v=v128,
                b=b128,
                w_gate=w128,
                g_org=g128,
                Akk=Akk128,
                h=h128,
                do=do128,
                dh=h128,
                dv=v128,
                A_log=A128,
                dt_bias=dt128,
                cu_seqlens=None,
                BT=64,
                K=128,
                V=128,
                state_v_first=False,
                safe_gate=True,
                inter_dtype=torch.bfloat16,
                dA_dtype=torch.bfloat16,
            )

        _, _, g_f128, Aqk128, Akk_f128, w_wy128, u_wy128, qg128, kg128, vn128, h_f128, _ = chunk_gdn2_fwd(
            q=q128,
            k=k128,
            v=v128,
            g=g128,
            b=b128,
            w_gate=w128,
            scale=128 ** -0.5,
            initial_state=None,
            output_final_state=False,
            chunk_size=64,
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=True,
            A_log=A128,
            dt_bias=dt128,
            disable_recompute=True,
            use_bw_sigmoid_in_kernel=True,
            use_w_sigmoid_in_kernel=True,
            b_scale=2.0,
        )
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_WY_INTRA_BWD=1"):
            chunk_gdn2_bwd(
                q=q128,
                k=k128,
                v=v128,
                b=b128,
                w_gate=w128,
                Aqk=Aqk128,
                Akk=Akk_f128,
                scale=128 ** -0.5,
                initial_state=None,
                do=do128,
                dht=None,
                g=g_f128,
                g_org=g128,
                chunk_size=64,
                safe_gate=True,
                lower_bound=-5.0,
                use_gate_in_kernel=True,
                A_log=A128,
                dt_bias=dt128,
                w_wy=w_wy128,
                u_wy=u_wy128,
                qg=qg128,
                kg=kg128,
                v_new=vn128,
                h=h_f128,
                disable_recompute=True,
                use_bw_sigmoid_in_kernel=True,
                use_w_sigmoid_in_kernel=True,
                b_scale=2.0,
            )

    # Case 2: Unsupported state_v_first=True (both capability gate AND end-to-end chunk_gdn2_bwd)
    inp64 = _make_realistic_gdn2_inputs(
        1, 64, 4, 64, 128, device=device, has_bias=True, lower_bound=-5.0, fuse_b=True, fuse_w=True, b_scale=2.0, param_dtype=torch.float32, seed=4202
    )
    q64, k64, v64 = inp64["q"], inp64["k"], inp64["v"]
    b64, w64, g64 = inp64["b"], inp64["w_gate"], inp64["g_org"]
    A64, dt64, do64 = inp64["A_log"], inp64["dt_bias"], inp64["do"]
    assert q64 is not None and k64 is not None and v64 is not None
    assert b64 is not None and w64 is not None and g64 is not None
    assert A64 is not None and do64 is not None

    with _temp_env(req_env):
        Akk64 = torch.zeros((1, 64, 4, 64), device=device, dtype=torch.bfloat16)
        h64_vf = torch.zeros((1, 1, 4, 128, 64), device=device, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="state_v_first_unsupported"):
            can_use_cuda_wy_intra_bwd(
                q=q64,
                k=k64,
                v=v64,
                b=b64,
                w_gate=w64,
                g_org=g64,
                Akk=Akk64,
                h=h64_vf,
                do=do64,
                dh=h64_vf,
                dv=v64,
                A_log=A64,
                dt_bias=dt64,
                cu_seqlens=None,
                BT=64,
                K=64,
                V=128,
                state_v_first=True,
                safe_gate=True,
                inter_dtype=torch.bfloat16,
                dA_dtype=torch.bfloat16,
            )

        _, _, g_f64, Aqk64, Akk_f64, w_wy64, u_wy64, qg64, kg64, vn64, h_f64, _ = chunk_gdn2_fwd(
            q=q64,
            k=k64,
            v=v64,
            g=g64,
            b=b64,
            w_gate=w64,
            scale=64 ** -0.5,
            initial_state=None,
            output_final_state=False,
            chunk_size=64,
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=True,
            A_log=A64,
            dt_bias=dt64,
            disable_recompute=True,
            state_v_first=True,
            use_bw_sigmoid_in_kernel=True,
            use_w_sigmoid_in_kernel=True,
            b_scale=2.0,
        )
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_WY_INTRA_BWD=1"):
            chunk_gdn2_bwd(
                q=q64,
                k=k64,
                v=v64,
                b=b64,
                w_gate=w64,
                Aqk=Aqk64,
                Akk=Akk_f64,
                scale=64 ** -0.5,
                initial_state=None,
                do=do64,
                dht=None,
                g=g_f64,
                g_org=g64,
                chunk_size=64,
                safe_gate=True,
                lower_bound=-5.0,
                use_gate_in_kernel=True,
                A_log=A64,
                dt_bias=dt64,
                state_v_first=True,
                w_wy=w_wy64,
                u_wy=u_wy64,
                qg=qg64,
                kg=kg64,
                v_new=vn64,
                h=h_f64,
                disable_recompute=True,
                use_bw_sigmoid_in_kernel=True,
                use_w_sigmoid_in_kernel=True,
                b_scale=2.0,
            )


@pytest.mark.gpu
def test_cuda_wy_intra_bwd_cubin_resources_gpu() -> None:
    """Audit M1a compiled CUDA kernel resources via cuobjdump: LOCAL==0, STACK==0, SHARED<=48 KiB."""
    require_cuda()
    from speed.gdn2.cuda_kernels import inspect_gdn2_cuda_kernel_resources

    res = inspect_gdn2_cuda_kernel_resources("gdn2_wy_intra_gate_bwd_kernel")
    assert int(res["count"]) >= 4, f"Expected >= 4 M1a template instantiations, got {res}"
    assert int(res["max_LOCAL"]) == 0, f"M1a CUDA kernel spilled to LOCAL: {res}"
    assert int(res["max_STACK"]) == 0, f"M1a CUDA kernel used STACK: {res}"
    assert int(res["max_SHARED"]) <= 49152, f"M1a CUDA kernel exceeded 48 KiB SMEM: {res}"


@pytest.mark.gpu
def test_bug1_lr_gate_recompute_skips_v_new_and_matches_reference_gpu(monkeypatch) -> None:
    """Bug 1 L2: GDN2Attention with lr_gate_recompute=True skips saving dead v_new under CUDA WY+intra."""
    device = require_cuda()
    require_triton()

    from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton import gdn2_core as gdn2_core_mod
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.gdn2.triton.gdn2_core import get_gdn2_core_stats
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, T, C, H = 1, 256, 512, 8
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", C),
        ("n_head", H),
        ("block_size", T),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 64),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", H),
        ("gdn2_bw_rank", 128),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("gdn2_disable_internal_recompute", "1"),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(4301)
    poison_cuda_allocator(device)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    # Realistic mixed decay distribution across 8 heads (6 strong, 2 weak)
    a_log = torch.empty((H,), device=device, dtype=torch.float32)
    a_log[:6] = torch.linspace(0.7, 1.3, 6, device=device)
    a_log[6:] = torch.linspace(-0.9, -0.3, 2, device=device)
    base.A_log.data = a_log
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(dtype)
    dy0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(dtype)

    orig_fla_fwd = gdn2_core_mod.fla_chunk_gdn2_fwd

    def _run_mode(*, use_cuda_wy: bool):
        captured: list[dict[str, object]] = []

        def _spy_fla_fwd(*args, **kwargs):
            ret = orig_fla_fwd(*args, **kwargs)
            # return_norm_out=True -> 14-tuple with v_new at index 11
            v_new_ret = ret[11] if len(ret) == 14 else ret[9]
            captured.append(
                {
                    "save_v_new_arg": kwargs.get("save_v_new"),
                    "v_new_is_none": v_new_ret is None,
                    "v_new_type": type(v_new_ret).__name__,
                }
            )
            return ret

        env = {
            "GDN2_CUDA_WY_INTRA_BWD": "1" if use_cuda_wy else "0",
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "1" if use_cuda_wy else "0",
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_BWD_FACTORED_WY": "1",
            "GDN2_FUSED_BWD_INTRA_GATE": "1",
            "GDN2_BWD_FUSE_DAV": "1",
            "GDN2_BWD_INTERMEDIATE_BF16": "1",
            "GDN2_BWD_DA_BF16": "1",
            "GDN2_FUSED_BW_IN_KERNEL": "1",
            "GDN2_FUSED_FWD_O_NORM": "1",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
        }
        monkeypatch.setattr(gdn2_core_mod, "fla_chunk_gdn2_fwd", _spy_fla_fwd)
        try:
            with _temp_env(env):
                mod = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
                mod.A_log.data = mod.A_log.data.float()
                mod.dt_bias.data = mod.dt_bias.data.float()
                mod.load_state_dict(base_sd)
                install_gdn2_optimizations(mod, cfg)
                mod.recompute_lowrank_gates = True
                mod.train()
                mod.zero_grad(set_to_none=True)

                get_gdn2_core_stats(reset=True)
                get_gdn2_cuda_stats(reset=True)
                get_gdn2_bwd_stats(reset=True)

                xi = x0.detach().clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    yi = mod(xi)
                    yi.backward(dy0)
                grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
                return (
                    yi.detach().clone(),
                    xi.grad.detach().clone(),
                    grads,
                    captured,
                    get_gdn2_core_stats(),
                    get_gdn2_cuda_stats(),
                    get_gdn2_bwd_stats(),
                )
        finally:
            monkeypatch.setattr(gdn2_core_mod, "fla_chunk_gdn2_fwd", orig_fla_fwd)

    y_ref, dx_ref, grads_ref, cap_ref, cs_ref, cu_ref, bwd_ref = _run_mode(use_cuda_wy=False)
    y_cu, dx_cu, grads_cu, cap_cu, cs_cu, cu_cu, bwd_cu = _run_mode(use_cuda_wy=True)

    # Verify lr_gate_recompute path ran in both modes
    assert cs_ref["lowrank_gate_recompute_hits"] == 1 and cs_cu["lowrank_gate_recompute_hits"] == 1
    assert len(cap_ref) == 1 and len(cap_cu) == 1

    # Bug 1 mutation-killing check: CUDA WY+intra skips dead v_new; reference control saves it
    assert cap_cu[0]["save_v_new_arg"] is False, f"Bug 1 regression: save_v_new was not False: {cap_cu}"
    assert cap_cu[0]["v_new_is_none"] is True, f"Bug 1 regression: v_new tensor was still materialized: {cap_cu}"
    assert cap_ref[0]["save_v_new_arg"] is None and cap_ref[0]["v_new_is_none"] is False, (
        f"Anti-tautology control failed: expected non-CUDA path to save v_new, got {cap_ref}"
    )

    # Verify fail-closed counters
    assert cu_cu["wy_intra_bwd_hits"] == 1 and cu_cu["wy_intra_bwd_fallback_hits"] == 0, cu_cu
    assert bwd_cu["wy_intra_cuda_fused_hits"] == 1 and bwd_cu["wy_intra_cuda_fused_fallbacks"] == 0, bwd_cu
    assert cu_ref["wy_intra_bwd_hits"] == 0 and bwd_ref["wy_intra_cuda_fused_hits"] == 0

    # Output & full gradient parity
    assert_parity(y_cu, y_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name="bug1.y")
    assert_grad_parity(dx_cu, dx_ref, atol=5e-2, rtol=5e-2, min_cos=0.998, name="bug1.dx")
    assert set(grads_cu.keys()) == set(grads_ref.keys())
    for nm in sorted(grads_ref):
        p_prec = "fp32" if grads_ref[nm].dtype == torch.float32 else "bf16"
        assert_grad_parity(
            grads_cu[nm],
            grads_ref[nm],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            dtype=p_prec,
            name=f"bug1.grad.{nm}",
        )


@pytest.mark.gpu
@pytest.mark.parametrize("T", [256, 197])
def test_bug2_core_recompute_g_compaction_and_parity_gpu(T: int) -> None:
    """Bug 2: chunk_gdn2_bwd core recompute compacts full g -> g_last (incl. ragged tail) with parity."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd, get_gdn2_bwd_stats
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    B, H, K, V = 2, 4, 64, 128
    scale = K ** -0.5
    poison_cuda_allocator(device)

    inp = _make_realistic_gdn2_inputs(
        B,
        T,
        H,
        K,
        V,
        device=device,
        has_bias=True,
        lower_bound=-5.0,
        fuse_b=True,
        fuse_w=True,
        b_scale=2.0,
        param_dtype=torch.float32,
        seed=4400 + T,
    )
    q, k, v = inp["q"], inp["k"], inp["v"]
    b, w_gate, g_org = inp["b"], inp["w_gate"], inp["g_org"]
    A_log, dt_bias, h0 = inp["A_log"], inp["dt_bias"], inp["h0"]
    do, dht = inp["do"], inp["dht"]
    assert q is not None and k is not None and v is not None and b is not None
    assert w_gate is not None and g_org is not None and A_log is not None
    assert dt_bias is not None and h0 is not None and do is not None and dht is not None

    ref = _golden_gdn2_recurrent_autograd_fp32(
        q=q,
        k=k,
        v=v,
        b=b,
        w_gate=w_gate,
        g_org=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=h0,
        do=do,
        dht=dht,
        scale=scale,
        lower_bound=-5.0,
        b_scale=2.0,
        fuse_b=True,
        fuse_w=True,
    )

    env = {
        "GDN2_CUDA_WY_INTRA_BWD": "1",
        "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "1",
        "GDN2_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_BWD_FACTORED_WY": "1",
        "GDN2_FUSED_BWD_INTRA_GATE": "1",
        "GDN2_BWD_INTRA_PERSISTENT_G": "1",
        "GDN2_BWD_FUSE_DAV": "1",
        "GDN2_BWD_INTERMEDIATE_BF16": "1",
        "GDN2_BWD_DA_BF16": "1",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }

    with _temp_env(env):
        # disable_recompute=False drops (g, w_wy, u_wy, qg, kg, v_new, h) for true core recompute
        o, ht, g_saved, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = chunk_gdn2_fwd(
            q=q,
            k=k,
            v=v,
            g=g_org,
            b=b,
            w_gate=w_gate,
            scale=scale,
            initial_state=h0,
            output_final_state=True,
            chunk_size=64,
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=True,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=False,
            use_bw_sigmoid_in_kernel=True,
            use_w_sigmoid_in_kernel=True,
            b_scale=2.0,
        )
        assert g_saved is None and w_wy is None and u_wy is None and qg is None and kg is None
        assert v_new is None and h is None

        get_gdn2_cuda_stats(reset=True)
        get_gdn2_bwd_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)

        dq, dk, dv, db, dw, dg, dh0, dA_log, dt_bias_grad = chunk_gdn2_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            w_gate=w_gate,
            Aqk=Aqk,
            Akk=Akk,
            scale=scale,
            initial_state=init_s,
            do=do,
            dht=dht,
            g=None,
            g_org=g_org,
            chunk_size=64,
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=True,
            A_log=A_log,
            dt_bias=dt_bias,
            w_wy=None,
            u_wy=None,
            qg=None,
            kg=None,
            v_new=None,
            h=None,
            disable_recompute=False,
            use_bw_sigmoid_in_kernel=True,
            use_w_sigmoid_in_kernel=True,
            b_scale=2.0,
        )
        cu_st = get_gdn2_cuda_stats()
        bwd_st = get_gdn2_bwd_stats()
        dh_st = get_delta_h_wave17_stats()

    assert bwd_st["bwd_core_recomp_g_compact_hits"] == 1, f"Bug 2 counter missed (T={T}): {bwd_st}"
    assert bwd_st["bwd_g_last_only_hits"] == 1, f"Expected bwd_g_last_only_hits==1 (T={T}): {bwd_st}"
    assert bwd_st["bwd_g_last_materialized_fallbacks"] == 0, bwd_st
    assert bwd_st["wy_intra_cuda_fused_hits"] == 1 and bwd_st["wy_intra_cuda_fused_fallbacks"] == 0, bwd_st
    assert cu_st["wy_intra_bwd_hits"] == 1 and cu_st["wy_intra_bwd_fallback_hits"] == 0, cu_st
    assert dh_st["fwd_h_gk_last_only_hits"] >= 1 and dh_st["bwd_dhu_gk_last_only_hits"] >= 1, dh_st

    assert_parity(o, ref["o"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"bug2.T{T}.o")
    assert_parity(ht, ref["ht"], atol=4e-2, rtol=4e-2, min_cos=0.999, dtype="fp32", name=f"bug2.T{T}.ht")
    for nm, act, g_ref, dt_s in (
        ("dq", dq, ref["dq"], "bf16"),
        ("dk", dk, ref["dk"], "bf16"),
        ("dv", dv, ref["dv"], "bf16"),
        ("db", db, ref["db"], "bf16"),
        ("dw", dw, ref["dw"], "bf16"),
        ("dg", dg, ref["dg"], "bf16"),
        ("dh0", dh0, ref["dh0"], "fp32"),
        ("dA_log", dA_log, ref["dA_log"], "fp32"),
        ("dt_bias", dt_bias_grad, ref["dt_bias"], "fp32"),
    ):
        assert act is not None and g_ref is not None
        assert_grad_parity(
            act,
            g_ref,
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            dtype=dt_s,
            name=f"bug2.T{T}.{nm}",
        )


@pytest.mark.gpu
def test_bug3_blackwell_fwd_h_4warp_routing_and_k128_isolation_gpu() -> None:
    """Bug 3: on Blackwell (major>=12), K=64 routes to 4-warp fwd_h while K=128 (KDA) stays untouched."""
    device = require_cuda()
    require_triton()
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 12:
        pytest.skip(f"Blackwell (sm_120+) required for Bug 3 routing check, got sm_{major}{_minor}")

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h, get_delta_h_wave17_stats

    serial_env = {
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }

    with _temp_env(serial_env):
        # 1. GDN-2 K=64, V=128: both full gk (T=256) and gk_is_last_only (ragged T=197)
        for T, gk_last_only, save_vn, seed in (
            (256, False, True, 4501),
            (197, True, False, 4502),
        ):
            B, H, HV, K, V = 2, 4, 4, 64, 128
            poison_cuda_allocator(device)
            k_in, w_in, u_in, gk_f32, h0 = _make_realistic_delta_h_inputs(
                B, T, H, HV, K, V, device=device, gk_is_last_only=gk_last_only, seed=seed
            )

            h_ref, vn_ref, ht_ref = _golden_chunk_delta_h_fp32(
                k=k_in,
                w=w_in,
                u=u_in,
                gk=gk_f32,
                initial_state=h0,
                chunk_size=64,
                gk_is_last_only=gk_last_only,
            )
            assert float(h_ref.abs().max().item()) < 5.0 and float(ht_ref.abs().max().item()) < 5.0

            get_delta_h_wave17_stats(reset=True)
            h_bw, vn_bw, ht_bw = chunk_gated_delta_rule_fwd_h(
                k=k_in,
                w=w_in,
                u=u_in,
                g=None,
                gk=gk_f32,
                initial_state=h0,
                output_final_state=True,
                chunk_size=64,
                save_new_value=save_vn,
                state_v_first=False,
                gk_is_last_only=gk_last_only,
            )
            st = get_delta_h_wave17_stats()
            assert st["blackwell_fwd_h_4warp_hits"] == 1, (
                f"Expected blackwell_fwd_h_4warp_hits==1 for K=64 (T={T}, last_only={gk_last_only}), got {st}"
            )
            assert_parity(h_bw, h_ref, atol=3e-2, rtol=3e-2, min_cos=0.9995, name=f"bug3.K64.T{T}.h")
            assert ht_bw is not None
            assert_parity(ht_bw, ht_ref, atol=3e-2, rtol=3e-2, min_cos=0.9995, dtype="fp32", name=f"bug3.K64.T{T}.ht")
            if save_vn:
                assert vn_bw is not None
                assert_parity(vn_bw, vn_ref, atol=3e-2, rtol=3e-2, min_cos=0.9995, name=f"bug3.K64.T{T}.v_new")
            else:
                assert vn_bw is None

        # 2. KDA K=128, V=128 MUST NOT hit blackwell_fwd_h_4warp_hits
        B, T, H, HV, K128, V = 1, 128, 4, 4, 128, 128
        poison_cuda_allocator(device)
        k128, w128, u128, gk128, h0_128 = _make_realistic_delta_h_inputs(
            B, T, H, HV, K128, V, device=device, gk_is_last_only=False, seed=4510
        )

        h_ref128, vn_ref128, ht_ref128 = _golden_chunk_delta_h_fp32(
            k=k128,
            w=w128,
            u=u128,
            gk=gk128,
            initial_state=h0_128,
            chunk_size=64,
            gk_is_last_only=False,
        )
        assert float(h_ref128.abs().max().item()) < 5.0 and float(ht_ref128.abs().max().item()) < 5.0
        get_delta_h_wave17_stats(reset=True)
        h_128, vn_128, ht_128 = chunk_gated_delta_rule_fwd_h(
            k=k128,
            w=w128,
            u=u128,
            g=None,
            gk=gk128,
            initial_state=h0_128,
            output_final_state=True,
            chunk_size=64,
            save_new_value=True,
            state_v_first=False,
            gk_is_last_only=False,
        )
        st128 = get_delta_h_wave17_stats()
        assert st128["blackwell_fwd_h_4warp_hits"] == 0, (
            f"Regression: K=128 KDA unexpectedly routed to Blackwell 4-warp fwd_h: {st128}"
        )
        assert_parity(h_128, h_ref128, atol=3e-2, rtol=3e-2, min_cos=0.9995, name="bug3.K128.h")
        assert vn_128 is not None and ht_128 is not None
        assert_parity(vn_128, vn_ref128, atol=3e-2, rtol=3e-2, min_cos=0.9995, name="bug3.K128.v_new")
        assert_parity(ht_128, ht_ref128, atol=3e-2, rtol=3e-2, min_cos=0.9995, dtype="fp32", name="bug3.K128.ht")
