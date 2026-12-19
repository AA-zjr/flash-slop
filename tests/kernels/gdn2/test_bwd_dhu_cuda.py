"""Phase 2 M2 Pure CUDA chunk_gdn2_bwd_dhu tests.

Covers:
  - L0 CPU: `can_use_cuda_bwd_dhu` disabled / `yielded_to_intracard_cp` / `REQUIRE=1`
    conflict with `use_cp=True` / CPU fail-closed `RuntimeError`, and
    `chunk_gated_delta_rule_bwd_dhu(..., dv=None, A=None)` `ValueError` preservation.
  - L1 GPU: direct `run_cuda_bwd_dhu` and `chunk_gated_delta_rule_bwd_dhu` parity against
    an independent pure-PyTorch FP32 reverse-recurrence reference across `K in (32, 64)`,
    `V in (64, 128)`, `(H, HV) in {(4,4), (4,8)}`, `T in (17, 64, 65, 197, 256)`,
    `B in (1, 2)`, `gk_is_last_only in (False, True)`, `gk/dht in (fp32, bf16)`,
    `h0/dht in (None, Tensor)`, `A!=None (dv=None)` vs `dv!=None (A=None)`,
    `scale=None` and explicit `scale`, poisoned unused `A` upper-triangle entries,
    and `poison_cuda_allocator(device)`.
  - L1 GPU fail-closed & `cuobjdump` audit: `K=128`, `state_v_first=True`,
    `cu_seqlens!=None`, `chunk_size!=64`, `use_cp=True` under `GDN2_REQUIRE_CUDA_BWD_DHU=1`,
    plus `gdn2_bwd_dhu_kernel` resource audit (`LOCAL==0, STACK==0, SHARED<=49152`).
  - L2 GPU: `chunk_gdn2_fwd` + `chunk_gdn2_bwd` (`disable_recompute=False`, `gk_is_last_only`,
    `lower_bound=-5.0`) and full `GDN2Attention` forward+backward lifecycle verifying
    `bwd_dhu_hits > 0`, `bwd_dhu_fallback_hits == 0`, `wy_intra_bwd_hits > 0`, and full
    Phase 1+2 CUDA ON vs OFF parity.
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


def _golden_bwd_dhu_fp32(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor | None,
    gk: torch.Tensor,
    h0: torch.Tensor | None,
    dht: torch.Tensor | None,
    scale: float | None,
    A: torch.Tensor | None,
    gk_is_last_only: bool,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Independent pure-PyTorch FP32 reverse-chunk recurrence for chunk_gated_delta_rule_bwd_dhu."""
    B, T, H, K = q.shape
    HV, V = do.shape[2], do.shape[3]
    groups = HV // H
    NT = (T + chunk_size - 1) // chunk_size
    eff_scale = float(K ** -0.5) if scale is None else float(scale)

    q_hv = q.float().repeat_interleave(groups, dim=2) if groups > 1 else q.float()
    k_hv = k.float().repeat_interleave(groups, dim=2) if groups > 1 else k.float()
    w_f = w.float()
    do_f = do.float()
    gk_f = gk.float()

    dh_out = torch.empty((B, NT, HV, K, V), device=q.device, dtype=torch.float32)
    dv2_out = torch.empty((B, T, HV, V), device=q.device, dtype=torch.float32)
    b_dh = (
        dht.float().clone()
        if dht is not None
        else torch.zeros((B, HV, K, V), device=q.device, dtype=torch.float32)
    )

    for c in range(NT - 1, -1, -1):
        t0 = c * chunk_size
        t1 = min(T, t0 + chunk_size)
        L = t1 - t0
        dh_out[:, c] = b_dh

        k_c = k_hv[:, t0:t1]
        do_c = do_f[:, t0:t1]
        dv_c = torch.einsum("blhk,bhkv->blhv", k_c, b_dh)

        if dv is None:
            assert A is not None
            # A_c[j, i] for 0 <= i <= j < L -> (A_c)^T @ do_c
            A_c = A[:, t0:t1, :, :L].float()
            tril_mask = torch.tril(
                torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=0
            ).view(1, L, 1, L)
            A_c_masked = A_c.masked_fill(~tril_mask, 0.0)
            dv_c = dv_c + torch.einsum("bjhi,bjhv->bihv", A_c_masked, do_c)
        else:
            dv_c = dv_c + dv[:, t0:t1].float()

        dv2_out[:, t0:t1] = dv_c

        gk_last_c = gk_f[:, c] if gk_is_last_only else gk_f[:, t1 - 1]
        q_c = q_hv[:, t0:t1]
        w_c = w_f[:, t0:t1]
        b_dh = (
            b_dh * torch.exp2(gk_last_c).unsqueeze(-1)
            + torch.einsum("blhk,blhv->bhkv", q_c, do_c) * eff_scale
            - torch.einsum("blhk,blhv->bhkv", w_c, dv_c)
        )

    dh0_out = b_dh.clone() if h0 is not None else None
    return dh_out, dh0_out, dv2_out


def _make_realistic_bwd_dhu_inputs(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    *,
    device: torch.device,
    gk_is_last_only: bool,
    gk_dtype: torch.dtype,
    dht_dtype: torch.dtype,
    has_h0: bool,
    has_dht: bool,
    fuse_dv: bool,
    seed: int,
) -> dict[str, torch.Tensor | None]:
    """Generate realistic mixed-decay contractive inputs matching GDN-2 training distributions."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # L2-normalized q, k and contractive w
    q_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    k_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    q = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k = (k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)

    w_raw = torch.randn((B, T, HV, K), device=device, generator=gen, dtype=torch.float32)
    w = (w_raw * torch.rsqrt((w_raw * w_raw).sum(dim=-1, keepdim=True) + 1e-6) * 0.45).to(
        torch.bfloat16
    )
    do = (torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.35).to(
        torch.bfloat16
    )

    # Mixed ~75% strong / ~25% weak negative log2 decays (Rule 5)
    NT = (T + 63) // 64
    n_strong = max(1, (HV * 3) // 4)
    g_step = torch.empty((B, T, HV, K), device=device, dtype=torch.float32)
    g_step[:, :, :n_strong, :] = (
        -torch.rand((B, T, n_strong, K), device=device, generator=gen, dtype=torch.float32) * 0.06
        - 0.02
    )
    g_step[:, :, n_strong:, :] = (
        -torch.rand((B, T, HV - n_strong, K), device=device, generator=gen, dtype=torch.float32) * 0.012
        - 0.002
    )
    gk_full = torch.empty_like(g_step)
    gk_last = torch.empty((B, NT, HV, K), device=device, dtype=torch.float32)
    for c in range(NT):
        t0 = c * 64
        t1 = min(T, t0 + 64)
        gc = g_step[:, t0:t1].cumsum(dim=1)
        gk_full[:, t0:t1] = gc
        gk_last[:, c] = gc[:, -1]

    gk = (gk_last if gk_is_last_only else gk_full).to(gk_dtype).contiguous()
    h0 = (
        torch.randn((B, HV, K, V), device=device, generator=gen, dtype=torch.float32) * 0.2
        if has_h0
        else None
    )
    dht = (
        (torch.randn((B, HV, K, V), device=device, generator=gen, dtype=torch.float32) * 0.25).to(
            dht_dtype
        )
        if has_dht
        else None
    )

    if fuse_dv:
        # Realistic Aqk with poisoned strict upper-triangle entries (col > row) to verify causal masking
        A_f = torch.randn((B, T, HV, 64), device=device, generator=gen, dtype=torch.float32) * 0.15
        for c in range(NT):
            t0 = c * 64
            t1 = min(T, t0 + 64)
            L = t1 - t0
            for j in range(L):
                if j + 1 < 64:
                    A_f[:, t0 + j, :, j + 1 :] = 25.0
        A = A_f.to(torch.bfloat16).contiguous()
        dv = None
    else:
        A = None
        dv = (
            torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.3
        ).to(torch.bfloat16).contiguous()

    return {
        "q": q.contiguous(),
        "k": k.contiguous(),
        "w": w.contiguous(),
        "do": do.contiguous(),
        "gk": gk,
        "h0": h0,
        "dht": dht,
        "A": A,
        "dv": dv,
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
    """Independent pure-PyTorch FP32 recurrent GDN-2 forward + autograd backward oracle."""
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


@pytest.mark.contract
@pytest.mark.cpu
def test_cuda_bwd_dhu_env_yielding_and_eligibility_cpu() -> None:
    """L0 CPU: verify bwd_dhu disabled, CP yielding, REQUIRE conflict, and CPU fail-closed."""
    from speed.gdn2 import cuda_kernels as mod

    clean_env = {
        "GDN2_CUDA_BWD_DHU": None,
        "GDN2_REQUIRE_CUDA_BWD_DHU": None,
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }
    B, T, H, HV, K, V, BT = 1, 64, 4, 4, 64, 128, 64
    q = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    w = torch.randn((B, T, HV, K), dtype=torch.bfloat16)
    do = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    gk = torch.randn((B, 1, HV, K), dtype=torch.float32)
    A = torch.randn((B, T, HV, BT), dtype=torch.bfloat16)
    h0 = torch.randn((B, HV, K, V), dtype=torch.float32)
    dht = torch.randn((B, HV, K, V), dtype=torch.float32)

    can_kwargs = dict(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=None,
        g=None,
        gk=gk,
        h0=h0,
        dht=dht,
        scale=K ** -0.5,
        state_v_first=False,
        cu_seqlens=None,
        A=A,
        gk_is_last_only=True,
        use_cp=False,
    )

    with _temp_env({**clean_env, "GDN2_CUDA_BWD_DHU": "0"}):
        ok, reason = mod.can_use_cuda_bwd_dhu(**can_kwargs)
        assert not ok and reason == "disabled"

    with _temp_env({**clean_env, "GDN2_CUDA_BWD_DHU": "auto", "GDN2_REQUIRE_CUDA_BWD_DHU": "0"}):
        ok, reason = mod.can_use_cuda_bwd_dhu(**{**can_kwargs, "use_cp": True})
        assert not ok and reason == "yielded_to_intracard_cp"

    with _temp_env({**clean_env, "GDN2_CUDA_BWD_DHU": "1", "GDN2_REQUIRE_CUDA_BWD_DHU": "1"}):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_BWD_DHU=1"):
            mod.can_use_cuda_bwd_dhu(**{**can_kwargs, "use_cp": True})
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_BWD_DHU=1"):
            mod.can_use_cuda_bwd_dhu(**can_kwargs)


@pytest.mark.triton
def test_chunk_bwd_dhu_missing_dv_and_a_value_error_triton() -> None:
    """Missing both dv and A must preserve ValueError even when GDN2_REQUIRE_CUDA_BWD_DHU=1."""
    require_triton()
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu

    B, T, H, HV, K, V = 1, 64, 4, 4, 64, 128
    q = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    w = torch.randn((B, T, HV, K), dtype=torch.bfloat16)
    do = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    gk = torch.randn((B, 1, HV, K), dtype=torch.float32)
    h0 = torch.randn((B, HV, K, V), dtype=torch.float32)
    dht = torch.randn((B, HV, K, V), dtype=torch.float32)

    with _temp_env(
        {
            "GDN2_CUDA_BWD_DHU": "1",
            "GDN2_REQUIRE_CUDA_BWD_DHU": "1",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
        }
    ):
        with pytest.raises(ValueError, match="requires either dv or A"):
            chunk_gated_delta_rule_bwd_dhu(
                q=q,
                k=k,
                w=w,
                do=do,
                dv=None,
                gk=gk,
                h0=h0,
                dht=dht,
                scale=K ** -0.5,
                A=None,
                gk_is_last_only=True,
            )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,B,T,H,HV,K,V,gk_is_last_only,gk_dtype,dht_dtype,has_h0,has_dht,fuse_dv,scale",
    [
        ("K64_V128_H4_HV4_T17_fused_last_fp32", 1, 17, 4, 4, 64, 128, True, torch.float32, torch.float32, True, True, True, None),
        ("K64_V128_H4_HV4_T64_fused_full_bf16", 2, 64, 4, 4, 64, 128, False, torch.bfloat16, torch.bfloat16, True, True, True, 0.175),
        ("K64_V128_H4_HV8_T65_gva_fused_last", 2, 65, 4, 8, 64, 128, True, torch.float32, torch.bfloat16, True, True, True, None),
        ("K64_V128_H4_HV8_T197_gva_dv_full", 2, 197, 4, 8, 64, 128, False, torch.bfloat16, torch.float32, True, True, False, 0.15),
        ("K64_V128_H4_HV4_T256_fused_noh0_nodht", 1, 256, 4, 4, 64, 128, True, torch.float32, torch.float32, False, False, True, None),
        ("K64_V64_H4_HV4_T197_dv_last_noh0", 2, 197, 4, 4, 64, 64, True, torch.bfloat16, torch.float32, False, True, False, None),
        ("K64_V64_H4_HV8_T256_fused_nodht", 1, 256, 4, 8, 64, 64, False, torch.float32, torch.bfloat16, True, False, True, 0.2),
        ("K32_V128_H4_HV4_T17_fused_full", 2, 17, 4, 4, 32, 128, False, torch.float32, torch.float32, True, True, True, None),
        ("K32_V128_H4_HV8_T65_gva_dv_last", 1, 65, 4, 8, 32, 128, True, torch.bfloat16, torch.bfloat16, True, True, False, 0.25),
        ("K32_V64_H4_HV4_T197_fused_last", 2, 197, 4, 4, 32, 64, True, torch.float32, torch.bfloat16, True, True, True, None),
        ("K32_V64_H4_HV8_T256_dv_full", 1, 256, 4, 8, 32, 64, False, torch.bfloat16, torch.float32, True, False, False, None),
        ("K64_V16_H4_HV4_T1_bv16_min", 1, 1, 4, 4, 64, 16, True, torch.float32, torch.float32, True, True, True, None),
        ("K64_V128_H4_HV16_T65_bv32_fused", 2, 65, 4, 16, 64, 128, True, torch.float32, torch.bfloat16, True, True, True, None),
        ("K32_V128_H4_HV16_T65_bv32_dv", 2, 65, 4, 16, 32, 128, False, torch.bfloat16, torch.float32, True, True, False, None),
    ],
)
def test_cuda_bwd_dhu_parity_gpu(
    tag: str,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    gk_is_last_only: bool,
    gk_dtype: torch.dtype,
    dht_dtype: torch.dtype,
    has_h0: bool,
    has_dht: bool,
    fuse_dv: bool,
    scale: float | None,
) -> None:
    """L1 parity of run_cuda_bwd_dhu & chunk_gated_delta_rule_bwd_dhu vs independent FP32 reference."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_bwd_dhu,
        get_delta_h_wave17_stats,
    )
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats, run_cuda_bwd_dhu

    poison_cuda_allocator(device)
    inp = _make_realistic_bwd_dhu_inputs(
        B,
        T,
        H,
        HV,
        K,
        V,
        device=device,
        gk_is_last_only=gk_is_last_only,
        gk_dtype=gk_dtype,
        dht_dtype=dht_dtype,
        has_h0=has_h0,
        has_dht=has_dht,
        fuse_dv=fuse_dv,
        seed=6100 + B * 23 + T * 7 + K * 5 + V + HV * 3 + int(gk_is_last_only),
    )
    q, k, w, do, gk = inp["q"], inp["k"], inp["w"], inp["do"], inp["gk"]
    h0, dht, A, dv = inp["h0"], inp["dht"], inp["A"], inp["dv"]
    assert q is not None and k is not None and w is not None and do is not None and gk is not None

    dh_ref, dh0_ref, dv2_ref = _golden_bwd_dhu_fp32(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv,
        gk=gk,
        h0=h0,
        dht=dht,
        scale=scale,
        A=A,
        gk_is_last_only=gk_is_last_only,
        chunk_size=64,
    )

    eff_scale = float(K ** -0.5) if scale is None else float(scale)

    # 1. Direct CUDA M2 kernel call
    dh_dir, dh0_dir, dv2_dir = run_cuda_bwd_dhu(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv,
        gk=gk,
        h0=h0,
        dht=dht,
        scale=eff_scale,
        A=A,
        gk_is_last_only=gk_is_last_only,
    )

    # 2. Upstream chunk_gated_delta_rule_bwd_dhu dispatch with strict fail-closed counters
    cuda_env = {
        "GDN2_CUDA_BWD_DHU": "1",
        "GDN2_REQUIRE_CUDA_BWD_DHU": "1",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }
    with _temp_env(cuda_env):
        get_gdn2_cuda_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        dh_e2e, dh0_e2e, dv2_e2e = chunk_gated_delta_rule_bwd_dhu(
            q=q,
            k=k,
            w=w,
            do=do,
            dv=dv,
            gk=gk,
            h0=h0,
            dht=dht,
            scale=scale,
            state_v_first=False,
            cu_seqlens=None,
            chunk_size=64,
            A=A,
            gk_is_last_only=gk_is_last_only,
        )
        cu_st = get_gdn2_cuda_stats()
        w17_st = get_delta_h_wave17_stats()

    assert cu_st["bwd_dhu_hits"] == 1, f"{tag}: expected bwd_dhu_hits==1, got {cu_st}"
    assert cu_st["bwd_dhu_fallback_hits"] == 0, f"{tag}: unexpected fallback: {cu_st}"
    assert w17_st["bwd_dhu_cuda_hits"] == 1, f"{tag}: expected bwd_dhu_cuda_hits==1, got {w17_st}"
    assert w17_st["bwd_dhu_cuda_fallbacks"] == 0, f"{tag}: unexpected wave17 fallback: {w17_st}"
    if fuse_dv:
        assert w17_st["bwd_dhu_fused_dv_hits"] == 1, w17_st
    if gk_is_last_only:
        assert w17_st["bwd_dhu_gk_last_only_hits"] == 1, w17_st

    # Direct API and chunk_gated_delta_rule_bwd_dhu must produce identical outputs
    assert torch.equal(dh_dir, dh_e2e), f"{tag}: direct dh != e2e dh"
    assert torch.equal(dv2_dir, dv2_e2e), f"{tag}: direct dv2 != e2e dv2"
    if has_h0:
        assert dh0_dir is not None and dh0_e2e is not None
        assert torch.equal(dh0_dir, dh0_e2e), f"{tag}: direct dh0 != e2e dh0"
    else:
        assert dh0_dir is None and dh0_e2e is None

    # Parity vs independent FP32 reference
    assert dh_e2e.dtype == torch.bfloat16
    assert dv2_e2e.dtype == torch.bfloat16
    assert_parity(dh_e2e, dh_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, dtype="bf16", name=f"{tag}.dh")
    assert_parity(dv2_e2e, dv2_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, dtype="bf16", name=f"{tag}.dv2")
    if has_h0:
        assert dh0_e2e is not None and dh0_ref is not None and dh0_e2e.dtype == torch.float32
        assert_parity(
            dh0_e2e, dh0_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, dtype="fp32", name=f"{tag}.dh0"
        )

    # Cross-check against Triton reference on ragged T=197, K=64
    if T == 197 and K == 64:
        triton_env = {
            **cuda_env,
            "GDN2_CUDA_BWD_DHU": "0",
            "GDN2_REQUIRE_CUDA_BWD_DHU": "0",
        }
        with _temp_env(triton_env):
            dh_tr, dh0_tr, dv2_tr = chunk_gated_delta_rule_bwd_dhu(
                q=q,
                k=k,
                w=w,
                do=do,
                dv=dv,
                gk=gk,
                h0=h0,
                dht=dht,
                scale=scale,
                state_v_first=False,
                cu_seqlens=None,
                chunk_size=64,
                A=A,
                gk_is_last_only=gk_is_last_only,
            )
        pairs: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = [
            ("dh", dh_e2e, dh_tr, dh_ref),
            ("dv2", dv2_e2e, dv2_tr, dv2_ref),
        ]
        if has_h0 and dh0_e2e is not None and dh0_tr is not None and dh0_ref is not None:
            pairs.append(("dh0", dh0_e2e, dh0_tr, dh0_ref))
        for nm, act, tr, ref_t in pairs:
            m_cu = compute_parity_metrics(act, ref_t)
            m_tr = compute_parity_metrics(tr, ref_t)
            m_ct = compute_parity_metrics(act, tr)
            assert m_ct["actual_finite"] == 1.0 and m_ct["ref_finite"] == 1.0
            assert m_cu["rel_l2"] <= m_tr["rel_l2"] + 5e-3, (
                f"{tag}.{nm}: CUDA rel_l2={m_cu['rel_l2']:.6g} regressed vs Triton {m_tr['rel_l2']:.6g}"
            )
            assert m_ct["cos_sim"] >= 0.999, f"{tag}.{nm}: cuda vs triton cos_sim={m_ct['cos_sim']:.6f}"


@pytest.mark.gpu
def test_cuda_bwd_dhu_fail_closed_gpu() -> None:
    """L1 fail-closed: K=128, state_v_first=True, cu_seqlens!=None, chunk_size!=64, and dv=A=None."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    req_env = {
        "GDN2_CUDA_BWD_DHU": "1",
        "GDN2_REQUIRE_CUDA_BWD_DHU": "1",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }

    # 1. K=128 (KDA path): must fail closed under REQUIRE=1, and yield cleanly under auto
    inp128 = _make_realistic_bwd_dhu_inputs(
        1,
        128,
        4,
        4,
        128,
        128,
        device=device,
        gk_is_last_only=False,
        gk_dtype=torch.float32,
        dht_dtype=torch.float32,
        has_h0=True,
        has_dht=True,
        fuse_dv=False,
        seed=6201,
    )
    q128, k128, w128, do128, gk128 = inp128["q"], inp128["k"], inp128["w"], inp128["do"], inp128["gk"]
    h0_128, dht128, dv128 = inp128["h0"], inp128["dht"], inp128["dv"]
    assert q128 is not None and k128 is not None and w128 is not None
    assert do128 is not None and gk128 is not None and dv128 is not None

    with _temp_env(req_env):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_BWD_DHU=1"):
            chunk_gated_delta_rule_bwd_dhu(
                q=q128, k=k128, w=w128, do=do128, dv=dv128, gk=gk128, h0=h0_128, dht=dht128, chunk_size=64
            )

    with _temp_env(
        {
            "GDN2_CUDA_BWD_DHU": "auto",
            "GDN2_REQUIRE_CUDA_BWD_DHU": "0",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
        }
    ):
        get_gdn2_cuda_stats(reset=True)
        dh_128, dh0_128, dv2_128 = chunk_gated_delta_rule_bwd_dhu(
            q=q128, k=k128, w=w128, do=do128, dv=dv128, gk=gk128, h0=h0_128, dht=dht128, chunk_size=64
        )
        st128 = get_gdn2_cuda_stats()
        assert st128["bwd_dhu_hits"] == 0, f"K=128 KDA must not route to CUDA bwd_dhu: {st128}"
        dh_r128, dh0_r128, dv2_r128 = _golden_bwd_dhu_fp32(
            q=q128,
            k=k128,
            w=w128,
            do=do128,
            dv=dv128,
            gk=gk128,
            h0=h0_128,
            dht=dht128,
            scale=None,
            A=None,
            gk_is_last_only=False,
        )
        assert_parity(dh_128, dh_r128, atol=3e-2, rtol=3e-2, min_cos=0.999, name="k128.dh")
        assert_parity(dv2_128, dv2_r128, atol=3e-2, rtol=3e-2, min_cos=0.999, name="k128.dv2")
        assert dh0_128 is not None and dh0_r128 is not None
        assert_parity(dh0_128, dh0_r128, atol=3e-2, rtol=3e-2, min_cos=0.999, dtype="fp32", name="k128.dh0")

    # 2. K=64 unsupported options: state_v_first=True, cu_seqlens!=None, chunk_size=32, dv=A=None
    inp64 = _make_realistic_bwd_dhu_inputs(
        1,
        128,
        4,
        4,
        64,
        128,
        device=device,
        gk_is_last_only=False,
        gk_dtype=torch.float32,
        dht_dtype=torch.float32,
        has_h0=True,
        has_dht=True,
        fuse_dv=False,
        seed=6202,
    )
    q64, k64, w64, do64, gk64 = inp64["q"], inp64["k"], inp64["w"], inp64["do"], inp64["gk"]
    h0_64, dht64, dv64 = inp64["h0"], inp64["dht"], inp64["dv"]
    assert q64 is not None and k64 is not None and w64 is not None
    assert do64 is not None and gk64 is not None and dv64 is not None

    with _temp_env(req_env):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_BWD_DHU=1"):
            chunk_gated_delta_rule_bwd_dhu(
                q=q64,
                k=k64,
                w=w64,
                do=do64,
                dv=dv64,
                gk=gk64,
                h0=h0_64,
                dht=dht64,
                state_v_first=True,
                chunk_size=64,
            )

        cu_seqlens = torch.tensor([0, 64, 128], device=device, dtype=torch.long)
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_BWD_DHU=1"):
            chunk_gated_delta_rule_bwd_dhu(
                q=q64,
                k=k64,
                w=w64,
                do=do64,
                dv=dv64,
                gk=gk64,
                h0=h0_64,
                dht=dht64,
                cu_seqlens=cu_seqlens,
                chunk_size=64,
            )

        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_BWD_DHU=1"):
            chunk_gated_delta_rule_bwd_dhu(
                q=q64,
                k=k64,
                w=w64,
                do=do64,
                dv=dv64,
                gk=gk64,
                h0=h0_64,
                dht=dht64,
                chunk_size=32,
            )

        with pytest.raises(ValueError, match="requires either dv or A"):
            chunk_gated_delta_rule_bwd_dhu(
                q=q64,
                k=k64,
                w=w64,
                do=do64,
                dv=None,
                gk=gk64,
                h0=h0_64,
                dht=dht64,
                A=None,
                chunk_size=64,
            )


@pytest.mark.gpu
def test_cuda_bwd_dhu_cubin_resources_gpu() -> None:
    """Audit M2 compiled CUDA kernel resources via cuobjdump: LOCAL==0, STACK==0, SHARED<=48 KiB."""
    require_cuda()
    from speed.gdn2.cuda_kernels import inspect_gdn2_cuda_kernel_resources

    res = inspect_gdn2_cuda_kernel_resources("gdn2_bwd_dhu_kernel")
    assert int(res["count"]) >= 4, f"Expected >= 4 M2 template instantiations, got {res}"
    assert int(res["max_LOCAL"]) == 0, f"M2 CUDA kernel spilled to LOCAL: {res}"
    assert int(res["max_STACK"]) == 0, f"M2 CUDA kernel used STACK: {res}"
    assert int(res["max_SHARED"]) <= 49152, f"M2 CUDA kernel exceeded 48 KiB SMEM: {res}"


@pytest.mark.gpu
@pytest.mark.parametrize("T", [197, 256])
def test_cuda_bwd_dhu_chunk_gdn2_recompute_lifecycle_gpu(T: int) -> None:
    """L2: chunk_gdn2_fwd + chunk_gdn2_bwd (disable_recompute=False, gk_is_last_only, lower_bound=-5.0)."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd, get_gdn2_bwd_stats
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    B, H, K, V = 2, 4, 64, 128
    scale = K ** -0.5
    lower_bound = -5.0
    b_scale = 2.0
    poison_cuda_allocator(device)

    gen = torch.Generator(device=device)
    gen.manual_seed(6300 + T)
    q_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    k_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    q = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k = (k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    v = (torch.randn((B, T, H, V), device=device, generator=gen, dtype=torch.float32) * 0.4).to(
        torch.bfloat16
    )

    a_log = torch.empty((H,), device=device, dtype=torch.float32)
    a_log[:3] = torch.linspace(0.65, 1.2, 3, device=device)
    a_log[3:] = torch.linspace(-0.85, -0.25, H - 3, device=device)
    dt_bias = torch.randn((H * K,), device=device, generator=gen, dtype=torch.float32) * 0.35 - 0.15
    g_org = (torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32) * 0.6 - 0.5).to(
        torch.bfloat16
    )
    b = (torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32) * 0.7 - 0.5).to(
        torch.bfloat16
    )
    w_gate = (torch.randn((B, T, H, V), device=device, generator=gen, dtype=torch.float32) * 0.75).to(
        torch.bfloat16
    )
    h0 = torch.randn((B, H, K, V), device=device, generator=gen, dtype=torch.float32) * 0.2
    do = (torch.randn((B, T, H, V), device=device, generator=gen, dtype=torch.float32) * 0.35).to(
        torch.bfloat16
    )
    dht = torch.randn((B, H, K, V), device=device, generator=gen, dtype=torch.float32) * 0.25

    ref = _golden_gdn2_recurrent_autograd_fp32(
        q=q,
        k=k,
        v=v,
        b=b,
        w_gate=w_gate,
        g_org=g_org,
        A_log=a_log,
        dt_bias=dt_bias,
        initial_state=h0,
        do=do,
        dht=dht,
        scale=scale,
        lower_bound=lower_bound,
        b_scale=b_scale,
        fuse_b=True,
        fuse_w=True,
    )

    def _run_chunk_bwd(*, use_bwd_dhu_cuda: bool):
        env = {
            "GDN2_CUDA_BWD_DHU": "1" if use_bwd_dhu_cuda else "0",
            "GDN2_REQUIRE_CUDA_BWD_DHU": "1" if use_bwd_dhu_cuda else "0",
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
                lower_bound=lower_bound,
                use_gate_in_kernel=True,
                A_log=a_log,
                dt_bias=dt_bias,
                disable_recompute=False,
                use_bw_sigmoid_in_kernel=True,
                use_w_sigmoid_in_kernel=True,
                b_scale=b_scale,
            )
            assert g_saved is None and w_wy is None and u_wy is None and qg is None and kg is None
            assert v_new is None and h is None

            get_gdn2_cuda_stats(reset=True)
            get_gdn2_bwd_stats(reset=True)
            get_delta_h_wave17_stats(reset=True)
            grads = chunk_gdn2_bwd(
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
                lower_bound=lower_bound,
                use_gate_in_kernel=True,
                A_log=a_log,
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
                b_scale=b_scale,
            )
            return o, ht, grads, get_gdn2_cuda_stats(), get_gdn2_bwd_stats(), get_delta_h_wave17_stats()

    _o_off, _ht_off, grads_off, cu_off, _bwd_off, w17_off = _run_chunk_bwd(use_bwd_dhu_cuda=False)
    o_on, ht_on, grads_on, cu_on, bwd_on, w17_on = _run_chunk_bwd(use_bwd_dhu_cuda=True)

    assert cu_off["bwd_dhu_hits"] == 0 and w17_off["bwd_dhu_cuda_hits"] == 0
    assert cu_on["bwd_dhu_hits"] == 1 and cu_on["bwd_dhu_fallback_hits"] == 0, cu_on
    assert cu_on["wy_intra_bwd_hits"] == 1 and cu_on["wy_intra_bwd_fallback_hits"] == 0, cu_on
    assert w17_on["bwd_dhu_cuda_hits"] == 1 and w17_on["bwd_dhu_cuda_fallbacks"] == 0, w17_on
    assert w17_on["bwd_dhu_gk_last_only_hits"] == 1, w17_on
    assert bwd_on["bwd_g_last_only_hits"] == 1, bwd_on

    assert_parity(o_on, ref["o"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"l2_recomp.T{T}.o")
    assert_parity(ht_on, ref["ht"], atol=4e-2, rtol=4e-2, min_cos=0.999, dtype="fp32", name=f"l2_recomp.T{T}.ht")
    names = ("dq", "dk", "dv", "db", "dw", "dg", "dh0", "dA_log", "dt_bias")
    for nm, act, off_t, dt_s in zip(names, grads_on, grads_off, ("bf16",) * 6 + ("fp32",) * 3):
        ref_t = ref[nm]
        assert act is not None and off_t is not None and ref_t is not None
        assert_grad_parity(
            act, ref_t, atol=6e-2, rtol=6e-2, min_cos=0.998, max_rel_l2=3e-2, dtype=dt_s, name=f"l2_recomp.T{T}.{nm}_vs_fp32"
        )
        assert_grad_parity(
            act, off_t, atol=4e-2, rtol=4e-2, min_cos=0.999, max_rel_l2=2e-2, dtype=dt_s, name=f"l2_recomp.T{T}.{nm}_vs_triton"
        )


@pytest.mark.gpu
@pytest.mark.parametrize("T", [197, 256])
def test_gdn2_attention_phase2_cuda_full_lifecycle_parity_gpu(T: int) -> None:
    """L2 GDN2Attention: Phase 1+2 CUDA ON vs OFF full forward+backward lifecycle parity & counters."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, C, H = 1, 256, 4
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", C),
        ("n_head", H),
        ("block_size", max(256, T)),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 64),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", H),
        ("gdn2_bw_rank", 64),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_beta_guard", False),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("gdn2_internal_recompute_mode", "core"),
        ("gdn2_disable_internal_recompute", "0"),
        ("gdn2_recompute_lowrank_gates", "0"),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(6400 + T)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    a_log = torch.empty((H,), device=device, dtype=torch.float32)
    a_log[:3] = torch.linspace(0.65, 1.2, 3, device=device)
    a_log[3:] = torch.linspace(-0.85, -0.25, H - 3, device=device)
    base.A_log.data = a_log
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(dtype)
    dy0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(dtype)

    def _run(*, cuda_on: bool):
        poison_cuda_allocator(device)
        flag = "1" if cuda_on else "0"
        env = {
            "GDN2_CUDA_CONV_NORM_FWD": flag,
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": flag,
            "GDN2_CUDA_CONV_NORM_BWD": flag,
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": flag,
            "GDN2_CUDA_WY_INTRA_BWD": flag,
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": flag,
            "GDN2_CUDA_BWD_DHU": flag,
            "GDN2_REQUIRE_CUDA_BWD_DHU": flag,
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "0",
            "GDN2_CUDA_RECOMPUTE_GATE_WY": "0",
            "GDN2_CUDA_RMSNORM_GATE_BWD": "0",
            "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_CUDA_BWD_CP_FUSED": "0",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
        }
        with _temp_env(env):
            mod = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
            mod.A_log.data = mod.A_log.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
            mod.load_state_dict(base_sd)
            install_gdn2_optimizations(mod, cfg)
            mod.train()
            mod.zero_grad(set_to_none=True)

            get_gdn2_cuda_stats(reset=True)
            get_delta_h_wave17_stats(reset=True)
            xi = x0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return (
                yi.detach().clone(),
                xi.grad.detach().clone(),
                grads,
                get_gdn2_cuda_stats(),
                get_delta_h_wave17_stats(),
            )

    y_off, dx_off, grads_off, cu_off, w17_off = _run(cuda_on=False)
    y_on, dx_on, grads_on, cu_on, w17_on = _run(cuda_on=True)

    # Pure FP32 unfused PyTorch oracle so CUDA is never penalized for Triton's BF16 truncation drift
    cfg_fp32 = GPTConfig()
    for k, v in cfg.__dict__.items():
        setattr(cfg_fp32, k, v)
    cfg_fp32.gdn2_fused = False
    mod_fp32 = GDN2Attention(cfg_fp32, layer_idx=0).to(device=device, dtype=torch.float32)
    mod_fp32.load_state_dict({k: v.float() for k, v in base_sd.items()})
    mod_fp32.train()
    mod_fp32.zero_grad(set_to_none=True)
    x_fp32 = x0.detach().float().requires_grad_(True)
    y_fp32 = mod_fp32(x_fp32)
    y_fp32.backward(dy0.float())
    dx_fp32 = x_fp32.grad.detach().clone()
    grads_fp32 = {n: p.grad.detach().clone() for n, p in mod_fp32.named_parameters() if p.grad is not None}

    assert all(
        cu_off[k] == 0
        for k in ("conv_fwd_hits", "conv_bwd_bf16_hits", "wy_intra_bwd_hits", "bwd_dhu_hits")
    ), cu_off
    assert w17_off["bwd_dhu_cuda_hits"] == 0

    assert cu_on["conv_fwd_hits"] >= 1 and cu_on["conv_fwd_fallback_hits"] == 0, cu_on
    assert cu_on["conv_bwd_bf16_hits"] >= 1 and cu_on["conv_bwd_fallback_hits"] == 0, cu_on
    assert cu_on["wy_intra_bwd_hits"] >= 1 and cu_on["wy_intra_bwd_fallback_hits"] == 0, cu_on
    assert cu_on["bwd_dhu_hits"] >= 1 and cu_on["bwd_dhu_fallback_hits"] == 0, cu_on
    assert w17_on["bwd_dhu_cuda_hits"] >= 1 and w17_on["bwd_dhu_cuda_fallbacks"] == 0, w17_on

    assert_parity(y_on, y_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"attn_p2.T{T}.y")
    assert_grad_parity(dx_on, dx_off, atol=5e-2, rtol=5e-2, min_cos=0.998, name=f"attn_p2.T{T}.dx")
    assert set(grads_on.keys()) == set(grads_off.keys())
    for nm in sorted(grads_off):
        if nm in ("A_log", "dt_bias") and nm in grads_fp32:
            # Verify CUDA directly against pure FP32 unfused oracle + accuracy-monotonic triangle vs Triton
            assert_grad_parity(
                grads_on[nm],
                grads_fp32[nm],
                atol=6e-2,
                rtol=6e-2,
                min_cos=0.998,
                max_rel_l2=3e-2,
                dtype="bf16",
                name=f"attn_p2.T{T}.{nm}_vs_fp32",
            )
            m_cu = compute_parity_metrics(grads_on[nm], grads_fp32[nm])
            m_tr = compute_parity_metrics(grads_off[nm], grads_fp32[nm])
            m_ct = compute_parity_metrics(grads_on[nm], grads_off[nm])
            assert m_cu["rel_l2"] <= m_tr["rel_l2"] + 1e-2, (
                f"attn_p2.T{T}.{nm}: CUDA regressed vs Triton against FP32 ({m_cu['rel_l2']:.6g} > {m_tr['rel_l2']:.6g})"
            )
            assert m_ct["cos_sim"] >= 0.998, f"attn_p2.T{T}.{nm}: CUDA vs Triton cos_sim={m_ct['cos_sim']:.6f}"
        else:
            assert_grad_parity(
                grads_on[nm],
                grads_off[nm],
                atol=6e-2,
                rtol=6e-2,
                min_cos=0.998,
                max_rel_l2=3e-2,
                dtype="bf16",
                name=f"attn_p2.T{T}.{nm}",
            )
