"""L0/L1/L2 tests for CUDA CP-fused GDN-2 backward (`bwd_cp_fused`).

Covers:
  - L0 CPU: `can_use_cuda_bwd_cp_fused` disabled mode and fail-closed `REQUIRE=1`,
    plus `g_is_last_only=False` shape-mismatch fail-closed guard.
  - L1 GPU (direct M1b): `run_cuda_bwd_cp_fused` with GQA (`H=4, HV=8`), strided
    `b`/`w_gate` views (with NaN-poisoned neighbor cols), `NT=32` (`P_bwd=4`) against
    an independent pure-PyTorch FP32 GQA recurrent autograd reference.
  - L1 `cuobjdump` audit: `gdn2_bwd_cp_fused_kernel` (`LOCAL==0, STACK==0`).
  - L2 GPU (Opt-3 No-Recomp `-w_wy` + `cp.async` overlap + `CPCache` handoff):
      * Non-multiple-of-64 `T in (65, 193)` and `T=512` across GQA (`H=4, HV=8`) and
        multi-head (`H=20, HV=20`), `fuse_bw_sigmoid=True/False`, `beta_guard=True/False`,
        verifying all 9 outputs (`dq, dk, dv, db, dw, dg, dh0, dA, dbias`) vs M1a and
        independent FP32 recurrent autograd, with `cp_cache_bwd_hits == 1, misses == 0`.
      * `NT=32` (`T=2048`, `P_bwd=4`) and `NT=64` (`T=4096`, `P_bwd=8`) under BOTH
        `GDN2_INTRACARD_CP=1` and `GDN2_INTRACARD_CP=0`, comparing M1b
        (`GDN2_REQUIRE_CUDA_BWD_CP_FUSED=1`) against M1a (`GDN2_CUDA_BWD_CP_FUSED=0`)
        AND independent FP32 recurrent autograd.
      * Full forward -> recompute/replay -> backward `GDN2Attention` lifecycle with
        `GDN2_INTRACARD_CP=1`, `PARTITIONS=4` (`T=2048`, outer-ckpt + `h_only`) and
        `PARTITIONS=auto` (`T=4096`, outer-ckpt), asserting `cp_cache_bwd_hits > 0`,
        `cp_cache_misses == 0`, `fwd_h_o_rmsnorm_cp_hits > 0`, `bwd_cp_fused_hits > 0`,
        `rmsnorm_gate_bwd_hits > 0`, and tight ON vs OFF output + all-param grad parity.
      * Seamless fallback to Triton when `NT < 32` (`T=512, NT=8`):
        `bwd_cp_fused_fallback_hits > 0`, `last_fallback_reason == "nt_lt_32"`.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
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
    require_fla,
    require_triton,
)


def _assert_bwd_cp_fused_vs_triton_and_fp32(
    *,
    tag: str,
    grads_m1b: tuple[torch.Tensor | None, ...],
    grads_triton: tuple[torch.Tensor | None, ...],
    ref_list: tuple[torch.Tensor | None, ...],
    fp32_atol: float = 7e-2,
    fp32_cos: float = 0.997,
    fp32_l2: float = 3.5e-2,
) -> None:
    """Compare CUDA M1b against Triton fallback AND independent FP32 recurrent autograd.

    Enforces strict M1b-vs-Triton parity on (dq, dk, dv, db, dw, dg, dh0) and strict
    FP32-oracle + accuracy-monotonic triangle checks on (dA, dbias) so CUDA M1b is
    never penalized for Triton's BF16 dh roundtrip drift while proving zero regression.
    """
    names = ("dq", "dk", "dv", "db", "dw", "dg", "dh0", "dA", "dbias")
    for nm, g_b, g_t, g_r in zip(names, grads_m1b, grads_triton, ref_list):
        assert g_b is not None and g_t is not None and g_r is not None, (tag, nm)
        assert g_b.dtype == g_t.dtype and tuple(g_b.shape) == tuple(g_t.shape), (
            tag, nm, g_b.dtype, g_t.dtype, g_b.shape, g_t.shape
        )
        prec = "fp32" if g_b.dtype == torch.float32 else "bf16"
        assert_grad_parity(
            g_b, g_r, atol=fp32_atol, rtol=fp32_atol, min_cos=fp32_cos, max_rel_l2=fp32_l2,
            dtype=prec, name=f"{tag}.fp32.{nm}",
        )
        if nm in ("dA", "dbias"):
            m_cu = compute_parity_metrics(g_b, g_r)
            m_tr = compute_parity_metrics(g_t, g_r)
            m_ct = compute_parity_metrics(g_b, g_t)
            assert m_cu["rel_l2"] <= max(m_tr["rel_l2"] + 1.5e-2, 3e-2), (
                f"{tag}.{nm}: CUDA M1b regressed vs Triton against FP32 "
                f"(m_cu={m_cu['rel_l2']:.6g} > m_tr={m_tr['rel_l2']:.6g}, m_ct={m_ct['rel_l2']:.6g})"
            )
            min_ct_cos = 0.995 if fp32_cos >= 0.997 else 0.99
            assert m_ct["cos_sim"] >= min_ct_cos, (
                f"{tag}.{nm}: CUDA M1b vs Triton cos_sim={m_ct['cos_sim']:.6f} < {min_ct_cos} "
                f"(m_cu={m_cu['rel_l2']:.6g}, m_tr={m_tr['rel_l2']:.6g})"
            )
        else:
            assert_grad_parity(
                g_b, g_t, atol=6e-2, rtol=6e-2, min_cos=0.998, max_rel_l2=3e-2,
                dtype=prec, name=f"{tag}.triton.{nm}",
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


def _make_gdn2_inputs(
    *,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    device: torch.device,
    lower_bound: float | None = -5.0,
    has_bias: bool = True,
    fuse_b: bool = True,
    fuse_w: bool = True,
    b_scale: float = 1.0,
    seed: int = 7100,
) -> dict[str, torch.Tensor | None]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    q_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    k_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    q = (q_raw * torch.rsqrt((q_raw * q_raw).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k = (k_raw * torch.rsqrt((k_raw * k_raw).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    v = (torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.35).to(torch.bfloat16)

    # ~70% strong, ~30% weak decay heads
    n_weak = max(1, round(H * 0.3))
    n_strong = max(1, H - n_weak)
    a_log = torch.empty((H,), device=device, dtype=torch.float32)
    a_log[:n_strong] = torch.linspace(0.65, 1.15, n_strong, device=device)
    a_log[n_strong:] = torch.linspace(-0.9, -0.3, H - n_strong, device=device)

    g_org_f = torch.empty((B, T, H, K), device=device, dtype=torch.float32)
    g_org_f[:, :, :n_strong, :] = torch.randn((B, T, n_strong, K), device=device, generator=gen) * 0.5 - 0.4
    g_org_f[:, :, n_strong:, :] = torch.randn((B, T, H - n_strong, K), device=device, generator=gen) * 0.4 - 2.5

    dt_bias = (
        (torch.randn((H * K,), device=device, generator=gen) * 0.3 - 0.2).contiguous()
        if has_bias
        else None
    )
    b_logits = torch.randn((B, T, H, K), device=device, generator=gen) * 0.6 - 0.4
    w_logits = torch.randn((B, T, HV, V), device=device, generator=gen) * 0.6
    b = (b_logits.to(torch.bfloat16) if fuse_b else (torch.sigmoid(b_logits) * float(b_scale)).to(torch.bfloat16))
    w_gate = (w_logits.to(torch.bfloat16) if fuse_w else torch.sigmoid(w_logits).to(torch.bfloat16))
    h0 = (torch.randn((B, HV, K, V), device=device, generator=gen) * 0.15).contiguous()
    do = (torch.randn((B, T, HV, V), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    dht = (torch.randn((B, HV, K, V), device=device, generator=gen) * 0.2).contiguous()

    return {
        "q": q.contiguous(),
        "k": k.contiguous(),
        "v": v.contiguous(),
        "b": b.contiguous(),
        "w_gate": w_gate.contiguous(),
        "g_org": g_org_f.to(torch.bfloat16).contiguous(),
        "A_log": a_log.contiguous(),
        "dt_bias": dt_bias,
        "h0": h0,
        "do": do.contiguous(),
        "dht": dht,
    }


def _golden_gdn2_gqa_recurrent_autograd_fp32(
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
    beta_guard: bool = False,
    beta_guard_margin: float = 0.9,
    beta_guard_b_is_logits: bool = True,
) -> dict[str, torch.Tensor | None]:
    """Independent pure-PyTorch FP32 GQA recurrent forward + autograd backward oracle."""
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    groups = HV // H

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
        else torch.zeros((B, HV, K, V), device=q.device, dtype=torch.float32, requires_grad=True)
    )

    gs = gf if dtf is None else (gf + dtf.view(1, 1, H, K))
    a_exp = Af.view(1, 1, H, 1).exp()
    g_step = float(lower_bound) * torch.sigmoid(a_exp * gs) if lower_bound is not None else (-a_exp * F.softplus(gs))
    if beta_guard:
        from speed.gdn2.native import gdn2_apply_beta_guard

        b_pre = torch.sigmoid(bf) if beta_guard_b_is_logits else bf
        b_act = gdn2_apply_beta_guard(
            b_pre, kf, g_step, qk_l2normed=True, margin=float(beta_guard_margin)
        )
    else:
        b_act = torch.sigmoid(bf) * float(b_scale) if fuse_b else bf
    w_act = torch.sigmoid(wf) if fuse_w else wf

    q_hv = (qf.repeat_interleave(groups, dim=2) if groups > 1 else qf) * float(scale)
    k_hv = kf.repeat_interleave(groups, dim=2) if groups > 1 else kf
    b_hv = b_act.repeat_interleave(groups, dim=2) if groups > 1 else b_act
    g_hv = g_step.repeat_interleave(groups, dim=2) if groups > 1 else g_step

    state = h0f
    outs = []
    for t in range(T):
        state = state * g_hv[:, t].exp().unsqueeze(-1)
        erase = torch.einsum("bhk,bhkv->bhv", b_hv[:, t] * k_hv[:, t], state)
        state = state + k_hv[:, t].unsqueeze(-1) * (w_act[:, t] * vf[:, t] - erase).unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", q_hv[:, t], state))

    o = torch.stack(outs, dim=1)
    loss = (o * do.detach().float()).sum()
    if dht is not None:
        loss = loss + (state * dht.detach().float()).sum()

    targets = [qf, kf, vf, bf, wf, gf, h0f, Af] + ([dtf] if dtf is not None else [])
    grads = torch.autograd.grad(loss, targets)
    return {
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


@pytest.mark.cpu
def test_cuda_bwd_cp_fused_eligibility_cpu() -> None:
    """L0 CPU: verify disabled mode and fail-closed REQUIRE=1 on CPU."""
    from speed.gdn2 import cuda_kernels as mod

    B, T, H, HV, K, V = 1, 64, 4, 4, 64, 128
    NT = 1
    kw = dict(
        qg=torch.randn((B, T, H, K), dtype=torch.bfloat16),
        kg=torch.randn((B, T, H, K), dtype=torch.bfloat16),
        w_wy=torch.randn((B, T, HV, K), dtype=torch.bfloat16),
        g_last=torch.randn((B, NT, H, K), dtype=torch.float32),
        gk_is_last_only=True,
        Aqk=torch.randn((B, T, H, 64), dtype=torch.bfloat16),
        q=torch.randn((B, T, H, K), dtype=torch.bfloat16),
        k=torch.randn((B, T, H, K), dtype=torch.bfloat16),
        v=torch.randn((B, T, HV, V), dtype=torch.bfloat16),
        b=torch.randn((B, T, H, K), dtype=torch.bfloat16),
        w_gate=torch.randn((B, T, HV, V), dtype=torch.bfloat16),
        g_org=torch.randn((B, T, H, K), dtype=torch.bfloat16),
        Akk=torch.randn((B, T, H, 64), dtype=torch.bfloat16),
        h=torch.randn((B, NT, HV, K, V), dtype=torch.bfloat16),
        do_tensor=torch.randn((B, T, HV, V), dtype=torch.bfloat16),
        A_log=torch.randn((H,), dtype=torch.float32),
    )
    with _temp_env({"GDN2_CUDA_BWD_CP_FUSED": "0"}):
        ok, reason = mod.can_use_cuda_bwd_cp_fused(**kw)
        assert not ok and reason.startswith("disabled_by_env")
    with _temp_env({"GDN2_CUDA_BWD_CP_FUSED": "1", "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "1"}):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_BWD_CP_FUSED=1"):
            mod.can_use_cuda_bwd_cp_fused(**kw)


@pytest.mark.cpu
@pytest.mark.triton
def test_chunk_gdn2_bwd_g_is_last_only_shape_mismatch_fail_closed_cpu() -> None:
    """L0 CPU regression: chunk_gdn2_bwd must fail closed on g_is_last_only=False with (B, NT, H, K) g."""
    require_triton()
    require_fla()
    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd

    B, T, NT, H, K, V = 1, 128, 2, 4, 64, 128
    q = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    v = torch.randn((B, T, H, V), dtype=torch.bfloat16)
    b = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    w_gate = torch.randn((B, T, H, V), dtype=torch.bfloat16)
    Aqk = torch.randn((B, T, H, 64), dtype=torch.bfloat16)
    Akk = torch.randn((B, T, H, 64), dtype=torch.bfloat16)
    do = torch.randn((B, T, H, V), dtype=torch.bfloat16)
    g_last = torch.zeros((B, NT, H, K), dtype=torch.float32)

    with pytest.raises(RuntimeError, match="g_is_last_only"):
        chunk_gdn2_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            w_gate=w_gate,
            Aqk=Aqk,
            Akk=Akk,
            scale=K ** -0.5,
            initial_state=None,
            do=do,
            dht=None,
            g=g_last,
            g_org=None,
            chunk_size=64,
            g_is_last_only=False,
        )


@pytest.mark.gpu
@pytest.mark.triton
def test_cuda_bwd_cp_fused_gqa_strided_direct_gpu() -> None:
    """L1 GPU: direct run_cuda_bwd_cp_fused with GQA (H=4, HV=8) & strided b/w_gate at NT=32."""
    device = require_cuda()
    require_triton()

    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_intracard_cp import prepare_bwd_boundary_states
    from speed.gdn2.cuda_kernels import can_use_cuda_bwd_cp_fused, run_cuda_bwd_cp_fused

    poison_cuda_allocator(device)
    B, T, H, HV, K, V = 1, 2048, 4, 8, 64, 128  # NT=32
    P_bwd = 4
    scale = K ** -0.5
    inp = _make_gdn2_inputs(
        B=B, T=T, H=H, HV=HV, K=K, V=V, device=device,
        lower_bound=-5.0, has_bias=True, fuse_b=True, fuse_w=True, b_scale=2.0, seed=7201,
    )
    q, k, v = inp["q"], inp["k"], inp["v"]
    b_contig, w_contig = inp["b"], inp["w_gate"]
    g_org, A_log, dt_bias = inp["g_org"], inp["A_log"], inp["dt_bias"]
    h0, do, dht = inp["h0"], inp["do"], inp["dht"]
    assert q is not None and k is not None and v is not None and b_contig is not None and w_contig is not None
    assert g_org is not None and A_log is not None and h0 is not None and do is not None and dht is not None

    # Pack b and w_gate into a strided buffer with NaN-poisoned neighbor cols
    packed_bw = torch.full((B, T, H * K + HV * V + 64), float("nan"), device=device, dtype=torch.bfloat16)
    packed_bw[:, :, : H * K].copy_(b_contig.reshape(B, T, H * K))
    packed_bw[:, :, H * K + 32 : H * K + 32 + HV * V].copy_(w_contig.reshape(B, T, HV * V))
    b_strided = packed_bw[:, :, : H * K].view(B, T, H, K)
    w_strided = packed_bw[:, :, H * K + 32 : H * K + 32 + HV * V].view(B, T, HV, V)
    assert not b_strided.is_contiguous() and not w_strided.is_contiguous()

    groups = HV // H
    q_hv = q.repeat_interleave(groups, dim=2)
    k_hv = k.repeat_interleave(groups, dim=2)
    b_hv = b_contig.repeat_interleave(groups, dim=2)
    g_hv = g_org.repeat_interleave(groups, dim=2)
    A_hv = A_log.repeat_interleave(groups)
    dt_hv = dt_bias.view(H, K).repeat_interleave(groups, dim=0).reshape(-1)

    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        _, _, g_last_hv, Aqk_hv, Akk_hv, w_wy, u_wy, qg_hv, kg_hv, _, h, _ = chunk_gdn2_fwd(
            q=q_hv, k=k_hv, v=v, g=g_hv, b=b_hv, w_gate=w_contig,
            scale=scale, initial_state=h0, output_final_state=True,
            chunk_size=64, safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            A_log=A_hv, dt_bias=dt_hv, disable_recompute=True,
            use_bw_sigmoid_in_kernel=True, use_w_sigmoid_in_kernel=True, b_scale=2.0,
        )

    qg = qg_hv[:, :, ::groups, :].contiguous()
    kg = kg_hv[:, :, ::groups, :].contiguous()
    dh_init_cp, bwd_win_raw, weak_bwd_raw = prepare_bwd_boundary_states(
        qg, kg, w_wy, do, None, Aqk_hv, g_last_hv, dht, scale, P_bwd, -14.4269504, True,
        skip_strong_in_prepare=True, use_v2=True,
    )
    bwd_win_len = bwd_win_raw.view(B, HV, P_bwd).contiguous()
    weak_bwd = weak_bwd_raw.view(B, HV).contiguous()

    with _temp_env({"GDN2_CUDA_BWD_CP_FUSED": "1", "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "1"}):
        ok, reason = can_use_cuda_bwd_cp_fused(
            qg=qg, kg=kg, w_wy=w_wy, g_last=g_last_hv, gk_is_last_only=True, Aqk=Aqk_hv,
            q=q, k=k, v=v, b=b_strided, w_gate=w_strided, g_org=g_org, Akk=Akk_hv,
            h=h, do_tensor=do, A_log=A_log, dt_bias=dt_bias,
            dh_init_cp=dh_init_cp, bwd_win_len=bwd_win_len, head_has_weak_bwd=weak_bwd,
            num_partitions=P_bwd,
        )
        assert ok and reason == "ok", (ok, reason)

    dq_cu, dk_cu, dv_cu, db_cu, dw_cu, dg_cu, dA_cu, dbias_cu, dh0_cu = run_cuda_bwd_cp_fused(
        qg=qg, kg=kg, w_wy=w_wy, g_last=g_last_hv, gk_is_last_only=True, Aqk=Aqk_hv,
        q=q, k=k, v=v, b=b_strided, w_gate=w_strided, g_org=g_org, Akk=Akk_hv,
        h=h, do_tensor=do, A_log=A_log, dt_bias=dt_bias,
        dh_init_cp=dh_init_cp, bwd_win_len=bwd_win_len, head_has_weak_bwd=weak_bwd,
        num_partitions=P_bwd, scale=scale, use_lower_bound=True, lower_bound=-5.0,
        b_scale=2.0, fuse_bw_sigmoid=True, fuse_w_sigmoid=True, need_dh0=True,
    )

    ref = _golden_gdn2_gqa_recurrent_autograd_fp32(
        q=q, k=k, v=v, b=b_contig, w_gate=w_contig, g_org=g_org, A_log=A_log, dt_bias=dt_bias,
        initial_state=h0, do=do, dht=dht, scale=scale, lower_bound=-5.0,
        b_scale=2.0, fuse_b=True, fuse_w=True,
    )

    for nm, act, g_ref in (
        ("dq", dq_cu, ref["dq"]),
        ("dk", dk_cu, ref["dk"]),
        ("dv", dv_cu, ref["dv"]),
        ("db", db_cu, ref["db"]),
        ("dw", dw_cu, ref["dw"]),
        ("dg", dg_cu, ref["dg"]),
    ):
        assert_grad_parity(act, g_ref, atol=6e-2, rtol=6e-2, min_cos=0.998, max_rel_l2=3e-2, dtype="bf16", name=f"gqa.{nm}")
    assert dh0_cu is not None and ref["dh0"] is not None
    assert_grad_parity(dh0_cu, ref["dh0"], atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=3e-2, dtype="fp32", name="gqa.dh0")
    assert_grad_parity(dA_cu, ref["dA_log"], atol=7e-2, rtol=7e-2, min_cos=0.997, max_rel_l2=3.5e-2, dtype="fp32", name="gqa.dA")
    assert dbias_cu is not None and ref["dt_bias"] is not None
    assert_grad_parity(dbias_cu, ref["dt_bias"], atol=7e-2, rtol=7e-2, min_cos=0.997, max_rel_l2=3.5e-2, dtype="fp32", name="gqa.dbias")


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("T,P_cp", [(2048, 4), (4096, 8)])
@pytest.mark.parametrize("cp_flag", ["1", "0"])
def test_cuda_bwd_cp_fused_vs_reference_and_fp32_e2e_gpu(T: int, P_cp: int, cp_flag: str) -> None:
    """L2 GPU: chunk_gdn2_bwd M1b (REQUIRE=1) vs M1a & FP32 at NT=32,64 with CP=1 and CP=0."""
    device = require_cuda()
    require_triton()

    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    poison_cuda_allocator(device)
    B, H, HV, K, V = 1, 4, 4, 64, 128
    scale = K ** -0.5
    inp = _make_gdn2_inputs(
        B=B, T=T, H=H, HV=HV, K=K, V=V, device=device,
        lower_bound=-5.0, has_bias=True, fuse_b=True, fuse_w=True, b_scale=1.0,
        seed=7300 + T + int(cp_flag),
    )
    q, k, v = inp["q"], inp["k"], inp["v"]
    b, w_gate, g_org = inp["b"], inp["w_gate"], inp["g_org"]
    A_log, dt_bias, h0, do, dht = inp["A_log"], inp["dt_bias"], inp["h0"], inp["do"], inp["dht"]
    assert q is not None and k is not None and v is not None and b is not None and w_gate is not None
    assert g_org is not None and A_log is not None and h0 is not None and do is not None and dht is not None

    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        _, _, g_fwd, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = chunk_gdn2_fwd(
            q=q, k=k, v=v, g=g_org, b=b, w_gate=w_gate,
            scale=scale, initial_state=h0, output_final_state=True,
            chunk_size=64, safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            A_log=A_log, dt_bias=dt_bias, disable_recompute=True,
            use_bw_sigmoid_in_kernel=True, use_w_sigmoid_in_kernel=True, b_scale=1.0,
        )

    bwd_kw = dict(
        q=q, k=k, v=v, b=b, w_gate=w_gate, Aqk=Aqk, Akk=Akk,
        scale=scale, initial_state=init_s, do=do, dht=dht,
        g=g_fwd, g_org=g_org, chunk_size=64, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias,
        w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg, v_new=v_new, h=h,
        disable_recompute=True, use_bw_sigmoid_in_kernel=True, use_w_sigmoid_in_kernel=True, b_scale=1.0,
    )

    # Triton reference (M1b OFF)
    with _temp_env({
        "GDN2_CUDA_BWD_CP_FUSED": "0",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "0",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }):
        grads_m1a = chunk_gdn2_bwd(**bwd_kw)

    # M1b under CP=1 or CP=0
    get_gdn2_cuda_stats(reset=True)
    with _temp_env({
        "GDN2_CUDA_BWD_CP_FUSED": "1",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "1",
        "GDN2_INTRACARD_CP": cp_flag,
        "GDN2_REQUIRE_INTRACARD_CP": cp_flag,
        "GDN2_INTRACARD_CP_PARTITIONS": str(P_cp),
    }):
        grads_m1b = chunk_gdn2_bwd(**bwd_kw)
    st = get_gdn2_cuda_stats()
    assert st["bwd_cp_fused_hits"] == 1, st
    assert st["bwd_cp_fused_fallback_hits"] == 0, st

    # Verify against BOTH Triton fallback and independent FP32 golden oracle across T=2048 & T=4096.
    ref = _golden_gdn2_gqa_recurrent_autograd_fp32(
        q=q, k=k, v=v, b=b, w_gate=w_gate, g_org=g_org, A_log=A_log, dt_bias=dt_bias,
        initial_state=h0, do=do, dht=dht, scale=scale, lower_bound=-5.0,
        b_scale=1.0, fuse_b=True, fuse_w=True,
    )
    ref_map = (
        ref["dq"], ref["dk"], ref["dv"], ref["db"], ref["dw"], ref["dg"],
        ref["dh0"], ref["dA_log"], ref["dt_bias"],
    )
    _assert_bwd_cp_fused_vs_triton_and_fp32(
        tag=f"T{T}.cp{cp_flag}",
        grads_m1b=grads_m1b,
        grads_triton=grads_m1a,
        ref_list=ref_map,
    )


@pytest.mark.gpu
@pytest.mark.triton
def test_cuda_bwd_cp_fused_beta_guard_and_nt_lt_32_fallback_gpu() -> None:
    """Verify beta_guard parity under M1b (T=2048) AND seamless fallback to M1a when NT < 32 (T=512)."""
    device = require_cuda()
    require_triton()

    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    poison_cuda_allocator(device)
    B, H, HV, K, V = 1, 4, 4, 64, 128
    scale = K ** -0.5

    # 1. NT < 32 (T=512 -> NT=8) MUST fall back cleanly to M1a
    inp_small = _make_gdn2_inputs(
        B=B, T=512, H=H, HV=HV, K=K, V=V, device=device, seed=7401
    )
    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        _, _, g_s, Aqk_s, Akk_s, w_s, u_s, qg_s, kg_s, vn_s, h_s, init_s = chunk_gdn2_fwd(
            q=inp_small["q"], k=inp_small["k"], v=inp_small["v"], g=inp_small["g_org"],
            b=inp_small["b"], w_gate=inp_small["w_gate"], scale=scale, initial_state=inp_small["h0"],
            output_final_state=True, chunk_size=64, safe_gate=True, lower_bound=-5.0,
            use_gate_in_kernel=True, A_log=inp_small["A_log"], dt_bias=inp_small["dt_bias"],
            disable_recompute=True, use_bw_sigmoid_in_kernel=True, use_w_sigmoid_in_kernel=True,
        )
    get_gdn2_cuda_stats(reset=True)
    with _temp_env({
        "GDN2_CUDA_BWD_CP_FUSED": "auto",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "0",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }):
        g_small = chunk_gdn2_bwd(
            q=inp_small["q"], k=inp_small["k"], v=inp_small["v"], b=inp_small["b"], w_gate=inp_small["w_gate"],
            Aqk=Aqk_s, Akk=Akk_s, scale=scale, initial_state=init_s, do=inp_small["do"], dht=inp_small["dht"],
            g=g_s, g_org=inp_small["g_org"], chunk_size=64, safe_gate=True, lower_bound=-5.0,
            use_gate_in_kernel=True, A_log=inp_small["A_log"], dt_bias=inp_small["dt_bias"],
            w_wy=w_s, u_wy=u_s, qg=qg_s, kg=kg_s, v_new=vn_s, h=h_s,
            disable_recompute=True, use_bw_sigmoid_in_kernel=True, use_w_sigmoid_in_kernel=True,
        )
    st_fb = get_gdn2_cuda_stats()
    assert st_fb["bwd_cp_fused_hits"] == 0, st_fb
    assert st_fb["bwd_cp_fused_fallback_hits"] > 0, st_fb
    assert st_fb["last_fallback_reason"] == "nt_lt_32", st_fb
    assert all(g_t is not None and torch.isfinite(g_t).all() for g_t in g_small), "NT<32 fallback produced non-finite grads"

    # 2. beta_guard=True under M1b (T=2048 -> NT=32) vs M1a
    inp_bg = _make_gdn2_inputs(B=B, T=2048, H=H, HV=HV, K=K, V=V, device=device, seed=7402)
    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        _, _, g_bg, Aqk_bg, Akk_bg, w_bg, u_bg, qg_bg, kg_bg, vn_bg, h_bg, init_bg = chunk_gdn2_fwd(
            q=inp_bg["q"], k=inp_bg["k"], v=inp_bg["v"], g=inp_bg["g_org"],
            b=inp_bg["b"], w_gate=inp_bg["w_gate"], scale=scale, initial_state=inp_bg["h0"],
            output_final_state=True, chunk_size=64, safe_gate=True, lower_bound=-5.0,
            use_gate_in_kernel=True, A_log=inp_bg["A_log"], dt_bias=inp_bg["dt_bias"],
            disable_recompute=True, use_bw_sigmoid_in_kernel=False, use_w_sigmoid_in_kernel=True,
            beta_guard=True, beta_guard_margin=0.9, beta_guard_b_is_logits=True,
        )
    bg_kw = dict(
        q=inp_bg["q"], k=inp_bg["k"], v=inp_bg["v"], b=inp_bg["b"], w_gate=inp_bg["w_gate"],
        Aqk=Aqk_bg, Akk=Akk_bg, scale=scale, initial_state=init_bg, do=inp_bg["do"], dht=inp_bg["dht"],
        g=g_bg, g_org=inp_bg["g_org"], chunk_size=64, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=inp_bg["A_log"], dt_bias=inp_bg["dt_bias"],
        w_wy=w_bg, u_wy=u_bg, qg=qg_bg, kg=kg_bg, v_new=vn_bg, h=h_bg,
        disable_recompute=True, use_bw_sigmoid_in_kernel=False, use_w_sigmoid_in_kernel=True,
        beta_guard=True, beta_guard_margin=0.9, beta_guard_b_is_logits=True,
    )
    with _temp_env({"GDN2_CUDA_BWD_CP_FUSED": "0", "GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        g_bg_m1a = chunk_gdn2_bwd(**bg_kw)
    get_gdn2_cuda_stats(reset=True)
    with _temp_env({"GDN2_CUDA_BWD_CP_FUSED": "1", "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "1", "GDN2_INTRACARD_CP": "0"}):
        g_bg_m1b = chunk_gdn2_bwd(**bg_kw)
    st_bg = get_gdn2_cuda_stats()
    assert st_bg["bwd_cp_fused_hits"] == 1, st_bg
    assert st_bg["bwd_cp_fused_fallback_hits"] == 0, st_bg
    ref_bg = _golden_gdn2_gqa_recurrent_autograd_fp32(
        q=inp_bg["q"], k=inp_bg["k"], v=inp_bg["v"], b=inp_bg["b"], w_gate=inp_bg["w_gate"],
        g_org=inp_bg["g_org"], A_log=inp_bg["A_log"], dt_bias=inp_bg["dt_bias"],
        initial_state=inp_bg["h0"], do=inp_bg["do"], dht=inp_bg["dht"], scale=scale,
        lower_bound=-5.0, b_scale=1.0, fuse_b=False, fuse_w=True,
        beta_guard=True, beta_guard_margin=0.9, beta_guard_b_is_logits=True,
    )
    _assert_bwd_cp_fused_vs_triton_and_fp32(
        tag="bg",
        grads_m1b=g_bg_m1b,
        grads_triton=g_bg_m1a,
        ref_list=(
            ref_bg["dq"], ref_bg["dk"], ref_bg["dv"], ref_bg["db"], ref_bg["dw"], ref_bg["dg"],
            ref_bg["dh0"], ref_bg["dA_log"], ref_bg["dt_bias"],
        ),
        fp32_atol=8e-2,
        fp32_cos=0.996,
        fp32_l2=4e-2,
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("cp_flag", ["1", "0"])
def test_cuda_bwd_cp_fused_da_dbias_shape_dtype_and_gqa_e2e_gpu(cp_flag: str) -> None:
    """L1/L2 GPU: verify dA_log/dt_bias shape+dtype restoration (bf16/multi-dim/None) AND L2 GQA HV>H under CP=1/0."""
    device = require_cuda()
    require_triton()

    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_intracard_cp import prepare_bwd_boundary_states
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats, run_cuda_bwd_cp_fused

    poison_cuda_allocator(device)
    B, T, H, HV, K, V, P_cp = 1, 2048, 4, 8, 64, 128, 4
    scale = K ** -0.5

    # Part 1: L1 shape & dtype restoration for A_log (bf16, (1,1,H,1)) and dt_bias (bf16, (H,K) AND None)
    inp = _make_gdn2_inputs(
        B=B, T=T, H=H, HV=HV, K=K, V=V, device=device,
        lower_bound=-5.0, has_bias=True, fuse_b=True, fuse_w=True, b_scale=1.0, seed=7501 + int(cp_flag),
    )
    q, k, v = inp["q"], inp["k"], inp["v"]
    b, w_gate, g_org = inp["b"], inp["w_gate"], inp["g_org"]
    h0, do, dht = inp["h0"], inp["do"], inp["dht"]
    A_log_bf16 = inp["A_log"].to(torch.bfloat16).view(1, 1, H, 1).contiguous()
    dt_bias_bf16 = inp["dt_bias"].to(torch.bfloat16).view(H, K).contiguous()

    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        _, _, g_fwd, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = chunk_gdn2_fwd(
            q=q, k=k, v=v, g=g_org, b=b, w_gate=w_gate,
            scale=scale, initial_state=h0, output_final_state=True,
            chunk_size=64, safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            A_log=A_log_bf16, dt_bias=dt_bias_bf16, disable_recompute=True,
            use_bw_sigmoid_in_kernel=True, use_w_sigmoid_in_kernel=True, b_scale=1.0,
        )

    qg_m1b = qg[:, :, :: (HV // H), :].contiguous() if qg.shape[2] == HV else qg.contiguous()
    kg_m1b = kg[:, :, :: (HV // H), :].contiguous() if kg.shape[2] == HV else kg.contiguous()
    w_wy_prep = w_wy.repeat_interleave(HV // H, dim=2).contiguous() if w_wy.shape[2] == H else w_wy.contiguous()
    g_prep = g_fwd.repeat_interleave(HV // H, dim=2) if g_fwd.shape[2] == H else g_fwd
    aqk_prep = Aqk.repeat_interleave(HV // H, dim=2) if Aqk.shape[2] == H else Aqk
    dh_cp, bwd_win, weak_bwd = prepare_bwd_boundary_states(
        qg_m1b, kg_m1b, w_wy_prep, do, None, aqk_prep, g_prep, dht, scale, P_cp, -14.4269504, True,
        skip_strong_in_prepare=True, use_v2=True,
    )
    dq_p1, *_, dA_bf16, dbias_bf16, _ = run_cuda_bwd_cp_fused(
        qg=qg_m1b, kg=kg_m1b, w_wy=w_wy_prep, g_last=g_fwd, gk_is_last_only=True, Aqk=Aqk,
        q=q, k=k, v=v, b=b, w_gate=w_gate, g_org=g_org, Akk=Akk, h=h, do_tensor=do,
        A_log=A_log_bf16, dt_bias=dt_bias_bf16, dh_init_cp=dh_cp,
        bwd_win_len=bwd_win.view(B, HV, P_cp).contiguous(), head_has_weak_bwd=weak_bwd.view(B, HV).contiguous(),
        num_partitions=P_cp, scale=scale, use_lower_bound=True, lower_bound=-5.0,
        b_scale=1.0, fuse_bw_sigmoid=True, fuse_w_sigmoid=True, need_dh0=True,
    )
    assert torch.isfinite(dq_p1).all(), "Part 1 dq_p1 contains NaN/Inf"
    assert dA_bf16.dtype == torch.bfloat16 and tuple(dA_bf16.shape) == (1, 1, H, 1), (dA_bf16.dtype, dA_bf16.shape)
    assert torch.isfinite(dA_bf16).all(), "Part 1 dA_bf16 contains NaN/Inf"
    assert dbias_bf16 is not None and dbias_bf16.dtype == torch.bfloat16 and tuple(dbias_bf16.shape) == (H, K)
    assert torch.isfinite(dbias_bf16).all(), "Part 1 dbias_bf16 contains NaN/Inf"

    dq_p1_nobias, *_, dA_nobias, dbias_none, _ = run_cuda_bwd_cp_fused(
        qg=qg_m1b, kg=kg_m1b, w_wy=w_wy_prep, g_last=g_fwd, gk_is_last_only=True, Aqk=Aqk,
        q=q, k=k, v=v, b=b, w_gate=w_gate, g_org=g_org, Akk=Akk, h=h, do_tensor=do,
        A_log=A_log_bf16, dt_bias=None, dh_init_cp=dh_cp,
        bwd_win_len=bwd_win.view(B, HV, P_cp).contiguous(), head_has_weak_bwd=weak_bwd.view(B, HV).contiguous(),
        num_partitions=P_cp, scale=scale, use_lower_bound=True, lower_bound=-5.0,
        b_scale=1.0, fuse_bw_sigmoid=True, fuse_w_sigmoid=True, need_dh0=False,
    )
    assert torch.isfinite(dq_p1_nobias).all(), "Part 1 dq_p1_nobias contains NaN/Inf"
    assert dA_nobias.dtype == torch.bfloat16 and tuple(dA_nobias.shape) == (1, 1, H, 1)
    assert torch.isfinite(dA_nobias).all(), "Part 1 dA_nobias contains NaN/Inf"
    assert dbias_none is None

    # Part 2: L2 chunk_gdn2_bwd with GQA (H=4, HV=8) at NT=32 under CP=1 and CP=0 vs M1a + FP32
    bwd_kw = dict(
        q=q, k=k, v=v, b=b, w_gate=w_gate, Aqk=Aqk, Akk=Akk,
        scale=scale, initial_state=init_s, do=do, dht=dht,
        g=g_fwd, g_org=g_org, chunk_size=64, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=A_log_bf16, dt_bias=dt_bias_bf16,
        w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg, v_new=v_new, h=h,
        disable_recompute=True, use_bw_sigmoid_in_kernel=True, use_w_sigmoid_in_kernel=True, b_scale=1.0,
    )
    with _temp_env({"GDN2_CUDA_BWD_CP_FUSED": "0", "GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        g_m1a = chunk_gdn2_bwd(**bwd_kw)

    get_gdn2_cuda_stats(reset=True)
    with _temp_env({
        "GDN2_CUDA_BWD_CP_FUSED": "1",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "1",
        "GDN2_INTRACARD_CP": cp_flag,
        "GDN2_REQUIRE_INTRACARD_CP": cp_flag,
        "GDN2_INTRACARD_CP_PARTITIONS": str(P_cp),
    }):
        g_m1b = chunk_gdn2_bwd(**bwd_kw)
    st = get_gdn2_cuda_stats()
    assert st["bwd_cp_fused_hits"] == 1 and st["bwd_cp_fused_fallback_hits"] == 0, st

    ref = _golden_gdn2_gqa_recurrent_autograd_fp32(
        q=q, k=k, v=v, b=b, w_gate=w_gate, g_org=g_org, A_log=A_log_bf16.view(H),
        dt_bias=dt_bias_bf16.view(H * K), initial_state=h0, do=do, dht=dht,
        scale=scale, lower_bound=-5.0, b_scale=1.0, fuse_b=True, fuse_w=True,
    )
    assert g_m1b[7].dtype == torch.bfloat16 and tuple(g_m1b[7].shape) == (1, 1, H, 1)
    assert g_m1b[8].dtype == torch.bfloat16 and tuple(g_m1b[8].shape) == (H, K)

    assert_grad_parity(
        dq_p1, ref["dq"], atol=7e-2, rtol=7e-2, min_cos=0.997, max_rel_l2=3.5e-2,
        dtype="bf16", name="part1.fp32.dq",
    )
    assert_grad_parity(
        dA_bf16, ref["dA_log"].view(1, 1, H, 1), atol=7e-2, rtol=7e-2, min_cos=0.997, max_rel_l2=3.5e-2,
        dtype="bf16", name="part1.fp32.dA",
    )
    assert_grad_parity(
        dbias_bf16, ref["dt_bias"].view(H, K), atol=7e-2, rtol=7e-2, min_cos=0.997, max_rel_l2=3.5e-2,
        dtype="bf16", name="part1.fp32.dbias",
    )

    ref_list = (
        ref["dq"], ref["dk"], ref["dv"], ref["db"], ref["dw"], ref["dg"],
        ref["dh0"], ref["dA_log"].view(1, 1, H, 1), ref["dt_bias"].view(H, K),
    )
    _assert_bwd_cp_fused_vs_triton_and_fp32(
        tag="gqa_l2",
        grads_m1b=g_m1b,
        grads_triton=g_m1a,
        ref_list=ref_list,
    )


@pytest.mark.gpu
def test_cuda_bwd_cp_fused_cubin_resources_gpu() -> None:
    """Audit M1b kernel: LOCAL==0, STACK==0."""
    require_cuda()
    from speed.gdn2.cuda_kernels import inspect_gdn2_cuda_kernel_resources

    for sym in ("gdn2_bwd_cp_fused_kernel", "gdn2_bwd_cp_reduce_da_dbias_kernel"):
        res = inspect_gdn2_cuda_kernel_resources(sym)
        assert int(res["count"]) >= 1, res
        assert int(res["max_LOCAL"]) == 0, f"{sym} spilled to LOCAL: {res}"
        assert int(res["max_STACK"]) == 0, f"{sym} used STACK: {res}"


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(
    "tag,T,H,HV,P_cp,fuse_bw_sigmoid,beta_guard",
    [
        ("T65_gqa4x8_sig1_bg0", 65, 4, 8, 2, True, False),
        ("T65_mh20x20_sig0_bg0", 65, 20, 20, 2, False, False),
        ("T193_gqa4x8_sig0_bg0", 193, 4, 8, 4, False, False),
        ("T193_mh20x20_sig1_bg0", 193, 20, 20, 4, True, False),
        ("T193_gqa4x8_bg1", 193, 4, 8, 4, False, True),
        ("T512_mh20x20_sig1_bg0", 512, 20, 20, 4, True, False),
        ("T512_mh20x20_bg1", 512, 20, 20, 4, False, True),
    ],
)
def test_cuda_bwd_cp_fused_tail_gqa_sigmoid_betaguard_parity_gpu(
    tag: str,
    T: int,
    H: int,
    HV: int,
    P_cp: int,
    fuse_bw_sigmoid: bool,
    beta_guard: bool,
) -> None:
    """L2 GPU (Opt-3): M1b no-recomp -w_wy + cp.async overlap + CPCache across T=65,193,512,
    GQA (H=4,HV=8) & multi-head (H=20,HV=20), fuse_bw_sigmoid=True/False, beta_guard=True/False.
    """
    device = require_cuda()
    require_triton()

    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from speed.gdn2.cuda_intracard_cp import GDN2IntraCPCache, get_intracard_cp_stats
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    poison_cuda_allocator(device)
    B, K, V = 1, 64, 128
    scale = K ** -0.5
    # When beta_guard=True: pass raw logits in `b` with beta_guard_b_is_logits=True and
    # fuse_w=True; amplify `b` contrast so beta_guard shrinkage is actively engaged.
    make_fuse_b = True if beta_guard else fuse_bw_sigmoid
    make_fuse_w = True if beta_guard else fuse_bw_sigmoid
    inp = _make_gdn2_inputs(
        B=B, T=T, H=H, HV=HV, K=K, V=V, device=device,
        lower_bound=-5.0, has_bias=True, fuse_b=make_fuse_b, fuse_w=make_fuse_w,
        b_scale=1.0, seed=7600 + T * 5 + H * 3 + HV + int(fuse_bw_sigmoid) * 2 + int(beta_guard),
    )
    q, k, v = inp["q"], inp["k"], inp["v"]
    b, w_gate, g_org = inp["b"], inp["w_gate"], inp["g_org"]
    A_log, dt_bias, h0, do, dht = inp["A_log"], inp["dt_bias"], inp["h0"], inp["do"], inp["dht"]
    assert q is not None and k is not None and v is not None and b is not None and w_gate is not None
    assert g_org is not None and A_log is not None and h0 is not None and do is not None and dht is not None
    if beta_guard:
        b = (b.float() * 4.0).to(torch.bfloat16).contiguous()

    eff_use_bw_sig = False if beta_guard else fuse_bw_sigmoid
    eff_use_w_sig = True if beta_guard else fuse_bw_sigmoid

    # Forward produces CPCache into cp_slot for direct handoff into M1b backward
    cp_slot: list = []
    cp_env = {
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_PARTITIONS": str(P_cp),
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-14.426950",
        "GDN2_INTRACARD_CP_CACHE": "1",
    }
    with _temp_env(cp_env):
        _, _, g_fwd, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = chunk_gdn2_fwd(
            q=q, k=k, v=v, g=g_org, b=b, w_gate=w_gate,
            scale=scale, initial_state=h0, output_final_state=True,
            chunk_size=64, safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            A_log=A_log, dt_bias=dt_bias, disable_recompute=True,
            use_bw_sigmoid_in_kernel=eff_use_bw_sig, use_w_sigmoid_in_kernel=eff_use_w_sig,
            b_scale=1.0, beta_guard=beta_guard, beta_guard_margin=0.9,
            beta_guard_b_is_logits=beta_guard, cp_cache_slot=cp_slot,
        )
    assert len(cp_slot) == 1 and isinstance(cp_slot[0], GDN2IntraCPCache), cp_slot

    bwd_kw = dict(
        q=q, k=k, v=v, b=b, w_gate=w_gate, Aqk=Aqk, Akk=Akk,
        scale=scale, initial_state=init_s, do=do, dht=dht,
        g=g_fwd, g_org=g_org, chunk_size=64, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias,
        w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg, v_new=v_new, h=h,
        disable_recompute=True,
        use_bw_sigmoid_in_kernel=eff_use_bw_sig, use_w_sigmoid_in_kernel=eff_use_w_sig,
        b_scale=1.0, beta_guard=beta_guard, beta_guard_margin=0.9,
        beta_guard_b_is_logits=beta_guard,
    )

    # Triton baseline (M1b OFF, CP OFF)
    with _temp_env({
        "GDN2_CUDA_BWD_CP_FUSED": "0",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "0",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }):
        grads_m1a = chunk_gdn2_bwd(**bwd_kw, cp_cache=None)

    # M1b under strict REQUIRE=1 + CPCache handoff + NaN allocator poisoning
    poison_cuda_allocator(device)
    get_gdn2_cuda_stats(reset=True)
    get_intracard_cp_stats(reset=True)
    with _temp_env({
        **cp_env,
        "GDN2_CUDA_BWD_CP_FUSED": "1",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "1",
    }):
        grads_m1b = chunk_gdn2_bwd(**bwd_kw, cp_cache=cp_slot[0])
    st = get_gdn2_cuda_stats()
    cp_st = get_intracard_cp_stats()
    assert st["bwd_cp_fused_hits"] == 1, (tag, st)
    assert st["bwd_cp_fused_fallback_hits"] == 0, (tag, st)
    assert cp_st["cp_cache_bwd_hits"] == 1, (tag, cp_st)
    assert cp_st["cp_cache_misses"] == 0 and cp_st["fallback_hits"] == 0, (tag, cp_st)

    # Independent pure-PyTorch FP32 recurrent autograd oracle (catches shared M1a/M1b bugs)
    ref = _golden_gdn2_gqa_recurrent_autograd_fp32(
        q=q, k=k, v=v, b=b, w_gate=w_gate, g_org=g_org, A_log=A_log, dt_bias=dt_bias,
        initial_state=h0, do=do, dht=dht, scale=scale, lower_bound=-5.0,
        b_scale=1.0, fuse_b=eff_use_bw_sig, fuse_w=eff_use_w_sig,
        beta_guard=beta_guard, beta_guard_margin=0.9, beta_guard_b_is_logits=beta_guard,
    )
    ref_list = (
        ref["dq"], ref["dk"], ref["dv"], ref["db"], ref["dw"], ref["dg"],
        ref["dh0"], ref["dA_log"], ref["dt_bias"],
    )
    fp32_atol = 8e-2 if beta_guard else 7e-2
    fp32_cos = 0.996 if beta_guard else 0.997
    fp32_l2 = 4e-2 if beta_guard else 3.5e-2
    _assert_bwd_cp_fused_vs_triton_and_fp32(
        tag=tag,
        grads_m1b=grads_m1b,
        grads_triton=grads_m1a,
        ref_list=ref_list,
        fp32_atol=fp32_atol,
        fp32_cos=fp32_cos,
        fp32_l2=fp32_l2,
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(
    "tag,T,p_cfg,outer_ckpt",
    [
        ("outer_ckpt_T2048_P4", 2048, "4", True),
        ("outer_ckpt_T4096_auto", 4096, "auto", True),
        ("h_only_recomp_T2048_P4", 2048, "4", False),
    ],
)
def test_gdn2_layer_full_lifecycle_cuda_cp_cache_gpu(
    tag: str, T: int, p_cfg: str, outer_ckpt: bool
) -> None:
    """L2 GPU (Opt-1/2/3): Full GDN2Attention forward -> recompute/replay -> backward lifecycle
    verifying CPCache handoff, M4b Forward CP, M2 Persistent Split-M, M1b bwd_cp_fused, and
    tight ON vs OFF output + all-parameter gradient parity under realistic 70/30 mixed decay.
    """
    device = require_cuda()
    require_triton()

    import torch.utils.checkpoint as torch_ckpt

    from fla.ops.kda.replay_cache import checkpoint_replay_contexts
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.cuda_intracard_cp import DEFAULT_DECAY_TOL_LOG2, get_intracard_cp_stats
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.native import gdn2_log_gate
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    B, H, K, V = 1, 8, 64, 128
    C = H * K  # 512
    dtype = torch.bfloat16

    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", C),
        ("n_head", H),
        ("block_size", T),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", K),
        ("gdn2_expand_v", float(V) / float(K)),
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
        ("gdn2_internal_recompute_mode", "core" if outer_ckpt else "h_only"),
        ("gdn2_disable_internal_recompute", "0"),
        ("gdn2_recompute_lowrank_gates", "0" if outer_ckpt else "1"),
        ("gdn2_checkpoint_exclude_o_proj", "0"),
        ("gdn2_outer_save_o_for_replay", "0"),
        ("activation_checkpoint_mode", "block" if outer_ckpt else "off"),
        ("kda_block_checkpoint", outer_ckpt),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(7700 + T + int(outer_ckpt))
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    # Realistic mixed decay distribution: ~75% strong/medium-decay heads + 25% weak-decay heads
    base.A_log.data = torch.zeros(H, device=device, dtype=torch.float32)
    dt_view = torch.empty((H, K), device=device, dtype=torch.float32)
    dt_view[:4].fill_(-3.8)   # 50% strong (~2 chunks to truncate)
    dt_view[4:6].fill_(-4.7)  # 25% medium-strong (~4 chunks to truncate)
    dt_view[6:].fill_(-8.0)   # 25% weak (full affine M_fwd / M_fwd^T merge across P=4)
    base.dt_bias.data = dt_view.reshape_as(base.dt_bias.data).contiguous()

    # Independently confirm the mixed strong/weak split over P=4 partitions
    zero_raw = torch.zeros((1, 1, H, K), device=device, dtype=torch.float32)
    per_tok_log2 = gdn2_log_gate(zero_raw, base.A_log, base.dt_bias, lower_bound=-5.0) / math.log(2.0)
    part_decay_log2 = (per_tok_log2 * 64.0 * (T // 64 // 4)).mean(dim=-1).view(H)
    n_strong = int((part_decay_log2 < DEFAULT_DECAY_TOL_LOG2).sum().item())
    assert n_strong >= 4 and (H - n_strong) >= 2, (tag, part_decay_log2.tolist())

    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)
    dy0 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)

    def _run(*, opt_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_intracard_cp_stats(reset=True)
        get_gdn2_cuda_stats(reset=True)
        if opt_on:
            env = {
                "GDN2_INTRACARD_CP": "1",
                "GDN2_REQUIRE_INTRACARD_CP": "1",
                "GDN2_INTRACARD_CP_PARTITIONS": p_cfg,
                "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-14.426950",
                "GDN2_INTRACARD_CP_CACHE": "1",
                "GDN2_INTRACARD_CP_REUSE_REPLAY": "1",
                "GDN2_INTRACARD_CP_FORCE": "0",
                # Keep M4b in "auto" mode to prove Forward CP unlocks M4b past the SM-underfill guard!
                "GDN2_CUDA_FWD_H_O_RMSNORM": "auto",
                "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0",
                "GDN2_CUDA_RMSNORM_GATE_BWD": "1",
                "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "1",
                "GDN2_CUDA_BWD_CP_FUSED": "auto",
                "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "1",
                "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "1",
                "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "1",
                "GDN2_CUDA_CONV_NORM_BWD": "1",
                "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
                "GDN2_TILELANG_WY_INTRA_FUSED": "0",
                "GDN2_TILELANG_CONV_NORM": "0",
                "KDA_REPLAY_REUSE": "1",
            }
        else:
            env = {
                "GDN2_INTRACARD_CP": "0",
                "GDN2_REQUIRE_INTRACARD_CP": "0",
                "GDN2_INTRACARD_CP_CACHE": "0",
                "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
                "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0",
                "GDN2_CUDA_RMSNORM_GATE_BWD": "0",
                "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "0",
                "GDN2_CUDA_BWD_CP_FUSED": "0",
                "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "0",
                "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "0",
                "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "0",
                "GDN2_CUDA_CONV_NORM_BWD": "0",
                "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "0",
                "GDN2_CUDA_RECOMPUTE_GATE_WY": "0",
                "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": "0",
                "GDN2_TILELANG_WY_INTRA_FUSED": "0",
                "GDN2_TILELANG_CONV_NORM": "0",
                "KDA_REPLAY_REUSE": "1",
            }
        with _temp_env(env):
            mod = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
            mod.A_log.data = mod.A_log.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
            mod.load_state_dict(base_sd)
            install_gdn2_optimizations(mod, cfg)
            mod.train()
            mod.zero_grad(set_to_none=True)

            xi = x0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if outer_ckpt:
                    yi = torch_ckpt.checkpoint(
                        mod,
                        xi,
                        use_reentrant=False,
                        preserve_rng_state=False,
                        context_fn=checkpoint_replay_contexts,
                    )
                else:
                    yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return (
                yi.detach().clone(),
                xi.grad.detach().clone(),
                grads,
                get_intracard_cp_stats(),
                get_gdn2_cuda_stats(),
            )

    y_off, dx_off, grads_off, cp_off, cu_off = _run(opt_on=False)
    y_on, dx_on, grads_on, cp_on, cu_on = _run(opt_on=True)

    # OFF baseline must have zero Phase 3 CUDA & CP hits
    assert cp_off["fwd_hits"] == 0 and cp_off["bwd_hits"] == 0, (tag, cp_off)
    assert cu_off["fwd_h_o_rmsnorm_cp_hits"] == 0 and cu_off["bwd_cp_fused_hits"] == 0, (tag, cu_off)
    assert cu_off["rmsnorm_gate_bwd_hits"] == 0, (tag, cu_off)

    # ON lifecycle MUST hit CPCache (zero misses, single Stage 0-2 fwd prepare!), M4b CP, M2, and M1b!
    assert cp_on["fwd_hits"] == 1, f"{tag}: expected single fwd prepare (CPCache reuse on recompute/replay), got {cp_on}"
    assert cp_on["cp_cache_fwd_recompute_hits"] >= 1, (tag, cp_on)
    if outer_ckpt:
        assert cp_on["cp_cache_outer_replay_hits"] >= 1, (tag, cp_on)
    assert cp_on["cp_cache_bwd_hits"] >= 1, (tag, cp_on)
    assert cp_on["cp_cache_misses"] == 0, (tag, cp_on)
    assert cp_on["fallback_hits"] == 0, (tag, cp_on)

    assert cu_on["fwd_h_o_rmsnorm_cp_hits"] >= (2 if outer_ckpt else 1), (tag, cu_on)
    assert cu_on["fwd_h_o_rmsnorm_fallback_hits"] == 0, (tag, cu_on)
    assert cu_on["rmsnorm_gate_bwd_hits"] >= 1 and cu_on["rmsnorm_gate_bwd_fallback_hits"] == 0, (tag, cu_on)
    assert cu_on["bwd_cp_fused_hits"] >= 1 and cu_on["bwd_cp_fused_fallback_hits"] == 0, (tag, cu_on)

    assert_parity(y_on, y_off, atol=4e-2, rtol=4e-2, min_cos=0.999, name=f"{tag}.y")
    assert_grad_parity(dx_on, dx_off, atol=6e-2, rtol=6e-2, min_cos=0.997, max_rel_l2=3e-2, dtype="bf16", name=f"{tag}.dx")
    assert set(grads_on.keys()) == set(grads_off.keys())
    for name in sorted(grads_off.keys()):
        is_decay_param = name in ("A_log", "dt_bias")
        assert_grad_parity(
            grads_on[name],
            grads_off[name],
            atol=7e-2,
            rtol=7e-2,
            min_cos=0.995 if is_decay_param else 0.998,
            max_rel_l2=4e-2 if is_decay_param else 3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name=f"{tag}.{name}",
        )
