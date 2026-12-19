from __future__ import annotations

import inspect
import re
import subprocess

import pytest
import torch

from speed.gdn2.autocp import decide_intracard_cp
from speed.gdn2.cuda_intracard_cp import (
    load_gdn2_intracard_cp_ext,
    prepare_bwd_boundary_states,
    prepare_fwd_boundary_states,
)


from tests.helpers import assert_parity, compute_parity_metrics
from tests.kernels.gdn2.test_intracard_cp_cuda import (
    _make_contractive_gdn2_inputs,
    _serial_bwd_boundary_states_fp32_ref,
    _serial_fwd_boundary_states_fp32_ref,
)


def _cuobjdump_kernel_resources(so_path: str) -> dict[str, dict[str, int]]:
    out = subprocess.check_output(["cuobjdump", "-res-usage", so_path], text=True)
    res: dict[str, dict[str, int]] = {}
    cur_fn: str | None = None
    for line in out.splitlines():
        m_fn = re.search(r"Function\s+([^:\s]+)\s*:", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            res.setdefault(cur_fn, {})
            continue
        if cur_fn is None:
            continue
        for key in ("REG", "STACK", "SHARED", "LOCAL", "CONSTANT"):
            m_val = re.search(rf"\b{key}:(\d+)", line)
            if m_val:
                res[cur_fn][key] = int(m_val.group(1))
    return res


@pytest.mark.cpu
def test_autocp_sm120_calibrated_decisions_and_v2_defaults() -> None:
    sig_fwd = inspect.signature(prepare_fwd_boundary_states)
    sig_bwd = inspect.signature(prepare_bwd_boundary_states)
    assert sig_fwd.parameters["use_v2"].default is True
    assert sig_bwd.parameters["use_v2"].default is True

    d_fwd = decide_intracard_cp(
        nt=256,
        batch_size=1,
        num_v_heads=20,
        head_v_dim=128,
        sm_count=170,
        mode="fwd_only",
        arch="sm120",
    )
    assert d_fwd.calibrated is True
    assert d_fwd.enable_cp is True
    assert d_fwd.num_partitions >= 2
    assert d_fwd.pred_cp_ms < d_fwd.pred_serial_ms

    for nt in (256, 512):
        d_train = decide_intracard_cp(
            nt=nt,
            batch_size=1,
            num_v_heads=20,
            head_v_dim=128,
            sm_count=170,
            mode="train",
            arch="sm120",
            tile_v_fwd=128,
            tile_v_bwd=128,
            use_cp_cache=True,
        )
        assert d_train.calibrated is True
        assert d_train.enable_cp is True
        assert d_train.num_partitions >= 2
        assert d_train.pred_cp_ms < d_train.pred_serial_ms

    d_bwd = decide_intracard_cp(
        nt=256,
        batch_size=1,
        num_v_heads=20,
        head_v_dim=128,
        sm_count=170,
        mode="bwd_only",
        arch="sm120",
        tile_v_bwd=16,
    )
    assert d_bwd.enable_cp is False
    assert d_bwd.num_partitions == 1


@pytest.mark.gpu
@pytest.mark.parametrize("P", [2, 4])
@pytest.mark.parametrize("V", [64, 128])
@pytest.mark.parametrize("gk_is_last_only", [False, True])
@pytest.mark.parametrize("skip_strong", [False, True])
def test_prepare_fwd_v2_vs_v1_and_tail_m_fwd_cache(
    P: int,
    V: int,
    gk_is_last_only: bool,
    skip_strong: bool,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    device = torch.device("cuda")
    torch.manual_seed(4101 + P * 17 + V + int(gk_is_last_only) * 3 + int(skip_strong))
    B, T, H, HV, K = 1, 2048, 2, 4, 64
    C = 64
    NT = T // C
    nt_per_p = NT // P
    group = HV // H

    u = (torch.randn(B, T, HV, V, device=device, dtype=torch.bfloat16) * 0.25).contiguous()

    # Construct gk so heads :2 have weak attenuation in tail partition P-1 (forcing
    # bwd_win[:, :2, P-2] == 0 so compute_bwd_cache=True MUST still materialize M_fwd[:, P-1]),
    # while heads 2: have strong tail attenuation (bwd_win[:, 2:, P-2] > 0).
    gk_last = -0.02 * torch.rand(B, NT, HV, K, device=device, dtype=torch.float32) - 0.005
    gk_last[:, (P - 1) * nt_per_p :, 2:, :] = -2.5

    t_idx = torch.arange(T, device=device)
    c_idx = t_idx // C
    pos_in_chunk = ((t_idx % C) + 1).float() / float(C)
    gk_last_tok_hv = gk_last[:, c_idx, :, :]
    gk_tok_hv = gk_last_tok_hv * pos_in_chunk.view(1, T, 1, 1)
    gk_last_tok_h = gk_last_tok_hv[:, :, ::group, :]
    gk_tok_h = gk_tok_hv[:, :, ::group, :]

    # Contractive WY inputs (w = beta * k) matching real GDN-2 transitions (||M|| <= 1).
    k_raw = torch.nn.functional.normalize(
        torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1
    )
    beta = 0.05 + 0.15 * torch.rand(B, T, HV, 1, device=device, dtype=torch.float32)
    k = (k_raw * torch.exp2(gk_last_tok_h - gk_tok_h)).to(torch.bfloat16).contiguous()
    w = (beta * k_raw.repeat_interleave(group, dim=2) * torch.exp2(gk_tok_hv)).to(torch.bfloat16).contiguous()
    gk = gk_last.contiguous() if gk_is_last_only else gk_tok_hv.contiguous()

    h0 = torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.2
    tau_log2 = -6.0

    h_v1, fwin_v1, wfwd_v1, cache_v1 = prepare_fwd_boundary_states(
        k=k,
        w=w,
        u=u,
        gk=gk,
        initial_state=h0,
        P=P,
        tau_log2=tau_log2,
        gk_is_last_only=gk_is_last_only,
        skip_strong_in_prepare=skip_strong,
        compute_bwd_cache=True,
        return_cache=True,
        use_v2=False,
    )
    h_v2, fwin_v2, wfwd_v2, cache_v2 = prepare_fwd_boundary_states(
        k=k,
        w=w,
        u=u,
        gk=gk,
        initial_state=h0,
        P=P,
        tau_log2=tau_log2,
        gk_is_last_only=gk_is_last_only,
        skip_strong_in_prepare=skip_strong,
        compute_bwd_cache=True,
        return_cache=True,
        use_v2=True,
    )

    assert cache_v1 is not None and cache_v2 is not None
    assert torch.equal(fwin_v2, fwin_v1)
    assert torch.equal(wfwd_v2, wfwd_v1)
    assert torch.equal(cache_v2.bwd_win, cache_v1.bwd_win)
    assert torch.equal(cache_v2.weak_bwd, cache_v1.weak_bwd)

    # Confirm our test stimulus actually hit bwd_win[:, P-2] == 0 on at least one head
    bwd_win_bhv = cache_v2.bwd_win.view(B, HV, P)
    assert bool((bwd_win_bhv[:, :2, P - 2] == 0).all())

    assert cache_v2.m_fwd is not None and cache_v1.m_fwd is not None
    m_err = (cache_v2.m_fwd.float() - cache_v1.m_fwd.float()).abs().max().item()
    tail_m_err = (
        cache_v2.m_fwd[:, P - 1].float() - cache_v1.m_fwd[:, P - 1].float()
    ).abs().max().item()
    s_err = (h_v2.float() - h_v1.float()).abs().max().item()

    assert m_err <= 2e-3, f"M_fwd v2 vs v1 max_abs_err={m_err:.6e} > 2e-3"
    assert tail_m_err <= 2e-3, f"tail M_fwd[P-1] max_abs_err={tail_m_err:.6e} > 2e-3"
    assert s_err <= 5e-3, f"S/h_init v2 vs v1 max_abs_err={s_err:.6e} > 5e-3"

    # Verify against independent PyTorch FP32 serial recurrence golden oracle (non-tautological).
    gk_last_ref = gk if gk_is_last_only else gk[:, C - 1 :: C].contiguous()
    h_ref = _serial_fwd_boundary_states_fp32_ref(k, w, u, gk_last_ref, h0, P, C)
    if not skip_strong:
        assert_parity(
            h_v2, h_ref, atol=2.5e-2, rtol=2.5e-2, min_cos=0.999,
            name=f"prepare_fwd_v2.fp32.P{P}.V{V}",
        )
    else:
        fwin_mask = fwin_v2.view(B, HV, P).permute(0, 2, 1) == 0
        assert bool(fwin_mask.any()), "Expected at least one untruncated weak partition"
        assert_parity(
            h_v2[fwin_mask], h_ref[fwin_mask], atol=2.5e-2, rtol=2.5e-2, min_cos=0.999,
            name=f"prepare_fwd_v2.weak.P{P}.V{V}",
        )


@pytest.mark.gpu
@pytest.mark.parametrize("P", [2, 4])
@pytest.mark.parametrize("V", [64, 128])
@pytest.mark.parametrize("use_A", [False, True])
@pytest.mark.parametrize("use_dht", [False, True])
@pytest.mark.parametrize("use_cache", [False, True])
def test_prepare_bwd_v2_vs_v1_parity(
    P: int,
    V: int,
    use_A: bool,
    use_dht: bool,
    use_cache: bool,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    device = torch.device("cuda")
    seed = 4201 + P * 11 + V + int(use_A) * 5 + int(use_dht) * 3 + int(use_cache)
    B, T, H, HV, K = 1, 2048, 2, 4, 64
    C = 64

    q, k, w, u, do, dv, A_all, gk = _make_contractive_gdn2_inputs(
        device, B=B, T=T, H=H, HV=HV, K=K, V=V, BT=C, seed=seed,
    )
    A = A_all if use_A else None
    dht = (
        (torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.1).contiguous()
        if use_dht
        else None
    )
    scale = K ** -0.5
    tau_log2 = -6.0

    cp_cache_v1 = None
    cp_cache_v2 = None
    if use_cache:
        _, _, _, cp_cache_v1 = prepare_fwd_boundary_states(
            k=k,
            w=w,
            u=u,
            gk=gk,
            initial_state=None,
            P=P,
            tau_log2=tau_log2,
            gk_is_last_only=True,
            skip_strong_in_prepare=True,
            compute_bwd_cache=True,
            return_cache=True,
            use_v2=False,
        )
        _, _, _, cp_cache_v2 = prepare_fwd_boundary_states(
            k=k,
            w=w,
            u=u,
            gk=gk,
            initial_state=None,
            P=P,
            tau_log2=tau_log2,
            gk_is_last_only=True,
            skip_strong_in_prepare=True,
            compute_bwd_cache=True,
            return_cache=True,
            use_v2=True,
        )

    dv_arg = None if use_A else dv
    dh_v1, bwin_v1, wbwd_v1 = prepare_bwd_boundary_states(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv_arg,
        A=A,
        gk=gk,
        dht=dht,
        scale=scale,
        P=P,
        tau_log2=tau_log2,
        gk_is_last_only=True,
        skip_strong_in_prepare=True,
        cp_cache=cp_cache_v1,
        use_v2=False,
    )
    dh_v2, bwin_v2, wbwd_v2 = prepare_bwd_boundary_states(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv_arg,
        A=A,
        gk=gk,
        dht=dht,
        scale=scale,
        P=P,
        tau_log2=tau_log2,
        gk_is_last_only=True,
        skip_strong_in_prepare=True,
        cp_cache=cp_cache_v2,
        use_v2=True,
    )

    assert torch.equal(bwin_v2, bwin_v1)
    assert torch.equal(wbwd_v2, wbwd_v1)
    dh_ref = _serial_bwd_boundary_states_fp32_ref(q, k, w, do, dv_arg, A, gk, dht, scale, P, C)
    bwin_mask = bwin_v2.view(B, HV, P).permute(0, 2, 1) == 0
    assert bool(bwin_mask.any()), "Expected at least one untruncated backward partition"
    assert_parity(
        dh_v2[bwin_mask], dh_ref[bwin_mask], atol=2.5e-2, rtol=2.5e-2, min_cos=0.999,
        name=f"prepare_bwd_v2.fp32.P{P}.V{V}",
    )
    # Verify 2-pass Ozaki v2 is at least as accurate vs FP32 oracle as 1-pass TF32 v1.
    m_v2 = compute_parity_metrics(dh_v2[bwin_mask], dh_ref[bwin_mask])
    m_v1 = compute_parity_metrics(dh_v1[bwin_mask], dh_ref[bwin_mask])
    assert m_v2["max_abs"] <= max(m_v1["max_abs"] * 1.15, 2e-3), (m_v2, m_v1)
    assert m_v2["cos_sim"] >= m_v1["cos_sim"] - 1e-4, (m_v2, m_v1)


@pytest.mark.gpu
def test_cp_prepare_v2_cuobjdump_zero_spill() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    ext = load_gdn2_intracard_cp_ext()
    res = _cuobjdump_kernel_resources(ext.__file__)
    matched = []
    for sym, info in res.items():
        if (
            "gdn2_cp_prepare_sm_fwd_v2_kernel" in sym
            or "gdn2_cp_prepare_s_bwd_v2_kernel" in sym
        ):
            matched.append((sym, info))
            assert info.get("LOCAL", 0) == 0, f"{sym} LOCAL spill: {info}"
            assert info.get("STACK", 0) == 0, f"{sym} STACK spill: {info}"
            assert info.get("SHARED", 0) <= 48128, f"{sym} SHARED overflow: {info}"
    assert len(matched) >= 2, f"Expected both v2 prepare kernels in {ext.__file__}, got {list(res)}"
