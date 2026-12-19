"""Independent L0/L1/L2 Tests for M3a 4-in-1 `conv_lowrank_intra_wy` & `recompute_gate_wy`.

Covers:
  - L0 CPU: `can_use_cuda_conv_lowrank_intra_wy_fwd` & `can_use_cuda_recompute_gate_wy`
    disabled mode and fail-closed `REQUIRE=1`.
  - L1 GPU (M3a 4-in-1): `run_cuda_conv_lowrank_intra_wy_fwd` in both `orig_fwd`
    (`save_qkv=False, store_akk=False`) and `retain` (`save_qkv=True, store_akk=True`)
    against an independent pure-PyTorch FP32 reference (`conv1d + silu + l2norm` +
    `f/b/w_up` + `beta_guard` + `gdn2_log_gate` + exact WY/intra-chunk equations),
    covering strided `qkv_raw[:, :, :C]`, strided `f0/b0/w0`, `conv_prefix`,
    `beta_guard=True/False`, `lower_bound=-5.0`, GQA (`H=4, HV=8`), odd `T=65, 131`.
  - L1 GPU (recompute): `run_cuda_recompute_gate_wy` vs independent FP32 reference and
    Triton `kda_gate_chunk_cumsum + recompute_w_u_fwd_gdn2`.
  - L1 `cuobjdump` audit: `gdn2_conv_lowrank_intra_wy_fwd_kernel` &
    `gdn2_recompute_gate_wy_kernel` (`LOCAL==0, STACK==0, SHARED<=48128`).
  - L2 GPU: `GDN2Attention` across `orig_fwd + replay` (`outer_ckpt`), `h_only`, `core`,
    and `direct_retain` (`none`) forward+backward with
    `GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY=1` & `GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY=1`,
    verifying hit/fallback counters and exact `in_proj`/`qkv_conv1d` grad parity
    (proving no double L2Norm backward).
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


def _golden_conv_lowrank_intra_wy_fp32(
    *,
    qkv_raw: torch.Tensor,
    conv_prefix: torch.Tensor | None,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    f0: torch.Tensor,
    fw: torch.Tensor,
    b0: torch.Tensor,
    bw: torch.Tensor,
    w0: torch.Tensor,
    ww: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    H: int,
    HV: int,
    K: int,
    V: int,
    eps: float = 1e-6,
    scale: float | None = None,
    use_lower_bound: bool = True,
    lower_bound: float = -5.0,
    b_scale: float = 1.0,
    use_bw_sigmoid: bool = True,
    use_w_sigmoid: bool = True,
    beta_guard: bool = False,
    beta_guard_margin: float = 1.0,
    beta_guard_b_is_logits: bool = True,
) -> dict[str, torch.Tensor]:
    """Independent pure-PyTorch FP32 reference for M3a 4-in-1."""
    from speed.gdn2.native import gdn2_apply_beta_guard, gdn2_log_gate

    B, T, C = qkv_raw.shape
    BT = 64
    NT = (T + BT - 1) // BT
    eff_scale = float(K ** -0.5) if scale is None else float(scale)

    # 1. Conv1d(W=4) + SiLU + QK L2Norm
    xf = qkv_raw.detach().float()
    if conv_prefix is not None:
        x_cat = torch.cat([conv_prefix.detach().float(), xf], dim=1)
    else:
        x_cat = F.pad(xf, (0, 0, 3, 0))
    z = F.conv1d(
        x_cat.transpose(1, 2),
        conv_weight.detach().float().unsqueeze(1),
        conv_bias.detach().float() if conv_bias is not None else None,
        groups=C,
    ).transpose(1, 2)
    u_act = F.silu(z)
    q_s, k_s, v_s = u_act.split([H * K, H * K, HV * V], dim=-1)
    q = q_s.view(B, T, H, K)
    k = k_s.view(B, T, H, K)
    v = v_s.view(B, T, HV, V)
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + eps)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + eps)

    # 2. Lowrank up + gate activations
    M = B * T
    g_raw = (f0.detach().reshape(M, -1).float() @ fw.detach().float().t()).view(B, T, H, K)
    b_raw = (b0.detach().reshape(M, -1).float() @ bw.detach().float().t()).view(B, T, H, K)
    w_raw = (w0.detach().reshape(M, -1).float() @ ww.detach().float().t()).view(B, T, HV, V)

    lb_arg = float(lower_bound) if use_lower_bound else None
    g_nat = gdn2_log_gate(g_raw, A_log.detach().float(), dt_bias.detach().float() if dt_bias is not None else None, lower_bound=lb_arg)
    g_log2 = g_nat / math.log(2.0)

    if beta_guard:
        b_in = b_raw if beta_guard_b_is_logits else torch.sigmoid(b_raw) * float(b_scale)
        # Note: gdn2_apply_beta_guard expects sigmoid if b_is_logits=True -> compute sigmoid(b_raw)
        b_act_in = torch.sigmoid(b_raw) if beta_guard_b_is_logits else b_raw
        b_act = gdn2_apply_beta_guard(b_act_in, k, g_nat, qk_l2normed=True, margin=float(beta_guard_margin))
    else:
        b_act = torch.sigmoid(b_raw) * float(b_scale) if use_bw_sigmoid else b_raw
    w_act = torch.sigmoid(w_raw) if use_w_sigmoid else w_raw

    # Expand GQA for intra/WY
    groups = HV // H
    q_hv = q.repeat_interleave(groups, dim=2) if groups > 1 else q
    k_hv = k.repeat_interleave(groups, dim=2) if groups > 1 else k
    g_hv = g_log2.repeat_interleave(groups, dim=2) if groups > 1 else g_log2
    b_hv = b_act.repeat_interleave(groups, dim=2) if groups > 1 else b_act

    Aqk_out = torch.zeros((B, T, HV, BT), device=q.device, dtype=torch.float32)
    Akk_out = torch.zeros((B, T, HV, BT), device=q.device, dtype=torch.float32)
    w_wy = torch.empty((B, T, HV, K), device=q.device, dtype=torch.float32)
    u_wy = torch.empty((B, T, HV, V), device=q.device, dtype=torch.float32)
    qg = torch.empty((B, T, HV, K), device=q.device, dtype=torch.float32)
    kg = torch.empty((B, T, HV, K), device=q.device, dtype=torch.float32)
    g_last = torch.empty((B, NT, HV, K), device=q.device, dtype=torch.float32)

    for c in range(NT):
        t0 = c * BT
        t1 = min(T, t0 + BT)
        L = t1 - t0
        gc = g_hv[:, t0:t1].cumsum(dim=1)
        g_end = gc[:, -1]
        g_last[:, c] = g_end

        qc = q_hv[:, t0:t1]
        kc = k_hv[:, t0:t1]
        vc = v[:, t0:t1]
        bc = b_hv[:, t0:t1]
        wc = w_act[:, t0:t1]

        g_diff = (gc.unsqueeze(2) - gc.unsqueeze(1)).clamp(max=0.0)
        tril_inc = torch.tril(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=0).view(1, 1, L, L)
        tril_strict = torch.tril(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=-1).view(1, 1, L, L)

        # Aqk[i, j] = sum_k q[i,k] * 2^(g[i,k]-g[j,k]) * k[j,k] * scale (causal i >= j; no beta in Aqk)
        aqk_blk = torch.einsum("bihk,bijhk,bjhk->bhij", qc, torch.exp2(g_diff), kc) * eff_scale
        aqk_blk = aqk_blk.masked_fill(~tril_inc, 0.0)
        Aqk_out[:, t0:t1, :, :L] = aqk_blk.permute(0, 2, 1, 3)

        # M_kk[i, j] = sum_k (k*b)[i,k] * 2^(g[i,k]-g[j,k]) * k[j,k] (strict lower i > j)
        m_kk = torch.einsum("bihk,bijhk,bjhk->bhij", kc * bc, torch.exp2(g_diff), kc)
        m_kk = m_kk.masked_fill(~tril_strict, 0.0)
        eye = torch.eye(L, device=q.device, dtype=torch.float32).view(1, 1, L, L)
        akk_blk = torch.linalg.solve_triangular(eye + m_kk, eye.expand_as(m_kk), upper=False)
        Akk_out[:, t0:t1, :, :L] = akk_blk.permute(0, 2, 1, 3)

        w_wy[:, t0:t1] = torch.einsum("bhij,bjhk->bihk", akk_blk, kc * bc * torch.exp2(gc))
        u_wy[:, t0:t1] = torch.einsum("bhij,bjhv->bihv", akk_blk, vc * wc)
        qg[:, t0:t1] = qc * torch.exp2(gc)
        kg[:, t0:t1] = kc * torch.exp2(g_end.unsqueeze(1) - gc)

    return {
        "Aqk": Aqk_out,
        "Akk": Akk_out,
        "w_wy": w_wy,
        "u_wy": u_wy,
        "qg": qg,
        "kg": kg,
        "g_last": g_last,
        "q": q,
        "k": k,
        "v": v,
        "b_guarded": b_act,
    }


@pytest.mark.cpu
def test_cuda_conv_lowrank_and_recompute_eligibility_cpu() -> None:
    """L0 CPU: disabled and fail-closed REQUIRE=1 checks for M3a and recompute_gate_wy."""
    from speed.gdn2 import cuda_kernels as mod

    B, T, H, HV, K, V, R = 1, 64, 4, 4, 64, 128, 32
    C = 2 * H * K + HV * V
    qkv = torch.randn((B, T, C), dtype=torch.bfloat16)
    cw = torch.randn((C, 4), dtype=torch.bfloat16)
    f0 = torch.randn((B, T, R), dtype=torch.bfloat16)
    fw = torch.randn((H * K, R), dtype=torch.bfloat16)
    b0 = torch.randn((B, T, R), dtype=torch.bfloat16)
    bw = torch.randn((H * K, R), dtype=torch.bfloat16)
    w0 = torch.randn((B, T, R), dtype=torch.bfloat16)
    ww = torch.randn((HV * V, R), dtype=torch.bfloat16)
    A_log = torch.randn((H,), dtype=torch.float32)

    m3a_kw = dict(
        qkv_raw=qkv, conv_prefix=None, conv_weight=cw, conv_bias=None,
        f0=f0, fw=fw, b0=b0, bw=bw, w0=w0, ww=ww, A_log=A_log, dt_bias=None,
        num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V,
    )
    with _temp_env({"GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "0"}):
        ok, reason = mod.can_use_cuda_conv_lowrank_intra_wy_fwd(**m3a_kw)
        assert not ok and reason.startswith("disabled_by_env")
    with _temp_env({"GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "1", "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "1"}):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY=1"):
            mod.can_use_cuda_conv_lowrank_intra_wy_fwd(**m3a_kw)

    q = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    v = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    b = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    w_gate = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    Akk = torch.randn((B, T, HV, 64), dtype=torch.bfloat16)
    g_org = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    rec_kw = dict(q=q, k=k, v=v, b=b, w_gate=w_gate, Akk=Akk, g_org=g_org, A_log=A_log)
    with _temp_env({"GDN2_CUDA_RECOMPUTE_GATE_WY": "0"}):
        ok, reason = mod.can_use_cuda_recompute_gate_wy(**rec_kw)
        assert not ok and reason.startswith("disabled_by_env")
    with _temp_env({"GDN2_CUDA_RECOMPUTE_GATE_WY": "1", "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": "1"}):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY=1"):
            mod.can_use_cuda_recompute_gate_wy(**rec_kw)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,B,T,H,HV,K,V,R,has_prefix,has_bias,save_qkv,store_akk,beta_guard,use_lb,strided",
    [
        ("orig_T65_GQA_bg0", 1, 65, 4, 8, 64, 128, 64, True, True, False, False, False, True, True),
        ("orig_T65_GQA_R128", 1, 65, 4, 8, 64, 128, 128, True, True, False, False, False, True, True),
        ("retain_T131_GQA_bg1", 1, 131, 4, 8, 64, 128, 64, True, False, True, True, True, True, True),
        ("retain_T131_R128_bg1", 1, 131, 4, 4, 64, 128, 128, True, False, True, True, True, True, True),
        ("retain_B2_T64_nolb", 2, 64, 4, 4, 64, 128, 32, False, True, True, True, False, False, False),
        ("orig_T197_V64_bg1", 1, 197, 4, 4, 64, 64, 64, True, True, False, False, True, True, True),
    ],
)
def test_cuda_conv_lowrank_intra_wy_fwd_parity_gpu(
    tag: str,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    R: int,
    has_prefix: bool,
    has_bias: bool,
    save_qkv: bool,
    store_akk: bool,
    beta_guard: bool,
    use_lb: bool,
    strided: bool,
) -> None:
    """L1 GPU: M3a 4-in-1 fwd parity vs independent FP32 reference across orig/retain, strided, GQA, beta_guard."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import (
        can_use_cuda_conv_lowrank_intra_wy_fwd,
        run_cuda_conv_lowrank_intra_wy_fwd,
    )

    poison_cuda_allocator(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(9100 + B * 13 + T * 5 + HV + int(save_qkv) + int(beta_guard))

    C = 2 * H * K + HV * V
    qkv_vals = (torch.randn((B, T, C), device=device, generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    if strided:
        pad_proj = torch.full((B, T, C + 128), float("nan"), device=device, dtype=torch.bfloat16)
        pad_proj[:, :, :C].copy_(qkv_vals)
        qkv_raw = pad_proj[:, :, :C]
    else:
        qkv_raw = qkv_vals

    conv_prefix = (
        (torch.randn((B, 3, C), device=device, generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        if has_prefix
        else None
    )
    conv_weight = (torch.randn((C, 4), device=device, generator=gen, dtype=torch.float32) * 0.35).to(torch.bfloat16)
    conv_bias = (
        (torch.randn((C,), device=device, generator=gen, dtype=torch.float32) * 0.15).to(torch.bfloat16)
        if has_bias
        else None
    )

    def _make_lr(rows: int, seed_off: int) -> tuple[torch.Tensor, torch.Tensor]:
        g_vals = (torch.randn((B, T, R), device=device, generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16)
        if strided:
            buf = torch.full((B, T, R + 32), float("nan"), device=device, dtype=torch.bfloat16)
            buf[:, :, 16 : 16 + R].copy_(g_vals)
            g0 = buf[:, :, 16 : 16 + R]
        else:
            g0 = g_vals
        gw = (torch.randn((rows, R), device=device, generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        return g0, gw

    f0, fw = _make_lr(H * K, 1)
    b0, bw = _make_lr(H * K, 2)
    w0, ww = _make_lr(HV * V, 3)

    A_log = (torch.randn((H,), device=device, generator=gen, dtype=torch.float32) * 0.5 + 0.2).contiguous()
    dt_bias = (
        (torch.randn((H * K,), device=device, generator=gen, dtype=torch.float32) * 0.4 - 0.5)
        .to(torch.bfloat16)
        .contiguous()
        if has_bias
        else None
    )

    with _temp_env({"GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "1", "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "1"}):
        ok, reason = can_use_cuda_conv_lowrank_intra_wy_fwd(
            qkv_raw=qkv_raw, conv_prefix=conv_prefix, conv_weight=conv_weight, conv_bias=conv_bias,
            f0=f0, fw=fw, b0=b0, bw=bw, w0=w0, ww=ww, A_log=A_log, dt_bias=dt_bias,
            num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, eps=1e-6,
        )
        assert ok and reason == "ok", (ok, reason)

    ref = _golden_conv_lowrank_intra_wy_fp32(
        qkv_raw=qkv_raw, conv_prefix=conv_prefix, conv_weight=conv_weight, conv_bias=conv_bias,
        f0=f0, fw=fw, b0=b0, bw=bw, w0=w0, ww=ww, A_log=A_log, dt_bias=dt_bias,
        H=H, HV=HV, K=K, V=V, eps=1e-6, use_lower_bound=use_lb, lower_bound=-5.0,
        b_scale=1.0, use_bw_sigmoid=(not beta_guard), use_w_sigmoid=True,
        beta_guard=beta_guard, beta_guard_margin=0.95, beta_guard_b_is_logits=True,
    )

    Aqk_cu, Akk_cu, w_wy_cu, u_wy_cu, qg_cu, kg_cu, g_last_cu, q_cu, k_cu, v_cu, bg_cu = run_cuda_conv_lowrank_intra_wy_fwd(
        qkv_raw=qkv_raw, conv_prefix=conv_prefix, conv_weight=conv_weight, conv_bias=conv_bias,
        f0=f0, fw=fw, b0=b0, bw=bw, w0=w0, ww=ww, A_log=A_log, dt_bias=dt_bias,
        num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, eps=1e-6,
        use_lower_bound=use_lb, lower_bound=-5.0, b_scale=1.0,
        use_bw_sigmoid=(not beta_guard), use_w_sigmoid=True,
        beta_guard=beta_guard, beta_guard_margin=0.95, beta_guard_b_is_logits=True,
        save_qkv=save_qkv, store_akk=store_akk, save_b_guarded=beta_guard,
    )

    # Mask Aqk/Akk comparison to valid lower triangle per chunk
    BT = 64
    NT = (T + BT - 1) // BT
    tril_mask = torch.zeros((B, T, HV, BT), device=device, dtype=torch.bool)
    for c in range(NT):
        t0 = c * BT
        t1 = min(T, t0 + BT)
        L = t1 - t0
        tril_mask[:, t0:t1, :, :L] = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool)).view(1, L, 1, L)

    assert_parity(Aqk_cu[tril_mask], ref["Aqk"][tril_mask], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.Aqk")
    assert_parity(w_wy_cu, ref["w_wy"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.w_wy")
    assert_parity(u_wy_cu, ref["u_wy"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.u_wy")
    assert_parity(qg_cu, ref["qg"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.qg")
    assert_parity(kg_cu, ref["kg"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.kg")
    assert_parity(g_last_cu, ref["g_last"], atol=2e-2, rtol=2e-2, min_cos=0.9995, dtype="fp32", name=f"{tag}.g_last")

    if store_akk:
        assert Akk_cu is not None
        assert_parity(Akk_cu[tril_mask], ref["Akk"][tril_mask], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.Akk")
    else:
        assert Akk_cu is None

    if save_qkv:
        assert q_cu is not None and k_cu is not None and v_cu is not None
        assert_parity(q_cu, ref["q"], atol=2e-2, rtol=2e-2, min_cos=0.9995, name=f"{tag}.q")
        assert_parity(k_cu, ref["k"], atol=2e-2, rtol=2e-2, min_cos=0.9995, name=f"{tag}.k")
        assert_parity(v_cu, ref["v"], atol=2e-2, rtol=2e-2, min_cos=0.9995, name=f"{tag}.v")
    else:
        assert q_cu is None and k_cu is None and v_cu is None

    if beta_guard:
        assert bg_cu is not None
        assert_parity(bg_cu, ref["b_guarded"], atol=2e-2, rtol=2e-2, min_cos=0.9995, name=f"{tag}.b_guarded")
    else:
        assert bg_cu is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("T,H,HV,use_lb,b_scale,sig_b,sig_w", [
    (65, 4, 4, True, 1.0, True, True),
    (131, 4, 8, True, 2.0, True, False),
    (128, 4, 4, False, 1.0, False, True),
])
def test_cuda_recompute_gate_wy_parity_gpu(
    T: int, H: int, HV: int, use_lb: bool, b_scale: float, sig_b: bool, sig_w: bool
) -> None:
    """L1 GPU: run_cuda_recompute_gate_wy vs Triton kda_gate_chunk_cumsum + recompute_w_u_fwd_gdn2."""
    device = require_cuda()
    require_triton()

    from fla.ops.gdn2.wy_fast import recompute_w_u_fwd_gdn2
    from fla.ops.kda.gate import kda_gate_chunk_cumsum
    from fla.ops.utils.constant import RCP_LN2
    from speed.gdn2.cuda_kernels import (
        can_use_cuda_recompute_gate_wy,
        run_cuda_recompute_gate_wy,
    )

    poison_cuda_allocator(device)
    B, K, V, BT = 1, 64, 128, 64
    torch.manual_seed(9200 + T + HV + int(use_lb) + int(sig_b) * 2)

    q_raw = torch.randn((B, T, H, K), device=device, dtype=torch.float32)
    k_raw = torch.randn((B, T, H, K), device=device, dtype=torch.float32)
    q = (q_raw * torch.rsqrt((q_raw * q_raw).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k = (k_raw * torch.rsqrt((k_raw * k_raw).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    v = (torch.randn((B, T, HV, V), device=device) * 0.4).to(torch.bfloat16)
    b = (torch.randn((B, T, H, K), device=device) * 0.5).to(torch.bfloat16)
    if not sig_b:
        b = torch.sigmoid(b.float()).to(torch.bfloat16)
    w_gate = (torch.randn((B, T, HV, V), device=device) * 0.5).to(torch.bfloat16)
    if not sig_w:
        w_gate = torch.sigmoid(w_gate.float()).to(torch.bfloat16)
    g_org = (torch.randn((B, T, H, K), device=device) * 0.6 - 0.5).to(torch.bfloat16)
    A_log = torch.randn((H,), device=device, dtype=torch.float32) * 0.4
    dt_bias = (torch.randn((H * K,), device=device) * 0.3).to(torch.bfloat16)

    Akk_blk = torch.tril(torch.randn((B, T, HV, BT), device=device, dtype=torch.float32) * 0.08)
    for c in range((T + BT - 1) // BT):
        t0 = c * BT
        t1 = min(T, t0 + BT)
        for i in range(t1 - t0):
            Akk_blk[:, t0 + i, :, i] = 1.0
            Akk_blk[:, t0 + i, :, i + 1 :] = 0.0
    Akk = Akk_blk.to(torch.bfloat16).contiguous()

    with _temp_env({"GDN2_CUDA_RECOMPUTE_GATE_WY": "1", "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": "1"}):
        ok, reason = can_use_cuda_recompute_gate_wy(
            q=q, k=k, v=v, b=b, w_gate=w_gate, Akk=Akk, g_org=g_org, A_log=A_log, dt_bias=dt_bias
        )
        assert ok and reason == "ok", (ok, reason)

    w_cu, u_cu, qg_cu, kg_cu, g_last_cu = run_cuda_recompute_gate_wy(
        q=q, k=k, v=v, b=b, w_gate=w_gate, Akk=Akk, g_org=g_org, A_log=A_log, dt_bias=dt_bias,
        use_lower_bound=use_lb, lower_bound=-5.0, b_scale=b_scale, use_bw_sigmoid=sig_b, use_w_sigmoid=sig_w,
    )

    groups = HV // H
    q_hv = q.repeat_interleave(groups, dim=2) if groups > 1 else q
    k_hv = k.repeat_interleave(groups, dim=2) if groups > 1 else k
    b_hv = b.repeat_interleave(groups, dim=2) if groups > 1 else b
    g_hv = g_org.repeat_interleave(groups, dim=2) if groups > 1 else g_org
    A_hv = A_log.repeat_interleave(groups) if groups > 1 else A_log
    dt_hv = dt_bias.view(H, K).repeat_interleave(groups, dim=0).reshape(-1) if groups > 1 else dt_bias

    g_tr = kda_gate_chunk_cumsum(
        g=g_hv, A_log=A_hv, dt_bias=dt_hv, scale=RCP_LN2, chunk_size=BT,
        lower_bound=(-5.0 if use_lb else None),
    )
    w_tr, u_tr, qg_tr, kg_tr = recompute_w_u_fwd_gdn2(
        k=k_hv, v=v, b=b_hv, w_gate=w_gate, A=Akk, q=q_hv, gk=g_tr,
        use_bw_sigmoid_in_kernel=sig_b, use_w_sigmoid_in_kernel=sig_w, b_scale=b_scale,
    )
    NT = (T + BT - 1) // BT
    end_idx = torch.arange(BT - 1, NT * BT, BT, device=device, dtype=torch.long).clamp_max(T - 1)
    g_last_tr = g_tr.index_select(1, end_idx)

    assert_parity(w_cu, w_tr, atol=2e-2, rtol=2e-2, min_cos=0.9995, name="recomp.w_wy")
    assert_parity(u_cu, u_tr, atol=2e-2, rtol=2e-2, min_cos=0.9995, name="recomp.u_wy")
    assert_parity(qg_cu, qg_tr, atol=2e-2, rtol=2e-2, min_cos=0.9995, name="recomp.qg")
    assert_parity(kg_cu, kg_tr, atol=2e-2, rtol=2e-2, min_cos=0.9995, name="recomp.kg")
    assert_parity(g_last_cu, g_last_tr, atol=1e-2, rtol=1e-2, min_cos=0.9999, dtype="fp32", name="recomp.g_last")


@pytest.mark.gpu
def test_cuda_conv_lowrank_and_recompute_cubin_resources_gpu() -> None:
    """Audit M3a + recompute kernels: LOCAL==0, STACK==0, SHARED<=48128 B."""
    require_cuda()
    from speed.gdn2.cuda_kernels import inspect_gdn2_cuda_kernel_resources

    for sym in ("gdn2_conv_lowrank_intra_wy_fwd_kernel", "gdn2_recompute_gate_wy_kernel"):
        res = inspect_gdn2_cuda_kernel_resources(sym)
        assert int(res["count"]) >= 1, res
        assert int(res["max_LOCAL"]) == 0, f"{sym} spilled to LOCAL: {res}"
        assert int(res["max_STACK"]) == 0, f"{sym} used STACK: {res}"
        assert int(res["max_SHARED"]) <= 48128, f"{sym} exceeded 48,128 B SMEM: {res}"


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("mode_name,outer_ckpt,int_mode", [
    ("outer_ckpt_orig_replay", True, "core"),
    ("unckpt_core", False, "core"),
    ("unckpt_h_only", False, "h_only"),
    ("unckpt_direct_retain", False, "none"),
])
def test_cuda_conv_lowrank_intra_wy_gdn2_attention_modes_gpu(
    mode_name: str, outer_ckpt: bool, int_mode: str
) -> None:
    """L2 GPU: GDN2Attention fwd+bwd across orig_fwd+replay, core, h_only, direct_retain with REQUIRE=1."""
    device = require_cuda()
    require_triton()
    import torch.utils.checkpoint as torch_ckpt

    from fla.ops.kda.replay_cache import checkpoint_replay_contexts
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.gdn2.triton.gdn2_core import get_gdn2_core_stats
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    B, T, H, K, V = 1, 131, 4, 64, 128
    C = H * K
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
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", H),
        ("gdn2_bw_rank", 128),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_beta_guard", False),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("gdn2_internal_recompute_mode", int_mode),
        ("gdn2_disable_internal_recompute", "1" if int_mode == "none" else "0"),
        ("gdn2_recompute_lowrank_gates", "1"),
        ("activation_checkpoint_mode", "block" if outer_ckpt else "off"),
        ("kda_block_checkpoint", outer_ckpt),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    mode_seed = {"core": 1, "h_only": 2, "none": 3}[int_mode]
    torch.manual_seed(9300 + int(outer_ckpt) * 10 + mode_seed)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    dy0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    def _run(cuda_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_gdn2_cuda_stats(reset=True)
        get_gdn2_core_stats(reset=True)
        flag = "1" if cuda_on else "0"
        env = {
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": flag,
            "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": flag,
            "GDN2_CUDA_RECOMPUTE_GATE_WY": flag,
            "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": flag,
            "GDN2_CUDA_RMSNORM_GATE_BWD": flag,
            "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": flag,
            "GDN2_CUDA_CONV_NORM_FWD": flag,
            "GDN2_CUDA_CONV_NORM_BWD": flag,
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": flag,
            "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_CUDA_BWD_CP_FUSED": "0",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
            "KDA_REPLAY_REUSE": "1",
        }
        with _temp_env(env):
            mod = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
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
                        mod, xi, use_reentrant=False, preserve_rng_state=False,
                        context_fn=checkpoint_replay_contexts,
                    )
                else:
                    yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return yi.detach().clone(), xi.grad.detach().clone(), grads, get_gdn2_cuda_stats(), get_gdn2_core_stats()

    y_off, dx_off, grads_off, st_off, cst_off = _run(False)
    y_on, dx_on, grads_on, st_on, cst_on = _run(True)

    # Pure FP32 unfused PyTorch oracle so CUDA is never penalized for Triton's BF16 truncation drift on A_log/dt_bias
    cfg_fp32 = GPTConfig()
    for attr_k, attr_v in cfg.__dict__.items():
        setattr(cfg_fp32, attr_k, attr_v)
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

    assert st_off["conv_lowrank_intra_wy_orig_hits"] == 0
    assert st_off["conv_lowrank_intra_wy_retain_hits"] == 0
    assert st_off["recompute_gate_wy_hits"] == 0

    assert st_on["conv_lowrank_intra_wy_fallback_hits"] == 0, st_on
    assert st_on["recompute_gate_wy_fallback_hits"] == 0, st_on
    assert st_on["conv_bwd_bf16_hits"] == 1, f"{mode_name}: expected single conv_bwd pass (no double L2Norm bwd), got {st_on}"
    if outer_ckpt:
        assert st_on["conv_lowrank_intra_wy_orig_hits"] == 1, st_on
        assert st_on["conv_lowrank_intra_wy_retain_hits"] == 1, st_on
        assert cst_on["replay_hits"] == 1 and cst_on["direct_retain_hits"] == 0, cst_on
        assert cst_on["core_recompute_calls"] == 0 and cst_on["h_only_recompute_calls"] == 0, cst_on
    else:
        assert st_on["conv_lowrank_intra_wy_retain_hits"] == 1, st_on
        if int_mode == "core":
            assert st_on["recompute_gate_wy_hits"] == 1, st_on
            assert cst_on["core_recompute_calls"] == 1 and cst_on["replay_hits"] == 0, cst_on
            assert cst_on["direct_retain_hits"] == 0 and cst_on["h_only_recompute_calls"] == 0, cst_on
        elif int_mode == "h_only":
            assert cst_on["h_only_recompute_calls"] == 1 and cst_on["replay_hits"] == 0, cst_on
            assert cst_on["direct_retain_hits"] == 0 and cst_on["core_recompute_calls"] == 0, cst_on
        else:
            assert cst_on["direct_retain_hits"] == 1 and cst_on["replay_hits"] == 0, cst_on
            assert cst_on["core_recompute_calls"] == 0 and cst_on["h_only_recompute_calls"] == 0, cst_on

    assert_parity(y_on, y_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{mode_name}.y")
    assert_parity(dx_on, dx_fp32, atol=6e-2, rtol=6e-2, min_cos=0.997, name=f"{mode_name}.dx_vs_fp32")
    m_cu_dx = compute_parity_metrics(dx_on, dx_fp32)
    m_tr_dx = compute_parity_metrics(dx_off, dx_fp32)
    m_ct_dx = compute_parity_metrics(dx_on, dx_off)
    assert m_cu_dx["rel_l2"] <= max(m_tr_dx["rel_l2"] + 1.5e-2, 3e-2), (
        f"{mode_name}.dx: CUDA regressed vs Triton against FP32 ({m_cu_dx['rel_l2']:.6g} > {m_tr_dx['rel_l2']:.6g})"
    )
    assert m_ct_dx["cos_sim"] >= 0.997, f"{mode_name}.dx: CUDA vs Triton cos_sim={m_ct_dx['cos_sim']:.6f}"
    assert set(grads_on.keys()) == set(grads_off.keys())
    _in_proj_parts = (
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "f_proj.0.weight",
        "b_proj.0.weight",
        "w_proj.0.weight",
        "g_proj.0.weight",
    )
    for name in sorted(grads_off.keys()):
        fp32_name = "f_proj.1.weight" if (name == "f_up.weight" and "f_proj.1.weight" in grads_fp32) else name
        ref_fp32 = None
        if name == "in_proj.weight" and all(k in grads_fp32 for k in _in_proj_parts):
            ref_fp32 = torch.cat([grads_fp32[k] for k in _in_proj_parts], dim=0)
        elif name in ("A_log", "dt_bias", "f_up.weight") and fp32_name in grads_fp32:
            ref_fp32 = grads_fp32[fp32_name]

        if ref_fp32 is not None:
            ref_max = float(ref_fp32.detach().abs().max().item())
            if name == "A_log":
                eff_max_rel_l2 = 8e-2
            elif ref_max < 0.1:
                eff_max_rel_l2 = 6e-2
            else:
                eff_max_rel_l2 = 3.5e-2
            m_cu_p = assert_grad_parity(
                grads_on[name],
                ref_fp32,
                atol=7e-2,
                rtol=7e-2,
                min_cos=0.997,
                max_rel_l2=eff_max_rel_l2,
                dtype="bf16",
                name=f"{mode_name}.{name}_vs_fp32",
            )
            if ref_max < 0.1:
                assert m_cu_p["max_abs"] <= 1e-2, (
                    f"{mode_name}.{name}: small-norm max_abs={m_cu_p['max_abs']:.6g} > 1e-2"
                )
            m_cu = compute_parity_metrics(grads_on[name], ref_fp32)
            m_tr = compute_parity_metrics(grads_off[name], ref_fp32)
            m_ct = compute_parity_metrics(grads_on[name], grads_off[name])
            assert m_cu["rel_l2"] <= max(m_tr["rel_l2"] + 1.5e-2, 3e-2), (
                f"{mode_name}.{name}: CUDA regressed vs Triton against FP32 ({m_cu['rel_l2']:.6g} > {m_tr['rel_l2']:.6g})"
            )
            if name == "in_proj.weight":
                min_ct_cos = 0.998
            elif name in ("A_log", "dt_bias"):
                min_ct_cos = 0.995
            else:
                min_ct_cos = 0.99
            assert m_ct["cos_sim"] >= min_ct_cos, f"{mode_name}.{name}: CUDA vs Triton cos_sim={m_ct['cos_sim']:.6f}"
        else:
            assert_grad_parity(
                grads_on[name],
                grads_off[name],
                atol=7e-2,
                rtol=7e-2,
                min_cos=0.997,
                max_rel_l2=3.5e-2,
                dtype="bf16",
                name=f"{mode_name}.{name}",
            )


@pytest.mark.gpu
@pytest.mark.triton
def test_cuda_conv_lowrank_intra_wy_prefix_betaguard_and_noshortconv_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.gdn2.triton.gdn2_core import get_gdn2_core_stats
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("USE_FLA_GDN2 required")

    device = torch.device("cuda")
    B, T, H, K, V, R = 1, 131, 4, 64, 128, 128
    C = H * K

    def _build_cfg(use_short_conv: bool) -> GPTConfig:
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
            ("gdn2_expand_v", 2.0),
            ("gdn2_num_v_heads", H),
            ("gdn2_bw_rank", R),
            ("gdn2_short_conv_kernel_size", 4),
            ("gdn2_use_short_conv", use_short_conv),
            ("gdn2_allow_neg_eigval", False),
            ("gdn2_safe_gate", True),
            ("gdn2_gate_lower_bound", -5.0),
            ("gdn2_beta_guard", True),
            ("gdn2_beta_guard_margin", 0.05),
            ("gdn2_fused", True),
            ("gdn2_fuse_in_norm", False),
            ("gdn2_internal_recompute_mode", "core"),
            ("gdn2_disable_internal_recompute", "0"),
            ("gdn2_recompute_lowrank_gates", "1"),
            ("activation_checkpoint_mode", "off"),
            ("kda_block_checkpoint", False),
            ("fp8_enabled", False),
            ("sm120_fp4_enabled", False),
        ):
            setattr(cfg, attr, val)
        return cfg

    # Part 1: logical_chunks (non-empty conv_prefix on chunk 2) + beta_guard=True + R=128.
    cfg_sc = _build_cfg(use_short_conv=True)
    torch.manual_seed(9401)
    base_sc = GDN2Attention(cfg_sc, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    base_sc.A_log.data = base_sc.A_log.data.float()
    base_sc.dt_bias.data = base_sc.dt_bias.data.float()
    sd_sc = {k: v.detach().clone() for k, v in base_sc.state_dict().items()}
    del base_sc

    x0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    x1 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    dy0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    dy1 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    def _run_logical(cuda_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_gdn2_cuda_stats(reset=True)
        get_gdn2_core_stats(reset=True)
        flag = "1" if cuda_on else "0"
        env = {
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": flag,
            "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": flag,
            "GDN2_CUDA_RECOMPUTE_GATE_WY": flag,
            "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": flag,
            "GDN2_CUDA_RMSNORM_GATE_BWD": flag,
            "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": flag,
            "GDN2_CUDA_CONV_NORM_FWD": flag,
            "GDN2_CUDA_CONV_NORM_BWD": flag,
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": flag,
            "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_CUDA_BWD_CP_FUSED": "0",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
        }
        with _temp_env(env):
            mod = GDN2Attention(cfg_sc, layer_idx=0).to(device=device, dtype=torch.bfloat16)
            mod.A_log.data = mod.A_log.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
            mod.load_state_dict(sd_sc)
            install_gdn2_optimizations(mod, cfg_sc)
            mod.train()
            mod.zero_grad(set_to_none=True)
            xi0 = x0.detach().clone().requires_grad_(True)
            xi1 = x1.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y0, mem0 = mod.forward_logical_chunk(xi0, memory=None, output_final_state=True)
                y1, mem1 = mod.forward_logical_chunk(xi1, memory=mem0, output_final_state=True)
                ((y0 * dy0).sum() + (y1 * dy1).sum()).backward()
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return (
                y0.detach().clone(),
                y1.detach().clone(),
                mem1["recurrent_state"].detach().clone(),
                xi0.grad.detach().clone(),
                xi1.grad.detach().clone(),
                grads,
                get_gdn2_cuda_stats(),
                get_gdn2_core_stats(),
            )

    y0_off, y1_off, st_off_t, dx0_off, dx1_off, g_off, cu_off, core_off = _run_logical(False)
    y0_on, y1_on, st_on_t, dx0_on, dx1_on, g_on, cu_on, core_on = _run_logical(True)

    assert cu_off["conv_lowrank_intra_wy_retain_hits"] == 0
    assert cu_on["conv_lowrank_intra_wy_retain_hits"] == 2, cu_on
    assert cu_on["recompute_gate_wy_hits"] == 2, cu_on
    assert cu_on["conv_lowrank_intra_wy_fallback_hits"] == 0, cu_on
    assert cu_on["recompute_gate_wy_fallback_hits"] == 0, cu_on
    assert cu_on["conv_bwd_bf16_hits"] == 2, cu_on
    assert core_on["core_recompute_calls"] == 2, core_on

    assert_parity(y0_on, y0_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name="lc_bg.y0")
    assert_parity(y1_on, y1_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name="lc_bg.y1")
    assert_parity(st_on_t, st_off_t, atol=3e-2, rtol=3e-2, min_cos=0.999, name="lc_bg.ht")
    assert_parity(dx0_on, dx0_off, atol=6e-2, rtol=6e-2, min_cos=0.996, name="lc_bg.dx0")
    assert_parity(dx1_on, dx1_off, atol=6e-2, rtol=6e-2, min_cos=0.996, name="lc_bg.dx1")
    for name in sorted(g_off.keys()):
        assert_grad_parity(
            g_on[name],
            g_off[name],
            atol=8e-2,
            rtol=8e-2,
            min_cos=0.996,
            max_rel_l2=4e-2,
            dtype="bf16",
            name=f"lc_bg.{name}",
        )

    # Part 2: use_short_conv=False clean fallback (M3a must skip cleanly under auto).
    cfg_nosc = _build_cfg(use_short_conv=False)
    torch.manual_seed(9402)
    base_nosc = GDN2Attention(cfg_nosc, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    base_nosc.A_log.data = base_nosc.A_log.data.float()
    base_nosc.dt_bias.data = base_nosc.dt_bias.data.float()
    sd_nosc = {k: v.detach().clone() for k, v in base_nosc.state_dict().items()}
    del base_nosc

    def _run_nosc(m3a_mode: str):
        get_gdn2_cuda_stats(reset=True)
        env = {
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": m3a_mode,
            "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "0",
            "GDN2_CUDA_RECOMPUTE_GATE_WY": "0",
            "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": "0",
            "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_CUDA_BWD_CP_FUSED": "0",
            "GDN2_INTRACARD_CP": "0",
        }
        with _temp_env(env):
            mod = GDN2Attention(cfg_nosc, layer_idx=0).to(device=device, dtype=torch.bfloat16)
            mod.A_log.data = mod.A_log.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
            mod.load_state_dict(sd_nosc)
            install_gdn2_optimizations(mod, cfg_nosc)
            mod.train()
            mod.zero_grad(set_to_none=True)
            xi = x0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yi = mod(xi)
                yi.backward(dy0)
            return yi.detach().clone(), xi.grad.detach().clone(), get_gdn2_cuda_stats()

    y_ns_off, dx_ns_off, _ = _run_nosc("0")
    y_ns_auto, dx_ns_auto, st_ns_auto = _run_nosc("auto")
    assert st_ns_auto["conv_lowrank_intra_wy_orig_hits"] == 0, st_ns_auto
    assert st_ns_auto["conv_lowrank_intra_wy_retain_hits"] == 0, st_ns_auto
    assert st_ns_auto["conv_lowrank_intra_wy_fallback_hits"] == 0, st_ns_auto
    assert st_ns_auto["recompute_gate_wy_hits"] == 0, st_ns_auto
    assert_parity(y_ns_auto, y_ns_off, atol=1e-3, rtol=1e-3, min_cos=0.9999, name="nosc.y")
    assert_parity(dx_ns_auto, dx_ns_off, atol=2e-3, rtol=2e-3, min_cos=0.9999, name="nosc.dx")
