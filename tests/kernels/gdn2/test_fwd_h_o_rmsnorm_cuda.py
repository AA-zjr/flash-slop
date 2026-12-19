"""Independent L0/L1/L2 Tests for M4b Pure CUDA `fwd_h_o_rmsnorm`.

Covers:
  - L0 CPU/Contract: `can_use_cuda_fwd_h_o_rmsnorm` disabled mode, fail-closed `REQUIRE=1`,
    and Opt-1 SM-underfill guard (`P=1` refused in `"auto"` when `B * HV < max(32, sm_count // 2)`,
    `P >= 2` accepted in `"auto"`, `P=1` accepted under `=1` / `REQUIRE=1` / `allow_p1_underfill`).
  - L1 GPU: `run_cuda_fwd_h_o_rmsnorm` parity against independent pure-PyTorch FP32
    chunked delta-rule + HeadwiseRMSNormGated reference across:
      * Serial `P=1` and Intra-Card CP `P in (2, 4, 8)` (`prepare_fwd_boundary_states`)
      * Low-rank gate (strided `g0` + `gw` + optional `gb`) vs full `out_gate_full`
      * All output flags: `save_h`, `save_v_new`, `store_ht`, `save_o_pre`, `store_rstd`,
        `store_bf16_y`, `store_fp8` (E4M3 row + bit-exact colwise transpose + amax)
      * Replay mode (`store_y=False, save_o_pre=True, store_rstd=True`) + BF16 lowrank gate
      * GQA (`H=4, HV=8`), odd tail `T in (65, 131, 193, 257, 500, 577)`, `V in (64, 128)`,
        `poison_cuda_allocator`
  - L1 `cuobjdump` audit: `gdn2_fwd_h_o_rmsnorm_kernel` (`LOCAL==0, STACK==0`).
  - L2 GPU: `chunk_gated_delta_rule_fwd_h_o_pre_norm` (serial `P=1`, CP `P in (2, 4, 8)`,
    SM-underfill `"auto"` fallback vs CP activation, BF16/lowrank/replay/FP8 slot),
    verifying `fwd_h_o_rmsnorm_{bf16,fp8,cp}_hits > 0` and `fallback_hits == 0`.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.helpers import (
    assert_parity,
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


def _make_m4b_inputs(
    device: torch.device,
    *,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    gk_is_last_only: bool,
    has_h0: bool,
    seed: int,
):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    BT = 64
    NT = (T + BT - 1) // BT
    groups = HV // H

    q_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    k_raw = torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32)
    q = (q_raw * torch.rsqrt((q_raw * q_raw).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k_unit = k_raw * torch.rsqrt((k_raw * k_raw).sum(-1, keepdim=True) + 1e-6)
    k_hv = k_unit.repeat_interleave(groups, dim=2) if groups > 1 else k_unit

    n_strong = max(1, (HV * 3) // 4)
    g_step = torch.empty((B, T, HV, K), device=device, dtype=torch.float32)
    g_step[:, :, :n_strong, :] = -torch.rand((B, T, n_strong, K), device=device, generator=gen) * 0.06 - 0.02
    g_step[:, :, n_strong:, :] = -torch.rand((B, T, HV - n_strong, K), device=device, generator=gen) * 0.012 - 0.002

    beta = torch.sigmoid(torch.randn((B, T, HV, K), device=device, generator=gen) * 0.7 - 0.5) * 1.4
    v_in = torch.randn((B, T, HV, V), device=device, generator=gen) * 0.35

    gk_full = torch.empty_like(g_step)
    gk_last = torch.empty((B, NT, HV, K), device=device, dtype=torch.float32)
    kg_chunks, w_chunks, u_chunks, qg_chunks, aqk_chunks = [], [], [], [], []
    scale = K ** -0.5

    for c in range(NT):
        t0 = c * BT
        t1 = min(T, t0 + BT)
        L = t1 - t0
        gc = g_step[:, t0:t1].cumsum(dim=1)
        gk_full[:, t0:t1] = gc
        g_end = gc[:, -1]
        gk_last[:, c] = g_end

        kc = k_hv[:, t0:t1]
        qc = (q[:, t0:t1].float().repeat_interleave(groups, dim=2) if groups > 1 else q[:, t0:t1].float())
        bc = beta[:, t0:t1]
        g_diff = (gc.unsqueeze(2) - gc.unsqueeze(1)).clamp(max=0.0)
        strict_tril = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool), diagonal=-1).view(1, 1, L, L)
        inc_tril = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool), diagonal=0).view(1, 1, L, L)

        M_kk = torch.einsum("bihk,bijhk,bjhk->bhij", kc * bc, torch.exp2(g_diff), kc).masked_fill(~strict_tril, 0.0)
        eye = torch.eye(L, device=device, dtype=torch.float32).view(1, 1, L, L)
        Akk = torch.linalg.solve_triangular(eye + M_kk, eye.expand_as(M_kk), upper=False)

        Aqk_blk = (torch.einsum("bihk,bijhk,bjhk->bhij", qc, torch.exp2(g_diff), kc * bc) * scale).masked_fill(~inc_tril, 0.0)
        Aqk_pad = torch.zeros((B, L, HV, BT), device=device, dtype=torch.float32)
        Aqk_pad[:, :, :, :L] = Aqk_blk.permute(0, 2, 1, 3)

        w_chunks.append(torch.einsum("bhij,bjhk->bihk", Akk, kc * bc * torch.exp2(gc)))
        u_chunks.append(torch.einsum("bhij,bjhv->bihv", Akk, v_in[:, t0:t1]))
        kg_chunks.append(k_unit[:, t0:t1] * torch.exp2(g_end[:, ::groups].unsqueeze(1) - gc[:, :, ::groups]))
        qg_chunks.append(q[:, t0:t1].float() * torch.exp2(gc[:, :, ::groups]) * scale)
        aqk_chunks.append(Aqk_pad)

    qg = torch.cat(qg_chunks, dim=1).to(torch.bfloat16).contiguous()
    kg = torch.cat(kg_chunks, dim=1).to(torch.bfloat16).contiguous()
    w = torch.cat(w_chunks, dim=1).to(torch.bfloat16).contiguous()
    u = torch.cat(u_chunks, dim=1).to(torch.bfloat16).contiguous()
    Aqk = torch.cat(aqk_chunks, dim=1).to(torch.bfloat16).contiguous()
    gk = (gk_last if gk_is_last_only else gk_full).contiguous()
    h0 = (torch.randn((B, HV, K, V), device=device, generator=gen, dtype=torch.float32) * 0.2).contiguous() if has_h0 else None
    return qg, kg, w, u, gk, Aqk, h0


def _golden_fwd_h_o_rmsnorm_fp32(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    gk_is_last_only: bool,
    A: torch.Tensor,
    h0: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    out_gate_full: torch.Tensor | None,
    g0: torch.Tensor | None,
    gw: torch.Tensor | None,
    gb: torch.Tensor | None,
    scale: float,
) -> dict[str, torch.Tensor]:
    """Independent pure-PyTorch FP32 reference for M4b recurrence + HeadwiseRMSNormGated."""
    B, T, H, K = q.shape
    HV, V = w.shape[2], u.shape[3]
    BT = 64
    NT = (T + BT - 1) // BT
    groups = HV // H

    qf = (q.float().repeat_interleave(groups, dim=2) if groups > 1 else q.float())
    kf = (k.float().repeat_interleave(groups, dim=2) if groups > 1 else k.float())
    wf = w.float()
    uf = u.float()
    Af = A.float()
    gkf = gk.float()

    state = torch.zeros((B, HV, K, V), device=q.device, dtype=torch.float32) if h0 is None else h0.float().clone()
    h_chunks, vn_chunks, o_chunks = [], [], []
    for c in range(NT):
        t0 = c * BT
        t1 = min(T, t0 + BT)
        L = t1 - t0
        h_chunks.append(state.clone())

        qc = qf[:, t0:t1]
        kc = kf[:, t0:t1]
        wc = wf[:, t0:t1]
        uc = uf[:, t0:t1]
        ac = Af[:, t0:t1, :, :L]
        tril_mask = torch.tril(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=0).view(1, L, 1, L)
        ac_tril = ac.masked_fill(~tril_mask, 0.0)

        v_new_c = uc - torch.einsum("blhk,bhkv->blhv", wc, state)
        vn_chunks.append(v_new_c)
        o_c = scale * torch.einsum("blhk,bhkv->blhv", qc, state) + torch.einsum("bihj,bjhv->bihv", ac_tril, v_new_c)
        o_chunks.append(o_c)

        g_end = gkf[:, c] if gk_is_last_only else gkf[:, t1 - 1]
        state = state * torch.exp2(g_end).unsqueeze(-1) + torch.einsum("blhk,blhv->bhkv", kc, v_new_c)

    h_out = torch.stack(h_chunks, dim=1)
    v_new_out = torch.cat(vn_chunks, dim=1)
    o_pre = torch.cat(o_chunks, dim=1)
    rstd = torch.rsqrt(o_pre.pow(2).mean(dim=-1) + norm_eps)  # [B, T, HV]

    if gw is not None:
        assert g0 is not None
        g_2d = g0.reshape(B * T, -1).float() @ gw.reshape(HV * V, -1).float().t()
        if gb is not None:
            g_2d = g_2d + gb.reshape(1, HV * V).float()
        gate_4d = g_2d.view(B, T, HV, V)
    elif out_gate_full is not None:
        gate_4d = out_gate_full.float()
    else:
        gate_4d = None

    y = torch.empty_like(o_pre)
    if norm_weight is not None and gate_4d is not None:
        y = (o_pre * rstd.unsqueeze(-1)) * norm_weight.view(1, 1, 1, V).float() * torch.sigmoid(gate_4d)

    return {
        "h": h_out,
        "v_new": v_new_out,
        "ht": state,
        "o_pre": o_pre,
        "rstd": rstd.reshape(B * T, HV),
        "y": y,
    }


@pytest.mark.cpu
def test_cuda_fwd_h_o_rmsnorm_eligibility_cpu() -> None:
    """L0 CPU: verify disabled mode and fail-closed REQUIRE=1 on CPU."""
    from speed.gdn2 import cuda_kernels as mod

    B, T, H, HV, K, V = 1, 64, 4, 4, 64, 128
    q = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    w = torch.randn((B, T, HV, K), dtype=torch.bfloat16)
    u = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    gk = torch.randn((B, 1, HV, K), dtype=torch.float32)
    A = torch.randn((B, T, HV, 64), dtype=torch.bfloat16)

    kw = dict(q=q, k=k, w=w, u=u, gk=gk, gk_is_last_only=True, A=A)
    with _temp_env({"GDN2_CUDA_FWD_H_O_RMSNORM": "0"}):
        ok, reason = mod.can_use_cuda_fwd_h_o_rmsnorm(**kw)
        assert not ok and reason.startswith("disabled_by_env")
    with _temp_env({"GDN2_CUDA_FWD_H_O_RMSNORM": "1", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "1"}):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM=1"):
            mod.can_use_cuda_fwd_h_o_rmsnorm(**kw)


class _FakeCudaTensor:
    """Lightweight CUDA tensor stub for zero-GPU CPU/contract eligibility testing."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
        contiguous: bool = True,
    ) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = True
        self._contiguous = contiguous
        strides = [1] * self.ndim
        acc = 1
        for i in range(self.ndim - 1, -1, -1):
            strides[i] = acc
            acc *= self.shape[i]
        self._strides = tuple(strides)
        self._numel = acc

    def is_contiguous(self) -> bool:
        return self._contiguous

    def stride(self, dim: int | None = None):
        if dim is None:
            return self._strides
        return self._strides[dim]

    def numel(self) -> int:
        return self._numel


@pytest.mark.cpu
@pytest.mark.contract
def test_cuda_fwd_h_o_rmsnorm_sm_underfill_guard_contract_cpu() -> None:
    """L0 CPU/Contract (Opt-1): verify SM-underfill guard on P=1 vs P>=2 and env overrides."""
    from speed.gdn2 import cuda_kernels as mod

    dev = torch.device("cuda:0")

    def _make_kw(*, B: int, T: int, H: int, HV: int, K: int = 64, V: int = 128, P: int = 1) -> dict:
        NT = (T + 63) // 64
        kw = dict(
            q=_FakeCudaTensor((B, T, H, K), dtype=torch.bfloat16, device=dev),
            k=_FakeCudaTensor((B, T, H, K), dtype=torch.bfloat16, device=dev),
            w=_FakeCudaTensor((B, T, HV, K), dtype=torch.bfloat16, device=dev),
            u=_FakeCudaTensor((B, T, HV, V), dtype=torch.bfloat16, device=dev),
            gk=_FakeCudaTensor((B, NT, HV, K), dtype=torch.float32, device=dev),
            gk_is_last_only=True,
            A=_FakeCudaTensor((B, T, HV, 64), dtype=torch.bfloat16, device=dev),
            norm_weight=_FakeCudaTensor((V,), dtype=torch.bfloat16, device=dev),
            g0=_FakeCudaTensor((B * T, 64), dtype=torch.bfloat16, device=dev),
            gw=_FakeCudaTensor((HV * V, 64), dtype=torch.bfloat16, device=dev),
            gb=_FakeCudaTensor((HV * V,), dtype=torch.bfloat16, device=dev),
            num_partitions=P,
            store_bf16_y=True,
            store_fp8=False,
        )
        if P >= 2:
            kw["h_init_cp"] = _FakeCudaTensor((B, P, HV, K, V), dtype=torch.float32, device=dev)
            kw["fwd_win_len"] = _FakeCudaTensor((B, HV, P), dtype=torch.int16, device=dev)
            kw["head_has_weak_fwd"] = _FakeCudaTensor((B, HV), dtype=torch.uint8, device=dev)
        return kw

    fake_props = SimpleNamespace(multi_processor_count=170)
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
        patch.object(torch.cuda, "get_device_properties", return_value=fake_props),
    ):
        # 1. "auto" mode + REQUIRE=0 + P=1 refuses when B * HV < max(32, sm_count // 2)
        with _temp_env({"GDN2_CUDA_FWD_H_O_RMSNORM": "auto", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0"}):
            # Typical RTX 5090 single-batch shape: B*HV=20 < 85 (both explicit sm_count and queried device props)
            ok, reason = mod.can_use_cuda_fwd_h_o_rmsnorm(**_make_kw(B=1, T=512, H=4, HV=20, P=1), sm_count=170)
            assert not ok and reason == "p1_underfills_sms", (ok, reason)
            ok_prop, reason_prop = mod.can_use_cuda_fwd_h_o_rmsnorm(**_make_kw(B=1, T=512, H=4, HV=20, P=1))
            assert not ok_prop and reason_prop == "p1_underfills_sms", (ok_prop, reason_prop)

            # Exact boundary at sm_count=170 -> threshold = max(32, 170 // 2) = 85
            ok_84, r_84 = mod.can_use_cuda_fwd_h_o_rmsnorm(**_make_kw(B=1, T=128, H=4, HV=84, P=1), sm_count=170)
            assert not ok_84 and r_84 == "p1_underfills_sms", (ok_84, r_84)
            ok_85, r_85 = mod.can_use_cuda_fwd_h_o_rmsnorm(**_make_kw(B=1, T=128, H=5, HV=85, P=1), sm_count=170)
            assert ok_85 and r_85 == "ok", (ok_85, r_85)
            ok_b5, r_b5 = mod.can_use_cuda_fwd_h_o_rmsnorm(**_make_kw(B=5, T=128, H=4, HV=20, P=1), sm_count=170)
            assert ok_b5 and r_b5 == "ok", (ok_b5, r_b5)

            # Floor threshold max(32, sm_count // 2) when sm_count=40 -> threshold = 32
            ok_24, r_24 = mod.can_use_cuda_fwd_h_o_rmsnorm(**_make_kw(B=1, T=128, H=4, HV=24, P=1), sm_count=40)
            assert not ok_24 and r_24 == "p1_underfills_sms", (ok_24, r_24)
            ok_32, r_32 = mod.can_use_cuda_fwd_h_o_rmsnorm(**_make_kw(B=1, T=128, H=4, HV=32, P=1), sm_count=40)
            assert ok_32 and r_32 == "ok", (ok_32, r_32)

            # allow_p1_underfill=True allows pre-check before AutoCP resolves P
            ok_pre, r_pre = mod.can_use_cuda_fwd_h_o_rmsnorm(
                **_make_kw(B=1, T=512, H=4, HV=20, P=1), allow_p1_underfill=True, sm_count=170
            )
            assert ok_pre and r_pre == "ok", (ok_pre, r_pre)

            # 2. "auto" mode + REQUIRE=0 ACCEPTS P >= 2 (P=2, 4, 8) even when B * HV < sm_count // 2
            for p_cp in (2, 4, 8):
                ok_cp, r_cp = mod.can_use_cuda_fwd_h_o_rmsnorm(
                    **_make_kw(B=1, T=512, H=4, HV=20, P=p_cp), sm_count=170
                )
                assert ok_cp and r_cp == "ok", (p_cp, ok_cp, r_cp)

        # 3. Explicit GDN2_CUDA_FWD_H_O_RMSNORM=1 ACCEPTS P=1 even when B * HV < sm_count // 2
        with _temp_env({"GDN2_CUDA_FWD_H_O_RMSNORM": "1", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0"}):
            ok_f1, r_f1 = mod.can_use_cuda_fwd_h_o_rmsnorm(
                **_make_kw(B=1, T=512, H=4, HV=20, P=1), sm_count=170
            )
            assert ok_f1 and r_f1 == "ok", (ok_f1, r_f1)

        # 4. Strict GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM=1 ACCEPTS P=1 in "auto" mode
        with _temp_env({"GDN2_CUDA_FWD_H_O_RMSNORM": "auto", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "1"}):
            ok_req, r_req = mod.can_use_cuda_fwd_h_o_rmsnorm(
                **_make_kw(B=1, T=512, H=4, HV=20, P=1), sm_count=170
            )
            assert ok_req and r_req == "ok", (ok_req, r_req)

        # 5. Disabled mode refuses even P=4; conflicting REQUIRE=1 with =0 fails closed
        with _temp_env({"GDN2_CUDA_FWD_H_O_RMSNORM": "0", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0"}):
            ok_dis, r_dis = mod.can_use_cuda_fwd_h_o_rmsnorm(
                **_make_kw(B=1, T=512, H=4, HV=20, P=4), sm_count=170
            )
            assert not ok_dis and r_dis.startswith("disabled_by_env"), (ok_dis, r_dis)
        with _temp_env({"GDN2_CUDA_FWD_H_O_RMSNORM": "0", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "1"}):
            with pytest.raises(RuntimeError, match="conflicts"):
                mod.can_use_cuda_fwd_h_o_rmsnorm(**_make_kw(B=1, T=512, H=4, HV=20, P=4), sm_count=170)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,B,T,H,HV,K,V,P,gate_rank,has_nw,has_gb,save_h,save_vn,store_ht,save_op,store_rstd,store_bf16_y,store_fp8",
    [
        ("serial_lr_bf16_orig_T65", 1, 65, 4, 8, 64, 128, 1, 64, True, True, False, False, True, False, False, True, False),
        ("serial_lr_R128_bf16_T131", 1, 131, 4, 8, 64, 128, 1, 128, True, False, True, True, True, True, True, True, False),
        ("serial_fullgate_fp8_T128", 2, 128, 4, 4, 64, 128, 1, 0, True, False, False, False, False, True, True, False, True),
        ("cp4_lr_R128_fp8_col_T500", 1, 500, 4, 8, 64, 128, 4, 128, True, True, True, False, True, True, True, False, True),
        ("cp4_skip_y_noweight_T257", 1, 257, 4, 8, 64, 64, 4, -1, False, False, True, True, True, True, True, False, False),
        # Opt-1: Forward CP P=2,4,8 + replay mode (store_y=False, save_o_pre=True, store_rstd=True)
        #        + BF16 lowrank gate + odd tail chunks T=65, 193, 577
        ("cp2_lr_R64_bf16_T65_tail", 1, 65, 4, 8, 64, 128, 2, 64, True, True, True, True, True, True, True, True, False),
        ("cp2_replay_skip_y_T65_tail", 1, 65, 4, 8, 64, 128, 2, -1, False, False, True, False, True, True, True, False, False),
        ("cp4_lr_R128_bf16_T193_tail", 1, 193, 4, 8, 64, 128, 4, 128, True, True, True, False, True, True, True, True, False),
        ("cp4_replay_skip_y_T193_tail", 1, 193, 4, 8, 64, 128, 4, -1, False, False, True, False, True, True, True, False, False),
        ("cp8_replay_skip_y_T512", 1, 512, 4, 8, 64, 128, 8, -1, False, False, True, False, True, True, True, False, False),
        ("cp8_fullgate_bf16_T577_tail", 1, 577, 4, 8, 64, 128, 8, 0, True, False, True, False, True, True, True, True, False),
        ("cp8_lr_R128_bf16_T577_tail", 1, 577, 4, 8, 64, 128, 8, 128, True, True, True, False, True, True, True, True, False),
    ],
)
def test_cuda_fwd_h_o_rmsnorm_parity_gpu(
    tag: str,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    P: int,
    gate_rank: int,
    has_nw: bool,
    has_gb: bool,
    save_h: bool,
    save_vn: bool,
    store_ht: bool,
    save_op: bool,
    store_rstd: bool,
    store_bf16_y: bool,
    store_fp8: bool,
) -> None:
    """L1 GPU: M4b fwd_h_o_rmsnorm vs independent FP32 reference (serial/CP, lowrank/full, BF16/FP8)."""
    device = require_cuda()
    if store_fp8 and torch.cuda.get_device_capability(device) < (8, 9):
        pytest.skip("SM8.9+ required for hardware FP8 E4M3 conversion")

    from speed.gdn2.cuda_intracard_cp import prepare_fwd_boundary_states
    from speed.gdn2.cuda_kernels import (
        can_use_cuda_fwd_h_o_rmsnorm,
        run_cuda_fwd_h_o_rmsnorm,
    )

    poison_cuda_allocator(device)
    scale = K ** -0.5
    gk_is_last_only = True
    has_h0 = True
    q, k, w, u, gk, Aqk, h0 = _make_m4b_inputs(
        device, B=B, T=T, H=H, HV=HV, K=K, V=V, gk_is_last_only=gk_is_last_only, has_h0=has_h0,
        seed=9600 + B * 13 + T * 3 + HV + P + max(0, gate_rank) + int(store_fp8) * 7,
    )

    M = B * T
    torch.manual_seed(9700 + T + P)
    norm_weight = (
        (torch.randn((V,), device=device) * 0.25 + 1.0).to(torch.bfloat16).contiguous()
        if has_nw
        else None
    )
    if gate_rank > 0:
        R = gate_rank
        g0_vals = (torch.randn((M, R), device=device) * 0.4).to(torch.bfloat16)
        # Non-contiguous strided slice with NaN-poisoned neighbor cols
        fgbw_pad = torch.full((M, R + 48), float("nan"), device=device, dtype=torch.bfloat16)
        fgbw_pad[:, 16 : 16 + R].copy_(g0_vals)
        g0 = fgbw_pad[:, 16 : 16 + R]
        gw = (torch.randn((HV * V, R), device=device) * 0.2).to(torch.bfloat16).contiguous()
        gb = ((torch.randn((HV * V,), device=device) * 0.2).to(torch.bfloat16).contiguous() if has_gb else None)
        out_gate_full = None
    elif gate_rank == 0:
        g0 = gw = gb = None
        out_gate_full = (torch.randn((B, T, HV, V), device=device) * 0.5).to(torch.bfloat16).contiguous()
    else:
        g0 = gw = gb = out_gate_full = None

    h_init_cp = fwd_win_len = head_has_weak_fwd = None
    if P >= 2:
        h_init_cp, fwd_win_raw, weak_fwd_raw = prepare_fwd_boundary_states(
            k, w, u, gk, h0, P, -14.4269504, gk_is_last_only,
            skip_strong_in_prepare=True, compute_bwd_cache=False, return_cache=False, use_v2=True,
        )
        fwd_win_len = fwd_win_raw.view(B, HV, P).contiguous()
        head_has_weak_fwd = weak_fwd_raw.view(B, HV).contiguous()

    ref = _golden_fwd_h_o_rmsnorm_fp32(
        q=q, k=k, w=w, u=u, gk=gk, gk_is_last_only=gk_is_last_only, A=Aqk, h0=h0,
        norm_weight=norm_weight, norm_eps=1e-5, out_gate_full=out_gate_full,
        g0=g0, gw=gw, gb=gb, scale=scale,
    )

    fp8_scale = fp8_amax = fp8_row_in = fp8_col_in = None
    scale_val = 1.0
    if store_fp8:
        ref_amax = ref["y"].abs().max().clamp(min=1e-4).item()
        scale_val = float(224.0 / ref_amax)
        fp8_scale = torch.tensor([scale_val], device=device, dtype=torch.float32)
        fp8_amax = torch.zeros((1,), device=device, dtype=torch.float32)
        # Pre-fill with 0x7F (E4M3 NaN byte) to expose unwritten bytes
        fp8_row_in = torch.full((M, HV * V), 0x7F, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)
        fp8_col_in = torch.full((HV * V, M), 0x7F, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)

    with _temp_env({"GDN2_CUDA_FWD_H_O_RMSNORM": "1", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "1"}):
        ok, reason = can_use_cuda_fwd_h_o_rmsnorm(
            q=q, k=k, w=w, u=u, gk=gk, gk_is_last_only=gk_is_last_only, A=Aqk, h0=h0,
            h_init_cp=h_init_cp, fwd_win_len=fwd_win_len, head_has_weak_fwd=head_has_weak_fwd,
            norm_weight=norm_weight, out_gate_full=out_gate_full, g0=g0, gw=gw, gb=gb,
            fp8_scale=fp8_scale, num_partitions=P, store_bf16_y=store_bf16_y, store_fp8=store_fp8,
        )
        assert ok and reason == "ok", (ok, reason)

    h_cu, vn_cu, ht_cu, op_cu, rstd_cu, y_cu, fp8_row_cu, fp8_col_cu, fp8_amax_cu = run_cuda_fwd_h_o_rmsnorm(
        q=q, k=k, w=w, u=u, gk=gk, gk_is_last_only=gk_is_last_only, A=Aqk, h0=h0,
        h_init_cp=h_init_cp, fwd_win_len=fwd_win_len, head_has_weak_fwd=head_has_weak_fwd,
        norm_weight=norm_weight, norm_eps=1e-5, out_gate_full=out_gate_full,
        g0=g0, gw=gw, gb=gb, fp8_scale=fp8_scale, fp8_amax_in=fp8_amax,
        fp8_out_row_in=fp8_row_in, fp8_out_col_in=fp8_col_in,
        num_partitions=P, scale=scale, save_h=save_h, save_v_new=save_vn,
        store_ht=store_ht, ht_is_fp32=True, save_o_pre=save_op, store_rstd=store_rstd,
        store_bf16_y=store_bf16_y, store_fp8=store_fp8, store_fp8_col=store_fp8,
    )

    if save_h:
        assert h_cu is not None
        assert_parity(h_cu, ref["h"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.999, name=f"{tag}.h")
    else:
        assert h_cu is None
    if save_vn:
        assert vn_cu is not None
        assert_parity(vn_cu, ref["v_new"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.999, name=f"{tag}.v_new")
    else:
        assert vn_cu is None
    if store_ht:
        assert ht_cu is not None
        assert_parity(ht_cu, ref["ht"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, dtype="fp32", name=f"{tag}.ht")
    else:
        assert ht_cu is None
    if save_op:
        assert op_cu is not None
        assert_parity(op_cu, ref["o_pre"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.o_pre")
    else:
        assert op_cu is None
    if store_rstd:
        assert rstd_cu is not None
        assert_parity(rstd_cu, ref["rstd"], atol=2e-2, rtol=2e-2, min_cos=0.9995, dtype="fp32", name=f"{tag}.rstd")
    else:
        assert rstd_cu is None
    if store_bf16_y:
        assert y_cu is not None
        assert_parity(y_cu, ref["y"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.bf16_y")
    else:
        assert y_cu is None

    if store_fp8:
        assert fp8_row_cu is not None and fp8_col_cu is not None and fp8_amax_cu is not None
        assert torch.equal(
            fp8_col_cu.view(torch.uint8), fp8_row_cu.view(torch.uint8).t().contiguous()
        ), f"{tag}: fp8_col != fp8_row.t()"
        deq_y = fp8_row_cu.view(torch.float8_e4m3fn).float().view(B, T, HV, V) / scale_val
        assert_parity(deq_y, ref["y"], atol=8e-2, rtol=8e-2, min_cos=0.995, dtype="fp8", name=f"{tag}.fp8_y")
        ref_amax_t = ref["y"].abs().max().view(1)
        assert_parity(fp8_amax_cu, ref_amax_t, atol=3e-2, rtol=2e-2, dtype="fp32", name=f"{tag}.fp8_amax")


@pytest.mark.gpu
def test_cuda_fwd_h_o_rmsnorm_cubin_resources_gpu() -> None:
    """Audit M4b kernel: LOCAL==0, STACK==0."""
    require_cuda()
    from speed.gdn2.cuda_kernels import inspect_gdn2_cuda_kernel_resources

    res = inspect_gdn2_cuda_kernel_resources("gdn2_fwd_h_o_rmsnorm_kernel")
    assert int(res["count"]) >= 1, res
    assert int(res["max_LOCAL"]) == 0, f"M4b spilled to LOCAL: {res}"
    assert int(res["max_STACK"]) == 0, f"M4b used STACK: {res}"


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("use_cp", [False, True])
def test_cuda_fwd_h_o_rmsnorm_upstream_dispatch_gpu(use_cp: bool) -> None:
    """L2 GPU: chunk_gated_delta_rule_fwd_h_o_pre_norm with GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM=1."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h_o_pre_norm
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    poison_cuda_allocator(device)
    B, T, H, HV, K, V = 1, 512, 4, 8, 64, 128
    scale = K ** -0.5
    q, k, w, u, gk, Aqk, h0 = _make_m4b_inputs(
        device, B=B, T=T, H=H, HV=HV, K=K, V=V, gk_is_last_only=True, has_h0=True, seed=9801 + int(use_cp)
    )
    R = 64
    g0 = (torch.randn((B, T, R), device=device) * 0.4).to(torch.bfloat16)
    gw = (torch.randn((HV * V, R), device=device) * 0.2).to(torch.bfloat16)
    gb = (torch.randn((HV * V,), device=device) * 0.2).to(torch.bfloat16)
    nw = (torch.randn((V,), device=device) * 0.25 + 1.0).to(torch.bfloat16)

    ref = _golden_fwd_h_o_rmsnorm_fp32(
        q=q, k=k, w=w, u=u, gk=gk, gk_is_last_only=True, A=Aqk, h0=h0,
        norm_weight=nw, norm_eps=1e-5, out_gate_full=None, g0=g0, gw=gw, gb=gb, scale=scale,
    )

    get_gdn2_cuda_stats(reset=True)
    env = {
        "GDN2_CUDA_FWD_H_O_RMSNORM": "1",
        "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "1",
        "GDN2_INTRACARD_CP": "1" if use_cp else "0",
        "GDN2_REQUIRE_INTRACARD_CP": "1" if use_cp else "0",
        "GDN2_INTRACARD_CP_PARTITIONS": "4",
    }
    with _temp_env(env):
        h_cu, vn_cu, ht_cu, o_cu, y_cu, rstd_cu = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            q=q, k=k, w=w, u=u, gk=gk, A=Aqk,
            out_gate=g0, out_gate_weight=gw, out_gate_bias=gb,
            out_norm_weight=nw, out_norm_eps=1e-5, scale=scale,
            initial_state=h0, output_final_state=True, chunk_size=64,
            save_h=False, save_new_value=False, store_o_rstd=False, store_y=True,
            gk_is_last_only=True,
        )
    st = get_gdn2_cuda_stats()
    assert st["fwd_h_o_rmsnorm_bf16_hits"] == 1, st
    assert st["fwd_h_o_rmsnorm_fallback_hits"] == 0, st
    if use_cp:
        assert st["fwd_h_o_rmsnorm_cp_hits"] == 1, st
    else:
        assert st["fwd_h_o_rmsnorm_cp_hits"] == 0, st
    assert h_cu is None and vn_cu is None and o_cu is None and rstd_cu is None
    assert_parity(y_cu, ref["y"], atol=3e-2, rtol=3e-2, min_cos=0.999, name="l2_m4b.y")
    assert_parity(ht_cu, ref["ht"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, dtype="fp32", name="l2_m4b.ht")


@pytest.mark.gpu
@pytest.mark.triton
def test_cuda_fwd_h_o_rmsnorm_upstream_skip_y_and_fp8_gpu() -> None:
    """L2 GPU: upstream store_y=False (norm_weight=None) and out_fp8_quantizer row+col+amax."""
    from types import SimpleNamespace

    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h_o_pre_norm
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    poison_cuda_allocator(device)
    B, T, H, HV, K, V, R = 1, 512, 4, 8, 64, 128, 128
    scale = K ** -0.5
    q, k, w, u, gk, Aqk, h0 = _make_m4b_inputs(
        device, B=B, T=T, H=H, HV=HV, K=K, V=V, gk_is_last_only=True, has_h0=True, seed=9851
    )
    g0 = (torch.randn((B, T, R), device=device) * 0.4).to(torch.bfloat16)
    gw = (torch.randn((HV * V, R), device=device) * 0.2).to(torch.bfloat16)
    gb = (torch.randn((HV * V,), device=device) * 0.2).to(torch.bfloat16)
    nw = (torch.randn((V,), device=device) * 0.25 + 1.0).to(torch.bfloat16)

    env = {
        "GDN2_CUDA_FWD_H_O_RMSNORM": "1",
        "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "1",
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_PARTITIONS": "4",
    }

    # Case A: store_y=False, out_norm_weight=None, save_h=True, store_o_rstd=True
    ref_skip = _golden_fwd_h_o_rmsnorm_fp32(
        q=q, k=k, w=w, u=u, gk=gk, gk_is_last_only=True, A=Aqk, h0=h0,
        norm_weight=None, norm_eps=1e-5, out_gate_full=None, g0=None, gw=None, gb=None, scale=scale,
    )
    get_gdn2_cuda_stats(reset=True)
    with _temp_env(env):
        h_cu, vn_cu, ht_cu, o_cu, y_cu, rstd_cu = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            q=q, k=k, w=w, u=u, gk=gk, A=Aqk,
            out_gate=None, out_gate_weight=None, out_gate_bias=None,
            out_norm_weight=None, out_norm_eps=1e-5, scale=scale,
            initial_state=h0, output_final_state=True, chunk_size=64,
            save_h=True, save_new_value=False, store_o_rstd=True, store_y=False,
            gk_is_last_only=True,
        )
    st_skip = get_gdn2_cuda_stats()
    assert st_skip["fwd_h_o_rmsnorm_bf16_hits"] == 1, st_skip
    assert st_skip["fwd_h_o_rmsnorm_fp8_hits"] == 0, st_skip
    assert st_skip["fwd_h_o_rmsnorm_cp_hits"] == 1, st_skip
    assert st_skip["fwd_h_o_rmsnorm_fallback_hits"] == 0, st_skip
    assert y_cu is None and vn_cu is None
    assert h_cu is not None and ht_cu is not None and o_cu is not None and rstd_cu is not None
    assert_parity(h_cu, ref_skip["h"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.999, name="l2_skip.h")
    assert_parity(ht_cu, ref_skip["ht"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, dtype="fp32", name="l2_skip.ht")
    assert_parity(o_cu, ref_skip["o_pre"], atol=3e-2, rtol=3e-2, min_cos=0.999, name="l2_skip.o")
    assert_parity(rstd_cu.view(B * T, HV), ref_skip["rstd"], atol=2e-2, rtol=2e-2, min_cos=0.9995, dtype="fp32", name="l2_skip.rstd")

    # Case B: store_y=True with out_fp8_quantizer (row + col + amax + out_fp8_slot)
    ref_fp8 = _golden_fwd_h_o_rmsnorm_fp32(
        q=q, k=k, w=w, u=u, gk=gk, gk_is_last_only=True, A=Aqk, h0=h0,
        norm_weight=nw, norm_eps=1e-5, out_gate_full=None, g0=g0, gw=gw, gb=gb, scale=scale,
    )
    ref_amax = ref_fp8["y"].abs().max().clamp(min=1e-4).item()
    scale_val = float(224.0 / ref_amax)
    fp8_scale = torch.tensor([scale_val], device=device, dtype=torch.float32)
    fp8_amax = torch.zeros((1,), device=device, dtype=torch.float32)
    quantizer = SimpleNamespace(scale=fp8_scale, amax=fp8_amax)
    fp8_slot: list[tuple] = []

    get_gdn2_cuda_stats(reset=True)
    with _temp_env(env):
        h_f, vn_f, ht_f, o_f, y_f, rstd_f = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            q=q, k=k, w=w, u=u, gk=gk, A=Aqk,
            out_gate=g0, out_gate_weight=gw, out_gate_bias=gb,
            out_norm_weight=nw, out_norm_eps=1e-5, scale=scale,
            initial_state=h0, output_final_state=True, chunk_size=64,
            save_h=False, save_new_value=False, store_o_rstd=False, store_y=True,
            gk_is_last_only=True,
            out_fp8_quantizer=quantizer,
            out_fp8_slot=fp8_slot,
            out_fp8_need_colwise=True,
        )
    st_fp8 = get_gdn2_cuda_stats()
    assert st_fp8["fwd_h_o_rmsnorm_fp8_hits"] == 1, st_fp8
    assert st_fp8["fwd_h_o_rmsnorm_bf16_hits"] == 0, st_fp8
    assert st_fp8["fwd_h_o_rmsnorm_cp_hits"] == 1, st_fp8
    assert st_fp8["fwd_h_o_rmsnorm_fallback_hits"] == 0, st_fp8
    assert h_f is None and vn_f is None and o_f is None and rstd_f is None and y_f is not None
    assert len(fp8_slot) == 1, fp8_slot
    row_e4m3, col_e4m3, scale_inv, sc_ptr, amax_ptr, m_fp8, c_fp8, has_col = fp8_slot[0]
    assert row_e4m3 is not None and col_e4m3 is not None
    assert sc_ptr == int(fp8_scale.data_ptr()) and amax_ptr == int(fp8_amax.data_ptr())
    assert (m_fp8, c_fp8, has_col) == (B * T, HV * V, True)
    assert torch.equal(col_e4m3.view(torch.uint8), row_e4m3.view(torch.uint8).t().contiguous())
    assert_parity(scale_inv, torch.tensor([1.0 / scale_val], device=device, dtype=torch.float32), atol=1e-6, rtol=1e-5, dtype="fp32", name="l2_fp8.scale_inv")
    deq_y = row_e4m3.view(torch.float8_e4m3fn).float().view(B, T, HV, V) / scale_val
    assert_parity(deq_y, ref_fp8["y"], atol=8e-2, rtol=8e-2, min_cos=0.995, dtype="fp8", name="l2_fp8.y")
    assert_parity(fp8_amax, ref_fp8["y"].abs().max().view(1), atol=3e-2, rtol=2e-2, dtype="fp32", name="l2_fp8.amax")
    assert_parity(ht_f, ref_fp8["ht"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, dtype="fp32", name="l2_fp8.ht")


@pytest.mark.gpu
@pytest.mark.triton
def test_cuda_fwd_h_o_rmsnorm_cp_partitions_and_sm_underfill_auto_gpu() -> None:
    """L2 GPU (Opt-1): verify SM-underfill refusal at P=1 in auto mode vs P=2,4,8 activation + tail chunks."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h_o_pre_norm
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats

    B, H, HV, K, V, R = 1, 4, 8, 64, 128, 64
    scale = K ** -0.5

    # Part 1: Live SM-underfill guard in "auto" mode (B*HV=8 < max(32, sm_count // 2) on every GPU)
    poison_cuda_allocator(device)
    q512, k512, w512, u512, gk512, A512, h0_512 = _make_m4b_inputs(
        device, B=B, T=512, H=H, HV=HV, K=K, V=V, gk_is_last_only=True, has_h0=True, seed=9901
    )
    torch.manual_seed(9902)
    g0_512 = (torch.randn((B, 512, R), device=device) * 0.4).to(torch.bfloat16)
    gw = (torch.randn((HV * V, R), device=device) * 0.2).to(torch.bfloat16)
    gb = (torch.randn((HV * V,), device=device) * 0.2).to(torch.bfloat16)
    nw = (torch.randn((V,), device=device) * 0.25 + 1.0).to(torch.bfloat16)
    ref512 = _golden_fwd_h_o_rmsnorm_fp32(
        q=q512, k=k512, w=w512, u=u512, gk=gk512, gk_is_last_only=True, A=A512, h0=h0_512,
        norm_weight=nw, norm_eps=1e-5, out_gate_full=None, g0=g0_512, gw=gw, gb=gb, scale=scale,
    )

    # P=1 in "auto" mode MUST refuse M4b with p1_underfills_sms and fall back cleanly to Triton
    get_gdn2_cuda_stats(reset=True)
    with _temp_env({
        "GDN2_CUDA_FWD_H_O_RMSNORM": "auto",
        "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }):
        _, _, ht_p1, _, y_p1, _ = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            q=q512, k=k512, w=w512, u=u512, gk=gk512, A=A512,
            out_gate=g0_512, out_gate_weight=gw, out_gate_bias=gb,
            out_norm_weight=nw, out_norm_eps=1e-5, scale=scale,
            initial_state=h0_512, output_final_state=True, chunk_size=64,
            save_h=False, save_new_value=False, store_o_rstd=False, store_y=True,
            gk_is_last_only=True,
        )
    st_p1 = get_gdn2_cuda_stats()
    assert st_p1["fwd_h_o_rmsnorm_bf16_hits"] == 0, st_p1
    assert st_p1["fwd_h_o_rmsnorm_cp_hits"] == 0, st_p1
    assert st_p1["fwd_h_o_rmsnorm_fallback_hits"] == 1, st_p1
    assert st_p1["last_fallback_reason"] == "p1_underfills_sms", st_p1
    assert_parity(y_p1, ref512["y"], atol=3e-2, rtol=3e-2, min_cos=0.999, name="auto_p1_fallback.y")
    assert_parity(ht_p1, ref512["ht"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, dtype="fp32", name="auto_p1_fallback.ht")

    # Part 2: Forward CP P=2, 4, 8 in "auto" mode MUST activate M4b (cp_hits > 0, fallback == 0)
    #         across BOTH BF16 lowrank gate (store_y=True) and replay mode (store_y=False, store_o_rstd=True)
    #         including odd tail chunks T=65, 193, 577 under allocator NaN poisoning.
    for T_len, P_cp, replay_mode in (
        (65, 2, False),
        (65, 2, True),
        (193, 4, False),
        (193, 4, True),
        (577, 8, False),
        (577, 8, True),
    ):
        tag = f"auto_cp_P{P_cp}_T{T_len}_{'replay' if replay_mode else 'bf16_lr'}"
        poison_cuda_allocator(device)
        q, k, w, u, gk, Aqk, h0 = _make_m4b_inputs(
            device, B=B, T=T_len, H=H, HV=HV, K=K, V=V, gk_is_last_only=True, has_h0=True,
            seed=9910 + T_len * 3 + P_cp + int(replay_mode),
        )
        torch.manual_seed(9950 + T_len + P_cp)
        g0 = (torch.randn((B, T_len, R), device=device) * 0.4).to(torch.bfloat16) if not replay_mode else None
        ref = _golden_fwd_h_o_rmsnorm_fp32(
            q=q, k=k, w=w, u=u, gk=gk, gk_is_last_only=True, A=Aqk, h0=h0,
            norm_weight=(None if replay_mode else nw), norm_eps=1e-5, out_gate_full=None,
            g0=g0, gw=(None if replay_mode else gw), gb=(None if replay_mode else gb), scale=scale,
        )

        get_gdn2_cuda_stats(reset=True)
        with _temp_env({
            "GDN2_CUDA_FWD_H_O_RMSNORM": "auto",
            "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_INTRACARD_CP": "1",
            "GDN2_REQUIRE_INTRACARD_CP": "1",
            "GDN2_INTRACARD_CP_PARTITIONS": str(P_cp),
        }):
            h_cu, vn_cu, ht_cu, o_cu, y_cu, rstd_cu = chunk_gated_delta_rule_fwd_h_o_pre_norm(
                q=q, k=k, w=w, u=u, gk=gk, A=Aqk,
                out_gate=(None if replay_mode else g0),
                out_gate_weight=(None if replay_mode else gw),
                out_gate_bias=(None if replay_mode else gb),
                out_norm_weight=(None if replay_mode else nw),
                out_norm_eps=1e-5, scale=scale,
                initial_state=h0, output_final_state=True, chunk_size=64,
                save_h=True, save_new_value=False, store_o_rstd=True, store_y=(not replay_mode),
                gk_is_last_only=True,
            )
        st = get_gdn2_cuda_stats()
        assert st["fwd_h_o_rmsnorm_bf16_hits"] == 1, (tag, st)
        assert st["fwd_h_o_rmsnorm_cp_hits"] == 1, (tag, st)
        assert st["fwd_h_o_rmsnorm_fallback_hits"] == 0, (tag, st)
        assert vn_cu is None
        assert h_cu is not None and ht_cu is not None and o_cu is not None and rstd_cu is not None
        assert_parity(h_cu, ref["h"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.999, name=f"{tag}.h")
        assert_parity(ht_cu, ref["ht"], atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, dtype="fp32", name=f"{tag}.ht")
        assert_parity(o_cu, ref["o_pre"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.o_pre")
        assert_parity(rstd_cu.view(B * T_len, HV), ref["rstd"], atol=2e-2, rtol=2e-2, min_cos=0.9995, dtype="fp32", name=f"{tag}.rstd")
        if replay_mode:
            assert y_cu is None, tag
        else:
            assert y_cu is not None, tag
            assert_parity(y_cu, ref["y"], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.y")
