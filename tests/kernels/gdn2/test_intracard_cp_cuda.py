"""Verification suite for CUDA Intra-Card CP and decay-aware truncated preparation.

Gate 0 (@pytest.mark.cpu): Env parsing, bootstrap.py registration, fail-closed REQUIRE=1,
    AutoCP partition resolution, and pure-Python decay-window math.
Gate 1 (@pytest.mark.gpu): Operator-level denoised Fwd+Bwd parity vs independent FP32
    golden references and serial Triton kernels with dirty inputs (GVA, non-multiple T,
    K=32/64, V=64/96/128/160, strong/weak/mixed/weak-tail heads, initial_state/dht,
    fused prepare_sm_fwd, M_bwd == M_fwd^T, cached vs uncached prepare_bwd, TILE_V=16 vs 32
    merge with transpose_m=True, fwd_h recompute CPCache hit, allocator NaN poisoning).
Gate 3 (@pytest.mark.gpu): True-skip timing ratio on strong-decay vs weak-decay heads.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import types
from typing import Any

import pytest

try:
    import torch
except ImportError:  # pragma: no cover - allows CPU Gate 0 without torch
    torch = None


REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_torchfree_gdn2_package() -> None:
    """Allow importing pure-Python `speed.gdn2.{autocp,cuda_intracard_cp}` on torch-free CPU hosts."""
    if "speed.gdn2" in sys.modules or torch is not None:
        return
    if "speed" not in sys.modules:
        pkg_speed = types.ModuleType("speed")
        pkg_speed.__path__ = [str(REPO_ROOT / "speed")]  # type: ignore[attr-defined]
        sys.modules["speed"] = pkg_speed
    pkg_gdn2 = types.ModuleType("speed.gdn2")
    pkg_gdn2.__path__ = [str(REPO_ROOT / "speed" / "gdn2")]  # type: ignore[attr-defined]
    sys.modules["speed.gdn2"] = pkg_gdn2


_ensure_torchfree_gdn2_package()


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


def _require_torch_cuda():
    """Skip GPU tests cleanly on CPU-only or torch-free hosts."""
    if torch is None:
        pytest.skip("PyTorch + CUDA GPU required")
    from tests.helpers import require_cuda

    return require_cuda()


def _poison_cuda_allocator(device, num_chunks: int = 4, chunk_mb: int = 16) -> None:
    """Fill & release CUDA allocator blocks with NaN to expose unmasked torch.empty reads."""
    assert torch is not None
    elems = (chunk_mb * 1024 * 1024) // 4
    blocks = [
        torch.full((elems,), float("nan"), device=device, dtype=torch.float32)
        for _ in range(num_chunks)
    ]
    torch.cuda.synchronize(device)
    del blocks


def _make_contractive_gdn2_inputs(
    device,
    *,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    BT: int = 64,
    seed: int = 4200,
):
    """Build physically valid contractive GDN-2 WY inputs covering strong, weak, mixed & weak-tail heads."""
    assert torch is not None
    torch.manual_seed(seed)
    NT = (T + BT - 1) // BT

    q = (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    u = (torch.randn(B, T, HV, V, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    do = (torch.randn(B, T, HV, V, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    A = (torch.randn(B, T, HV, BT, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    dv = (torch.randn(B, T, HV, V, device=device, dtype=torch.float32) * 0.20).to(torch.bfloat16)

    # Assign diverse decay regimes across all HV heads:
    #   hv % 4 == 0: pure strong decay ([-5.0, -3.5] per chunk -> truncates in 3-5 chunks)
    #   hv % 4 == 1: pure weak decay ([-0.15, -0.05] per chunk -> full affine M merge)
    #   hv % 4 == 2: mixed (strong first half, weak second half -> chain reset + mixed boundaries)
    #   hv % 4 == 3: strong on all early chunks, weak ONLY on the final quarter (weak tail p=P-1!)
    gk_last = torch.empty(B, NT, HV, K, device=device, dtype=torch.float32)
    mid = max(1, NT // 2)
    tail = max(1, (3 * NT) // 4)
    for hv in range(HV):
        mode = hv % 4
        if mode == 0:
            gk_last[:, :, hv, :] = -3.5 - 1.5 * torch.rand(B, NT, K, device=device)
        elif mode == 1:
            gk_last[:, :, hv, :] = -0.05 - 0.10 * torch.rand(B, NT, K, device=device)
        elif mode == 2:
            gk_last[:, :mid, hv, :] = -4.0 - torch.rand(B, mid, K, device=device)
            gk_last[:, mid:, hv, :] = -0.08 - 0.08 * torch.rand(B, NT - mid, K, device=device)
        else:
            gk_last[:, :tail, hv, :] = -4.5 - torch.rand(B, tail, K, device=device)
            gk_last[:, tail:, hv, :] = -0.06 - 0.06 * torch.rand(B, NT - tail, K, device=device)

    k_raw = torch.nn.functional.normalize(
        torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1
    )
    beta = 0.05 + 0.15 * torch.rand(B, T, HV, 1, device=device, dtype=torch.float32)
    t_idx = torch.arange(T, device=device)
    c_idx = t_idx // BT
    pos_in_chunk = ((t_idx % BT) + 1).float() / float(BT)

    # For GVA (HV > H), k is shared across group = HV // H value heads; use head-0 decay per group for k scaling
    group = HV // H
    gk_last_tok_hv = gk_last[:, c_idx, :, :]
    gk_tok_hv = gk_last_tok_hv * pos_in_chunk.view(1, T, 1, 1)
    gk_last_tok_h = gk_last_tok_hv[:, :, ::group, :]
    gk_tok_h = gk_tok_hv[:, :, ::group, :]
    k_raw_hv = k_raw.repeat_interleave(group, dim=2)

    k = (k_raw * torch.exp2(gk_last_tok_h - gk_tok_h)).to(torch.bfloat16)
    w = (beta * k_raw_hv * torch.exp2(gk_tok_hv)).to(torch.bfloat16)
    return q, k, w, u, do, dv, A, gk_last


def _serial_fwd_boundary_states_fp32_ref(
    k, w, u, gk_last, initial_state, P: int, BT: int = 64
):
    """Independent FP32 golden reference for forward boundary states h_init[B, P, HV, K, V]."""
    assert torch is not None
    B, T, H, K = k.shape
    HV, V = u.shape[2], u.shape[3]
    NT = (T + BT - 1) // BT
    group = HV // H

    k_f = k.float()
    w_f = w.float()
    u_f = u.float()
    gk_f = gk_last.float()

    h_cur = (
        torch.zeros((B, HV, K, V), device=k.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.float().clone()
    )
    h_bounds = torch.empty((B, P, HV, K, V), device=k.device, dtype=torch.float32)
    p_starts = {(p * NT) // P: p for p in range(P)}

    for c in range(NT):
        if c in p_starts:
            h_bounds[:, p_starts[c]] = h_cur
        t0 = c * BT
        t1 = min(T, t0 + BT)
        kc = k_f[:, t0:t1].repeat_interleave(group, dim=2)  # [B, L, HV, K]
        wc = w_f[:, t0:t1]                                  # [B, L, HV, K]
        uc = u_f[:, t0:t1]                                  # [B, L, HV, V]
        # v_new = u - W @ S
        ws = torch.einsum("bthk,bhkv->bthv", wc, h_cur)
        v_new = uc - ws
        # S <- diag(2^gk_last) S + K^T @ v_new
        decay = torch.exp2(gk_f[:, c, :, :]).unsqueeze(-1)  # [B, HV, K, 1]
        h_cur = h_cur * decay + torch.einsum("bthk,bthv->bhkv", kc, v_new)

    return h_bounds


def _serial_bwd_boundary_states_fp32_ref(
    q, k, w, do, dv, A, gk_last, dht, scale: float, P: int, BT: int = 64
):
    """Independent FP32 golden reference for backward boundary states dh_init[B, P, HV, K, V]."""
    assert torch is not None
    B, T, H, K = q.shape
    HV, V = do.shape[2], do.shape[3]
    NT = (T + BT - 1) // BT
    group = HV // H

    q_f = q.float()
    k_f = k.float()
    w_f = w.float()
    do_f = do.float()
    dv_f = None if dv is None else dv.float()
    A_f = None if A is None else A.float()
    gk_f = gk_last.float()

    dh_cur = (
        torch.zeros((B, HV, K, V), device=q.device, dtype=torch.float32)
        if dht is None
        else dht.float().clone()
    )
    dh_bounds = torch.empty((B, P, HV, K, V), device=q.device, dtype=torch.float32)
    p_ends = {((p + 1) * NT) // P - 1: p for p in range(P)}

    for c in range(NT - 1, -1, -1):
        if c in p_ends:
            dh_bounds[:, p_ends[c]] = dh_cur
        t0 = c * BT
        t1 = min(T, t0 + BT)
        L = t1 - t0
        qc = q_f[:, t0:t1].repeat_interleave(group, dim=2)
        kc = k_f[:, t0:t1].repeat_interleave(group, dim=2)
        wc = w_f[:, t0:t1]
        doc = do_f[:, t0:t1]

        dv_c = torch.einsum("bthk,bhkv->bthv", kc, dh_cur)
        if A_f is not None:
            ac = A_f[:, t0:t1, :, :L]  # [B, L_row, HV, L_col]
            tril_mask = torch.tril(torch.ones((L, L), device=q.device, dtype=torch.float32))
            ac_tril = ac * tril_mask.view(1, L, 1, L)
            # tril(A)^T @ dO: sum_j A[j, i] * dO[j]
            dv_c = dv_c + torch.einsum("bjhi,bjhv->bihv", ac_tril, doc)
        else:
            assert dv_f is not None
            dv_c = dv_c + dv_f[:, t0:t1]

        decay = torch.exp2(gk_f[:, c, :, :]).unsqueeze(-1)
        dh_cur = (
            dh_cur * decay
            + scale * torch.einsum("bthk,bthv->bhkv", qc, doc)
            - torch.einsum("bthk,bthv->bhkv", wc, dv_c)
        )

    return dh_bounds


# =============================================================================
# Gate 0: CPU Static & Contract Tests
# =============================================================================
@pytest.mark.cpu
def test_intracard_cp_env_and_bootstrap_contract_cpu() -> None:
    from speed.gdn2.cuda_intracard_cp import (
        DEFAULT_DECAY_TOL_LOG2,
        can_use_intracard_cp,
        parse_intracard_cp_env,
        resolve_num_partitions,
        validate_intracard_cp_env,
    )

    # 1. Verify all 12 Intra-Card CP env flags are dual-registered in speed/runtime/bootstrap.py
    bootstrap_text = (
        REPO_ROOT / "speed" / "runtime" / "bootstrap.py"
    ).read_text(encoding="utf-8")
    for flag in (
        "GDN2_INTRACARD_CP",
        "GDN2_REQUIRE_INTRACARD_CP",
        "GDN2_INTRACARD_CP_PARTITIONS",
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2",
        "GDN2_INTRACARD_CP_CACHE",
        "GDN2_INTRACARD_CP_REUSE_REPLAY",
        "GDN2_INTRACARD_CP_AUTOCP_MARGIN",
        "GDN2_INTRACARD_CP_FORCE",
        "GDN2_INTRACARD_CP_STAGE3_WARPS",
        "GDN2_INTRACARD_CP_STAGE3_STAGES",
        "GDN2_INTRACARD_CP_PTXAS_VERBOSE",
        "GDN2_INTRACARD_CP_BUILD_VERBOSE",
    ):
        assert bootstrap_text.count(f'"{flag}"') >= 2, f"{flag} must be in fixed and caller_overrides"

    # 2. Default env parsing across all 12 flags
    clean = {
        "GDN2_INTRACARD_CP": None,
        "GDN2_REQUIRE_INTRACARD_CP": None,
        "GDN2_INTRACARD_CP_PARTITIONS": None,
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": None,
        "GDN2_INTRACARD_CP_CACHE": None,
        "GDN2_INTRACARD_CP_REUSE_REPLAY": None,
        "GDN2_INTRACARD_CP_AUTOCP_MARGIN": None,
        "GDN2_INTRACARD_CP_FORCE": None,
        "GDN2_INTRACARD_CP_STAGE3_WARPS": None,
        "GDN2_INTRACARD_CP_STAGE3_STAGES": None,
        "GDN2_INTRACARD_CP_PTXAS_VERBOSE": None,
        "GDN2_INTRACARD_CP_BUILD_VERBOSE": None,
    }
    with _temp_env(clean):
        en, req, p_cfg, tol = validate_intracard_cp_env()
        assert en is False and req is False and p_cfg == "auto"
        assert math.isclose(tol, DEFAULT_DECAY_TOL_LOG2, rel_tol=1e-5)
        cfg0 = parse_intracard_cp_env()
        assert cfg0.reuse_replay is True
        assert cfg0.stage3_warps is None and cfg0.stage3_stages is None
        assert cfg0.ptxas_verbose is False and cfg0.build_verbose is False

    # 3. Fail-closed invalid values
    for bad in ("yes", "2", ""):
        with _temp_env({**clean, "GDN2_INTRACARD_CP": bad, "GDN2_REQUIRE_INTRACARD_CP": "0"}):
            with pytest.raises(RuntimeError):
                validate_intracard_cp_env()

    with _temp_env({**clean, "GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "1"}):
        with pytest.raises(RuntimeError, match="incompatible"):
            validate_intracard_cp_env()

    with _temp_env({**clean, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_PARTITIONS": "1"}):
        with pytest.raises(RuntimeError):
            validate_intracard_cp_env()

    with _temp_env({**clean, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "1.5"}):
        with pytest.raises(RuntimeError):
            validate_intracard_cp_env()

    # Stage 3 warps (2|4|8), stages (1..4), and build verbose flags (0|1): valid & fail-closed invalid
    for valid_w in ("2", "4", "8"):
        with _temp_env({**clean, "GDN2_INTRACARD_CP_STAGE3_WARPS": valid_w}):
            assert parse_intracard_cp_env().stage3_warps == int(valid_w)
    for bad_w in ("0", "3", "16", "", "abc"):
        with _temp_env({**clean, "GDN2_INTRACARD_CP_STAGE3_WARPS": bad_w}):
            with pytest.raises(RuntimeError, match="GDN2_INTRACARD_CP_STAGE3_WARPS"):
                parse_intracard_cp_env()

    for valid_s in ("1", "2", "3", "4"):
        with _temp_env({**clean, "GDN2_INTRACARD_CP_STAGE3_STAGES": valid_s}):
            assert parse_intracard_cp_env().stage3_stages == int(valid_s)
    for bad_s in ("0", "5", "-1", ""):
        with _temp_env({**clean, "GDN2_INTRACARD_CP_STAGE3_STAGES": bad_s}):
            with pytest.raises(RuntimeError, match="GDN2_INTRACARD_CP_STAGE3_STAGES"):
                parse_intracard_cp_env()

    for verbose_flag, attr_name in (
        ("GDN2_INTRACARD_CP_REUSE_REPLAY", "reuse_replay"),
        ("GDN2_INTRACARD_CP_PTXAS_VERBOSE", "ptxas_verbose"),
        ("GDN2_INTRACARD_CP_BUILD_VERBOSE", "build_verbose"),
    ):
        for raw_v, exp_v in (("0", False), ("1", True)):
            with _temp_env({**clean, verbose_flag: raw_v}):
                assert getattr(parse_intracard_cp_env(), attr_name) is exp_v
        for bad_v in ("2", "yes", "auto", ""):
            with _temp_env({**clean, verbose_flag: bad_v}):
                with pytest.raises(RuntimeError, match=verbose_flag):
                    parse_intracard_cp_env()

    # -inf is explicitly allowed to disable truncation for exact affine parity
    with _temp_env({**clean, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-inf"}):
        en, req, p_cfg, tol = validate_intracard_cp_env()
        assert en is True and math.isinf(tol) and tol < 0

    # 4. Calibrated roofline AutoCP partition resolution (L40S=142, H100=132, RTX 5090=170)
    with _temp_env(clean):
        # L40S HV=20 is HBM-bandwidth saturated -> P=1; under-saturated HV=4..8 -> P>=2
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=142, partitions_cfg="auto") == 1
        assert resolve_num_partitions(256, 1, 8, 128, sm_count=142, partitions_cfg="auto") >= 2
        assert resolve_num_partitions(256, 1, 4, 128, sm_count=142, partitions_cfg="auto") >= 2
        # H100 (2800 GB/s) checkpointed train / bwd_only & measured RTX 5090 (1500 GB/s) 32K fwd_only / HV=8 train -> P>=2
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=132, partitions_cfg="auto", include_recompute_h=True) >= 2
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=132, partitions_cfg="auto", mode="bwd_only", tile_v=16) >= 2
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=170, partitions_cfg="auto", mode="fwd_only") >= 2
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=170, partitions_cfg="auto", tile_v=128, tile_v_bwd=128, mode="train") >= 2
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=170, partitions_cfg="auto", include_recompute_h=True, mode="train") >= 2
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=170, partitions_cfg="auto", mode="bwd_only", tile_v=16) == 1
        assert resolve_num_partitions(512, 1, 20, 128, sm_count=170, partitions_cfg="auto", mode="fwd_only") >= 2
        assert resolve_num_partitions(256, 1, 8, 128, sm_count=170, partitions_cfg="auto") >= 2
        assert resolve_num_partitions(256, 8, 20, 128, sm_count=142, partitions_cfg="auto") == 1
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=142, partitions_cfg=8) == 8
        assert resolve_num_partitions(16, 1, 20, 128, sm_count=142, partitions_cfg="auto") == 1

    # 5. Capability gate + fail-closed REQUIRE=1 vs AutoCP suppression when REQUIRE=0
    base_kw = dict(
        is_cuda=True,
        dtype_is_bf16=True,
        gk_is_present=True,
        g_is_none=True,
        cu_seqlens_is_none=True,
        state_v_first=False,
        chunk_size=64,
        B=1,
        NT=256,
        H=20,
        HV=20,
        K=64,
        V=128,
        sm_count=142,
    )
    with _temp_env({**clean, "GDN2_INTRACARD_CP": "1", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        ok_sat, reason_sat, p_sat, _ = can_use_intracard_cp(**base_kw)
        assert ok_sat is False and p_sat == 1 and reason_sat == "no_speedup"

    with _temp_env({**clean, "GDN2_INTRACARD_CP": "1", "GDN2_REQUIRE_INTRACARD_CP": "1"}):
        ok, reason, P, _ = can_use_intracard_cp(**base_kw)
        assert ok and reason == "ok" and P >= 2

        bad_kw = dict(base_kw, K=128)
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_INTRACARD_CP=1"):
            can_use_intracard_cp(**bad_kw)

        bad_kw2 = dict(base_kw, is_cuda=False)
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_INTRACARD_CP=1"):
            can_use_intracard_cp(**bad_kw2)


@pytest.mark.cpu
def test_intracard_cp_decay_window_planner_math_cpu() -> None:
    from speed.gdn2.cuda_intracard_cp import DEFAULT_DECAY_TOL_LOG2, plan_decay_windows_reference

    NT, HV, K, P = 64, 3, 16, 4  # 16 chunks per partition
    gk_last = []
    for _c in range(NT):
        gk_last.append([
            [-5.0] * K,
            [-0.1] * K,
            [-5.0] * (K - 1) + [-0.2],
        ])

    fwd_win, bwd_win = plan_decay_windows_reference(gk_last, P=P, tau_log2=DEFAULT_DECAY_TOL_LOG2)
    assert fwd_win[0] == [0, 3, 3, 3]
    assert bwd_win[0] == [3, 3, 3, 0]
    assert fwd_win[1] == [0, 0, 0, 0]
    assert bwd_win[1] == [0, 0, 0, 0]
    assert fwd_win[2] == [0, 0, 0, 0]
    assert bwd_win[2] == [0, 0, 0, 0]

    fwd_no_trunc, bwd_no_trunc = plan_decay_windows_reference(gk_last, P=P, tau_log2=float("-inf"))
    assert all(w == 0 for row in fwd_no_trunc for w in row)
    assert all(w == 0 for row in bwd_no_trunc for w in row)


@pytest.mark.cpu
def test_replay_entry_cp_cache_lifecycle_and_same_device_cpu() -> None:
    """P1-2 L0/CPU unit tests: _same_device, GDN2IntraCPCache validation, and _ReplayEntry cleanup."""
    import weakref

    from speed.gdn2.cuda_intracard_cp import GDN2IntraCPCache, _same_device

    # 1. _same_device normalization across explicit indexed CUDA, unindexed CUDA, CPU, and invalid values
    class _FakeDev:
        def __init__(self, dev_type: str, index: int | None = None) -> None:
            self.type = dev_type
            self.index = index

        def __eq__(self, other: object) -> bool:
            return (
                isinstance(other, _FakeDev)
                and self.type == other.type
                and self.index == other.index
            )

    dev_cpu = _FakeDev("cpu", None)
    dev_cuda_unindexed = _FakeDev("cuda", None)
    dev_cuda0 = _FakeDev("cuda", 0)
    dev_cuda1 = _FakeDev("cuda", 1)

    assert _same_device(dev_cpu, _FakeDev("cpu", None)) is True
    assert _same_device(dev_cuda0, _FakeDev("cuda", 0)) is True
    assert _same_device(dev_cuda0, dev_cuda_unindexed) is True
    assert _same_device(dev_cuda_unindexed, dev_cuda0) is True
    assert _same_device(dev_cuda0, dev_cuda1) is False
    assert _same_device(dev_cuda1, dev_cuda_unindexed) is False
    assert _same_device(dev_cuda0, dev_cpu) is False
    assert _same_device(dev_cuda0, None) is False
    assert _same_device("cuda:0", dev_cuda0) is False

    if torch is not None:
        assert _same_device(torch.device("cuda:0"), torch.device("cuda")) is True
        assert _same_device(torch.device("cuda"), torch.device("cuda:0")) is True
        assert _same_device(torch.device("cuda:0"), torch.device("cuda:1")) is False
        assert _same_device(torch.device("cuda:0"), torch.device("cpu")) is False

    # 2. GDN2IntraCPCache symmetry & device normalization checks on lightweight CUDA-like stubs
    class _StubTensor:
        def __init__(self, shape: tuple[int, ...], dev: Any, ptr: int = 1001) -> None:
            self.shape = shape
            self.device = dev
            self.is_cuda = getattr(dev, "type", None) == "cuda"
            self._ptr = ptr

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            n = 1
            for s in self.shape:
                n *= s
            return n

        def data_ptr(self) -> int:
            return self._ptr

    B, T, NT, P, HV, K, V = 1, 512, 8, 2, 4, 64, 128
    tau = -14.426950
    init_stub = _StubTensor((B, HV, K, V), dev_cuda0, ptr=4242)
    cache = GDN2IntraCPCache(
        P=P,
        tau_log2=tau,
        gk_is_last_only=True,
        h_init=_StubTensor((B, P, HV, K, V), dev_cuda0),
        m_fwd=_StubTensor((B, P, HV, K, K), dev_cuda0),
        fwd_win=_StubTensor((B * HV, P), dev_cuda0),
        bwd_win=_StubTensor((B * HV, P), dev_cuda0),
        weak_fwd=_StubTensor((B * HV,), dev_cuda0),
        weak_bwd=_StubTensor((B * HV,), dev_cuda0),
        B=B,
        T=T,
        NT=NT,
        HV=HV,
        K=K,
        V=V,
        has_initial_state=True,
        initial_state_ptr=4242,
    )
    # Valid for BOTH explicit cuda:0 and unindexed cuda
    for dev_ok in (dev_cuda0, dev_cuda_unindexed):
        assert cache.is_valid_for_bwd(
            B=B, T=T, NT=NT, HV=HV, K=K, device=dev_ok, gk_is_last_only=True, tau_log2=tau
        )
        assert cache.is_valid_for_fwd_recompute(
            B=B, T=T, NT=NT, HV=HV, K=K, V=V, device=dev_ok,
            gk_is_last_only=False, tau_log2=tau, initial_state=init_stub,
        )
    # Fail-closed rejections: wrong device, tau mismatch, T mismatch, initial_state_id mismatch
    for dev_bad in (dev_cpu, dev_cuda1):
        assert not cache.is_valid_for_bwd(
            B=B, T=T, NT=NT, HV=HV, K=K, device=dev_bad, gk_is_last_only=True, tau_log2=tau
        )
        assert not cache.is_valid_for_fwd_recompute(
            B=B, T=T, NT=NT, HV=HV, K=K, V=V, device=dev_bad,
            gk_is_last_only=True, tau_log2=tau, initial_state=init_stub,
        )
    assert not cache.is_valid_for_fwd_recompute(
        B=B, T=T, NT=NT, HV=HV, K=K, V=V, device=dev_cuda0,
        gk_is_last_only=True, tau_log2=float("-inf"), initial_state=init_stub,
    )
    assert not cache.is_valid_for_fwd_recompute(
        B=B, T=T, NT=NT, HV=HV, K=K, V=V, device=dev_cuda0,
        gk_is_last_only=True, tau_log2=tau, initial_state=init_stub, initial_state_id=9999,
    )
    assert not cache.is_valid_for_bwd(
        B=B, T=T + 64, NT=NT, HV=HV, K=K, device=dev_cuda0, gk_is_last_only=True, tau_log2=tau
    )

    # 3. _ReplayEntry.saved_cp_cache / take_saved_cp_cache / _release_generation / exception cleanup
    if torch is not None:
        try:
            from fla.ops.kda import replay_cache as rc_mod
        except ModuleNotFoundError as exc:
            if exc.name != "triton" and not (exc.name or "").startswith("fla"):
                raise
            import importlib.util

            rc_path = REPO_ROOT / "speed" / "overlays" / "fla" / "fla" / "ops" / "kda" / "replay_cache.py"
            spec = importlib.util.spec_from_file_location("_test_kda_replay_cache_cpu", rc_path)
            assert spec is not None and spec.loader is not None
            rc_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rc_mod)

        _ReplayEntry = rc_mod._ReplayEntry
        _release_generation = rc_mod._release_generation
        checkpoint_replay_contexts = rc_mod.checkpoint_replay_contexts
        checkpoint_replay_entry = rc_mod.checkpoint_replay_entry

        e1 = _ReplayEntry()
        assert e1.saved_cp_cache is None
        sentinel = object()
        e1.saved_cp_cache = sentinel
        assert e1.take_saved_cp_cache() is sentinel
        assert e1.saved_cp_cache is None
        assert e1.take_saved_cp_cache() is None

        # Generation-guarded _release_generation clears matching entry only, preserving newer replay
        gen1, gen2 = object(), object()
        e1.generation = gen1
        e1.payload = ("p1",)
        e1.saved_o = ("o1",)
        e1.saved_cp_cache = object()

        e2 = _ReplayEntry()
        e2.generation = gen2
        e2_cache = object()
        e2.saved_cp_cache = e2_cache

        _release_generation((weakref.ref(e1), weakref.ref(e2)), gen1)
        assert e1.payload is None and e1.saved_o is None and e1.saved_cp_cache is None and e1.generation is None
        assert e2.saved_cp_cache is e2_cache and e2.generation is gen2

        # Real PyTorch non-reentrant checkpoint lifecycle:
        #   (a) orig_fwd -> replay handoff via take_saved_cp_cache()
        #   (b) unconsumed saved_cp_cache auto-released by autograd engine's _release_generation callback
        #   (c) exception inside replay clears saved_cp_cache via _ReplaySlot.clear_all()
        import torch.utils.checkpoint as torch_ckpt

        with _temp_env({"KDA_REPLAY_REUSE": "1"}):
            rec_a: dict[str, Any] = {}

            def _fn_handoff(x_in: torch.Tensor) -> torch.Tensor:
                ent, is_rep = checkpoint_replay_entry(True)
                assert ent is not None
                if not is_rep:
                    ent.saved_cp_cache = sentinel
                    rec_a["entry"] = ent
                else:
                    rec_a["replayed"] = ent.take_saved_cp_cache()
                return torch.sin(x_in) * x_in

            xa = torch.randn(4, requires_grad=True)
            ya = torch_ckpt.checkpoint(
                _fn_handoff, xa, use_reentrant=False, context_fn=checkpoint_replay_contexts
            )
            ya.sum().backward()
            assert rec_a["replayed"] is sentinel
            assert rec_a["entry"].saved_cp_cache is None

            rec_b: dict[str, Any] = {}

            def _fn_unconsumed(x_in: torch.Tensor) -> torch.Tensor:
                ent, is_rep = checkpoint_replay_entry(True)
                assert ent is not None
                if not is_rep:
                    ent.saved_cp_cache = object()
                    rec_b["entry"] = ent
                return torch.sin(x_in) * x_in

            xb = torch.randn(4, requires_grad=True)
            yb = torch_ckpt.checkpoint(
                _fn_unconsumed, xb, use_reentrant=False, context_fn=checkpoint_replay_contexts
            )
            yb.sum().backward()
            assert rec_b["entry"].saved_cp_cache is None

            rec_c: dict[str, Any] = {}

            def _fn_boom(x_in: torch.Tensor) -> torch.Tensor:
                ent, is_rep = checkpoint_replay_entry(True)
                assert ent is not None
                if not is_rep:
                    ent.saved_cp_cache = object()
                    rec_c["entry"] = ent
                    return torch.sin(x_in) * x_in
                raise RuntimeError("boom_in_replay")

            xc = torch.randn(4, requires_grad=True)
            yc = torch_ckpt.checkpoint(
                _fn_boom, xc, use_reentrant=False, context_fn=checkpoint_replay_contexts
            )
            with pytest.raises(RuntimeError, match="boom_in_replay"):
                yc.sum().backward()
            assert rec_c["entry"].saved_cp_cache is None


# =============================================================================
# Gate 1: Operator-Level GPU Parity Tests (No E2E!)
# =============================================================================


@pytest.mark.gpu
@pytest.mark.parametrize("K,V,H,HV,T,P", [
    (64, 128, 4, 20, 512, 4),    # GVA H=4, HV=20, NV_TILES=4 (half-tile v_acc[2][4] zero-spill path)
    (32, 96, 4, 8, 500, 4),      # K=32, V=96 (NV_TILES=3), non-multiple T
    (16, 32, 4, 8, 512, 4),      # K=16, V=32 (NV_TILES=1, sub-warp K<32 Stage 0 shuffle reduction)
    (64, 64, 8, 8, 512, 4),      # V=64 (NV_TILES=2)
    (64, 160, 4, 8, 512, 4),     # V=160 (>128 overflow S-only path, zero redundant M)
])
@pytest.mark.parametrize("use_init_state", [False, True])
def test_intracard_cp_fused_prepare_sm_fwd_vs_fp32_golden_gpu(
    K: int, V: int, H: int, HV: int, T: int, P: int, use_init_state: bool
) -> None:
    """Gate 1(a): Fused prepare_sm_fwd vs independent serial FP32 golden reference + NaN poisoning."""
    device = _require_torch_cuda()
    assert torch is not None
    from tests.helpers import assert_parity, compute_parity_metrics
    from speed.gdn2.cuda_intracard_cp import load_gdn2_intracard_cp_ext

    ext = load_gdn2_intracard_cp_ext()
    _poison_cuda_allocator(device)

    B, BT = 1, 64
    _, k, w, u, _, _, _, gk_last = _make_contractive_gdn2_inputs(
        device, B=B, T=T, H=H, HV=HV, K=K, V=V, BT=BT, seed=5100 + K + V + T + int(use_init_state)
    )
    h0 = (torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.2) if use_init_state else None
    h_ref = _serial_fwd_boundary_states_fp32_ref(k, w, u, gk_last, h0, P=P, BT=BT)

    # 1. With compute_bwd_cache=True and skip_strong_in_prepare=False (all boundaries materialized)
    _poison_cuda_allocator(device)
    h_init, fwd_win, weak_fwd, m_fwd, bwd_win, weak_bwd = ext.prepare_fwd(
        k, w, u, gk_last, h0, P, -14.4269504, True, False, True
    )
    m_golden = compute_parity_metrics(h_init, h_ref)

    # Verify bidirectional & one-sided Stage 0 plan (compute_fwd/compute_bwd toggles) match standalone ext.plan
    p_fwd, p_bwd, p_wf, p_wb = ext.plan(gk_last, T, P, -14.4269504, True, True, True)
    p_fwd_only, p_bwd_zero, p_wf_only, p_wb_zero = ext.plan(gk_last, T, P, -14.4269504, True, True, False)
    p_fwd_zero, p_bwd_only, p_wf_zero, p_wb_only = ext.plan(gk_last, T, P, -14.4269504, True, False, True)

    # Verify compute_bwd_cache=False returns empty {0} cache tensors & matches h_init
    _poison_cuda_allocator(device)
    h_nocache, _, _, m_empty, bw_empty, wb_empty = ext.prepare_fwd(
        k, w, u, gk_last, h0, P, -14.4269504, True, False, False
    )
    m_nocache = compute_parity_metrics(h_nocache, h_init)

    print(
        f"[Gate 1a prepare_sm_fwd] K={K} V={V} H={H} HV={HV} T={T} P={P} h0={int(use_init_state)} "
        f"vs_fp32(max_abs={m_golden['max_abs']:.4e}, cos={m_golden['cos_sim']:.6f}) "
        f"nocache_vs_cached(max_abs={m_nocache['max_abs']:.4e}, cos={m_nocache['cos_sim']:.6f})",
        flush=True,
    )

    assert tuple(h_init.shape) == (B, P, HV, K, V)
    assert tuple(m_fwd.shape) == (B, P, HV, K, K)
    assert tuple(bwd_win.shape) == (B * HV, P)
    assert tuple(weak_bwd.shape) == (B * HV,)
    assert torch.isfinite(h_init).all(), "NaN/Inf leaked into fused prepare_fwd h_init"

    assert_parity(
        h_init, h_ref, atol=2.5e-2, rtol=2.5e-2, min_cos=0.999,
        name=f"prepare_sm_fwd.K{K}.V{V}.T{T}.h0{int(use_init_state)}",
    )
    assert torch.equal(fwd_win, p_fwd)
    assert torch.equal(bwd_win, p_bwd)
    assert torch.equal(weak_fwd, p_wf)
    assert torch.equal(weak_bwd, p_wb)
    assert torch.equal(p_fwd_only, p_fwd) and torch.equal(p_wf_only, p_wf)
    assert (p_bwd_zero == 0).all() and (p_wb_zero == 0).all()
    assert torch.equal(p_bwd_only, p_bwd) and torch.equal(p_wb_only, p_wb)
    assert (p_fwd_zero == 0).all() and (p_wf_zero == 0).all()
    assert m_empty.numel() == 0 and bw_empty.numel() == 0 and wb_empty.numel() == 0
    assert_parity(h_nocache, h_init, atol=1e-4, rtol=1e-4, min_cos=0.99999, name="prepare_sm_fwd.nocache_vs_cached")


@pytest.mark.gpu
@pytest.mark.parametrize("K,H,HV,T,P", [
    (64, 4, 20, 512, 4),   # Production GVA geometry
    (32, 4, 8, 500, 4),    # K=32 + non-multiple T
])
def test_intracard_cp_m_bwd_equals_m_fwd_transpose_gpu(
    K: int, H: int, HV: int, T: int, P: int
) -> None:
    """Gate 1(b): Direct CUDA M_bwd == M_fwd^T numerical parity + fused M_fwd parity on p=0..P-1."""
    device = _require_torch_cuda()
    assert torch is not None
    from tests.helpers import assert_parity, compute_parity_metrics
    from speed.gdn2.cuda_intracard_cp import load_gdn2_intracard_cp_ext

    ext = load_gdn2_intracard_cp_ext()
    _poison_cuda_allocator(device)

    B, V, BT = 1, 64, 64
    _, k, w, u, _, _, _, gk_last = _make_contractive_gdn2_inputs(
        device, B=B, T=T, H=H, HV=HV, K=K, V=V, BT=BT, seed=6200 + K + T
    )

    m_fwd = ext.prepare_m_only(k, w, gk_last, None, P, True, False)
    m_bwd = ext.prepare_m_only(k, w, gk_last, None, P, True, True)
    m_fwd_t = m_fwd.transpose(-1, -2).contiguous()
    m_ident = compute_parity_metrics(m_bwd, m_fwd_t)

    # Also verify fused prepare_fwd(compute_bwd_cache=True) produces identical m_fwd on every weak partition
    # (including p = P-1 where only bwd_win[P-2] == 0 requires M_fwd[P-1]!)
    _poison_cuda_allocator(device)
    _, fwd_win, _, m_fused, bwd_win, _ = ext.prepare_fwd(
        k, w, u, gk_last, None, P, -14.4269504, True, True, True
    )
    worst_fused_err = 0.0
    worst_fused_cos = 1.0
    weak_pairs: list[tuple[int, int, int, int]] = []
    for bh in range(B * HV):
        b_idx, hv_idx = bh // HV, bh % HV
        for p in range(P):
            need_m_fwd = (p < P - 1) and (int(fwd_win[bh, p + 1].item()) == 0)
            need_m_bwd = (p >= 1) and (int(bwd_win[bh, p - 1].item()) == 0)
            if need_m_fwd or need_m_bwd:
                weak_pairs.append((bh, b_idx, hv_idx, p))
                mm = compute_parity_metrics(m_fused[b_idx, p, hv_idx], m_fwd[b_idx, p, hv_idx])
                worst_fused_err = max(worst_fused_err, mm["max_abs"])
                worst_fused_cos = min(worst_fused_cos, mm["cos_sim"])

    print(
        f"[Gate 1b m_bwd==m_fwd^T] K={K} H={H} HV={HV} T={T} P={P} "
        f"m_ident(max_abs={m_ident['max_abs']:.4e}, cos={m_ident['cos_sim']:.6f}) "
        f"weak_parts={len(weak_pairs)} fused_worst(max_abs={worst_fused_err:.4e}, cos={worst_fused_cos:.6f})",
        flush=True,
    )

    assert tuple(m_fwd.shape) == (B, P, HV, K, K)
    assert torch.isfinite(m_fwd).all() and torch.isfinite(m_bwd).all()
    assert len(weak_pairs) > 0, "Expected at least one weak partition in test inputs"

    assert_parity(
        m_bwd,
        m_fwd_t,
        atol=5e-3,
        rtol=5e-3,
        min_cos=0.9998,
        name=f"m_bwd_vs_m_fwd_T.K{K}.T{T}",
    )

    for bh, b_idx, hv_idx, p in weak_pairs:
        assert_parity(
            m_fused[b_idx, p, hv_idx],
            m_fwd[b_idx, p, hv_idx],
            atol=1e-4,
            rtol=1e-4,
            min_cos=0.99999,
            name=f"fused_m_fwd.bh{bh}.p{p}",
        )


@pytest.mark.gpu
@pytest.mark.parametrize("K,V,H,HV,T,P,use_A", [
    (64, 128, 4, 20, 512, 4, True),    # Production GVA + fused A
    (32, 96, 4, 8, 500, 4, False),     # K=32, V=96, non-multiple T + explicit dv
])
@pytest.mark.parametrize("use_dht", [False, True])
def test_intracard_cp_prepare_bwd_cached_vs_uncached_and_fp32_golden_gpu(
    K: int, V: int, H: int, HV: int, T: int, P: int, use_A: bool, use_dht: bool
) -> None:
    """Gate 1(c): prepare_bwd_boundary_states(cp_cache=cache) vs uncached & FP32 reference + hit counters."""
    device = _require_torch_cuda()
    assert torch is not None
    from tests.helpers import assert_parity, compute_parity_metrics
    from speed.gdn2.cuda_intracard_cp import (
        get_intracard_cp_stats,
        load_gdn2_intracard_cp_ext,
        prepare_bwd_boundary_states,
        prepare_fwd_boundary_states,
    )

    _poison_cuda_allocator(device)
    B, BT = 1, 64
    scale = K ** -0.5
    q, k, w, u, do, dv, A, gk_last = _make_contractive_gdn2_inputs(
        device, B=B, T=T, H=H, HV=HV, K=K, V=V, BT=BT, seed=7300 + K + V + int(use_A) + int(use_dht) * 11
    )
    dht = (torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.2) if use_dht else None
    dv_arg = None if use_A else dv
    a_arg = A if use_A else None

    dh_ref = _serial_bwd_boundary_states_fp32_ref(
        q, k, w, do, dv_arg, a_arg, gk_last, dht, scale=scale, P=P, BT=BT
    )

    # 1. Build CPCache via fused forward preparation
    get_intracard_cp_stats(reset=True)
    _poison_cuda_allocator(device)
    _, _, _, cache = prepare_fwd_boundary_states(
        k, w, u, gk_last, None, P, -14.4269504, True,
        skip_strong_in_prepare=False, compute_bwd_cache=True, return_cache=True,
    )

    # 2. Cached backward preparation (MUST skip plan & prepare_m, use M_fwd^T, and increment cp_cache_bwd_hits!)
    _poison_cuda_allocator(device)
    dh_cached, bwd_win_c, weak_bwd_c = prepare_bwd_boundary_states(
        q, k, w, do, dv_arg, a_arg, gk_last, dht, scale, P, -14.4269504, True,
        skip_strong_in_prepare=False, cp_cache=cache,
    )
    stats_after_cached = get_intracard_cp_stats()

    # 3. Uncached standalone backward preparation (MUST increment cp_cache_misses)
    _poison_cuda_allocator(device)
    dh_uncached, bwd_win_u, weak_bwd_u = prepare_bwd_boundary_states(
        q, k, w, do, dv_arg, a_arg, gk_last, dht, scale, P, -14.4269504, True,
        skip_strong_in_prepare=False, cp_cache=None,
    )
    stats_after_uncached = get_intracard_cp_stats()

    m_cu = compute_parity_metrics(dh_cached, dh_uncached)
    m_cr = compute_parity_metrics(dh_cached, dh_ref)
    print(
        f"[Gate 1c prepare_bwd] K={K} V={V} T={T} use_A={use_A} use_dht={use_dht} "
        f"cached_stats={stats_after_cached} uncached_stats={stats_after_uncached} "
        f"cached_vs_uncached(max_abs={m_cu['max_abs']:.4e}, cos={m_cu['cos_sim']:.6f}) "
        f"cached_vs_fp32(max_abs={m_cr['max_abs']:.4e}, cos={m_cr['cos_sim']:.6f})",
        flush=True,
    )

    assert stats_after_cached["cp_cache_bwd_hits"] == 1
    assert stats_after_cached["cp_cache_misses"] == 0
    assert stats_after_cached["bwd_hits"] == 1
    assert stats_after_uncached["cp_cache_bwd_hits"] == 1
    assert stats_after_uncached["cp_cache_misses"] == 1
    assert stats_after_uncached["bwd_hits"] == 2

    assert torch.equal(bwd_win_c, bwd_win_u) and torch.equal(weak_bwd_c, weak_bwd_u)
    assert torch.isfinite(dh_cached).all() and torch.isfinite(dh_uncached).all()

    assert_parity(dh_cached, dh_uncached, atol=5e-3, rtol=5e-3, min_cos=0.9998, name="bwd_cached_vs_uncached")
    assert_parity(dh_cached, dh_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name="bwd_cached_vs_fp32_ref")

    # 4. Fail-closed partial cache contract in C++ extension
    ext = load_gdn2_intracard_cp_ext()
    with pytest.raises(RuntimeError):
        ext.prepare_bwd(
            q, k, w, do, dv_arg, a_arg, gk_last, dht, scale, P, -14.4269504, True, False,
            cached_m_fwd=cache.m_fwd, cached_bwd_win=None, cached_weak_bwd=None,
        )


@pytest.mark.gpu
@pytest.mark.parametrize("K,V,P", [
    (64, 128, 4),   # Exact multiple of 32 & 16
    (32, 96, 4),    # K=32, V=96
    (64, 24, 4),    # Non-multiple of 16 & 32 (V % 8 == 0 tail masking!)
])
@pytest.mark.parametrize("is_bwd,transpose_m", [
    (False, False),
    (True, False),
    (True, True),
])
def test_intracard_cp_merge_tile_v16_vs_tile_v32_parity_gpu(
    K: int, V: int, P: int, is_bwd: bool, transpose_m: bool
) -> None:
    """Gate 1(d): TILE_V=16 vs TILE_V=32 (and auto) merge parity for fwd and bwd(transpose_m=True)."""
    device = _require_torch_cuda()
    assert torch is not None
    from tests.helpers import assert_parity, compute_parity_metrics
    from speed.gdn2.cuda_intracard_cp import load_gdn2_intracard_cp_ext

    ext = load_gdn2_intracard_cp_ext()
    _poison_cuda_allocator(device)

    torch.manual_seed(8400 + K + V * 3 + int(is_bwd) * 17 + int(transpose_m) * 29)
    B, HV = 1, 6
    s_tilde = torch.randn(B, P, HV, K, V, device=device, dtype=torch.float32) * 0.2
    # Keep spectral radius < 1 so multi-partition M-chain stays well-conditioned
    m_mat = torch.randn(B, P, HV, K, K, device=device, dtype=torch.float32) * (0.35 / math.sqrt(K))
    edge = torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.2
    state_in = torch.randn(B, P, HV, K, V, device=device, dtype=torch.float32) * 0.1

    # Mix all-weak, all-strong, and alternating strong/weak boundaries across HV heads
    win_len = torch.zeros((B * HV, P), device=device, dtype=torch.int16)
    head_has_weak = torch.ones((B * HV,), device=device, dtype=torch.uint8)
    # Head 0: all weak; Head 1: all strong; Head 2: mixed (strong -> weak -> strong)
    if is_bwd:
        win_len[1, : P - 1] = 3
        head_has_weak[1] = 0
        win_len[2, 1] = 3
    else:
        win_len[1, 1:] = 3
        head_has_weak[1] = 0
        win_len[2, 2] = 3

    _poison_cuda_allocator(device)
    out_v16 = ext.merge_only(s_tilde, m_mat, edge, win_len, head_has_weak, is_bwd, transpose_m, 16, state_in)
    _poison_cuda_allocator(device)
    out_v32 = ext.merge_only(s_tilde, m_mat, edge, win_len, head_has_weak, is_bwd, transpose_m, 32, state_in)
    _poison_cuda_allocator(device)
    out_auto = ext.merge_only(s_tilde, m_mat, edge, win_len, head_has_weak, is_bwd, transpose_m, 0, state_in)

    # Independent PyTorch FP32 golden reference for exact merge scan
    ref = state_in.clone()
    edge_p = P - 1 if is_bwd else 0
    ref[:, edge_p] = edge
    for bh in range(B * HV):
        b_idx, hv_idx = bh // HV, bh % HV
        if int(head_has_weak[bh].item()) == 0:
            continue
        cur = edge[b_idx, hv_idx].clone()
        for step in range(1, P):
            p = (P - 1 - step) if is_bwd else step
            src_p = (p + 1) if is_bwd else (p - 1)
            if int(win_len[bh, p].item()) > 0:
                cur = ref[b_idx, p, hv_idx].clone()
                continue
            mat = m_mat[b_idx, src_p, hv_idx]
            if transpose_m:
                mat = mat.transpose(-1, -2)
            cur = s_tilde[b_idx, src_p, hv_idx] + mat @ cur
            ref[b_idx, p, hv_idx] = cur

    m_16_32 = compute_parity_metrics(out_v16, out_v32)
    m_16_ref = compute_parity_metrics(out_v16, ref)
    m_32_ref = compute_parity_metrics(out_v32, ref)
    print(
        f"[Gate 1d merge] K={K} V={V} P={P} is_bwd={is_bwd} trans_m={transpose_m} "
        f"v16_vs_v32(max_abs={m_16_32['max_abs']:.4e}, cos={m_16_32['cos_sim']:.6f}) "
        f"v16_vs_fp32(max_abs={m_16_ref['max_abs']:.4e}, cos={m_16_ref['cos_sim']:.6f}) "
        f"v32_vs_fp32(max_abs={m_32_ref['max_abs']:.4e}, cos={m_32_ref['cos_sim']:.6f})",
        flush=True,
    )

    assert torch.isfinite(out_v16).all() and torch.isfinite(out_v32).all() and torch.isfinite(out_auto).all()
    assert_parity(out_v16, out_v32, atol=1e-4, rtol=1e-4, min_cos=0.99999, name=f"merge_v16_vs_v32.K{K}.V{V}")
    assert_parity(out_auto, out_v32, atol=1e-4, rtol=1e-4, min_cos=0.99999, name=f"merge_auto_vs_v32.K{K}.V{V}")
    assert_parity(out_v16, ref, atol=5e-4, rtol=5e-4, min_cos=0.99999, name=f"merge_v16_vs_fp32.K{K}.V{V}")
    assert_parity(out_v32, ref, atol=5e-4, rtol=5e-4, min_cos=0.99999, name=f"merge_v32_vs_fp32.K{K}.V{V}")


@pytest.mark.gpu
@pytest.mark.parametrize("use_init_state,out_final_state", [(False, False), (True, True)])
@pytest.mark.parametrize("recomp_full_gk", [False, True])
def test_intracard_cp_fwd_h_recompute_cp_cache_hit_gpu(
    use_init_state: bool, out_final_state: bool, recomp_full_gk: bool
) -> None:
    """Gate 1(e): chunk_gated_delta_rule_fwd_h recompute + bwd_dhu with CPCache hit counters,
    including the real core-recompute gk_is_last_only (True -> False) transition.
    """
    device = _require_torch_cuda()
    assert torch is not None
    from tests.helpers import assert_parity, compute_parity_metrics, require_triton
    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_bwd_dhu,
        chunk_gated_delta_rule_fwd_h,
        get_delta_h_wave17_stats,
    )
    from speed.gdn2.cuda_intracard_cp import GDN2IntraCPCache, get_intracard_cp_stats

    require_triton()
    _poison_cuda_allocator(device)

    B, T, H, HV, K, V, BT, P = 1, 512, 4, 8, 64, 128, 64, 4
    scale = K ** -0.5
    q, k, w, u, do, _, A, gk_last = _make_contractive_gdn2_inputs(
        device, B=B, T=T, H=H, HV=HV, K=K, V=V, BT=BT, seed=9100 + int(use_init_state) * 7 + int(recomp_full_gk) * 19
    )
    # Materialize full [B, T, HV, K] gk whose chunk-end rows match gk_last identically
    t_idx = torch.arange(T, device=device)
    c_idx = t_idx // BT
    pos_frac = ((t_idx % BT) + 1).float() / float(BT)
    gk_full = (gk_last[:, c_idx, :, :] * pos_frac.view(1, T, 1, 1)).contiguous()
    for c in range((T + BT - 1) // BT):
        last_t = min((c + 1) * BT, T) - 1
        gk_full[:, last_t, :, :] = gk_last[:, c, :, :]

    gk_recomp_arg = gk_full if recomp_full_gk else gk_last
    gk_recomp_is_last_only = not recomp_full_gk

    h0 = (torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.2) if use_init_state else None
    dht = (torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.2) if out_final_state else None

    # Serial baseline (GDN2_INTRACARD_CP=0)
    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        h_ref, vn_ref, ht_ref = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, gk=gk_last, initial_state=h0,
            output_final_state=out_final_state, chunk_size=BT, gk_is_last_only=True,
        )
        dh_ref, dh0_ref, dv2_ref = chunk_gated_delta_rule_bwd_dhu(
            q=q, k=k, w=w, do=do, dv=None, A=A, gk=gk_last,
            h0=h0, dht=dht, scale=scale, chunk_size=BT, gk_is_last_only=True,
        )

    cp_env = {
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_PARTITIONS": str(P),
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-14.426950",
        "GDN2_INTRACARD_CP_CACHE": "1",
    }

    with _temp_env(cp_env):
        # 1. Forward creates CPCache into cp_cache_slot (gk_is_last_only=True)
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        _poison_cuda_allocator(device)
        cache_slot: list = []
        h_fwd, vn_fwd, ht_fwd = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, gk=gk_last, initial_state=h0,
            output_final_state=out_final_state, chunk_size=BT, gk_is_last_only=True,
            cp_cache_slot=cache_slot,
        )
        st_fwd = get_intracard_cp_stats()
        dh_st_fwd = get_delta_h_wave17_stats()
        cache = cache_slot[0] if cache_slot else None

        # 2. Recompute fwd_h MUST hit CPCache directly (even across gk_is_last_only True -> False!)
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        _poison_cuda_allocator(device)
        h_recomp, vn_recomp, ht_recomp = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, gk=gk_recomp_arg, initial_state=h0,
            output_final_state=out_final_state, chunk_size=BT, gk_is_last_only=gk_recomp_is_last_only,
            cp_cache=cache,
        )
        st_recomp = get_intracard_cp_stats()
        dh_st_recomp = get_delta_h_wave17_stats()

        # 3. Backward bwd_dhu MUST reuse cached M_fwd^T and bwd_win/weak_bwd!
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        _poison_cuda_allocator(device)
        dh_cp, dh0_cp, dv2_cp = chunk_gated_delta_rule_bwd_dhu(
            q=q, k=k, w=w, do=do, dv=None, A=A, gk=gk_recomp_arg,
            h0=h0, dht=dht, scale=scale, chunk_size=BT, gk_is_last_only=gk_recomp_is_last_only,
            cp_cache=cache,
        )
        st_bwd = get_intracard_cp_stats()
        dh_st_bwd = get_delta_h_wave17_stats()

    m_h = compute_parity_metrics(h_recomp, h_ref)
    m_vn = compute_parity_metrics(vn_recomp, vn_ref)
    m_dh = compute_parity_metrics(dh_cp, dh_ref)
    m_dv2 = compute_parity_metrics(dv2_cp, dv2_ref)
    print(
        f"[Gate 1e recompute+bwd CPCache] h0={use_init_state} ht={out_final_state} full_gk={recomp_full_gk} "
        f"fwd={st_fwd} recomp={st_recomp} bwd={st_bwd} "
        f"wave17_fwd_cp={dh_st_fwd['intracard_cp_fwd_hits']} wave17_recomp_cp={dh_st_recomp['intracard_cp_fwd_hits']} "
        f"wave17_bwd_cp={dh_st_bwd['intracard_cp_bwd_hits']} "
        f"h(max_abs={m_h['max_abs']:.4e}, cos={m_h['cos_sim']:.6f}) "
        f"vn(max_abs={m_vn['max_abs']:.4e}, cos={m_vn['cos_sim']:.6f}) "
        f"dh(max_abs={m_dh['max_abs']:.4e}, cos={m_dh['cos_sim']:.6f}) "
        f"dv2(max_abs={m_dv2['max_abs']:.4e}, cos={m_dv2['cos_sim']:.6f})",
        flush=True,
    )

    assert len(cache_slot) == 1 and isinstance(cache, GDN2IntraCPCache)
    assert st_fwd["fwd_hits"] == 1 and st_fwd["fallback_hits"] == 0
    assert dh_st_fwd["intracard_cp_fwd_hits"] == 1 and dh_st_fwd["intracard_cp_fallbacks"] == 0
    assert st_recomp["cp_cache_fwd_recompute_hits"] == 1
    assert st_recomp["fwd_hits"] == 0, "Recompute must skip prepare_fwd_boundary_states on CPCache hit"
    assert st_recomp["cp_cache_misses"] == 0 and st_recomp["fallback_hits"] == 0
    assert dh_st_recomp["intracard_cp_fwd_hits"] == 1 and dh_st_recomp["intracard_cp_fallbacks"] == 0
    assert st_bwd["cp_cache_bwd_hits"] == 1
    assert st_bwd["cp_cache_misses"] == 0 and st_bwd["bwd_hits"] == 1 and st_bwd["fallback_hits"] == 0
    assert dh_st_bwd["intracard_cp_bwd_hits"] == 1 and dh_st_bwd["intracard_cp_fallbacks"] == 0

    assert torch.equal(h_recomp, h_fwd)
    assert torch.equal(vn_recomp, vn_fwd)
    if out_final_state:
        assert torch.equal(ht_recomp, ht_fwd)
    assert_parity(h_recomp, h_ref, atol=2e-2, rtol=2e-2, min_cos=0.9995, name="recomp.h")
    assert_parity(vn_recomp, vn_ref, atol=2e-2, rtol=2e-2, min_cos=0.9995, name="recomp.v_new")
    if out_final_state:
        assert_parity(ht_recomp, ht_ref, atol=2e-2, rtol=2e-2, min_cos=0.9995, name="recomp.ht")
    assert_parity(dh_cp, dh_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name="bwd_cached.dh")
    assert_parity(dv2_cp, dv2_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name="bwd_cached.dv2")
    if use_init_state:
        assert_parity(dh0_cp, dh0_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name="bwd_cached.dh0")


@pytest.mark.gpu
@pytest.mark.parametrize(
    "mode_name,save_h,save_new_value,store_y,store_o_rstd,use_lowrank_gate,use_cache_slot",
    [
        # orig_fwd BV=32 path without cache slot (outer ckpt orig_fwd)
        ("orig_fwd_nocache", False, False, True, False, False, False),
        # orig_fwd BV=32 path with cache slot -> MUST retain h_init in full CPCache
        ("orig_fwd_fullcache", False, False, True, False, False, True),
        # replay_skip_y BV=16 path -> MUST drop h_init from slim CPCache (bwd-only)
        ("replay_skip_y_slimcache", True, True, False, True, False, True),
        # direct path with explicit out_gate
        ("direct_explicit_gate", True, True, True, True, False, True),
        # direct path with low-rank out_gate_weight + bias (production GDN-2 Option C!)
        ("direct_lowrank_gate", False, False, True, True, True, True),
    ],
)
@pytest.mark.parametrize("seq_len", [512, 500])
def test_intracard_cp_fwd_h_o_pre_norm_parity_gpu(
    mode_name: str,
    save_h: bool,
    save_new_value: bool,
    store_y: bool,
    store_o_rstd: bool,
    use_lowrank_gate: bool,
    use_cache_slot: bool,
    seq_len: int,
) -> None:
    """Gate 1(f): Production chunk_gated_delta_rule_fwd_h_o_pre_norm parity under CP=1 vs CP=0.

    Covers BV=32 (orig_fwd) vs BV=16 (replay_skip_y), slim vs full CPCache retention,
    low-rank out_gate_weight vs explicit out_gate, non-multiple T=500, and counter checks.
    """
    device = _require_torch_cuda()
    assert torch is not None
    from tests.helpers import assert_parity, compute_parity_metrics, require_triton
    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h_o_pre_norm,
        get_delta_h_wave17_stats,
    )
    from speed.gdn2.cuda_intracard_cp import GDN2IntraCPCache, get_intracard_cp_stats

    require_triton()
    _poison_cuda_allocator(device)

    B, H, HV, K, V, BT, P = 1, 4, 8, 64, 128, 64, 4
    NT = (seq_len + BT - 1) // BT
    scale = K ** -0.5

    q, k, w, u, _, _, A, gk_last = _make_contractive_gdn2_inputs(
        device, B=B, T=seq_len, H=H, HV=HV, K=K, V=V, BT=BT,
        seed=9500 + seq_len + int(save_h) * 3 + int(use_lowrank_gate) * 17 + int(store_y) * 5,
    )
    h0 = torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.15
    norm_w = (torch.randn(V, device=device, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()

    if use_lowrank_gate:
        R_g = 64
        out_gate = (torch.randn(B, seq_len, R_g, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
        out_gate_weight = (torch.randn(HV * V, R_g, device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        out_gate_bias = (torch.randn(HV * V, device=device, dtype=torch.bfloat16) * 0.1).contiguous()
    else:
        out_gate = (torch.randn(B, seq_len, HV, V, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        out_gate_weight = None
        out_gate_bias = None

    common_kw = dict(
        q=q,
        k=k,
        w=w,
        u=u,
        gk=gk_last,
        A=A,
        out_gate=out_gate,
        out_gate_weight=out_gate_weight,
        out_gate_bias=out_gate_bias,
        out_norm_weight=norm_w,
        out_norm_eps=1e-5,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        chunk_size=BT,
        save_h=save_h,
        save_new_value=save_new_value,
        store_o_rstd=store_o_rstd,
        store_y=store_y,
        gk_is_last_only=True,
    )

    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        h_ref, vn_ref, ht_ref, o_ref, y_ref, rstd_ref = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            **common_kw, cp_cache_slot=None
        )

    get_delta_h_wave17_stats(reset=True)
    get_intracard_cp_stats(reset=True)
    _poison_cuda_allocator(device)
    cp_slot: list | None = [] if use_cache_slot else None
    with _temp_env({
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_PARTITIONS": str(P),
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-14.426950",
        "GDN2_INTRACARD_CP_CACHE": "1",
    }):
        h_cp, vn_cp, ht_cp, o_cp, y_cp, rstd_cp = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            **common_kw, cp_cache_slot=cp_slot
        )

    dh_stats = get_delta_h_wave17_stats()
    cp_stats = get_intracard_cp_stats()

    diag_parts = [
        f"ht={compute_parity_metrics(ht_cp, ht_ref)['cos_sim']:.6f}"
    ]
    if y_cp is not None and y_ref is not None:
        my = compute_parity_metrics(y_cp, y_ref)
        diag_parts.append(f"y(max={my['max_abs']:.4e},cos={my['cos_sim']:.6f})")
    if o_cp is not None and o_ref is not None:
        mo = compute_parity_metrics(o_cp, o_ref)
        diag_parts.append(f"o_pre(max={mo['max_abs']:.4e},cos={mo['cos_sim']:.6f})")
    if rstd_cp is not None and rstd_ref is not None:
        mr = compute_parity_metrics(rstd_cp, rstd_ref)
        diag_parts.append(f"rstd(max={mr['max_abs']:.4e},cos={mr['cos_sim']:.6f})")
    if h_cp is not None and h_ref is not None:
        mh = compute_parity_metrics(h_cp, h_ref)
        diag_parts.append(f"h(max={mh['max_abs']:.4e},cos={mh['cos_sim']:.6f})")
    if vn_cp is not None and vn_ref is not None:
        mv = compute_parity_metrics(vn_cp, vn_ref)
        diag_parts.append(f"vn(max={mv['max_abs']:.4e},cos={mv['cos_sim']:.6f})")

    cache_obj = cp_slot[0] if (cp_slot is not None and len(cp_slot) > 0) else None
    print(
        f"[Gate 1f fwd_h_o_pre_norm] mode={mode_name} T={seq_len} "
        f"dh_stats={dh_stats} cp_stats={cp_stats} "
        f"cache_has_h_init={None if cache_obj is None else (cache_obj.h_init is not None)} "
        + " ".join(diag_parts),
        flush=True,
    )

    assert cp_stats["fwd_hits"] == 1 and cp_stats["fallback_hits"] == 0
    assert dh_stats["intracard_cp_fwd_hits"] == 1 and dh_stats["intracard_cp_fallbacks"] == 0
    if (not save_h) and (not save_new_value) and store_y and (not store_o_rstd):
        assert dh_stats["fwd_h_o_pre_orig_hits"] == 1
    elif save_h and store_o_rstd and (not store_y):
        assert dh_stats["fwd_h_o_pre_replay_skip_y_hits"] == 1
    else:
        assert dh_stats["fwd_h_o_pre_direct_hits"] == 1

    # Slim vs Full CPCache contract verification (both explicit indexed CUDA & unindexed torch.device("cuda"))
    if use_cache_slot:
        assert isinstance(cache_obj, GDN2IntraCPCache)
        assert cache_obj.m_fwd is not None and cache_obj.bwd_win is not None and cache_obj.weak_bwd is not None
        indexed_device = k.device
        unindexed_device = torch.device("cuda")
        assert indexed_device.index is not None and unindexed_device.index is None
        for dev_chk in (indexed_device, unindexed_device):
            assert cache_obj.is_valid_for_bwd(
                B=B, T=seq_len, NT=NT, HV=HV, K=K, device=dev_chk, gk_is_last_only=True, tau_log2=-14.426950
            ), f"is_valid_for_bwd failed for device={dev_chk!r} (cache={cache_obj.m_fwd.device!r})"
        assert not cache_obj.is_valid_for_bwd(
            B=B, T=seq_len, NT=NT, HV=HV, K=K, device=torch.device("cpu"), gk_is_last_only=True, tau_log2=-14.426950
        )
        if save_h:
            # Slim cache MUST drop h_init/fwd_win/weak_fwd to save 2/3 VRAM on save_h=True layers
            assert cache_obj.h_init is None
            assert cache_obj.fwd_win is None
            assert cache_obj.weak_fwd is None
            for dev_chk in (indexed_device, unindexed_device):
                assert not cache_obj.is_valid_for_fwd_recompute(
                    B=B, T=seq_len, NT=NT, HV=HV, K=K, V=V, device=dev_chk,
                    gk_is_last_only=True, tau_log2=-14.426950, initial_state=h0,
                )
        else:
            # Full cache MUST keep h_init/fwd_win/weak_fwd for backward recompute reuse
            assert cache_obj.h_init is not None
            assert cache_obj.fwd_win is not None
            assert cache_obj.weak_fwd is not None
            for dev_chk in (indexed_device, unindexed_device):
                assert cache_obj.is_valid_for_fwd_recompute(
                    B=B, T=seq_len, NT=NT, HV=HV, K=K, V=V, device=dev_chk,
                    gk_is_last_only=True, tau_log2=-14.426950, initial_state=h0,
                ), f"is_valid_for_fwd_recompute failed for device={dev_chk!r}"
            assert not cache_obj.is_valid_for_fwd_recompute(
                B=B, T=seq_len, NT=NT, HV=HV, K=K, V=V, device=torch.device("cpu"),
                gk_is_last_only=True, tau_log2=-14.426950, initial_state=h0,
            )

    # Return-contract & numerical parity checks
    assert ht_cp is not None and ht_ref is not None
    assert_parity(ht_cp, ht_ref, atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, name=f"{mode_name}.T{seq_len}.ht")
    if save_h:
        assert h_cp is not None and h_ref is not None
        assert_parity(h_cp, h_ref, atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, name=f"{mode_name}.T{seq_len}.h")
    else:
        assert h_cp is None
    if save_new_value:
        assert vn_cp is not None and vn_ref is not None
        assert_parity(vn_cp, vn_ref, atol=2.5e-2, rtol=2.5e-2, min_cos=0.9995, name=f"{mode_name}.T{seq_len}.v_new")
    else:
        assert vn_cp is None
    if store_y:
        assert y_cp is not None and y_ref is not None
        assert_parity(y_cp, y_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{mode_name}.T{seq_len}.y_norm")
    else:
        assert y_cp is None
    if store_o_rstd:
        assert o_cp is not None and o_ref is not None
        assert rstd_cp is not None and rstd_ref is not None
        assert_parity(o_cp, o_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{mode_name}.T{seq_len}.o_pre")
        assert_parity(rstd_cp, rstd_ref, atol=2e-2, rtol=2e-2, min_cos=0.9995, name=f"{mode_name}.T{seq_len}.rstd")
    else:
        assert o_cp is None and rstd_cp is None


@pytest.mark.gpu
@pytest.mark.parametrize("seq_len,P,tau_str", [
    (512, 4, "-inf"),           # Exact affine merge (zero truncation)
    (512, 4, "-14.426950"),     # Mixed strong/weak decay truncation
    (1000, 4, "-14.426950"),    # Non-multiple of BT=64 (tail masking)
    (2048, 8, "-14.426950"),    # 8-partition deep chain
])
@pytest.mark.parametrize("use_init_state,out_final_state", [(False, False), (True, True)])
def test_intracard_cp_fwd_bwd_kernel_parity_gpu(
    seq_len: int,
    P: int,
    tau_str: str,
    use_init_state: bool,
    out_final_state: bool,
) -> None:
    device = _require_torch_cuda()
    assert torch is not None
    from tests.helpers import assert_parity, compute_parity_metrics, require_triton
    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_bwd_dhu,
        chunk_gated_delta_rule_fwd_h,
        get_delta_h_wave17_stats,
    )
    from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats

    require_triton()
    _poison_cuda_allocator(device)

    B, H, HV, K, V, BT = 1, 6, 6, 64, 128, 64
    scale = K ** -0.5

    q, k, w, u, do, _, A, gk_last = _make_contractive_gdn2_inputs(
        device, B=B, T=seq_len, H=H, HV=HV, K=K, V=V, BT=BT,
        seed=4200 + seq_len + P * 17 + int(use_init_state) * 3,
    )
    h0 = (torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.2) if use_init_state else None
    dht = (torch.randn(B, HV, K, V, device=device, dtype=torch.float32) * 0.2) if out_final_state else None

    # Serial reference (GDN2_INTRACARD_CP=0)
    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        h_ref, vn_ref, ht_ref = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, gk=gk_last, initial_state=h0,
            output_final_state=out_final_state, chunk_size=BT, gk_is_last_only=True,
        )
        dh_ref, dh0_ref, dv2_ref = chunk_gated_delta_rule_bwd_dhu(
            q=q, k=k, w=w, do=do, dv=None, A=A, gk=gk_last,
            h0=h0, dht=dht, scale=scale, chunk_size=BT, gk_is_last_only=True,
        )

    # CUDA Intra-Card CP (GDN2_INTRACARD_CP=1, REQUIRE=1)
    get_delta_h_wave17_stats(reset=True)
    get_intracard_cp_stats(reset=True)
    _poison_cuda_allocator(device)
    cache_slot: list = []
    with _temp_env({
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_PARTITIONS": str(P),
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": tau_str,
        "GDN2_INTRACARD_CP_CACHE": "1",
    }):
        h_cp, vn_cp, ht_cp = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, gk=gk_last, initial_state=h0,
            output_final_state=out_final_state, chunk_size=BT, gk_is_last_only=True,
            cp_cache_slot=cache_slot,
        )
        dh_cp, dh0_cp, dv2_cp = chunk_gated_delta_rule_bwd_dhu(
            q=q, k=k, w=w, do=do, dv=None, A=A, gk=gk_last,
            h0=h0, dht=dht, scale=scale, chunk_size=BT, gk_is_last_only=True,
            cp_cache=(cache_slot[0] if cache_slot else None),
        )

    cp_stats = get_intracard_cp_stats()
    dh_stats = get_delta_h_wave17_stats()
    m_h = compute_parity_metrics(h_cp, h_ref)
    m_vn = compute_parity_metrics(vn_cp, vn_ref)
    m_dh = compute_parity_metrics(dh_cp, dh_ref)
    m_dv2 = compute_parity_metrics(dv2_cp, dv2_ref)
    print(
        f"[Gate 1g fwd+bwd CP] T={seq_len} P={P} tau={tau_str} h0={use_init_state} ht={out_final_state} "
        f"cp_stats={cp_stats} dh_stats={dh_stats} "
        f"h(max={m_h['max_abs']:.4e},cos={m_h['cos_sim']:.6f}) "
        f"vn(max={m_vn['max_abs']:.4e},cos={m_vn['cos_sim']:.6f}) "
        f"dh(max={m_dh['max_abs']:.4e},cos={m_dh['cos_sim']:.6f}) "
        f"dv2(max={m_dv2['max_abs']:.4e},cos={m_dv2['cos_sim']:.6f})",
        flush=True,
    )

    assert cp_stats["fwd_hits"] == 1 and cp_stats["bwd_hits"] == 1
    assert cp_stats["cp_cache_bwd_hits"] == 1 and cp_stats["cp_cache_misses"] == 0
    assert cp_stats["fallback_hits"] == 0
    assert dh_stats["intracard_cp_fwd_hits"] == 1 and dh_stats["intracard_cp_bwd_hits"] == 1
    assert dh_stats["intracard_cp_fallbacks"] == 0

    assert torch.isfinite(h_cp).all() and torch.isfinite(dh_cp).all() and torch.isfinite(dv2_cp).all()
    assert_parity(h_cp, h_ref, atol=2e-2, rtol=2e-2, min_cos=0.9995, name=f"cp.T{seq_len}.P{P}.h")
    assert_parity(vn_cp, vn_ref, atol=2e-2, rtol=2e-2, min_cos=0.9995, name=f"cp.T{seq_len}.P{P}.v_new")
    if out_final_state:
        assert_parity(ht_cp, ht_ref, atol=2e-2, rtol=2e-2, min_cos=0.9995, name=f"cp.T{seq_len}.P{P}.ht")
    assert_parity(dh_cp, dh_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"cp.T{seq_len}.P{P}.dh")
    assert_parity(dv2_cp, dv2_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"cp.T{seq_len}.P{P}.dv2")
    if use_init_state:
        assert_parity(dh0_cp, dh0_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"cp.T{seq_len}.P{P}.dh0")

    # Anti-cheating live kernel mutation check: zeroing weak-boundary h_init in CPCache MUST
    # break recompute parity (proving Stage 3 actually consumes CPCache boundary state!).
    if seq_len == 512 and tau_str == "-inf" and not use_init_state and cache_slot:
        corrupted_cache = cache_slot[0]
        corrupted_cache.h_init[:, 1:].zero_()
        with _temp_env({
            "GDN2_INTRACARD_CP": "1",
            "GDN2_REQUIRE_INTRACARD_CP": "1",
            "GDN2_INTRACARD_CP_PARTITIONS": str(P),
            "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": tau_str,
            "GDN2_INTRACARD_CP_CACHE": "1",
        }):
            h_bad, _, _ = chunk_gated_delta_rule_fwd_h(
                k=k, w=w, u=u, gk=gk_last, initial_state=h0,
                output_final_state=False, chunk_size=BT, gk_is_last_only=True,
                cp_cache=corrupted_cache,
            )
        m_bad = compute_parity_metrics(h_bad, h_ref)
        print(
            f"[Gate 1g live mutation check] zeroed CPCache h_init[1:] -> "
            f"max_abs={m_bad['max_abs']:.4e}, cos={m_bad['cos_sim']:.6f}",
            flush=True,
        )
        with pytest.raises(AssertionError):
            assert_parity(h_bad, h_ref, atol=2e-2, rtol=2e-2, min_cos=0.9995, name="mutation_zero_h_init")


# =============================================================================
# Gate 3: Operator-Level True-Skip Timing Ratio + Full fwd_h_o_pre / bwd_dhu Telemetry
# =============================================================================
@pytest.mark.gpu
def test_intracard_cp_true_skip_and_l40s_speedup_gpu() -> None:
    device = _require_torch_cuda()
    assert torch is not None
    from tests.helpers import assert_parity, compute_parity_metrics, require_triton
    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_bwd_dhu,
        chunk_gated_delta_rule_fwd_h_o_pre_norm,
        get_delta_h_wave17_stats,
    )
    from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats, load_gdn2_intracard_cp_ext

    require_triton()
    ext = load_gdn2_intracard_cp_ext()

    # 1. Stage 1+2 true-skip check: pure-strong vs pure-weak heads at production 16K
    B, T_skip, H, HV, K, V, BT, P = 1, 16384, 20, 20, 64, 128, 64, 4
    NT_skip = T_skip // BT
    k_s = torch.randn(B, T_skip, H, K, device=device, dtype=torch.bfloat16) * 0.2
    w_s = torch.randn(B, T_skip, HV, K, device=device, dtype=torch.bfloat16) * 0.1
    u_s = torch.randn(B, T_skip, HV, V, device=device, dtype=torch.bfloat16) * 0.2

    gk_strong = torch.full((B, NT_skip, HV, K), -4.0, device=device, dtype=torch.float32)
    gk_weak = torch.full((B, NT_skip, HV, K), -0.05, device=device, dtype=torch.float32)

    def _bench_fn(fn, warmup: int = 5, iters: int = 20) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    t_strong_ms = _bench_fn(lambda: ext.prepare_fwd(k_s, w_s, u_s, gk_strong, None, P, -14.4269504, True, True, True))
    t_weak_ms = _bench_fn(lambda: ext.prepare_fwd(k_s, w_s, u_s, gk_weak, None, P, -14.4269504, True, True, True))
    del k_s, w_s, u_s, gk_strong, gk_weak

    # 2. Full fwd_h_o_pre_norm + bwd_dhu (with CPCache) CP vs serial parity & timing telemetry
    T_e2e = 8192
    scale = K ** -0.5
    q, k, w, u, do, _, A, gk_last = _make_contractive_gdn2_inputs(
        device, B=B, T=T_e2e, H=H, HV=HV, K=K, V=V, BT=BT, seed=9900
    )
    out_gate = (torch.randn(B, T_e2e, HV, V, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    norm_w = (torch.randn(V, device=device, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()

    def _run_serial():
        _, _, _, _, y_s, _ = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            q=q, k=k, w=w, u=u, gk=gk_last, A=A,
            out_gate=out_gate, out_norm_weight=norm_w, scale=scale,
            chunk_size=BT, save_h=False, save_new_value=False,
            store_o_rstd=False, store_y=True, gk_is_last_only=True,
            cp_cache_slot=None,
        )
        dh_s, _, dv2_s = chunk_gated_delta_rule_bwd_dhu(
            q=q, k=k, w=w, do=do, dv=None, A=A, gk=gk_last,
            scale=scale, chunk_size=BT, gk_is_last_only=True, cp_cache=None,
        )
        return y_s, dh_s, dv2_s

    def _run_cp():
        slot: list = []
        _, _, _, _, y_c, _ = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            q=q, k=k, w=w, u=u, gk=gk_last, A=A,
            out_gate=out_gate, out_norm_weight=norm_w, scale=scale,
            chunk_size=BT, save_h=False, save_new_value=False,
            store_o_rstd=False, store_y=True, gk_is_last_only=True,
            cp_cache_slot=slot,
        )
        dh_c, _, dv2_c = chunk_gated_delta_rule_bwd_dhu(
            q=q, k=k, w=w, do=do, dv=None, A=A, gk=gk_last,
            scale=scale, chunk_size=BT, gk_is_last_only=True,
            cp_cache=(slot[0] if slot else None),
        )
        return y_c, dh_c, dv2_c

    with _temp_env({"GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "0"}):
        y_ser, dh_ser, dv2_ser = _run_serial()
        t_ser_ms = _bench_fn(_run_serial, warmup=3, iters=10)

    cp_env = {
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_PARTITIONS": str(P),
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-14.426950",
        "GDN2_INTRACARD_CP_CACHE": "1",
    }
    with _temp_env(cp_env):
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        y_cp, dh_cp, dv2_cp = _run_cp()
        st_cp = get_intracard_cp_stats()
        st_w17 = get_delta_h_wave17_stats()
        t_cp_ms = _bench_fn(_run_cp, warmup=3, iters=10)

    m_y = compute_parity_metrics(y_cp, y_ser)
    m_dh = compute_parity_metrics(dh_cp, dh_ser)
    m_dv2 = compute_parity_metrics(dv2_cp, dv2_ser)
    speedup = t_ser_ms / max(t_cp_ms, 1e-6)

    print(
        f"[Gate 3 True-Skip] prepare_fwd(fused+cache, T=16384) strong={t_strong_ms:.3f} ms vs weak={t_weak_ms:.3f} ms "
        f"(ratio={t_strong_ms / max(t_weak_ms, 1e-6):.2f}x)",
        flush=True,
    )
    print(
        f"[Gate 3 Full fwd_h_o_pre + bwd_dhu (T={T_e2e}, P={P})] "
        f"serial={t_ser_ms:.3f} ms vs cp={t_cp_ms:.3f} ms (speedup={speedup:.2f}x) "
        f"cp_stats={st_cp} w17_stats={st_w17} "
        f"y(max={m_y['max_abs']:.4e},cos={m_y['cos_sim']:.6f}) "
        f"dh(max={m_dh['max_abs']:.4e},cos={m_dh['cos_sim']:.6f}) "
        f"dv2(max={m_dv2['max_abs']:.4e},cos={m_dv2['cos_sim']:.6f})",
        flush=True,
    )

    assert t_strong_ms < 0.45 * t_weak_ms, (
        f"Expected true-skip speedup on strong-decay heads, got strong={t_strong_ms:.3f} ms vs weak={t_weak_ms:.3f} ms"
    )
    assert st_cp["fwd_hits"] == 1 and st_cp["bwd_hits"] == 1
    assert st_cp["cp_cache_bwd_hits"] == 1 and st_cp["cp_cache_misses"] == 0 and st_cp["fallback_hits"] == 0
    assert st_w17["intracard_cp_fwd_hits"] == 1 and st_w17["intracard_cp_bwd_hits"] == 1
    assert st_w17["intracard_cp_fallbacks"] == 0
    assert_parity(y_cp, y_ser, atol=3e-2, rtol=3e-2, min_cos=0.999, name="gate3.fwd_h_o_pre.y")
    assert_parity(dh_cp, dh_ser, atol=3e-2, rtol=3e-2, min_cos=0.999, name="gate3.bwd_dhu.dh")
    assert_parity(dv2_cp, dv2_ser, atol=3e-2, rtol=3e-2, min_cos=0.999, name="gate3.bwd_dhu.dv2")


@pytest.mark.gpu
@pytest.mark.triton
def test_gdn2_outer_ckpt_cp_cache_replay_reuse_and_invalidation_gpu() -> None:
    """P1-2 L2 GPU lifecycle: outer-ckpt GDN2Attention (use_reentrant=False, T=1024, 70/30 mixed decay)
    reuses orig_fwd CPCache during replay (fwd_hits==1!), matches CP=0 serial parity, and cleanly
    re-prepares on tau_log2 invalidation or GDN2_INTRACARD_CP_REUSE_REPLAY=0.
    """
    device = _require_torch_cuda()
    assert torch is not None
    import torch.utils.checkpoint as torch_ckpt

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from fla.ops.kda.replay_cache import checkpoint_replay_contexts
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.cuda_intracard_cp import DEFAULT_DECAY_TOL_LOG2, get_intracard_cp_stats
    from speed.gdn2.native import gdn2_log_gate
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.config import GPTConfig
    from tests.helpers import assert_grad_parity, assert_parity, compute_parity_metrics, require_triton

    require_triton()
    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    B, T, H, K, V = 1, 1024, 10, 64, 128
    C = H * K  # 640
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
        ("gdn2_internal_recompute_mode", "core"),
        ("gdn2_disable_internal_recompute", "0"),
        ("gdn2_recompute_lowrank_gates", "0"),
        ("gdn2_checkpoint_exclude_o_proj", "0"),
        ("gdn2_outer_save_o_for_replay", "0"),
        ("activation_checkpoint_mode", "block"),
        ("kda_block_checkpoint", True),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(3901)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    # Realistic mixed decay distribution (Rule 5):
    #   70% strong/medium-decay heads (5 strong + 2 medium) -> Stage 0 truncates inside 8-chunk partition
    #   30% weak-decay heads (3 weak) -> full affine M_fwd / M_fwd^T boundary merge across P=2
    base.A_log.data = torch.zeros(H, device=device, dtype=torch.float32)
    dt_view = torch.empty((H, K), device=device, dtype=torch.float32)
    dt_view[:5].fill_(-3.8)   # 50% strong (~2 chunks to truncate)
    dt_view[5:7].fill_(-4.7)  # 20% medium-strong (~4 chunks to truncate)
    dt_view[7:].fill_(-8.0)   # 30% weak (~ -1.24 log2 over 8 chunks -> full affine merge)
    base.dt_bias.data = dt_view.reshape_as(base.dt_bias.data).contiguous()

    # Independently verify the fixture's 70/30 strong/weak decay split across 8-chunk partitions
    zero_raw = torch.zeros((1, 1, H, K), device=device, dtype=torch.float32)
    per_tok_log2 = gdn2_log_gate(zero_raw, base.A_log, base.dt_bias, lower_bound=-5.0) / math.log(2.0)
    part_decay_log2 = (per_tok_log2 * 64.0 * (T // 64 // 2)).mean(dim=-1).view(H)
    n_strong_heads = int((part_decay_log2 < DEFAULT_DECAY_TOL_LOG2).sum().item())
    n_weak_heads = H - n_strong_heads
    assert n_strong_heads == 7 and n_weak_heads == 3, (
        f"Expected 7 strong / 3 weak heads, got {n_strong_heads}/{n_weak_heads} (part_decay={part_decay_log2.tolist()})"
    )

    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)
    dy0 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)

    def _run_outer_ckpt(
        *,
        cp_on: bool,
        reuse_replay: bool = True,
        mutate_tau_before_bwd: str | None = None,
    ):
        _poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        env = {
            "GDN2_FUSED_BW_IN_KERNEL": "1",
            "GDN2_BWD_FACTORED_WY": "1",
            "GDN2_FUSED_BWD_INTRA_GATE": "1",
            "GDN2_FUSED_FWD_O_NORM": "1",
            "GDN2_FWD_FUSE_H_O_PRE": "1",
            "GDN2_FWD_INTRA_PERSISTENT_G": "1",
            "GDN2_BWD_INTRA_PERSISTENT_G": "1",
            "GDN2_BWD_FUSE_DAV": "1",
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_INTRACARD_CP": "1" if cp_on else "0",
            "GDN2_REQUIRE_INTRACARD_CP": "1" if cp_on else "0",
            "GDN2_INTRACARD_CP_PARTITIONS": "2",
            "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-14.426950",
            "GDN2_INTRACARD_CP_CACHE": "1" if cp_on else "0",
            "GDN2_INTRACARD_CP_REUSE_REPLAY": "1" if reuse_replay else "0",
            "GDN2_INTRACARD_CP_FORCE": "0",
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
                yi = torch_ckpt.checkpoint(
                    mod,
                    xi,
                    use_reentrant=False,
                    preserve_rng_state=False,
                    context_fn=checkpoint_replay_contexts,
                )
                if mutate_tau_before_bwd is not None:
                    os.environ["GDN2_INTRACARD_CP_DECAY_TOL_LOG2"] = mutate_tau_before_bwd
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return (
                yi.detach().clone(),
                xi.grad.detach().clone(),
                grads,
                get_intracard_cp_stats(),
                get_delta_h_wave17_stats(),
            )

    # 1. Serial (CP=0) reference under outer checkpointing
    y_ser, dx_ser, grads_ser, _cp_ser, w17_ser = _run_outer_ckpt(cp_on=False)
    assert w17_ser["intracard_cp_fwd_hits"] == 0 and w17_ser["intracard_cp_bwd_hits"] == 0

    # 2. CP=1, P=2, REUSE_REPLAY=1 -> MUST skip Stage 0-2 CUDA prepare on replay (fwd_hits == 1!)
    y_reuse, dx_reuse, grads_reuse, cp_reuse, w17_reuse = _run_outer_ckpt(cp_on=True, reuse_replay=True)
    print(
        f"[P1-2 outer_ckpt reuse] cp_stats={cp_reuse} w17_stats={w17_reuse} "
        f"y={compute_parity_metrics(y_reuse, y_ser)} dx={compute_parity_metrics(dx_reuse, dx_ser)}",
        flush=True,
    )
    assert cp_reuse["cp_cache_outer_replay_hits"] >= 1, f"Expected outer replay cache hit: {cp_reuse}"
    assert cp_reuse["cp_cache_bwd_hits"] >= 1, f"Expected bwd cache hit: {cp_reuse}"
    assert cp_reuse["cp_cache_misses"] == 0, f"Unexpected CPCache misses on reuse path: {cp_reuse}"
    assert cp_reuse["fwd_hits"] == 1, (
        f"Expected strictly fwd_hits == 1 (replay MUST skip Stage 0-2 prepare), got {cp_reuse}"
    )
    assert cp_reuse["fallback_hits"] == 0 and w17_reuse["intracard_cp_fallbacks"] == 0

    assert_parity(y_reuse, y_ser, atol=3e-2, rtol=3e-2, min_cos=0.999, name="outer_replay_reuse.y")
    assert_parity(dx_reuse, dx_ser, atol=5e-2, rtol=5e-2, min_cos=0.997, name="outer_replay_reuse.dx")
    assert set(grads_reuse.keys()) == set(grads_ser.keys())
    for k in sorted(grads_ser.keys()):
        assert_grad_parity(
            grads_reuse[k],
            grads_ser[k],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name=f"outer_replay_reuse.{k}",
        )

    # 3. Invalidation A: mutate GDN2_INTRACARD_CP_DECAY_TOL_LOG2 between orig_fwd and replay
    y_inv, dx_inv, grads_inv, cp_inv, w17_inv = _run_outer_ckpt(
        cp_on=True, reuse_replay=True, mutate_tau_before_bwd="-inf"
    )
    print(
        f"[P1-2 outer_ckpt tau_invalidation] cp_stats={cp_inv} w17_stats={w17_inv} "
        f"y={compute_parity_metrics(y_inv, y_ser)} dx={compute_parity_metrics(dx_inv, dx_ser)}",
        flush=True,
    )
    assert cp_inv["cp_cache_misses"] == 1, f"Expected CPCache miss after tau mutation: {cp_inv}"
    assert cp_inv["cp_cache_outer_replay_hits"] == 0, f"Stale cache must not hit after tau mutation: {cp_inv}"
    assert cp_inv["fwd_hits"] == 2, f"Expected re-prepare (fwd_hits==2) after tau invalidation: {cp_inv}"
    assert cp_inv["cp_cache_bwd_hits"] == 1 and cp_inv["fallback_hits"] == 0
    assert w17_inv["intracard_cp_fallbacks"] == 0
    assert_parity(y_inv, y_ser, atol=3e-2, rtol=3e-2, min_cos=0.999, name="outer_replay_inv_tau.y")
    assert_parity(dx_inv, dx_ser, atol=5e-2, rtol=5e-2, min_cos=0.997, name="outer_replay_inv_tau.dx")
    for k in sorted(grads_ser.keys()):
        assert_grad_parity(
            grads_inv[k],
            grads_ser[k],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name=f"outer_replay_inv_tau.{k}",
        )

    # 4. Invalidation B: GDN2_INTRACARD_CP_REUSE_REPLAY=0 disables orig->replay reuse cleanly
    y_off, dx_off, grads_off, cp_off, w17_off = _run_outer_ckpt(cp_on=True, reuse_replay=False)
    print(
        f"[P1-2 outer_ckpt reuse=0] cp_stats={cp_off} w17_stats={w17_off} "
        f"y={compute_parity_metrics(y_off, y_ser)} dx={compute_parity_metrics(dx_off, dx_ser)}",
        flush=True,
    )
    assert cp_off["cp_cache_outer_replay_hits"] == 0, f"Unexpected replay reuse when REUSE_REPLAY=0: {cp_off}"
    assert cp_off["fwd_hits"] == 2, f"Expected fwd_hits==2 when REUSE_REPLAY=0: {cp_off}"
    assert cp_off["cp_cache_bwd_hits"] == 1 and cp_off["cp_cache_misses"] == 0 and cp_off["fallback_hits"] == 0
    assert w17_off["intracard_cp_fallbacks"] == 0
    assert_parity(y_off, y_ser, atol=3e-2, rtol=3e-2, min_cos=0.999, name="outer_replay_off.y")
    assert_parity(dx_off, dx_ser, atol=5e-2, rtol=5e-2, min_cos=0.997, name="outer_replay_off.dx")
    for k in sorted(grads_ser.keys()):
        assert_grad_parity(
            grads_off[k],
            grads_ser[k],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name=f"outer_replay_off.{k}",
        )
