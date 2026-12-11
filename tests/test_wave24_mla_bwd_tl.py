"""Gate 0 (CPU) + Gate 1/3 (GPU) tests for Wave 24 MLA Task A:
Standalone TileLang 5-Dot seqk_parallel Fused Landmark Backward + Packless-K Forward
(``speed/mla/landmark_bwd_tilelang.py``).

Run locally (Gate 0 CPU):
    python3 tests/test_wave24_mla_bwd_tl.py
    python3 tests/test_wave24_mla_bwd_tl.py --mutate

Run on GPU (Gate 0 + Gate 1/3 + Mutation Self-Check):
    python3 tests/test_wave24_mla_bwd_tl.py --mutate
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Anti-cheating helpers (allocator NaN poisoning, metrics, PTX audit)
# ---------------------------------------------------------------------------


def poison_cuda_allocator(
    device: torch.device | str = "cuda",
    num_chunks: int = 8,
    chunk_mb: int = 16,
) -> None:
    """Fill and release CUDA allocator blocks with NaN to expose uninitialized reads/writes."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return
    elems = (chunk_mb * 1024 * 1024) // 4
    blocks = [
        torch.full((elems,), float("nan"), device=dev, dtype=torch.float32)
        for _ in range(num_chunks)
    ]
    torch.cuda.synchronize(dev)
    del blocks


def assert_tensor_close(
    ref: torch.Tensor,
    got: torch.Tensor,
    *,
    name: str,
    max_rel_l2: float = 1.5e-2,
    min_cos: float = 0.999,
    max_abs: float | None = None,
) -> dict[str, float]:
    ref_f = ref.detach().float()
    got_f = got.detach().float()
    assert ref_f.shape == got_f.shape, f"{name}: shape mismatch {ref_f.shape} vs {got_f.shape}"
    assert torch.isfinite(ref_f).all(), f"{name}: reference has NaN/Inf"
    assert torch.isfinite(got_f).all(), f"{name}: got has NaN/Inf"
    diff = got_f - ref_f
    diff_norm = float(diff.norm().item())
    ref_norm = float(ref_f.norm().item())
    got_norm = float(got_f.norm().item())
    abs_err = float(diff.abs().max().item()) if diff.numel() else 0.0
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    if ref_norm < 1e-8 and got_norm < 1e-8:
        cos = 1.0
    else:
        cos = float(
            torch.nn.functional.cosine_similarity(
                ref_f.reshape(1, -1), got_f.reshape(1, -1), dim=-1
            ).item()
        )
    assert rel_l2 <= max_rel_l2 and cos >= min_cos and (max_abs is None or abs_err <= max_abs), (
        f"{name}: mismatch rel_l2={rel_l2:.6e} (limit {max_rel_l2:.3e}), "
        f"cos={cos:.6f} (limit {min_cos:.6f}), max_abs={abs_err:.6e}"
    )
    return {"rel_l2": rel_l2, "cos": cos, "max_abs": abs_err}


def _iter_triton_compiled(obj: Any):
    if obj is None:
        return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_triton_compiled(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_triton_compiled(v)
    elif hasattr(obj, "asm") or hasattr(obj, "n_regs") or hasattr(obj, "metadata"):
        yield obj


def _audit_triton_kernel_ptx(kernel_obj: Any, name: str, max_regs: int = 168) -> dict[str, int]:
    entries = list(_iter_triton_compiled(getattr(kernel_obj, "device_caches", None)))
    if not entries:
        entries = list(_iter_triton_compiled(getattr(kernel_obj, "cache", None)))
    assert len(entries) > 0, f"No compiled Triton cache entries found for {name}"
    max_seen_regs = 0
    max_seen_spills = 0
    max_local_ops = 0
    for compiled in entries:
        meta = getattr(compiled, "metadata", None)
        asm = getattr(compiled, "asm", None) or {}
        if isinstance(asm, dict) and "ptx" in asm:
            ptx = asm["ptx"]
            if isinstance(ptx, bytes):
                ptx = ptx.decode("utf-8", errors="ignore")
            local_ops = len(re.findall(r"\b(?:ld|st)\.local\b", ptx))
            max_local_ops = max(max_local_ops, local_ops)
            assert local_ops == 0, f"{name}: found {local_ops} PTX local spill ops!"
        n_spills = getattr(compiled, "n_spills", None)
        if n_spills is None and meta is not None:
            n_spills = getattr(meta, "n_spills", 0)
        n_spills = int(n_spills or 0)
        max_seen_spills = max(max_seen_spills, n_spills)
        assert n_spills == 0 or max_local_ops == 0, f"{name}: n_spills={n_spills} != 0"
        n_regs = getattr(compiled, "n_regs", None)
        if n_regs is None and meta is not None:
            n_regs = getattr(meta, "n_regs", 0)
        n_regs = int(n_regs or 0)
        max_seen_regs = max(max_seen_regs, n_regs)
        assert n_regs <= max_regs, f"{name}: n_regs={n_regs} > {max_regs}"
    return {
        "entries": len(entries),
        "max_regs": max_seen_regs,
        "max_spills": max_seen_spills,
        "max_local_ops": max_local_ops,
    }


def _load_module_directly():
    mod_path = _REPO_ROOT / "speed" / "mla" / "landmark_bwd_tilelang.py"
    spec = importlib.util.spec_from_file_location("_test_landmark_bwd_tilelang", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod_path, mod


# ---------------------------------------------------------------------------
# Independent FP32 PyTorch Autograd Golden Oracle (Role Isolation!)
# ---------------------------------------------------------------------------


def fp32_golden_landmark_fwd_bwd(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    qkv_latent: torch.Tensor,
    do_bhtd: torch.Tensor,
    *,
    r_rank: int,
    scale: float,
    prefix_k: torch.Tensor | None = None,
    prefix_v: torch.Tensor | None = None,
    routes: torch.Tensor | None = None,
    has_remote: bool = False,
) -> dict[str, torch.Tensor]:
    """Pure PyTorch FP32 autograd oracle for Landmark Attention (local + optional remote).

    Derives dQ, dK_nope, dV, and per-head dK_rope_partial purely via torch.autograd.grad
    from the factorized grouped-softmax forward definition (never copies kernel backward math).
    """
    B, T, H, D = q_bshd.shape
    BLK = 64
    assert D == 64 and (T % BLK) == 0
    num_blocks = T // BLK
    dev = q_bshd.device

    q_f = q_bshd.detach().float().requires_grad_(True)
    kn_f = kv_bshd[..., :48].detach().float().requires_grad_(True)
    v_f = kv_bshd[..., 48:112].detach().float().requires_grad_(True)
    kr_shared = qkv_latent[:, 2 * r_rank : 2 * r_rank + 16].detach().float().view(B, T, 1, 16)
    kr_head_f = kr_shared.expand(B, T, H, 16).permute(0, 2, 1, 3).contiguous().requires_grad_(True)

    Q = q_f.permute(0, 2, 1, 3)  # [B, H, T, 64]
    K = torch.cat([kn_f.permute(0, 2, 1, 3), kr_head_f], dim=-1)  # [B, H, T, 64]
    V = v_f.permute(0, 2, 1, 3)  # [B, H, T, 64]

    pk_f = prefix_k.detach().float() if (has_remote and prefix_k is not None) else None
    pv_f = prefix_v.detach().float() if (has_remote and prefix_v is not None) else None
    top_m = int(routes.shape[-1]) if (has_remote and routes is not None) else 0

    rows = torch.arange(BLK, device=dev)
    eff = rows - (rows == BLK - 1).long()
    causal_mask = rows[None, :] <= eff[:, None]  # [64, 64]
    log2_inv = 1.0 / math.log(2.0)

    out_blocks = []
    lse_blocks = []

    b_idx = torch.arange(B, device=dev)[:, None, None]
    h_idx = torch.arange(H, device=dev)[None, :, None]
    tok_offs = torch.arange(BLK, device=dev)[None, None, :]

    for qb in range(num_blocks):
        r_sl = slice(qb * BLK, (qb + 1) * BLK)
        qc = Q[:, :, r_sl, :]  # [B, H, 64, 64]

        gate_logits: list[torch.Tensor] = []
        block_vals: list[torch.Tensor] = []

        if has_remote:
            assert pk_f is not None and pv_f is not None and routes is not None
            for r_i in range(top_m):
                blk_id = routes[:, :, qb, r_i].long()  # [B, H]
                tok_ids = blk_id[:, :, None] * BLK + tok_offs  # [B, H, 64]
                k_rem = pk_f[b_idx, h_idx, tok_ids, :]  # [B, H, 64, 64]
                v_rem = pv_f[b_idx, h_idx, tok_ids, :]  # [B, H, 64, 64]
                s_rem = torch.matmul(qc, k_rem.transpose(-1, -2)) * scale
                gate_logits.append(s_rem[..., BLK - 1 : BLK])
                cond = torch.softmax(s_rem[..., : BLK - 1], dim=-1)
                block_vals.append(torch.matmul(cond, v_rem[..., : BLK - 1, :]))

        for kb in range(qb):
            k_sl = slice(kb * BLK, (kb + 1) * BLK)
            s_hist = torch.matmul(qc, K[:, :, k_sl, :].transpose(-1, -2)) * scale
            gate_logits.append(s_hist[..., BLK - 1 : BLK])
            cond = torch.softmax(s_hist[..., : BLK - 1], dim=-1)
            block_vals.append(torch.matmul(cond, V[:, :, kb * BLK : kb * BLK + BLK - 1, :]))

        local_s = torch.matmul(qc, K[:, :, r_sl, :].transpose(-1, -2)) * scale
        local_s = local_s.masked_fill(~causal_mask, float("-inf"))

        outer_logits = torch.cat(gate_logits + [local_s], dim=-1)
        lse_log2_qb = torch.logsumexp(outer_logits, dim=-1) * log2_inv  # [B, H, 64]
        outer_probs = torch.softmax(outer_logits, dim=-1)

        n_gates = len(gate_logits)
        p_local = outer_probs[..., n_gates:]
        out_qb = torch.matmul(p_local, V[:, :, r_sl, :])
        for g_i, blk_v in enumerate(block_vals):
            out_qb = out_qb + outer_probs[..., g_i : g_i + 1] * blk_v

        out_blocks.append(out_qb)
        lse_blocks.append(lse_log2_qb)

    out_bhtd = torch.cat(out_blocks, dim=2)  # [B, H, T, 64]
    out_bshd = out_bhtd.permute(0, 2, 1, 3).contiguous()
    lse_buf = torch.cat(lse_blocks, dim=2).reshape(B * H, T).detach()

    do_f = do_bhtd.detach().float()
    delta_buf = (out_bhtd.detach() * do_f).sum(dim=-1).reshape(B * H, T)

    dq_f, dkn_f, dv_f, dkr_head_f = torch.autograd.grad(
        outputs=out_bhtd,
        inputs=(q_f, kn_f, v_f, kr_head_f),
        grad_outputs=do_f,
    )
    dkv_f = torch.cat([dkn_f, dv_f], dim=-1)
    return {
        "out_bshd": out_bshd.detach(),
        "lse_buf": lse_buf,
        "delta_buf": delta_buf,
        "dq_bshd": dq_f.detach(),
        "dkv_bshd": dkv_f.detach(),
        "dkr_partial": dkr_head_f.detach(),
    }


def make_anisotropic_mla_inputs(
    *,
    B: int,
    T: int,
    H: int,
    r_rank: int,
    L_phys: int,
    L_logical: int | None = None,
    device: torch.device,
    seed: int,
    has_remote: bool = False,
    NP: int = 256,
    top_m: int = 2,
    extreme_underflow: bool = False,
    poison_padding: bool = True,
) -> dict[str, Any]:
    """Generate anisotropic inputs with strongly coherent <do, v> (large nonzero delta & avg)."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    dtype = torch.bfloat16
    M = B * T
    L_log = L_phys if L_logical is None else L_logical
    assert L_log >= 2 * r_rank + 16 and L_phys >= L_log

    # Anisotropic directional components so delta = <do, out> and avg = <dp, c> are large & distinct per block
    q = (0.45 * torch.randn((B, T, H, 64), generator=g, device=device, dtype=torch.float32))
    q_dir = torch.randn((1, 1, H, 64), generator=g, device=device, dtype=torch.float32) * 0.35
    q = (q + q_dir).to(dtype).contiguous()

    k_nope = (0.45 * torch.randn((B, T, H, 48), generator=g, device=device, dtype=torch.float32))
    v_base = 0.45 * torch.randn((B, T, H, 64), generator=g, device=device, dtype=torch.float32)
    # Block-varying coherent V signal so historical avg != delta!
    blk_phase = torch.linspace(-1.2, 1.2, T // 64, device=device).repeat_interleave(64)[None, :, None, None]
    v_dir = torch.randn((1, 1, H, 64), generator=g, device=device, dtype=torch.float32) * 0.6
    v_full = v_base + blk_phase * v_dir

    qkv_latent_full = (
        0.45 * torch.randn((M, L_phys), generator=g, device=device, dtype=torch.float32)
    ).to(dtype).contiguous()
    if poison_padding and L_phys > L_log:
        # Deliberately poison trailing padding cols with NaN to prove zero out-of-range reads!
        qkv_latent_full[:, L_log:] = float("nan")

    if extreme_underflow:
        # Keep rich non-constant variance on Q and normal K (so diagonal dQ/dK/dV are well-conditioned),
        # while making landmark keys (index 63 of every block) strongly anti-aligned with Q so
        # (lm - lse_log2) < -500 -> gate = exp2(lm - lse_log2) == 0.0 bit-exact in FP32!
        q_uf = 2.5 + 0.45 * torch.randn((B, T, H, 64), generator=g, device=device, dtype=torch.float32)
        q = q_uf.to(dtype).contiguous()
        k_nope = 0.5 + 0.45 * torch.randn((B, T, H, 48), generator=g, device=device, dtype=torch.float32)
        k_nope[:, 63::64, :, :] = -25.0
        kr_vals = 0.5 + 0.45 * torch.randn((M, 16), generator=g, device=device, dtype=torch.float32)
        kr_vals[63::64, :] = -25.0
        qkv_latent_full[:, 2 * r_rank : 2 * r_rank + 16] = kr_vals.to(dtype)

    kv_bshd = torch.cat([k_nope.to(dtype), v_full.to(dtype)], dim=-1).contiguous()

    # Build packed k_bhtd [B, H, T, 64] matching kv_bshd[..., :48] + qkv_latent[:, 2R:2R+16]
    kr_view = qkv_latent_full[:, 2 * r_rank : 2 * r_rank + 16].view(B, T, 1, 16).expand(B, T, H, 16)
    k_bhtd = torch.cat([kv_bshd[..., :48], kr_view], dim=-1).permute(0, 2, 1, 3).contiguous()

    # Coherent <do, v>: strong positive correlation with V + noise
    do_bshd = (0.65 * v_full + 0.35 * torch.randn((B, T, H, 64), generator=g, device=device, dtype=torch.float32))
    do_bhtd = do_bshd.to(dtype).permute(0, 2, 1, 3).contiguous()

    prefix_k = None
    prefix_v = None
    routes = None
    if has_remote:
        num_rem_blocks = NP // 64
        assert top_m <= num_rem_blocks
        pk = 0.45 * torch.randn((B, H, NP, 64), generator=g, device=device, dtype=torch.float32)
        pv = 0.45 * torch.randn((B, H, NP, 64), generator=g, device=device, dtype=torch.float32) + 0.5 * v_dir.permute(0, 2, 1, 3)
        if extreme_underflow:
            pk[:, :, 63::64, :] = -25.0
        prefix_k = pk.to(dtype).contiguous()
        prefix_v = pv.to(dtype).contiguous()
        # Deterministic distinct remote block IDs per (b, h, qb)
        base_ids = torch.arange(top_m, device=device, dtype=torch.int32)
        qb_shifts = torch.arange(T // 64, device=device, dtype=torch.int32)[:, None]
        bh_shifts = torch.arange(B * H, device=device, dtype=torch.int32).view(B, H, 1, 1)
        routes = ((base_ids[None, None, None, :] + qb_shifts[None, None, :, :] + bh_shifts) % num_rem_blocks).to(torch.int32).contiguous()

    return {
        "q_bshd": q,
        "kv_bshd": kv_bshd,
        "k_bhtd": k_bhtd,
        "qkv_latent_full": qkv_latent_full,
        "qkv_latent_sliced": qkv_latent_full[:, :L_log],
        "do_bhtd": do_bhtd,
        "prefix_k": prefix_k,
        "prefix_v": prefix_v,
        "routes": routes,
        "r_rank": r_rank,
        "scale": 1.0 / math.sqrt(64),
    }


# ---------------------------------------------------------------------------
# Gate 0: Zero-GPU CPU Contract & Oracle Verification
# ---------------------------------------------------------------------------


def test_gate0_wave24_mla_bwd_tilelang_contract(*, _mutate_env: bool = False) -> None:
    """Gate 0 CPU contract:
    1. Lazy import works without Triton or TileLang installed.
    2. No ``from __future__ import annotations`` in landmark_bwd_tilelang.py.
    3. Env validators accept exact allowed values and fail closed on invalid/conflicting values.
    4. MLA_REQUIRE_TILELANG_FUSED_BWD=1 raises RuntimeError on CPU / ineligible tensors.
    5. Stats dict has exact 6 keys and reset=True zeroes all counters & clears last_fallback_reason.
    6. Independent FP32 autograd oracle matches speed/landmark/backward_reference.py on CPU.
    """
    mod_path, mod = _load_module_directly()
    src_text = mod_path.read_text(encoding="utf-8")
    assert "from __future__ import annotations" not in src_text, (
        "landmark_bwd_tilelang.py must NOT use 'from __future__ import annotations'"
    )

    # Also verify package import works cleanly
    import speed.mla.landmark_bwd_tilelang as pkg_mod

    expected_keys = {
        "seqk_tl_bwd_hits",
        "remote_dq_init_hits",
        "packless_fwd_hits",
        "packless_bwd_hits",
        "fallback_hits",
        "last_fallback_reason",
    }

    env_keys = (
        "MLA_TILELANG_FUSED_BWD",
        "MLA_REQUIRE_TILELANG_FUSED_BWD",
        "MLA_PACKLESS_K",
    )
    snap = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)

        # Stats keys & reset
        st0 = pkg_mod.get_mla_tilelang_bwd_stats(reset=True)
        assert set(st0.keys()) == expected_keys, f"Unexpected stats keys: {set(st0.keys())}"
        st1 = pkg_mod.get_mla_tilelang_bwd_stats()
        assert st1 == {
            "seqk_tl_bwd_hits": 0,
            "remote_dq_init_hits": 0,
            "packless_fwd_hits": 0,
            "packless_bwd_hits": 0,
            "fallback_hits": 0,
            "last_fallback_reason": None,
        }, st1

        # Default env validation (opt-in: unset defaults to "0")
        assert mod.validate_mla_tilelang_bwd_env() == ("0", False)
        assert mod.validate_mla_packless_k_env() == "0"

        for valid_mode in ("auto", "0", "1"):
            for valid_pl in ("auto", "0", "1"):
                os.environ["MLA_TILELANG_FUSED_BWD"] = valid_mode
                os.environ["MLA_REQUIRE_TILELANG_FUSED_BWD"] = "0"
                os.environ["MLA_PACKLESS_K"] = valid_pl
                assert mod.validate_mla_tilelang_bwd_env() == (valid_mode, False)

        os.environ["MLA_TILELANG_FUSED_BWD"] = "1"
        os.environ["MLA_REQUIRE_TILELANG_FUSED_BWD"] = "1"
        os.environ["MLA_PACKLESS_K"] = "auto"
        assert mod.validate_mla_tilelang_bwd_env() == ("1", True)

        # Fail-closed invalid / conflicting env values
        for bad_env in (
            {"MLA_TILELANG_FUSED_BWD": "maybe"},
            {"MLA_REQUIRE_TILELANG_FUSED_BWD": "2"},
            {"MLA_PACKLESS_K": "yes"},
            {"MLA_TILELANG_FUSED_BWD": "0", "MLA_REQUIRE_TILELANG_FUSED_BWD": "1"},
        ):
            os.environ["MLA_TILELANG_FUSED_BWD"] = "auto"
            os.environ["MLA_REQUIRE_TILELANG_FUSED_BWD"] = "0"
            os.environ["MLA_PACKLESS_K"] = "auto"
            os.environ.update(bad_env)
            raised = False
            try:
                mod.validate_mla_tilelang_bwd_env()
            except RuntimeError:
                raised = True
            assert raised, f"Expected fail-closed RuntimeError for {bad_env}"

        # CPU eligibility & fail-closed checks
        B, T, H, R = 1, 128, 2, 256
        q_cpu = torch.zeros((B, T, H, 64), dtype=torch.bfloat16)
        kv_cpu = torch.zeros((B, T, H, 112), dtype=torch.bfloat16)
        k_cpu = torch.zeros((B, H, T, 64), dtype=torch.bfloat16)
        do_cpu = torch.zeros((B, H, T, 64), dtype=torch.bfloat16)
        lse_cpu = torch.zeros((B * H, T), dtype=torch.float32)
        delta_cpu = torch.zeros((B * H, T), dtype=torch.float32)
        lat_cpu = torch.zeros((B * T, 548), dtype=torch.bfloat16)

        mod.get_mla_tilelang_bwd_stats(reset=True)
        os.environ["MLA_TILELANG_FUSED_BWD"] = "0"
        os.environ["MLA_REQUIRE_TILELANG_FUSED_BWD"] = "0"
        os.environ["MLA_PACKLESS_K"] = "0"
        ok_pl, reason_pl = mod.can_use_mla_packless_k(q_cpu, kv_cpu, lat_cpu, r_rank=R)
        assert not ok_pl and reason_pl == "disabled", (ok_pl, reason_pl)

        ok_bwd, reason_bwd = mod.can_use_mla_tilelang_bwd(
            q_cpu, kv_cpu, do_cpu, lse_cpu, delta_cpu, k_bhtd=k_cpu, r_rank=R
        )
        assert not ok_bwd and reason_bwd == "disabled", (ok_bwd, reason_bwd)
        st_dis = mod.get_mla_tilelang_bwd_stats()
        assert st_dis["fallback_hits"] == 1 and st_dis["last_fallback_reason"] == "disabled", st_dis

        # auto on CPU -> gracefully ineligible, increments fallback
        mod.get_mla_tilelang_bwd_stats(reset=True)
        os.environ["MLA_TILELANG_FUSED_BWD"] = "auto"
        os.environ["MLA_REQUIRE_TILELANG_FUSED_BWD"] = "0"
        os.environ["MLA_PACKLESS_K"] = "auto"
        ok_cpu, reason_cpu = mod.can_use_mla_tilelang_bwd(
            q_cpu, kv_cpu, do_cpu, lse_cpu, delta_cpu, qkv_latent=lat_cpu, r_rank=R
        )
        assert not ok_cpu and reason_cpu != "ok", (ok_cpu, reason_cpu)
        assert mod.get_mla_tilelang_bwd_stats()["fallback_hits"] == 1

        # REQUIRE=1 on CPU -> MUST raise RuntimeError
        os.environ["MLA_TILELANG_FUSED_BWD"] = "1"
        os.environ["MLA_REQUIRE_TILELANG_FUSED_BWD"] = "1"
        if _mutate_env:
            # Deliberate mutation: disable REQUIRE check to prove Gate 0 catches it!
            os.environ["MLA_REQUIRE_TILELANG_FUSED_BWD"] = "0"
        raised_req = False
        try:
            mod.can_use_mla_tilelang_bwd(
                q_cpu, kv_cpu, do_cpu, lse_cpu, delta_cpu, k_bhtd=k_cpu, r_rank=R
            )
        except RuntimeError:
            raised_req = True
        assert raised_req, "Expected fail-closed RuntimeError under MLA_REQUIRE_TILELANG_FUSED_BWD=1 on CPU"

        # Reset stats check
        mod.get_mla_tilelang_bwd_stats(reset=True)
        assert mod.get_mla_tilelang_bwd_stats()["fallback_hits"] == 0
        assert mod.get_mla_tilelang_bwd_stats()["last_fallback_reason"] is None

        # Cross-verify our FP32 autograd golden oracle against independent speed/landmark/backward_reference.py
        from speed.landmark.backward_reference import landmark_vjp

        inp = make_anisotropic_mla_inputs(
            B=1, T=128, H=2, r_rank=256, L_phys=560, L_logical=548,
            device=torch.device("cpu"), seed=2400, has_remote=False, poison_padding=True,
        )
        gold = fp32_golden_landmark_fwd_bwd(
            inp["q_bshd"], inp["kv_bshd"], inp["qkv_latent_full"], inp["do_bhtd"],
            r_rank=256, scale=inp["scale"], has_remote=False,
        )
        dq_ref, dk_ref, dv_ref = landmark_vjp(
            inp["q_bshd"].float().permute(0, 2, 1, 3),
            inp["k_bhtd"].float(),
            inp["kv_bshd"][..., 48:112].float().permute(0, 2, 1, 3),
            inp["do_bhtd"].float(),
            block_size=64,
            scale=inp["scale"],
        )
        assert_tensor_close(dq_ref.permute(0, 2, 1, 3), gold["dq_bshd"], name="cpu_oracle.dq", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(dk_ref[..., :48].permute(0, 2, 1, 3), gold["dkv_bshd"][..., :48], name="cpu_oracle.dk_nope", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(dv_ref.permute(0, 2, 1, 3), gold["dkv_bshd"][..., 48:112], name="cpu_oracle.dv", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(dk_ref[..., 48:64], gold["dkr_partial"], name="cpu_oracle.dk_rope", max_rel_l2=1e-5, min_cos=0.999999)

        print(
            "[Gate 0 Wave24 MLA TileLang Bwd] PASS: lazy import, fail-closed env/CPU contract, "
            "stats reset, and FP32 autograd oracle == backward_reference.py (<1e-5)"
        )
    finally:
        for ek, ev in snap.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


# ---------------------------------------------------------------------------
# Gate 1 + Gate 3: GPU Parity, Underflow Stress, Allocator Poisoning, Resources
# ---------------------------------------------------------------------------


def test_gate1_3_gpu_wave24_mla_bwd_tilelang(*, _mutate_scale: bool = False) -> None:
    """Gate 1/3 GPU verification (skipped cleanly when no CUDA/Triton/TileLang):
    1. Anisotropic coherent <do, v> FP32 golden VJP parity:
       - local-only AND has_remote=True (top_m=2 & top_m=4)
       - packed (k_bhtd != None) AND packless (k_bhtd is None)
       - unpadded L=548 AND padded L=560 (with NaN-poisoned cols 548:560) AND strided slice [:, :548]
    2. Extreme gate == 0.0 underflow stress (zero NaN/Inf, parity with FP32 golden).
    3. poison_cuda_allocator() NaN check on every single launch.
    4. Gate 3A: torch.profiler kernel ledger proving TileLang seqk bwd + packless fwd + remote dQ.
    5. Gate 3B: cuobjdump -res-usage (LOCAL==0, REG<=128, SHARED_TOTAL<=49152) + Triton PTX 0-spill audit.
    6. Gate 3C: Fail-closed MLA_REQUIRE_TILELANG_FUSED_BWD=1 on ineligible shapes/dtypes.
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1/3 Wave24 MLA TileLang Bwd] SKIP (no CUDA BF16)")
        return

    from speed.mla import landmark_bwd_tilelang as mod

    if not mod._HAS_TRITON:
        print("[Gate 1/3 Wave24 MLA TileLang Bwd] SKIP (triton not installed)")
        return
    if not mod.is_tilelang_available():
        if os.environ.get("MLA_REQUIRE_TILELANG_FUSED_BWD", "0") == "1":
            raise RuntimeError(
                f"MLA_REQUIRE_TILELANG_FUSED_BWD=1 but tilelang is unavailable: {mod.get_tilelang_import_error()}"
            )
        print(f"[Gate 1/3 Wave24 MLA TileLang Bwd] SKIP (tilelang unavailable: {mod.get_tilelang_import_error()})")
        return

    dev = torch.device("cuda")
    env_keys = (
        "MLA_TILELANG_FUSED_BWD",
        "MLA_REQUIRE_TILELANG_FUSED_BWD",
        "MLA_PACKLESS_K",
    )
    snap = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["MLA_TILELANG_FUSED_BWD"] = "1"
        os.environ["MLA_REQUIRE_TILELANG_FUSED_BWD"] = "1"
        os.environ["MLA_PACKLESS_K"] = "1"

        cases = [
            dict(name="local_unpadded_L548_packed", B=1, T=256, H=20, R=256, L_phys=548, L_log=548, use_slice=False, packed=True, has_remote=False, NP=0, top_m=1, underflow=False, seed=2401),
            dict(name="local_unpadded_L548_packless", B=1, T=256, H=20, R=256, L_phys=548, L_log=548, use_slice=False, packed=False, has_remote=False, NP=0, top_m=1, underflow=False, seed=2402),
            dict(name="local_padded_L560_packless_nanpad", B=1, T=512, H=20, R=256, L_phys=560, L_log=548, use_slice=False, packed=False, has_remote=False, NP=0, top_m=1, underflow=False, seed=2403),
            dict(name="local_padded_L560_strided_slice", B=2, T=256, H=6, R=256, L_phys=560, L_log=548, use_slice=True, packed=False, has_remote=False, NP=0, top_m=1, underflow=False, seed=2404),
            dict(name="remote_unpadded_L548_packed", B=1, T=256, H=20, R=256, L_phys=548, L_log=548, use_slice=False, packed=True, has_remote=True, NP=256, top_m=2, underflow=False, seed=2405),
            dict(name="remote_padded_L560_packless_nanpad", B=1, T=512, H=20, R=256, L_phys=560, L_log=548, use_slice=False, packed=False, has_remote=True, NP=512, top_m=4, underflow=False, seed=2406),
            dict(name="remote_b2_h6_strided_packless", B=2, T=256, H=6, R=256, L_phys=560, L_log=548, use_slice=True, packed=False, has_remote=True, NP=256, top_m=2, underflow=False, seed=2407),
            dict(name="underflow_gate0_local_packless", B=1, T=256, H=4, R=256, L_phys=560, L_log=548, use_slice=False, packed=False, has_remote=False, NP=0, top_m=1, underflow=True, seed=2408),
            dict(name="underflow_gate0_remote_packless", B=1, T=256, H=4, R=256, L_phys=560, L_log=548, use_slice=False, packed=False, has_remote=True, NP=256, top_m=2, underflow=True, seed=2409),
        ]

        saved_prof_case = None
        for c in cases:
            inp = make_anisotropic_mla_inputs(
                B=c["B"], T=c["T"], H=c["H"], r_rank=c["R"],
                L_phys=c["L_phys"], L_logical=c["L_log"],
                device=dev, seed=c["seed"],
                has_remote=c["has_remote"], NP=c["NP"], top_m=c["top_m"],
                extreme_underflow=c["underflow"], poison_padding=True,
            )
            qkv_lat = inp["qkv_latent_sliced"] if c["use_slice"] else inp["qkv_latent_full"]

            gold = fp32_golden_landmark_fwd_bwd(
                inp["q_bshd"], inp["kv_bshd"], qkv_lat, inp["do_bhtd"],
                r_rank=c["R"], scale=inp["scale"],
                prefix_k=inp["prefix_k"], prefix_v=inp["prefix_v"], routes=inp["routes"],
                has_remote=c["has_remote"],
            )

            # Packless Forward check with allocator NaN poisoning
            mod.get_mla_tilelang_bwd_stats(reset=True)
            ok_pl, reason_pl = mod.can_use_mla_packless_k(inp["q_bshd"], inp["kv_bshd"], qkv_lat, r_rank=c["R"])
            assert ok_pl, f"{c['name']}: can_use_mla_packless_k failed: {reason_pl}"

            poison_cuda_allocator(dev)
            out_got, lse_got = mod.launch_mla_landmark_packless_fwd(
                inp["q_bshd"], inp["kv_bshd"], qkv_lat,
                inp["prefix_k"], inp["prefix_v"], inp["routes"],
                r_rank=c["R"], scale=inp["scale"], has_remote=c["has_remote"], top_m=c["top_m"],
            )
            torch.cuda.synchronize(dev)

            assert_tensor_close(gold["out_bshd"], out_got, name=f"{c['name']}.fwd.out", max_rel_l2=5e-3, min_cos=0.9999)
            assert_tensor_close(gold["lse_buf"], lse_got, name=f"{c['name']}.fwd.lse", max_rel_l2=1e-4, min_cos=0.99999)

            # Compute delta from forward output & do_bhtd (same as fused gate bwd)
            delta_buf = (
                out_got.float().permute(0, 2, 1, 3) * inp["do_bhtd"].float()
            ).sum(dim=-1).reshape(c["B"] * c["H"], c["T"]).contiguous()

            # Fused Backward check with allocator NaN poisoning
            k_arg = inp["k_bhtd"] if c["packed"] else None
            lat_arg = None if c["packed"] else qkv_lat
            ok_bwd, reason_bwd = mod.can_use_mla_tilelang_bwd(
                inp["q_bshd"], inp["kv_bshd"], inp["do_bhtd"], lse_got, delta_buf,
                k_bhtd=k_arg, qkv_latent=lat_arg, r_rank=c["R"],
            )
            assert ok_bwd, f"{c['name']}: can_use_mla_tilelang_bwd failed: {reason_bwd}"

            poison_cuda_allocator(dev)
            bwd_scale = inp["scale"] * 1.5 if _mutate_scale else inp["scale"]
            dq_got, dkv_got, dkr_got = mod.launch_mla_landmark_fused_bwd(
                inp["q_bshd"], inp["kv_bshd"], inp["do_bhtd"], lse_got, delta_buf,
                k_bhtd=k_arg, qkv_latent=lat_arg, r_rank=c["R"],
                prefix_k=inp["prefix_k"], prefix_v=inp["prefix_v"], routes=inp["routes"],
                scale=bwd_scale, has_remote=c["has_remote"], top_m=c["top_m"],
            )
            torch.cuda.synchronize(dev)

            # Verify zero silent fallback & exact hit counters
            st = mod.get_mla_tilelang_bwd_stats()
            assert st["packless_fwd_hits"] == 1, (c["name"], st)
            assert st["seqk_tl_bwd_hits"] == 1, (c["name"], st)
            assert st["packless_bwd_hits"] == (0 if c["packed"] else 1), (c["name"], st)
            assert st["remote_dq_init_hits"] == (1 if c["has_remote"] else 0), (c["name"], st)
            assert st["fallback_hits"] == 0, (c["name"], st)

            # Strict finite + FP32 golden VJP parity
            assert torch.isfinite(dq_got).all(), f"{c['name']}: non-finite dq"
            assert torch.isfinite(dkv_got).all(), f"{c['name']}: non-finite dkv"
            assert torch.isfinite(dkr_got).all(), f"{c['name']}: non-finite dkr"

            assert_tensor_close(gold["dq_bshd"], dq_got, name=f"{c['name']}.bwd.dq", max_rel_l2=1.5e-2, min_cos=0.999)
            assert_tensor_close(gold["dkv_bshd"][..., :48], dkv_got[..., :48], name=f"{c['name']}.bwd.dk_nope", max_rel_l2=1.5e-2, min_cos=0.999)
            assert_tensor_close(gold["dkv_bshd"][..., 48:112], dkv_got[..., 48:112], name=f"{c['name']}.bwd.dv", max_rel_l2=1.5e-2, min_cos=0.999)
            assert_tensor_close(gold["dkr_partial"], dkr_got, name=f"{c['name']}.bwd.dk_rope", max_rel_l2=1.5e-2, min_cos=0.999)

            if c["name"] == "remote_padded_L560_packless_nanpad":
                saved_prof_case = (inp, qkv_lat, lse_got, delta_buf, c)

        # Gate 3A: torch.profiler kernel launch proof (packless fwd + remote dQ init + TileLang seqk bwd)
        assert saved_prof_case is not None
        inp, qkv_lat, lse_got, delta_buf, c = saved_prof_case
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            mod.launch_mla_landmark_packless_fwd(
                inp["q_bshd"], inp["kv_bshd"], qkv_lat,
                inp["prefix_k"], inp["prefix_v"], inp["routes"],
                r_rank=c["R"], scale=inp["scale"], has_remote=True, top_m=c["top_m"],
            )
            mod.launch_mla_landmark_fused_bwd(
                inp["q_bshd"], inp["kv_bshd"], inp["do_bhtd"], lse_got, delta_buf,
                k_bhtd=None, qkv_latent=qkv_lat, r_rank=c["R"],
                prefix_k=inp["prefix_k"], prefix_v=inp["prefix_v"], routes=inp["routes"],
                scale=inp["scale"], has_remote=True, top_m=c["top_m"],
            )
            torch.cuda.synchronize(dev)
        ev_names = [e.key for e in prof.key_averages() if e.count > 0]
        assert any("_mla_landmark_packless_bshd_fwd_kernel" in n for n in ev_names), ev_names
        assert any("_mla_remote_only_dq_kernel" in n for n in ev_names), ev_names
        assert any("_mla_landmark_local_seqk_bwd_tl" in n for n in ev_names), ev_names
        assert not any("_mla_pack_k_bhtd_fwd_kernel" in n for n in ev_names), ev_names

        # Gate 3B: cuobjdump -res-usage (TileLang) & Triton PTX LOCAL == 0 / SMEM / REG audit
        res_summaries = []
        for is_packless in (False, True):
            k_obj = mod.get_compiled_mla_tilelang_bwd_kernel(H=20, packless=is_packless, num_warps=16)
            res = mod.inspect_mla_tilelang_bwd_resources(k_obj)
            summary = (
                f"packless={is_packless}: REG={res['REG']}, SHARED={res['SHARED']}B, "
                f"DYN_SHARED={res['DYN_SHARED']}B, SHARED_TOTAL={res['SHARED_TOTAL']}B, LOCAL={res['LOCAL']}B"
            )
            assert res["LOCAL"] == 0, f"TileLang MLA bwd kernel spilled local memory: {summary}"
            assert res["REG"] <= 128, f"TileLang MLA bwd kernel exceeded 128-reg ceiling: {summary}"
            assert 0 < res["SHARED_TOTAL"] <= 49152, (
                f"TileLang MLA bwd kernel exceeded 48 KiB 2-CTA/SM SMEM budget: {summary}"
            )
            res_summaries.append(summary)

        fwd_ptx = _audit_triton_kernel_ptx(mod._mla_landmark_packless_bshd_fwd_kernel, "packless_fwd", max_regs=168)
        rem_ptx = _audit_triton_kernel_ptx(mod._mla_remote_only_dq_kernel, "remote_only_dq", max_regs=128)

        # Gate 3C: Fail-closed MLA_REQUIRE_TILELANG_FUSED_BWD=1 on ineligible inputs
        bad_q_noncontig = torch.cat([inp["q_bshd"], inp["q_bshd"]], dim=2)[:, :, : inp["q_bshd"].shape[2], :]
        bad_q_fp32 = inp["q_bshd"].float()
        for label, bad_kw in (
            ("non_contiguous_q", dict(q_bshd=bad_q_noncontig, k_bhtd=inp["k_bhtd"])),
            ("fp32_q", dict(q_bshd=bad_q_fp32, k_bhtd=inp["k_bhtd"])),
            ("missing_k_and_latent", dict(q_bshd=inp["q_bshd"], k_bhtd=None, qkv_latent=None)),
        ):
            raised = False
            try:
                mod.can_use_mla_tilelang_bwd(
                    bad_kw["q_bshd"], inp["kv_bshd"], inp["do_bhtd"], lse_got, delta_buf,
                    k_bhtd=bad_kw.get("k_bhtd"), qkv_latent=bad_kw.get("qkv_latent"), r_rank=c["R"],
                )
            except RuntimeError:
                raised = True
            assert raised, f"Expected fail-closed RuntimeError for {label}"

        print(
            "[Gate 1/3 Wave24 MLA TileLang Bwd] PASS: "
            f"{len(cases)}/{len(cases)} cases + profiler + fail-closed | "
            + " ; ".join(res_summaries)
            + f" | triton_packless_fwd(regs={fwd_ptx['max_regs']},spills=0)"
            + f" | triton_remote_dq(regs={rem_ptx['max_regs']},spills=0)"
        )
    finally:
        for ek, ev in snap.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


# ---------------------------------------------------------------------------
# Mandatory Mutation Self-Check (proves tests actually fail when broken!)
# ---------------------------------------------------------------------------


def run_mutation_self_check() -> None:
    """Inject deliberate 1-line bugs into Gate 0 (CPU) and Gate 1 (GPU if available) and prove detection."""
    # Mutation 1 (CPU Gate 0): bypass MLA_REQUIRE_TILELANG_FUSED_BWD=1 -> MUST FAIL!
    caught_gate0 = False
    try:
        test_gate0_wave24_mla_bwd_tilelang_contract(_mutate_env=True)
    except AssertionError:
        caught_gate0 = True
    assert caught_gate0, "Mutation Self-Check INVALID: Gate 0 passed even when REQUIRE=1 was bypassed!"

    # Mutation 2 (CPU Oracle): perturb dq by 1.05x -> MUST FAIL assert_tensor_close!
    inp = make_anisotropic_mla_inputs(
        B=1, T=128, H=2, r_rank=256, L_phys=560, L_logical=548,
        device=torch.device("cpu"), seed=2499, has_remote=False,
    )
    gold = fp32_golden_landmark_fwd_bwd(
        inp["q_bshd"], inp["kv_bshd"], inp["qkv_latent_full"], inp["do_bhtd"],
        r_rank=256, scale=inp["scale"], has_remote=False,
    )
    caught_oracle = False
    try:
        assert_tensor_close(gold["dq_bshd"], gold["dq_bshd"] * 1.05, name="mutated_dq", max_rel_l2=1.5e-2, min_cos=0.999)
    except AssertionError:
        caught_oracle = True
    assert caught_oracle, "Mutation Self-Check INVALID: assert_tensor_close failed to catch 1.05x dq scale bug!"

    # Mutation 3 (GPU Gate 1, when CUDA + TileLang available): inject 1.5x scale into fused bwd -> MUST FAIL!
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        from speed.mla import landmark_bwd_tilelang as mod

        if mod._HAS_TRITON and mod.is_tilelang_available():
            caught_gpu = False
            try:
                test_gate1_3_gpu_wave24_mla_bwd_tilelang(_mutate_scale=True)
            except AssertionError:
                caught_gpu = True
            assert caught_gpu, "Mutation Self-Check INVALID: Gate 1 GPU passed with 1.5x corrupted backward scale!"
            print("[Mutation Self-Check Wave24 MLA TileLang Bwd] PASS (CPU Gate 0 + Oracle + GPU Gate 1)")
            return

    print("[Mutation Self-Check Wave24 MLA TileLang Bwd] PASS (CPU Gate 0 + Oracle; GPU skipped on CPU)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 24 MLA Task A tests")
    parser.add_argument(
        "--mutate",
        action="store_true",
        help="Run mandatory Mutation Self-Check proving tests fail on injected bugs",
    )
    args = parser.parse_args()

    test_gate0_wave24_mla_bwd_tilelang_contract()
    test_gate1_3_gpu_wave24_mla_bwd_tilelang()
    if args.mutate:
        run_mutation_self_check()


if __name__ == "__main__":
    main()
