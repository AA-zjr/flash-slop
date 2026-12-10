"""Gate 0 (CPU/Contract) + Gate 1/3 (CUDA/Triton) anti-cheating tests for Fused Chunked Linear CE."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
GATE_TMPL_DIR = REPO_ROOT / ".agents" / "skills" / "gpu-test-authoring" / "resources"
if GATE_TMPL_DIR.is_dir() and str(GATE_TMPL_DIR) not in sys.path:
    sys.path.insert(0, str(GATE_TMPL_DIR))

from gate_templates import (  # noqa: E402
    assert_all_finite,
    assert_fwd_bwd_parity,
    capture_kernel_ledger,
    poison_cuda_allocator,
)
from speed.loss.backends import (  # noqa: E402
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE,
    FUSED_CHUNKED_CE_CHUNK_SIZE,
    USE_CUT_CE,
    USE_FUSED_CHUNKED_CE,
    resolve_default_fused_chunked_ce_chunk_size,
    validate_loss_backend_config,
)
from speed.loss.fused_chunked_ce import (  # noqa: E402
    TRITON_AVAILABLE,
    fused_chunked_linear_cross_entropy,
    fused_chunked_main_mtp_combined_linear_cross_entropy,
    get_fused_chunked_ce_stats,
)
from speed.loss.linear_ce import (  # noqa: E402
    compute_lm_loss_eager,
    compute_main_mtp_cutce_eager,
    get_cutce_stats,
    get_loss_backend_state,
    reset_loss_backend_state,
)


def _golden_fp32_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    reduction: str,
    grad_out: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Independent FP32 PyTorch reference (zero code shared with fused_chunked_ce)."""
    valid = (targets != ignore_index) & (targets >= 0) & (targets < weight.size(0))
    h_ref = hidden.detach().float()
    # Replace NaNs on ignored rows only in reference input so FP32 F.linear matches
    # the dense-ignore contract (ignored rows contribute zero loss & zero dW).
    h_clean = torch.where(valid.unsqueeze(-1), h_ref, torch.zeros_like(h_ref))
    h_clean = h_clean.detach().requires_grad_(hidden.requires_grad)
    w_ref = weight.detach().float().requires_grad_(weight.requires_grad)

    logits = F.linear(h_clean.reshape(-1, h_clean.size(-1)), w_ref)
    t_flat = targets.reshape(-1).long()
    safe_t = torch.where(valid.reshape(-1), t_flat, torch.zeros_like(t_flat))
    per_tok = F.cross_entropy(logits, safe_t, reduction="none")
    per_tok = torch.where(valid.reshape(-1), per_tok, torch.zeros_like(per_tok))

    if reduction == "none":
        loss = per_tok.reshape(targets.shape)
    elif reduction == "sum":
        loss = per_tok.sum()
    elif reduction == "mean":
        denom = valid.sum().clamp_min(1).to(per_tok.dtype)
        loss = per_tok.sum() / denom
    else:
        raise ValueError(reduction)

    if hidden.requires_grad or weight.requires_grad:
        if grad_out is None:
            loss.backward()
        else:
            loss.backward(grad_out.float())
    return {
        "loss": loss.detach(),
        "dh": h_clean.grad.detach() if (hidden.requires_grad and h_clean.grad is not None) else None,
        "dw": w_ref.grad.detach() if (weight.requires_grad and w_ref.grad is not None) else None,
    }


def _run_fused_and_compare(
    *,
    device: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    D: int,
    V: int,
    chunk_size: int,
    reduction: str,
    ignore_index: int = -1,
    ignore_frac: float = 0.15,
    poison_ignored_nan: bool = False,
    all_ignored: bool = False,
    req_h: bool = True,
    req_w: bool = True,
    grad_scale: float = 1.0,
    require_triton: bool = False,
) -> None:
    torch.manual_seed(1234)
    h = torch.randn(*shape, D, device=device, dtype=dtype)
    w = (torch.randn(V, D, device=device, dtype=torch.float32) * 0.02).to(dtype)

    probs = 1.0 / (torch.arange(V, device=device, dtype=torch.float32) + 5.0)
    probs = probs / probs.sum()
    N = 1
    for s in shape:
        N *= s
    t = torch.multinomial(probs, N, replacement=True).reshape(shape)
    if all_ignored:
        t.fill_(ignore_index)
    elif ignore_frac > 0:
        mask = torch.rand(shape, device=device) < ignore_frac
        if mask.all():
            mask.view(-1)[0] = False
        t[mask] = ignore_index

    if poison_ignored_nan:
        ign = t == ignore_index
        if ign.any():
            h[ign] = float("nan")

    grad_out = None
    if reduction == "none":
        grad_out = torch.randn(shape, device=device, dtype=torch.float32) * grad_scale
    elif grad_scale != 1.0:
        grad_out = torch.tensor(grad_scale, device=device, dtype=torch.float32)

    h_ref_in = h.detach().clone().requires_grad_(req_h)
    w_ref_in = w.detach().clone().requires_grad_(req_w)
    ref = _golden_fp32_ce(
        h_ref_in, w_ref_in, t, ignore_index=ignore_index, reduction=reduction, grad_out=grad_out
    )

    if device == "cuda":
        poison_cuda_allocator(device=device, num_chunks=4, chunk_mb=4)

    h_act = h.detach().clone().requires_grad_(req_h)
    w_act = w.detach().clone().requires_grad_(req_w)
    loss_act = fused_chunked_linear_cross_entropy(
        h_act,
        w_act,
        t,
        ignore_index=ignore_index,
        reduction=reduction,
        chunk_size=chunk_size,
        require_triton=require_triton,
    )
    if req_h or req_w:
        if grad_out is None:
            loss_act.backward()
        else:
            loss_act.backward(grad_out)

    actual = {
        "loss": loss_act.detach(),
        "dh": h_act.grad.detach() if (req_h and h_act.grad is not None) else None,
        "dw": w_act.grad.detach() if (req_w and w_act.grad is not None) else None,
    }
    assert_all_finite(actual.items())

    # Tight tolerances matched to dtype precision (never inflated)
    if dtype == torch.float32:
        max_rel_l2, min_cos = 1e-4, 0.999999
    elif dtype == torch.float16:
        max_rel_l2, min_cos = 5e-3, 0.9998
    else:  # bfloat16
        max_rel_l2, min_cos = 1.5e-2, 0.9995

    assert_fwd_bwd_parity(actual, ref, max_rel_l2=max_rel_l2, min_cosine=min_cos)
    if req_h:
        assert h_act.grad is not None and h_act.grad.dtype == dtype
    if req_w:
        assert w_act.grad is not None and w_act.grad.dtype == dtype


def test_gate0_static_contract_and_fail_closed() -> None:
    assert USE_FUSED_CHUNKED_CE is True
    assert FUSED_CHUNKED_CE_CHUNK_SIZE >= 1

    # Single-registry check across bootstrap.py and config.py
    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text()
    cfg_src = (REPO_ROOT / "speed" / "model" / "config.py").read_text()
    assert '"LOSS_BACKEND": "fused_chunked" if fp8_default_on else "cut"' in boot_src
    assert '"CUTCE_DENSE_IGNORE": "auto"' in boot_src
    assert '"CUTCE_FILTER_EPS": "auto"' in boot_src
    assert '"FUSED_CHUNKED_CE_CHUNK_SIZE": "auto"' in boot_src
    assert '"FUSED_CHUNKED_CE_REQUIRE_TRITON": "1"' in boot_src
    assert '"FUSED_CHUNKED_CE_FP8": "auto"' in boot_src
    assert '"FUSED_CHUNKED_CE_REQUIRE_FP8": "0"' in boot_src
    overrides_src = boot_src.split("caller_overrides = {")[1]
    for ov in ("LOSS_BACKEND", "FUSED_CHUNKED_CE_FP8", "FUSED_CHUNKED_CE_REQUIRE_FP8"):
        assert f'"{ov}"' in overrides_src, f"Missing {ov} in caller_overrides"
    assert '"LOSS_BACKEND", "fused_chunked" if fp8_enabled else "cut"' in cfg_src
    if (REPO_ROOT / "speed" / "overlays" / "cutce" / "cut_cross_entropy" / "__init__.py").is_file():
        if TRITON_AVAILABLE:
            assert USE_CUT_CE is True, "Bundled Apple CutCE overlay failed to load"
            assert CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE is True, "Bundled dense_ignore adapter missing"

    # Adaptive chunk_size resolver matrix across real GPU VRAM envelopes (BF16 & FP8)
    _GiB = 1 << 30
    assert resolve_default_fused_chunked_ce_chunk_size("auto", vocab_size=65536, total_vram_bytes=16 * _GiB) == 1024
    assert resolve_default_fused_chunked_ce_chunk_size("auto", vocab_size=65536, total_vram_bytes=22 * _GiB) == 4096
    assert resolve_default_fused_chunked_ce_chunk_size("auto", vocab_size=65536, total_vram_bytes=32 * _GiB) == 4096
    assert resolve_default_fused_chunked_ce_chunk_size("auto", vocab_size=65536, total_vram_bytes=80 * _GiB) == 4096
    assert resolve_default_fused_chunked_ce_chunk_size("auto", vocab_size=131072, total_vram_bytes=80 * _GiB) == 2048
    assert resolve_default_fused_chunked_ce_chunk_size("auto", vocab_size=65536, total_vram_bytes=44 * _GiB, fp8_mode="hybrid") == 2048
    assert resolve_default_fused_chunked_ce_chunk_size("auto", vocab_size=65536, total_vram_bytes=44 * _GiB, fp8_mode="full") == 2048
    assert resolve_default_fused_chunked_ce_chunk_size("auto", vocab_size=131072, total_vram_bytes=44 * _GiB, fp8_mode="hybrid") == 1024
    assert resolve_default_fused_chunked_ce_chunk_size("2048", vocab_size=65536, total_vram_bytes=16 * _GiB) == 2048
    try:
        resolve_default_fused_chunked_ce_chunk_size("0")
        raise AssertionError("chunk_size=0 should have raised")
    except RuntimeError:
        pass
    from speed.loss.fused_chunked_ce import resolve_fp8_ce_mode

    assert resolve_fp8_ce_mode("auto", fp8_runtime_active=False) == "0"
    assert resolve_fp8_ce_mode("auto", fp8_runtime_active=True) == "hybrid"
    assert resolve_fp8_ce_mode("full", fp8_runtime_active=False) == "full"
    assert resolve_fp8_ce_mode("0", fp8_runtime_active=True) == "0"
    try:
        resolve_fp8_ce_mode("invalid_mode")
        raise AssertionError("resolve_fp8_ce_mode accepted invalid mode")
    except RuntimeError:
        pass

    for valid_name in ("auto", "fused_chunked", "cut", "liger", "chunked"):
        validate_loss_backend_config(valid_name)
    try:
        validate_loss_backend_config("bogus_backend")
        raise AssertionError("validate_loss_backend_config accepted bogus backend")
    except RuntimeError:
        pass

    # Fail-closed require_triton=True on CPU must raise RuntimeError (no silent fallback)
    h = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, 32, dtype=torch.bfloat16, requires_grad=True)
    t = torch.randint(0, 64, (8,))
    try:
        fused_chunked_linear_cross_entropy(h, w, t, chunk_size=4, require_triton=True)
        raise AssertionError("require_triton=True did not fail closed on CPU")
    except RuntimeError as exc:
        assert "FUSED_CHUNKED_CE_REQUIRE_TRITON=1" in str(exc)
    try:
        fused_chunked_linear_cross_entropy(
            h, w, t, chunk_size=16, require_triton=False, fp8_mode="hybrid", require_fp8=True
        )
        raise AssertionError("require_fp8=True did not fail closed on CPU")
    except RuntimeError as exc:
        assert "FUSED_CHUNKED_CE_REQUIRE_FP8=1" in str(exc)
    print("[PASS] test_gate0_static_contract_and_fail_closed")


def test_gate0_cpu_parity_matrix() -> None:
    get_fused_chunked_ce_stats(reset=True)
    # Cover reductions, dtypes, non-divisible chunk/vocab sizes, dirty NaN ignored rows,
    # all-ignored batch, MTP grad_scale=0.1, grad_scale=0.0, frozen weight, frozen hidden, no_grad.
    cases = [
        dict(dtype=torch.float32, shape=(137,), D=48, V=311, chunk_size=32, reduction="mean"),
        dict(dtype=torch.bfloat16, shape=(2, 73), D=64, V=311, chunk_size=32, reduction="mean", poison_ignored_nan=True),
        dict(dtype=torch.bfloat16, shape=(137,), D=64, V=513, chunk_size=32, reduction="sum", ignore_index=-100),
        dict(dtype=torch.bfloat16, shape=(2, 65), D=64, V=257, chunk_size=32, reduction="none", grad_scale=0.25, poison_ignored_nan=True),
        dict(dtype=torch.float16, shape=(160,), D=64, V=512, chunk_size=32, reduction="mean", grad_scale=0.1),
        dict(dtype=torch.bfloat16, shape=(64,), D=64, V=256, chunk_size=32, reduction="mean", all_ignored=True, poison_ignored_nan=True),
        dict(dtype=torch.bfloat16, shape=(64,), D=64, V=256, chunk_size=32, reduction="mean", grad_scale=0.0),
        dict(dtype=torch.bfloat16, shape=(64,), D=64, V=256, chunk_size=32, reduction="mean", req_h=True, req_w=False),
        dict(dtype=torch.bfloat16, shape=(64,), D=64, V=256, chunk_size=32, reduction="mean", req_h=False, req_w=True),
    ]
    for cfg in cases:
        _run_fused_and_compare(device="cpu", **cfg)

    # Also verify no_grad eval path
    with torch.no_grad():
        h = torch.randn(32, 48, dtype=torch.bfloat16)
        w = (torch.randn(128, 48) * 0.02).to(torch.bfloat16)
        t = torch.randint(0, 128, (32,))
        loss = fused_chunked_linear_cross_entropy(h, w, t, chunk_size=16)
        ref = F.cross_entropy(F.linear(h.float(), w.float()), t)
        assert (loss - ref).abs().item() < 2e-2

    stats = get_fused_chunked_ce_stats()
    assert stats["torch_fallback_hits"] > 0
    assert stats["last_fallback_reason"].startswith("non_cuda_device:") or stats["last_fallback_reason"].startswith("triton_unavailable:")
    print(f"[PASS] test_gate0_cpu_parity_matrix ({len(cases)} dirty cases + no_grad, stats={stats})")


def test_gate0_linear_ce_and_main_mtp_integration() -> None:
    torch.manual_seed(7)
    D, V = 64, 257
    lm_head = nn.Linear(D, V, bias=False, dtype=torch.bfloat16)
    nn.init.normal_(lm_head.weight, std=0.02)
    mock_model = SimpleNamespace(
        lm_head=lm_head,
        config=SimpleNamespace(lm_head_chunk_size=32, loss_sanity_max=50.0),
    )
    h_main = torch.randn(2, 45, D, dtype=torch.bfloat16, requires_grad=True)
    y_main = torch.randint(0, V, (2, 45))
    y_main[:, :5] = -1
    h_mtp = torch.randn(2, 44, D, dtype=torch.bfloat16, requires_grad=True)
    y_mtp = torch.randint(0, V, (2, 44))
    y_mtp[:, -4:] = -1

    # Golden reference for main + 0.1 * mtp
    hm_r = h_main.detach().float().requires_grad_(True)
    ht_r = h_mtp.detach().float().requires_grad_(True)
    w_r = lm_head.weight.detach().float().requires_grad_(True)
    l_main_r = F.cross_entropy(F.linear(hm_r.reshape(-1, D), w_r), y_main.reshape(-1), ignore_index=-1)
    l_mtp_r = F.cross_entropy(F.linear(ht_r.reshape(-1, D), w_r), y_mtp.reshape(-1), ignore_index=-1)
    (l_main_r + 0.1 * l_mtp_r).backward()

    reset_loss_backend_state()
    l_main, l_mtp = compute_main_mtp_cutce_eager(
        mock_model,
        h_main,
        y_main,
        h_mtp,
        y_mtp,
        loss_backend="fused_chunked",
        ignore_index=-1,
    )
    (l_main + 0.1 * l_mtp).backward()

    st = get_loss_backend_state()
    assert st["validated"] is True and st["active"] == "fused_chunked"
    assert_fwd_bwd_parity(
        {"l_main": l_main, "l_mtp": l_mtp, "dhm": h_main.grad, "dht": h_mtp.grad, "dw": lm_head.weight.grad},
        {"l_main": l_main_r, "l_mtp": l_mtp_r, "dhm": hm_r.grad, "dht": ht_r.grad, "dw": w_r.grad},
        max_rel_l2=1.5e-2,
        min_cosine=0.9995,
    )

    # Also test shared-dw combined Main+MTP fast path (asymmetric valid counts + non-unit loss_weight + edge masks)
    for _case_name, w_mtp, grad_mul, mask_all_main, mask_all_mtp in (
        ("asymmetric_normal", 0.1, 7.5, False, False),
        ("weight_zero", 0.0, 2.0, False, False),
        ("all_mtp_ignored", 0.35, 3.0, False, True),
        ("all_main_ignored", 0.35, 3.0, True, False),
    ):
        ym_c = y_main.clone()
        yt_c = y_mtp.clone()
        if mask_all_main:
            ym_c.fill_(-1)
        if mask_all_mtp:
            yt_c.fill_(-1)
        hm_r2 = h_main.detach().float().requires_grad_(True)
        ht_r2 = h_mtp.detach().float().requires_grad_(True)
        w_r2 = lm_head.weight.detach().float().requires_grad_(True)
        l1_r2 = (
            torch.zeros((), dtype=torch.float32)
            if mask_all_main
            else F.cross_entropy(F.linear(hm_r2.reshape(-1, D), w_r2), ym_c.reshape(-1), ignore_index=-1)
        )
        l2_r2 = (
            torch.zeros((), dtype=torch.float32)
            if mask_all_mtp
            else F.cross_entropy(F.linear(ht_r2.reshape(-1, D), w_r2), yt_c.reshape(-1), ignore_index=-1)
        )
        ((l1_r2 + w_mtp * l2_r2) * grad_mul).backward()

        hm_c = h_main.detach().clone().requires_grad_(True)
        ht_c = h_mtp.detach().clone().requires_grad_(True)
        w_c = lm_head.weight.detach().clone().requires_grad_(True)
        get_fused_chunked_ce_stats(reset=True)
        comb, l1_d, l2_d = fused_chunked_main_mtp_combined_linear_cross_entropy(
            hm_c, ym_c, ht_c, yt_c, w_c,
            mtp_loss_weight=w_mtp, ignore_index=-1, chunk_size=24, require_triton=False,
        )
        (comb * grad_mul).backward()
        assert get_fused_chunked_ce_stats()["main_mtp_shared_dw_hits"] == 1
        assert_fwd_bwd_parity(
            {"comb": comb, "l1": l1_d, "l2": l2_d, "dhm": hm_c.grad, "dht": ht_c.grad, "dw": w_c.grad},
            {
                "comb": l1_r2 + w_mtp * l2_r2,
                "l1": l1_r2,
                "l2": l2_r2,
                "dhm": hm_r2.grad if hm_r2.grad is not None else torch.zeros_like(hm_r2),
                "dht": ht_r2.grad if ht_r2.grad is not None else torch.zeros_like(ht_r2),
                "dw": w_r2.grad if w_r2.grad is not None else torch.zeros_like(w_r2),
            },
            max_rel_l2=1.5e-2,
            min_cosine=0.9995,
        )

    # Also test compute_lm_loss_eager with loss_backend="auto"
    reset_loss_backend_state()
    h_main.grad = None
    lm_head.zero_grad(set_to_none=True)
    l_auto = compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="auto", ignore_index=-1)
    l_auto.backward()
    assert get_loss_backend_state()["active"] == "fused_chunked"
    print("[PASS] test_gate0_linear_ce_and_main_mtp_integration")


def test_gate1_and_gate3_cuda_triton() -> None:
    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        print("[SKIP] test_gate1_and_gate3_cuda_triton (requires CUDA + Triton)")
        return

    get_fused_chunked_ce_stats(reset=True)
    # Test both SINGLE_TILE (V=513 <= 4096) and multi-tile streaming online softmax (V=5003, V=65536)
    gpu_cases = [
        dict(dtype=torch.bfloat16, shape=(2, 73), D=128, V=513, chunk_size=64, reduction="mean", poison_ignored_nan=True),
        dict(dtype=torch.bfloat16, shape=(300,), D=128, V=5003, chunk_size=128, reduction="mean", poison_ignored_nan=True),
        dict(dtype=torch.bfloat16, shape=(300,), D=128, V=5003, chunk_size=128, reduction="sum", ignore_index=-100),
        dict(dtype=torch.bfloat16, shape=(2, 95), D=128, V=5003, chunk_size=64, reduction="none", grad_scale=0.1, poison_ignored_nan=True),
        dict(dtype=torch.float16, shape=(256,), D=128, V=5003, chunk_size=128, reduction="mean", grad_scale=0.1),
        dict(dtype=torch.bfloat16, shape=(128,), D=128, V=5003, chunk_size=64, reduction="mean", all_ignored=True, poison_ignored_nan=True),
    ]
    for cfg in gpu_cases:
        _run_fused_and_compare(device="cuda", require_triton=True, **cfg)

    stats = get_fused_chunked_ce_stats()
    assert stats["triton_fwd_bwd_hits"] > 0
    assert stats["triton_bwd_lse_hits"] > 0
    assert stats["torch_fallback_hits"] == 0, f"Unexpected fallback on CUDA: {stats}"

    # Gate 1 + Gate 3 for P0-2 shared-dw Main+MTP combined CE on CUDA (BF16)
    torch.manual_seed(99)
    h1_g = (torch.randn(192, 128, device="cuda") * 0.25).to(torch.bfloat16).detach().requires_grad_(True)
    h2_g = (torch.randn(180, 128, device="cuda") * 0.25).to(torch.bfloat16).detach().requires_grad_(True)
    w_g = (torch.randn(5003, 128, device="cuda") * 0.05).to(torch.bfloat16).detach().requires_grad_(True)
    t1_g = torch.randint(0, 5003, (192,), device="cuda")
    t2_g = torch.randint(0, 5003, (180,), device="cuda")
    t1_g[:25] = -1
    t2_g[-40:] = -1
    # Golden FP32 reference
    h1_r = h1_g.detach().float().requires_grad_(True)
    h2_r = h2_g.detach().float().requires_grad_(True)
    w_r = w_g.detach().float().requires_grad_(True)
    l1_r = F.cross_entropy(F.linear(h1_r, w_r), t1_g, ignore_index=-1)
    l2_r = F.cross_entropy(F.linear(h2_r, w_r), t2_g, ignore_index=-1)
    ((l1_r + 0.1 * l2_r) * 5.0).backward()

    get_fused_chunked_ce_stats(reset=True)
    comb_g, l1_gd, l2_gd = fused_chunked_main_mtp_combined_linear_cross_entropy(
        h1_g, t1_g, h2_g, t2_g, w_g, mtp_loss_weight=0.1, ignore_index=-1, chunk_size=64, require_triton=True
    )
    (comb_g * 5.0).backward()
    st_comb = get_fused_chunked_ce_stats()
    assert st_comb["main_mtp_shared_dw_hits"] == 1 and st_comb["torch_fallback_hits"] == 0, st_comb
    assert_fwd_bwd_parity(
        {"comb": comb_g, "l1": l1_gd, "l2": l2_gd, "dh1": h1_g.grad, "dh2": h2_g.grad, "dw": w_g.grad},
        {"comb": l1_r + 0.1 * l2_r, "l1": l1_r, "l2": l2_r, "dh1": h1_r.grad, "dh2": h2_r.grad, "dw": w_r.grad},
        max_rel_l2=1.5e-2,
        min_cosine=0.9995,
    )

    def _one_comb_step():
        h1_g.grad = h2_g.grad = w_g.grad = None
        c_out, _, _ = fused_chunked_main_mtp_combined_linear_cross_entropy(
            h1_g, t1_g, h2_g, t2_g, w_g, mtp_loss_weight=0.1, ignore_index=-1, chunk_size=64, require_triton=True
        )
        c_out.backward()

    comb_ledger = capture_kernel_ledger(_one_comb_step)
    comb_ledger.assert_contains("_fused_ce_inplace_kernel", min_count=6)
    assert comb_ledger.count_matching("_combine_scaled_dw_inplace_kernel") == 0, (
        "Shared-dw combined Main+MTP CE must not launch _combine_scaled_dw_inplace_kernel"
    )

    # Gate 3: Production shape V=65536, D=1280, N=2048 kernel ledger + peak VRAM delta check
    h = torch.randn(2048, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(65536, 1280, device="cuda") * 0.02).to(torch.bfloat16).requires_grad_(True)
    t = torch.randint(0, 65536, (2048,), device="cuda")
    t[::16] = -1

    # Warmup compile
    fused_chunked_linear_cross_entropy(h, w, t, chunk_size=1024, require_triton=True).backward()
    h.grad = None
    w.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    def _one_step():
        h.grad = None
        w.grad = None
        fused_chunked_linear_cross_entropy(h, w, t, chunk_size=1024, require_triton=True).backward()

    ledger = capture_kernel_ledger(_one_step)
    peak_delta_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
    ledger.assert_contains("_fused_ce_inplace_kernel", min_count=2)
    assert ledger.count_matching("_cce_backward_kernel") == 0
    assert peak_delta_mib < 400.0, f"Peak VRAM delta too high: {peak_delta_mib:.1f} MiB"
    print(
        f"[PASS] test_gate1_and_gate3_cuda_triton "
        f"(stats={stats}, launches={ledger.total_launches}, peak_delta={peak_delta_mib:.1f} MiB)"
    )


def test_gate1_and_gate3_cuda_apple_cutce() -> None:
    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        print("[SKIP] test_gate1_and_gate3_cuda_apple_cutce (requires CUDA + Triton)")
        return
    assert USE_CUT_CE is True, "Apple CutCE overlay must be available on CUDA + Triton"
    assert CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE is True, "Bundled dense_ignore CutCE missing"

    torch.manual_seed(123)
    D, V = 128, 5003
    lm_head = nn.Linear(D, V, bias=False, device="cuda", dtype=torch.bfloat16)
    nn.init.normal_(lm_head.weight, std=0.05)
    mock_model = SimpleNamespace(
        lm_head=lm_head,
        config=SimpleNamespace(lm_head_chunk_size=64, loss_sanity_max=50.0),
    )

    h_main = (torch.randn(2, 97, D, device="cuda") * 0.25).to(torch.bfloat16)
    y_main = torch.randint(0, V, (2, 97), device="cuda")
    y_main[:, :11] = -1
    h_main[:, :11, :] = float("nan")  # Dirty NaN on ignored rows must not poison grads
    h_main = h_main.detach().requires_grad_(True)

    h_mtp = (torch.randn(2, 96, D, device="cuda") * 0.25).to(torch.bfloat16)
    y_mtp = torch.randint(0, V, (2, 96), device="cuda")
    y_mtp[:, -17:] = -1
    h_mtp[:, -17:, :] = float("nan")
    h_mtp = h_mtp.detach().requires_grad_(True)

    # Golden FP32 reference (with ignored rows zeroed so NaN*0 cannot occur)
    hm_r = torch.where((y_main != -1).unsqueeze(-1), h_main.detach().float(), 0.0).detach().requires_grad_(True)
    ht_r = torch.where((y_mtp != -1).unsqueeze(-1), h_mtp.detach().float(), 0.0).detach().requires_grad_(True)
    w_r = lm_head.weight.detach().float().requires_grad_(True)
    l_main_r = F.cross_entropy(F.linear(hm_r.reshape(-1, D), w_r), y_main.reshape(-1), ignore_index=-1)
    l_mtp_r = F.cross_entropy(F.linear(ht_r.reshape(-1, D), w_r), y_mtp.reshape(-1), ignore_index=-1)
    ((l_main_r + 0.3 * l_mtp_r) * 4.0).backward()

    # Test single-head + Main+MTP combined through compute_lm_loss_eager & compute_main_mtp_cutce_eager
    reset_loss_backend_state()
    get_cutce_stats(reset=True)
    lm_head.zero_grad(set_to_none=True)
    l_single = compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="cut", ignore_index=-1)
    l_single.backward()
    assert torch.isfinite(l_single) and torch.isfinite(h_main.grad).all() and torch.isfinite(lm_head.weight.grad).all()
    assert (l_single.float() - l_main_r).abs().item() < 2e-2

    h_main.grad = None
    h_mtp.grad = None
    lm_head.zero_grad(set_to_none=True)
    comb, l1_d, l2_d = compute_main_mtp_cutce_eager(
        mock_model,
        h_main,
        y_main,
        h_mtp,
        y_mtp,
        loss_backend="cut",
        ignore_index=-1,
        mtp_loss_weight=0.3,
    )
    (comb * 4.0).backward()
    st_lb = get_loss_backend_state()
    assert st_lb["validated"] is True and st_lb["active"] == "cut", st_lb
    cst = get_cutce_stats()
    assert cst["single_hits"] == 1 and cst["main_mtp_hits"] == 1 and cst["dense_ignore_hits"] == 2 and cst["fallback_hits"] == 0, cst
    assert_fwd_bwd_parity(
        {"comb": comb, "l1": l1_d, "l2": l2_d, "dhm": h_main.grad, "dht": h_mtp.grad, "dw": lm_head.weight.grad},
        {"comb": l_main_r + 0.3 * l_mtp_r, "l1": l_main_r, "l2": l_mtp_r, "dhm": hm_r.grad, "dht": ht_r.grad, "dw": w_r.grad},
        max_rel_l2=2.5e-2,
        min_cosine=0.999,
    )

    # Gate 3: Production shape V=65536, D=1280, N=2048 zero-logits peak VRAM check
    lm_big = nn.Linear(1280, 65536, bias=False, device="cuda", dtype=torch.bfloat16)
    nn.init.normal_(lm_big.weight, std=0.02)
    big_model = SimpleNamespace(lm_head=lm_big, config=SimpleNamespace(lm_head_chunk_size=512, loss_sanity_max=50.0))
    h_big = torch.randn(2048, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    t_big = torch.randint(0, 65536, (2048,), device="cuda")
    t_big[::16] = -1
    # Warmup
    compute_lm_loss_eager(big_model, h_big, t_big, loss_backend="cut", ignore_index=-1).backward()
    h_big.grad = None
    lm_big.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    def _one_cutce():
        h_big.grad = None
        lm_big.zero_grad(set_to_none=True)
        compute_lm_loss_eager(big_model, h_big, t_big, loss_backend="cut", ignore_index=-1).backward()

    ledger = capture_kernel_ledger(_one_cutce)
    peak_delta_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
    ledger.assert_contains("_cce_lse_forward_kernel", min_count=1)
    ledger.assert_contains("_cce_backward_kernel", min_count=1)
    # Bundled CutCE accumulates dC in FP32 (320 MiB at V=65536, D=1280) + BF16 w.grad (160 MiB)
    # + dE (~20 MiB) = ~500 MiB fixed wrt N (zero [N, V] logits materialization).
    assert peak_delta_mib < 540.0, f"Apple CutCE peak VRAM delta too high: {peak_delta_mib:.1f} MiB"
    print(
        f"[PASS] test_gate1_and_gate3_cuda_apple_cutce "
        f"(stats={cst}, launches={ledger.total_launches}, peak_delta={peak_delta_mib:.1f} MiB)"
    )


def test_gate1_gpu_fp8_chunked_ce_parity_and_zero_spill() -> None:
    from speed.fp8.runtime import USE_TE
    from speed.loss.fused_chunked_ce import _TE_FP8_CE_ERROR, _TE_FP8_CE_OK

    if not torch.cuda.is_available() or not TRITON_AVAILABLE or not USE_TE:
        print("[SKIP] CUDA + Triton + TE required for test_gate1_gpu_fp8_chunked_ce_parity_and_zero_spill")
        return
    assert _TE_FP8_CE_OK, f"TE is installed but FP8 CE helpers failed to import: {_TE_FP8_CE_ERROR}"
    if torch.cuda.get_device_capability(0) < (8, 9):
        print("[SKIP] SM8.9+ required for FP8 fused_chunked_ce")
        return

    import colab_profile_gdn2_landmark as prof_mod

    dev = "cuda"
    D, V = 256, 2048
    N1, N2 = 1041, 1039  # Non-16-aligned token counts covering padded tail chunks (e.g. MTP N2=16127)
    torch.manual_seed(2026)

    for tag, w_std in (("normal", 0.05), ("spiky", 0.45)):
        h1 = (torch.randn(N1, D, device=dev) * 0.6).to(torch.bfloat16)
        h2 = (torch.randn(N2, D, device=dev) * 0.6).to(torch.bfloat16)
        w = (torch.randn(V, D, device=dev) * w_std).to(torch.bfloat16)
        y1 = torch.randint(0, V, (N1,), device=dev)
        y2 = torch.randint(0, V, (N2,), device=dev)
        y1[:79] = -1
        y2[-97:] = -1
        h1[:79] = float("nan")
        h2[-97:] = float("nan")

        hm_r = torch.where((y1 != -1).unsqueeze(-1), h1.detach().float(), 0.0).detach().requires_grad_(True)
        ht_r = torch.where((y2 != -1).unsqueeze(-1), h2.detach().float(), 0.0).detach().requires_grad_(True)
        w_r = w.detach().float().requires_grad_(True)
        l1_r = F.cross_entropy(F.linear(hm_r, w_r), y1, ignore_index=-1)
        l2_r = F.cross_entropy(F.linear(ht_r, w_r), y2, ignore_index=-1)
        ((l1_r + 0.1 * l2_r) * 16.0).backward()

        for fp8_m in ("hybrid", "full"):
            poison_cuda_allocator()
            get_fused_chunked_ce_stats(reset=True)
            h1_t = h1.detach().requires_grad_(True)
            h2_t = h2.detach().requires_grad_(True)
            w_t = w.detach().requires_grad_(True)
            comb, l1_d, l2_d = fused_chunked_main_mtp_combined_linear_cross_entropy(
                h1_t,
                y1,
                h2_t,
                y2,
                w_t,
                mtp_loss_weight=0.1,
                ignore_index=-1,
                chunk_size=512,
                require_triton=True,
                fp8_mode=fp8_m,
                require_fp8=True,
            )
            (comb * 16.0).backward()
            st = get_fused_chunked_ce_stats()
            exp_key = "fp8_hybrid_hits" if fp8_m == "hybrid" else "fp8_full_hits"
            assert st[exp_key] == 1 and st["fp8_fallback_hits"] == 0, f"{tag}/{fp8_m} bad stats: {st}"
            assert_all_finite(
                {"comb": comb, "l1": l1_d, "l2": l2_d, "dh1": h1_t.grad, "dh2": h2_t.grad, "dw": w_t.grad}.items()
            )

            if fp8_m == "hybrid":
                assert abs(float(l1_d.item() - l1_r.item())) < 2e-3, f"hybrid l1 drift: {l1_d.item()} vs {l1_r.item()}"
                assert abs(float(l2_d.item() - l2_r.item())) < 2e-3, f"hybrid l2 drift: {l2_d.item()} vs {l2_r.item()}"
                max_rel, min_cos = 4.5e-2, 0.9985
            else:
                assert abs(float(l1_d.item() - l1_r.item())) < 5e-2, f"full l1 drift: {l1_d.item()} vs {l1_r.item()}"
                assert abs(float(l2_d.item() - l2_r.item())) < 5e-2, f"full l2 drift: {l2_d.item()} vs {l2_r.item()}"
                max_rel, min_cos = 7.5e-2, 0.996
            assert_fwd_bwd_parity(
                {"dh1": h1_t.grad, "dh2": h2_t.grad, "dw": w_t.grad},
                {"dh1": hm_r.grad, "dh2": ht_r.grad, "dw": w_r.grad},
                max_rel_l2=max_rel,
                min_cosine=min_cos,
            )

    # Edge case: all-ignored MTP head + single-head hybrid FP8 CE
    y2_all_ign = torch.full((64,), -1, device=dev, dtype=torch.long)
    h2_ign = torch.full((64, D), float("nan"), device=dev, dtype=torch.bfloat16, requires_grad=True)
    h1_s = torch.randn(128, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y1_s = torch.randint(0, V, (128,), device=dev)
    w_s = (torch.randn(V, D, device=dev) * 0.05).to(torch.bfloat16).requires_grad_(True)
    comb_ign, l1_ign, l2_ign = fused_chunked_main_mtp_combined_linear_cross_entropy(
        h1_s, y1_s, h2_ign, y2_all_ign, w_s, mtp_loss_weight=0.1, ignore_index=-1, chunk_size=64, fp8_mode="hybrid", require_fp8=True
    )
    comb_ign.backward()
    assert float(l2_ign.item()) == 0.0 and torch.isfinite(comb_ign) and torch.isfinite(h2_ign.grad).all()
    assert h2_ign.grad.abs().max().item() == 0.0

    # Fail-closed require_fp8=True when V is not 16-aligned
    raised_unaligned = False
    try:
        fused_chunked_linear_cross_entropy(
            torch.randn(32, 64, device=dev, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(311, 64, device=dev, dtype=torch.bfloat16, requires_grad=True),
            torch.randint(0, 311, (32,), device=dev),
            chunk_size=16,
            fp8_mode="hybrid",
            require_fp8=True,
        )
    except RuntimeError as exc:
        assert "FUSED_CHUNKED_CE_REQUIRE_FP8=1" in str(exc)
        raised_unaligned = True
    assert raised_unaligned, "Expected fail-closed error for unaligned V=311 with require_fp8=True"

    # Zero-spill Triton kernel audit
    props = torch.cuda.get_device_properties(0)
    gpu_spec = prof_mod._lookup_gpu_spec(
        props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
    )
    rows = prof_mod.inspect_triton_kernels(gpu_spec)
    req_syms = {
        "_fused_ce_lse_loss_kernel",
        "_fused_ce_dlogits_e5m2_col_kernel",
        "_fused_ce_mask_quant_e4m3_kernel",
    }
    found = {}
    for row in rows:
        sym = row.get("symbol", "")
        if sym in req_syms:
            spills = int(row.get("n_spills", 0))
            local_ops = int(row.get("ptx_local_ops", 0))
            assert spills == 0 and local_ops == 0, f"Spill/local ops in FP8 CE kernel {sym}: {row}"
            found[sym] = int(row.get("n_regs", -1))
    assert set(found.keys()) == req_syms, f"Missing FP8 CE kernels in Triton cache: {found}"
    print(f"[PASS] test_gate1_gpu_fp8_chunked_ce_parity_and_zero_spill (0 spills, regs={found})")


if __name__ == "__main__":
    test_gate0_static_contract_and_fail_closed()
    test_gate0_cpu_parity_matrix()
    test_gate0_linear_ce_and_main_mtp_integration()
    test_gate1_and_gate3_cuda_triton()
    test_gate1_and_gate3_cuda_apple_cutce()
    test_gate1_gpu_fp8_chunked_ce_parity_and_zero_spill()
    print("ALL TESTS PASSED")
