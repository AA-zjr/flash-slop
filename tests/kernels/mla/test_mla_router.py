"""Wave 24 MLA fused remote landmark top-M router tests (CPU contract + GPU bit-exact parity)."""

from __future__ import annotations

from contextlib import contextmanager
import os
import re
from typing import Any

import pytest
import torch

from tests.helpers import require_cuda, require_triton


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


def _make_distinct_scores(B: int, H: int, QN: int, NR: int, *, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.stack(
        [torch.randperm(NR, generator=g, dtype=torch.int32) for _ in range(B * H * QN)],
        dim=0,
    ).reshape(B, H, QN, NR)
    return ((perm.to(torch.float32) - (NR * 0.5)) * 0.03125).to(device=device).contiguous()


def _golden_topk_and_active_mask(
    scores_chunks: list[torch.Tensor],
    *,
    top_m: int,
    num_remote_blocks: int,
    use_stable_sort: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    first = scores_chunks[0]
    B, H = first.size(0), first.size(1)
    if use_stable_sort:
        chunks_idx = [torch.sort(sc, dim=-1, descending=True, stable=True).indices[..., :top_m] for sc in scores_chunks]
    else:
        chunks_idx = [torch.topk(sc, k=top_m, dim=-1, largest=True, sorted=True).indices for sc in scores_chunks]
    ids64 = chunks_idx[0] if len(chunks_idx) == 1 else torch.cat(chunks_idx, dim=2)
    routes32 = ids64.to(dtype=torch.int32).contiguous()
    active_mask = torch.zeros((B * H, num_remote_blocks), device=first.device, dtype=torch.uint8)
    active_mask.scatter_(1, ids64.reshape(B * H, -1), 1)
    return routes32, active_mask


def _iter_triton_compiled(obj: Any, _depth: int = 0):
    if obj is None or _depth > 6:
        return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_triton_compiled(v, _depth + 1)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            yield from _iter_triton_compiled(v, _depth + 1)
    elif hasattr(obj, "n_regs") or hasattr(obj, "metadata"):
        yield obj


@pytest.mark.cpu
def test_mla_router_env_fail_closed_and_cpu_fallback() -> None:
    """Validate MLA router env flags, stats reset, CPU fail-closed REQUIRE=1, and CPU fallback parity."""
    import speed.mla.remote_router_triton as router_mod

    router_mod.get_mla_remote_router_stats(reset=True)
    st0 = router_mod.get_mla_remote_router_stats()
    assert st0 == {"fused_topk_hits": 0, "fallback_hits": 0, "last_fallback_reason": None}

    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": None, "MLA_REQUIRE_FUSED_REMOTE_ROUTER": None}):
        assert router_mod.validate_mla_remote_router_env() == ("auto", False)

    for bad_key, bad_val in (
        ("MLA_FUSED_REMOTE_ROUTER", "yes"),
        ("MLA_REQUIRE_FUSED_REMOTE_ROUTER", "auto"),
    ):
        with _temp_env({bad_key: bad_val}):
            with pytest.raises(ValueError):
                router_mod.validate_mla_remote_router_env()

    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "0", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
        with pytest.raises(RuntimeError, match="MLA_REQUIRE_FUSED_REMOTE_ROUTER=1"):
            router_mod.validate_mla_remote_router_env()

    cpu_scores = torch.randn((1, 4, 8, 64), dtype=torch.float32)
    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "auto", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
        with pytest.raises(RuntimeError, match="MLA_REQUIRE_FUSED_REMOTE_ROUTER=1"):
            router_mod.launch_fused_remote_topk_and_active_mask([cpu_scores], top_m=16, num_remote_blocks=64)

    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "auto", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "0"}):
        router_mod.get_mla_remote_router_stats(reset=True)
        c0 = _make_distinct_scores(2, 4, 7, 128, device=torch.device("cpu"), seed=2401)
        c1 = _make_distinct_scores(2, 4, 5, 128, device=torch.device("cpu"), seed=2402)
        for chunks in ([c0], [c0, c1]):
            routes32, active_mask = router_mod.launch_fused_remote_topk_and_active_mask(
                chunks, top_m=32, num_remote_blocks=128
            )
            ref_r, ref_m = _golden_topk_and_active_mask(chunks, top_m=32, num_remote_blocks=128)
            assert torch.equal(routes32, ref_r)
            assert torch.equal(active_mask, ref_m)
        st = router_mod.get_mla_remote_router_stats(reset=True)
        assert st["fused_topk_hits"] == 0 and st["fallback_hits"] == 2


@pytest.mark.gpu
def test_mla_router_gpu_bit_exact_parity_ties_and_ptx_audit() -> None:
    """Verify bit-exact routes32 & active_mask on GPU across NR/top_m, multi-chunk, ties, -inf, and 0-spill PTX."""
    device = require_cuda()
    require_triton()

    import speed.mla.remote_router_triton as router_mod

    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "1", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
        router_mod.get_mla_remote_router_stats(reset=True)
        expected_hits = 0

        for idx, nr in enumerate((32, 256, 768, 1536, 2048)):
            for top_m in (16, 32, 64):
                if top_m > nr:
                    continue
                B, H, QN = 1, 8, 32
                scores = _make_distinct_scores(B, H, QN, nr, device=device, seed=24100 + idx * 100 + top_m)
                routes32, active_mask = router_mod.launch_fused_remote_topk_and_active_mask(
                    [scores], top_m=top_m, num_remote_blocks=nr
                )
                expected_hits += 1
                ref_r, ref_m = _golden_topk_and_active_mask([scores], top_m=top_m, num_remote_blocks=nr)
                assert torch.equal(routes32, ref_r), f"routes32 mismatch NR={nr}, top_m={top_m}"
                assert torch.equal(active_mask, ref_m), f"active_mask mismatch NR={nr}, top_m={top_m}"

        # Multi-chunk uneven query chunks
        c0 = _make_distinct_scores(2, 4, 37, 768, device=device, seed=24501)
        c1 = _make_distinct_scores(2, 4, 27, 768, device=device, seed=24502)
        r32, am = router_mod.launch_fused_remote_topk_and_active_mask([c0, c1], top_m=32, num_remote_blocks=768)
        expected_hits += 1
        ref_r, ref_m = _golden_topk_and_active_mask([c0, c1], top_m=32, num_remote_blocks=768)
        assert torch.equal(r32, ref_r) and torch.equal(am, ref_m)

        # Exact-tie and -inf edge cases
        g = torch.Generator(device="cpu").manual_seed(24700)
        tie_scores = torch.randint(-2, 3, (1, 4, 6, 256), generator=g).to(torch.float32)
        tie_scores[:, :, 0, :] = 0.0
        tie_scores[:, :, 1, :] = float("-inf")
        tie_scores[:, :, 2, :] = float("-inf")
        tie_scores[:, :, 2, [0, 7, 128, 255]] = torch.tensor([1.0, 2.5, 2.5, -1e30])
        tie_scores = tie_scores.to(device=device).contiguous()
        r32_t, am_t = router_mod.launch_fused_remote_topk_and_active_mask([tie_scores], top_m=32, num_remote_blocks=256)
        expected_hits += 1
        ref_rt, ref_mt = _golden_topk_and_active_mask(
            [tie_scores], top_m=32, num_remote_blocks=256, use_stable_sort=True
        )
        assert torch.equal(r32_t, ref_rt) and torch.equal(am_t, ref_mt)

        st = router_mod.get_mla_remote_router_stats(reset=True)
        assert st["fused_topk_hits"] == expected_hits and st["fallback_hits"] == 0, st

    # PTX zero-spill and REG <= 64 audit
    entries = list(_iter_triton_compiled(getattr(router_mod._mla_topk_routes_and_active_mask_kernel, "device_caches", None)))
    if not entries:
        entries = list(_iter_triton_compiled(getattr(router_mod._mla_topk_routes_and_active_mask_kernel, "cache", None)))
    assert len(entries) > 0
    for compiled in entries:
        asm = getattr(compiled, "asm", None) or {}
        if isinstance(asm, dict) and "ptx" in asm:
            ptx = asm["ptx"].decode("utf-8", errors="ignore") if isinstance(asm["ptx"], bytes) else asm["ptx"]
            assert len(re.findall(r"\b(?:ld|st)\.local\b", ptx)) == 0
        meta = getattr(compiled, "metadata", None)
        n_regs = int(getattr(compiled, "n_regs", None) or getattr(meta, "n_regs", 0) or 0)
        assert 0 < n_regs <= 64, f"n_regs={n_regs} > 64"
