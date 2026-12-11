"""Wave 24 MLA Task B Gate 0 (CPU) + Gate 1/3 (GPU) test suite for fused remote landmark top-M router.

Covers:
1. Gate 0 (CPU, zero GPU required):
   - Fail-closed env validators (``MLA_FUSED_REMOTE_ROUTER``, ``MLA_REQUIRE_FUSED_REMOTE_ROUTER``).
   - ``MLA_REQUIRE_FUSED_REMOTE_ROUTER=1`` fail-closed ``RuntimeError`` on CPU.
   - Exact stats keys ``{"fused_topk_hits", "fallback_hits", "last_fallback_reason"}`` & reset.
   - Capability checks across all eligibility boundaries (ndim, dtype, contiguity, top_m, NR, CUDA, Triton).
   - CPU PyTorch fallback parity on single-chunk and multi-chunk (``len == 2``) inputs.
2. Gate 1 (GPU, skipped cleanly without CUDA):
   - Bit-exact ``torch.equal`` parity on BOTH ``routes32`` (sorted descending, lowest-index tie-break)
     and ``active_mask`` vs ``torch.topk(..., sorted=True)`` across
     ``NR in (32, 64, 256, 512, 768, 1024, 1536, 2048)`` and ``top_m in (16, 32, 64)``.
   - Multi-chunk ``len(scores_chunks) == 2`` (even & uneven query chunks, zero-copy direct write).
   - Exact-tie inputs (all-zeros, plateau ties across warp boundaries, alternating pairs) verified
     bit-exact against deterministic lowest-index reference (``torch.sort(..., stable=True)``) and
     bit-exact gathered values vs ``torch.topk(..., sorted=True).values``.
   - ``-1e30`` / ``-inf`` / sparse-finite-plus-``-inf`` / signed-zero edge cases.
   - ``poison_cuda_allocator()`` NaN poisoning before fused runs.
   - Strict ``MLA_REQUIRE_FUSED_REMOTE_ROUTER=1`` with ``fused_topk_hits > 0`` and ``fallback_hits == 0``.
3. Gate 3 (GPU, skipped cleanly without CUDA):
   - ``torch.profiler`` launch count assertion (``<= 2`` launches fused vs ``>= 8`` launches for
     ``torch.topk`` + cast/active-mask baseline at production ``(1, 20, 256, 768), top_m=32``).
   - PTX 0-spill & register ceiling audit (``ptx_local_ops == 0``, ``n_spills == 0``, ``n_regs <= 64``).
4. ``--mutate`` Mutation Self-Check CLI hook proving Gate 0 and Gate 1/3 tests actually fail
   when bugs or silent fallbacks are injected.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import speed.mla.remote_router_triton as router_mod
from speed.mla.remote_router_triton import (
    can_use_fused_remote_topk,
    get_mla_remote_router_stats,
    launch_fused_remote_topk_and_active_mask,
    record_mla_remote_router_fallback,
    validate_mla_remote_router_env,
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


def poison_cuda_allocator(
    device: torch.device | str = "cuda",
    num_chunks: int = 8,
    chunk_mb: int = 16,
) -> None:
    """Fill and release CUDA allocator blocks with NaN to expose unmasked reads."""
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


def _golden_topk_and_active_mask(
    scores_chunks: list[torch.Tensor],
    *,
    top_m: int,
    num_remote_blocks: int,
    use_stable_sort: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Golden reference for remote top-M routing and active-block bitmap.

    For distinct-value scores, ``torch.topk(..., sorted=True)`` and
    ``torch.sort(..., descending=True, stable=True)`` are identical.
    For exact-tie scores, ``stable=True`` enforces deterministic lowest-index tie-breaking.
    """
    first = scores_chunks[0]
    B, H = first.size(0), first.size(1)
    if use_stable_sort:
        chunks_idx = [
            torch.sort(sc, dim=-1, descending=True, stable=True).indices[..., :top_m]
            for sc in scores_chunks
        ]
    else:
        chunks_idx = [
            torch.topk(sc, k=top_m, dim=-1, largest=True, sorted=True).indices
            for sc in scores_chunks
        ]
    ids64 = chunks_idx[0] if len(chunks_idx) == 1 else torch.cat(chunks_idx, dim=2)
    routes32 = ids64.to(dtype=torch.int32).contiguous()
    active_mask = torch.zeros((B * H, num_remote_blocks), device=first.device, dtype=torch.uint8)
    active_mask.scatter_(1, ids64.reshape(B * H, -1), 1)
    return routes32, active_mask


def _make_distinct_scores(
    B: int,
    H: int,
    QN: int,
    NR: int,
    *,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Create FP32 score rows with strictly unique values per row (zero ties)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    # Random permutation scaled to FP32 guarantees zero ties in every row.
    perm = torch.stack(
        [torch.randperm(NR, generator=g, dtype=torch.int32) for _ in range(B * H * QN)],
        dim=0,
    ).reshape(B, H, QN, NR)
    # Shift/scale into realistic dot-product score range while preserving strict uniqueness.
    scores = (perm.to(torch.float32) - (NR * 0.5)) * 0.03125
    return scores.to(device=device).contiguous()


def _assert_descending_lowest_index_ties(scores: torch.Tensor, routes32: torch.Tensor) -> None:
    """Verify every row of routes32 is sorted descending with strictly ascending indices on ties."""
    gathered = torch.gather(scores, -1, routes32.to(torch.int64))
    # Descending values
    assert bool((gathered[..., :-1] >= gathered[..., 1:]).all().item()), (
        "routes32 gathered values are not sorted descending"
    )
    # Strictly ascending index wherever adjacent gathered values are equal
    eq_adj = gathered[..., :-1] == gathered[..., 1:]
    if bool(eq_adj.any().item()):
        idx_lt = routes32[..., :-1] < routes32[..., 1:]
        assert bool(idx_lt[eq_adj].all().item()), (
            "Tie-breaking violated deterministic lowest-index ordering"
        )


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


def _audit_triton_kernel_ptx(kernel_obj: Any, name: str, max_regs: int = 64) -> dict[str, int]:
    """Audit compiled Triton kernel cache entries for 0 local spills and REG <= max_regs."""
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
        assert n_spills == 0, f"{name}: n_spills={n_spills} != 0"
        n_regs = getattr(compiled, "n_regs", None)
        if n_regs is None and meta is not None:
            n_regs = getattr(meta, "n_regs", 0)
        n_regs = int(n_regs or 0)
        max_seen_regs = max(max_seen_regs, n_regs)
        assert 0 < n_regs <= max_regs, f"{name}: n_regs={n_regs} outside (0, {max_regs}]"
    return {
        "entries": len(entries),
        "max_regs": max_seen_regs,
        "max_spills": max_seen_spills,
        "max_local_ops": max_local_ops,
    }


def test_gate0_cpu_env_fail_closed_and_stats() -> None:
    """Gate 0 (CPU-only): env validators, fail-closed REQUIRE=1 on CPU, stats reset, fallback parity."""
    # 1. Exact stats keys & reset behavior
    router_mod.get_mla_remote_router_stats(reset=True)
    st0 = router_mod.get_mla_remote_router_stats()
    assert list(st0.keys()) == ["fused_topk_hits", "fallback_hits", "last_fallback_reason"], (
        f"Unexpected stats keys: {st0}"
    )
    assert st0 == {"fused_topk_hits": 0, "fallback_hits": 0, "last_fallback_reason": None}, st0

    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": None, "MLA_REQUIRE_FUSED_REMOTE_ROUTER": None}):
        router_mod.record_mla_remote_router_fallback("unit_test_reason")
        st1 = router_mod.get_mla_remote_router_stats(reset=True)
        assert st1 == {
            "fused_topk_hits": 0,
            "fallback_hits": 1,
            "last_fallback_reason": "unit_test_reason",
        }, st1
        st2 = router_mod.get_mla_remote_router_stats()
        assert st2 == {"fused_topk_hits": 0, "fallback_hits": 0, "last_fallback_reason": None}, st2

    # 2. Env validator defaults & valid combinations
    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": None, "MLA_REQUIRE_FUSED_REMOTE_ROUTER": None}):
        assert router_mod.validate_mla_remote_router_env() == ("auto", False)

    for mode in ("auto", "0", "1"):
        with _temp_env({"MLA_FUSED_REMOTE_ROUTER": mode, "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "0"}):
            assert router_mod.validate_mla_remote_router_env() == (mode, False)

    for mode in ("auto", "1"):
        with _temp_env({"MLA_FUSED_REMOTE_ROUTER": mode, "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
            assert router_mod.validate_mla_remote_router_env() == (mode, True)

    # Invalid env values must raise ValueError
    for bad_key, bad_val in (
        ("MLA_FUSED_REMOTE_ROUTER", "yes"),
        ("MLA_FUSED_REMOTE_ROUTER", "2"),
        ("MLA_FUSED_REMOTE_ROUTER", ""),
        ("MLA_REQUIRE_FUSED_REMOTE_ROUTER", "auto"),
        ("MLA_REQUIRE_FUSED_REMOTE_ROUTER", "true"),
        ("MLA_REQUIRE_FUSED_REMOTE_ROUTER", "2"),
    ):
        with _temp_env({bad_key: bad_val}):
            raised_val = False
            try:
                router_mod.validate_mla_remote_router_env()
            except ValueError:
                raised_val = True
            assert raised_val, f"Expected ValueError for {bad_key}={bad_val!r}"

    # Conflicting REQUIRE=1 + ROUTER=0 must raise RuntimeError
    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "0", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
        raised_conflict = False
        try:
            router_mod.validate_mla_remote_router_env()
        except RuntimeError as exc:
            assert "MLA_REQUIRE_FUSED_REMOTE_ROUTER=1" in str(exc)
            raised_conflict = True
        assert raised_conflict, "Expected RuntimeError for REQUIRE=1 + ROUTER=0 conflict"

    # 3. Capability checks on CPU (REQUIRE=0)
    cpu_scores = torch.randn((1, 4, 8, 64), dtype=torch.float32)
    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "0", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "0"}):
        ok, reason = router_mod.can_use_fused_remote_topk(cpu_scores, top_m=16)
        assert (ok, reason) == (False, "disabled_by_env"), (ok, reason)

    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "auto", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "0"}):
        ok, reason = router_mod.can_use_fused_remote_topk(cpu_scores, top_m=16)
        assert not ok and reason == "non_cuda:cpu", (ok, reason)

        ok, reason = router_mod.can_use_fused_remote_topk(cpu_scores.to(torch.bfloat16), top_m=16)
        assert not ok and reason.startswith("unsupported_dtype:"), (ok, reason)

        ok, reason = router_mod.can_use_fused_remote_topk(cpu_scores.reshape(4, 8, 64), top_m=16)
        assert not ok and reason == "unsupported_ndim:3", (ok, reason)

        ok, reason = router_mod.can_use_fused_remote_topk(cpu_scores.transpose(2, 3), top_m=16)
        assert not ok and reason.startswith("non_contiguous"), (ok, reason)

        ok, reason = router_mod.can_use_fused_remote_topk(cpu_scores, top_m=8)
        assert not ok and reason == "unsupported_top_m:8", (ok, reason)

        ok, reason = router_mod.can_use_fused_remote_topk(torch.randn((1, 4, 8, 2049)), top_m=16)
        assert not ok and reason.startswith("unsupported_nr:2049"), (ok, reason)

        ok, reason = router_mod.can_use_fused_remote_topk(torch.randn((1, 4, 8, 32)), top_m=64)
        assert not ok and reason.startswith("unsupported_nr:32"), (ok, reason)

        ok, reason = router_mod.can_use_fused_remote_topk(torch.empty((1, 4, 0, 64)), top_m=16)
        assert not ok and reason.startswith("empty_scores_shape:"), (ok, reason)

    # 4. Fail-closed MLA_REQUIRE_FUSED_REMOTE_ROUTER=1 on CPU MUST raise RuntimeError
    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "auto", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
        for label, fn in (
            ("can_use_fused_remote_topk", lambda: router_mod.can_use_fused_remote_topk(cpu_scores, top_m=16)),
            (
                "launch_fused_remote_topk_and_active_mask",
                lambda: router_mod.launch_fused_remote_topk_and_active_mask(
                    [cpu_scores], top_m=16, num_remote_blocks=64
                ),
            ),
            (
                "record_mla_remote_router_fallback",
                lambda: router_mod.record_mla_remote_router_fallback("forced_cpu_bypass"),
            ),
        ):
            raised_req = False
            try:
                fn()
            except RuntimeError as exc:
                assert "MLA_REQUIRE_FUSED_REMOTE_ROUTER=1" in str(exc), str(exc)
                raised_req = True
            assert raised_req, f"{label} failed to raise RuntimeError under MLA_REQUIRE_FUSED_REMOTE_ROUTER=1 on CPU"

    # 5. CPU fallback functional parity (single-chunk and multi-chunk len==2)
    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "auto", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "0"}):
        router_mod.get_mla_remote_router_stats(reset=True)
        c0 = _make_distinct_scores(2, 4, 7, 128, device=torch.device("cpu"), seed=2401)
        c1 = _make_distinct_scores(2, 4, 5, 128, device=torch.device("cpu"), seed=2402)
        for chunks in ([c0], [c0, c1]):
            routes32, active_mask = router_mod.launch_fused_remote_topk_and_active_mask(
                chunks, top_m=32, num_remote_blocks=128
            )
            ref_routes32, ref_active_mask = _golden_topk_and_active_mask(
                chunks, top_m=32, num_remote_blocks=128, use_stable_sort=False
            )
            assert routes32.dtype == torch.int32 and routes32.is_contiguous()
            assert active_mask.dtype == torch.uint8 and active_mask.is_contiguous()
            assert torch.equal(routes32, ref_routes32), "CPU fallback routes32 mismatch"
            assert torch.equal(active_mask, ref_active_mask), "CPU fallback active_mask mismatch"
        st_cpu = router_mod.get_mla_remote_router_stats(reset=True)
        assert st_cpu["fused_topk_hits"] == 0 and st_cpu["fallback_hits"] == 2, st_cpu
        assert st_cpu["last_fallback_reason"] == "non_cuda:cpu", st_cpu

    # 6. Malformed input contract errors (ValueError)
    for bad_call in (
        lambda: router_mod.launch_fused_remote_topk_and_active_mask([], top_m=16, num_remote_blocks=64),
        lambda: router_mod.launch_fused_remote_topk_and_active_mask([cpu_scores], top_m=16, num_remote_blocks=32),
        lambda: router_mod.launch_fused_remote_topk_and_active_mask([cpu_scores], top_m=0, num_remote_blocks=64),
        lambda: router_mod.launch_fused_remote_topk_and_active_mask(
            [cpu_scores, torch.randn((1, 3, 8, 64))], top_m=16, num_remote_blocks=64
        ),
    ):
        raised_bad = False
        try:
            bad_call()
        except ValueError:
            raised_bad = True
        assert raised_bad, "Expected ValueError for malformed scores_chunks call"

    print("[Gate 0 Wave24 MLA Router CPU] PASS: env validators, REQUIRE=1 fail-closed, stats reset, fallback parity")


def test_gate1_gpu_bit_exact_parity_and_edge_cases() -> None:
    """Gate 1 (GPU): bit-exact routes32 & active_mask parity across NR, top_m, multi-chunk, ties, -inf."""
    if not torch.cuda.is_available():
        print("[Gate 1 Wave24 MLA Router GPU] SKIP (no CUDA)")
        return
    if not router_mod._HAS_TRITON:
        print("[Gate 1 Wave24 MLA Router GPU] SKIP (no Triton)")
        return

    device = torch.device("cuda")
    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "1", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
        router_mod.get_mla_remote_router_stats(reset=True)
        expected_hits = 0

        # 1. Sweep NR x top_m with strictly distinct scores -> bit-exact torch.equal vs torch.topk(..., sorted=True)
        nr_list = (32, 64, 256, 512, 768, 1024, 1536, 2048)
        top_m_list = (16, 32, 64)
        for idx, nr in enumerate(nr_list):
            for top_m in top_m_list:
                if top_m > nr:
                    continue
                poison_cuda_allocator(device, num_chunks=2, chunk_mb=4)
                B, H, QN = 1, 20 if nr in (256, 768) else 4, 64 if nr in (256, 768) else 16
                scores = _make_distinct_scores(B, H, QN, nr, device=device, seed=24100 + idx * 100 + top_m)
                ok, reason = router_mod.can_use_fused_remote_topk(scores, top_m=top_m)
                assert ok and reason == "ok", f"Ineligible for NR={nr}, top_m={top_m}: {reason}"

                routes32, active_mask = router_mod.launch_fused_remote_topk_and_active_mask(
                    [scores], top_m=top_m, num_remote_blocks=nr
                )
                expected_hits += 1
                ref_routes32, ref_active_mask = _golden_topk_and_active_mask(
                    [scores], top_m=top_m, num_remote_blocks=nr, use_stable_sort=False
                )
                assert routes32.dtype == torch.int32 and routes32.is_contiguous()
                assert active_mask.dtype == torch.uint8 and active_mask.is_contiguous()
                assert tuple(routes32.shape) == (B, H, QN, top_m)
                assert tuple(active_mask.shape) == (B * H, nr)
                assert torch.equal(routes32, ref_routes32), (
                    f"routes32 mismatch at NR={nr}, top_m={top_m}"
                )
                assert torch.equal(active_mask, ref_active_mask), (
                    f"active_mask mismatch at NR={nr}, top_m={top_m}"
                )

        # 2. Multi-chunk len(scores_chunks) == 2 (even & uneven query chunks, B=2)
        for nr, top_m, qn0, qn1 in ((256, 32, 64, 64), (768, 32, 96, 160), (1536, 64, 37, 27)):
            poison_cuda_allocator(device, num_chunks=2, chunk_mb=4)
            c0 = _make_distinct_scores(2, 4, qn0, nr, device=device, seed=24500 + nr)
            c1 = _make_distinct_scores(2, 4, qn1, nr, device=device, seed=24600 + nr)
            routes32, active_mask = router_mod.launch_fused_remote_topk_and_active_mask(
                [c0, c1], top_m=top_m, num_remote_blocks=nr
            )
            expected_hits += 1
            ref_routes32, ref_active_mask = _golden_topk_and_active_mask(
                [c0, c1], top_m=top_m, num_remote_blocks=nr, use_stable_sort=False
            )
            assert tuple(routes32.shape) == (2, 4, qn0 + qn1, top_m)
            assert torch.equal(routes32, ref_routes32), f"Multi-chunk routes32 mismatch NR={nr}"
            assert torch.equal(active_mask, ref_active_mask), f"Multi-chunk active_mask mismatch NR={nr}"

        # 3. Exact-tie inputs (deterministic lowest-index tie-break across warp boundaries)
        for nr, top_m in ((64, 16), (256, 32), (768, 32), (1536, 64)):
            poison_cuda_allocator(device, num_chunks=2, chunk_mb=4)
            B, H, QN = 1, 4, 8
            # Row 0: all zeros; Row 1: 4-level repeated plateau; Row 2: boundary ties (0, nr-1, mid);
            # Rows 3..7: quantized random ints in [-3, 3] with heavy ties.
            g = torch.Generator(device="cpu").manual_seed(24700 + nr)
            tie_scores = torch.randint(-3, 4, (B, H, QN, nr), generator=g).to(torch.float32)
            tie_scores[:, :, 0, :] = 0.0
            tie_scores[:, :, 1, :] = torch.arange(nr, dtype=torch.float32) % 4
            tie_scores[:, :, 2, :] = -1.0
            tie_scores[:, :, 2, 0] = 5.0
            tie_scores[:, :, 2, nr // 2] = 5.0
            tie_scores[:, :, 2, nr - 1] = 5.0
            tie_scores = tie_scores.to(device=device).contiguous()

            routes32, active_mask = router_mod.launch_fused_remote_topk_and_active_mask(
                [tie_scores], top_m=top_m, num_remote_blocks=nr
            )
            expected_hits += 1
            ref_routes32, ref_active_mask = _golden_topk_and_active_mask(
                [tie_scores], top_m=top_m, num_remote_blocks=nr, use_stable_sort=True
            )
            assert torch.equal(routes32, ref_routes32), f"Exact-tie routes32 mismatch NR={nr}, top_m={top_m}"
            assert torch.equal(active_mask, ref_active_mask), f"Exact-tie active_mask mismatch NR={nr}, top_m={top_m}"
            _assert_descending_lowest_index_ties(tie_scores, routes32)
            # Also verify gathered values match torch.topk(..., sorted=True).values bit-exact
            got_vals = torch.gather(tie_scores, -1, routes32.to(torch.int64))
            ref_vals = torch.topk(tie_scores, k=top_m, dim=-1, largest=True, sorted=True).values
            assert torch.equal(got_vals, ref_vals), f"Exact-tie gathered values mismatch NR={nr}"

        # 4. -1e30 / -inf / sparse-finite-plus--inf / signed-zero edge cases
        for nr, top_m in ((32, 16), (256, 32), (1024, 64), (1536, 32)):
            poison_cuda_allocator(device, num_chunks=2, chunk_mb=4)
            B, H, QN = 1, 2, 6
            edge = torch.full((B, H, QN, nr), float("-inf"), device=device, dtype=torch.float32)
            # Row 0: all -inf
            # Row 1: all -1e30
            edge[:, :, 1, :] = -1e30
            # Row 2: only 5 finite entries (< top_m), rest -inf (transitions into -inf tie-break mid-loop!)
            edge[:, :, 2, nr - 1] = -1e30
            edge[:, :, 2, nr - 3] = 2.5
            edge[:, :, 2, 7] = 2.5
            edge[:, :, 2, 0] = -100.0
            edge[:, :, 2, nr // 2] = 10.0
            # Row 3: mix of +inf, -0.0, +0.0, -1e30, -inf
            edge[:, :, 3, 2] = float("inf")
            edge[:, :, 3, nr - 2] = float("inf")
            edge[:, :, 3, 5] = -0.0
            edge[:, :, 3, 6] = 0.0
            edge[:, :, 3, 9] = -1e30
            # Row 4: all -1e30 except 3 entries at -inf
            edge[:, :, 4, :] = -1e30
            edge[:, :, 4, :3] = float("-inf")
            # Row 5: strictly decreasing negative values down to -1e30
            edge[:, :, 5, :] = -torch.arange(nr, device=device, dtype=torch.float32) * 1e20

            routes32, active_mask = router_mod.launch_fused_remote_topk_and_active_mask(
                [edge], top_m=top_m, num_remote_blocks=nr
            )
            expected_hits += 1
            ref_routes32, ref_active_mask = _golden_topk_and_active_mask(
                [edge], top_m=top_m, num_remote_blocks=nr, use_stable_sort=True
            )
            assert bool(((routes32 >= 0) & (routes32 < nr)).all().item()), "Out-of-bounds route index!"
            assert torch.equal(routes32, ref_routes32), f"-inf/-1e30 routes32 mismatch NR={nr}, top_m={top_m}"
            assert torch.equal(active_mask, ref_active_mask), f"-inf/-1e30 active_mask mismatch NR={nr}, top_m={top_m}"
            # Verify all top_m indices per row are unique (no duplicate picks on -inf!)
            for bh_i in range(B * H):
                for q_i in range(QN):
                    row_ids = routes32.reshape(B * H, QN, top_m)[bh_i, q_i].tolist()
                    assert len(set(row_ids)) == top_m, f"Duplicate route indices in -inf row {q_i}: {row_ids}"

        st = router_mod.get_mla_remote_router_stats(reset=True)
        assert st["fused_topk_hits"] == expected_hits, f"Expected {expected_hits} hits, got {st}"
        assert st["fallback_hits"] == 0 and st["last_fallback_reason"] is None, st

    # 5. GPU ineligible fallback (REQUIRE=0) and fail-closed (REQUIRE=1)
    bad_nr = torch.randn((1, 2, 4, 2049), device=device, dtype=torch.float32)
    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "auto", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "0"}):
        router_mod.get_mla_remote_router_stats(reset=True)
        r32, am = router_mod.launch_fused_remote_topk_and_active_mask([bad_nr], top_m=16, num_remote_blocks=2049)
        assert tuple(r32.shape) == (1, 2, 4, 16) and tuple(am.shape) == (2, 2049)
        st_fb = router_mod.get_mla_remote_router_stats(reset=True)
        assert st_fb["fused_topk_hits"] == 0 and st_fb["fallback_hits"] == 1, st_fb
        assert str(st_fb["last_fallback_reason"]).startswith("unsupported_nr:2049"), st_fb

    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "1", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
        raised_gpu = False
        try:
            router_mod.launch_fused_remote_topk_and_active_mask([bad_nr], top_m=16, num_remote_blocks=2049)
        except RuntimeError as exc:
            assert "MLA_REQUIRE_FUSED_REMOTE_ROUTER=1" in str(exc)
            raised_gpu = True
        assert raised_gpu, "MLA_REQUIRE_FUSED_REMOTE_ROUTER=1 failed to fail closed on NR=2049"

    print(
        f"[Gate 1 Wave24 MLA Router GPU] PASS: {expected_hits} fused runs (0 fallbacks) across "
        f"NR={nr_list}, top_m={top_m_list}, multi-chunk, exact ties, -1e30/-inf, allocator NaN poison"
    )


def test_gate3_gpu_launch_count_and_ptx_zero_spills() -> None:
    """Gate 3 (GPU): torch.profiler launch count (<= 2 vs >= 8) and 0-spill / REG <= 64 PTX audit."""
    if not torch.cuda.is_available():
        print("[Gate 3 Wave24 MLA Router GPU] SKIP (no CUDA)")
        return
    if not router_mod._HAS_TRITON:
        print("[Gate 3 Wave24 MLA Router GPU] SKIP (no Triton)")
        return

    from speed.mla.fused_pipeline import _mla_cast_routes_and_mark_active_kernel
    import triton

    device = torch.device("cuda")
    B, H, QN, NR, TOP_M = 1, 20, 256, 768, 32
    scores = _make_distinct_scores(B, H, QN, NR, device=device, seed=24900)

    def _baseline_topk_and_cast():
        ids64 = torch.topk(scores, k=TOP_M, dim=-1, largest=True, sorted=True).indices.contiguous()
        routes32 = torch.empty_like(ids64, dtype=torch.int32)
        active_mask = torch.zeros((B * H, NR), device=device, dtype=torch.uint8)
        n_elems = ids64.numel()
        _mla_cast_routes_and_mark_active_kernel[(triton.cdiv(n_elems, 256),)](
            ids64,
            routes32,
            active_mask,
            n_elems,
            QN,
            NR,
            TOPM=TOP_M,
            BLOCK=256,
            num_warps=4,
        )
        return routes32, active_mask

    def _fused_router():
        return router_mod.launch_fused_remote_topk_and_active_mask(
            [scores], top_m=TOP_M, num_remote_blocks=NR
        )

    def _profile_cuda_launches(fn) -> tuple[int, dict[str, int]]:
        fn()  # warmup / JIT compile
        torch.cuda.synchronize(device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize(device)
        by_name: dict[str, int] = {}
        total = 0
        for evt in prof.key_averages():
            if getattr(evt, "device_type", None) == torch.autograd.DeviceType.CUDA and evt.count > 0:
                by_name[evt.key] = by_name.get(evt.key, 0) + int(evt.count)
                total += int(evt.count)
        return total, by_name

    with _temp_env({"MLA_FUSED_REMOTE_ROUTER": "1", "MLA_REQUIRE_FUSED_REMOTE_ROUTER": "1"}):
        router_mod.get_mla_remote_router_stats(reset=True)
        # Ensure representative BLOCK_N=1024 (4 warps) and BLOCK_N=2048 (8 warps) + TOPM=16/32/64 are compiled
        for audit_nr, audit_topm in ((768, 32), (1024, 64), (1536, 32), (2048, 64), (256, 16)):
            s_tmp = _make_distinct_scores(1, 2, 4, audit_nr, device=device, seed=24910 + audit_nr + audit_topm)
            router_mod.launch_fused_remote_topk_and_active_mask(
                [s_tmp], top_m=audit_topm, num_remote_blocks=audit_nr
            )

        base_launches, base_ledger = _profile_cuda_launches(_baseline_topk_and_cast)
        fused_launches, fused_ledger = _profile_cuda_launches(_fused_router)

        st = router_mod.get_mla_remote_router_stats(reset=True)
        assert st["fused_topk_hits"] > 0 and st["fallback_hits"] == 0, st

        assert fused_launches <= 2, (
            f"Expected <= 2 CUDA launches for fused router, got {fused_launches}: {fused_ledger}"
        )
        assert base_launches >= 8, (
            f"Expected >= 8 CUDA launches for torch.topk + cast baseline, got {base_launches}: {base_ledger}"
        )
        fused_kernel_hits = sum(
            c for k, c in fused_ledger.items() if "_mla_topk_routes_and_active_mask_kernel" in k
        )
        assert fused_kernel_hits == 1, (
            f"Expected 1 launch of _mla_topk_routes_and_active_mask_kernel, got {fused_kernel_hits}: {fused_ledger}"
        )
        leaked_topk = sum(
            c
            for k, c in fused_ledger.items()
            if "_mla_topk_routes_and_active_mask_kernel" not in k
            and any(tok in k.lower() for tok in ("topk", "radixsort", "bitonic"))
        )
        assert leaked_topk == 0, f"Unexpected torch.topk kernels in fused trace: {fused_ledger}"

        ptx_audit = _audit_triton_kernel_ptx(
            router_mod._mla_topk_routes_and_active_mask_kernel,
            "_mla_topk_routes_and_active_mask_kernel",
            max_regs=64,
        )

    print(
        f"[Gate 3 Wave24 MLA Router GPU] PASS: launches {base_launches} -> {fused_launches}, "
        f"ptx_audit={ptx_audit}"
    )


def run_mutation_self_check() -> None:
    """Mutation Self-Check: inject deliberate 1-line bugs and verify tests MUST fail."""
    # --- CPU Mutation 1: disable MLA_REQUIRE_FUSED_REMOTE_ROUTER=1 fail-closed check ---
    orig_validate = router_mod.validate_mla_remote_router_env

    def _mutated_validate_ignore_require() -> tuple[str, bool]:
        mode, _ = orig_validate()
        return mode, False  # Deliberate bug: silently drop require_fused!

    caught_cpu_require = False
    try:
        router_mod.validate_mla_remote_router_env = _mutated_validate_ignore_require
        try:
            test_gate0_cpu_env_fail_closed_and_stats()
        except AssertionError:
            caught_cpu_require = True
    finally:
        router_mod.validate_mla_remote_router_env = orig_validate
    assert caught_cpu_require, "Mutation Self-Check FAILED: Gate 0 did not catch dropped REQUIRE=1!"

    # --- CPU Mutation 2: corrupt 1 rank in routes32 output ---
    orig_launch = router_mod.launch_fused_remote_topk_and_active_mask

    def _mutated_launch_swap_ranks(scores_chunks, *, top_m, num_remote_blocks):
        routes32, active_mask = orig_launch(
            scores_chunks, top_m=top_m, num_remote_blocks=num_remote_blocks
        )
        routes32 = routes32.clone()
        r0 = routes32[..., 0].clone()
        routes32[..., 0] = routes32[..., 1]
        routes32[..., 1] = r0
        return routes32, active_mask

    caught_cpu_swap = False
    try:
        router_mod.launch_fused_remote_topk_and_active_mask = _mutated_launch_swap_ranks
        try:
            test_gate0_cpu_env_fail_closed_and_stats()
        except AssertionError:
            caught_cpu_swap = True
    finally:
        router_mod.launch_fused_remote_topk_and_active_mask = orig_launch
    assert caught_cpu_swap, "Mutation Self-Check FAILED: Gate 0 did not catch swapped route ranks!"

    # --- GPU Mutations (when CUDA + Triton available) ---
    gpu_mutations_checked = 0
    if torch.cuda.is_available() and router_mod._HAS_TRITON:
        # GPU Mutation 1: swap top-2 route ranks on GPU
        caught_gpu_swap = False
        try:
            router_mod.launch_fused_remote_topk_and_active_mask = _mutated_launch_swap_ranks
            try:
                test_gate1_gpu_bit_exact_parity_and_edge_cases()
            except AssertionError:
                caught_gpu_swap = True
        finally:
            router_mod.launch_fused_remote_topk_and_active_mask = orig_launch
        assert caught_gpu_swap, "Mutation Self-Check FAILED: Gate 1 GPU did not catch swapped route ranks!"
        gpu_mutations_checked += 1

        # GPU Mutation 2: drop 1 active_mask bit
        def _mutated_launch_drop_active_bit(scores_chunks, *, top_m, num_remote_blocks):
            routes32, active_mask = orig_launch(
                scores_chunks, top_m=top_m, num_remote_blocks=num_remote_blocks
            )
            active_mask = active_mask.clone()
            first_idx = int(routes32[0, 0, 0, 0].item())
            active_mask[0, first_idx] = 0
            return routes32, active_mask

        caught_gpu_mask = False
        try:
            router_mod.launch_fused_remote_topk_and_active_mask = _mutated_launch_drop_active_bit
            try:
                test_gate1_gpu_bit_exact_parity_and_edge_cases()
            except AssertionError:
                caught_gpu_mask = True
        finally:
            router_mod.launch_fused_remote_topk_and_active_mask = orig_launch
        assert caught_gpu_mask, "Mutation Self-Check FAILED: Gate 1 GPU did not catch dropped active_mask bit!"
        gpu_mutations_checked += 1

        # GPU Mutation 3: silent fallback bypass to torch.topk
        orig_can_use = router_mod.can_use_fused_remote_topk

        def _mutated_silent_bypass(scores, *, top_m):
            return False, "mutated_silent_bypass"

        caught_gpu_bypass = False
        try:
            router_mod.can_use_fused_remote_topk = _mutated_silent_bypass
            try:
                test_gate3_gpu_launch_count_and_ptx_zero_spills()
            except AssertionError:
                caught_gpu_bypass = True
        finally:
            router_mod.can_use_fused_remote_topk = orig_can_use
        assert caught_gpu_bypass, "Mutation Self-Check FAILED: Gate 3 GPU did not catch silent fallback bypass!"
        gpu_mutations_checked += 1

    print(
        f"[Mutation Self-Check Wave24 MLA Router] PASS: caught 2 CPU mutations + "
        f"{gpu_mutations_checked} GPU mutations"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 24 MLA Fused Remote Router Gate 0/1/3 tests")
    parser.add_argument(
        "--mutate",
        action="store_true",
        help="Run Mutation Self-Check (inject deliberate bugs and assert tests catch them) after normal tests",
    )
    args = parser.parse_args()

    test_gate0_cpu_env_fail_closed_and_stats()
    test_gate1_gpu_bit_exact_parity_and_edge_cases()
    test_gate3_gpu_launch_count_and_ptx_zero_spills()
    if args.mutate:
        run_mutation_self_check()
    print("ALL WAVE 24 MLA ROUTER TESTS PASSED")


if __name__ == "__main__":
    main()
