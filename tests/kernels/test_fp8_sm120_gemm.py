"""Unit, contract, TE-dispatch, and GPU Gate-1/Gate-2 tests for SM120a TMA FP8 GEMM (V3)."""

from __future__ import annotations

from pathlib import Path
import re
import types

import pytest
import torch

from speed.fp8.runtime import _resolve_effective_fp8_margin
from speed.fp8.sm120_gemm import (
    FP16_MAX_FINITE,
    MODE_F32_CTRL,
    MODE_P2_K64,
    MODE_P4_K128,
    MODE_P8_K256,
    MODE_TO_KPROMO,
    TILE_128x128_BK128_S2_TMA,
    TILE_128x128_BK128_S3_TMA,
    TILE_96x128_4W_CPASYNC,
    TILE_96x128_4W_TMA,
    fp8_sm120_gemm_tn,
    fp8_sm120_gemm_tn_devscale,
    get_sm120_fp8_gemm_stats,
    parse_sm120_fp8_gemm_env,
    quantize_e4m3_per_tensor,
    required_fp8_margin_for_mode,
    reset_sm120_fp8_gemm_stats,
    select_sm120_fp8_split_k,
    select_sm120_fp8_tile,
    strict_no_overflow_cap,
)
from speed.fp8.te_compat import _dispatch_sm120_te_general_gemm

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "speed" / "src" / "fp8_sm120_gemm"


@pytest.mark.cpu
@pytest.mark.contract
def test_strict_no_overflow_cap_and_quantizer_cpu():
    # Exact representable E4M3FN caps (verified against round-to-nearest-even 31->32 hazard)
    assert strict_no_overflow_cap(32) == 44.0
    assert strict_no_overflow_cap(64) == 30.0
    assert strict_no_overflow_cap(128) == 22.0
    assert strict_no_overflow_cap(256) == 15.0

    for k_promo in (32, 64, 128, 256):
        cap = strict_no_overflow_cap(k_promo)
        assert k_promo * cap * cap <= FP16_MAX_FINITE + 1e-6
        safe_cap = strict_no_overflow_cap(k_promo, safety_factor=2.0)
        assert k_promo * safe_cap * safe_cap <= FP16_MAX_FINITE / 2.0 + 1e-6

    assert required_fp8_margin_for_mode("f32_ctrl") == 0
    assert required_fp8_margin_for_mode("p2_k64") == 4
    assert required_fp8_margin_for_mode("p4_k128") == 5
    assert required_fp8_margin_for_mode("p8_k256") == 5
    for m, kp in MODE_TO_KPROMO.items():
        req_margin = required_fp8_margin_for_mode(m)
        assert 448.0 / float(1 << req_margin) <= strict_no_overflow_cap(kp) + 1e-9

    torch.manual_seed(0)
    x = torch.randn(37, 192, dtype=torch.float32) * 3.5
    x[5, 11] = 42.0
    for k_promo in (64, 128, 256):
        cap = strict_no_overflow_cap(k_promo)
        xq, scale_inv = quantize_e4m3_per_tensor(x, max_val=cap)
        assert xq.dtype == torch.float8_e4m3fn
        assert xq.is_contiguous()
        assert float(xq.float().abs().amax().item()) <= cap + 1e-6
        x_hat = xq.float() * scale_inv
        cos = float(
            torch.dot(x.double().flatten(), x_hat.double().flatten())
            / (x.double().norm() * x_hat.double().norm())
        )
        assert cos > 0.99


@pytest.mark.cpu
@pytest.mark.contract
def test_fp8_sm120_cuda_static_safety_and_env_registry():
    cu_text = (SRC_DIR / "fp8_sm120_gemm.cu").read_text(encoding="utf-8")
    cpp_text = (SRC_DIR / "fp8_sm120_gemm.cpp").read_text(encoding="utf-8")

    assert "cudaDeviceSynchronize" not in cu_text
    assert "cudaDeviceSynchronize" not in cpp_text
    assert "extern __shared__ uint4 smem_raw_u4[];" in cu_text
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize" in cu_text
    assert "cuTensorMapEncodeTiled" in cu_text
    assert "cp.async.bulk.tensor.2d" in cu_text
    assert "fp8_gemm_tn_sm120_devscale" in cpp_text
    for m in re.finditer(r"__global__\s+([^\n{]+)", cu_text):
        assert "__launch_bounds__" in m.group(1), f"Missing __launch_bounds__: {m.group(0)}"
    assert re.search(r"reinterpret_cast<[^>]+>\s*\(\s*&", cu_text) is None

    bootstrap_text = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    for env_key in (
        "FP8_SM120_GEMM_BUILD_DIR",
        "SM120_FP8_GEMM",
        "SM120_FP8_GEMM_MODE",
        "SM120_FP8_GEMM_TILE",
        "SM120_REQUIRE_FP8_GEMM",
        "GDN2_FGBW_DOWN_PRECISION",
    ):
        assert f'"{env_key}":' in bootstrap_text, f"{env_key} missing from fixed defaults"
        assert f'"{env_key}",' in bootstrap_text, f"{env_key} missing from caller_overrides"

    # Tile & Split-K selection heuristic checks
    assert select_sm120_fp8_tile(16384, 1280, 5120) == TILE_128x128_BK128_S2_TMA
    assert select_sm120_fp8_tile(16384, 5120, 1280) == TILE_96x128_4W_TMA
    assert select_sm120_fp8_tile(16384, 1280, 2560) == TILE_96x128_4W_TMA
    assert select_sm120_fp8_tile(16384, 256, 2240) == TILE_96x128_4W_TMA
    assert select_sm120_fp8_tile(16384, 1280, 5120, tile_pref="1") == TILE_128x128_BK128_S3_TMA
    assert select_sm120_fp8_split_k(1280, 1280, 16384, tile_id=TILE_96x128_4W_TMA, sm_count=170) == 2
    assert select_sm120_fp8_split_k(2240, 256, 16384, tile_id=TILE_96x128_4W_TMA, sm_count=170) == 4
    assert select_sm120_fp8_split_k(1280, 256, 16384, tile_id=TILE_96x128_4W_TMA, sm_count=170) == 8
    assert select_sm120_fp8_split_k(576, 1280, 16384, tile_id=TILE_96x128_4W_TMA, sm_count=170) == 4
    assert select_sm120_fp8_split_k(512, 1280, 16384, tile_id=TILE_96x128_4W_TMA, sm_count=170) == 4
    assert select_sm120_fp8_split_k(5120, 1280, 16384, tile_id=TILE_96x128_4W_TMA, sm_count=170) == 1


@pytest.mark.cpu
@pytest.mark.contract
def test_sm120_fp8_env_and_margin_guard_cpu(monkeypatch):
    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_GEMM_TILE", "auto")
    monkeypatch.setenv("SM120_REQUIRE_FP8_GEMM", "0")
    monkeypatch.delenv("TE_FP8_MARGIN", raising=False)

    cfg = parse_sm120_fp8_gemm_env()
    assert cfg.enabled and cfg.allowed_layouts == ("TN", "NN", "NT")
    assert cfg.mode == MODE_P8_K256

    # Auto-raise 0 -> 5 when TE_FP8_MARGIN is unset
    dummy_cfg = types.SimpleNamespace(fp8_margin=0)
    assert _resolve_effective_fp8_margin(dummy_cfg) == 5

    # Explicit unsafe TE_FP8_MARGIN=2 under SM120_REQUIRE_FP8_GEMM=1 must fail closed
    monkeypatch.setenv("TE_FP8_MARGIN", "2")
    monkeypatch.setenv("SM120_REQUIRE_FP8_GEMM", "1")
    with pytest.raises(RuntimeError, match="requires TE DelayedScaling margin >= 5"):
        _resolve_effective_fp8_margin(types.SimpleNamespace(fp8_margin=2))

    # Invalid scope must fail closed
    monkeypatch.setenv("SM120_FP8_GEMM", "bogus_scope")
    with pytest.raises(ValueError, match="Invalid SM120_FP8_GEMM"):
        parse_sm120_fp8_gemm_env()


@pytest.mark.cpu
@pytest.mark.contract
def test_te_general_gemm_sm120_dispatcher_routing_and_fail_closed_cpu(monkeypatch):
    class _DummyDType:
        kFloat8E4M3 = "E4M3"
        kFloat8E5M2 = "E5M2"

    class _DummyTex:
        DType = _DummyDType

    class _DummyCurrentScalingQuantizer:
        pass

    class _DummyStorage:
        def __init__(self, row, col, scale_inv, fp8_dtype, quantizer=None, transpose_invalid=False):
            self._data = row
            self._transpose = col
            self._scale_inv = scale_inv
            self._fp8_dtype = fp8_dtype
            self._quantizer = quantizer
            self._transpose_invalid = transpose_invalid

    class _DummyRecipe:
        def __init__(self, margin: int, delayed_flag: bool = True):
            self.margin = margin
            self._delayed = delayed_flag

        def delayed(self) -> bool:
            return self._delayed

    raw_calls: list[str] = []
    sm120_calls: list[tuple[tuple[int, int], tuple[int, int], int, int, bool, int]] = []

    def _raw_gemm(A, B, **kwargs):
        raw_calls.append(kwargs.get("layout", "TN"))
        return (torch.zeros(1), None, None, None)

    def _fake_sm120_gemm(
        a_mat, b_mat, sa, sb, *, out=None, mode=3, tile=0, out_dtype=torch.bfloat16, accumulate=False, split_k=1
    ):
        sm120_calls.append(
            (tuple(a_mat.shape), tuple(b_mat.shape), int(mode), int(tile), bool(accumulate), int(split_k))
        )
        res = torch.zeros((a_mat.shape[0], b_mat.shape[0]), dtype=out_dtype)
        return out if out is not None else res

    def _sm120_props(_dev):
        return ((12, 0), 170)

    def _sm90_props(_dev):
        return ((9, 0), 132)

    s_one = torch.ones((1,), dtype=torch.float32)
    w_row = torch.zeros((512, 256), dtype=torch.uint8)
    w_col = torch.zeros((256, 512), dtype=torch.uint8)
    x_row = torch.zeros((1024, 256), dtype=torch.uint8)
    x_col = torch.zeros((256, 1024), dtype=torch.uint8)
    dy_row = torch.zeros((1024, 512), dtype=torch.uint8)
    dy_col = torch.zeros((512, 1024), dtype=torch.uint8)

    W = _DummyStorage(w_row, w_col, s_one, _DummyDType.kFloat8E4M3)
    X = _DummyStorage(x_row, x_col, s_one, _DummyDType.kFloat8E4M3)
    dY_e4m3 = _DummyStorage(dy_row, dy_col, s_one, _DummyDType.kFloat8E4M3)
    dY_e5m2 = _DummyStorage(dy_row, dy_col, s_one, _DummyDType.kFloat8E5M2)
    X_curr = _DummyStorage(x_row, x_col, s_one, _DummyDType.kFloat8E4M3, quantizer=_DummyCurrentScalingQuantizer())

    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_GEMM_TILE", "auto")
    monkeypatch.setenv("SM120_REQUIRE_FP8_GEMM", "1")
    reset_sm120_fp8_gemm_stats()

    # 1) TN (Fprop): out [1024, 512] = X [1024, 256] @ W [512, 256].T
    out_tn, *_ = _dispatch_sm120_te_general_gemm(
        _raw_gemm, W, X, layout="TN", out_dtype=torch.bfloat16,
        _gemm_fn=_fake_sm120_gemm, _tex_mod=_DummyTex,
        _current_scaling_cls=_DummyCurrentScalingQuantizer,
        _recipe_fn=lambda: _DummyRecipe(margin=5),
        _device_props_fn=_sm120_props,
    )
    assert tuple(out_tn.shape) == (1024, 512)
    assert sm120_calls[-1][:2] == ((1024, 256), (512, 256))

    # 2) NN (Dgrad): out [1024, 256] = dY [1024, 512] @ W.T [256, 512].T
    out_nn, *_ = _dispatch_sm120_te_general_gemm(
        _raw_gemm, W, dY_e4m3, layout="NN", grad=True, out_dtype=torch.bfloat16,
        _gemm_fn=_fake_sm120_gemm, _tex_mod=_DummyTex,
        _current_scaling_cls=_DummyCurrentScalingQuantizer,
        _recipe_fn=lambda: _DummyRecipe(margin=5),
        _device_props_fn=_sm120_props,
    )
    assert tuple(out_nn.shape) == (1024, 256)
    assert sm120_calls[-1][:2] == ((1024, 512), (256, 512))

    # 3) NT (Wgrad): out [512, 256] = dY.T [512, 1024] @ X.T [256, 1024].T
    w_grad_buf = torch.zeros((512, 256), dtype=torch.bfloat16)
    _dispatch_sm120_te_general_gemm(
        _raw_gemm, X, dY_e4m3, layout="NT", grad=True, out=w_grad_buf, accumulate=True,
        alpha=1.0, beta=1.0, out_dtype=torch.bfloat16,
        _gemm_fn=_fake_sm120_gemm, _tex_mod=_DummyTex,
        _current_scaling_cls=_DummyCurrentScalingQuantizer,
        _recipe_fn=lambda: _DummyRecipe(margin=5),
        _device_props_fn=_sm120_props,
    )
    assert sm120_calls[-1][:2] == ((512, 1024), (256, 1024))
    assert sm120_calls[-1][4] is True

    # 4) E5M2 and Float8CurrentScaling bypass cleanly without triggering SM120_REQUIRE_FP8_GEMM=1
    _dispatch_sm120_te_general_gemm(
        _raw_gemm, W, dY_e5m2, layout="NN", grad=True, out_dtype=torch.bfloat16,
        _gemm_fn=_fake_sm120_gemm, _tex_mod=_DummyTex,
        _current_scaling_cls=_DummyCurrentScalingQuantizer,
        _recipe_fn=lambda: _DummyRecipe(margin=5),
        _device_props_fn=_sm120_props,
    )
    _dispatch_sm120_te_general_gemm(
        _raw_gemm, W, X_curr, layout="TN", out_dtype=torch.bfloat16,
        _gemm_fn=_fake_sm120_gemm, _tex_mod=_DummyTex,
        _current_scaling_cls=_DummyCurrentScalingQuantizer,
        _recipe_fn=lambda: _DummyRecipe(margin=5),
        _device_props_fn=_sm120_props,
    )
    assert len(raw_calls) == 2

    # 5) Small-grid huge-K Wgrad (MLA [1280, 256, 16384] -> 28 CTAs < 170 SMs) engages Split-K=8!
    x_big_col = torch.zeros((256, 16384), dtype=torch.uint8)
    dy_big_col = torch.zeros((1280, 16384), dtype=torch.uint8)
    _dispatch_sm120_te_general_gemm(
        _raw_gemm,
        _DummyStorage(None, x_big_col, s_one, _DummyDType.kFloat8E4M3),
        _DummyStorage(None, dy_big_col, s_one, _DummyDType.kFloat8E4M3),
        layout="NT", grad=True, out_dtype=torch.bfloat16,
        _gemm_fn=_fake_sm120_gemm, _tex_mod=_DummyTex,
        _current_scaling_cls=_DummyCurrentScalingQuantizer,
        _recipe_fn=lambda: _DummyRecipe(margin=5),
        _device_props_fn=_sm120_props,
    )
    assert len(raw_calls) == 2
    assert sm120_calls[-1][5] == 8

    stats = get_sm120_fp8_gemm_stats(reset=False)
    assert stats["fast_path_hits"] == 4
    assert stats["tn_hits"] == 1 and stats["nn_hits"] == 1 and stats["nt_hits"] == 2
    assert sm120_calls[2][5] == 2  # [512, 256, 1024] -> split_k=2
    assert stats["splitk_hits"] == 2
    assert stats["fallback_hits"] == 0
    assert stats["bypass_reasons"]["non_e4m3_operand"] == 1
    assert stats["bypass_reasons"]["current_scaling_unmargined"] == 1

    # 6) Unsafe margin under SM120_REQUIRE_FP8_GEMM=1 MUST fail closed
    with pytest.raises(RuntimeError, match="insufficient_fp8_margin"):
        _dispatch_sm120_te_general_gemm(
            _raw_gemm, W, X, layout="TN", out_dtype=torch.bfloat16,
            _gemm_fn=_fake_sm120_gemm, _tex_mod=_DummyTex,
            _current_scaling_cls=_DummyCurrentScalingQuantizer,
            _recipe_fn=lambda: _DummyRecipe(margin=0),
            _device_props_fn=_sm120_props,
        )

    # 7) Non-SM120 GPU (e.g. sm_90) under SM120_REQUIRE_FP8_GEMM=1 MUST fail closed
    with pytest.raises(RuntimeError, match="tma_requires_sm120_got_sm90"):
        _dispatch_sm120_te_general_gemm(
            _raw_gemm, W, X, layout="TN", out_dtype=torch.bfloat16,
            _gemm_fn=_fake_sm120_gemm, _tex_mod=_DummyTex,
            _current_scaling_cls=_DummyCurrentScalingQuantizer,
            _recipe_fn=lambda: _DummyRecipe(margin=5),
            _device_props_fn=_sm90_props,
        )


def _require_sm90_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if torch.cuda.get_device_capability() < (9, 0):
        pytest.skip(f"Requires sm_90+ for TMA tiles, got {torch.cuda.get_device_capability()}")


def _rel_l2_and_cos_f64(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, float]:
    a = actual.detach().double().flatten()
    e = expected.detach().double().flatten()
    diff = (a - e).abs()
    max_abs = float(diff.max().item())
    rel_l2 = float((a - e).norm().item() / max(e.norm().item(), 1e-12))
    cos = float(torch.dot(a, e).item() / max(a.norm().item() * e.norm().item(), 1e-12))
    return rel_l2, cos, max_abs


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tile",
    [
        TILE_96x128_4W_TMA,
        TILE_128x128_BK128_S3_TMA,
        TILE_128x128_BK128_S2_TMA,
        TILE_96x128_4W_CPASYNC,
    ],
)
@pytest.mark.parametrize("mode", [MODE_F32_CTRL, MODE_P2_K64, MODE_P4_K128, MODE_P8_K256])
@pytest.mark.parametrize("shape", [(17, 33, 128), (129, 193, 256), (256, 256, 512)])
def test_fp8_sm120_v3_tma_and_cpasync_parity_dirty_shapes(tile, mode, shape):
    _require_sm90_cuda()
    M, N, K = shape
    torch.manual_seed(1234 + M + N + K + mode + tile)
    a_f = torch.randn(M, K, device="cuda", dtype=torch.float32) * 0.5
    b_f = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.5

    max_v = 30.0 if mode == MODE_F32_CTRL else strict_no_overflow_cap(MODE_TO_KPROMO[mode])
    a_q, sa = quantize_e4m3_per_tensor(a_f, max_val=max_v)
    b_q, sb = quantize_e4m3_per_tensor(b_f, max_val=max_v)
    scale_ab = sa * sb

    ref_f32 = (a_q.float() @ b_q.float().T) * scale_ab

    # Poisoned output buffer check for overwrite (accumulate=False)
    out_f32 = torch.full((M, N), float("nan"), device="cuda", dtype=torch.float32)
    fp8_sm120_gemm_tn(
        a_q, b_q, scale_ab=scale_ab, out=out_f32, mode=mode, tile=tile, accumulate=False
    )
    assert torch.isfinite(out_f32).all(), f"Non-finite output for tile={tile}, mode={mode}, shape={shape}"
    rel_l2, cos, _ = _rel_l2_and_cos_f64(out_f32, ref_f32)
    tol_l2 = 1e-5 if mode == MODE_F32_CTRL else 2.5e-3
    assert rel_l2 < tol_l2, f"rel_l2={rel_l2:.6f} >= {tol_l2} (tile={tile}, mode={mode}, shape={shape})"
    assert cos > 0.99999

    # BF16 accumulate parity (including odd N alignment path!)
    init_bf16 = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    out_bf16 = init_bf16.clone()
    fp8_sm120_gemm_tn(
        a_q, b_q, scale_ab=scale_ab, out=out_bf16, mode=mode, tile=tile, accumulate=True
    )
    assert torch.isfinite(out_bf16).all()
    ref_acc = init_bf16.float() + ref_f32
    rel_acc, cos_acc, _ = _rel_l2_and_cos_f64(out_bf16, ref_acc)
    assert rel_acc < 1.2e-2 and cos_acc > 0.9999


@pytest.mark.gpu
@pytest.mark.parametrize("tile", [TILE_96x128_4W_TMA, TILE_128x128_BK128_S2_TMA, TILE_96x128_4W_CPASYNC])
@pytest.mark.parametrize("mode", [MODE_F32_CTRL, MODE_P8_K256])
def test_fp8_sm120_devscale_exact_parity_gpu(tile, mode):
    _require_sm90_cuda()
    M, N, K = 193, 257, 256
    torch.manual_seed(777 + tile + mode)
    a_f = torch.randn(M, K, device="cuda", dtype=torch.float32) * 0.7
    b_f = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.4

    max_v = 30.0 if mode == MODE_F32_CTRL else strict_no_overflow_cap(MODE_TO_KPROMO[mode])
    a_q, sa = quantize_e4m3_per_tensor(a_f, max_val=max_v)
    b_q, sb = quantize_e4m3_per_tensor(b_f, max_val=max_v)
    sa_t = torch.tensor([sa], device="cuda", dtype=torch.float32)
    sb_t = torch.tensor([sb], device="cuda", dtype=torch.float32)
    scale_ab_f32 = float((sa_t * sb_t).item())

    out_host = fp8_sm120_gemm_tn(
        a_q.view(torch.uint8), b_q.view(torch.uint8), scale_ab=scale_ab_f32, mode=mode, tile=tile, out_dtype=torch.bfloat16
    )
    out_dev = fp8_sm120_gemm_tn_devscale(
        a_q.view(torch.uint8), b_q.view(torch.uint8), sa_t, sb_t, mode=mode, tile=tile, out_dtype=torch.bfloat16
    )
    assert torch.equal(out_host, out_dev), f"devscale mismatch vs host scale (tile={tile}, mode={mode})"

    # Accumulate=True exact parity
    base = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    acc_host = base.clone()
    acc_dev = base.clone()
    fp8_sm120_gemm_tn(a_q, b_q, scale_ab=scale_ab_f32, out=acc_host, mode=mode, tile=tile, accumulate=True)
    fp8_sm120_gemm_tn_devscale(a_q, b_q, sa_t, sb_t, out=acc_dev, mode=mode, tile=tile, accumulate=True)
    assert torch.equal(acc_host, acc_dev)


@pytest.mark.gpu
@pytest.mark.parametrize("split_k", [2, 4, 8])
@pytest.mark.parametrize("mode", [MODE_F32_CTRL, MODE_P8_K256])
@pytest.mark.parametrize("shape", [(193, 257, 1024), (576, 1280, 2048), (1280, 256, 2048)])
def test_fp8_sm120_splitk_parity_and_accumulate_gpu(split_k, mode, shape):
    _require_sm90_cuda()
    M, N, K = shape
    torch.manual_seed(900 + split_k + mode + M)
    a_f = torch.randn(M, K, device="cuda", dtype=torch.float32) * 0.5
    b_f = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.5
    max_v = 30.0 if mode == MODE_F32_CTRL else strict_no_overflow_cap(MODE_TO_KPROMO[mode])
    a_q, sa = quantize_e4m3_per_tensor(a_f, max_val=max_v)
    b_q, sb = quantize_e4m3_per_tensor(b_f, max_val=max_v)
    sa_t = torch.tensor([sa], device="cuda", dtype=torch.float32)
    sb_t = torch.tensor([sb], device="cuda", dtype=torch.float32)
    ref_f32 = (a_q.float() @ b_q.float().T) * float((sa_t * sb_t).item())

    out_f32 = torch.full((M, N), float("nan"), device="cuda", dtype=torch.float32)
    fp8_sm120_gemm_tn_devscale(
        a_q, b_q, sa_t, sb_t, out=out_f32, mode=mode, tile=TILE_96x128_4W_TMA, accumulate=False, split_k=split_k
    )
    assert torch.isfinite(out_f32).all()
    rel_l2, cos, _ = _rel_l2_and_cos_f64(out_f32, ref_f32)
    tol = 1e-5 if mode == MODE_F32_CTRL else 2.5e-3
    assert rel_l2 < tol and cos > 0.99999, f"split_k={split_k} mode={mode} shape={shape} rel_l2={rel_l2}"

    base_bf16 = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    out_bf16 = base_bf16.clone()
    fp8_sm120_gemm_tn_devscale(
        a_q, b_q, sa_t, sb_t, out=out_bf16, mode=mode, tile=TILE_96x128_4W_TMA, accumulate=True, split_k=split_k
    )
    assert torch.isfinite(out_bf16).all()
    rel_acc, cos_acc, _ = _rel_l2_and_cos_f64(out_bf16, base_bf16.float() + ref_f32)
    assert rel_acc < 1.2e-2 and cos_acc > 0.9999


@pytest.mark.gpu
def test_gdn2_conv_norm_bwd_e4m3_parity_gpu():
    _require_sm90_cuda()
    from speed.gdn2.cuda_kernels import run_cuda_conv_norm_bwd_bf16, run_cuda_conv_norm_bwd_e5m2

    torch.manual_seed(2026)
    B, T, H, HV, K, V = 1, 512, 10, 20, 128, 128
    C = 2 * H * K + HV * V
    x = torch.randn(B, T, C, device="cuda", dtype=torch.bfloat16) * 0.5
    prefix = torch.randn(B, 3, C, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(C, 4, device="cuda", dtype=torch.bfloat16) * 0.3
    dq = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16) * 0.5
    dk = torch.randn(B, T, H, K, device="cuda", dtype=torch.bfloat16) * 0.5
    dv = torch.randn(B, T, HV, V, device="cuda", dtype=torch.bfloat16) * 0.5

    ref_dx, ref_dw, _ = run_cuda_conv_norm_bwd_bf16(
        x=x, weight=w, bias=None, prefix=prefix, dq=dq, dk=dk, dv=dv,
        num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, eps=1e-6,
        need_dx=True, need_dw=True, need_db=False,
    )
    assert ref_dx is not None and ref_dw is not None
    ref_amax = float(ref_dx.abs().amax().item())
    sc = torch.tensor([14.0 / max(ref_amax, 1e-6)], device="cuda", dtype=torch.float32)
    amax = torch.zeros((1,), device="cuda", dtype=torch.float32)
    dx_row = torch.empty((B * T, C), device="cuda", dtype=torch.float8_e4m3fn)
    dx_col = torch.empty((C, B * T), device="cuda", dtype=torch.float8_e4m3fn)

    dw_fp8, _ = run_cuda_conv_norm_bwd_e5m2(
        x=x, weight=w, bias=None, prefix=prefix, dq=dq, dk=dk, dv=dv,
        dx_row_e5m2=dx_row, dx_col_e5m2=dx_col, fp8_scale=sc, fp8_amax=amax,
        num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, eps=1e-6,
        need_dw=True, need_db=False, fp8_is_e4m3=True,
    )
    expected_row = (ref_dx.reshape(B * T, C).float() * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(dx_row.view(torch.uint8), expected_row.view(torch.uint8))
    assert torch.equal(dx_col.view(torch.uint8), expected_row.t().contiguous().view(torch.uint8))
    assert abs(float(amax.item()) - ref_amax) < 1e-5
    assert dw_fp8 is not None and torch.allclose(dw_fp8.float(), ref_dw.float(), rtol=1e-3, atol=1e-3)
