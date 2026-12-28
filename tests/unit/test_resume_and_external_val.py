"""CPU unit and contract tests for checkpoint resume compatibility and EXTVAL1 external validation."""

from __future__ import annotations

import math
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from speed.checkpoint.compat import build_checkpoint_config, validate_resume_config
from speed.data.external_val import (
    EXTVAL_SCHEMA,
    evaluate_external_val,
    load_external_val_pack,
    save_external_val_axis,
    write_external_val_manifest,
)
from speed.runtime import longtrain as lt_mod
from speed.runtime.step_ops import (
    clip_and_scale_gradients,
    diagnose_nonfinite_model_state,
    sync_step_metric_packet,
)
from speed.runtime.tracking import format_step_metrics, format_validation_metrics

pytestmark = pytest.mark.cpu


# ---------------------------------------------------------------------------
# Bug 1: SwanLab interval_metrics key alignment & external val flattening
# ---------------------------------------------------------------------------
def test_swanlab_format_step_metrics_reads_canonical_step_ops_keys():
    interval_from_step_ops = {
        "steps": 10,
        "elapsed_seconds": 40.0,
        "seconds_per_step": 4.0,
        "raw_tokens_per_second": 16500.0,
        "valid_loss_tokens_per_second": 16200.0,
        "driver_free_gib": 4.8,
        "driver_used_gib": 26.6,
    }
    out = format_step_metrics(
        step=10,
        train_loss=3.2,
        train_main_loss=3.0,
        train_mtp_loss=2.0,
        ema_loss=3.3,
        lr=1e-4,
        interval_metrics=interval_from_step_ops,
    )
    assert out["perf/tokens_per_sec"] == pytest.approx(16500.0)
    assert out["perf/loss_tokens_per_sec"] == pytest.approx(16200.0)
    assert out["perf/sec_per_step"] == pytest.approx(4.0)
    assert out["mem/driver_used_gib"] == pytest.approx(26.6)
    assert out["mem/driver_free_gib"] == pytest.approx(4.8)


def test_swanlab_format_validation_metrics_flattens_external_axes():
    ext_res = {
        "val_macro_loss": 2.5,
        "val_macro_bpb": 0.85,
        "elapsed_seconds": 12.3,
        "axes": {
            "nl": {"loss": 2.4, "bpb": 0.81, "chunk_losses": [2.5, 2.3]},
            "longctx": {
                "loss": 2.6,
                "bpb": 0.89,
                "chunk_losses": [2.8, 2.6, 2.5, 2.4],
                "gain_c0_to_last": 0.4,
            },
        },
    }
    flat = format_validation_metrics(ext_res, prefix="val_ext")
    assert flat["val_ext/val_macro_loss"] == pytest.approx(2.5)
    assert flat["val_ext/val_macro_bpb"] == pytest.approx(0.85)
    assert flat["val_ext/nl_loss"] == pytest.approx(2.4)
    assert flat["val_ext/nl_chunk0_loss"] == pytest.approx(2.5)
    assert flat["val_ext/longctx_chunk3_loss"] == pytest.approx(2.4)
    assert flat["val_ext/longctx_gain_c0_to_last"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# Bug 2: AttnGrad includes GDN-2 in_proj & fgbw_down
# ---------------------------------------------------------------------------
class _TinyGDN2AttnModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.in_proj = nn.Linear(8, 8, bias=False)
        self.attn.fgbw_down = nn.Linear(8, 4, bias=False)
        self.mlp_fc = nn.Linear(8, 8, bias=False)


def test_clip_and_scale_gradients_tracks_gdn2_in_proj_and_fgbw_down():
    m = _TinyGDN2AttnModel()
    m.attn.in_proj.weight.grad = torch.full_like(m.attn.in_proj.weight, 3.0)
    m.attn.fgbw_down.weight.grad = torch.full_like(m.attn.fgbw_down.weight, 4.0)
    m.mlp_fc.weight.grad = torch.zeros_like(m.mlp_fc.weight)

    grad_norm, attn_norm = clip_and_scale_gradients(
        m, grad_denom=1, device="cpu", will_log_this_step=True, max_grad_norm=0.0
    )
    assert attn_norm is not None
    expected = math.sqrt(64 * 9.0 + 32 * 16.0)
    assert float(attn_norm.item()) == pytest.approx(expected, rel=1e-5)
    assert float(grad_norm.item()) == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------------------
# Bug 3: Crash-path NaN diagnostics, two-stage signal, resume precision compat
# ---------------------------------------------------------------------------
def test_sync_step_metric_packet_reports_nonfinite_param_name_on_crash():
    m = _TinyGDN2AttnModel()
    m.attn.in_proj.weight.grad = torch.ones_like(m.attn.in_proj.weight)
    m.attn.in_proj.weight.grad[0, 0] = float("nan")
    m.attn.fgbw_down.weight.grad = torch.ones_like(m.attn.fgbw_down.weight)

    with pytest.raises(RuntimeError) as exc_info:
        sync_step_metric_packet(
            train_loss_accum=torch.tensor(2.0),
            main_loss_accum=torch.tensor(2.0),
            mtp_loss_accum=torch.tensor(0.0),
            mtp_valid_tokens_accum=torch.tensor(0),
            grad_norm=torch.tensor(float("nan")),
            native_mla_grad_norm=None,
            grad_denom=1,
            chunk_valid_tokens_accum=[],
            chunk_main_loss_accum=[],
            chunk_mtp_loss_accum=[],
            logical_chunks=1,
            optimizer=None,
            device="cpu",
            model=m,
        )
    msg = str(exc_info.value)
    assert "attn.in_proj.weight(nan=1,inf=0)" in msg
    assert "attn.fgbw_down.weight" in msg  # reported in top_finite_grad_norms
    diag = diagnose_nonfinite_model_state(m)
    assert "attn.in_proj.weight(nan=1,inf=0)" in diag


def test_two_stage_signal_handler_graceful_then_immediate_abort():
    prev_req = lt_mod._LONGTRAIN_STOP_REQUESTED
    prev_sig = lt_mod._LONGTRAIN_STOP_SIGNAL
    try:
        lt_mod._LONGTRAIN_STOP_REQUESTED = False
        lt_mod._LONGTRAIN_STOP_SIGNAL = None
        lt_mod._longtrain_signal_handler(signal.SIGINT, None)
        assert lt_mod.is_stop_requested() is True
        assert lt_mod.get_stop_signal() == int(signal.SIGINT)
        with pytest.raises(KeyboardInterrupt):
            lt_mod._longtrain_signal_handler(signal.SIGINT, None)
    finally:
        lt_mod._LONGTRAIN_STOP_REQUESTED = prev_req
        lt_mod._LONGTRAIN_STOP_SIGNAL = prev_sig


def test_checkpoint_config_records_sm120_and_gdn2_fgbw_and_accepts_legacy(monkeypatch):
    monkeypatch.setenv("SM120_FP8_GEMM", "0")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_SPLIT_K", "1")
    fake_cfg = SimpleNamespace(
        vocab_size=65536,
        vocab_size_requested=65536,
        vocab_size_multiple=128,
        block_size=16384,
        training_real_context_size=16128,
        logical_context_size=65536,
        logical_context_chunks=4,
        logical_real_context_size=64512,
        logical_history_model_positions=49152,
        landmark_enabled=True,
        landmark_backend="triton",
        landmark_block_size=64,
        landmark_num_blocks=256,
        landmark_remote_top_m=32,
        landmark_remote_route_tile=64,
        landmark_remote_route_query_chunk=2048,
        hisa_enabled=True,
        hisa_block_top_m=32,
        hisa_token_top_k=0,
        n_layer=32,
        n_head=20,
        n_embd=1280,
        kimi_linear_enabled=True,
        kda_mixer="gdn2",
        kda_to_mla_ratio=3,
        kda_head_dim=128,
        kda_short_conv_kernel_size=4,
        kda_chunk_size=64,
        kda_conv_backend="dao",
        kda_use_causal_conv1d=True,
        kda_fused_conv_l2norm_d128=True,
        kda_fuse_gate_beta=True,
        kda_safe_gate=True,
        kda_gate_lower_bound=-5.0,
        kda_fuse_norm_gate=True,
        kda_disable_internal_recompute=False,
        mla_use_nope=True,
        mla_attention_backend="flash",
        gated_attention_enabled=True,
        gated_attention_position="sdpa",
        gated_attention_granularity="headwise",
        gated_attention_head_specific=True,
        gated_attention_activation="sigmoid",
        mla_kv_rank=256,
        mla_q_rank=256,
        mla_qk_nope_head_dim=48,
        mla_qk_rope_head_dim=16,
        mla_v_head_dim=64,
        tie_embeddings=True,
        init_std=0.02,
        model_dtype="bf16",
        fp8_enabled=True,
        fp8_recipe="delayed",
        fp8_format="e4m3",
        fp8_margin=5,
        fp8_amax_history_len=16,
        fp8_amax_compute_algo="max",
        fp8_scope="mlp_mla_kda_qkv_o",
        fp8_cache_weights=True,
        fp8_include_mtp=True,
        fused_mlp_enabled=True,
        fused_mlp_backend="te",
        mla_fuse_qkv_rope_pack=True,
        mla_fuse_gate_o_proj=False,
        mla_qkv_a_precision="bf16",
        gdn2_head_dim=64,
        gdn2_expand_v=2.0,
        gdn2_num_v_heads=0,
        gdn2_bw_rank=128,
        gdn2_short_conv_kernel_size=4,
        gdn2_use_short_conv=True,
        gdn2_allow_neg_eigval=False,
        gdn2_safe_gate=True,
        gdn2_gate_lower_bound=-5.0,
        gdn2_beta_guard=False,
        gdn2_fused=True,
        gdn2_fuse_in_norm=True,
        gdn2_decay_precision="bf16",
        gdn2_bw_precision="fp8",
        gdn2_out_gate_precision="bf16",
        gdn2_fgbw_down_precision="bf16",
        mtp_enabled=True,
        mtp_depth=1,
        mtp_loss_weight=0.1,
        mtp_chain_mask=True,
        mtp_boundary_mask=True,
        mtp_compile=False,
        mtp_checkpoint_block=False,
        mtp_pad_to_multiple=16384,
        mtp_debug_validate_idx=False,
        activation_checkpoint_mode="selective",
        kda_block_checkpoint=True,
        kda_checkpoint_scope="attention",
        kda_block_checkpoint_stride=1,
        kda_block_checkpoint_offset=0,
        kda_strided_uncheckpointed=True,
        mla_block_checkpoint=False,
        fuse_rmsnorm=True,
        fim_prefix_token="<|fim_prefix|>",
        fim_suffix_token="<|fim_suffix|>",
        fim_middle_token="<|fim_middle|>",
        fim_loss_mode="full",
        fim_score_eos=True,
        curriculum_source_sampling="weighted",
        curriculum_boundary_fracs="0.33,0.66,0.85",
        curriculum_phase0_weights="15,75,10",
        curriculum_phase1_weights="75,15,10",
        curriculum_phase2_weights="20,10,70",
        curriculum_phase3_weights="35,33,32",
        curriculum_phase0_fim="0.25,0.00,0.15",
        curriculum_phase1_fim="0.75,0.00,0.50",
        curriculum_phase2_fim="0.85,0.00,0.90",
        curriculum_phase3_fim="0.80,0.00,0.80",
        loss_backend="fused_chunked",
    )
    current = build_checkpoint_config(
        fake_cfg,
        "tokenizer.json",
        ["data"],
        loop_metadata={"loop_steps": 1},
        rmsnorm_backend="te",
    )
    assert current["gdn2_fgbw_down_precision"] == "bf16"
    assert current["sm120_fp8_gemm"] == "0"
    assert current["sm120_fp8_split_k"] == "1"

    # Legacy checkpoint omitting the 4 new keys should still resume cleanly when defaults match.
    legacy = dict(current)
    for k in ("gdn2_fgbw_down_precision", "sm120_fp8_gemm", "sm120_fp8_gemm_mode", "sm120_fp8_split_k"):
        legacy.pop(k)
    validate_resume_config(legacy, current, long_train=True)


# ---------------------------------------------------------------------------
# EXTVAL1 pack save / fail-closed load / evaluate / builder helpers
# ---------------------------------------------------------------------------
class _ToyLogicalLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, vocab, bias=False)

    def forward_logical_chunk(self, x: torch.Tensor, *, state=None, is_first_microbatch: bool = False):
        h = self.emb(x)
        if state is not None:
            # Tiny context boost so chunk1 differs deterministically from chunk0
            h = h + 0.05 * state
        next_state = h.mean(dim=1, keepdim=True).detach()
        return h, next_state


def _toy_loss_fn(model, hidden, targets, **_kwargs):
    logits = model.proj(hidden)
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-1
    )


def test_extval1_roundtrip_fail_closed_and_evaluation(tmp_path: Path):
    torch.manual_seed(0)
    tok_sha = "abc123def456"
    axes_meta = {}
    for axis in ("nl", "longctx"):
        in_ids = torch.randint(0, 64, (2, 4, 16), dtype=torch.int32)
        tgts = torch.randint(0, 64, (2, 4, 16), dtype=torch.int32)
        tgts[:, :, :2] = -1  # verify ignored tokens are handled cleanly
        b_cnt = torch.full((2, 4), 56, dtype=torch.int64)
        axes_meta[axis] = save_external_val_axis(
            tmp_path,
            axis=axis,
            input_ids=in_ids,
            targets=tgts,
            valid_utf8_bytes=b_cnt,
            sources=[f"ext:{axis}"],
        )
    write_external_val_manifest(
        tmp_path,
        tokenizer_sha256=tok_sha,
        vocab_size=64,
        chunk_real_tokens=16,
        chunks_per_group=4,
        axes_meta=axes_meta,
    )

    suite = load_external_val_pack(
        tmp_path,
        expected_tokenizer_sha256=tok_sha,
        expected_chunk_real_tokens=16,
        expected_chunks_per_group=4,
        verify_sha256=True,
    )
    assert suite.manifest["schema"] == EXTVAL_SCHEMA
    assert set(suite.axes) == {"nl", "longctx"}

    # Fail-closed on tokenizer mismatch
    with pytest.raises(RuntimeError, match="tokenizer_sha256 mismatch"):
        load_external_val_pack(tmp_path, expected_tokenizer_sha256="wrong_hash")

    # Fail-closed on chunk length mismatch
    with pytest.raises(RuntimeError, match="chunk_real_tokens mismatch"):
        load_external_val_pack(tmp_path, expected_chunk_real_tokens=32)

    # Evaluate on toy logical LM
    model = _ToyLogicalLM(vocab=64, dim=16)
    model.train()
    cfg = SimpleNamespace(fp8_enabled=False, loss_backend="fused_chunked", loss_sanity_max=50.0)
    geom = SimpleNamespace(enabled=True, chunk_real_tokens=16, chunks=4)
    res = evaluate_external_val(
        model,
        cfg,
        suite,
        logical_geometry=geom,
        loss_fn=_toy_loss_fn,
        device="cpu",
        use_fp8=False,
    )
    assert model.training is True  # restored after eval
    assert math.isfinite(res["val_macro_loss"])
    assert math.isfinite(res["val_macro_bpb"])
    assert len(res["axes"]["longctx"]["chunk_losses"]) == 4
    assert res["axes"]["longctx"]["gain_c0_to_last"] is not None
    assert res["axes"]["nl"]["valid_tokens"] == 2 * 4 * 14

    # Fail-closed on tampered file (SHA256 verification)
    (tmp_path / "nl.pt").write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        load_external_val_pack(tmp_path, verify_sha256=True)


def test_build_external_val_packers_mask_prompts_fim_and_longctx():
    from scripts.data.build_external_val import (
        _pack_code_fim_groups,
        _pack_longctx_groups,
        _pack_stream_groups,
    )

    class _CharTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(ch) % 50) for ch in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "a" * len(ids)

    tok = _CharTok()

    # 1) Solution-only conditional NLL masking (e.g. GSM8K)
    qa_docs = iter([("Problem:\nWhat is 2+2?\n\nSolution:\n", "The answer is 4." * 20, "gsm8k")] * 5)
    in_ids, tgts, b_cnt, srcs = _pack_stream_groups(
        qa_docs, tok, num_groups=1, chunks_per_group=2, chunk_real_tokens=64, bos_id=1, eos_id=2
    )
    assert tuple(in_ids.shape) == (1, 2, 64)
    assert int((tgts == -1).sum().item()) > 0
    assert int((tgts != -1).sum().item()) > 0
    assert int(b_cnt.sum().item()) == int((tgts != -1).sum().item())
    assert srcs == ["gsm8k"]

    # 2) Deterministic code FIM middle_only masking
    code_docs = iter([("def foo(x):\n    return x * 2\n" * 30, None, "code")] * 4)
    fim_x, fim_y, fim_b, _ = _pack_code_fim_groups(
        code_docs,
        tok,
        num_groups=1,
        chunks_per_group=2,
        chunk_real_tokens=64,
        bos_id=1,
        eos_id=2,
        fim_prefix_id=4,
        fim_middle_id=5,
        fim_suffix_id=6,
        fim_loss_mode="middle_only",
        seed=42,
    )
    assert tuple(fim_x.shape) == (1, 2, 64)
    # Prompt/prefix/suffix positions are masked (-1), middle tokens are scored!
    assert int((fim_y == -1).sum().item()) > 0
    assert int((fim_y != -1).sum().item()) > 0
    assert int(fim_b.sum().item()) == int((fim_y != -1).sum().item())

    # 3) Unbroken longctx packing (>= group_len single doc)
    long_docs = iter([("long narrative text " * 20, None, "pg19")] * 3)
    lx, ly, lb, lsrc = _pack_longctx_groups(
        long_docs, tok, num_groups=2, chunks_per_group=4, chunk_real_tokens=32, bos_id=1, eos_id=2
    )
    assert tuple(lx.shape) == (2, 4, 32)
    assert int((ly != -1).sum().item()) == 2 * 4 * 32
    assert int(lb.sum().item()) == 2 * 4 * 32
    assert lsrc == ["pg19"]


# ---------------------------------------------------------------------------
# Hierarchical FP32 grad accumulator (BF16 swamping fix) & 250B presets
# ---------------------------------------------------------------------------
def test_hierarchical_fp32_grad_accumulator_prevents_bf16_swamping():
    from speed.runtime.grad_accum import (
        HierarchicalFP32GradAccumulator,
        resolve_fp32_grad_flush_interval,
    )

    assert resolve_fp32_grad_flush_interval("auto", grad_accum_steps=128, model_dtype_label="bf16") == 16
    assert resolve_fp32_grad_flush_interval("auto", grad_accum_steps=4, model_dtype_label="bf16") == 0
    assert resolve_fp32_grad_flush_interval("auto", grad_accum_steps=128, model_dtype_label="fp32") == 0
    assert resolve_fp32_grad_flush_interval("0", grad_accum_steps=128, model_dtype_label="bf16") == 0

    # Demonstrate raw BF16 swamping at 512 coherent additions (256 microbatches x Loop2=2)
    raw_bf16 = torch.zeros(16, dtype=torch.bfloat16)
    inc = torch.ones(16, dtype=torch.bfloat16)
    for _ in range(512):
        raw_bf16.add_(inc)
    # In BF16, 256.0 + 1.0 rounds back to 256.0 (ULP=2.0 -> 50% gradient lost!)
    assert float(raw_bf16[0].item()) == pytest.approx(256.0)

    # Now verify HierarchicalFP32GradAccumulator recovers exact 512.0 / 512 = 1.0 even with tied params
    class _TiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
            self.w_tied = self.w1  # tied reference (must not be double-counted)
            self.w_f32 = nn.Parameter(torch.zeros(8, dtype=torch.float32))

    m = _TiedModel()
    acc = HierarchicalFP32GradAccumulator(m, flush_interval=16, device="cpu")
    assert acc.enabled is True
    for step_idx in range(2):
        for mb in range(256):
            if m.w1.grad is None:
                m.w1.grad = torch.zeros_like(m.w1)
            if m.w_f32.grad is None:
                m.w_f32.grad = torch.zeros_like(m.w_f32)
            # Simulate Loop2=2 adds per microbatch
            m.w1.grad.add_(inc)
            m.w1.grad.add_(inc)
            m.w_f32.grad.add_(2.0)
            is_end = (mb == 255)
            acc.on_microbatch_end(is_optimizer_boundary=is_end)
        ok = acc.finalize_to_model_grads(grad_denom=512)
        assert ok is True
        assert torch.allclose(m.w1.grad.float(), torch.ones(16), atol=1e-2)
        assert torch.allclose(m.w_f32.grad, torch.ones(8), atol=1e-5)
        m.w1.grad = None
        m.w_f32.grad = None
    assert acc.step_finalize_count == 2
    assert acc.flush_count == 2 * 16  # 15 intermediate + 1 final per step


def test_250b_train_presets_and_override_precedence(monkeypatch):
    import os
    from speed.runtime.bootstrap import TRAIN_PRESETS, apply_production_defaults

    assert "250b_2m" in TRAIN_PRESETS and "250b_4m" in TRAIN_PRESETS
    saved = dict(os.environ)
    try:
        for k in list(TRAIN_PRESETS["250b_2m"]) + ["TRAIN_PRESET"]:
            os.environ.pop(k, None)
        os.environ["TRAIN_PRESET"] = "250b_2m"
        os.environ["MAX_STEPS"] = "100"  # explicit override must win!
        os.environ["MICRO_BATCH_SIZE"] = "2"
        os.environ["DATALOADER_NUM_WORKERS"] = "8"
        apply_production_defaults()
        assert os.environ["GRAD_ACCUM_STEPS"] == "128"
        assert os.environ["MICRO_BATCH_SIZE"] == "2"
        assert os.environ["DATALOADER_NUM_WORKERS"] == "8"
        assert os.environ["MUON_LR"] == "0.015"
        assert os.environ["MUON_WEIGHT_DECAY"] == "0.05"
        assert os.environ["MUON_AUX_WEIGHT_DECAY"] == "0.02"
        assert os.environ["LR_SCHEDULE"] == "wsd"
        assert os.environ["LR_DECAY_FRAC"] == "0.15"
        assert os.environ["FP32_GRAD_FLUSH_INTERVAL"] == "16"
        assert os.environ["MAX_STEPS"] == "100"

        os.environ["TRAIN_PRESET"] = "bogus_preset"
        with pytest.raises(RuntimeError, match="Invalid TRAIN_PRESET"):
            apply_production_defaults()
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_multi_lane_logical_context_batching_preserves_per_lane_continuity():
    """MICRO_BATCH_SIZE > 1 with logical_continuation must keep each batch lane contiguous across chunks."""
    from collections import deque
    from speed.data.sbstruct import StructuredOnlinePacker

    packer = object.__new__(StructuredOnlinePacker)
    packer.micro_batch_size = 2
    packer.logical_continuation = True
    packer.logical_chunks = 4
    packer.pin_memory = False
    packer.batches_emitted = 0
    packer.last_batch_build_seconds = 0.0
    packer._logical_batch_queue = deque()

    # Synthetic monotonically increasing token stream: chunk k has tokens [k*8 .. k*8+7]
    cursor = [0]

    def _fake_one_sample():
        base = cursor[0] * 8
        cursor[0] += 1
        x = torch.arange(base, base + 8, dtype=torch.long)
        y = torch.arange(base + 1, base + 9, dtype=torch.long)
        return x, y, 8, 2, 6

    packer._one_sample = _fake_one_sample

    # Draw one full 4-chunk logical group for B=2 lanes
    batches = [next(packer) for _ in range(4)]
    assert len(packer._logical_batch_queue) == 0
    assert cursor[0] == 8  # 2 lanes * 4 chunks

    # Lane 0 must receive chunks 0, 1, 2, 3 (tokens 0..31); Lane 1 receives chunks 4, 5, 6, 7 (tokens 32..63)
    for c in range(4):
        x, y, valid, fim, normal = batches[c]
        assert tuple(x.shape) == (2, 8)
        assert tuple(y.shape) == (2, 8)
        assert x[0].tolist() == list(range(c * 8, (c + 1) * 8))
        assert x[1].tolist() == list(range((4 + c) * 8, (5 + c) * 8))
        if c > 0:
            # Verify exact cross-chunk continuation within each lane (y_prev[-1] == x_cur[0])
            assert int(batches[c - 1][1][0, -1]) == int(x[0, 0])
            assert int(batches[c - 1][1][1, -1]) == int(x[1, 0])

    # Mid-group checkpoint must fail closed
    _ = next(packer)
    assert len(packer._logical_batch_queue) == 3
    with pytest.raises(RuntimeError, match="mid-logical-group"):
        packer.state_dict()


def test_progressive_context_presets_and_resume_compat(monkeypatch):
    """Progressive 4K->64K presets align MTP padding and allow safe Stage-1 -> Stage-2 resume."""
    import copy
    import os
    from speed.checkpoint.compat import validate_resume_config
    from speed.fp8.sm120_gemm import MODE_F32_CTRL, parse_sm120_fp8_ce_fwd_env
    from speed.loss.ce_fp8 import _check_sm120_ce_fwd_eligibility
    from speed.runtime.bootstrap import TRAIN_PRESETS, apply_production_defaults

    for name in ("250b_2m_s1_4k", "250b_2m_s2_64k", "250b_4m_s1_4k", "250b_4m_s2_64k"):
        assert name in TRAIN_PRESETS

    saved = dict(os.environ)
    try:
        for k in list(TRAIN_PRESETS["250b_2m_s1_4k"]) + ["TRAIN_PRESET", "BLOCK_SIZE", "LOGICAL_CONTEXT_SIZE", "MTP_PAD_TO_MULTIPLE", "HISA_ENABLED", "SM120_FP8_CE_FWD"]:
            os.environ.pop(k, None)
        os.environ["TRAIN_PRESET"] = "250b_2m_s1_4k"
        apply_production_defaults()
        assert os.environ["BLOCK_SIZE"] == "4096"
        assert os.environ["LOGICAL_CONTEXT_SIZE"] == "4096"
        assert os.environ["MTP_PAD_TO_MULTIPLE"] == "4096"
        assert os.environ["HISA_ENABLED"] == "0"
        assert os.environ["MICRO_BATCH_SIZE"] == "2"
        assert os.environ["GRAD_ACCUM_STEPS"] == "256"
        assert os.environ["LR_DECAY_FRAC"] == "0.0"
        assert os.environ["SM120_FP8_MLP_EPILOGUE"] == "1"
        assert os.environ["MLA_SM120_FP8_ATTN"] == "all"
        assert os.environ["MLA_SM120_FP8_ACCUM"] == "f32"
        assert os.environ["SM120_FP8_CE"] == "0"
        assert os.environ["SM120_FP8_CE_FWD"] == "1"
        assert os.environ["SM120_FP8_CE_FWD_MODE"] == "f32_ctrl"

        # Verify architecture + HISA validation passes for 4K Stage 1 in a fresh config load
        import importlib
        import speed.model.config as cfg_mod
        from speed.model.checkpoint import reject_legacy_loop2_if_configured

        try:
            cfg_s1 = importlib.reload(cfg_mod).GPTConfig()
            assert cfg_s1.block_size == 4096 and cfg_s1.logical_context_size == 4096
            assert cfg_s1.hisa_enabled is False
            assert cfg_s1.mtp_pad_to_multiple == 4096
            reject_legacy_loop2_if_configured(cfg_s1)
        finally:
            os.environ.clear()
            os.environ.update(saved)
            importlib.reload(cfg_mod)
        os.environ["TRAIN_PRESET"] = "250b_2m_s1_4k"
        apply_production_defaults()

        # Verify SM120_FP8_CE_FWD fail-closed parser & eligibility contract on CPU
        os.environ["SM120_FP8_CE_FWD"] = "0"
        os.environ["SM120_REQUIRE_FP8_CE_FWD"] = "1"
        with pytest.raises(RuntimeError, match="conflicts with SM120_FP8_CE_FWD=0"):
            parse_sm120_fp8_ce_fwd_env()
        os.environ["SM120_FP8_CE_FWD"] = "1"
        os.environ["SM120_FP8_CE_FWD_MODE"] = "f32_ctrl"
        cfg_fwd = parse_sm120_fp8_ce_fwd_env()
        assert cfg_fwd.enabled and cfg_fwd.require and cfg_fwd.mode == MODE_F32_CTRL
        with pytest.raises(RuntimeError, match="triton_unavailable|non_cuda_device"):
            _check_sm120_ce_fwd_eligibility(torch.device("cpu"), 65536, 1280, fp8_fwd=False)
    finally:
        os.environ.clear()
        os.environ.update(saved)

    # Cross-context Stage-1 (4K) -> Stage-2 (64K) resume compatibility check
    base_cfg = {
        "n_layer": 32,
        "n_embd": 1280,
        "vocab_size": 65536,
        "block_size": 4096,
        "training_real_context_size": 4032,
        "logical_context_size": 4096,
        "logical_context_chunks": 1,
        "logical_real_context_size": 4032,
        "logical_history_model_positions": 0,
        "landmark_num_blocks": 64,
        "mtp_pad_to_multiple": 4096,
        "training": {
            "micro_batch_size": 2,
            "grad_accum_steps": 256,
            "max_steps": 102935,
            "lr_decay_frac": 0.0,
        },
    }
    stage2_cfg = copy.deepcopy(base_cfg)
    stage2_cfg.update({
        "block_size": 16384,
        "training_real_context_size": 16128,
        "logical_context_size": 65536,
        "logical_context_chunks": 4,
        "logical_real_context_size": 64512,
        "logical_history_model_positions": 49152,
        "landmark_num_blocks": 256,
        "mtp_pad_to_multiple": 16384,
    })
    stage2_cfg["training"].update({
        "micro_batch_size": 1,
        "grad_accum_steps": 128,
        "max_steps": 121100,
        "lr_decay_frac": 0.15,
    })

    # Without explicit LONG_TRAIN_ALLOW_CONTEXT_EXTENSION=1, exact resume must refuse
    monkeypatch.setenv("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0")
    with pytest.raises(RuntimeError, match="long-train resume recipe changed"):
        validate_resume_config(base_cfg, stage2_cfg, long_train=True)

    # With LONG_TRAIN_ALLOW_CONTEXT_EXTENSION=1, pure context geometry transition succeeds
    monkeypatch.setenv("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "1")
    validate_resume_config(base_cfg, stage2_cfg, long_train=True)

    # Even with LONG_TRAIN_ALLOW_CONTEXT_EXTENSION=1, architecture mismatch must STILL fail closed
    bad_arch = copy.deepcopy(stage2_cfg)
    bad_arch["n_embd"] = 1536
    with pytest.raises(RuntimeError, match="long-train resume recipe changed"):
        validate_resume_config(base_cfg, bad_arch, long_train=True)

    # Full 3-stage 4-GPU progressive chain: S1 4K Linear -> S2 4K U-MoLT -> S3 128K U-MoLT
    s1_4gpu = copy.deepcopy(base_cfg)
    s1_4gpu["n_embd"] = 2048
    s1_4gpu["training"].update({"world_size": 4, "global_gradient_accumulation_steps": 256, "gradient_accumulation_steps": 64, "max_steps": 300, "warmup_steps": 30})
    s2_4gpu = copy.deepcopy(s1_4gpu)
    s2_4gpu.update({"umolt_enabled": True, "umolt_encoder_layers": 16, "umolt_num_loops": 2, "umolt_loop_loss_weights": [1.0, 2.0]})
    s2_4gpu["training"].update({"max_steps": 420, "lr_rewarmup_start_step": 300, "lr_rewarmup_steps": 20})
    s3_4gpu = copy.deepcopy(s2_4gpu)
    s3_4gpu.update({
        "block_size": 16384, "training_real_context_size": 16128,
        "logical_context_size": 131072, "logical_context_chunks": 8,
        "logical_real_context_size": 129024, "logical_history_model_positions": 114688,
        "landmark_num_blocks": 256, "hisa_enabled": True, "mtp_pad_to_multiple": 16384,
    })
    s3_4gpu["training"].update({"micro_batch_size": 1, "global_gradient_accumulation_steps": 128, "gradient_accumulation_steps": 32, "max_steps": 500, "lr_decay_steps": 60, "lr_decay_frac": 0.12})

    monkeypatch.setenv("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0")
    monkeypatch.setenv("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "1")
    validate_resume_config(s1_4gpu, s2_4gpu, long_train=True)

    monkeypatch.setenv("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "1")
    monkeypatch.setenv("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "1")
    validate_resume_config(s2_4gpu, s3_4gpu, long_train=True)


def test_hierarchical_fp32_grad_accumulator_multi_bucket_sparse_ddp_and_reset(monkeypatch):
    """Verify multi-bucket split, intermittent None grads, DDP grad_denom=1, zero-flush path, and reset()."""
    from speed.runtime.grad_accum import (
        HierarchicalFP32GradAccumulator,
        resolve_fp32_grad_flush_interval,
    )

    # Poison torch.empty / torch.empty_like to simulate dirty Linux malloc / CUDA allocator memory
    # so any uninitialized-memory read (like adding an uninitialized p.grad) fails deterministically on macOS too.
    orig_empty = torch.empty
    orig_empty_like = torch.empty_like

    def _poison_empty(*args, **kwargs):
        t = orig_empty(*args, **kwargs)
        if t.is_floating_point():
            t.fill_(1.25e20)
        return t

    def _poison_empty_like(tensor, *args, **kwargs):
        t = orig_empty_like(tensor, *args, **kwargs)
        if t.is_floating_point():
            t.fill_(1.25e20)
        return t

    monkeypatch.setattr(torch, "empty", _poison_empty)
    monkeypatch.setattr(torch, "empty_like", _poison_empty_like)

    # Smart auto interval: bounds BF16 adds <= 32 per flush
    assert resolve_fp32_grad_flush_interval("auto", grad_accum_steps=64, model_dtype_label="bf16", bwd_passes_per_microbatch=1) == 32
    assert resolve_fp32_grad_flush_interval("auto", grad_accum_steps=32, model_dtype_label="bf16", bwd_passes_per_microbatch=1) == 0
    assert resolve_fp32_grad_flush_interval("auto", grad_accum_steps=32, model_dtype_label="bf16", bwd_passes_per_microbatch=2) == 16
    assert resolve_fp32_grad_flush_interval("auto", grad_accum_steps=64, model_dtype_label="bf16", bwd_passes_per_microbatch=2) == 16

    class _MixedSplitModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Large BF16 tensor that must split across multiple buckets under tiny bucket_mb
            self.big_bf16 = nn.Parameter(torch.zeros(600, dtype=torch.bfloat16))
            self.tied_ref = self.big_bf16
            self.small_bf16 = nn.Parameter(torch.zeros(75, dtype=torch.bfloat16))
            self.sparse_bf16 = nn.Parameter(torch.zeros(50, dtype=torch.bfloat16))
            self.f32_param = nn.Parameter(torch.zeros(40, dtype=torch.float32))
            self.never_used = nn.Parameter(torch.zeros(30, dtype=torch.bfloat16))

    torch.manual_seed(7)
    m = _MixedSplitModel()
    # Tiny bucket (~1024 bytes = 256 FP32 elems) forces big_bf16 to split across 3 buckets
    acc = HierarchicalFP32GradAccumulator(m, flush_interval=4, device="cpu", bucket_mb=1024.0 / (1 << 20))
    assert acc.enabled is True
    st0 = acc.stats()
    assert st0["bucket_count"] >= 3

    def _run_step(n_micro: int, *, grad_denom: int, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        ref_big = torch.zeros(600, dtype=torch.float64)
        ref_small = torch.zeros(75, dtype=torch.float64)
        ref_sparse = torch.zeros(50, dtype=torch.float64)
        ref_f32 = torch.zeros(40, dtype=torch.float64)
        sparse_touched = False

        for mb in range(n_micro):
            g_big = (torch.randn(600, generator=gen) * 0.25 + 1.0).to(torch.bfloat16)
            g_small = (torch.randn(75, generator=gen) * 0.5).to(torch.bfloat16)
            g_f32 = torch.randn(40, generator=gen) * 0.3
            ref_big += g_big.double()
            ref_small += g_small.double()
            ref_f32 += g_f32.double()

            m.big_bf16.grad = g_big.clone() if m.big_bf16.grad is None else (m.big_bf16.grad + g_big)
            m.small_bf16.grad = g_small.clone() if m.small_bf16.grad is None else (m.small_bf16.grad + g_small)
            m.f32_param.grad = g_f32.clone() if m.f32_param.grad is None else (m.f32_param.grad + g_f32)
            # Intermittent None grad: only populated in middle microbatches (between flush 1 and 2)
            if 4 <= mb < 8:
                g_sp = (torch.randn(50, generator=gen) * 0.2 + 0.5).to(torch.bfloat16)
                ref_sparse += g_sp.double()
                m.sparse_bf16.grad = g_sp.clone() if m.sparse_bf16.grad is None else (m.sparse_bf16.grad + g_sp)
                sparse_touched = True
            elif mb == 8:
                # Explicitly set to None after flush 2 to verify finalize still restores accumulated grad!
                m.sparse_bf16.grad = None

            acc.on_microbatch_end(is_optimizer_boundary=(mb == n_micro - 1))

        assert acc.finalize_to_model_grads(grad_denom=grad_denom) is True
        inv = 1.0 / float(grad_denom)
        assert torch.allclose(m.big_bf16.grad.float(), (ref_big * inv).float(), rtol=2e-2, atol=2e-2)
        assert torch.allclose(m.small_bf16.grad.float(), (ref_small * inv).float(), rtol=2e-2, atol=2e-2)
        assert torch.allclose(m.f32_param.grad, (ref_f32 * inv).float(), rtol=1e-5, atol=1e-5)
        if sparse_touched:
            assert m.sparse_bf16.grad is not None
            assert torch.allclose(m.sparse_bf16.grad.float(), (ref_sparse * inv).float(), rtol=2e-2, atol=2e-2)
        assert m.never_used.grad is None
        for p in m.parameters():
            p.grad = None

    # Step 1: single-GPU normalized finalize (grad_denom=12) across 3 flushes
    _run_step(12, grad_denom=12, seed=101)
    # Step 2: DDP un-normalized sum mode (grad_denom=1) -> must NOT leak Step 1 host buffer!
    _run_step(12, grad_denom=1, seed=202)
    # Step 3: aborted step with mid-step flush + reset(), followed by clean step
    m.big_bf16.grad = torch.full((600,), 999.0, dtype=torch.bfloat16)
    acc.flush(zero_model_grads=True)
    acc.reset()
    for p in m.parameters():
        p.grad = None
    _run_step(12, grad_denom=12, seed=303)
    # Step 4: zero mid-step flushes (n_micro=2 < flush_interval=4) -> fast zero-PCIe path
    _run_step(2, grad_denom=2, seed=404)

    st = acc.stats()
    assert st["fast_path_hits"] > 0
    assert st["fallback_hits"] == 0
    assert st["step_finalize_count"] == 4


def test_curriculum_monotonic_guard_and_total_steps_registry(monkeypatch):
    """Multi-stage max_steps expansion must never rewind curriculum phase P3 -> P2 on resume."""
    import ast
    from collections import Counter, deque
    import array
    import sys
    import types

    try:
        import msgpack  # noqa: F401
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "msgpack", types.SimpleNamespace())

    from speed.data.sbstruct import (
        DEFAULT_4PHASE_BOUNDARIES,
        DEFAULT_4PHASE_FIM,
        DEFAULT_4PHASE_WEIGHTS,
        StructuredOnlinePacker,
    )

    # 1. Verify CURRICULUM_TOTAL_STEPS is in both bootstrap.py registries
    src = (Path(__file__).resolve().parents[2] / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fixed_keys = override_keys = None
    for node in ast.walk(tree):
        target_name = None
        val = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val = node.value
        if target_name == "fixed" and isinstance(val, ast.Dict):
            fixed_keys = {k.value for k in val.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        elif target_name == "caller_overrides" and isinstance(val, ast.Set):
            override_keys = {e.value for e in val.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    assert fixed_keys is not None and override_keys is not None
    assert "CURRICULUM_TOTAL_STEPS" in fixed_keys
    assert "CURRICULUM_TOTAL_STEPS" in override_keys

    # 2. Simulate Stage 1 end (step=300/300 -> P3) resumed into Stage 2 (max_steps=420, raw 300/420 -> P2!)
    def _make_stub_packer(max_steps: int) -> StructuredOnlinePacker:
        p = object.__new__(StructuredOnlinePacker)
        p.data_root = "/fake/data"
        p.index = SimpleNamespace(manifest_sha256="deadbeef")
        p.block_size = 4032
        p.logical_continuation = False
        p.logical_chunks = 1
        p.rank = 0
        p.world_size = 4
        p.train_step = 0
        p.data_seed = 1234
        p.documents_consumed = 0
        p.curriculum_max_steps = max_steps
        p._curriculum_phase_floor = 0
        p.curriculum_boundary_fracs = DEFAULT_4PHASE_BOUNDARIES
        p.curriculum_phase_weights = DEFAULT_4PHASE_WEIGHTS
        p.curriculum_fim_ratios = DEFAULT_4PHASE_FIM
        p.curriculum_source_sampling = "weighted"
        p._committed_group_cursors = [10, 20, 30]
        p._committed_sched_phase = 0
        p._committed_sched_phase_tokens = [1.0, 2.0, 3.0]
        p.tokens = array.array("q")
        p.labels = array.array("q")
        p.tasks = array.array("q")
        p.fim_docs = p.normal_docs = p.short_docs = 0
        p.fim_by_source = [0, 0, 0]
        p.normal_by_source = [0, 0, 0]
        p.source_tokens_total = [0, 0, 0]
        p.valid_tokens_total = p.total_label_tokens = p.fim_valid_tokens_total = p.normal_valid_tokens_total = 0
        p.mode_docs = Counter()
        p._logical_batch_queue = deque()
        p._reset_prefetch = lambda: None
        return p

    s1 = _make_stub_packer(max_steps=300)
    s1.set_train_step(300)
    s1._committed_sched_phase = s1._curriculum_phase()
    assert s1._curriculum_phase() == 3
    saved = s1.state_dict()
    assert saved["curriculum_phase_high_water"] == 3

    # Resume with new checkpoint format into max_steps=420 (raw phase would be P2!)
    s2 = _make_stub_packer(max_steps=420)
    s2.load_state_dict(saved)
    assert s2._raw_curriculum_phase() == 2
    assert s2._curriculum_phase() == 3
    s2.set_train_step(301)
    assert s2._curriculum_phase() == 3

    # Resume with LEGACY checkpoint (omitting curriculum_phase_high_water, only committed_sched_phase=3)
    legacy_saved = dict(saved)
    legacy_saved.pop("curriculum_phase_high_water")
    s2_legacy = _make_stub_packer(max_steps=420)
    s2_legacy.load_state_dict(legacy_saved)
    assert s2_legacy._curriculum_phase() == 3

    # 3. End-to-end longtrain resume guard rejects structural/context switch inside data ramp window
    import copy
    from speed.runtime.longtrain import DataSourcesSpec, validate_resume_if_needed

    monkeypatch.setenv("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "1")
    monkeypatch.setattr(lt_mod, "is_long_train", lambda: True)
    base_ckpt_cfg = {
        "n_layer": 32,
        "n_embd": 2048,
        "vocab_size": 65536,
        "block_size": 4096,
        "logical_context_size": 4096,
        "umolt_enabled": False,
        "umolt_num_loops": 1,
        "curriculum": {
            "source_sampling": "weighted",
            "boundary_fracs": [0.75],
            "transition_frac": 0.05,
        },
        "training": {"max_steps": 1000},
    }
    cur_ckpt_cfg = copy.deepcopy(base_ckpt_cfg)
    cur_ckpt_cfg["umolt_enabled"] = True
    cur_ckpt_cfg["umolt_num_loops"] = 2
    ds_spec = DataSourcesSpec(
        raw_mode=False,
        sources=["data"],
        raw_source_weights=None,
        structured_data_path="data",
        validation_path="",
        validation_info=None,
        validation_groups=0,
        validation_seed=1234,
        curriculum_source_sampling="weighted",
        curriculum_boundary_fracs=(0.75,),
        curriculum_phase_weights=[[38.0, 40.0, 22.0], [41.0, 26.0, 33.0]],
        curriculum_fim_ratios=[[0.55, 0.0, 0.45], [0.75, 0.0, 0.70]],
        curriculum_transition_frac=0.05,
        curriculum_structural_margin_frac=0.02,
    )
    opts_bad = SimpleNamespace(
        curriculum_total_steps=1000,
        lr_rewarmup_start_step=750,
        lr_rewarmup_steps=20,
    )
    with pytest.raises(RuntimeError, match="umolt_architecture_switch.*overlaps curriculum data-mix"):
        validate_resume_if_needed(
            {"step": 750, "config": base_ckpt_cfg},
            cur_ckpt_cfg,
            start_step=750,
            opts=opts_bad,
            data_spec=ds_spec,
        )
    # Cleanly separated structural switch at step 825 (82.5% > 79.5% guard end) passes!
    opts_ok = SimpleNamespace(
        curriculum_total_steps=1000,
        lr_rewarmup_start_step=825,
        lr_rewarmup_steps=20,
    )
    validate_resume_if_needed(
        {"step": 825, "config": base_ckpt_cfg},
        cur_ckpt_cfg,
        start_step=825,
        opts=opts_ok,
        data_spec=ds_spec,
    )


def test_bench_e2e_matches_train_production_defaults(monkeypatch):
    """Ensure bench.py/e2e.py aligns with train.py FP32 grad flush and SM120 FP8 defaults."""
    import os
    from speed.runtime.bootstrap import apply_gdn2_runtime_defaults

    saved = dict(os.environ)
    try:
        for k in (
            "SM120_FP8_GEMM", "SM120_FP8_GEMM_MODE", "TE_FP8_FORMAT", "TE_FP8_MARGIN",
            "SM120_FP8_MLP_EPILOGUE", "MLA_SM120_FP8_ATTN", "MLA_SM120_FP8_ACCUM",
            "FP32_GRAD_FLUSH_INTERVAL",
        ):
            os.environ.pop(k, None)
        apply_gdn2_runtime_defaults(is_sm120=True, use_fp8=True)
        assert os.environ["MLA_SM120_FP8_ACCUM"] == "f32"
        assert os.environ["TE_FP8_FORMAT"] == "e4m3"
        assert os.environ["TE_FP8_MARGIN"] == "5"
        assert os.environ["SM120_FP8_MLP_EPILOGUE"] == "1"
        assert os.environ["FP32_GRAD_FLUSH_INTERVAL"] == "auto"
    finally:
        os.environ.clear()
        os.environ.update(saved)

    e2e_src = (Path(__file__).resolve().parents[2] / "scripts" / "bench" / "e2e.py").read_text(encoding="utf-8")
    assert "HierarchicalFP32GradAccumulator" in e2e_src
    assert "fp32_grad_accum.on_microbatch_end" in e2e_src
    assert "fp32_grad_accum.finalize_to_model_grads" in e2e_src
    assert '"fp32_grad_flush"' in e2e_src
