"""CPU unit & contract tests for train.py bug fixes and EXTVAL1 external validation kit."""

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
        loop_metadata={"loop_steps": 2},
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
