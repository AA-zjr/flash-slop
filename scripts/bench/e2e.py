"""End-to-End training step anatomy, CUPTI parser, VRAM ledger & real-data E2E runner."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable


from .hardware import (
    GpuSpec,
    NVMLHardwareMonitor,
    SM120_REF,
    _cleanup_cuda,
    _gpu_peak_tflops_for_dtype,
    categorize_kernel_name,
    compute_mixed_precision_roofline,
    estimate_model_flops_per_step,
    merge_intervals,
    resolve_nvml_device_index,
)


# ===========================================================================
# 6. End-to-End Training Step Anatomy ([2])
# ===========================================================================

def _auto_e2e_preset(gpu: GpuSpec) -> dict[str, Any]:
    """Select safe, representative E2E model geometry based on GPU VRAM."""
    v = gpu.vram_gib
    if v >= 70.0:
        return {"layers": 32, "seq_len": 16384, "logical_chunks": 4, "checkpoint_mode": "block", "mtp": True}
    if v >= 38.0:
        return {"layers": 16, "seq_len": 16384, "logical_chunks": 2, "checkpoint_mode": "block", "mtp": True}
    if v >= 28.0:
        # RTX 5090 32GB: 16L@16K*2chunks fits comfortably with full optimizer + CUPTI headroom;
        # pass --e2e-layers 32 --logical-chunks 4 for full production envelope.
        return {"layers": 16, "seq_len": 16384, "logical_chunks": 2, "checkpoint_mode": "block", "mtp": True}
    if v >= 20.0:
        # L4 / 4090 24GB
        return {"layers": 8, "seq_len": 8192, "logical_chunks": 2, "checkpoint_mode": "block", "mtp": True}
    # T4 / V100 15-16GB
    return {"layers": 4, "seq_len": 4096, "logical_chunks": 2, "checkpoint_mode": "block", "mtp": True}


class _SimpleGPUMuonAdamW:
    """Portable Muon (fused Triton + batched NS5) + Lion8bit (or fused AdamW fallback) optimizer."""

    def __init__(
        self,
        torch_mod,
        muon_params,
        aux_params,
        *,
        lr: float = 1e-4,
        muon_lr: float = 0.01,
        group_size: int = 4,
        group_max_min_dim: int | None = None,
    ):
        from speed.optim.muon_offload import R22_MUON_GROUP_MAX_MIN_DIM, muon_group_size_for_shape

        self.torch = torch_mod
        self.muon_params = list(muon_params)
        self.aux_params = list(aux_params)
        self.lr = lr
        self.muon_lr = muon_lr
        self.group_size = max(1, int(group_size))
        self.group_max_min_dim = int(
            R22_MUON_GROUP_MAX_MIN_DIM if group_max_min_dim is None else group_max_min_dim
        )
        self.momentum = 0.95
        self.bufs: dict[int, Any] = {}
        self.aux_opt = None
        self.aux_opt_kind = "none"
        if self.aux_params:
            try:
                import bitsandbytes as bnb  # type: ignore[import-not-found]

                if hasattr(bnb.optim, "Lion8bit"):
                    self.aux_opt = bnb.optim.Lion8bit(
                        self.aux_params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0, min_8bit_size=4096
                    )
                    self.aux_opt_kind = "bnb_lion8bit"
            except Exception:
                self.aux_opt = None
            if self.aux_opt is None:
                use_fused = all(p.is_cuda for p in self.aux_params)
                try:
                    self.aux_opt = torch_mod.optim.AdamW(
                        self.aux_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=use_fused
                    )
                    self.aux_opt_kind = "adamw_fused_fallback" if use_fused else "adamw_fallback"
                except Exception:
                    self.aux_opt = torch_mod.optim.AdamW(
                        self.aux_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0
                    )
                    self.aux_opt_kind = "adamw_fallback"
        # Pre-group Muon params by (shape, dtype), honoring R22_MUON_GROUP_MAX_MIN_DIM
        # so large 1280-wide matrices run single-matrix addmm instead of slower baddbmm.
        buckets: dict[tuple[tuple[int, ...], Any], list[Any]] = {}
        for p in self.muon_params:
            buckets.setdefault((tuple(p.shape), p.dtype), []).append(p)
        self.groups: list[list[Any]] = []
        self._batched_groups = 0
        self._single_groups = 0
        self._max_batched_min_dim = 0
        for (shape, _dt), plist in buckets.items():
            eff_gs = muon_group_size_for_shape(
                shape, group_size=self.group_size, max_min_dim=self.group_max_min_dim
            )
            for i in range(0, len(plist), eff_gs):
                grp = plist[i : i + eff_gs]
                self.groups.append(grp)
                if len(grp) > 1:
                    self._batched_groups += 1
                    self._max_batched_min_dim = max(
                        self._max_batched_min_dim, min(int(shape[0]), int(shape[1]))
                    )
                else:
                    self._single_groups += 1

    def get_stats(self) -> dict[str, Any]:
        return {
            "group_size": self.group_size,
            "group_max_min_dim": self.group_max_min_dim,
            "group_count": len(self.groups),
            "batched_groups": self._batched_groups,
            "single_groups": self._single_groups,
            "max_batched_min_dim": self._max_batched_min_dim,
            "aux_opt_kind": self.aux_opt_kind,
        }

    def zero_grad(self, set_to_none: bool = True):
        for p in self.muon_params:
            p.grad = None if set_to_none else (p.grad.zero_() if p.grad is not None else None)
        if self.aux_opt is not None:
            self.aux_opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        from speed.optim.newton_schulz import (
            batched_zeropower_via_newtonschulz5,
            fused_muon_step_2d,
            zeropower_via_newtonschulz5,
        )

        with self.torch.no_grad():
            for grp in self.groups:
                active = [p for p in grp if p.grad is not None]
                if not active:
                    continue
                if len(active) == 1:
                    p = active[0]
                    g = p.grad
                    buf = self.bufs.get(id(p))
                    if buf is None:
                        buf = self.torch.zeros_like(p)
                        self.bufs[id(p)] = buf
                    if not fused_muon_step_2d(
                        p,
                        g,
                        buf,
                        lr=self.muon_lr,
                        momentum=self.momentum,
                        weight_decay=0.0,
                        nesterov=True,
                        steps=5,
                    ):
                        buf.mul_(self.momentum).add_(g)
                        upd = zeropower_via_newtonschulz5(
                            g.add(buf, alpha=self.momentum), steps=5, out_dtype=p.dtype
                        )
                        scale = max(1.0, p.shape[0] / max(1, p.shape[1])) ** 0.5
                        p.add_(upd, alpha=-self.muon_lr * scale)
                else:
                    ns_in = []
                    for p in active:
                        g = p.grad
                        buf = self.bufs.get(id(p))
                        if buf is None:
                            buf = g.detach().clone()
                            self.bufs[id(p)] = buf
                        else:
                            buf.mul_(self.momentum).add_(g)
                        ns_in.append(g.add(buf, alpha=self.momentum))
                    stacked = self.torch.stack(ns_in, dim=0)
                    upds = batched_zeropower_via_newtonschulz5(stacked, steps=5, out_dtype=active[0].dtype)
                    scale = max(1.0, active[0].shape[0] / max(1, active[0].shape[1])) ** 0.5
                    for idx, p in enumerate(active):
                        p.add_(upds[idx], alpha=-self.muon_lr * scale)
        if self.aux_opt is not None:
            self.aux_opt.step()

    def state_vram_bytes(self) -> int:
        total = sum(b.numel() * b.element_size() for b in self.bufs.values())
        if self.aux_opt is not None:
            for st in self.aux_opt.state.values():
                for v in st.values():
                    if self.torch.is_tensor(v) and v.is_cuda:
                        total += v.numel() * v.element_size()
        return total


def _build_e2e_config(
    *,
    gpu: GpuSpec,
    mixer: str,
    n_layer: int,
    n_embd: int,
    n_head: int,
    batch_size: int = 1,
    seq_len: int,
    logical_chunks: int,
    loop_steps: int,
    checkpoint_mode: str,
    precision: str,
    mtp_enabled: bool,
    block_size: int,
    block_top_m: int,
    hisa_top_k: int,
    route_tile: int,
    gdn2_fuse_in_norm: bool,
    use_te: bool,
    use_flash: bool,
    use_cutce: bool,
    use_liger: bool,
    muon_offload_cpu: bool | str = "auto",
    grad_accum_steps: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Construct a valid GPTConfig instance adapted cleanly to the active GPU."""
    if os.environ.get("UMOLT_ENABLED", "0").strip() == "1" and int(loop_steps) <= 1:
        os.environ["LOOP_STEPS"] = "1"
    os.environ.setdefault("N_LAYER", str(int(n_layer)))
    from speed.landmark.training import LandmarkTrainingGeometry
    from speed.logical_context import LogicalContextGeometry
    from speed.model.config import GPTConfig

    cfg = GPTConfig()
    cc = (gpu.cc_major, gpu.cc_minor)
    can_fp8 = bool(use_te and cc >= (8, 9))
    can_nvfp4 = bool(cc == (12, 0) and n_layer == 32 and n_embd == 1280 and mixer == "kda")

    prec = precision.lower()
    if prec == "auto":
        if can_nvfp4:
            eff_prec = "nvfp4"
        elif can_fp8:
            eff_prec = "fp8"
        else:
            eff_prec = "bf16" if cc >= (8, 0) else "fp16"
    else:
        eff_prec = prec

    if eff_prec == "nvfp4" and not can_nvfp4:
        eff_prec = "fp8" if can_fp8 else ("bf16" if cc >= (8, 0) else "fp16")
    if eff_prec == "fp8" and not can_fp8:
        eff_prec = "bf16" if cc >= (8, 0) else "fp16"

    cfg.vocab_size_requested = 65536
    cfg.vocab_size_multiple = 128
    cfg.vocab_size = 65536
    cfg.block_size = int(seq_len)
    cfg.n_layer = int(n_layer)
    cfg.n_head = int(n_head)
    cfg.n_embd = int(n_embd)
    # U-MoLT-CT1 env controls (matching speed/model/config.py)
    _umolt_on = os.environ.get("UMOLT_ENABLED", "0").strip() == "1"
    cfg.umolt_enabled = _umolt_on
    if _umolt_on:
        _enc_raw = int(os.environ.get("UMOLT_ENCODER_LAYERS", "0") or "0")
        cfg.umolt_encoder_layers = _enc_raw if _enc_raw > 0 else (cfg.n_layer // 2)
        if not (1 <= cfg.umolt_encoder_layers < cfg.n_layer):
            raise ValueError(
                f"UMOLT_ENCODER_LAYERS={cfg.umolt_encoder_layers} must satisfy 1 <= L_E < n_layer={cfg.n_layer}"
            )
        _num_loops_raw = os.environ.get("UMOLT_NUM_LOOPS", "").strip()
        cfg.umolt_num_loops = int(_num_loops_raw) if _num_loops_raw else max(2, int(loop_steps))
        if cfg.umolt_num_loops < 2:
            raise ValueError(f"UMOLT_NUM_LOOPS must be >= 2 when UMOLT_ENABLED=1, got {cfg.umolt_num_loops}")
        _w_raw = os.environ.get("UMOLT_LOOP_LOSS_WEIGHTS", "1,2").strip()
        _w_vals = tuple(float(tok.strip()) for tok in _w_raw.split(",") if tok.strip())
        if len(_w_vals) != cfg.umolt_num_loops or any(w < 0.0 for w in _w_vals) or sum(_w_vals) <= 0.0:
            raise ValueError(
                f"UMOLT_LOOP_LOSS_WEIGHTS={_w_raw!r} must have {cfg.umolt_num_loops} non-negative weights with sum > 0"
            )
        cfg.umolt_loop_loss_weights = _w_vals
        cfg.umolt_detach_loop_feedback = os.environ.get("UMOLT_DETACH_LOOP_FEEDBACK", "1").strip() == "1"
        cfg.umolt_qk_norm = os.environ.get("UMOLT_QK_NORM", "1").strip() == "1"
        cfg.umolt_depth_sources = os.environ.get("UMOLT_DEPTH_SOURCES", "all").strip().lower()
        cfg.umolt_decoder_gdn2_mode = os.environ.get("UMOLT_DECODER_GDN2_MODE", "ct1").strip().lower()
        cfg.loop_steps = 1
    else:
        if int(loop_steps) != 1:
            from speed.model.checkpoint import reject_legacy_loop2_if_configured

            reject_legacy_loop2_if_configured(type("_Cfg", (), {"loop_steps": int(loop_steps)})())
        cfg.loop_steps = 1
    cfg.dropout = 0.0
    cfg.bias = False
    cfg.tie_embeddings = True

    cfg.kimi_linear_enabled = True
    cfg.kda_to_mla_ratio = 3
    cfg.kda_mixer = mixer.lower()
    cfg.gdn2_head_dim = int(os.environ.get("GDN2_HEAD_DIM", "64"))
    cfg.gdn2_expand_v = float(os.environ.get("GDN2_EXPAND_V", "2.0"))
    cfg.gdn2_num_v_heads = int(os.environ.get("GDN2_NUM_V_HEADS", "0") or n_head)
    cfg.gdn2_bw_rank = int(os.environ.get("GDN2_BW_RANK", "128"))
    cfg.gdn2_short_conv_kernel_size = 4
    cfg.gdn2_use_short_conv = True
    cfg.gdn2_allow_neg_eigval = False
    cfg.gdn2_safe_gate = True
    cfg.gdn2_gate_lower_bound = -5.0
    cfg.gdn2_fused = True
    cfg.gdn2_fuse_in_norm = bool(gdn2_fuse_in_norm and use_te)
    cfg.gdn2_decay_precision = "bf16"
    cfg.gdn2_bw_precision = "fp8" if eff_prec == "fp8" else "bf16"
    _out_gate_env = (os.environ.get("GDN2_OUT_GATE_PRECISION") or "").strip().lower()
    cfg.gdn2_out_gate_precision = (
        (_out_gate_env if _out_gate_env else "bf16") if eff_prec == "fp8" else "bf16"
    )
    cfg.kda_head_dim = 128
    cfg.kda_use_fla = True
    cfg.kda_require_fla = False

    # Landmark & logical context geometry (exact train.py calculation)
    cfg.landmark_enabled = True
    cfg.landmark_backend = "triton"
    cfg.landmark_block_size = int(block_size)
    lm_geom = LandmarkTrainingGeometry.from_model_length(
        model_length=cfg.block_size, block_size=cfg.landmark_block_size
    )
    cfg.training_real_context_size = int(lm_geom.real_length)
    cfg.landmark_num_blocks = int(lm_geom.num_blocks)
    cfg.hisa_enabled = bool(int(logical_chunks) > 1 and int(block_top_m) > 0)
    cfg.hisa_block_top_m = int(block_top_m)
    cfg.hisa_token_top_k = int(hisa_top_k)
    cfg.landmark_remote_top_m = int(block_top_m)
    cfg.landmark_remote_route_tile = int(route_tile)
    cfg.landmark_remote_route_query_chunk = 2048

    cfg.logical_context_size = int(seq_len) * int(logical_chunks)
    lc_geom = LogicalContextGeometry.from_total_model_positions(
        chunk_model_positions=cfg.block_size,
        chunk_real_tokens=cfg.training_real_context_size,
        total_model_positions=cfg.logical_context_size,
    )
    cfg.logical_context_chunks = int(lc_geom.chunks)
    cfg.logical_real_context_size = int(lc_geom.total_real_tokens)
    cfg.logical_history_model_positions = int(lc_geom.history_model_positions)

    # MLA dimensions
    cfg.mla_use_nope = True
    cfg.mla_attention_backend = "flash" if use_flash else "sdpa"
    cfg.mla_kv_rank = 256
    cfg.mla_q_rank = 256
    cfg.mla_qk_nope_head_dim = 48
    cfg.mla_qk_rope_head_dim = 16
    cfg.mla_v_head_dim = 64
    cfg.mla_fuse_qkv_rope_pack = True
    cfg.mla_recompute_prefix = "auto"
    cfg.gated_attention_enabled = os.environ.get("GATED_ATTENTION", "1").strip() == "1"
    cfg.gated_attention_position = "sdpa"
    cfg.gated_attention_granularity = (os.environ.get("GATED_ATTENTION_GRANULARITY") or "headwise").strip().lower()
    cfg.gated_attention_head_specific = os.environ.get("GATED_ATTENTION_HEAD_SPECIFIC", "1").strip() == "1"
    cfg.gated_attention_activation = (os.environ.get("GATED_ATTENTION_ACTIVATION") or "sigmoid").strip().lower()

    # Precision & fusion flags (mutually exclusive & Colab-safe)
    cfg.fp8_enabled = (eff_prec == "fp8")
    cfg.sm120_fp4_enabled = (eff_prec == "nvfp4")
    _is_sm120 = (gpu.cc_major, gpu.cc_minor) == (12, 0)
    _sm120_gemm_on = (eff_prec == "fp8") and (
        os.environ.get("SM120_FP8_GEMM", "all").strip().lower() != "0"
    )
    _sm120_native_fp8_on = _is_sm120 and _sm120_gemm_on
    _fp8_recipe_env = (os.environ.get("TE_FP8_RECIPE") or "").strip().lower()
    cfg.fp8_recipe = _fp8_recipe_env if _fp8_recipe_env else "delayed"
    _fp8_fmt_env = (os.environ.get("TE_FP8_FORMAT") or "").strip().lower()
    cfg.fp8_format = _fp8_fmt_env if _fp8_fmt_env else ("e4m3" if _sm120_native_fp8_on else "hybrid")
    _fp8_margin_env = (os.environ.get("TE_FP8_MARGIN") or "").strip()
    if _fp8_margin_env:
        cfg.fp8_margin = int(_fp8_margin_env)
    elif _sm120_native_fp8_on:
        cfg.fp8_margin = 5
    _fp8_scope_env = (os.environ.get("FP8_SCOPE") or "").strip().lower()
    cfg.fp8_scope = _fp8_scope_env if _fp8_scope_env else "mlp_mla_kda_qkv_o"
    _mla_in_fp8 = (eff_prec == "fp8") and (
        cfg.fp8_scope in ("mla_proj", "mlp_mla", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear")
    )
    cfg.mla_qkv_a_precision = (
        os.environ.get("MLA_QKV_A_PRECISION") or ("fp8" if _sm120_gemm_on else "bf16")
    ).strip().lower()
    cfg.gdn2_fgbw_down_precision = (
        os.environ.get("GDN2_FGBW_DOWN_PRECISION") or ("fp8" if _sm120_gemm_on else "bf16")
    ).strip().lower()
    _mla_fused_pipe_env = (os.environ.get("MLA_FUSED_PIPELINE") or "1").strip().lower()
    _mla_slim_act_env = (os.environ.get("MLA_SLIM_SAVED_ACT") or "auto").strip().lower()
    _eff_mla_fp8_slim_act = bool(
        _mla_fused_pipe_env not in ("0", "off", "false")
        and _mla_slim_act_env not in ("0", "off", "false")
        and (_mla_in_fp8 or _mla_slim_act_env in ("1", "true", "on"))
    )
    cfg.mla_fp8_slim_act = _eff_mla_fp8_slim_act
    _mla_gate_env = (os.environ.get("MLA_FUSE_GATE_O_PROJ") or "").strip().lower()
    cfg.mla_fuse_gate_o_proj = (
        (_mla_gate_env in ("1", "true", "yes")) if _mla_gate_env else (not _mla_in_fp8)
    )
    cfg.fp8_include_mtp = (eff_prec == "fp8")
    cfg.fp8_cache_weights = True
    cfg.fp8_require_full_coverage = False
    cfg.fused_mlp_enabled = bool(use_te)
    cfg.fused_mlp_backend = "te"
    cfg.fp8_mlp_compress_act = os.environ.get("FP8_MLP_COMPRESS_ACT", "1") == "1"
    cfg.fp8_mlp_fuse_residual_add = os.environ.get("FP8_MLP_FUSE_RESIDUAL_ADD", "1") == "1"
    cfg.fp8_wgrad_accum_inplace = os.environ.get("FP8_WGRAD_ACCUM_INPLACE", "1") == "1"
    cfg.fuse_rmsnorm = True
    cfg.compile_dense_mlp = False
    cfg.compile_fp8_attention_linears = False

    req_loss = os.environ.get(
        "LOSS_BACKEND", "fused_chunked"
    ).strip().lower()
    if req_loss == "cut" and not use_cutce:
        req_loss = "fused_chunked"
    elif req_loss == "liger" and not use_liger:
        req_loss = "fused_chunked"
    cfg.loss_backend = req_loss
    cfg.lm_head_chunk_size = 512

    # Activation checkpointing (fine-grained Pareto recompute planner when checkpoint_mode='auto')
    ckpt_req = checkpoint_mode.strip().lower()
    ckpt_on = ckpt_req not in ("off", "none", "0", "false")
    _stride_env = (os.environ.get("KDA_BLOCK_CHECKPOINT_STRIDE") or "").strip().lower()
    _kda_ckpt_env = (os.environ.get("KDA_BLOCK_CHECKPOINT") or "").strip().lower()
    _mtp_ckpt_env = (os.environ.get("MTP_CHECKPOINT_BLOCK") or "").strip().lower()
    _gdn2_outer_env = (os.environ.get("GDN2_OUTER_CKPT_LAYERS") or "auto").strip().lower()
    _gdn2_int_mode_env = (os.environ.get("GDN2_INTERNAL_RECOMPUTE_MODE") or "auto").strip().lower()
    _mlp_fc1_env = (os.environ.get("MLP_RECOMPUTE_FC1") or "auto").strip().lower()
    _mlp_fc1_layers_env = (os.environ.get("MLP_RECOMPUTE_FC1_LAYERS") or "auto").strip().lower()
    _mla_pref_env = (os.environ.get("MLA_RECOMPUTE_PREFIX") or "auto").strip().lower()
    _excl_o_env = (os.environ.get("GDN2_CHECKPOINT_EXCLUDE_O_PROJ") or "auto").strip().lower()
    _lr_gates_env = (os.environ.get("GDN2_RECOMPUTE_LOWRANK_GATES") or "auto").strip().lower()
    _save_o_env = (os.environ.get("GDN2_OUTER_SAVE_O_FOR_REPLAY") or "auto").strip().lower()
    from speed.model.config import resolve_recompute_vram_budget_frac

    _budget_raw = os.environ.get("RECOMPUTE_VRAM_BUDGET_FRAC", "auto")
    _budget_frac = resolve_recompute_vram_budget_frac(_budget_raw, int(gpu.vram_gib * (1 << 30)))

    cfg.gdn2_internal_recompute_mode = _gdn2_int_mode_env
    cfg.gdn2_outer_ckpt_layers = _gdn2_outer_env
    cfg.gdn2_recompute_lowrank_gates = _lr_gates_env
    cfg.gdn2_outer_save_o_for_replay = _save_o_env
    cfg.mlp_recompute_fc1 = _mlp_fc1_env
    cfg.mlp_recompute_fc1_layers = _mlp_fc1_layers_env
    cfg.recompute_vram_budget_frac = _budget_frac
    cfg.gdn2_outer_ckpt_ordinals = None
    cfg.gdn2_outer_save_o_ordinals = None
    cfg.gdn2_recompute_lowrank_gates_active = False
    cfg.gdn2_internal_recompute_modes = None
    cfg.mtp_gdn2_internal_recompute_mode = None
    cfg.mlp_recompute_fc1_blocks = None
    cfg.fp8_mlp_outer_ckpt_blocks = None
    cfg.act_offload_mlp = os.environ.get("ACT_OFFLOAD_MLP", "auto").strip().lower()
    cfg.act_offload_prefetch_horizon = int(os.environ.get("ACT_OFFLOAD_PREFETCH_HORIZON", "2"))
    cfg.act_offload_mlp_blocks = None
    cfg.recompute_plan_summary = None
    _fp8_mlp_ckpt_env = os.environ.get(
        "FP8_MLP_CHECKPOINT",
        "auto" if ckpt_on else "0",
    ).strip().lower()

    if not ckpt_on:
        cfg.activation_checkpoint_mode = "off"
        cfg.kda_block_checkpoint = False
        cfg.kda_block_checkpoint_stride = 1
        cfg.mtp_checkpoint_block = False
        cfg.mla_recompute_prefix = "0" if _mla_pref_env in ("", "auto") else _mla_pref_env
        cfg.mlp_recompute_fc1 = "0" if _mlp_fc1_env in ("", "auto") else _mlp_fc1_env
    elif (
        ckpt_req in ("auto", "block")
        and _stride_env in ("", "auto")
        and _kda_ckpt_env in ("", "auto")
        and mixer.lower() == "gdn2"
        and eff_prec != "nvfp4"
    ):
        from speed.model.config import plan_fine_grained_recompute_schedule
        try:
            from speed.model.recompute_planner import resolve_muon_offload_cpu as _resolve_muon_offload_cpu
        except Exception:
            _resolve_muon_offload_cpu = None

        _eff_fp8_mlp_compress = bool(
            cfg.fp8_enabled
            and cfg.fused_mlp_enabled
            and str(cfg.fused_mlp_backend).lower() == "te"
            and cfg.fp8_mlp_compress_act
            and cfg.fp8_recipe in ("delayed", "delayed_scaling", "hybrid", "tensorwise")
        )
        _eff_ce_extra_b = (
            (480 << 20)
            if (
                cfg.loss_backend == "fused_chunked"
                and cfg.fp8_enabled
                and os.environ.get("FUSED_CHUNKED_CE_FP8", "auto").strip().lower() not in ("0", "off", "false")
            )
            else 0
        )
        _planner_loop_steps = (
            (1 if cfg.umolt_detach_loop_feedback else max(1, int(cfg.umolt_num_loops)))
            if cfg.umolt_enabled
            else cfg.loop_steps
        )
        import inspect as _inspect

        _plan_params = _inspect.signature(plan_fine_grained_recompute_schedule).parameters
        _umolt_plan_kw: dict[str, Any] = {}
        if "umolt_enabled" in _plan_params:
            _umolt_plan_kw = {
                "umolt_enabled": bool(cfg.umolt_enabled),
                "umolt_num_loops": int(getattr(cfg, "umolt_num_loops", 2)),
                "umolt_detach_loop_feedback": bool(getattr(cfg, "umolt_detach_loop_feedback", True)),
                "umolt_encoder_layers": int(getattr(cfg, "umolt_encoder_layers", cfg.n_layer // 2)),
            }
        _planner_common = dict(
            kda_mixer=mixer,
            sm120_fp4_enabled=(eff_prec == "nvfp4"),
            n_layer=cfg.n_layer,
            n_embd=cfg.n_embd,
            n_head=cfg.n_head,
            head_dim=cfg.gdn2_head_dim,
            kda_to_mla_ratio=cfg.kda_to_mla_ratio,
            batch_size=batch_size,
            seq_len=seq_len,
            logical_chunks=cfg.logical_context_chunks,
            loop_steps=_planner_loop_steps,
            mtp_enabled=bool(mtp_enabled),
            total_vram_bytes=int(gpu.vram_gib * (1 << 30)),
            budget_frac=_budget_frac,
            gdn2_outer_ckpt_layers=_gdn2_outer_env,
            gdn2_internal_recompute_mode=_gdn2_int_mode_env,
            mlp_recompute_fc1=_mlp_fc1_env,
            mlp_recompute_fc1_layers=_mlp_fc1_layers_env,
            mlp_fc1_supported=not (bool(cfg.fused_mlp_enabled) and str(cfg.fused_mlp_backend).lower() == "te"),
            mla_recompute_prefix=_mla_pref_env,
            mtp_checkpoint_block=_mtp_ckpt_env if _mtp_ckpt_env else "auto",
            gdn2_exclude_o_proj=_excl_o_env,
            gdn2_recompute_lowrank_gates=_lr_gates_env,
            gdn2_outer_save_o=_save_o_env,
            expand_v=cfg.gdn2_expand_v,
            gdn2_bw_rank=cfg.gdn2_bw_rank,
            fp8_mlp_compress_act=_eff_fp8_mlp_compress,
            extra_ce_scratch_b=_eff_ce_extra_b,
            gdn2_skip_core_tier=os.environ.get("GDN2_RECOMPUTE_SKIP_CORE", "auto"),
            mla_fp8_slim_act=_eff_mla_fp8_slim_act,
            fp8_mlp_checkpoint=_fp8_mlp_ckpt_env,
            sm120_fp8_mlp_epilogue=(
                (os.environ["SM120_FP8_MLP_EPILOGUE"].strip() == "1")
                if "SM120_FP8_MLP_EPILOGUE" in os.environ
                else _sm120_native_fp8_on
            ),
            act_offload_mlp=cfg.act_offload_mlp,
            act_offload_prefetch_horizon=cfg.act_offload_prefetch_horizon,
            **_umolt_plan_kw,
        )
        if _resolve_muon_offload_cpu is not None:
            resolved_offload, plan = _resolve_muon_offload_cpu(
                muon_offload_cpu,
                grad_accum_steps=grad_accum_steps,
                **_planner_common,
            )
        else:
            resolved_offload = (
                bool(muon_offload_cpu)
                if isinstance(muon_offload_cpu, bool)
                else (str(muon_offload_cpu).strip().lower() not in ("0", "false", "no"))
            )
            plan = plan_fine_grained_recompute_schedule(
                muon_offload_cpu=resolved_offload, **_planner_common
            )
        cfg.muon_offload_cpu = bool(resolved_offload)
        outer_ords = plan["gdn2_outer_ckpt_ordinals"]
        cfg.gdn2_outer_ckpt_ordinals = outer_ords if outer_ords else None
        save_o_ords = plan["gdn2_outer_save_o_ordinals"]
        cfg.gdn2_outer_save_o_ordinals = save_o_ords if save_o_ords else None
        cfg.gdn2_recompute_lowrank_gates_active = bool(plan["gdn2_recompute_lowrank_gates_active"])
        cfg.gdn2_internal_recompute_modes = plan["gdn2_internal_recompute_modes"]
        cfg.mtp_gdn2_internal_recompute_mode = plan["mtp_gdn2_internal_recompute_mode"]
        mlp_blks = plan["mlp_recompute_fc1_blocks"]
        cfg.mlp_recompute_fc1_blocks = mlp_blks if mlp_blks else None
        cfg.fp8_mlp_outer_ckpt_blocks = plan["fp8_mlp_outer_ckpt_blocks"]
        _ao_blks = plan.get("act_offload_mlp_blocks") or ()
        cfg.act_offload_mlp_blocks = _ao_blks if _ao_blks else None
        cfg.mla_recompute_prefix = plan["mla_recompute_prefix"]
        cfg.gdn2_checkpoint_exclude_o_proj = plan["gdn2_exclude_o_proj"]
        cfg.mtp_checkpoint_block = bool(plan["mtp_checkpoint_block"])
        cfg.kda_block_checkpoint = len(outer_ords) > 0
        cfg.kda_block_checkpoint_stride = 1
        cfg.activation_checkpoint_mode = (
            "block" if (cfg.kda_block_checkpoint or cfg.mtp_checkpoint_block) else "off"
        )
        cfg.recompute_plan_summary = plan["summary"]
    else:
        cfg.activation_checkpoint_mode = "block"
        cfg.kda_block_checkpoint = True if _kda_ckpt_env in ("", "auto") else (_kda_ckpt_env == "1")
        if _stride_env not in ("", "auto"):
            cfg.kda_block_checkpoint_stride = max(1, int(_stride_env))
        elif mixer.lower() == "gdn2" and eff_prec != "nvfp4":
            from speed.model.config import resolve_default_gdn2_checkpoint_stride
            cfg.kda_block_checkpoint_stride = resolve_default_gdn2_checkpoint_stride(
                kda_mixer=mixer,
                sm120_fp4_enabled=(eff_prec == "nvfp4"),
                n_layer=cfg.n_layer,
                kda_to_mla_ratio=cfg.kda_to_mla_ratio,
                batch_size=batch_size,
                seq_len=seq_len,
                n_head=cfg.n_head,
                head_dim=cfg.gdn2_head_dim,
            )
        else:
            cfg.kda_block_checkpoint_stride = 1
        cfg.mtp_checkpoint_block = True if _mtp_ckpt_env in ("", "auto") else (_mtp_ckpt_env == "1")
        cfg.mla_recompute_prefix = _mla_pref_env if _mla_pref_env else "auto"
        cfg.gdn2_checkpoint_exclude_o_proj = _excl_o_env if _excl_o_env else "auto"
    cfg.kda_block_checkpoint_offset = int(os.environ.get("KDA_BLOCK_CHECKPOINT_OFFSET", "0")) % cfg.kda_block_checkpoint_stride
    cfg.mla_block_checkpoint = bool(cfg.activation_checkpoint_mode != "off")
    cfg.fp8_mlp_checkpoint = os.environ.get(
        "FP8_MLP_CHECKPOINT",
        "auto" if cfg.activation_checkpoint_mode != "off" else "0",
    ).strip().lower()

    # MTP & Loss
    cfg.mtp_enabled = bool(mtp_enabled)
    cfg.mtp_depth = 1
    cfg.mtp_loss_weight = 0.1
    cfg.mtp_compile = False
    _mtp_pad_default = 16 if (cfg.fp8_enabled and cfg.fp8_include_mtp) else 1
    _mtp_pad = max(1, int(os.environ.get("MTP_PAD_TO_MULTIPLE", str(_mtp_pad_default))))
    if cfg.fp8_enabled and cfg.fp8_include_mtp and (_mtp_pad % 16 != 0):
        _mtp_pad = ((_mtp_pad + 15) // 16) * 16
    cfg.mtp_pad_to_multiple = _mtp_pad

    meta = {
        "effective_precision": eff_prec,
        "fp8_scope": cfg.fp8_scope,
        "mla_qkv_a_precision": cfg.mla_qkv_a_precision,
        "mla_fp8_slim_act": cfg.mla_fp8_slim_act,
        "gated_attention_granularity": cfg.gated_attention_granularity,
        "loss_backend": cfg.loss_backend,
        "fused_mlp_enabled": cfg.fused_mlp_enabled,
        "gdn2_fuse_in_norm": cfg.gdn2_fuse_in_norm,
        "gdn2_head_dim": cfg.gdn2_head_dim,
        "gdn2_expand_v": cfg.gdn2_expand_v,
        "gdn2_bw_rank": cfg.gdn2_bw_rank,
        "training_real_context_size": cfg.training_real_context_size,
        "logical_context_size": cfg.logical_context_size,
        "logical_context_chunks": cfg.logical_context_chunks,
        "checkpoint_mode": cfg.activation_checkpoint_mode,
        "kda_block_checkpoint": cfg.kda_block_checkpoint,
        "kda_block_checkpoint_stride": cfg.kda_block_checkpoint_stride,
        "mtp_checkpoint_block": cfg.mtp_checkpoint_block,
        "recompute_plan": cfg.recompute_plan_summary,
        "umolt_enabled": bool(cfg.umolt_enabled),
        "umolt_encoder_layers": int(getattr(cfg, "umolt_encoder_layers", 0)) if cfg.umolt_enabled else 0,
        "umolt_num_loops": int(getattr(cfg, "umolt_num_loops", 1)) if cfg.umolt_enabled else 1,
        "umolt_loop_loss_weights": list(getattr(cfg, "umolt_loop_loss_weights", ())) if cfg.umolt_enabled else [],
        "umolt_detach_loop_feedback": bool(getattr(cfg, "umolt_detach_loop_feedback", True)) if cfg.umolt_enabled else False,
        "umolt_depth_sources": str(getattr(cfg, "umolt_depth_sources", "all")) if cfg.umolt_enabled else "",
    }
    return cfg, meta


def _read_cgroup_cpu_stat() -> dict[str, int]:
    """Read Linux cgroup v2/v1 CPU throttle counters (best-effort, empty on non-Linux)."""
    out: dict[str, int] = {}
    for p in (Path("/sys/fs/cgroup/cpu.stat"), Path("/sys/fs/cgroup/cpu/cpu.stat")):
        try:
            if not p.is_file():
                continue
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit():
                    out[parts[0]] = int(parts[1])
            if out:
                return out
        except Exception:
            continue
    return out


def _read_proc_cpu_ticks() -> dict[str, int]:
    """Read Linux /proc/stat aggregate CPU ticks (incl. steal/iowait for shared-host detection)."""
    try:
        with open("/proc/stat", "r", encoding="utf-8", errors="ignore") as f:
            first = f.readline().split()
        if not first or first[0] != "cpu" or len(first) < 5:
            return {}
        names = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
        return {k: int(first[i + 1]) for i, k in enumerate(names) if i + 1 < len(first)}
    except Exception:
        return {}


def _read_proc_meminfo_mib() -> dict[str, float]:
    """Read Linux /proc/meminfo RAM, Swap, and Mlocked (pinned host memory) in MiB."""
    wanted = {
        "MemTotal": "mem_total_mib",
        "MemAvailable": "mem_avail_mib",
        "SwapTotal": "swap_total_mib",
        "SwapFree": "swap_free_mib",
        "Mlocked": "mlocked_mib",
    }
    out: dict[str, float] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0].rstrip(":")
                    if key in wanted and parts[1].isdigit():
                        out[wanted[key]] = round(int(parts[1]) / 1024.0, 1)
    except Exception:
        pass
    return out


def _run_python_cpu_microbench() -> float:
    """Deterministic ~10-15ms pure-Python CPU loop to detect host CPU throttling/starvation."""
    t0 = time.perf_counter()
    acc = 0
    for i in range(150_000):
        acc ^= (i * 31) ^ (i >> 3)
    _ = acc
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _snapshot_cuda_alloc_stats(torch_mod: Any) -> dict[str, Any]:
    """Read PyTorch CUDA Caching Allocator counters (host-side atomic read, zero GPU sync)."""
    try:
        st = torch_mod.cuda.memory_stats()
    except Exception:
        return {}
    return {
        "num_alloc_retries": int(st.get("num_alloc_retries", 0)),
        "num_ooms": int(st.get("num_ooms", 0)),
        "segment_alloc": int(st.get("segment.all.allocated", 0)),
        "segment_free": int(st.get("segment.all.freed", 0)),
        "segment_current": int(st.get("segment.all.current", 0)),
        "alloc_calls": int(st.get("allocation.all.allocated", 0)),
        "free_calls": int(st.get("allocation.all.freed", 0)),
        "inactive_split_bytes_peak_mib": round(
            float(st.get("inactive_split_bytes.all.peak", 0)) / (1024.0 ** 2), 1
        ),
        "inactive_split_count_peak": int(st.get("inactive_split.all.peak", 0)),
        "oversize_allocations_peak": int(st.get("oversize_allocations.peak", 0)),
        "active_bytes_peak_mib": round(
            float(st.get("active_bytes.all.peak", 0)) / (1024.0 ** 2), 1
        ),
    }


def _compute_gpu_idle_gaps(
    named_intervals: list[tuple[float, float, str]],
    *,
    top_n: int = 10,
) -> dict[str, Any]:
    """Find largest inter-kernel GPU idle gaps from exact Kineto device timestamps (us)."""
    if len(named_intervals) < 2:
        return {
            "count_gt_1ms": 0,
            "count_gt_10ms": 0,
            "total_gt_1ms_ms": 0.0,
            "top_gaps": [],
        }
    ordered = sorted(named_intervals, key=lambda x: (x[0], x[1]))
    t0 = ordered[0][0]
    cur_end = ordered[0][1]
    cur_end_name = ordered[0][2]
    gaps: list[dict[str, Any]] = []
    cnt_1ms = 0
    cnt_10ms = 0
    tot_1ms_us = 0.0
    for s_us, e_us, kname in ordered[1:]:
        if s_us > cur_end:
            gap_us = s_us - cur_end
            if gap_us >= 1000.0:
                cnt_1ms += 1
                tot_1ms_us += gap_us
                if gap_us >= 10_000.0:
                    cnt_10ms += 1
                gaps.append(
                    {
                        "offset_ms": round((cur_end - t0) / 1000.0, 2),
                        "gap_ms": round(gap_us / 1000.0, 3),
                        "before_kernel": cur_end_name[:72],
                        "after_kernel": kname[:72],
                    }
                )
            cur_end = e_us
            cur_end_name = kname
        elif e_us > cur_end:
            cur_end = e_us
            cur_end_name = kname
    gaps.sort(key=lambda g: -g["gap_ms"])
    return {
        "count_gt_1ms": cnt_1ms,
        "count_gt_10ms": cnt_10ms,
        "total_gt_1ms_ms": round(tot_1ms_us / 1000.0, 2),
        "top_gaps": gaps[:top_n],
    }


def _is_cuda_runtime_api_name(name: str) -> bool:
    n = name.strip()
    return (
        n.startswith("cuda")
        or n.startswith("cuMem")
        or n.startswith("cuLaunch")
        or n.startswith("cuStream")
        or n.startswith("cuEvent")
        or n.startswith("cuCtx")
        or "c10::cuda::CUDACachingAllocator" in n
    )


def _parse_cupti_profiler(prof, wall_ms: float) -> dict[str, Any]:
    """Extract true GPU busy %, CPU bubble %, idle gaps, CUDA runtime APIs & Top-20 kernels."""
    intervals: list[tuple[float, float]] = []
    named_intervals: list[tuple[float, float, str]] = []
    cat_us: dict[str, float] = {}
    cat_calls: dict[str, int] = {}
    kernel_agg: dict[str, dict[str, Any]] = {}
    cpu_api_agg: dict[str, dict[str, Any]] = {}
    micro_launches = 0
    total_launches = 0

    def _record_kernel(name: str, s_us: float, e_us: float) -> None:
        nonlocal micro_launches, total_launches
        ev_dur = e_us - s_us
        if ev_dur <= 0.0:
            return
        intervals.append((s_us, e_us))
        named_intervals.append((s_us, e_us, name))
        total_launches += 1
        if ev_dur < 10.0:
            micro_launches += 1
        cat = categorize_kernel_name(name)
        cat_us[cat] = cat_us.get(cat, 0.0) + ev_dur
        cat_calls[cat] = cat_calls.get(cat, 0) + 1
        rec = kernel_agg.get(name)
        if rec is None:
            rec = {
                "name": name,
                "category": cat,
                "calls": 0,
                "total_us": 0.0,
                "min_us": ev_dur,
                "max_us": ev_dur,
                "micro_lt10us_calls": 0,
                "sub50us_calls": 0,
            }
            kernel_agg[name] = rec
        rec["calls"] += 1
        rec["total_us"] += ev_dur
        if ev_dur < rec["min_us"]:
            rec["min_us"] = ev_dur
        if ev_dur > rec["max_us"]:
            rec["max_us"] = ev_dur
        if ev_dur < 10.0:
            rec["micro_lt10us_calls"] += 1
        if ev_dur < 50.0:
            rec["sub50us_calls"] += 1

    # 1) Prefer raw Kineto device events (exact GPU hardware timestamps across PyTorch 2.1-2.7+)
    kineto_events = []
    try:
        inner = getattr(prof, "profiler", prof)
        kres = getattr(inner, "kineto_results", None)
        if kres is not None and hasattr(kres, "events"):
            kineto_events = list(kres.events())
    except Exception:
        kineto_events = []

    for ev in kineto_events:
        try:
            dt_obj = ev.device_type() if callable(getattr(ev, "device_type", None)) else getattr(ev, "device_type", "")
            dt_str = str(dt_obj).upper()
            if callable(getattr(ev, "start_ns", None)) and callable(getattr(ev, "duration_ns", None)):
                s_us = float(ev.start_ns()) / 1000.0
                dur_us = float(ev.duration_ns()) / 1000.0
            elif callable(getattr(ev, "start_us", None)) and callable(getattr(ev, "duration_us", None)):
                s_us = float(ev.start_us())
                dur_us = float(ev.duration_us())
            else:
                continue
            if dur_us <= 0.0:
                continue
            name_attr = getattr(ev, "name", "<unknown>")
            name = str(name_attr() if callable(name_attr) else name_attr)
            if "CUDA" not in dt_str:
                if _is_cuda_runtime_api_name(name):
                    arec = cpu_api_agg.get(name)
                    if arec is None:
                        arec = {"name": name, "calls": 0, "total_us": 0.0, "max_us": 0.0}
                        cpu_api_agg[name] = arec
                    arec["calls"] += 1
                    arec["total_us"] += dur_us
                    if dur_us > arec["max_us"]:
                        arec["max_us"] = dur_us
                continue
            # Skip synthetic PyTorch CPU/multi-stream annotation ranges mis-tagged as CUDA
            if name.startswith("Optimizer.step#"):
                continue
            _record_kernel(name, s_us, s_us + dur_us)
        except Exception:
            continue

    # 2) Fallback: torch.profiler FunctionEvents (prof.events())
    if total_launches == 0:
        try:
            raw_events = list(prof.events())
        except Exception:
            raw_events = []
        for ev in raw_events:
            dev_type = str(getattr(ev, "device_type", ""))
            is_cuda_ev = ("CUDA" in dev_type.upper()) or getattr(ev, "is_cuda", False)
            if not is_cuda_ev:
                continue
            tr = getattr(ev, "time_range", None)
            if tr is not None and tr.end > tr.start:
                name = str(getattr(ev, "name", "<unknown>"))
                _record_kernel(name, float(tr.start), float(tr.end))

    # 3) Last-resort fallback: key_averages() (no exact interval overlap info)
    if total_launches == 0:
        try:
            for ka in prof.key_averages():
                cuda_us = float(getattr(ka, "self_device_time_total", getattr(ka, "self_cuda_time_total", 0.0)) or 0.0)
                if cuda_us <= 0:
                    continue
                name = str(getattr(ka, "key", "<unknown>"))
                calls = int(getattr(ka, "count", 1) or 1)
                cat = categorize_kernel_name(name)
                cat_us[cat] = cat_us.get(cat, 0.0) + cuda_us
                cat_calls[cat] = cat_calls.get(cat, 0) + calls
                total_launches += calls
                avg_us = cuda_us / max(1, calls)
                if avg_us < 10.0:
                    micro_launches += calls
                kernel_agg[name] = {
                    "name": name,
                    "category": cat,
                    "calls": calls,
                    "total_us": cuda_us,
                    "min_us": avg_us,
                    "max_us": avg_us,
                    "micro_lt10us_calls": calls if avg_us < 10.0 else 0,
                    "sub50us_calls": calls if avg_us < 50.0 else 0,
                }
        except Exception:
            pass

    merged_busy_us, sum_kernel_us, span_us = merge_intervals(intervals)
    if sum_kernel_us <= 0:
        sum_kernel_us = sum(cat_us.values())
    wall_us = max(wall_ms * 1000.0, span_us, merged_busy_us, 1.0)

    if merged_busy_us > 0:
        gpu_active_pct = min(100.0, 100.0 * merged_busy_us / wall_us)
        cpu_bubble_pct = max(0.0, 100.0 - gpu_active_pct)
        overlap_ratio = sum_kernel_us / merged_busy_us
        exact_intervals = True
    else:
        gpu_active_pct = min(100.0, 100.0 * sum_kernel_us / wall_us)
        cpu_bubble_pct = max(0.0, 100.0 - gpu_active_pct)
        overlap_ratio = 1.0
        exact_intervals = False

    sum_k_safe = max(1.0, sum_kernel_us)
    categories = []
    for cat, us in sorted(cat_us.items(), key=lambda kv: -kv[1]):
        categories.append({
            "category": cat,
            "total_ms": round(us / 1000.0, 3),
            "share_pct": round(100.0 * us / sum_k_safe, 1),
            "calls": cat_calls.get(cat, 0),
        })

    sorted_kernels = sorted(kernel_agg.values(), key=lambda r: -r["total_us"])
    top_kernels = []
    for rec in sorted_kernels[:20]:
        top_kernels.append({
            "name": rec["name"][:96],
            "category": rec["category"],
            "calls": rec["calls"],
            "total_ms": round(rec["total_us"] / 1000.0, 3),
            "share_pct": round(100.0 * rec["total_us"] / sum_k_safe, 1),
            "avg_us": round(rec["total_us"] / max(1, rec["calls"]), 1),
        })

    all_kernels = []
    for rec in sorted_kernels:
        all_kernels.append({
            "name": rec["name"][:160],
            "category": rec["category"],
            "calls": rec["calls"],
            "total_ms": round(rec["total_us"] / 1000.0, 3),
            "share_pct": round(100.0 * rec["total_us"] / sum_k_safe, 2),
            "avg_us": round(rec["total_us"] / max(1, rec["calls"]), 2),
            "min_us": round(float(rec.get("min_us", 0.0)), 2),
            "max_us": round(float(rec.get("max_us", 0.0)), 2),
            "micro_lt10us_calls": int(rec.get("micro_lt10us_calls", 0)),
            "sub50us_calls": int(rec.get("sub50us_calls", 0)),
        })

    # 4) CPU self-time Top-15 + CUDA Runtime/Driver API summary (catches cudaMalloc/cudaFree/sync/launch stalls)
    cpu_runtime_top: list[dict[str, Any]] = []
    try:
        if hasattr(prof, "key_averages"):
            ka_list = list(prof.key_averages())
            cpu_rows: list[dict[str, Any]] = []
            for ka in ka_list:
                self_cpu_us = float(getattr(ka, "self_cpu_time_total", 0.0) or 0.0)
                if self_cpu_us <= 0.0:
                    continue
                kname = str(getattr(ka, "key", "<unknown>"))
                calls = int(getattr(ka, "count", 1) or 1)
                cpu_rows.append(
                    {
                        "name": kname[:96],
                        "calls": calls,
                        "self_cpu_ms": round(self_cpu_us / 1000.0, 3),
                        "avg_self_us": round(self_cpu_us / max(1, calls), 1),
                    }
                )
                if not cpu_api_agg and _is_cuda_runtime_api_name(kname):
                    cpu_api_agg[kname] = {
                        "name": kname,
                        "calls": calls,
                        "total_us": self_cpu_us,
                        "max_us": self_cpu_us / max(1, calls),
                    }
            cpu_rows.sort(key=lambda r: -r["self_cpu_ms"])
            cpu_runtime_top = cpu_rows[:15]
    except Exception:
        cpu_runtime_top = []

    cuda_api_summary = [
        {
            "name": rec["name"][:96],
            "calls": int(rec["calls"]),
            "total_ms": round(rec["total_us"] / 1000.0, 3),
            "avg_us": round(rec["total_us"] / max(1, rec["calls"]), 1),
            "max_us": round(rec["max_us"], 1),
        }
        for rec in sorted(cpu_api_agg.values(), key=lambda r: -r["total_us"])[:15]
    ]
    idle_gaps = _compute_gpu_idle_gaps(named_intervals, top_n=10)

    return {
        "exact_interval_union": exact_intervals,
        "wall_ms": round(wall_us / 1000.0, 3),
        "gpu_merged_busy_ms": round(merged_busy_us / 1000.0, 3),
        "sum_kernel_ms": round(sum_kernel_us / 1000.0, 3),
        "gpu_active_pct": round(gpu_active_pct, 1),
        "cpu_bubble_pct": round(cpu_bubble_pct, 1),
        "stream_overlap_ratio": round(overlap_ratio, 3),
        "total_kernel_launches": total_launches,
        "avg_kernel_us": round(sum_kernel_us / max(1, total_launches), 1),
        "micro_kernel_lt10us_pct": round(100.0 * micro_launches / max(1, total_launches), 1),
        "categories": categories,
        "top_kernels": top_kernels,
        "all_kernels": all_kernels,
        "cuda_api_summary": cuda_api_summary,
        "cpu_runtime_top": cpu_runtime_top,
        "idle_gaps": idle_gaps,
    }


def run_e2e_anatomy(
    torch_mod,
    gpu: GpuSpec,
    calib: dict[str, Any],
    env_diag: dict[str, Any],
    *,
    mixer: str,
    e2e_layers: int,
    n_embd: int,
    n_head: int,
    batch_size: int,
    grad_accum: int = 1,
    muon_offload: str = "auto",
    seq_len: int,
    logical_chunks: int,
    loop_steps: int,
    checkpoint_mode: str,
    precision: str,
    mtp_enabled: bool,
    block_size: int,
    block_top_m: int,
    hisa_top_k: int,
    route_tile: int,
    gdn2_fuse_in_norm: bool,
    dtype,
    warmup_steps: int,
    timed_steps: int,
    enable_cupti: bool,
    enable_nvml: bool,
    trace_out: str | None,
    real_data: bool = False,
    fetch_mb: float = 2.0,
    repo_root: Path | None = None,
    dist_ctx: Any = None,
    ddp_bucket_mb: float = 64.0,
) -> dict[str, Any]:
    """Run a real end-to-end training step anatomy with Event breakdown, CUPTI, NVML, and VRAM."""
    from speed.runtime.distributed import (
        DistContext,
        allreduce_model_grads,
        allreduce_step_scalars,
        broadcast_model_params,
        dist_barrier,
        get_ddp_stats,
        reset_ddp_stats,
    )

    if dist_ctx is None:
        dist_ctx = DistContext()
    device_str = f"cuda:{dist_ctx.local_rank}" if dist_ctx.enabled else "cuda"
    nvml_dev_idx = resolve_nvml_device_index(dist_ctx.local_rank)
    ddp_bucket_mb = float(ddp_bucket_mb)

    res: dict[str, Any] = {
        "status": "ok",
        "errors": [],
        "config": {},
        "distributed": {
            "enabled": bool(dist_ctx.enabled),
            "world_size": int(dist_ctx.world_size),
            "rank": int(dist_ctx.rank),
            "local_rank": int(dist_ctx.local_rank),
            "nvml_device_index": int(nvml_dev_idx),
            "backend": str(dist_ctx.backend),
            "bucket_mb": ddp_bucket_mb,
        },
        "install_summary": {},
        "data_pipeline": {},
        "flops_model": {},
        "step_timing": {},
        "per_chunk_ms": [],
        "projected_32l": {},
        "cupti": {},
        "nvml": {},
        "vram": {},
        "saved_tensors": {},
        "runtime_counters": {},
    }

    backends = env_diag.get("backends", {})
    use_te = bool(backends.get("transformer_engine", {}).get("available"))
    use_flash = bool(backends.get("flash_attn", {}).get("available"))
    use_cutce = bool(backends.get("cut_cross_entropy", {}).get("available"))
    use_liger = bool(backends.get("liger_kernel", {}).get("available"))

    model = None
    optimizer = None
    real_stream = None
    nvml = NVMLHardwareMonitor(device_index=nvml_dev_idx, interval_s=0.05, enabled=enable_nvml)

    if str(mixer).strip().lower() == "gdn2":
        # Match production speed/runtime/bootstrap.py defaults without overriding explicit user env vars.
        os.environ.setdefault("GDN2_INTRACARD_CP", "1")
        os.environ.setdefault("GDN2_INTRACARD_CP_CACHE", "1")
        os.environ.setdefault("GDN2_INTRACARD_CP_PARTITIONS", "auto")
        os.environ.setdefault("GDN2_INTRACARD_CP_REUSE_REPLAY", "1")
        os.environ.setdefault("TE_FP8_REDUCE_AMAX", "auto")
        os.environ.setdefault("STEP_BOUNDARY_GC", "1")
        os.environ.setdefault("STEP_BOUNDARY_GC_INTERVAL", "50")
        os.environ.setdefault("ACT_OFFLOAD_MLP", "auto")
        os.environ.setdefault("ACT_OFFLOAD_PREFETCH_HORIZON", "2")
        os.environ.setdefault("ACT_OFFLOAD_MIN_MIB", "8")
        os.environ.setdefault("ACT_OFFLOAD_MAX_GIB", "auto")
        os.environ.setdefault("ACT_OFFLOAD_REQUIRE", "0")
        if (
            (gpu.cc_major, gpu.cc_minor) == (12, 0)
            and str(precision).strip().lower() in ("auto", "fp8")
        ):
            os.environ.setdefault("SM120_FP8_GEMM", "all")
            if os.environ.get("SM120_FP8_GEMM", "0").strip().lower() != "0":
                os.environ.setdefault("SM120_FP8_GEMM_MODE", "p8_k256")
                os.environ.setdefault("TE_FP8_FORMAT", "e4m3")
                os.environ.setdefault("TE_FP8_MARGIN", "5")
                os.environ.setdefault("SM120_FP8_MLP_EPILOGUE", "1")
                os.environ.setdefault("MLA_SM120_FP8_ATTN", "all")
                os.environ.setdefault("SM120_FP8_CE_FWD", "1")
                os.environ.setdefault("SM120_FP8_CE_FWD_MODE", "f32_ctrl")

    if os.environ.get("UMOLT_ENABLED", "0").strip() == "1" and int(loop_steps) <= 1:
        os.environ["LOOP_STEPS"] = "1"
    os.environ.setdefault("N_LAYER", str(int(e2e_layers)))

    try:
        from speed.loss.linear_ce import (
            compute_lm_loss_eager,
            compute_main_mtp_cutce_eager,
            get_loss_backend_state,
            reset_loss_backend_state,
        )
        from speed.model.gpt import GPT
        from speed.optim.composite import split_muon_aux_params
        from speed.optimize import install_model_optimizations
        from speed.runtime.step_ops import StepBoundaryGC, clip_and_scale_gradients

        reset_loss_backend_state()

        _muon_offload_arg: bool | str = (
            os.environ.get("MUON_OFFLOAD_CPU", "auto").strip().lower()
            if muon_offload == "auto"
            else muon_offload
        )
        grad_accum = max(1, int(grad_accum))

        cfg, cfg_meta = _build_e2e_config(
            gpu=gpu,
            mixer=mixer,
            n_layer=e2e_layers,
            n_embd=n_embd,
            n_head=n_head,
            batch_size=batch_size,
            seq_len=seq_len,
            logical_chunks=logical_chunks,
            loop_steps=loop_steps,
            checkpoint_mode=checkpoint_mode,
            precision=precision,
            mtp_enabled=mtp_enabled,
            block_size=block_size,
            block_top_m=block_top_m,
            hisa_top_k=hisa_top_k,
            route_tile=route_tile,
            gdn2_fuse_in_norm=gdn2_fuse_in_norm,
            use_te=use_te,
            use_flash=use_flash,
            use_cutce=use_cutce,
            use_liger=use_liger,
            muon_offload_cpu=_muon_offload_arg,
            grad_accum_steps=grad_accum,
        )
        use_muon_offload = bool(
            getattr(
                cfg,
                "muon_offload_cpu",
                (muon_offload == "1") or (muon_offload == "auto" and (gpu.cc_major, gpu.cc_minor) == (12, 0)),
            )
        )
        per_gpu_eff_tokens = batch_size * grad_accum * cfg.block_size * cfg.logical_context_chunks
        res["config"] = {
            "mixer": cfg.kda_mixer,
            "n_layer": cfg.n_layer,
            "n_embd": cfg.n_embd,
            "n_head": cfg.n_head,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "world_size": int(dist_ctx.world_size),
            "global_grad_accum": grad_accum * int(dist_ctx.world_size),
            "per_gpu_effective_batch_tokens": per_gpu_eff_tokens,
            "effective_batch_tokens": per_gpu_eff_tokens * int(dist_ctx.world_size),
            "ddp_backend": str(dist_ctx.backend),
            "ddp_bucket_mb": ddp_bucket_mb,
            "muon_ns_algo": os.environ.get("MUON_NS_ALGO", "turbo_aol"),
            "muon_turbo_steps": os.environ.get("MUON_TURBO_STEPS", "auto"),
            "seq_len": cfg.block_size,
            "real_seq_len": cfg.training_real_context_size,
            "logical_chunks": cfg.logical_context_chunks,
            "loop_steps": cfg.loop_steps,
            "umolt_enabled": bool(cfg.umolt_enabled),
            "umolt_encoder_layers": int(getattr(cfg, "umolt_encoder_layers", 0)),
            "umolt_num_loops": int(getattr(cfg, "umolt_num_loops", 1)),
            "umolt_detach_loop_feedback": bool(getattr(cfg, "umolt_detach_loop_feedback", True)),
            "umolt_loop_loss_weights": list(getattr(cfg, "umolt_loop_loss_weights", ())),
            "effective_layers": (
                int(cfg.umolt_encoder_layers) * int(cfg.umolt_num_loops)
                + (int(cfg.n_layer) - int(cfg.umolt_encoder_layers))
                * sum(
                    1
                    for r, w in enumerate(cfg.umolt_loop_loss_weights)
                    if (float(w) > 0.0) or ((r == int(cfg.umolt_num_loops) - 1) and bool(cfg.mtp_enabled))
                )
                if cfg.umolt_enabled
                else int(cfg.n_layer) * max(1, int(cfg.loop_steps))
            ),
            "mtp_enabled": cfg.mtp_enabled,
            "fp8_format": getattr(cfg, "fp8_format", "hybrid"),
            "fp8_margin": int(getattr(cfg, "fp8_margin", 0)),
            "te_fp8_reduce_amax": os.environ.get("TE_FP8_REDUCE_AMAX", "auto"),
            "sm120_fp8_gemm": os.environ.get("SM120_FP8_GEMM", "0"),
            "sm120_fp8_gemm_mode": os.environ.get("SM120_FP8_GEMM_MODE", "p8_k256"),
            "sm120_fp8_gemm_tile": os.environ.get("SM120_FP8_GEMM_TILE", "auto"),
            "sm120_fp8_split_k": os.environ.get("SM120_FP8_SPLIT_K", "1"),
            "sm120_fp8_mlp_epilogue": os.environ.get("SM120_FP8_MLP_EPILOGUE", "0"),
            "mla_sm120_fp8_attn": os.environ.get("MLA_SM120_FP8_ATTN", "0"),
            "mla_sm120_fp8_accum": os.environ.get("MLA_SM120_FP8_ACCUM", "f16_safe"),
            "step_boundary_gc": os.environ.get("STEP_BOUNDARY_GC", "1"),
            "step_boundary_gc_interval": os.environ.get("STEP_BOUNDARY_GC_INTERVAL", "50"),
            "hisa_top_k": cfg.hisa_token_top_k,
            "block_top_m": cfg.landmark_remote_top_m,
            "route_tile": cfg.landmark_remote_route_tile,
            **cfg_meta,
        }

        _cleanup_cuda(torch_mod)
        torch_mod.cuda.reset_peak_memory_stats()
        vram_before_model = torch_mod.cuda.memory_allocated()

        torch_mod.manual_seed(42)
        model = GPT(cfg).to(device=device_str, dtype=dtype)
        # Keep FP32 gate scalars matching train.py
        for m in model.modules():
            if hasattr(m, "A_log") and torch_mod.is_tensor(m.A_log):
                m.A_log.data = m.A_log.data.float()
            if hasattr(m, "dt_bias") and torch_mod.is_tensor(m.dt_bias):
                m.dt_bias.data = m.dt_bias.data.float()

        install_summary = install_model_optimizations(model, cfg)
        if dist_ctx.enabled:
            broadcast_model_params(model, dist_ctx, src=0)
        res["install_summary"] = install_summary
        try:
            from speed.fp8 import get_fp8_reduce_amax_active

            res["config"]["fp8_reduce_amax_active"] = get_fp8_reduce_amax_active()
        except Exception:
            pass
        model.train()

        # Model weight VRAM
        total_params = sum(p.numel() for p in model.parameters())
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        vram_after_model = torch_mod.cuda.memory_allocated()

        # Build optimizer (production R17PinnedHostMuon in pinned-CPU or GPU-resident FP32 mode + Lion8bit)
        muon_params, aux_params, muon_names, _aux_names = split_muon_aux_params(model)
        opt_kind = "gpu_muon_triton_ns5_aux"
        opt_pinned_host_bytes = 0
        if (gpu.cc_major, gpu.cc_minor) >= (8, 0):
            try:
                from speed.optim.composite import CompositeOptimizer
                from speed.optim.muon_offload import R17PinnedHostMuon
                from speed.optim.newton_schulz import zeropower_via_newtonschulz5

                r17 = R17PinnedHostMuon(
                    muon_params,
                    param_names=muon_names,
                    ns_callable=zeropower_via_newtonschulz5,
                    lr=cfg.muon_lr,
                    momentum=cfg.muon_momentum,
                    ns_steps=cfg.muon_ns_steps,
                    nesterov=cfg.muon_nesterov,
                    allow_dynamic_inventory=True,
                    offload_to_cpu=use_muon_offload,
                )
                r17.param_groups[0]["role"] = "muon"
                r17.param_groups[0]["base_lr"] = float(cfg.muon_lr)
                mode_lbl = "r17_pinned_host_muon" if use_muon_offload else "r17_gpu_fp32_muon"
                try:
                    import bitsandbytes as bnb  # type: ignore[import-not-found]
                    aux_opt = bnb.optim.Lion8bit(aux_params, lr=1e-4, betas=(0.9, 0.99), min_8bit_size=4096)
                    opt_kind = f"{mode_lbl}_lion8bit"
                except Exception:
                    aux_opt = torch_mod.optim.AdamW(aux_params, lr=1e-4, betas=(0.9, 0.95), fused=True)
                    opt_kind = f"{mode_lbl}_adamw_fused_fallback"
                optimizer = CompositeOptimizer([("muon", r17), ("aux_lion8bit", aux_opt)])
                opt_pinned_host_bytes = (
                    sum(int(p.numel()) * 4 for p in muon_params) if use_muon_offload else 0
                )
            except Exception as exc:
                if muon_offload == "1":
                    raise RuntimeError(f"--muon-offload 1 requested but R17PinnedHostMuon failed: {exc!r}") from exc
                res["errors"].append(f"r17_muon_fallback: {exc!r}")
                optimizer = _SimpleGPUMuonAdamW(torch_mod, muon_params, aux_params, group_size=4)
                opt_kind = f"gpu_muon_triton_ns5_{optimizer.aux_opt_kind}"
        else:
            optimizer = _SimpleGPUMuonAdamW(torch_mod, muon_params, aux_params, group_size=4)
            opt_kind = f"gpu_muon_triton_ns5_{optimizer.aux_opt_kind}"

        res["config"]["optimizer"] = opt_kind
        res["config"]["muon_offload_cpu"] = bool(use_muon_offload)
        res["config"]["total_params_m"] = round(total_params / 1e6, 2)

        # Data source: real SBSTRUCT1 stream (with optional online ModelScope fetch) OR synthetic pinned batches
        real_T = cfg.training_real_context_size
        use_logical = (cfg.logical_context_chunks > 1) or (cfg.loop_steps > 1)
        data_iter = None
        bos_token_id = None
        data_wait_ms_samples: list[float] = []
        host_batches_x: list[Any] = []
        host_batches_y: list[Any] = []

        if real_data:
            from speed.data import load_tokenizer, open_train_stream
            from speed.runtime.bootstrap import (
                resolve_default_structured_data_path,
                resolve_default_tokenizer_path,
            )

            tok_path = Path(resolve_default_tokenizer_path(repo_root))
            data_path = Path(resolve_default_structured_data_path(repo_root))
            need_fetch = not (tok_path.is_file() and (data_path / "processing_report.json").is_file())
            if need_fetch and dist_ctx.is_main:
                print(
                    f"[e2e] Local SBSTRUCT1/tokenizer not found ({data_path}); "
                    f"streaming online slice from ModelScope ({fetch_mb} MB/shard)..."
                )
                import fetch_modelscope_sbstruct as _fetcher

                _fetcher.main(["--mb-per-shard", str(fetch_mb)])
            if dist_ctx.enabled:
                dist_barrier(dist_ctx)
            tok_path = Path(resolve_default_tokenizer_path(repo_root))
            data_path = Path(resolve_default_structured_data_path(repo_root))

            tok_bundle = load_tokenizer(tok_path, vocab_size=int(cfg.vocab_size), require_fast=True)
            bos_token_id = int(tok_bundle.tokenizer.bos_token_id)
            per_rank_workers = max(1, min(4, (os.cpu_count() or 4) // max(1, int(dist_ctx.world_size))))
            real_stream = open_train_stream(
                tok_bundle.tokenizer,
                real_T,
                str(data_path),
                raw_mode=False,
                micro_batch_size=batch_size,
                num_workers=per_rank_workers,
                prefetch_factor=2,
                pin_memory=True,
                start_step=0,
                data_seed=42,
                tokenizer_sha256=tok_bundle.sha256,
                fim_token_ids=tok_bundle.fim_token_ids,
                fim_loss_mode=cfg.fim_loss_mode,
                fim_score_eos=cfg.fim_score_eos,
                logical_continuation=use_logical,
                logical_chunks=cfg.logical_context_chunks,
                register_atexit=False,
                rank=int(dist_ctx.rank),
                world_size=int(dist_ctx.world_size),
            )
            data_iter = iter(real_stream)
            res["data_pipeline"] = {
                "mode": "real_sbstruct1",
                "pipeline_id": real_stream.pipeline_id,
                "data_path": str(data_path),
                "tokenizer_path": str(tok_path),
                "tokenizer_sha256": tok_bundle.sha256[:16],
                "records_indexed": len(real_stream.dataset.index),
                "ddp_sharded_world_size": int(dist_ctx.world_size),
            }
            # Prime one batch pair for Phase B saved_tensors probe
            bx0, by0, _, _, _ = next(data_iter)
            host_batches_x = [bx0]
            host_batches_y = [by0]
        else:
            torch_mod.manual_seed(1234 + int(dist_ctx.rank))
            host_batches_x = [
                torch_mod.randint(0, cfg.vocab_size, (batch_size, real_T), dtype=torch_mod.long, pin_memory=True)
                for _ in range(cfg.logical_context_chunks)
            ]
            host_batches_y = [
                torch_mod.randint(0, cfg.vocab_size, (batch_size, real_T), dtype=torch_mod.long, pin_memory=True)
                for _ in range(cfg.logical_context_chunks)
            ]
            res["data_pipeline"] = {"mode": "synthetic_pinned"}

        # Build TE FP8 autocast context helper if fp8 is active
        fp8_ctx_factory = contextlib.nullcontext
        if cfg.fp8_enabled:
            try:
                from speed.fp8 import te_fp8_autocast_context
                fp8_ctx_factory = te_fp8_autocast_context
            except Exception:
                fp8_ctx_factory = contextlib.nullcontext

        # Build Liger fused linear CE callable if Liger is the selected loss backend
        liger_flce_loss = None
        if cfg.loss_backend == "liger":
            try:
                from speed.loss.backends import build_liger_flce_loss
                liger_flce_loss = build_liger_flce_loss(ignore_index=-1)
            except Exception:
                liger_flce_loss = None

        # Compute analytical FLOPs model (bucketed by actual execution precision for mixed-precision MFU/HFU)
        from speed.mla import compute_sdpa_output_gate_dim

        _mla_gate_dim = compute_sdpa_output_gate_dim(
            bool(getattr(cfg, "gated_attention_enabled", True)),
            str(getattr(cfg, "gated_attention_granularity", "headwise")),
            bool(getattr(cfg, "gated_attention_head_specific", True)),
            int(cfg.n_head),
            int(cfg.mla_v_head_dim),
        )
        _is_sm120 = (gpu.cc_major, gpu.cc_minor) == (12, 0)
        _eff_sm120_gemm_scope = (
            os.environ.get("SM120_FP8_GEMM", "0").strip().lower()
            if (cfg.fp8_enabled and _is_sm120)
            else "0"
        )
        _eff_sm120_gemm_mode = os.environ.get("SM120_FP8_GEMM_MODE", "p8_k256").strip().lower()
        _eff_mla_sm120_scope = "0"
        _eff_mla_sm120_accum = "f16_safe"
        if cfg.fp8_enabled and _is_sm120:
            try:
                from speed.mla.sm120_fp8_attn import parse_mla_sm120_fp8_attn_env

                _mla_env = parse_mla_sm120_fp8_attn_env()
                _eff_mla_sm120_scope = _mla_env.scope
                _eff_mla_sm120_accum = _mla_env.accum
            except Exception:
                pass
        _eff_ce_fp8_mode = "0"
        if cfg.loss_backend == "fused_chunked":
            try:
                from speed.loss.ce_fp8 import resolve_fp8_ce_mode

                _eff_ce_fp8_mode = resolve_fp8_ce_mode(None, fp8_runtime_active=bool(cfg.fp8_enabled))
            except Exception:
                _eff_ce_fp8_mode = "hybrid" if cfg.fp8_enabled else "0"
        _eff_sm120_ce_bwd = bool(
            cfg.fp8_enabled
            and _is_sm120
            and cfg.loss_backend == "fused_chunked"
            and _eff_ce_fp8_mode == "hybrid"
            and os.environ.get("SM120_FP8_CE", "0").strip() == "1"
        )
        _eff_sm120_ce_fwd = bool(
            cfg.fp8_enabled
            and _is_sm120
            and cfg.loss_backend == "fused_chunked"
            and _eff_ce_fp8_mode != "full"
            and os.environ.get("SM120_FP8_CE_FWD", "0").strip() == "1"
        )
        _eff_sm120_ce_fwd_mode = os.environ.get("SM120_FP8_CE_FWD_MODE", "f32_ctrl").strip().lower()

        flops_info = estimate_model_flops_per_step(
            batch_size=batch_size,
            seq_len=cfg.block_size,
            real_seq_len=real_T,
            logical_chunks=cfg.logical_context_chunks,
            loop_steps=cfg.loop_steps,
            n_layer=cfg.n_layer,
            n_embd=cfg.n_embd,
            n_head=cfg.n_head,
            vocab_size=cfg.vocab_size,
            mixer=cfg.kda_mixer,
            kda_to_mla_ratio=cfg.kda_to_mla_ratio,
            linear_head_dim=cfg.gdn2_head_dim if cfg.kda_mixer == "gdn2" else cfg.kda_head_dim,
            linear_expand_v=cfg.gdn2_expand_v if cfg.kda_mixer == "gdn2" else 1.0,
            gdn2_bw_rank=cfg.gdn2_bw_rank if cfg.kda_mixer == "gdn2" else 0,
            mla_kv_rank=cfg.mla_kv_rank,
            mla_q_rank=cfg.mla_q_rank,
            mla_nope_dim=cfg.mla_qk_nope_head_dim,
            mla_rope_dim=cfg.mla_qk_rope_head_dim,
            mla_v_dim=cfg.mla_v_head_dim,
            mla_gate_dim=_mla_gate_dim,
            landmark_block_size=cfg.landmark_block_size,
            remote_top_m=cfg.landmark_remote_top_m,
            mtp_enabled=cfg.mtp_enabled,
            checkpoint_linear_attn=cfg.kda_block_checkpoint,
            checkpoint_linear_attn_stride=cfg.kda_block_checkpoint_stride,
            checkpoint_linear_attn_offset=cfg.kda_block_checkpoint_offset,
            checkpoint_linear_attn_count=(
                len(cfg.gdn2_outer_ckpt_ordinals)
                if getattr(cfg, "gdn2_outer_ckpt_ordinals", None) is not None
                else None
            ),
            checkpoint_mla_mlp=bool(
                cfg.fp8_enabled
                and (
                    cfg.fp8_mlp_checkpoint == "1"
                    or (cfg.fp8_mlp_checkpoint == "auto" and gpu.vram_gib < 40.0)
                )
            ),
            checkpoint_fp8_mlp_count=(
                (
                    int(cfg.n_layer)
                    if cfg.fp8_mlp_checkpoint == "1"
                    else (
                        0
                        if cfg.fp8_mlp_checkpoint == "0"
                        else len(cfg.fp8_mlp_outer_ckpt_blocks)
                    )
                )
                if (cfg.fp8_enabled and getattr(cfg, "fp8_mlp_outer_ckpt_blocks", None) is not None)
                else None
            ),
            mlp_fc1_recompute_trunk_count=sum(
                1 for idx in (getattr(cfg, "mlp_recompute_fc1_blocks", None) or ()) if int(idx) < int(cfg.n_layer)
            ),
            mlp_fc1_recompute_mtp=any(
                int(idx) >= int(cfg.n_layer) for idx in (getattr(cfg, "mlp_recompute_fc1_blocks", None) or ())
            ),
            grad_accum=grad_accum,
            effective_precision=cfg_meta["effective_precision"],
            fp8_scope=cfg.fp8_scope,
            fp8_include_mtp=bool(cfg.fp8_include_mtp),
            mla_qkv_a_precision=cfg.mla_qkv_a_precision,
            gdn2_bw_precision=cfg.gdn2_bw_precision,
            gdn2_decay_precision=cfg.gdn2_decay_precision,
            gdn2_out_gate_precision=cfg.gdn2_out_gate_precision,
            gdn2_fgbw_down_precision=cfg.gdn2_fgbw_down_precision,
            sm120_fp8_gemm_scope=_eff_sm120_gemm_scope,
            sm120_fp8_gemm_mode=_eff_sm120_gemm_mode,
            mla_sm120_fp8_scope=_eff_mla_sm120_scope,
            mla_sm120_fp8_accum=_eff_mla_sm120_accum,
            ce_fp8_mode=_eff_ce_fp8_mode,
            sm120_fp8_ce_bwd=_eff_sm120_ce_bwd,
            sm120_fp8_ce_fwd=_eff_sm120_ce_fwd,
            sm120_fp8_ce_fwd_mode=_eff_sm120_ce_fwd_mode,
            umolt_enabled=bool(cfg.umolt_enabled),
            umolt_encoder_layers=int(getattr(cfg, "umolt_encoder_layers", 0)),
            umolt_num_loops=int(getattr(cfg, "umolt_num_loops", 1)),
            umolt_loop_weights=getattr(cfg, "umolt_loop_loss_weights", None),
            umolt_depth_sources=str(getattr(cfg, "umolt_depth_sources", "all")),
            umolt_detach_loop_feedback=bool(getattr(cfg, "umolt_detach_loop_feedback", True)),
        )
        res["flops_model"] = flops_info

        # Single-step executor (parameterized with optional event recorder)
        def _run_one_step(ev_log: dict[str, list[tuple[Any, Any]]] | None, state_flags: dict[str, Any] | None):
            def _mark(bucket: str):
                if ev_log is None:
                    return None
                s = torch_mod.cuda.Event(enable_timing=True)
                s.record()
                return (bucket, s)

            def _end(tok):
                if tok is None or ev_log is None:
                    return
                bucket, s = tok
                e = torch_mod.cuda.Event(enable_timing=True)
                e.record()
                ev_log.setdefault(bucket, []).append((s, e))

            logical_state = None
            total_valid = 0
            chunk_events: list[tuple[Any, Any]] = []

            for _ga_idx in range(grad_accum):
                logical_state = None
                for c_idx in range(cfg.logical_context_chunks):
                    cs_ev = torch_mod.cuda.Event(enable_timing=True) if (ev_log is not None and _ga_idx == 0) else None
                    if cs_ev is not None:
                        cs_ev.record()

                    if data_iter is not None:
                        t_data0 = time.perf_counter()
                        bx, by, bvalid, _, _ = next(data_iter)
                        t_data_ms = (time.perf_counter() - t_data0) * 1000.0
                        if ev_log is not None:
                            data_wait_ms_samples.append(t_data_ms)
                        chunk_valid = max(1, int(bvalid.sum().item()))
                    else:
                        bx = host_batches_x[c_idx]
                        by = host_batches_y[c_idx]
                        chunk_valid = int(by.numel())

                    t_h2d = _mark("h2d")
                    x_dev = bx.to(device_str, non_blocking=True)
                    y_dev = by.to(device_str, non_blocking=True)
                    _end(t_h2d)

                    if state_flags is not None:
                        state_flags["in_backward"] = False

                    is_first = (_ga_idx == 0 and c_idx == 0)
                    total_valid += chunk_valid
                    chunk_weight = float(chunk_valid)

                    if cfg.umolt_enabled:
                        from speed.fp8.runtime import set_te_first_microbatch, set_te_is_first_fp8_module

                        set_te_first_microbatch(is_first)
                        umolt_num_loops = int(cfg.umolt_num_loops)
                        umolt_w_raw = tuple(float(w) for w in cfg.umolt_loop_loss_weights)
                        umolt_w_sum = sum(umolt_w_raw)
                        umolt_norm_weights = [w / umolt_w_sum for w in umolt_w_raw]
                        umolt_detach_fb = bool(cfg.umolt_detach_loop_feedback)
                        mtp_active = bool(cfg.mtp_enabled and getattr(model, "mtp_modules", None))
                        mtp_w = float(cfg.mtp_loss_weight)

                        if c_idx == 0 or logical_state is None:
                            logical_state = [None] * umolt_num_loops
                        prev_z = None
                        joint_loss_tensor = None
                        deferred_final_bwd_loss = None
                        loop_run_dec = [
                            (umolt_norm_weights[r] > 0.0) or ((r == umolt_num_loops - 1) and mtp_active)
                            for r in range(umolt_num_loops)
                        ]
                        first_dec_loop = next((r for r, run_d in enumerate(loop_run_dec) if run_d), -1)
                        last_bwd_loop = max((r for r, run_d in enumerate(loop_run_dec) if run_d), default=-1)

                        with fp8_ctx_factory():
                            for loop_r in range(umolt_num_loops):
                                is_final_loop = (loop_r == umolt_num_loops - 1)
                                w_r = umolt_norm_weights[loop_r]
                                run_dec_r = loop_run_dec[loop_r]
                                if umolt_detach_fb:
                                    set_te_is_first_fp8_module(loop_r == last_bwd_loop)
                                skip_bwd_detached = umolt_detach_fb and (not run_dec_r)
                                grad_ctx = torch_mod.no_grad() if skip_bwd_detached else torch_mod.enable_grad()
                                with grad_ctx:
                                    t_fwd = _mark("trunk_fwd_total")
                                    hidden_r, z_curr, next_ls = model.forward_umolt_loop(
                                        x_dev,
                                        loop_idx=loop_r,
                                        prev_z=prev_z,
                                        loop_state=(logical_state[loop_r] if cfg.logical_context_chunks > 1 else None),
                                        chunks_seen=(c_idx if cfg.logical_context_chunks > 1 else 0),
                                        total_chunks=cfg.logical_context_chunks,
                                        is_first_microbatch=is_first,
                                        run_decoder=run_dec_r,
                                        is_first_decoder_pass=(loop_r == first_dec_loop),
                                        cache_tok_emb_for_mtp=(is_final_loop and mtp_active),
                                    )
                                    logical_state[loop_r] = (
                                        next_ls if cfg.logical_context_chunks > 1 else None
                                    )
                                    _end(t_fwd)

                                    if not run_dec_r:
                                        model._mtp_cached_tok_emb = None
                                        loop_loss = None
                                    else:
                                        assert hidden_r is not None
                                        if not (is_final_loop and mtp_active):
                                            model._mtp_cached_tok_emb = None
                                        if (
                                            is_final_loop
                                            and mtp_active
                                            and w_r > 0.0
                                            and cfg.loss_backend in ("cut", "fused_chunked")
                                        ):
                                            t_mtp = _mark("mtp_fwd")
                                            mtp_hidden, mtp_targets, _ = model.compute_mtp_dense_targets(
                                                x_dev, hidden_r, y_dev, ignore_index=-1, bos_token_id=bos_token_id
                                            )
                                            _end(t_mtp)
                                            t_loss = _mark("loss_ce_fwd")
                                            combined_l, _, _ = compute_main_mtp_cutce_eager(
                                                model,
                                                hidden_r,
                                                y_dev,
                                                mtp_hidden,
                                                mtp_targets,
                                                loss_backend=cfg.loss_backend,
                                                ignore_index=-1,
                                                sanity_max=cfg.loss_sanity_max,
                                                mtp_loss_weight=(mtp_w / w_r),
                                            )
                                            loop_loss = w_r * combined_l
                                            _end(t_loss)
                                        else:
                                            t_loss = _mark("loss_ce_fwd")
                                            loop_main = (
                                                compute_lm_loss_eager(
                                                    model,
                                                    hidden_r,
                                                    y_dev,
                                                    loss_backend=cfg.loss_backend,
                                                    liger_flce_loss=liger_flce_loss,
                                                    ignore_index=-1,
                                                    sanity_max=cfg.loss_sanity_max,
                                                )
                                                if w_r > 0.0
                                                else hidden_r.new_zeros(())
                                            )
                                            _end(t_loss)
                                            loop_mtp = hidden_r.new_zeros(())
                                            if is_final_loop and mtp_active:
                                                t_mtp = _mark("mtp_fwd")
                                                mtp_hidden, mtp_targets, mtp_valid = model.compute_mtp_dense_targets(
                                                    x_dev, hidden_r, y_dev, ignore_index=-1, bos_token_id=bos_token_id
                                                )
                                                _end(t_mtp)
                                                if mtp_targets.numel() > 0:
                                                    t_loss2 = _mark("loss_ce_fwd")
                                                    mtp_loss_sum = compute_lm_loss_eager(
                                                        model,
                                                        mtp_hidden,
                                                        mtp_targets,
                                                        loss_backend=cfg.loss_backend,
                                                        liger_flce_loss=liger_flce_loss,
                                                        ignore_index=-1,
                                                        sanity_max=cfg.loss_sanity_max,
                                                        reduction="sum",
                                                    )
                                                    loop_mtp = mtp_loss_sum / mtp_valid.clamp_min(1).to(mtp_loss_sum.dtype)
                                                    _end(t_loss2)
                                            loop_loss = (
                                                (w_r * loop_main if w_r > 0.0 else hidden_r.new_zeros(()))
                                                + ((mtp_w * loop_mtp) if is_final_loop else 0.0)
                                            )

                                if umolt_detach_fb:
                                    prev_z = z_curr.detach()
                                    del hidden_r, z_curr
                                    if loop_loss is not None:
                                        if loop_r == last_bwd_loop:
                                            deferred_final_bwd_loss = loop_loss * chunk_weight
                                        else:
                                            if state_flags is not None:
                                                state_flags["in_backward"] = True
                                            t_bwd = _mark("trunk_bwd_total")
                                            (loop_loss * chunk_weight).backward()
                                            _end(t_bwd)
                                            if state_flags is not None:
                                                state_flags["in_backward"] = False
                                        del loop_loss
                                else:
                                    prev_z = z_curr
                                    if loop_loss is not None:
                                        joint_loss_tensor = (
                                            loop_loss if joint_loss_tensor is None else (joint_loss_tensor + loop_loss)
                                        )

                        if umolt_detach_fb:
                            if deferred_final_bwd_loss is not None:
                                if state_flags is not None:
                                    state_flags["in_backward"] = True
                                t_bwd = _mark("trunk_bwd_total")
                                deferred_final_bwd_loss.backward()
                                _end(t_bwd)
                                if state_flags is not None:
                                    state_flags["in_backward"] = False
                                del deferred_final_bwd_loss
                        else:
                            assert joint_loss_tensor is not None
                            if state_flags is not None:
                                state_flags["in_backward"] = True
                            t_bwd = _mark("trunk_bwd_total")
                            (joint_loss_tensor * chunk_weight).backward()
                            _end(t_bwd)
                            if state_flags is not None:
                                state_flags["in_backward"] = False
                    else:
                        t_fwd = _mark("trunk_fwd_total")
                        with fp8_ctx_factory():
                            if use_logical:
                                hidden, logical_state = model.forward_logical_chunk(
                                    x_dev, state=logical_state, is_first_microbatch=is_first
                                )
                            else:
                                hidden = model.forward(x_dev, is_first_microbatch=is_first)
                        _end(t_fwd)

                        # MTP + Loss (matching train.py fused main+MTP CutCE when available)
                        mtp_hidden = None
                        mtp_targets = None
                        mtp_valid = None
                        if cfg.mtp_enabled and getattr(model, "mtp_modules", None):
                            t_mtp = _mark("mtp_fwd")
                            with fp8_ctx_factory():
                                mtp_hidden, mtp_targets, mtp_valid = model.compute_mtp_dense_targets(
                                    x_dev, hidden, y_dev, ignore_index=-1, bos_token_id=bos_token_id
                                )
                            _end(t_mtp)

                        t_loss = _mark("loss_ce_fwd")
                        if mtp_hidden is not None and mtp_targets is not None and mtp_targets.numel() > 0 and cfg.loss_backend in ("cut", "fused_chunked"):
                            loss, main_loss, mtp_loss = compute_main_mtp_cutce_eager(
                                model,
                                hidden,
                                y_dev,
                                mtp_hidden,
                                mtp_targets,
                                loss_backend=cfg.loss_backend,
                                ignore_index=-1,
                                sanity_max=cfg.loss_sanity_max,
                                mtp_loss_weight=float(cfg.mtp_loss_weight),
                            )
                        else:
                            main_loss = compute_lm_loss_eager(
                                model,
                                hidden,
                                y_dev,
                                loss_backend=cfg.loss_backend,
                                liger_flce_loss=liger_flce_loss,
                                ignore_index=-1,
                                sanity_max=cfg.loss_sanity_max,
                            )
                            if mtp_hidden is not None and mtp_targets is not None and mtp_targets.numel() > 0:
                                mtp_loss_sum = compute_lm_loss_eager(
                                    model,
                                    mtp_hidden,
                                    mtp_targets,
                                    loss_backend=cfg.loss_backend,
                                    liger_flce_loss=liger_flce_loss,
                                    ignore_index=-1,
                                    sanity_max=cfg.loss_sanity_max,
                                    reduction="sum",
                                )
                                mtp_loss = mtp_loss_sum / mtp_valid.clamp_min(1).to(mtp_loss_sum.dtype)
                                loss = main_loss + float(cfg.mtp_loss_weight) * mtp_loss
                            else:
                                loss = main_loss
                        _end(t_loss)

                        # Exact train.py mixed-precision scaling: sum-scale per chunk before backward
                        # to preserve O(1) gradient dynamic range in CE / TE FP8 / BF16, then divide
                        # once by exact total_valid in FP32 inside clip_and_scale_gradients.
                        scaled_loss = loss * chunk_weight

                        if state_flags is not None:
                            state_flags["in_backward"] = True
                        t_bwd = _mark("trunk_bwd_total")
                        scaled_loss.backward()
                        _end(t_bwd)
                        if state_flags is not None:
                            state_flags["in_backward"] = False

                    if cs_ev is not None:
                        ce_ev = torch_mod.cuda.Event(enable_timing=True)
                        ce_ev.record()
                        chunk_events.append((cs_ev, ce_ev))

            logical_state = None
            if dist_ctx.enabled:
                t_ddp = _mark("ddp_allreduce")
                allreduce_model_grads(model, dist_ctx, bucket_mb=ddp_bucket_mb)
                synced_scalars = allreduce_step_scalars(
                    dist_ctx,
                    device=device_str,
                    train_loss_accum=torch_mod.zeros((), device=device_str, dtype=torch_mod.float32),
                    main_loss_accum=torch_mod.zeros((), device=device_str, dtype=torch_mod.float32),
                    mtp_loss_accum=torch_mod.zeros((), device=device_str, dtype=torch_mod.float32),
                    mtp_valid_tokens_accum=torch_mod.zeros((), device=device_str, dtype=torch_mod.long),
                    valid_tokens=total_valid,
                    fim_valid_tokens=0,
                    normal_valid_tokens=total_valid,
                )
                step_grad_denom = max(1, int(synced_scalars["valid_tokens"]))
                _end(t_ddp)
            else:
                step_grad_denom = max(1, total_valid)

            t_clip = _mark("grad_clip_scale")
            clip_and_scale_gradients(
                model,
                grad_denom=step_grad_denom,
                device=device_str,
                will_log_this_step=False,
            )
            _end(t_clip)

            t_opt = _mark("optimizer_step")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            _end(t_opt)
            return chunk_events

        # --- Phase A: Warmup ---
        for _ in range(max(1, warmup_steps)):
            _run_one_step(None, None)
        torch_mod.cuda.synchronize()

        # --- Phase B: Reset runtime counters & run saved_tensors + VRAM anatomy probe ---
        try:
            from speed.gdn2 import get_gdn2_runtime_stats
            get_gdn2_runtime_stats(reset=True)
        except Exception:
            pass
        try:
            from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
            get_delta_h_wave17_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats
            get_intracard_cp_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
            get_gdn2_cuda_stats(reset=True)
        except Exception:
            pass
        try:
            from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
            get_gdn2_intra_stats(reset=True)
        except Exception:
            pass
        try:
            from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats
            get_gdn2_bwd_stats(reset=True)
        except Exception:
            pass
        try:
            from fla.ops.gla.chunk import get_gla_fwd_o_norm_stats
            get_gla_fwd_o_norm_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.loss.linear_ce import get_cutce_stats
            get_cutce_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.loss.fused_chunked_ce import get_fused_chunked_ce_stats
            get_fused_chunked_ce_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.landmark.hisa_training import get_hisa_runtime_stats
            get_hisa_runtime_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.fp8 import (
                get_compressed_mlp_stats,
                get_fp8_scale_inv_cache_stats,
                get_sm120_fp8_gemm_stats,
                get_wave19_defrag_stats,
                get_wave20_bw_stats,
            )
            get_compressed_mlp_stats(reset=True)
            get_fp8_scale_inv_cache_stats(reset=True)
            get_sm120_fp8_gemm_stats(reset=True)
            get_wave19_defrag_stats(reset=True)
            get_wave20_bw_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.landmark.training import get_local_compile_glue_stats
            get_local_compile_glue_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.mla.fused_pipeline import get_wave24_mla_stats
            get_wave24_mla_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.mla.remote_router_triton import get_mla_remote_router_stats
            get_mla_remote_router_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.mla.sm120_fp8_attn import get_mla_sm120_fp8_attn_stats
            get_mla_sm120_fp8_attn_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.mla.mola import get_mola_stats
            get_mola_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.model.residual_passthrough import get_residual_passthrough_stats
            get_residual_passthrough_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.runtime.act_offload import get_act_offload_stats
            get_act_offload_stats(reset=True)
        except Exception:
            pass

        saved_records: list[tuple[int, int, tuple[int, ...], str]] = []
        seen_ptrs: set[int] = set()

        def _pack_hook(t):
            if isinstance(t, torch_mod.Tensor) and t.is_cuda:
                try:
                    raw = getattr(t, "_data", None)
                    stor_t = raw if isinstance(raw, torch_mod.Tensor) else t
                    ptr = stor_t.untyped_storage().data_ptr()
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        dt_label = (
                            f"{type(t).__name__}({str(stor_t.dtype).replace('torch.', '')})"
                            if raw is not None
                            else str(t.dtype).replace("torch.", "")
                        )
                        saved_records.append(
                            (ptr, stor_t.numel() * stor_t.element_size(), tuple(t.shape), dt_label)
                        )
                except Exception:
                    pass
            return t

        torch_mod.cuda.reset_peak_memory_stats()
        x0 = host_batches_x[0].to(device_str, non_blocking=False)
        y0 = host_batches_y[0].to(device_str, non_blocking=False)
        if cfg.umolt_enabled and bool(cfg.umolt_detach_loop_feedback):
            from speed.fp8.runtime import set_te_first_microbatch, set_te_is_first_fp8_module

            set_te_first_microbatch(True)
            set_te_is_first_fp8_module(False)
            with torch_mod.no_grad():
                with fp8_ctx_factory():
                    _, z0_probe, _ = model.forward_umolt_loop(
                        x0, loop_idx=0, prev_z=None, loop_state=None,
                        chunks_seen=0, total_chunks=cfg.logical_context_chunks,
                        is_first_microbatch=True, run_decoder=False,
                    )
            set_te_is_first_fp8_module(True)
            with torch_mod.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t):
                with fp8_ctx_factory():
                    h0, _, _ = model.forward_umolt_loop(
                        x0, loop_idx=1, prev_z=z0_probe.detach(), loop_state=None,
                        chunks_seen=0, total_chunks=cfg.logical_context_chunks,
                        is_first_microbatch=True, run_decoder=True, is_first_decoder_pass=True,
                    )
                l0 = compute_lm_loss_eager(
                    model,
                    h0,
                    y0,
                    loss_backend=cfg.loss_backend,
                    liger_flce_loss=liger_flce_loss,
                    ignore_index=-1,
                )
            del z0_probe
        else:
            with torch_mod.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t):
                with fp8_ctx_factory():
                    if use_logical:
                        h0, _ = model.forward_logical_chunk(x0, state=None, is_first_microbatch=True)
                    else:
                        h0 = model.forward(x0, is_first_microbatch=True)
                l0 = compute_lm_loss_eager(
                    model,
                    h0,
                    y0,
                    loss_backend=cfg.loss_backend,
                    liger_flce_loss=liger_flce_loss,
                    ignore_index=-1,
                )
        fwd_peak_alloc = torch_mod.cuda.max_memory_allocated()
        l0.backward()
        bwd_peak_alloc = torch_mod.cuda.max_memory_allocated()
        grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None)
        optimizer.zero_grad(set_to_none=True)
        del x0, y0, h0, l0
        torch_mod.cuda.synchronize()

        total_saved_bytes = sum(r[1] for r in saved_records)
        scale_32 = 32.0 / max(1, cfg.n_layer)
        res["saved_tensors"] = {
            "unique_cuda_storages_chunk0": len(saved_records),
            "total_saved_mib": round(total_saved_bytes / (1024.0 ** 2), 2),
            "projected_32l_saved_gib": round((total_saved_bytes * scale_32) / (1024.0 ** 3), 2),
            "top_storages": [
                {"shape": list(r[2]), "dtype": r[3], "mib": round(r[1] / (1024.0 ** 2), 2)}
                for r in sorted(saved_records, key=lambda r: -r[1])[:12]
            ],
        }

        # --- Phase C: Instrumented Per-Component CUDA-Event Timing + Live NVML ---
        state_flags = {"in_backward": False}
        active_ev_log: dict[str, list[tuple[Any, Any]]] = {}
        orig_methods: list[tuple[Any, str, bool, Any]] = []

        # Instrument each Block's attn & mlp calls so forward AND checkpoint recompute are separated,
        # using a per-attn re-entrancy depth guard so nested calls (e.g. GDN2 forward_logical_chunk
        # -> forward_pre_o_logical_chunk) are NEVER double-counted.
        for blk in list(model.transformer.h):
            is_lin = bool(getattr(blk, "is_kda_layer", False))
            attn_tag = "linear_attn" if is_lin else "mla_attn"
            attn_depth = {"n": 0}

            for mname in (
                "forward_logical_chunk",
                "forward_pre_o_logical_chunk",
                "forward_umolt_encoder",
                "forward_umolt_decoder",
                "forward",
            ):
                orig = getattr(blk.attn, mname, None)
                if orig is None:
                    continue
                had_attr = mname in blk.attn.__dict__
                orig_methods.append((blk.attn, mname, had_attr, blk.attn.__dict__.get(mname)))

                def _make_attn_wrap(orig_fn, tag, depth_box):
                    def _wrapped(*args, **kwargs):
                        outer = depth_box["n"] == 0
                        depth_box["n"] += 1
                        if outer:
                            bucket = f"recompute_{tag}" if state_flags["in_backward"] else f"{tag}_fwd"
                            s = torch_mod.cuda.Event(enable_timing=True)
                            e = torch_mod.cuda.Event(enable_timing=True)
                            s.record()
                        try:
                            out = orig_fn(*args, **kwargs)
                        finally:
                            depth_box["n"] -= 1
                        if outer:
                            e.record()
                            active_ev_log.setdefault(bucket, []).append((s, e))
                        return out
                    return _wrapped

                setattr(blk.attn, mname, _make_attn_wrap(orig, attn_tag, attn_depth))

            # Also wrap blk.attn.o_proj.forward under the SAME attn_depth guard so
            # GDN2 exclude_o_proj=True attributes o_proj to linear_attn_fwd (not embed_misc)
            # without double-counting when o_proj executes inside forward_logical_chunk.
            o_proj_mod = getattr(blk.attn, "o_proj", None)
            if is_lin and o_proj_mod is not None and hasattr(o_proj_mod, "forward"):
                had_op = "forward" in o_proj_mod.__dict__
                orig_methods.append((o_proj_mod, "forward", had_op, o_proj_mod.__dict__.get("forward")))
                setattr(o_proj_mod, "forward", _make_attn_wrap(o_proj_mod.forward, attn_tag, attn_depth))

            # Wrap blk._mlp_residual
            orig_mlp = getattr(blk, "_mlp_residual", None)
            if orig_mlp is not None:
                had_mlp = "_mlp_residual" in blk.__dict__
                orig_methods.append((blk, "_mlp_residual", had_mlp, blk.__dict__.get("_mlp_residual")))

                def _make_mlp_wrap(orig_fn):
                    def _wrapped(*args, **kwargs):
                        bucket = "recompute_mlp" if state_flags["in_backward"] else "mlp_fwd"
                        s = torch_mod.cuda.Event(enable_timing=True)
                        e = torch_mod.cuda.Event(enable_timing=True)
                        s.record()
                        out = orig_fn(*args, **kwargs)
                        e.record()
                        active_ev_log.setdefault(bucket, []).append((s, e))
                        return out
                    return _wrapped

                setattr(blk, "_mlp_residual", _make_mlp_wrap(orig_mlp))

        step_totals_ms: list[float] = []
        bucket_per_step: dict[str, list[float]] = {}
        chunks_per_step: list[list[float]] = []
        alloc_retries_per_step: list[int] = []
        segment_alloc_per_step: list[int] = []
        segment_free_per_step: list[int] = []

        # Host health + allocator churn baseline before timed steps
        cpu_microbench_ms = _run_python_cpu_microbench()
        step_gc = StepBoundaryGC.from_env()
        with step_gc:
            cg_before = _read_cgroup_cpu_stat()
            proc_before = _read_proc_cpu_ticks()
            gc_before = [int(g.get("collections", 0)) for g in gc.get_stats()]
            gc_pause_sec = [0.0]
            gc_start_t = [0.0]

            def _gc_cb(phase: str, _info: dict[str, Any]) -> None:
                if phase == "start":
                    gc_start_t[0] = time.perf_counter()
                elif phase == "stop" and gc_start_t[0] > 0.0:
                    gc_pause_sec[0] += max(0.0, time.perf_counter() - gc_start_t[0])
                    gc_start_t[0] = 0.0

            torch_mod.cuda.reset_peak_memory_stats()
            alloc_before = _snapshot_cuda_alloc_stats(torch_mod)
            prev_alloc = dict(alloc_before)
            reset_ddp_stats()
            if dist_ctx.enabled:
                dist_barrier(dist_ctx)
            gc.callbacks.append(_gc_cb)
            nvml.start()
            try:
                for _step_i in range(max(1, timed_steps)):
                    active_ev_log = {}
                    s_step = torch_mod.cuda.Event(enable_timing=True)
                    e_step = torch_mod.cuda.Event(enable_timing=True)
                    s_step.record()
                    chunk_evs = _run_one_step(active_ev_log, state_flags)
                    e_step.record()
                    torch_mod.cuda.synchronize()

                    step_ms = float(s_step.elapsed_time(e_step))
                    step_totals_ms.append(step_ms)
                    chunks_per_step.append([float(cs.elapsed_time(ce)) for cs, ce in chunk_evs])
                    for bname, pairs in active_ev_log.items():
                        total_b = sum(float(s.elapsed_time(e)) for s, e in pairs)
                        bucket_per_step.setdefault(bname, []).append(total_b)
                    cur_alloc = _snapshot_cuda_alloc_stats(torch_mod)
                    if cur_alloc and prev_alloc:
                        alloc_retries_per_step.append(cur_alloc["num_alloc_retries"] - prev_alloc["num_alloc_retries"])
                        segment_alloc_per_step.append(cur_alloc["segment_alloc"] - prev_alloc["segment_alloc"])
                        segment_free_per_step.append(cur_alloc["segment_free"] - prev_alloc["segment_free"])
                    prev_alloc = cur_alloc
                    step_gc.on_step_end(_step_i + 1)
            finally:
                nvml_summary = nvml.stop()
                if _gc_cb in gc.callbacks:
                    gc.callbacks.remove(_gc_cb)
                # Restore original methods cleanly before CUPTI so zero Python/Event overhead enters CUPTI!
                for obj, mname, had_attr, orig_val in orig_methods:
                    if had_attr:
                        setattr(obj, mname, orig_val)
                    elif mname in obj.__dict__:
                        delattr(obj, mname)

            alloc_after = _snapshot_cuda_alloc_stats(torch_mod)
            cg_after = _read_cgroup_cpu_stat()
            proc_after = _read_proc_cpu_ticks()
            gc_after = [int(g.get("collections", 0)) for g in gc.get_stats()]

        ddp_stats_timed = get_ddp_stats()
        res["runtime_counters"]["step_boundary_gc"] = step_gc.get_stats()
        meminfo_mib = _read_proc_meminfo_mib()

        host_health: dict[str, Any] = {
            "cpu_microbench_ms": cpu_microbench_ms,
            "gc_collections_delta": [a - b for a, b in zip(gc_after, gc_before)],
            "gc_pause_ms": round(gc_pause_sec[0] * 1000.0, 2),
            "meminfo_mib": meminfo_mib,
        }
        if cg_before and cg_after:
            host_health["cgroup_nr_throttled_delta"] = cg_after.get("nr_throttled", 0) - cg_before.get("nr_throttled", 0)
            th_key = "throttled_usec" if "throttled_usec" in cg_after else "throttled_time"
            th_div = 1000.0 if th_key == "throttled_usec" else 1_000_000.0
            host_health["cgroup_throttled_ms_delta"] = round(
                (cg_after.get(th_key, 0) - cg_before.get(th_key, 0)) / th_div, 2
            )
            if "usage_usec" in cg_after:
                host_health["cgroup_cpu_usage_ms_delta"] = round(
                    (cg_after["usage_usec"] - cg_before.get("usage_usec", 0)) / 1000.0, 2
                )
        if proc_before and proc_after:
            d_ticks = {k: max(0, proc_after.get(k, 0) - proc_before.get(k, 0)) for k in proc_after}
            tot_t = max(1, sum(d_ticks.values()))
            host_health["host_cpu_busy_pct"] = round(100.0 * (tot_t - d_ticks.get("idle", 0)) / tot_t, 1)
            host_health["host_cpu_iowait_pct"] = round(100.0 * d_ticks.get("iowait", 0) / tot_t, 1)
            host_health["host_cpu_steal_pct"] = round(100.0 * d_ticks.get("steal", 0) / tot_t, 1)
        res["host_health"] = host_health

        peak_alloc_step = torch_mod.cuda.max_memory_allocated()
        peak_reserved_step = torch_mod.cuda.max_memory_reserved()
        driver_used_mib = nvml.current_driver_vram_mib() or (
            nvml_summary.get("driver_vram_used_mib", {}).get("max") if isinstance(nvml_summary.get("driver_vram_used_mib"), dict) else None
        )

        # Aggregate median timings
        med_step_ms = statistics.median(step_totals_ms)
        phases_ms = {k: round(statistics.median(v), 3) for k, v in bucket_per_step.items()}
        recompute_total_ms = round(
            phases_ms.get("recompute_linear_attn", 0.0)
            + phases_ms.get("recompute_mla_attn", 0.0)
            + phases_ms.get("recompute_mlp", 0.0),
            3,
        )
        trunk_bwd_net_ms = round(max(0.0, phases_ms.get("trunk_bwd_total", 0.0) - recompute_total_ms), 3)
        embed_misc_fwd_ms = round(
            max(
                0.0,
                phases_ms.get("trunk_fwd_total", 0.0)
                - phases_ms.get("linear_attn_fwd", 0.0)
                - phases_ms.get("mla_attn_fwd", 0.0)
                - phases_ms.get("mlp_fwd", 0.0),
            ),
            3,
        )
        phases_ms["embed_norm_landmark_fwd"] = embed_misc_fwd_ms
        phases_ms["recompute_total"] = recompute_total_ms
        phases_ms["trunk_bwd_net"] = trunk_bwd_net_ms

        total_model_tokens = grad_accum * batch_size * cfg.block_size * cfg.logical_context_chunks
        total_real_tokens = grad_accum * batch_size * real_T * cfg.logical_context_chunks
        step_sec = max(1e-6, med_step_ms * 1e-3)
        model_tok_s = total_model_tokens / step_sec
        real_tok_s = total_real_tokens / step_sec
        eff_useful_tflops = flops_info["useful_total_tflops"] / step_sec
        eff_exec_tflops = flops_info["executed_total_tflops"] / step_sec
        useful_roof = compute_mixed_precision_roofline(
            gpu,
            flops_info.get("useful_tflops_by_precision")
            or {cfg_meta["effective_precision"]: flops_info["useful_total_tflops"]},
            calib=calib,
        )
        exec_roof = compute_mixed_precision_roofline(
            gpu,
            flops_info.get("executed_tflops_by_precision")
            or {cfg_meta["effective_precision"]: flops_info["executed_total_tflops"]},
            calib=calib,
        )
        peak_t = float(useful_roof["mixed_peak_tflops"] or 0.0)
        exec_peak_t = float(exec_roof["mixed_peak_tflops"] or peak_t)
        calib_t = float(useful_roof["mixed_calib_tflops"] or 0.0)
        ref_bf16_t = _gpu_peak_tflops_for_dtype(gpu, "bf16")
        ref_fp8_f32_t = _gpu_peak_tflops_for_dtype(gpu, "fp8")
        ref_fp8_f16_t = _gpu_peak_tflops_for_dtype(gpu, "fp8_f16")

        res["step_timing"] = {
            "timed_steps": len(step_totals_ms),
            "step_ms_median": round(med_step_ms, 2),
            "step_ms_all": [round(x, 2) for x in step_totals_ms],
            "model_tok_per_s": round(model_tok_s, 1),
            "real_tok_per_s": round(real_tok_s, 1),
            "eff_useful_tflops": round(eff_useful_tflops, 2),
            "eff_executed_tflops": round(eff_exec_tflops, 2),
            "mixed_peak_tflops": round(peak_t, 2),
            "mixed_exec_peak_tflops": round(exec_peak_t, 2),
            "mixed_calib_tflops": round(calib_t, 2),
            "mixed_calib_source": useful_roof["mixed_calib_source"],
            "useful_share_by_precision_pct": useful_roof["flops_share_pct"],
            "e2e_mfu_peak_pct": round(100.0 * eff_useful_tflops / max(1e-6, peak_t), 1) if peak_t > 0 else 0.0,
            "e2e_mfu_calib_pct": round(100.0 * eff_useful_tflops / max(1e-6, calib_t), 1) if calib_t > 0 else 0.0,
            "e2e_hfu_peak_pct": round(100.0 * eff_exec_tflops / max(1e-6, exec_peak_t), 1) if exec_peak_t > 0 else 0.0,
            "ref_bf16_peak_mfu_pct": round(100.0 * eff_useful_tflops / max(1e-6, ref_bf16_t), 1) if ref_bf16_t > 0 else 0.0,
            "ref_fp8_f32_peak_mfu_pct": round(100.0 * eff_useful_tflops / max(1e-6, ref_fp8_f32_t), 1) if ref_fp8_f32_t > 0 else 0.0,
            "ref_fp8_f16_peak_mfu_pct": round(100.0 * eff_useful_tflops / max(1e-6, ref_fp8_f16_t), 1) if ref_fp8_f16_t > 0 else 0.0,
            "phases_ms": phases_ms,
            "phases_pct": {
                k: round(100.0 * v / max(1e-6, med_step_ms), 1)
                for k, v in phases_ms.items()
            },
        }

        # Aggregate multi-rank cluster metrics & per-rank straggler telemetry on rank 0
        if dist_ctx.enabled:
            local_rank_summary = {
                "rank": int(dist_ctx.rank),
                "local_rank": int(dist_ctx.local_rank),
                "nvml_device_index": int(nvml_dev_idx),
                "step_ms_median": round(med_step_ms, 2),
                "ddp_allreduce_ms": round(phases_ms.get("ddp_allreduce", 0.0), 3),
                "optimizer_step_ms": round(phases_ms.get("optimizer_step", 0.0), 3),
                "peak_alloc_mib": round(peak_alloc_step / (1024.0 ** 2), 1),
                "peak_reserved_mib": round(peak_reserved_step / (1024.0 ** 2), 1),
                "driver_used_mib": round(float(driver_used_mib), 1) if driver_used_mib is not None else None,
                "sm_clock_mean_mhz": (
                    nvml_summary.get("sm_clock_mhz", {}).get("mean")
                    if isinstance(nvml_summary.get("sm_clock_mhz"), dict)
                    else None
                ),
                "power_mean_w": (
                    nvml_summary.get("power_w", {}).get("mean")
                    if isinstance(nvml_summary.get("power_w"), dict)
                    else None
                ),
                "temp_max_c": (
                    nvml_summary.get("temp_c", {}).get("max")
                    if isinstance(nvml_summary.get("temp_c"), dict)
                    else None
                ),
            }
            gathered_ranks: list[Any] | None = [None] * int(dist_ctx.world_size) if dist_ctx.is_main else None
            torch_mod.distributed.gather_object(local_rank_summary, gathered_ranks, dst=0)
            rank_rows = gathered_ranks if (dist_ctx.is_main and gathered_ranks) else [local_rank_summary]
            step_ms_vals = [float(r["step_ms_median"]) for r in rank_rows]
            min_step_ms = min(step_ms_vals)
            max_step_ms = max(step_ms_vals)
            global_step_sec = max(1e-6, max_step_ms * 1e-3)
            ws = int(dist_ctx.world_size)
            allred_steps = max(1, int(ddp_stats_timed.get("allreduce_steps", 0)))
            bytes_per_step = int(ddp_stats_timed.get("bytes_reduced", 0)) // allred_steps
            buckets_per_step = round(float(ddp_stats_timed.get("buckets_reduced", 0)) / allred_steps, 2)
            allred_ms = float(phases_ms.get("ddp_allreduce", 0.0))
            algbw_gbs = (bytes_per_step / max(1e-6, allred_ms * 1e-3) / 1e9) if allred_ms > 0.0 else 0.0
            busbw_gbs = algbw_gbs * (2.0 * (ws - 1) / ws) if ws > 1 else algbw_gbs
            res["distributed"].update(
                {
                    "allreduce_ms_median": round(allred_ms, 3),
                    "allreduce_pct_of_step": round(100.0 * allred_ms / max(1e-6, max_step_ms), 2),
                    "bytes_reduced_per_step": bytes_per_step,
                    "mib_reduced_per_step": round(bytes_per_step / (1024.0 ** 2), 2),
                    "buckets_per_step": buckets_per_step,
                    "algbw_gbs": round(algbw_gbs, 2),
                    "busbw_gbs": round(busbw_gbs, 2),
                    "step_ms_min": round(min_step_ms, 2),
                    "step_ms_max": round(max_step_ms, 2),
                    "straggler_skew_pct": round(100.0 * (max_step_ms / max(1e-6, min_step_ms) - 1.0), 2),
                    "ranks": rank_rows,
                }
            )
            res["step_timing"].update(
                {
                    "world_size": ws,
                    "global_step_ms_median": round(max_step_ms, 2),
                    "cluster_model_tok_per_s": round(ws * total_model_tokens / global_step_sec, 1),
                    "cluster_real_tok_per_s": round(ws * total_real_tokens / global_step_sec, 1),
                    "cluster_eff_useful_tflops": round(ws * flops_info["useful_total_tflops"] / global_step_sec, 2),
                    "cluster_eff_executed_tflops": round(ws * flops_info["executed_total_tflops"] / global_step_sec, 2),
                }
            )
            res["runtime_counters"]["ddp"] = ddp_stats_timed

        if chunks_per_step:
            n_c = len(chunks_per_step[0])
            res["per_chunk_ms"] = [
                {
                    "chunk_idx": ci,
                    "role": "local_only" if ci == 0 else f"remote_prefix_{ci * cfg.block_size}",
                    "median_ms": round(statistics.median(step[ci] for step in chunks_per_step), 2),
                }
                for ci in range(n_c)
            ]

        # 32-layer projection when profiled with fewer layers (clearly labeled!).
        # Account accurately for where LM-head backward executes:
        # - `fused_chunked` computes LM-head backward inline inside `loss_ce_fwd`, so
        #   `trunk_bwd_net_ms` is 100% trunk backward (`fixed_loss_bwd_est = 0.0`).
        # - Other backends (e.g. `cut`, `chunked`) run LM-head backward inside
        #   `trunk_bwd_net_ms`; refine with CUPTI `_cce_backward_kernel` once available.
        def _compute_projected_32l(cupti_info: dict[str, Any] | None = None) -> dict[str, Any]:
            if cfg.n_layer == 32:
                return {"is_projected": False, "source_layers": 32}
            s32 = 32.0 / max(1, cfg.n_layer)
            scaled_trunk_fwd = (
                phases_ms.get("linear_attn_fwd", 0.0)
                + phases_ms.get("mla_attn_fwd", 0.0)
                + phases_ms.get("mlp_fwd", 0.0)
            ) * s32
            scaled_recomp = recompute_total_ms * s32
            active_loss = ""
            try:
                active_loss = str(get_loss_backend_state().get("active") or "")
            except Exception:
                active_loss = str(res["config"].get("loss_backend") or "")
            if active_loss == "fused_chunked":
                fixed_loss_bwd_est = 0.0
            else:
                measured_cce_bwd = 0.0
                if cupti_info:
                    for tk in cupti_info.get("top_kernels", []):
                        if "_cce_backward_kernel" in str(tk.get("name", "")):
                            measured_cce_bwd += float(tk.get("total_ms", 0.0))
                if measured_cce_bwd > 0.0:
                    fixed_loss_bwd_est = min(trunk_bwd_net_ms, measured_cce_bwd)
                else:
                    fixed_loss_bwd_est = min(trunk_bwd_net_ms, phases_ms.get("loss_ce_fwd", 0.0) * 1.5)
            scaled_bwd_net = max(0.0, trunk_bwd_net_ms - fixed_loss_bwd_est) * s32 + fixed_loss_bwd_est
            scaled_opt = phases_ms.get("optimizer_step", 0.0) * s32
            fixed_parts = (
                phases_ms.get("h2d", 0.0)
                + embed_misc_fwd_ms
                + phases_ms.get("mtp_fwd", 0.0)
                + phases_ms.get("loss_ce_fwd", 0.0)
                + phases_ms.get("grad_clip_scale", 0.0) * (0.5 + 0.5 * s32)
            )
            proj_step_ms = scaled_trunk_fwd + scaled_recomp + scaled_bwd_net + scaled_opt + fixed_parts
            return {
                "is_projected": True,
                "source_layers": cfg.n_layer,
                "scale_factor": round(s32, 2),
                "fixed_loss_bwd_est_ms": round(fixed_loss_bwd_est, 2),
                "projected_step_ms": round(proj_step_ms, 2),
                "projected_model_tok_per_s": round(total_model_tokens / max(1e-6, proj_step_ms * 1e-3), 1),
                "projected_real_tok_per_s": round(total_real_tokens / max(1e-6, proj_step_ms * 1e-3), 1),
            }

        res["projected_32l"] = _compute_projected_32l(None)

        if data_wait_ms_samples:
            n_st = max(1, len(step_totals_ms))
            per_step_data_ms = sum(data_wait_ms_samples) / n_st
            res["data_pipeline"]["data_wait_ms_per_step"] = round(per_step_data_ms, 2)
            res["data_pipeline"]["data_wait_pct_of_step"] = round(100.0 * per_step_data_ms / max(1e-6, med_step_ms), 1)
            res["data_pipeline"]["chunk_wait_ms_median"] = round(statistics.median(data_wait_ms_samples), 2)

        res["nvml"] = nvml_summary

        # VRAM Anatomy
        opt_gpu_bytes = optimizer.state_vram_bytes() if hasattr(optimizer, "state_vram_bytes") else 0
        peak_alloc_mib = peak_alloc_step / (1024.0 ** 2)
        peak_res_mib = peak_reserved_step / (1024.0 ** 2)
        total_vram_mib = gpu.vram_gib * 1024.0
        driver_overhead_mib = max(0.0, float(driver_used_mib) - peak_res_mib) if driver_used_mib is not None else None
        headroom_mib = (
            max(0.0, total_vram_mib - float(driver_used_mib))
            if driver_used_mib is not None
            else max(0.0, total_vram_mib - peak_res_mib)
        )
        res["vram"] = {
            "total_vram_mib": round(total_vram_mib, 1),
            "weights_mib": round(param_bytes / (1024.0 ** 2), 1),
            "model_alloc_delta_mib": round(max(0, vram_after_model - vram_before_model) / (1024.0 ** 2), 1),
            "grads_mib": round(grad_bytes / (1024.0 ** 2), 1),
            "optim_gpu_state_mib": round(opt_gpu_bytes / (1024.0 ** 2), 1),
            "optim_pinned_host_mib": round(opt_pinned_host_bytes / (1024.0 ** 2), 1),
            "fwd_peak_alloc_mib": round(fwd_peak_alloc / (1024.0 ** 2), 1),
            "bwd_peak_alloc_mib": round(bwd_peak_alloc / (1024.0 ** 2), 1),
            "step_peak_allocated_mib": round(peak_alloc_mib, 1),
            "step_peak_reserved_mib": round(peak_res_mib, 1),
            "allocator_frag_mib": round(max(0.0, peak_res_mib - peak_alloc_mib), 1),
            "allocator_frag_pct": round(100.0 * max(0.0, peak_res_mib - peak_alloc_mib) / max(1.0, peak_res_mib), 1),
            "driver_used_mib": round(float(driver_used_mib), 1) if driver_used_mib is not None else None,
            "driver_overhead_mib": round(driver_overhead_mib, 1) if driver_overhead_mib is not None else None,
            "headroom_mib": round(headroom_mib, 1),
            "allocator_stats": {
                "alloc_conf": (
                    os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
                    or os.environ.get("PYTORCH_ALLOC_CONF")
                    or "<default>"
                ),
                "num_alloc_retries_delta": (
                    alloc_after["num_alloc_retries"] - alloc_before["num_alloc_retries"]
                    if alloc_after and alloc_before
                    else 0
                ),
                "num_alloc_retries_total": alloc_after.get("num_alloc_retries", 0),
                "num_ooms_delta": (
                    alloc_after["num_ooms"] - alloc_before["num_ooms"]
                    if alloc_after and alloc_before
                    else 0
                ),
                "segment_alloc_delta": (
                    alloc_after["segment_alloc"] - alloc_before["segment_alloc"]
                    if alloc_after and alloc_before
                    else 0
                ),
                "segment_free_delta": (
                    alloc_after["segment_free"] - alloc_before["segment_free"]
                    if alloc_after and alloc_before
                    else 0
                ),
                "segment_current": alloc_after.get("segment_current", 0),
                "alloc_calls_delta": (
                    alloc_after["alloc_calls"] - alloc_before["alloc_calls"]
                    if alloc_after and alloc_before
                    else 0
                ),
                "inactive_split_bytes_peak_mib": alloc_after.get("inactive_split_bytes_peak_mib", 0.0),
                "inactive_split_count_peak": alloc_after.get("inactive_split_count_peak", 0),
                "oversize_allocations_peak": alloc_after.get("oversize_allocations_peak", 0),
                "alloc_retries_per_step": alloc_retries_per_step,
                "segment_alloc_per_step": segment_alloc_per_step,
                "segment_free_per_step": segment_free_per_step,
            },
        }

        # --- Phase D: Clean Steady-State CUPTI Hardware Anatomy ---
        # Print Phase C measured summary before CUPTI so multi-chunk runs expose timing
        # immediately even when Kineto tree post-processing takes minutes on CPU.
        if dist_ctx.is_main:
            if dist_ctx.enabled:
                print(
                    f"[e2e] Phase C done | global_step={res['step_timing'].get('global_step_ms_median')} ms | "
                    f"cluster={res['step_timing'].get('cluster_model_tok_per_s')} model tok/s "
                    f"({res['step_timing'].get('cluster_real_tok_per_s')} real tok/s) | "
                    f"AllReduce={res['distributed'].get('allreduce_ms_median')} ms "
                    f"({res['distributed'].get('allreduce_pct_of_step')}%, busbw={res['distributed'].get('busbw_gbs')} GB/s) | "
                    f"Opt={phases_ms.get('optimizer_step', 0.0)} ms",
                    flush=True,
                )
            else:
                print(
                    f"[e2e] Phase C done | step={res['step_timing'].get('step_ms_median')} ms | "
                    f"{res['step_timing'].get('model_tok_per_s')} model tok/s "
                    f"({res['step_timing'].get('real_tok_per_s')} real tok/s)",
                    flush=True,
                )

        # Under DDP, ALL ranks execute the steady-state step in lockstep so NCCL AllReduce &
        # TE FP8 amax_reduce never deadlock, while only rank 0 attaches torch.profiler.
        if enable_cupti:
            if dist_ctx.enabled:
                dist_barrier(dist_ctx)
            with StepBoundaryGC(enabled=step_gc.enabled, interval=0):
                if dist_ctx.is_main:
                    try:
                        from torch.profiler import ProfilerActivity, profile

                        torch_mod.cuda.synchronize()
                        cupti_alloc_before = _snapshot_cuda_alloc_stats(torch_mod)
                        with profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            record_shapes=False,
                            profile_memory=False,
                            with_stack=False,
                        ) as prof:
                            t0 = time.perf_counter()
                            _run_one_step(None, None)
                            torch_mod.cuda.synchronize()
                            wall_ms = (time.perf_counter() - t0) * 1000.0
                        cupti_alloc_after = _snapshot_cuda_alloc_stats(torch_mod)
                        res["cupti"] = _parse_cupti_profiler(prof, wall_ms=wall_ms)
                        if cupti_alloc_before and cupti_alloc_after:
                            res["cupti"]["alloc_retries_delta"] = (
                                cupti_alloc_after["num_alloc_retries"] - cupti_alloc_before["num_alloc_retries"]
                            )
                            res["cupti"]["segment_alloc_delta"] = (
                                cupti_alloc_after["segment_alloc"] - cupti_alloc_before["segment_alloc"]
                            )
                            res["cupti"]["segment_free_delta"] = (
                                cupti_alloc_after["segment_free"] - cupti_alloc_before["segment_free"]
                            )
                        res["projected_32l"] = _compute_projected_32l(res["cupti"])
                        if trace_out:
                            prof.export_chrome_trace(trace_out)
                            res["cupti"]["trace_out"] = trace_out
                    except Exception as exc:
                        res["errors"].append(f"cupti: {exc!r}")
                else:
                    _run_one_step(None, None)
                    torch_mod.cuda.synchronize()
            if dist_ctx.enabled:
                dist_barrier(dist_ctx)

        # Collect fail-closed fast-path hit counters
        try:
            from speed.optim.newton_schulz import get_muon_triton_stats
            res["runtime_counters"]["muon_triton"] = get_muon_triton_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2 import get_gdn2_runtime_stats
            res["runtime_counters"]["gdn2"] = get_gdn2_runtime_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.landmark.hisa_training import get_hisa_runtime_stats
            res["runtime_counters"]["hisa"] = get_hisa_runtime_stats(reset=False)
        except Exception:
            pass
        try:
            res["runtime_counters"]["loss"] = get_loss_backend_state()
        except Exception:
            pass
        try:
            from speed.rmsnorm.triton_kernel import get_rmsnorm_fusion_stats
            res["runtime_counters"]["rmsnorm"] = get_rmsnorm_fusion_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.gating import get_fused_gate_stats
            res["runtime_counters"]["mla_gate"] = get_fused_gate_stats(reset=False)
        except Exception:
            pass
        try:
            if hasattr(optimizer, "get_stats"):
                res["runtime_counters"]["muon"] = optimizer.get_stats()
        except Exception:
            pass
        try:
            from speed.gdn2.triton.frontend_fusion import get_gdn2_frontend_stats
            res["runtime_counters"]["gdn2_frontend"] = get_gdn2_frontend_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.fp8 import (
                get_compressed_mlp_stats,
                get_fp8_gemm_accum_config,
                get_fp8_scale_inv_cache_stats,
                get_sm120_fp8_gemm_stats,
                get_wave19_defrag_stats,
                get_wave20_bw_stats,
                get_wave23_fp8_stats,
            )
            res["runtime_counters"]["fp8_gemm_accum"] = get_fp8_gemm_accum_config()
            res["runtime_counters"]["fp8_scale_inv_cache"] = get_fp8_scale_inv_cache_stats(reset=False)
            res["runtime_counters"]["sm120_fp8_gemm"] = get_sm120_fp8_gemm_stats(reset=False)
            res["runtime_counters"]["compressed_mlp"] = get_compressed_mlp_stats(reset=False)
            res["runtime_counters"]["wave19_defrag"] = get_wave19_defrag_stats(reset=False)
            res["runtime_counters"]["wave20_bw"] = get_wave20_bw_stats(reset=False)
            res["runtime_counters"]["wave23_fp8"] = get_wave23_fp8_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.landmark.training import get_local_compile_glue_stats
            res["runtime_counters"]["local_compile_glue"] = get_local_compile_glue_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.sm120_fp8_attn import get_mla_sm120_fp8_attn_stats
            res["runtime_counters"]["mla_sm120_fp8"] = get_mla_sm120_fp8_attn_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.loss.ce_kernels import get_fused_chunked_ce_stats
            res["runtime_counters"]["fused_chunked_ce"] = get_fused_chunked_ce_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
            res["runtime_counters"]["gdn2_cuda"] = get_gdn2_cuda_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.rope import get_rope_stats
            res["runtime_counters"]["rope"] = get_rope_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.landmark.mla_unified.router import get_hisa_router_stats
            res["runtime_counters"]["hisa_router"] = get_hisa_router_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mlp import get_fused_mlp_stats
            res["runtime_counters"]["fused_mlp"] = get_fused_mlp_stats(reset=False)
        except Exception:
            pass
        res["runtime_counters"]["umolt"] = {
            "enabled": bool(getattr(cfg, "umolt_enabled", False)),
            "encoder_layers": int(getattr(cfg, "umolt_encoder_layers", 0)),
            "num_loops": int(getattr(cfg, "umolt_num_loops", 1)),
            "stored_layers": int(cfg.n_layer),
        }
        try:
            from fla.ops.kda.gate import get_kda_gate_bwd_stats
            res["runtime_counters"]["kda_gate_bwd"] = get_kda_gate_bwd_stats(reset=False)
        except Exception:
            pass
        try:
            from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
            res["runtime_counters"]["gdn2_intra"] = get_gdn2_intra_stats(reset=False)
        except Exception:
            pass
        try:
            from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats
            res["runtime_counters"]["gdn2_bwd"] = get_gdn2_bwd_stats(reset=False)
        except Exception:
            pass
        try:
            from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
            res["runtime_counters"]["gdn2_delta_h"] = get_delta_h_wave17_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats
            res["runtime_counters"]["gdn2_intracard_cp"] = get_intracard_cp_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
            res["runtime_counters"]["gdn2_cuda"] = get_gdn2_cuda_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.runtime.act_offload import get_act_offload_stats
            res["runtime_counters"]["act_offload"] = get_act_offload_stats(reset=False)
        except Exception:
            pass
        try:
            from fla.ops.gla.chunk import get_gla_fwd_o_norm_stats
            res["runtime_counters"]["gla_fwd_o_norm"] = get_gla_fwd_o_norm_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.triton.fused_conv_norm import get_fused_conv_norm_stats
            res["runtime_counters"]["gdn2_conv_norm"] = get_fused_conv_norm_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.triton.conv_norm_tilelang import get_tilelang_conv_norm_stats
            res["runtime_counters"]["gdn2_tl_conv_norm"] = get_tilelang_conv_norm_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla import get_mla_pipeline_stats
            res["runtime_counters"]["mla_pipeline"] = get_mla_pipeline_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.fused_pipeline import get_wave24_mla_stats
            res["runtime_counters"]["wave24_mla"] = get_wave24_mla_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.remote_router_triton import get_mla_remote_router_stats
            res["runtime_counters"]["mla_remote_router"] = get_mla_remote_router_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.mola import get_mola_stats
            res["runtime_counters"]["mola"] = get_mola_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.model.residual_passthrough import get_residual_passthrough_stats
            res["runtime_counters"]["residual_passthrough"] = get_residual_passthrough_stats(reset=False)
        except Exception:
            pass

    except Exception as exc:
        res["status"] = "error"
        tb = traceback.format_exc()
        res["errors"].append(f"e2e_anatomy: {exc!r}\n{tb}")
        if dist_ctx.enabled:
            print(f"[e2e][rank={dist_ctx.rank}] FATAL: {exc!r}\n{tb}", file=sys.stderr, flush=True)
            raise
    finally:
        if real_stream is not None:
            try:
                real_stream.close()
            except Exception:
                pass
        del model, optimizer
        _cleanup_cuda(torch_mod)

    return res


