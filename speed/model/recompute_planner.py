"""Fine-grained Pareto VRAM recomputation planner for GDN-2, MLA, and MLP layers."""

from __future__ import annotations

import os


def resolve_default_gdn2_checkpoint_stride(
    *,
    kda_mixer: str,
    sm120_fp4_enabled: bool,
    n_layer: int,
    kda_to_mla_ratio: int,
    batch_size: int,
    seq_len: int,
    n_head: int,
    head_dim: int,
    total_vram_bytes: int | None = None,
) -> int:
    """Resolve safe default GDN-2 block-checkpoint stride (1 or 2) from device VRAM.

    Empirically measured on NVIDIA L4 (T=8192, H=20, D=128): one uncheckpointed
    GDN-2 attention layer retains ~584 MiB (~29.2 * B * T * H * D bytes). Using a
    conservative 32 * B * T * H * D estimate and capping extra SavedAct at <=25%
    of device VRAM enables stride=2 wherever safe (e.g., 8L@8k on L4 22G,
    32L@8k on RTX 5090 32G, 32L@16k on H100 80G) while keeping stride=1 on
    tighter footprints (T4 16G, 32L@16k on 32G, 32L@8k on 24G, or SM120 FP4).
    """
    if str(kda_mixer).lower() != "gdn2" or bool(sm120_fp4_enabled):
        return 1
    if total_vram_bytes is None:
        try:
            import torch

            if torch.cuda.is_available():
                total_vram_bytes = int(torch.cuda.get_device_properties(0).total_memory)
            else:
                return 1
        except Exception:
            return 1
    if int(total_vram_bytes) < (20 << 30):
        return 1
    interval = max(1, int(kda_to_mla_ratio) + 1)
    n_mla = sum(1 for i in range(int(n_layer)) if ((i + 1) % interval) == 0)
    n_lin = max(0, int(n_layer) - n_mla)
    unckpt_layers = n_lin // 2
    if unckpt_layers <= 0:
        return 1
    extra_bytes = (
        unckpt_layers * 32 * max(1, int(batch_size)) * int(seq_len) * int(n_head) * int(head_dim)
    )
    return 2 if extra_bytes <= int(0.25 * int(total_vram_bytes)) else 1


def resolve_default_gdn2_checkpoint_policy(
    *,
    kda_mixer: str,
    sm120_fp4_enabled: bool,
    n_layer: int,
    kda_to_mla_ratio: int,
    batch_size: int,
    seq_len: int,
    n_head: int,
    head_dim: int,
    mtp_enabled: bool = True,
    total_vram_bytes: int | None = None,
) -> tuple[bool, int, bool]:
    """Resolve full VRAM-aware GDN-2 checkpoint policy: ``(kda_ckpt, stride, mtp_ckpt)``.

    Calibrated on NVIDIA L4 (8L@8K BF16, B=1, H=20, D=128):
      - All checkpointed (stride=1):  7.05 GiB peak
      - Half checkpointed (stride=2): 10.03 GiB peak
      - Zero checkpointing (off):     13.29 GiB peak (+892 MiB/unckpt GDN-2 layer
        including direct internal retain, -103.8 ms / -5.8% faster per step).

    Using a conservative 51 * B * T * H * D (~1020 MiB/layer at 8K) estimate plus
    base non-GDN2 footprint (5.0 GiB + 0.30 GiB * n_layer) capped strictly at <=72%
    of device VRAM (leaving >=28% free headroom):
      - Disables redundant GDN-2 + MTP recompute when full activations safely fit
        (e.g., 8L@8K on L4 22G, 32L@8K BF16 on H100 80G, 32L@16K BF16 on H200 141G);
      - Falls back to stride=2 or stride=1 on tighter envelopes (e.g., 32L@8K on 5090
        32G stays stride=2, 32L@8K on 24G / T4 16G / SM120 FP4 stays stride=1).
    """
    if str(kda_mixer).lower() != "gdn2" or bool(sm120_fp4_enabled):
        return True, 1, True
    vram = total_vram_bytes
    if vram is None:
        try:
            import torch

            if torch.cuda.is_available():
                vram = int(torch.cuda.get_device_properties(0).total_memory)
            else:
                return True, 1, True
        except Exception:
            return True, 1, True
    vram = int(vram)
    if vram < (20 << 30):
        return True, 1, True

    interval = max(1, int(kda_to_mla_ratio) + 1)
    n_mla = sum(1 for i in range(int(n_layer)) if ((i + 1) % interval) == 0)
    n_lin = max(0, int(n_layer) - n_mla)
    n_mtp = 1 if bool(mtp_enabled) else 0
    per_layer_bytes = 51 * max(1, int(batch_size)) * int(seq_len) * int(n_head) * int(head_dim)
    base_bytes = (5 << 30) + int(n_layer) * (307 << 20)

    if base_bytes + (n_lin + n_mtp) * per_layer_bytes <= int(0.72 * vram):
        return False, 1, False

    stride = resolve_default_gdn2_checkpoint_stride(
        kda_mixer=kda_mixer,
        sm120_fp4_enabled=sm120_fp4_enabled,
        n_layer=n_layer,
        kda_to_mla_ratio=kda_to_mla_ratio,
        batch_size=batch_size,
        seq_len=seq_len,
        n_head=n_head,
        head_dim=head_dim,
        total_vram_bytes=vram,
    )
    unckpt_trunk = (n_lin // 2) if stride == 2 else 0
    mtp_fits = (base_bytes + (unckpt_trunk + n_mtp) * per_layer_bytes) <= int(0.68 * vram)
    return True, stride, (False if (n_mtp > 0 and mtp_fits) else True)


def _evenly_spaced_indices(count: int, total: int) -> tuple[int, ...]:
    """Select ``count`` evenly spread indices from ``0..total-1``."""
    count = max(0, min(int(count), int(total)))
    if count == 0:
        return ()
    if count >= total:
        return tuple(range(total))
    # Spread selections uniformly across depth so activation peaks stay balanced.
    chosen: list[int] = []
    used: set[int] = set()
    for i in range(count):
        idx = int((i * total) // count)
        while idx in used and idx + 1 < total:
            idx += 1
        used.add(idx)
        chosen.append(idx)
    return tuple(sorted(chosen))


def parse_recompute_layer_selection(
    raw: str | None,
    total_layers: int,
    *,
    flag_name: str,
) -> tuple[int, ...] | None:
    """Parse an explicit per-layer recompute selector: ``auto`` | ``<count>`` | ``i,j,k``."""
    s = str(raw or "auto").strip().lower()
    if s in ("", "auto"):
        return None
    if s in ("none", "off", "false"):
        return ()
    if s in ("all", "true"):
        return tuple(range(max(0, int(total_layers))))
    if "," not in s:
        try:
            cnt = int(s)
        except ValueError as exc:
            raise RuntimeError(
                f"{flag_name} must be auto|all|none|<int count>|<comma indices>, got {raw!r}"
            ) from exc
        if cnt < 0 or cnt > int(total_layers):
            raise RuntimeError(
                f"{flag_name}={cnt} out of range [0, {int(total_layers)}]"
            )
        return _evenly_spaced_indices(cnt, int(total_layers))
    out: list[int] = []
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            idx = int(tok)
        except ValueError as exc:
            raise RuntimeError(
                f"{flag_name} contains non-integer index {tok!r} in {raw!r}"
            ) from exc
        if idx < 0 or idx >= int(total_layers):
            raise RuntimeError(
                f"{flag_name} index {idx} out of range [0, {int(total_layers) - 1}]"
            )
        if idx not in out:
            out.append(idx)
    return tuple(sorted(out))


def resolve_recompute_vram_budget_frac(
    raw: str | float | None,
    total_vram_bytes: int | None = None,
) -> float:
    """Resolve ``RECOMPUTE_VRAM_BUDGET_FRAC`` (`auto` or numeric `[0.40, 0.95]`).

    In `auto` mode, keeps `0.78` when VRAM cannot be detected, and otherwise
    reserves a fixed ~3.45 GiB safety margin (driver context ~1.09 GiB +
    allocator fragmentation ~0.60 GiB + ~1.8–2.0 GiB target headroom) clamped
    to `[0.78, 0.94]`.
    """
    if raw is None:
        s = "auto"
    else:
        s = str(raw).strip().lower()
    if s in ("", "auto"):
        if total_vram_bytes is None or int(total_vram_bytes) <= 0:
            return 0.78
        vram_gib = float(int(total_vram_bytes)) / float(1 << 30)
        reserve_gib = 3.45
        frac = (vram_gib - reserve_gib) / max(1e-6, vram_gib)
        return round(max(0.78, min(0.94, frac)), 4)
    try:
        bf = float(s)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"RECOMPUTE_VRAM_BUDGET_FRAC must be 'auto' or in [0.40, 0.95], got {raw!r}"
        ) from exc
    if not (0.40 <= bf <= 0.95):
        raise RuntimeError(f"RECOMPUTE_VRAM_BUDGET_FRAC must be in [0.40, 0.95], got {raw!r}")
    return bf


def plan_fine_grained_recompute_schedule(
    *,
    kda_mixer: str,
    sm120_fp4_enabled: bool,
    n_layer: int,
    n_embd: int,
    n_head: int,
    head_dim: int,
    kda_to_mla_ratio: int,
    batch_size: int,
    seq_len: int,
    logical_chunks: int = 1,
    loop_steps: int = 1,
    mtp_enabled: bool = True,
    total_vram_bytes: int | None = None,
    budget_frac: float | str = 0.78,
    gdn2_outer_ckpt_layers: str = "auto",
    gdn2_internal_recompute_mode: str = "auto",
    mlp_recompute_fc1: str = "auto",
    mlp_recompute_fc1_layers: str = "auto",
    mlp_fc1_supported: bool = True,
    mla_recompute_prefix: str = "auto",
    mtp_checkpoint_block: str = "auto",
    gdn2_exclude_o_proj: str = "auto",
    gdn2_recompute_lowrank_gates: str = "auto",
    gdn2_outer_save_o: str = "auto",
    muon_offload_cpu: bool = False,
    expand_v: float = 1.0,
    gdn2_bw_rank: int = 0,
    fp8_mlp_compress_act: bool = False,
    extra_ce_scratch_b: int = 0,
    gdn2_skip_core_tier: str | None = None,
    mla_fp8_slim_act: bool = False,
    fp8_mlp_checkpoint: str = "auto",
    sm120_fp8_mlp_epilogue: bool = False,
    loop_core_start: int = 0,
    loop_core_end: int | None = None,
    umolt_enabled: bool = False,
    umolt_num_loops: int = 1,
    umolt_detach_loop_feedback: bool = True,
    umolt_encoder_layers: int = 0,
    act_offload_mlp: str = "0",
    act_offload_prefetch_horizon: int = 2,
    act_offload_max_host_bytes: int | None = None,
) -> dict[str, object]:
    """Pareto-optimal fine-grained recomputation planner ordered by empirical ms/GiB cost.

    Empirical L4 BF16 Pareto ladder (measured end-to-end across 8L and 32L 1.07B):
      1. MLA prefix recompute (@ >=16K prefix):      6.4 ms/GiB
      2. GDN-2 h+v_new only (h_only):                7.3 ms/GiB (-120 MiB/L @ 8K, +0.73 ms)
      3. GDN-2 full core internal (core):            5.3-11 ms/GiB (-285 MiB/L total @ 8K)
      4. MLA prefix recompute (@ <16K prefix):      13.1 ms/GiB
      5. GDN-2 outer ckpt excl. o_proj (outer_no_o):23.5 ms/GiB (-400 MiB/L more)
      6. MTP outer block ckpt:                      25.3 ms/GiB
      7. MLP fc1-only recompute (drop h_pre):       29.4 ms/GiB (-80 MiB/eff_L @ 8K, +2.30 ms)
      8. GDN-2 outer_full (include o_proj):         25-30 ms/GiB fallback
    """
    bf = resolve_recompute_vram_budget_frac(budget_frac, total_vram_bytes)
    loops = int(loop_steps)
    if (not bool(umolt_enabled)) and loops not in (1, 2):
        raise RuntimeError(f"loop_steps must be 1 or 2, got {loop_steps!r}")
    if loops < 1:
        raise RuntimeError(f"loop_steps must be >= 1, got {loop_steps!r}")

    int_mode_req = str(gdn2_internal_recompute_mode or "auto").strip().lower()
    if int_mode_req not in ("auto", "none", "h_only", "core"):
        raise RuntimeError(
            f"GDN2_INTERNAL_RECOMPUTE_MODE must be auto|none|h_only|core, got {gdn2_internal_recompute_mode!r}"
        )
    mlp_req = str(mlp_recompute_fc1 or "auto").strip().lower()
    if mlp_req not in ("auto", "0", "1", "false", "true"):
        raise RuntimeError(f"MLP_RECOMPUTE_FC1 must be auto|0|1, got {mlp_recompute_fc1!r}")
    mla_pref_req = str(mla_recompute_prefix or "auto").strip().lower()
    if mla_pref_req not in ("auto", "0", "1", "false", "true"):
        raise RuntimeError(f"MLA_RECOMPUTE_PREFIX must be auto|0|1, got {mla_recompute_prefix!r}")
    mtp_req = str(mtp_checkpoint_block or "auto").strip().lower()
    if mtp_req not in ("auto", "0", "1", "false", "true"):
        raise RuntimeError(f"MTP_CHECKPOINT_BLOCK must be auto|0|1, got {mtp_checkpoint_block!r}")
    lr_req = str(gdn2_recompute_lowrank_gates or "auto").strip().lower()
    if lr_req not in ("auto", "0", "1", "false", "true", "no", "yes"):
        raise RuntimeError(
            f"GDN2_RECOMPUTE_LOWRANK_GATES must be auto|0|1, got {gdn2_recompute_lowrank_gates!r}"
        )
    save_o_req = str(gdn2_outer_save_o or "auto").strip().lower()
    if save_o_req not in ("auto", "0", "1", "false", "true", "no", "yes"):
        raise RuntimeError(
            f"GDN2_OUTER_SAVE_O_FOR_REPLAY must be auto|0|1, got {gdn2_outer_save_o!r}"
        )
    skip_core_raw = (
        os.environ.get("GDN2_RECOMPUTE_SKIP_CORE", "auto")
        if gdn2_skip_core_tier is None
        else gdn2_skip_core_tier
    )
    skip_req = str(skip_core_raw or "auto").strip().lower()
    if skip_req not in ("auto", "0", "1", "false", "true", "no", "yes"):
        raise RuntimeError(
            f"GDN2_RECOMPUTE_SKIP_CORE must be auto|0|1, got {skip_core_raw!r}"
        )
    fp8_mlp_req = str(fp8_mlp_checkpoint or "auto").strip().lower()
    if fp8_mlp_req not in ("auto", "0", "1"):
        raise RuntimeError(
            f"FP8_MLP_CHECKPOINT must be auto|0|1, got {fp8_mlp_checkpoint!r}"
        )
    from speed.runtime.act_offload import (
        parse_act_offload_env,
        resolve_act_offload_max_host_bytes,
    )

    ao_cfg = parse_act_offload_env(
        mode_raw=act_offload_mlp,
        horizon_raw=str(act_offload_prefetch_horizon),
    )
    ao_horizon = int(ao_cfg.prefetch_horizon)
    ao_max_host_b = (
        resolve_act_offload_max_host_bytes(ao_cfg.max_host_gib_raw)
        if act_offload_max_host_bytes is None
        else max(0, int(act_offload_max_host_bytes))
    )

    interval = max(1, int(kda_to_mla_ratio) + 1)
    n_mla = sum(1 for i in range(int(n_layer)) if ((i + 1) % interval) == 0)
    n_lin = max(0, int(n_layer) - n_mla)
    n_mtp = 1 if bool(mtp_enabled) else 0
    n_mlp = int(n_layer) + n_mtp
    c_start = max(0, int(loop_core_start))
    c_end = (
        int(n_layer)
        if (loop_core_end is None or int(loop_core_end) <= 0)
        else min(int(n_layer), int(loop_core_end))
    )
    if c_start >= c_end:
        c_start, c_end = 0, int(n_layer)
    block_passes: list[int] = [
        (loops if (c_start <= i < c_end) else 1) for i in range(int(n_layer))
    ]
    lin_passes: list[int] = [
        block_passes[i] for i in range(int(n_layer)) if ((i + 1) % interval) != 0
    ]
    eff_trunk_layers = sum(block_passes)
    eff_mla_layers = sum(
        block_passes[i] for i in range(int(n_layer)) if ((i + 1) % interval) == 0
    )
    eff_lin_layers = sum(lin_passes)

    explicit_outer = parse_recompute_layer_selection(
        gdn2_outer_ckpt_layers, n_lin, flag_name="GDN2_OUTER_CKPT_LAYERS"
    )
    explicit_mlp = parse_recompute_layer_selection(
        mlp_recompute_fc1_layers, n_mlp, flag_name="MLP_RECOMPUTE_FC1_LAYERS"
    )
    if mlp_req in ("0", "false"):
        explicit_mlp = ()
    elif mlp_req in ("1", "true") and explicit_mlp is None:
        explicit_mlp = tuple(range(n_mlp))

    vram = total_vram_bytes
    if vram is None:
        try:
            import torch

            if torch.cuda.is_available():
                vram = int(torch.cuda.get_device_properties(0).total_memory)
        except Exception:
            vram = None

    b = max(1, int(batch_size))
    s_len = max(1, int(seq_len))
    head_v_dim = max(1, int(round(int(head_dim) * float(expand_v))))
    bthk = b * s_len * max(1, int(n_head)) * max(1, int(head_dim))
    bthv = b * s_len * max(1, int(n_head)) * head_v_dim
    scale = (b * s_len) / 8192.0
    nt = max(1, (s_len + 63) // 64)

    # Calibrated to empirical L4 / RTX 5090 measurements across 8L, 16L, and 32L.
    # Weights/grads/optimizer states scale with physical n_layer and (n_embd/1280)^2
    # (Loop-2 shares all parameters), while trunk activations scale with effective depth
    # (Sandwich Prelude/Coda execute once; Core executes `loops` times; MTP always runs once).
    # Offloading Muon momentum buffers to pinned CPU RAM (R17) saves ~0.060 GiB/layer @ d=1280.
    eff_mlp = eff_trunk_layers + n_mtp
    eff_mla = eff_mla_layers
    emb_width_scale = float(n_embd) / 1280.0
    layer_width_scale = emb_width_scale * emb_width_scale
    mla_head_scale = 0.35 + 0.65 * (float(max(1, int(n_head))) / 20.0)
    ws_width_scale = 0.55 + 0.45 * emb_width_scale
    if bool(fp8_mlp_compress_act):
        # Empirically calibrated from RTX 5090 TE v2.10 FP8 16Lx2 (W+G=1.71G, Saved=16.82G, Peak=23.30G)
        # and 32Lx2 (24 outer_full: Peak=21.42G/Drv=22.77G; 24 outer_no_o+4 save_o: Peak=23.62G/Drv=24.72G;
        # 22 outer_no_o+2 h_only: Drv=27.09G):
        #   - static W+G with pinned-host Muon: ~0.088*(d/1280)^2 GiB/L + 0.36*(d/1280) GiB (3.18 GiB @32L d1280)
        #   - GPU-resident FP32 Muon adds +0.088*(d/1280)^2 GiB/L (+2.816 GiB @32L d1280; measured 2.805 GiB)
        #   - compressed FP8 MLP: 7.125 * C * B * T (142.5 MiB/eff @16K); outer ckpt frees 5.125 * C * B * T
        #   - Wave 24 slim MLA: ~230 MiB/eff @16K H=20 (scaled by head count for wider models)
        #   - Transient peak above SavedAct+W+G (CE + backward scratch ~5.30 GiB @16K d=1280).
        static_per_layer_gib = (0.088 if bool(muon_offload_cpu) else 0.176) * layer_width_scale
        static_b = int((static_per_layer_gib * int(n_layer) + 0.36 * emb_width_scale) * (1 << 30))
        mlp_per_eff_mib = 7.125 * int(n_embd) * 8192.0 / float(1 << 20)
        fp8_mlp_outer_save_b = int(5.125 * b * s_len * int(n_embd))
        mla_per_eff_mib = (118.0 if bool(mla_fp8_slim_act) else 215.0) * mla_head_scale
        non_gdn2_b = int((eff_mlp * mlp_per_eff_mib + eff_mla * mla_per_eff_mib + 120 * emb_width_scale) * scale * (1 << 20))
        # Split fixed CUDA driver/context overhead (~1.20 GiB) from scale- and width-dependent
        # transient scratch (2.05 * scale * (0.45 + 0.55 * width^2)): preserves exact 5.30 GiB
        # at 16K d=1280 while preventing 4K/2B wide-model headroom under-estimation.
        ws_b = int(
            (1.20 + 2.05 * scale * (0.45 + 0.55 * layer_width_scale)) * (1 << 30)
        ) + max(0, int(extra_ce_scratch_b))
    else:
        static_per_layer_gib = (0.115 if bool(muon_offload_cpu) else 0.203) * layer_width_scale
        static_b = int((static_per_layer_gib * int(n_layer) + 0.50 * emb_width_scale) * (1 << 30))
        mlp_per_eff_mib = 140.0 * emb_width_scale
        fp8_mlp_outer_save_b = 0
        mla_per_eff_mib = (150.0 if bool(mla_fp8_slim_act) else 215.0) * mla_head_scale
        non_gdn2_b = int((eff_mlp * mlp_per_eff_mib + eff_mla * mla_per_eff_mib + 160 * emb_width_scale) * scale * (1 << 20))
        ws_b = int(1.65 * scale * ws_width_scale * (1 << 30)) + max(0, int(extra_ce_scratch_b))
    # P1a fused SM120 MLP epilogue eliminates the transient BF16 fc1_out buffer (~160 MiB @ 16K).
    if bool(sm120_fp8_mlp_epilogue):
        p1a_ws_save_b = int(4 * b * s_len * int(n_embd) * 2)
        ws_b = max(0, ws_b - min(ws_b, p1a_ws_save_b))
    extra_loop_mem_b = (
        max(0, eff_lin_layers - n_lin) * (4 * b * int(n_head) * int(head_dim) * head_v_dim)
        if (loops > 1 and int(logical_chunks) > 1)
        else 0
    )
    prefix_len = max(0, (max(1, int(logical_chunks)) - 1) * s_len)
    mla_prefix_b = eff_mla * (2 * b * int(n_head) * prefix_len * 64 * 2)
    umolt_extra_b = 0
    if bool(umolt_enabled):
        u_loops = max(1, int(umolt_num_loops))
        enc_l = int(umolt_encoder_layers) if int(umolt_encoder_layers) > 0 else (int(n_layer) // 2)
        n_enc_mla = sum(1 for i in range(min(int(n_layer), enc_l)) if ((i + 1) % interval) == 0)
        # Active loop activations beyond single-KV MLA baseline (after zero-stack depth_kv & fused gate/k-pack):
        #   - prev_z + enc_residual + z_curr (3 * B * T * C * 2B)
        #   - depth_kv_bank unique own_kv pairs held alongside Memory KV in Loop 2 (n_enc_mla * 2 * B * T * H * 64 * 2B)
        #   - extra Encoder Memory-KV projections & QK-norm saved buffers (~2 * n_enc_mla * B * T * C * 2B)
        #   - extra kv_mem static params/grads (~8 MiB/enc_mla * layer_width_scale)
        act_mult = 1 if bool(umolt_detach_loop_feedback) else u_loops
        umolt_loop_bufs_b = 3 * b * s_len * int(n_embd) * 2
        umolt_depth_bank_b = act_mult * n_enc_mla * (2 * b * s_len * max(1, int(n_head)) * 64 * 2)
        umolt_mem_kv_act_b = act_mult * n_enc_mla * (b * s_len * int(n_embd) * 3)
        umolt_static_b = int(n_enc_mla * 8 * layer_width_scale * (1 << 20))
        umolt_logical_state_b = (
            u_loops * (
                n_lin * (4 * b * max(1, int(n_head)) * int(head_dim) * head_v_dim)
                + n_mla * (b * prefix_len * (256 + 16) * 2)
            )
            if int(logical_chunks) > 1
            else 0
        )
        umolt_extra_b = (
            umolt_loop_bufs_b
            + umolt_depth_bank_b
            + umolt_mem_kv_act_b
            + umolt_static_b
            + umolt_logical_state_b
        )

    h_b = 2 * b * nt * max(1, int(n_head)) * max(1, int(head_dim)) * head_v_dim
    h_only_save_b = 2 * bthv + h_b
    is_calibrated_gdn2 = (
        int(head_dim) != 128 or abs(float(expand_v) - 1.0) > 1e-6 or int(gdn2_bw_rank) > 0
    )
    skip_core_active = bool(
        (skip_req in ("1", "true", "yes"))
        or (
            skip_req == "auto"
            and is_calibrated_gdn2
            and int(head_dim) <= 64
            and bool(fp8_mlp_compress_act)
        )
    )
    if is_calibrated_gdn2:
        # Calibrated to L40S / RTX 5090 TE FP8 Option C (K=64, V=128, bw_rank=128) E2E:
        # Under TE FP8 compressed MLP (measured 16Lx2 & 32Lx2 @16K on RTX 5090):
        #   - outer_full: shared residual x + tiny conv/state (~10 MiB/eff_L = 0.25*bthk + 0.125*bthv)
        #   - outer_no_o: TEManagedLinear saves only o_proj E4M3 colwise (40 MiB) + state (~50 MiB/eff_L)
        #   - h_only (with lr_gates=True, skip_core=True): measured ~675 MiB/eff_L (modeled ~691 MiB/eff_L)
        if bool(fp8_mlp_compress_act):
            t3_b = int(0.25 * bthk + 0.125 * bthv)
            t2_b = int(0.25 * bthk + 1.125 * bthv)
            t1b_b = int(13.5 * bthk + 12.5 * bthv)
            g_last_b = 4 * b * nt * max(1, int(n_head)) * max(1, int(head_dim))
            t1a_b = t1b_b + int(4.0 * bthk + 2.0 * bthv) + g_last_b
        else:
            t3_b = int(0.625 * bthk + 0.625 * bthv)
            t2_b = int(1.25 * bthk + 2.0 * bthv)
            t1b_b = t2_b + int(16.0 * bthk + 10.0 * bthv) + 4 * b * s_len * int(n_embd)
            if skip_core_active and int(head_dim) <= 64:
                g_last_b = 4 * b * nt * max(1, int(n_head)) * max(1, int(head_dim))
                t1a_b = t1b_b + int(6.0 * bthk + 2.0 * bthv) + g_last_b
            else:
                t1a_b = t1b_b + int(10.0 * bthk + 2.0 * bthv)
        t0_b = t1a_b + 2 * bthv + h_b
    else:
        # Scaled by (bthk, bthv) so expand_v=1.0 reproduces exact Wave-9 numbers (37.5 / 23.25 / 3.25 / 1.25 * bthd).
        t0_b = int(19.5 * bthk + 14.0 * bthv + h_b)
        t1a_b = max(0, t0_b - h_only_save_b)
        t1b_b = int(12.25 * bthk + 11.0 * bthv)
        t2_b = int(1.25 * bthk + 2.0 * bthv)
        t3_b = int(0.625 * bthk + 0.625 * bthv)
    mlp_fc1_save_b = 4 * b * s_len * int(n_embd) * 2
    # Under TE FP8 compressed MLP, g_up (2*bthv) is already fused/skipped in core via
    # _can_fuse_lowrank_out_gate_in_core; calibrated against RTX 5090 32Lx2 @ 4Kxmb2 (20 h_only layers),
    # true additional low-rank gate saving is 2*bthk + 2*bthv (vs 4*bthk + 4*bthv on legacy non-compressed path).
    lr_gate_save_b = (
        ((2 * bthk + 2 * bthv) if bool(fp8_mlp_compress_act) else (4 * bthk + 4 * bthv))
        if int(gdn2_bw_rank) > 0
        else 0
    )
    save_o_extra_b = 2 * bthv + 4 * b * s_len * max(1, int(n_head))
    lr_gates_active = False

    # Initialize per-layer states with explicit overrides applied first
    trunk_tiers: list[str] = [
        ("core" if int_mode_req == "auto" else int_mode_req) if vram is None else (
            "none" if int_mode_req == "auto" else int_mode_req
        )
        for _ in range(n_lin)
    ]
    mtp_tier = ("none" if int_mode_req == "auto" else int_mode_req) if n_mtp else "none"
    mtp_outer_ckpt = (mtp_req in ("1", "true")) if mtp_req != "auto" else False
    mla_recomp = (mla_pref_req in ("1", "true")) if mla_pref_req != "auto" else False
    mlp_flags: list[bool] = [False] * n_mlp
    fp8_mlp_flags: list[bool] = (
        [True] * int(n_layer)
        if (bool(fp8_mlp_compress_act) and fp8_mlp_req == "1")
        else [False] * int(n_layer)
    )
    act_offload_mlp_flags: list[bool] = [False] * int(n_layer)
    # Private compressed FP8 MLP activations offloaded over PCIe Gen5:
    # fc1_out_fp8 (4*B*T*C) + x_sum (2*B*T*C) + ln_out_row (1*B*T*C) = 7.0*B*T*C real bytes.
    # Credit a conservative 6.75*B*T*C and reserve (horizon + 2) transit slabs on GPU
    # to absorb async D2H/H2D in-flight overlap with zero OOM risk.
    act_offload_real_per_mlp_b = int(7.0 * b * s_len * int(n_embd)) if bool(fp8_mlp_compress_act) else 0
    act_offload_credit_per_mlp_b = int(6.75 * b * s_len * int(n_embd)) if bool(fp8_mlp_compress_act) else 0
    act_offload_transit_slabs = ao_horizon + 2
    act_offload_transit_b = act_offload_transit_slabs * act_offload_credit_per_mlp_b

    if explicit_mlp is not None:
        for idx in explicit_mlp:
            mlp_flags[idx] = True

    outer_tier_label = (
        "outer_full"
        if str(gdn2_exclude_o_proj or "auto").strip().lower() in ("0", "false", "no")
        else "outer_no_o"
    )
    if explicit_outer is not None:
        for ord_i in explicit_outer:
            trunk_tiers[ord_i] = outer_tier_label

    if (
        str(kda_mixer).lower() == "gdn2"
        and not bool(sm120_fp4_enabled)
        and vram is not None
        and int(vram) > 0
    ):
        budget = int(bf * int(vram))
        g_map: dict[str, int] = {}

        def _refresh_g_map() -> None:
            g_map.update(
                {
                    "none": t0_b,
                    "h_only": t1a_b,
                    "core": t1b_b,
                    "outer_no_o": t2_b,
                    "outer_no_o_save_o": t2_b + save_o_extra_b,
                    "outer_full": t3_b,
                }
            )

        _refresh_g_map()
        if lr_req in ("1", "true", "yes") and lr_gate_save_b > 0:
            lr_gates_active = True
            t1b_b = max(t2_b, t1b_b - lr_gate_save_b)
            t1a_b = max(t2_b, t1a_b - lr_gate_save_b)
            t0_b = max(t2_b, t0_b - lr_gate_save_b)
            _refresh_g_map()

        if int(vram) < (20 << 30):
            # Conservative safety floor on <20 GiB GPUs (e.g. T4 15-16 GiB): preserve
            # full outer checkpointing unless explicit per-layer overrides were supplied.
            if explicit_outer is None:
                trunk_tiers = ["outer_full"] * n_lin
            if mtp_req == "auto" and n_mtp:
                mtp_outer_ckpt = True

        def _est_bytes() -> int:
            tot = static_b + non_gdn2_b + extra_loop_mem_b + umolt_extra_b + ws_b
            if not mla_recomp:
                tot += mla_prefix_b
            for lp, t in zip(lin_passes, trunk_tiers):
                tot += lp * g_map[t]
            if n_mtp:
                # Under compressed FP8 MLP, charge real MTP forward-peak activations so
                # chunk-forward peak never crosses the caching-allocator thrash cliff.
                if is_calibrated_gdn2 and loops > 1 and not bool(fp8_mlp_compress_act):
                    tot += t3_b
                else:
                    tot += t3_b if mtp_outer_ckpt else g_map[mtp_tier]
            for idx, fl in enumerate(mlp_flags):
                if fl:
                    tot -= (block_passes[idx] if idx < int(n_layer) else 1) * mlp_fc1_save_b
            for idx, fl in enumerate(fp8_mlp_flags):
                if fl:
                    tot -= block_passes[idx] * fp8_mlp_outer_save_b
            if act_offload_credit_per_mlp_b > 0 and any(act_offload_mlp_flags):
                saved_ao = sum(
                    block_passes[idx] * act_offload_credit_per_mlp_b
                    for idx, fl in enumerate(act_offload_mlp_flags)
                    if fl
                )
                tot -= max(0, saved_ao - act_offload_transit_b)
            return tot

        # Step 1: large MLA prefix (>=16K) first (6.4 ms/GiB)
        if _est_bytes() > budget and mla_pref_req == "auto" and prefix_len >= 16384 and mla_prefix_b > 0:
            mla_recomp = True

        # Step 2: GDN-2 none -> h_only (9.9 ms/GiB)
        if int_mode_req == "auto":
            for i in range(n_lin):
                if _est_bytes() <= budget:
                    break
                if trunk_tiers[i] == "none":
                    trunk_tiers[i] = "h_only"
            if _est_bytes() > budget and n_mtp and not mtp_outer_ckpt and mtp_tier == "none":
                mtp_tier = "h_only"

            # Step 3: GDN-2 h_only -> core (skipped when skip_core_active because Wave 17+ core is Pareto-dominated)
            if not skip_core_active:
                for i in range(n_lin):
                    if _est_bytes() <= budget:
                        break
                    if trunk_tiers[i] == "h_only":
                        trunk_tiers[i] = "core"
                if _est_bytes() > budget and n_mtp and not mtp_outer_ckpt and mtp_tier == "h_only":
                    mtp_tier = "core"

        # Step 4: smaller MLA prefix (<16K, 13.1 ms/GiB)
        if _est_bytes() > budget and mla_pref_req == "auto" and mla_prefix_b > 0:
            mla_recomp = True

        # Step 4b: GDN-2 low-rank gate/bw activation recompute (~1.4 ms/GiB, -480 MiB/phys on Option C)
        if lr_req == "auto" and not lr_gates_active and lr_gate_save_b > 0 and _est_bytes() > budget:
            lr_gates_active = True
            t1b_b = max(t2_b, t1b_b - lr_gate_save_b)
            t1a_b = max(t2_b, t1a_b - lr_gate_save_b)
            t0_b = max(t2_b, t0_b - lr_gate_save_b)
            _refresh_g_map()

        # Step 4c: Fine-grained async PCIe Gen5 activation offloading for compressed FP8 MLPs
        # (~0 ms/GiB wall overhead when hidden behind compute, strictly dominates GDN-2 outer_no_o
        # 23.5 ms/GiB, outer_full 25-30 ms/GiB, and FP8 MLP outer checkpoint 52.7 ms/GiB).
        # Leaves final `ao_horizon` trunk blocks resident on GPU for zero-bubble backward prefetch.
        if (
            ao_cfg.mode != "0"
            and bool(fp8_mlp_compress_act)
            and fp8_mlp_req != "1"
            and act_offload_real_per_mlp_b > 0
            and int(vram) >= (20 << 30)
        ):
            max_k_layers = max(0, int(n_layer) - ao_horizon)
            eff_loop_mult = max(1, loops)
            max_k_budget = ao_max_host_b // max(1, eff_loop_mult * act_offload_real_per_mlp_b)
            max_k = min(max_k_layers, max_k_budget)
            if ao_cfg.mode == "1":
                for idx in range(max_k):
                    act_offload_mlp_flags[idx] = True
            elif (
                ao_cfg.mode == "auto"
                and (b * s_len) >= 16384
                and _est_bytes() > budget
                and max_k > act_offload_transit_slabs
            ):
                # Offload prefix blocks 0..k-1 until VRAM meets budget or max_k is reached;
                # revert if total selected blocks cannot exceed the GPU transit reserve.
                for idx in range(max_k):
                    act_offload_mlp_flags[idx] = True
                    if (idx + 1) > act_offload_transit_slabs and _est_bytes() <= budget:
                        break
                eff_ao_passes = sum(
                    block_passes[i] for i, fl in enumerate(act_offload_mlp_flags) if fl
                )
                if eff_ao_passes * act_offload_credit_per_mlp_b <= act_offload_transit_b:
                    act_offload_mlp_flags = [False] * int(n_layer)

        # Step 5: GDN-2 trunk -> outer_no_o (~23.5 ms/GiB measured on L4 8L/32L), spread evenly!
        if explicit_outer is None and _est_bytes() > budget and n_lin > 0:
            need_outer = 0
            cur_est = _est_bytes()
            base_tier_b = max(g_map[t] for t in trunk_tiers) if trunk_tiers else t1b_b
            save_per_outer = max(1, loops * (base_tier_b - g_map[outer_tier_label]))
            for _ in range(n_lin):
                if cur_est <= budget:
                    break
                need_outer += 1
                cur_est -= save_per_outer
            for ord_i in _evenly_spaced_indices(need_outer, n_lin):
                trunk_tiers[ord_i] = outer_tier_label
            # Guard in case mixed tiers left residual overshoot after evenly spaced selection
            while _est_bytes() > budget:
                upgraded_one = False
                for ord_i in range(n_lin):
                    if trunk_tiers[ord_i] != outer_tier_label:
                        trunk_tiers[ord_i] = outer_tier_label
                        upgraded_one = True
                        break
                if not upgraded_one:
                    break

        # Step 6: MTP outer block ckpt (~25.3 ms/GiB)
        if _est_bytes() > budget and n_mtp and mtp_req == "auto":
            mtp_outer_ckpt = True

        # Step 6b: When layer-quantized outer checkpointing left residual headroom under budget,
        # promote highest-ROI tiers first. Under skip_core_active, outer_no_o -> outer_no_o_save_o
        # (55.5 ms/GiB) strictly beats h_only -> none (26.5 ms/GiB).
        if (
            int_mode_req == "auto"
            and any(t in ("outer_no_o", "outer_full") for t in trunk_tiers)
            and _est_bytes() < budget
        ):
            if n_mtp and mtp_req == "auto" and not mtp_outer_ckpt:
                for nxt_m in ("h_only", "none"):
                    if (mtp_tier == "core" and nxt_m == "h_only") or (
                        mtp_tier == "h_only" and nxt_m == "none"
                    ):
                        prev_m = mtp_tier
                        mtp_tier = nxt_m
                        if _est_bytes() > budget:
                            mtp_tier = prev_m
                            break
            if skip_core_active:
                if (
                    outer_tier_label == "outer_no_o"
                    and save_o_req not in ("0", "false", "no")
                    and save_o_extra_b > 0
                ):
                    outer_no_o_idxs = [i for i, t in enumerate(trunk_tiers) if t == "outer_no_o"]
                    if outer_no_o_idxs:
                        if save_o_req in ("1", "true", "yes"):
                            for idx_so in outer_no_o_idxs:
                                trunk_tiers[idx_so] = "outer_no_o_save_o"
                        else:
                            for pick_j in _evenly_spaced_indices(len(outer_no_o_idxs), len(outer_no_o_idxs)):
                                idx_so = outer_no_o_idxs[pick_j]
                                trunk_tiers[idx_so] = "outer_no_o_save_o"
                                if _est_bytes() > budget:
                                    trunk_tiers[idx_so] = "outer_no_o"
                                    break
                for i in range(n_lin):
                    if trunk_tiers[i] == "h_only":
                        trunk_tiers[i] = "none"
                        if _est_bytes() > budget:
                            trunk_tiers[i] = "h_only"
                            break
            else:
                for i in range(n_lin):
                    if trunk_tiers[i] == "core":
                        trunk_tiers[i] = "h_only"
                        if _est_bytes() > budget:
                            trunk_tiers[i] = "core"
                            break
                for i in range(n_lin):
                    if trunk_tiers[i] == "h_only":
                        trunk_tiers[i] = "none"
                        if _est_bytes() > budget:
                            trunk_tiers[i] = "h_only"
                            break
                if (
                    outer_tier_label == "outer_no_o"
                    and save_o_req not in ("0", "false", "no")
                    and save_o_extra_b > 0
                ):
                    outer_no_o_idxs = [i for i, t in enumerate(trunk_tiers) if t == "outer_no_o"]
                    if outer_no_o_idxs:
                        if save_o_req in ("1", "true", "yes"):
                            for idx_so in outer_no_o_idxs:
                                trunk_tiers[idx_so] = "outer_no_o_save_o"
                        else:
                            for pick_j in _evenly_spaced_indices(len(outer_no_o_idxs), len(outer_no_o_idxs)):
                                idx_so = outer_no_o_idxs[pick_j]
                                trunk_tiers[idx_so] = "outer_no_o_save_o"
                                if _est_bytes() > budget:
                                    trunk_tiers[idx_so] = "outer_no_o"
                                    break

        # Step 7: MLP fc1_only (~29.4 ms/GiB measured on L4 BF16 — bypassed when TE LayerNormMLP fuses norm+MLP)
        if explicit_mlp is None and mlp_req == "auto" and bool(mlp_fc1_supported) and _est_bytes() > budget:
            cand_order = sorted(range(int(n_layer)), key=lambda i: (-block_passes[i], i))
            for blk_i in cand_order:
                if _est_bytes() <= budget:
                    break
                mlp_flags[blk_i] = True
            if _est_bytes() > budget and n_mtp:
                mlp_flags[int(n_layer)] = True

        # Step 8: outer_no_o -> outer_full if still over budget (global exclude_o_proj toggle;
        # recomputing FP8 o_proj costs ~7-25 ms/GiB, strictly cheaper than MLP outer checkpointing ~52.7 ms/GiB).
        if explicit_outer is None and str(gdn2_exclude_o_proj or "auto").strip().lower() == "auto":
            if _est_bytes() > budget and any(t in ("outer_no_o", "outer_no_o_save_o") for t in trunk_tiers):
                trunk_tiers = [
                    "outer_full" if t in ("outer_no_o", "outer_no_o_save_o") else t
                    for t in trunk_tiers
                ]

        # Step 9: per-layer TE compressed FP8 MLP outer checkpointing (~52.7 ms/GiB), only if still over budget.
        # In Sandwich mode, prioritize high-pass Core blocks first (2x VRAM saved per block).
        # Never double-select layers already handled by async PCIe activation offloading.
        if (
            fp8_mlp_req == "auto"
            and bool(fp8_mlp_compress_act)
            and fp8_mlp_outer_save_b > 0
            and _est_bytes() > budget
        ):
            high_pass_blocks = [
                i for i in range(int(n_layer)) if block_passes[i] > 1 and not act_offload_mlp_flags[i]
            ]
            low_pass_blocks = [
                i for i in range(int(n_layer)) if block_passes[i] <= 1 and not act_offload_mlp_flags[i]
            ]
            for pool in (high_pass_blocks, low_pass_blocks):
                if not pool or _est_bytes() <= budget:
                    continue
                p_mult = block_passes[pool[0]]
                cur_est = _est_bytes()
                save_each = max(1, p_mult * fp8_mlp_outer_save_b)
                need_k = 0
                for _ in range(len(pool)):
                    if cur_est <= budget:
                        break
                    need_k += 1
                    cur_est -= save_each
                for pick_j in _evenly_spaced_indices(need_k, len(pool)):
                    fp8_mlp_flags[pool[pick_j]] = True
                for blk_i in pool:
                    if _est_bytes() <= budget:
                        break
                    fp8_mlp_flags[blk_i] = True

        est_peak_gib = round(_est_bytes() / (1 << 30), 2)
        budget_gib = round(budget / (1 << 30), 2)
    else:
        est_peak_gib = None
        budget_gib = None

    outer_ordinals = tuple(
        i for i, t in enumerate(trunk_tiers) if t in ("outer_no_o", "outer_no_o_save_o", "outer_full")
    )
    outer_save_o_ordinals = tuple(
        i for i, t in enumerate(trunk_tiers) if t == "outer_no_o_save_o"
    )
    internal_modes = tuple(
        ("core" if t in ("outer_no_o", "outer_no_o_save_o", "outer_full") else t) for t in trunk_tiers
    )
    mlp_fc1_blocks = tuple(i for i, fl in enumerate(mlp_flags) if fl)
    fp8_mlp_outer_blocks = tuple(i for i, fl in enumerate(fp8_mlp_flags) if fl)
    act_offload_mlp_blocks = tuple(i for i, fl in enumerate(act_offload_mlp_flags) if fl)
    act_offload_mlp_gib = round(
        (
            sum(block_passes[i] for i in act_offload_mlp_blocks)
            * act_offload_real_per_mlp_b
        )
        / float(1 << 30),
        2,
    )
    any_outer_full = any(t == "outer_full" for t in trunk_tiers)
    exclude_o_resolved = (
        False
        if str(gdn2_exclude_o_proj or "auto").strip().lower() in ("0", "false", "no")
        else (not any_outer_full)
    )

    tier_counts: dict[str, int] = {}
    for t in trunk_tiers:
        tier_counts[t] = tier_counts.get(t, 0) + 1

    return {
        "gdn2_outer_ckpt_ordinals": outer_ordinals,
        "gdn2_outer_save_o_ordinals": outer_save_o_ordinals,
        "gdn2_recompute_lowrank_gates_active": bool(lr_gates_active),
        "gdn2_internal_recompute_modes": internal_modes,
        "mtp_gdn2_internal_recompute_mode": mtp_tier,
        "mtp_checkpoint_block": bool(mtp_outer_ckpt),
        "mlp_recompute_fc1_blocks": mlp_fc1_blocks,
        "fp8_mlp_outer_ckpt_blocks": fp8_mlp_outer_blocks,
        "act_offload_mlp_blocks": act_offload_mlp_blocks,
        "mla_recompute_prefix": "1" if mla_recomp else "0",
        "gdn2_exclude_o_proj": "1" if exclude_o_resolved else "0",
        "summary": {
            "budget_frac": bf,
            "budget_gib": budget_gib,
            "est_peak_gib": est_peak_gib,
            "loop_steps": loops,
            "loop_core_start": c_start,
            "loop_core_end": c_end,
            "effective_layers": eff_trunk_layers,
            "trunk_gdn2_tiers": tier_counts,
            "outer_ckpt_count": len(outer_ordinals),
            "outer_save_o_count": len(outer_save_o_ordinals),
            "gdn2_recompute_lowrank_gates": bool(lr_gates_active),
            "mtp_tier": ("outer_ckpt" if mtp_outer_ckpt else mtp_tier) if n_mtp else "disabled",
            "mlp_fc1_recompute_count": len(mlp_fc1_blocks),
            "mlp_fc1_supported": bool(mlp_fc1_supported),
            "fp8_mlp_outer_ckpt_count": len(fp8_mlp_outer_blocks),
            "act_offload_mlp_count": len(act_offload_mlp_blocks),
            "act_offload_mlp_gib": act_offload_mlp_gib,
            "act_offload_prefetch_horizon": ao_horizon,
            "mla_recompute_prefix": bool(mla_recomp),
            "exclude_o_proj": bool(exclude_o_resolved),
            "gdn2_head_dim": int(head_dim),
            "gdn2_head_v_dim": int(head_v_dim),
            "gdn2_bw_rank": int(gdn2_bw_rank),
            "fp8_mlp_compress_act": bool(fp8_mlp_compress_act),
            "mla_fp8_slim_act": bool(mla_fp8_slim_act),
            "extra_ce_scratch_mib": round(max(0, int(extra_ce_scratch_b)) / float(1 << 20), 1),
            "skip_core_tier": bool(skip_core_active),
            "sm120_fp8_mlp_epilogue": bool(sm120_fp8_mlp_epilogue),
            "muon_offload_cpu": bool(muon_offload_cpu),
        },
    }


def resolve_muon_offload_cpu(
    raw: str | bool | None,
    *,
    grad_accum_steps: int | None = None,
    **planner_kwargs: object,
) -> tuple[bool, dict[str, object]]:
    """Resolve ``MUON_OFFLOAD_CPU`` (``auto`` | ``0`` | ``1``) jointly with the Pareto recompute plan.

    Empirically verified on RTX 5090 (sm_120a, 32L 1.5B, ``turbo_aol``):
    - ``R17PinnedHostMuon`` (CPU offload): ``optimizer_step = 119.93 ms`` (111 ms PCIe H2D+D2H
      runs concurrently on dedicated DMA copy engines behind Muon compute).
    - GPU-resident Muon: ``optimizer_step = 120.09 ms`` (0 ms wall saving), while losing
      2.81 GiB of activation headroom adds +33.3 ms/step of GDN-2 recomputation.

    Therefore ``auto`` keeps Muon GPU-resident (``False``) ONLY when it fits within
    ``budget_gib`` WITHOUT adding any activation checkpointing / recomputation over CPU
    offload (e.g. 80-96 GiB GPUs, smaller models, or ample-VRAM small-batch configs), and
    keeps R17 pinned CPU offload (``True``) whenever the 2.81 GiB VRAM buys back GDN-2/MLP
    recomputation.
    """
    _ = grad_accum_steps
    kw = dict(planner_kwargs)
    kw.pop("muon_offload_cpu", None)

    if isinstance(raw, bool):
        mode = "1" if raw else "0"
    else:
        mode = str("auto" if raw is None else raw).strip().lower()
        if mode == "":
            mode = "auto"

    if mode in ("1", "true", "yes"):
        return True, plan_fine_grained_recompute_schedule(muon_offload_cpu=True, **kw)
    if mode in ("0", "false", "no"):
        return False, plan_fine_grained_recompute_schedule(muon_offload_cpu=False, **kw)
    if mode != "auto":
        raise RuntimeError(f"MUON_OFFLOAD_CPU must be auto|0|1, got {raw!r}")

    plan_cpu = plan_fine_grained_recompute_schedule(muon_offload_cpu=True, **kw)
    vram_b = kw.get("total_vram_bytes")
    if vram_b is None:
        try:
            import torch

            if torch.cuda.is_available():
                vram_b = int(torch.cuda.get_device_properties(0).total_memory)
        except Exception:
            vram_b = None
    if vram_b is None or int(vram_b) < (24 << 30):
        return True, plan_cpu

    plan_gpu = plan_fine_grained_recompute_schedule(muon_offload_cpu=False, **kw)
    s_cpu = plan_cpu["summary"]
    s_gpu = plan_gpu["summary"]
    if not isinstance(s_cpu, dict) or not isinstance(s_gpu, dict):
        return True, plan_cpu
    budget_gib = s_gpu.get("budget_gib")
    est_gpu = s_gpu.get("est_peak_gib")
    if budget_gib is None or est_gpu is None or float(est_gpu) > float(budget_gib):
        return True, plan_cpu
    if int(s_gpu.get("fp8_mlp_outer_ckpt_count", 0)) > int(s_cpu.get("fp8_mlp_outer_ckpt_count", 0)):
        return True, plan_cpu
    if int(s_gpu.get("act_offload_mlp_count", 0)) > int(s_cpu.get("act_offload_mlp_count", 0)):
        return True, plan_cpu
    if plan_gpu.get("gdn2_exclude_o_proj") == "0" and plan_cpu.get("gdn2_exclude_o_proj") != "0":
        return True, plan_cpu
    if bool(s_gpu.get("mtp_checkpoint_block")) and not bool(s_cpu.get("mtp_checkpoint_block")):
        return True, plan_cpu
    if int(s_gpu.get("outer_ckpt_count", 0)) > int(s_cpu.get("outer_ckpt_count", 0)):
        return True, plan_cpu
    if int(s_gpu.get("outer_save_o_count", 0)) < int(s_cpu.get("outer_save_o_count", 0)):
        return True, plan_cpu
    t_cpu = s_cpu.get("trunk_gdn2_tiers") or {}
    t_gpu = s_gpu.get("trunk_gdn2_tiers") or {}
    if isinstance(t_cpu, dict) and isinstance(t_gpu, dict):
        if int(t_gpu.get("none", 0)) < int(t_cpu.get("none", 0)):
            return True, plan_cpu
    return False, plan_gpu


