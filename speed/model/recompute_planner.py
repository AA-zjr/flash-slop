"""Fine-grained Pareto VRAM recomputation planner for GDN-2, MLA, and MLP layers."""

from __future__ import annotations

from dataclasses import dataclass
import os

_DEFAULT_BUDGET_FRAC: float = 0.78
_MAX_AUTO_BUDGET_FRAC: float = 0.94
_AUTO_VRAM_RESERVE_GIB: float = 3.45
_MIN_UNCKPT_VRAM_BYTES: int = 20 << 30
_MIN_GPU_MUON_VRAM_BYTES: int = 24 << 30

_REF_EMBD: float = 1280.0
_REF_HEADS: float = 20.0
_REF_SEQ_LEN: float = 8192.0


@dataclass(frozen=True)
class _FootprintModel:
    static_gib_offload: float
    static_gib_resident: float
    static_emb_gib: float
    mla_slim_mib: float
    mla_full_mib: float
    misc_emb_mib: float
    driver_fixed_gib: float
    scratch_scale_gib: float


_COMPRESSED_FP8_MODEL = _FootprintModel(
    static_gib_offload=0.088,
    static_gib_resident=0.176,
    static_emb_gib=0.36,
    mla_slim_mib=118.0,
    mla_full_mib=215.0,
    misc_emb_mib=120.0,
    driver_fixed_gib=1.20,
    scratch_scale_gib=2.05,
)

_STANDARD_MODEL = _FootprintModel(
    static_gib_offload=0.115,
    static_gib_resident=0.203,
    static_emb_gib=0.50,
    mla_slim_mib=150.0,
    mla_full_mib=215.0,
    misc_emb_mib=160.0,
    driver_fixed_gib=0.0,
    scratch_scale_gib=1.65,
)

_FP8_MLP_ACT_BYTES_PER_ELEM: float = 7.125
_FP8_MLP_OUTER_SAVE_BYTES_PER_ELEM: float = 5.125
_ACT_OFFLOAD_REAL_BYTES_PER_ELEM: float = 7.0
_ACT_OFFLOAD_CREDIT_BYTES_PER_ELEM: float = 6.75
_STD_MLP_MIB_AT_REF: float = 140.0


def _detect_total_vram_bytes(total_vram_bytes: int | None) -> int | None:
    if total_vram_bytes is not None:
        return int(total_vram_bytes)
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.get_device_properties(0).total_memory)
    except (ImportError, RuntimeError):
        return None
    return None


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
    """Resolve default GDN-2 block-checkpoint stride (1 or 2) from available VRAM."""
    if str(kda_mixer).lower() != "gdn2" or bool(sm120_fp4_enabled):
        return 1
    vram = _detect_total_vram_bytes(total_vram_bytes)
    if vram is None or vram < _MIN_UNCKPT_VRAM_BYTES:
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
    return 2 if extra_bytes <= int(0.25 * vram) else 1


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
    """Resolve VRAM-aware GDN-2 checkpoint policy ``(kda_ckpt, stride, mtp_ckpt)``."""
    if str(kda_mixer).lower() != "gdn2" or bool(sm120_fp4_enabled):
        return True, 1, True
    vram = _detect_total_vram_bytes(total_vram_bytes)
    if vram is None or vram < _MIN_UNCKPT_VRAM_BYTES:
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
    """Resolve ``RECOMPUTE_VRAM_BUDGET_FRAC`` (``auto`` or float in ``[0.40, 0.95]``)."""
    s = "auto" if raw is None else str(raw).strip().lower()
    if s in ("", "auto"):
        if total_vram_bytes is None or int(total_vram_bytes) <= 0:
            return _DEFAULT_BUDGET_FRAC
        vram_gib = float(int(total_vram_bytes)) / float(1 << 30)
        frac = (vram_gib - _AUTO_VRAM_RESERVE_GIB) / max(1e-6, vram_gib)
        return round(max(_DEFAULT_BUDGET_FRAC, min(_MAX_AUTO_BUDGET_FRAC, frac)), 4)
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
    """Plan fine-grained recomputation and activation offloading ordered by ms/GiB cost."""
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

    vram = _detect_total_vram_bytes(total_vram_bytes)

    b = max(1, int(batch_size))
    s_len = max(1, int(seq_len))
    head_v_dim = max(1, int(round(int(head_dim) * float(expand_v))))
    bthk = b * s_len * max(1, int(n_head)) * max(1, int(head_dim))
    bthv = b * s_len * max(1, int(n_head)) * head_v_dim
    scale = (b * s_len) / _REF_SEQ_LEN
    nt = max(1, (s_len + 63) // 64)

    eff_mlp = eff_trunk_layers + n_mtp
    eff_mla = eff_mla_layers
    emb_width_scale = float(n_embd) / _REF_EMBD
    layer_width_scale = emb_width_scale * emb_width_scale
    mla_head_scale = 0.35 + 0.65 * (float(max(1, int(n_head))) / _REF_HEADS)
    ws_width_scale = 0.55 + 0.45 * emb_width_scale
    fp = _COMPRESSED_FP8_MODEL if bool(fp8_mlp_compress_act) else _STANDARD_MODEL
    static_per_layer_gib = (
        fp.static_gib_offload if bool(muon_offload_cpu) else fp.static_gib_resident
    ) * layer_width_scale
    static_b = int((static_per_layer_gib * int(n_layer) + fp.static_emb_gib * emb_width_scale) * (1 << 30))
    mla_per_eff_mib = (fp.mla_slim_mib if bool(mla_fp8_slim_act) else fp.mla_full_mib) * mla_head_scale
    if bool(fp8_mlp_compress_act):
        mlp_per_eff_mib = _FP8_MLP_ACT_BYTES_PER_ELEM * int(n_embd) * _REF_SEQ_LEN / float(1 << 20)
        fp8_mlp_outer_save_b = int(_FP8_MLP_OUTER_SAVE_BYTES_PER_ELEM * b * s_len * int(n_embd))
        ws_b = int(
            (fp.driver_fixed_gib + fp.scratch_scale_gib * scale * (0.45 + 0.55 * layer_width_scale))
            * (1 << 30)
        ) + max(0, int(extra_ce_scratch_b))
    else:
        mlp_per_eff_mib = _STD_MLP_MIB_AT_REF * emb_width_scale
        fp8_mlp_outer_save_b = 0
        ws_b = int(fp.scratch_scale_gib * scale * ws_width_scale * (1 << 30)) + max(0, int(extra_ce_scratch_b))
    non_gdn2_b = int(
        (eff_mlp * mlp_per_eff_mib + eff_mla * mla_per_eff_mib + fp.misc_emb_mib * emb_width_scale)
        * scale
        * (1 << 20)
    )
    if bool(sm120_fp8_mlp_epilogue):
        epilogue_ws_save_b = int(4 * b * s_len * int(n_embd) * 2)
        ws_b = max(0, ws_b - min(ws_b, epilogue_ws_save_b))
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
        t0_b = int(19.5 * bthk + 14.0 * bthv + h_b)
        t1a_b = max(0, t0_b - h_only_save_b)
        t1b_b = int(12.25 * bthk + 11.0 * bthv)
        t2_b = int(1.25 * bthk + 2.0 * bthv)
        t3_b = int(0.625 * bthk + 0.625 * bthv)
    mlp_fc1_save_b = 4 * b * s_len * int(n_embd) * 2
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
    act_offload_real_per_mlp_b = (
        int(_ACT_OFFLOAD_REAL_BYTES_PER_ELEM * b * s_len * int(n_embd))
        if bool(fp8_mlp_compress_act)
        else 0
    )
    act_offload_credit_per_mlp_b = (
        int(_ACT_OFFLOAD_CREDIT_BYTES_PER_ELEM * b * s_len * int(n_embd))
        if bool(fp8_mlp_compress_act)
        else 0
    )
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

            # Step 3: GDN-2 h_only -> core (skipped when core tier is Pareto-dominated)
            if not skip_core_active:
                for i in range(n_lin):
                    if _est_bytes() <= budget:
                        break
                    if trunk_tiers[i] == "h_only":
                        trunk_tiers[i] = "core"
                if _est_bytes() > budget and n_mtp and not mtp_outer_ckpt and mtp_tier == "h_only":
                    mtp_tier = "core"

        # Step 4: smaller MLA prefix (<16K)
        if _est_bytes() > budget and mla_pref_req == "auto" and mla_prefix_b > 0:
            mla_recomp = True

        # Step 4b: GDN-2 low-rank gate/bw activation recompute
        if lr_req == "auto" and not lr_gates_active and lr_gate_save_b > 0 and _est_bytes() > budget:
            lr_gates_active = True
            t1b_b = max(t2_b, t1b_b - lr_gate_save_b)
            t1a_b = max(t2_b, t1a_b - lr_gate_save_b)
            t0_b = max(t2_b, t0_b - lr_gate_save_b)
            _refresh_g_map()

        # Step 4c: async PCIe activation offloading for compressed FP8 MLPs
        if (
            ao_cfg.mode != "0"
            and bool(fp8_mlp_compress_act)
            and fp8_mlp_req != "1"
            and act_offload_real_per_mlp_b > 0
            and int(vram) >= _MIN_UNCKPT_VRAM_BYTES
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

        # Step 5: GDN-2 trunk -> outer_no_o (spread evenly across depth)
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

        # Step 6: MTP outer block checkpoint
        if _est_bytes() > budget and n_mtp and mtp_req == "auto":
            mtp_outer_ckpt = True

        # Step 6b: spend residual headroom under budget on highest-ROI promotions.
        def _promote_save_o() -> None:
            if (
                outer_tier_label != "outer_no_o"
                or save_o_req in ("0", "false", "no")
                or save_o_extra_b <= 0
            ):
                return
            outer_no_o_idxs = [i for i, t in enumerate(trunk_tiers) if t == "outer_no_o"]
            if not outer_no_o_idxs:
                return
            if save_o_req in ("1", "true", "yes"):
                for idx_so in outer_no_o_idxs:
                    trunk_tiers[idx_so] = "outer_no_o_save_o"
                return
            for pick_j in _evenly_spaced_indices(len(outer_no_o_idxs), len(outer_no_o_idxs)):
                idx_so = outer_no_o_idxs[pick_j]
                trunk_tiers[idx_so] = "outer_no_o_save_o"
                if _est_bytes() > budget:
                    trunk_tiers[idx_so] = "outer_no_o"
                    break

        def _promote_tier(src_tier: str, dst_tier: str) -> None:
            for i in range(n_lin):
                if trunk_tiers[i] == src_tier:
                    trunk_tiers[i] = dst_tier
                    if _est_bytes() > budget:
                        trunk_tiers[i] = src_tier
                        break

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
                _promote_save_o()
                _promote_tier("h_only", "none")
            else:
                _promote_tier("core", "h_only")
                _promote_tier("h_only", "none")
                _promote_save_o()

        # Step 7: MLP fc1_only recompute (skipped when TE LayerNormMLP fuses norm+MLP)
        if explicit_mlp is None and mlp_req == "auto" and bool(mlp_fc1_supported) and _est_bytes() > budget:
            cand_order = sorted(range(int(n_layer)), key=lambda i: (-block_passes[i], i))
            for blk_i in cand_order:
                if _est_bytes() <= budget:
                    break
                mlp_flags[blk_i] = True
            if _est_bytes() > budget and n_mtp:
                mlp_flags[int(n_layer)] = True

        # Step 8: outer_no_o -> outer_full if still over budget
        if explicit_outer is None and str(gdn2_exclude_o_proj or "auto").strip().lower() == "auto":
            if _est_bytes() > budget and any(t in ("outer_no_o", "outer_no_o_save_o") for t in trunk_tiers):
                trunk_tiers = [
                    "outer_full" if t in ("outer_no_o", "outer_no_o_save_o") else t
                    for t in trunk_tiers
                ]

        # Step 9: per-layer compressed FP8 MLP outer checkpointing (excluding offloaded blocks)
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
    """Resolve ``MUON_OFFLOAD_CPU`` (``auto`` | ``0`` | ``1``) jointly with the recompute plan.

    In ``auto`` mode, keeps Muon GPU-resident (``False``) only when it fits within
    ``budget_gib`` without adding any activation checkpointing or offloading over CPU offload.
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
    vram_b = _detect_total_vram_bytes(kw.get("total_vram_bytes"))  # type: ignore[arg-type]
    if vram_b is None or vram_b < _MIN_GPU_MUON_VRAM_BYTES:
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


