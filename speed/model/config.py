"""Pure-native GPT model configuration."""

from __future__ import annotations

import os

from speed.landmark.training import LandmarkTrainingGeometry
from speed.logical_context import LogicalContextGeometry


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
    if loops not in (1, 2):
        raise RuntimeError(f"loop_steps must be 1 or 2, got {loop_steps!r}")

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

    interval = max(1, int(kda_to_mla_ratio) + 1)
    n_mla = sum(1 for i in range(int(n_layer)) if ((i + 1) % interval) == 0)
    n_lin = max(0, int(n_layer) - n_mla)
    n_mtp = 1 if bool(mtp_enabled) else 0
    n_mlp = int(n_layer) + n_mtp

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

    # Calibrated to empirical L4 measurements across 8L (10.63 / 18.62 GiB) and 32L 1.07B (20.28 GiB).
    # Weights/grads/optimizer states scale with physical n_layer (Loop-2 shares all parameters),
    # while trunk activations scale with effective depth (n_layer * loops; MTP always runs once).
    # Offloading Muon momentum buffers to pinned CPU RAM (R17) saves ~0.060 GiB/layer (~1.92 GiB on 32L).
    eff_mlp = int(n_layer) * loops + n_mtp
    eff_mla = n_mla * loops
    static_per_layer_gib = 0.115 if bool(muon_offload_cpu) else 0.175
    static_b = int((static_per_layer_gib * int(n_layer) + 0.50) * (1 << 30))
    # Compressed FP8 MLP frees 190 MiB/call at 16K (-95 MiB at 8K scale=1); credit conservatively 90 MiB at scale=1.
    mlp_per_eff_mib = 50.0 if bool(fp8_mlp_compress_act) else 140.0
    # Wave 24 slim MLA FP8 saved-acts (headwise gate + slim saved tensors) use ~236.75 MiB/eff_layer at 16K;
    # credit conservatively 150.0 MiB at 8K scale=1 (300 MiB/eff_layer at 16K, keeping ~1.0 GiB safety cushion).
    mla_per_eff_mib = 150.0 if bool(mla_fp8_slim_act) else 215.0
    non_gdn2_b = int((eff_mlp * mlp_per_eff_mib + eff_mla * mla_per_eff_mib + 160) * scale * (1 << 20))
    extra_loop_mem_b = (
        (loops - 1) * n_lin * (4 * b * int(n_head) * int(head_dim) * head_v_dim)
        if (loops > 1 and int(logical_chunks) > 1)
        else 0
    )
    ws_b = int(1.65 * scale * (1 << 30)) + max(0, int(extra_ce_scratch_b))
    prefix_len = max(0, (max(1, int(logical_chunks)) - 1) * s_len)
    mla_prefix_b = eff_mla * (2 * b * int(n_head) * prefix_len * 64 * 2)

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
        # Calibrated to L40S TE FP8 Option C (K=64, V=128, bw_rank=128) single-layer & 32L Loop-2 E2E:
        # outer_no_o -> core: +1,594.6 MiB/phys (+797.3 MiB/eff_L)
        # core -> h_only:     +560.0 MiB/phys (+280.0 MiB/eff_L), or +402.5 MiB/phys with Wave 17 g_last
        # h_only -> none:     +320.0 MiB/phys (+160.0 MiB/eff_L)
        t3_b = int(0.625 * bthk + 0.625 * bthv)
        t2_b = int(1.25 * bthk + 2.0 * bthv)
        t1b_b = t2_b + int(16.0 * bthk + 10.0 * bthv) + 4 * b * s_len * int(n_embd)
        if skip_core_active and int(head_dim) <= 64:
            # Wave 17 persistent-g saves only g_last [B, NT, H, K] FP32 (1.25 MiB) instead of full g_cumsum (80 MiB).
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
    lr_gate_save_b = (4 * bthk + 4 * bthv) if int(gdn2_bw_rank) > 0 else 0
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
            tot = static_b + non_gdn2_b + extra_loop_mem_b + ws_b
            if not mla_recomp:
                tot += mla_prefix_b
            for t in trunk_tiers:
                tot += loops * g_map[t]
            if n_mtp:
                # In Loop-2 calibrated runs, MTP backward completes & frees before trunk backward peaks
                # (measured P2 == P4 = 41,249.2 MiB on L40S), so relaxing MTP adds +0.0 MiB to step peak.
                if is_calibrated_gdn2 and loops > 1:
                    tot += t3_b
                else:
                    tot += t3_b if mtp_outer_ckpt else g_map[mtp_tier]
            for idx, fl in enumerate(mlp_flags):
                if fl:
                    tot -= (loops if idx < int(n_layer) else 1) * mlp_fc1_save_b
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
                            slack_b = max(0, budget - _est_bytes())
                            k_save_o = min(len(outer_no_o_idxs), slack_b // max(1, loops * save_o_extra_b))
                            for pick_j in _evenly_spaced_indices(k_save_o, len(outer_no_o_idxs)):
                                trunk_tiers[outer_no_o_idxs[pick_j]] = "outer_no_o_save_o"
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
                            slack_b = max(0, budget - _est_bytes())
                            k_save_o = min(len(outer_no_o_idxs), slack_b // max(1, loops * save_o_extra_b))
                            for pick_j in _evenly_spaced_indices(k_save_o, len(outer_no_o_idxs)):
                                trunk_tiers[outer_no_o_idxs[pick_j]] = "outer_no_o_save_o"

        # Step 7: MLP fc1_only (~29.4 ms/GiB measured on L4 BF16 — bypassed when TE LayerNormMLP fuses norm+MLP)
        if explicit_mlp is None and mlp_req == "auto" and bool(mlp_fc1_supported) and _est_bytes() > budget:
            need_trunk_mlp = 0
            cur_est = _est_bytes()
            save_per_trunk_mlp = max(1, loops * mlp_fc1_save_b)
            for _ in range(int(n_layer)):
                if cur_est <= budget:
                    break
                need_trunk_mlp += 1
                cur_est -= save_per_trunk_mlp
            for blk_i in _evenly_spaced_indices(need_trunk_mlp, int(n_layer)):
                mlp_flags[blk_i] = True
            if _est_bytes() > budget and n_mtp:
                mlp_flags[int(n_layer)] = True

        # Step 8: outer_no_o -> outer_full if still over budget (global exclude_o_proj toggle)
        if explicit_outer is None and str(gdn2_exclude_o_proj or "auto").strip().lower() == "auto":
            if _est_bytes() > budget and any(t in ("outer_no_o", "outer_no_o_save_o") for t in trunk_tiers):
                trunk_tiers = [
                    "outer_full" if t in ("outer_no_o", "outer_no_o_save_o") else t
                    for t in trunk_tiers
                ]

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
        "mla_recompute_prefix": "1" if mla_recomp else "0",
        "gdn2_exclude_o_proj": "1" if exclude_o_resolved else "0",
        "summary": {
            "budget_frac": bf,
            "budget_gib": budget_gib,
            "est_peak_gib": est_peak_gib,
            "loop_steps": loops,
            "effective_layers": int(n_layer) * loops,
            "trunk_gdn2_tiers": tier_counts,
            "outer_ckpt_count": len(outer_ordinals),
            "outer_save_o_count": len(outer_save_o_ordinals),
            "gdn2_recompute_lowrank_gates": bool(lr_gates_active),
            "mtp_tier": ("outer_ckpt" if mtp_outer_ckpt else mtp_tier) if n_mtp else "disabled",
            "mlp_fc1_recompute_count": len(mlp_fc1_blocks),
            "mlp_fc1_supported": bool(mlp_fc1_supported),
            "mla_recompute_prefix": bool(mla_recomp),
            "exclude_o_proj": bool(exclude_o_resolved),
            "gdn2_head_dim": int(head_dim),
            "gdn2_head_v_dim": int(head_v_dim),
            "gdn2_bw_rank": int(gdn2_bw_rank),
            "fp8_mlp_compress_act": bool(fp8_mlp_compress_act),
            "mla_fp8_slim_act": bool(mla_fp8_slim_act),
            "extra_ce_scratch_mib": round(max(0, int(extra_ce_scratch_b)) / float(1 << 20), 1),
            "skip_core_tier": bool(skip_core_active),
        },
    }


class GPTConfig:
    """Fixed winning recipe config.

    Fixed by design:
      - Kimi Linear hybrid uses KDA layers plus periodic Native MLA layers
      - Native MLA layers include the paper's SDPA-output gated attention by default
      - optimizer recipe is Muon + Lion8bit auxiliary params
      - FIM is always enabled with middle-only loss and EOS scoring
      - SBSTRUCT1 source mix is fixed by validated preprocessing at code/web/math=20/55/25
      - online semantic FIM curriculum is always enabled:
          phase0 0%-20%:  FIM=0.50/0.00/0.25
          phase1 20%-50%: FIM=0.75/0.00/0.50
          phase2 50%-100%:FIM=1.00/0.00/1.00

    Kept variable via env only for things that are still useful to sweep:
      model scale, context length, MLA dimensions, Muon hyperparams, loss backend,
      fallback CE chunk size, FIM span sizing/debugging, and bnb min_8bit_size.
    """

    vocab_size_requested = int(os.environ.get("VOCAB_SIZE", "65536"))
    vocab_size_multiple = max(1, int(os.environ.get("VOCAB_SIZE_MULTIPLE", "128")))
    vocab_size = ((vocab_size_requested + vocab_size_multiple - 1) // vocab_size_multiple) * vocab_size_multiple
    block_size = int(os.environ.get("BLOCK_SIZE", "8192"))
    n_layer = int(os.environ.get("N_LAYER", "24"))
    n_head = int(os.environ.get("N_HEAD", "16"))
    n_embd = int(os.environ.get("N_EMBD", "1024"))
    loop_steps = int(os.environ.get("LOOP_STEPS", "2"))
    # Stored-layer count stays 32; this flag changes executed depth only.
    dropout = 0.0
    bias = False
    tie_embeddings = True
    init_std = float(os.environ.get("INIT_STD", "0.02"))

    # NVIDIA Transformer Engine FP8 Linear training. MODEL_DTYPE remains BF16;
    # TE internally quantizes selected GEMMs and maintains scaling metadata.
    _fp8_env = os.environ.get("FP8_ENABLED")
    _sm120_env = os.environ.get("SM120_FP4_ENABLED")
    if _fp8_env is not None:
        fp8_enabled = _fp8_env == "1"
    elif _sm120_env is not None:
        fp8_enabled = _sm120_env != "1"
    else:
        fp8_enabled = True
    sm120_fp4_enabled = (
        (_sm120_env == "1") if _sm120_env is not None else (not fp8_enabled)
    )
    if fp8_enabled and sm120_fp4_enabled:
        raise RuntimeError(
            "FP8_ENABLED=1 and SM120_FP4_ENABLED=1 are mutually exclusive; "
            "choose either TE FP8 or SM120 NVFP4"
        )

    # Large-vocab CE. Default is zero-atomic fused_chunked everywhere (cuBLAS BF16 or
    # TE FP8 hybrid E4M3/E5M2 backward GEMMs with exact BF16 forward loss), avoiding the
    # 5.9-7.8x FP32-atomic backward trap of legacy vendored CutCE 25.1.1 overlays.
    loss_backend = os.environ.get("LOSS_BACKEND", "fused_chunked").lower()
    lm_head_chunk_size = int(os.environ.get("LM_HEAD_CHUNK_SIZE", "512"))
    loss_sanity_max = float(os.environ.get("LOSS_SANITY_MAX", "50.0"))

    # Fixed optimizer recipe: Muon hidden matrices + Lion8bit auxiliary params.
    optimizer_backend = "muon_lion8bit"
    bnb_min_8bit_size = int(os.environ.get("BNB_MIN_8BIT_SIZE", "4096"))
    muon_lr = float(os.environ.get("MUON_LR", "0.01"))
    muon_momentum = float(os.environ.get("MUON_MOMENTUM", "0.95"))
    muon_ns_steps = int(os.environ.get("MUON_NS_STEPS", "5"))
    muon_nesterov = os.environ.get("MUON_NESTEROV", "1") == "1"
    muon_weight_decay = float(os.environ.get("MUON_WEIGHT_DECAY", "0.0"))
    muon_aux_weight_decay = float(os.environ.get("MUON_AUX_WEIGHT_DECAY", "0.0"))
    fp8_mlp_checkpoint = os.environ.get("FP8_MLP_CHECKPOINT", "auto").lower()
    if fp8_mlp_checkpoint not in ("0", "1", "auto"):
        raise RuntimeError(
            f"FP8_MLP_CHECKPOINT must be one of '0', '1', 'auto'; got {fp8_mlp_checkpoint!r}"
        )
    fp8_mlp_compress_act = os.environ.get("FP8_MLP_COMPRESS_ACT", "1") == "1"
    fp8_mlp_fuse_residual_add = os.environ.get("FP8_MLP_FUSE_RESIDUAL_ADD", "1") == "1"
    fp8_wgrad_accum_inplace = os.environ.get("FP8_WGRAD_ACCUM_INPLACE", "1") == "1"
    fp8_recipe = os.environ.get("TE_FP8_RECIPE", os.environ.get("FP8_RECIPE", "delayed")).lower()
    fp8_format = os.environ.get("TE_FP8_FORMAT", "hybrid").lower()
    fp8_margin = int(os.environ.get("TE_FP8_MARGIN", "0"))
    fp8_amax_history_len = int(os.environ.get("TE_FP8_AMAX_HISTORY_LEN", "16"))
    fp8_amax_compute_algo = os.environ.get("TE_FP8_AMAX_COMPUTE_ALGO", "max").lower()
    # By default convert large MLP, MLA, GDN-2/KDA QKV+O+BW, and MTP projections, while
    # keeping GDN-2 gates, embeddings, and the tied LM head in BF16.
    _fp8_scope_env = (os.environ.get("FP8_SCOPE") or "").strip().lower()
    fp8_scope = _fp8_scope_env if _fp8_scope_env else "mlp_mla_kda_qkv_o"
    _mla_in_fp8 = fp8_enabled and fp8_scope in (
        "mla_proj", "mlp_mla", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear"
    )
    fp8_include_mtp = os.environ.get("FP8_INCLUDE_MTP", "1" if fp8_enabled else "0") == "1"
    fp8_cache_weights = os.environ.get("TE_FP8_CACHE_WEIGHTS", "1") == "1"
    fp8_require_full_coverage = os.environ.get("FP8_REQUIRE_FULL_COVERAGE", "0") == "1"
    _mla_qkv_a_env = (os.environ.get("MLA_QKV_A_PRECISION") or "").strip().lower()
    mla_qkv_a_precision = _mla_qkv_a_env if _mla_qkv_a_env else "bf16"
    mla_recompute_prefix = os.environ.get("MLA_RECOMPUTE_PREFIX", "auto").strip().lower()
    gdn2_checkpoint_exclude_o_proj = os.environ.get("GDN2_CHECKPOINT_EXCLUDE_O_PROJ", "auto").strip().lower()
    gdn2_recompute_lowrank_gates = os.environ.get("GDN2_RECOMPUTE_LOWRANK_GATES", "auto").strip().lower()
    gdn2_outer_save_o_for_replay = os.environ.get("GDN2_OUTER_SAVE_O_FOR_REPLAY", "auto").strip().lower()
    gdn2_disable_internal_recompute = os.environ.get("GDN2_DISABLE_INTERNAL_RECOMPUTE", "auto").strip().lower()
    gdn2_internal_recompute_mode = os.environ.get("GDN2_INTERNAL_RECOMPUTE_MODE", "auto").strip().lower()
    gdn2_outer_ckpt_layers = os.environ.get("GDN2_OUTER_CKPT_LAYERS", "auto").strip().lower()
    mlp_recompute_fc1 = os.environ.get("MLP_RECOMPUTE_FC1", "auto").strip().lower()
    mlp_recompute_fc1_layers = os.environ.get("MLP_RECOMPUTE_FC1_LAYERS", "auto").strip().lower()
    _recompute_vram_bytes: int | None = None
    try:
        import torch as _torch_cfg_probe

        if _torch_cfg_probe.cuda.is_available():
            _recompute_vram_bytes = int(_torch_cfg_probe.cuda.get_device_properties(0).total_memory)
    except Exception:
        _recompute_vram_bytes = None
    recompute_vram_budget_frac = resolve_recompute_vram_budget_frac(
        os.environ.get("RECOMPUTE_VRAM_BUDGET_FRAC", "auto"),
        _recompute_vram_bytes,
    )
    gdn2_outer_ckpt_ordinals: tuple[int, ...] | None = None
    gdn2_outer_save_o_ordinals: tuple[int, ...] | None = None
    gdn2_recompute_lowrank_gates_active: bool = False
    gdn2_internal_recompute_modes: tuple[str, ...] | None = None
    mtp_gdn2_internal_recompute_mode: str | None = None
    mlp_recompute_fc1_blocks: tuple[int, ...] | None = None
    recompute_plan_summary: dict[str, object] | None = None

    # Optional local compile islands. TE modules already launch optimized kernels;
    # these remain opt-in and are mainly for testing current torch/TE integration.
    compile_fp8_attention_linears = os.environ.get(
        "COMPILE_TE_ATTENTION_LINEARS",
        os.environ.get("COMPILE_FP8_ATTENTION_LINEARS", "0"),
    ) == "1"
    compile_fp8_attention_scope = os.environ.get(
        "COMPILE_TE_ATTENTION_SCOPE",
        os.environ.get("COMPILE_FP8_ATTENTION_SCOPE", "mla"),
    ).lower()

    compile_dense_mlp = os.environ.get("COMPILE_DENSE_MLP", "0") == "1"
    compile_dense_mlp_include_mtp = os.environ.get("COMPILE_DENSE_MLP_INCLUDE_MTP", "0") == "1"
    compile_dense_mlp_fullgraph = os.environ.get("COMPILE_DENSE_MLP_FULLGRAPH", "1") == "1"
    # Nested compilation around TE modules can be version-sensitive. Global block
    # compile remains available; local MLP compilation defaults to skip for TE MLPs.
    compile_dense_mlp_fp8_policy = os.environ.get("COMPILE_DENSE_MLP_FP8_POLICY", "skip").lower()
    compile_dense_mlp_static_tokens = int(os.environ.get("COMPILE_DENSE_MLP_STATIC_TOKENS", "0"))

    # Explicit fusion islands. Each feature is independently switchable and has
    # a matching numerical/gradient smoke test in test_train_te_fusions.py.
    fused_mlp_enabled = os.environ.get("FUSED_MLP", "1") == "1"
    fused_mlp_backend = os.environ.get("FUSED_MLP_BACKEND", "te").lower()
    mla_fuse_qkv_rope_pack = os.environ.get("MLA_FUSE_QKV_ROPE_PACK", "1") == "1"
    mla_fuse_gate_o_proj = os.environ.get(
        "MLA_FUSE_GATE_O_PROJ", "0" if _mla_in_fp8 else "1"
    ) == "1"

    # Fixed curriculum recipe.
    curriculum_enabled = True
    curriculum_boundary1_frac = 0.20
    curriculum_boundary2_frac = 0.50
    curriculum_phase0_weights = "20,55,25"
    curriculum_phase1_weights = "20,55,25"
    curriculum_phase2_weights = "20,55,25"
    curriculum_phase0_fim = "0.50,0.00,0.25"
    curriculum_phase1_fim = "0.75,0.00,0.50"
    curriculum_phase2_fim = "1.00,0.00,1.00"

    # Fixed FIM objective. Span sizing/debug can still be adjusted.
    fim_enabled = True
    fim_ratio_code = 1.00  # ignored by curriculum, kept for older helpers/logs
    fim_ratio_web = 0.00   # ignored by curriculum, kept for older helpers/logs
    fim_ratio_math = 1.00  # ignored by curriculum, kept for older helpers/logs
    fim_min_tokens = int(os.environ.get("FIM_MIN_TOKENS", "512"))
    fim_middle_min_frac = float(os.environ.get("FIM_MIDDLE_MIN_FRAC", "0.10"))
    fim_middle_max_frac = float(os.environ.get("FIM_MIDDLE_MAX_FRAC", "0.40"))
    fim_debug_samples = int(os.environ.get("FIM_DEBUG_SAMPLES", "2"))
    fim_prefix_token = os.environ.get("FIM_PREFIX_TOKEN", "<|fim_prefix|>")
    fim_suffix_token = os.environ.get("FIM_SUFFIX_TOKEN", "<|fim_suffix|>")
    fim_middle_token = os.environ.get("FIM_MIDDLE_TOKEN", "<|fim_middle|>")
    fim_loss_mode = os.environ.get("FIM_LOSS_MODE", "middle_only").lower()
    fim_score_eos = True

    # Kimi Linear hybrid token mixer: 3 KDA layers followed by 1 MLA layer.
    # MLA layers use NoPE in the Kimi Linear recipe; KDA carries position/recency.
    kimi_linear_enabled = os.environ.get("KIMI_LINEAR", "1") == "1"
    kda_to_mla_ratio = int(os.environ.get("KDA_TO_MLA_RATIO", "3"))
    kda_head_dim = int(os.environ.get("KDA_HEAD_DIM", "128"))
    kda_short_conv_kernel_size = int(os.environ.get("KDA_SHORT_CONV_KERNEL", "4"))
    kda_chunk_size = int(os.environ.get("KDA_CHUNK_SIZE", "64"))
    kda_use_fla = os.environ.get("KDA_USE_FLA", "1") == "1"
    kda_conv_backend = os.environ.get(
        "KDA_CONV_BACKEND",
        os.environ.get("KDA_FRONTEND_CONV_BACKEND", "fla"),
    ).lower()
    kda_use_causal_conv1d = os.environ.get("KDA_USE_CAUSAL_CONV1D", "1") == "1"
    kda_fused_conv_l2norm_d128 = os.environ.get(
        "KDA_FUSED_CONV_L2NORM_D128", "0"
    ) == "1"
    kda_require_fused_conv_l2norm_d128 = os.environ.get(
        "KDA_REQUIRE_FUSED_CONV_L2NORM_D128", "0"
    ) == "1"
    kda_fuse_gate_beta = os.environ.get("KDA_FUSE_GATE_BETA", "1") == "1"
    kda_safe_gate = os.environ.get("KDA_SAFE_GATE", "0") == "1"
    kda_gate_lower_bound = float(os.environ.get("KDA_GATE_LOWER_BOUND", "-5"))
    if kda_safe_gate and not (-5.0 <= kda_gate_lower_bound < 0.0):
        raise RuntimeError(
            f"KDA_SAFE_GATE=1 requires KDA_GATE_LOWER_BOUND in [-5,0), got {kda_gate_lower_bound}"
        )
    kda_precision = os.environ.get("KDA_PRECISION", "bf16").strip().lower()
    kda_qkv_precision = os.environ.get("KDA_QKV_PRECISION", "").strip().lower()
    kda_o_precision = os.environ.get("KDA_O_PRECISION", "").strip().lower()
    kda_gate_proj_precision = os.environ.get("KDA_GATE_PROJ_PRECISION", "bf16").strip().lower()
    kda_compute_dtype = os.environ.get("KDA_COMPUTE_DTYPE", "bf16").strip().lower()
    kda_gate_dtype = os.environ.get("KDA_GATE_DTYPE", "fp32").strip().lower()
    kda_state_dtype = os.environ.get("KDA_STATE_DTYPE", "fp32").strip().lower()
    kda_norm_dtype = os.environ.get("KDA_NORM_DTYPE", "fp32").strip().lower()
    kda_mixer = os.environ.get("KDA_MIXER", "gdn2").strip().lower()
    if kda_mixer not in ("kda", "gdn2"):
        raise RuntimeError(f"KDA_MIXER must be one of: kda, gdn2; got {kda_mixer!r}")
    gdn2_head_dim = int(os.environ.get("GDN2_HEAD_DIM", "64"))
    gdn2_expand_v = float(os.environ.get("GDN2_EXPAND_V", "2.0"))
    gdn2_num_v_heads = int(os.environ.get("GDN2_NUM_V_HEADS", "0"))
    gdn2_bw_rank = int(os.environ.get("GDN2_BW_RANK", "128"))
    if gdn2_bw_rank < 0:
        raise RuntimeError(f"GDN2_BW_RANK must be >= 0, got {gdn2_bw_rank}")
    gdn2_short_conv_kernel_size = int(os.environ.get("GDN2_SHORT_CONV_KERNEL", "4"))
    gdn2_use_short_conv = os.environ.get("GDN2_USE_SHORT_CONV", "1") == "1"
    gdn2_allow_neg_eigval = os.environ.get("GDN2_ALLOW_NEG_EIGVAL", "0") == "1"
    gdn2_safe_gate = os.environ.get("GDN2_SAFE_GATE", "1") == "1"
    gdn2_gate_lower_bound = float(os.environ.get("GDN2_GATE_LOWER_BOUND", "-5"))
    gdn2_beta_guard = os.environ.get("GDN2_BETA_GUARD", "0") == "1"
    gdn2_beta_guard_margin = float(os.environ.get("GDN2_BETA_GUARD_MARGIN", "1.0"))
    if not (0.0 < gdn2_beta_guard_margin <= 1.0):
        raise RuntimeError(
            f"GDN2_BETA_GUARD_MARGIN must be in (0, 1], got {gdn2_beta_guard_margin}"
        )
    if gdn2_beta_guard and gdn2_allow_neg_eigval:
        raise RuntimeError(
            "GDN2_BETA_GUARD=1 is incompatible with GDN2_ALLOW_NEG_EIGVAL=1"
        )
    gdn2_fused = os.environ.get("GDN2_FUSED", "1") == "1"
    gdn2_fuse_in_norm = os.environ.get("GDN2_FUSE_IN_NORM", "1") == "1"
    gdn2_decay_precision = os.environ.get("GDN2_DECAY_PRECISION", "bf16").strip().lower()
    gdn2_bw_precision = os.environ.get("GDN2_BW_PRECISION", "fp8").strip().lower()
    gdn2_out_gate_precision = os.environ.get("GDN2_OUT_GATE_PRECISION", "bf16").strip().lower()
    kda_fuse_norm_gate = os.environ.get("KDA_FUSE_NORM_GATE", "1") == "1"
    kda_require_fla = os.environ.get("KDA_REQUIRE_FLA", "0") == "1"
    kda_require_gate_beta_fusion = os.environ.get("KDA_REQUIRE_GATE_BETA_FUSION", "0") == "1"
    kda_require_disable_recompute = os.environ.get("KDA_REQUIRE_DISABLE_RECOMPUTE", "0") == "1"
    fla_require_tilelang = os.environ.get("FLA_REQUIRE_TILELANG", "0") == "1"
    fla_expected_version = os.environ.get("FLA_REQUIRE_VERSION", "").strip()
    triton_expected_version = os.environ.get("TRITON_REQUIRE_VERSION", "").strip()
    # FLA KDA itself recomputes internal intermediates during backward by default.
    # When the outer Transformer block is already activation-checkpointed, disabling
    # this *inner* recompute can improve speed at a local (per-block) memory cost.
    kda_disable_internal_recompute = os.environ.get("KDA_DISABLE_INTERNAL_RECOMPUTE", "0") == "1"
    fuse_rmsnorm = os.environ.get("FUSE_RMSNORM", "1") == "1"
    mla_use_nope = os.environ.get("MLA_USE_NOPE", "1") == "1"
    mla_attention_backend = os.environ.get("MLA_ATTENTION_BACKEND", "flash").lower()

    # Landmark Attention (arXiv:2305.16300).  The CUDA-hot model length remains
    # BLOCK_SIZE; every LANDMARK_BLOCK_SIZE-th model position is a virtual
    # landmark, so tokenizer/data length is reduced by one position per block.
    landmark_enabled = os.environ.get("LANDMARK_ATTENTION", "0") == "1"
    landmark_backend = os.environ.get("LANDMARK_BACKEND", "triton").lower()
    landmark_block_size = int(os.environ.get("LANDMARK_BLOCK_SIZE", "64"))
    if landmark_enabled:
        _landmark_geometry = LandmarkTrainingGeometry.from_model_length(
            model_length=block_size, block_size=landmark_block_size
        )
        training_real_context_size = int(_landmark_geometry.real_length)
        landmark_num_blocks = int(_landmark_geometry.num_blocks)
    else:
        training_real_context_size = int(block_size)
        landmark_num_blocks = 0
    hisa_enabled = os.environ.get("HISA_ENABLED", "1") == "1"
    hisa_block_top_m = int(os.environ.get("HISA_BLOCK_TOP_M", "32"))
    hisa_token_top_k = int(os.environ.get("HISA_TOKEN_TOP_K", "0"))
    # Logical-context MLA keeps the current 16K chunk exact and sparsifies only
    # detached remote Landmark blocks.  Zero is the exact 64K oracle.
    landmark_remote_top_m = int(os.environ.get("LANDMARK_REMOTE_TOP_M", "32"))
    landmark_remote_route_tile = int(os.environ.get("LANDMARK_REMOTE_ROUTE_TILE", "64"))
    landmark_remote_route_query_chunk = int(
        os.environ.get("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK", "2048")
    )

    # Total logical context is independent from the fixed CUDA-hot BLOCK_SIZE.
    # Historical chunks are visible through detached KDA recurrent state and
    # exact Landmark KV prefixes; autograd remains bounded to one physical chunk.
    logical_context_size = int(os.environ.get("LOGICAL_CONTEXT_SIZE", str(block_size)))
    _logical_geometry = LogicalContextGeometry.from_total_model_positions(
        chunk_model_positions=block_size,
        chunk_real_tokens=training_real_context_size,
        total_model_positions=logical_context_size,
    )
    logical_context_chunks = int(_logical_geometry.chunks)
    logical_real_context_size = int(_logical_geometry.total_real_tokens)
    logical_history_model_positions = int(_logical_geometry.history_model_positions)

    # Gated Attention (Qiu et al., 2025): apply a query-dependent,
    # head-specific, multiplicative sigmoid gate immediately after the SDPA
    # value aggregation and before Wo. The gate input is the attention module's
    # pre-normalized hidden state X, because Block passes ln_1(x) into attention.
    gated_attention_enabled = os.environ.get("GATED_ATTENTION", os.environ.get("GATED_ATTN", "1")) == "1"
    gated_attention_granularity = os.environ.get("GATED_ATTENTION_GRANULARITY", "elementwise").lower()
    gated_attention_head_specific = os.environ.get("GATED_ATTENTION_HEAD_SPECIFIC", "1") == "1"
    gated_attention_activation = os.environ.get("GATED_ATTENTION_ACTIVATION", "sigmoid").lower()
    gated_attention_position = "sdpa"

    activation_checkpoint_mode = os.environ.get("ACTIVATION_CHECKPOINT_MODE", "block").lower()
    kda_block_checkpoint_stride_env = os.environ.get("KDA_BLOCK_CHECKPOINT_STRIDE")
    _kda_ckpt_env = os.environ.get("KDA_BLOCK_CHECKPOINT")
    _kda_stride_raw = (kda_block_checkpoint_stride_env or "").strip().lower()
    _mtp_ckpt_raw = os.environ.get("MTP_CHECKPOINT_BLOCK", "auto").strip().lower()
    _use_fine_grained_auto = (
        kda_mixer == "gdn2"
        and not sm120_fp4_enabled
        and activation_checkpoint_mode not in ("off", "none", "false", "0")
        and (_kda_ckpt_env is None or _kda_ckpt_env.strip().lower() == "auto")
        and _kda_stride_raw in ("", "auto")
    )
    _eff_fp8_mlp_compress = bool(
        fp8_enabled
        and fused_mlp_enabled
        and str(fused_mlp_backend).lower() == "te"
        and fp8_mlp_compress_act
        and fp8_recipe in ("delayed", "delayed_scaling", "hybrid", "tensorwise")
    )
    _eff_ce_extra_b = (
        (480 << 20)
        if (
            loss_backend == "fused_chunked"
            and fp8_enabled
            and os.environ.get("FUSED_CHUNKED_CE_FP8", "auto").strip().lower() not in ("0", "off", "false")
        )
        else 0
    )
    _mla_fused_pipe_env = (os.environ.get("MLA_FUSED_PIPELINE") or "1").strip().lower()
    _mla_slim_act_env = (os.environ.get("MLA_SLIM_SAVED_ACT") or "auto").strip().lower()
    _eff_mla_fp8_slim_act = bool(
        _mla_fused_pipe_env not in ("0", "off", "false")
        and _mla_slim_act_env not in ("0", "off", "false")
        and (_mla_in_fp8 or _mla_slim_act_env in ("1", "true", "on"))
    )
    mla_fp8_slim_act = _eff_mla_fp8_slim_act
    if _use_fine_grained_auto:
        _fg_plan = plan_fine_grained_recompute_schedule(
            kda_mixer=kda_mixer,
            sm120_fp4_enabled=sm120_fp4_enabled,
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_head,
            head_dim=gdn2_head_dim,
            kda_to_mla_ratio=kda_to_mla_ratio,
            batch_size=int(os.environ.get("MICRO_BATCH_SIZE", "1")),
            seq_len=block_size,
            logical_chunks=logical_context_chunks,
            loop_steps=loop_steps,
            mtp_enabled=(os.environ.get("MTP_ENABLED", "0") == "1"),
            budget_frac=recompute_vram_budget_frac,
            gdn2_outer_ckpt_layers=gdn2_outer_ckpt_layers,
            gdn2_internal_recompute_mode=gdn2_internal_recompute_mode,
            mlp_recompute_fc1=mlp_recompute_fc1,
            mlp_recompute_fc1_layers=mlp_recompute_fc1_layers,
            mlp_fc1_supported=not (bool(fused_mlp_enabled) and str(fused_mlp_backend).lower() == "te"),
            mla_recompute_prefix=mla_recompute_prefix,
            mtp_checkpoint_block=_mtp_ckpt_raw if _mtp_ckpt_raw else "auto",
            gdn2_exclude_o_proj=gdn2_checkpoint_exclude_o_proj,
            gdn2_recompute_lowrank_gates=gdn2_recompute_lowrank_gates,
            gdn2_outer_save_o=gdn2_outer_save_o_for_replay,
            expand_v=gdn2_expand_v,
            gdn2_bw_rank=gdn2_bw_rank,
            fp8_mlp_compress_act=_eff_fp8_mlp_compress,
            extra_ce_scratch_b=_eff_ce_extra_b,
            gdn2_skip_core_tier=os.environ.get("GDN2_RECOMPUTE_SKIP_CORE", "auto"),
            mla_fp8_slim_act=_eff_mla_fp8_slim_act,
        )
        _outer_ords = _fg_plan["gdn2_outer_ckpt_ordinals"]
        gdn2_outer_ckpt_ordinals = _outer_ords if _outer_ords else None
        _save_o_ords = _fg_plan["gdn2_outer_save_o_ordinals"]
        gdn2_outer_save_o_ordinals = _save_o_ords if _save_o_ords else None
        gdn2_recompute_lowrank_gates_active = bool(_fg_plan["gdn2_recompute_lowrank_gates_active"])
        gdn2_internal_recompute_modes = (
            _fg_plan["gdn2_internal_recompute_modes"]
            if _fg_plan["summary"]["budget_gib"] is not None
            else None
        )
        mtp_gdn2_internal_recompute_mode = (
            _fg_plan["mtp_gdn2_internal_recompute_mode"]
            if _fg_plan["summary"]["budget_gib"] is not None
            else None
        )
        _mlp_blks = _fg_plan["mlp_recompute_fc1_blocks"]
        mlp_recompute_fc1_blocks = _mlp_blks if _mlp_blks else None
        mla_recompute_prefix = _fg_plan["mla_recompute_prefix"]
        gdn2_checkpoint_exclude_o_proj = _fg_plan["gdn2_exclude_o_proj"]
        recompute_plan_summary = _fg_plan["summary"]
        kda_block_checkpoint = len(_outer_ords) > 0
        kda_block_checkpoint_stride = 1
        mtp_checkpoint_block = bool(_fg_plan["mtp_checkpoint_block"])
    else:
        _auto_gdn2_policy = resolve_default_gdn2_checkpoint_policy(
            kda_mixer=kda_mixer,
            sm120_fp4_enabled=sm120_fp4_enabled,
            n_layer=n_layer,
            kda_to_mla_ratio=kda_to_mla_ratio,
            batch_size=int(os.environ.get("MICRO_BATCH_SIZE", "1")),
            seq_len=block_size,
            n_head=n_head,
            head_dim=gdn2_head_dim if kda_mixer == "gdn2" else kda_head_dim,
            mtp_enabled=(os.environ.get("MTP_ENABLED", "0") == "1"),
        )
        if _kda_ckpt_env is not None and _kda_ckpt_env.strip().lower() != "auto":
            kda_block_checkpoint = _kda_ckpt_env.strip().lower() == "1"
        elif _kda_stride_raw not in ("", "auto"):
            kda_block_checkpoint = True
        elif _kda_ckpt_env is not None and _kda_ckpt_env.strip().lower() == "auto":
            kda_block_checkpoint = _auto_gdn2_policy[0]
        else:
            kda_block_checkpoint = False
        if _kda_stride_raw in ("", "auto"):
            kda_block_checkpoint_stride = _auto_gdn2_policy[1] if kda_block_checkpoint else 1
        else:
            kda_block_checkpoint_stride = int(_kda_stride_raw)
        if _mtp_ckpt_raw in ("", "auto"):
            mtp_checkpoint_block = _auto_gdn2_policy[2]
        else:
            mtp_checkpoint_block = _mtp_ckpt_raw == "1"
    # Scope used for KDA layers selected by KDA_BLOCK_CHECKPOINT[_STRIDE].
    #   attention: recompute only the KDA attention residual; keep TE FP8 MLP activations.
    #   block:     recompute the complete KDA block (original behavior, lowest memory).
    #   mlp:       recompute only the MLP residual.
    kda_checkpoint_scope = os.environ.get("KDA_CHECKPOINT_SCOPE", "attention").lower()
    kda_block_checkpoint_offset = int(os.environ.get("KDA_BLOCK_CHECKPOINT_OFFSET", "0"))
    kda_strided_uncheckpointed = os.environ.get("KDA_STRIDED_UNCHECKPOINTED", "1") == "1"
    mla_block_checkpoint = os.environ.get("MLA_BLOCK_CHECKPOINT", "1") == "1"

    # Multi-Token Prediction (DeepSeek-style sequential MTP). Depth=1 means
    # every supervised position also predicts one additional future token.
    mtp_enabled = os.environ.get("MTP_ENABLED", "0") == "1"
    mtp_depth = int(os.environ.get("MTP_DEPTH", "1"))
    mtp_loss_weight = float(os.environ.get("MTP_LOSS_WEIGHT", "0.1"))
    mtp_chain_mask = os.environ.get("MTP_CHAIN_MASK", "1") == "1"
    mtp_boundary_mask = os.environ.get("MTP_BOUNDARY_MASK", "1") == "1"
    # Eager is the validated formal path. Compilation remains an explicit A/B
    # switch because it regressed this fixed 16K workload on RTX 5090.
    mtp_compile = os.environ.get("MTP_COMPILE", "0") == "1"
    mtp_debug_validate_idx = os.environ.get("MTP_DEBUG_VALIDATE_IDX", "0") == "1"
    # Optional causal tail padding lets MTP token rows meet TE FP8 alignment.
    # Padded outputs are discarded, so the supervised T-d positions are unchanged.
    mtp_pad_to_multiple = int(os.environ.get("MTP_PAD_TO_MULTIPLE", "1"))

    # Native MLA dimensions used by the periodic full-attention layers.
    mla_kv_rank = int(os.environ.get("MLA_KV_RANK", "256"))
    mla_q_rank = int(os.environ.get("MLA_Q_RANK", "256"))
    mla_qk_nope_head_dim = int(os.environ.get("MLA_QK_NOPE_HEAD_DIM", "48"))
    mla_qk_rope_head_dim = int(os.environ.get("MLA_QK_ROPE_HEAD_DIM", "16"))
    mla_v_head_dim = int(os.environ.get("MLA_V_HEAD_DIM", str(n_embd // n_head)))
