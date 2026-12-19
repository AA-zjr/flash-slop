# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os

import torch
import triton
import triton.language as tl

try:
    from fla.ops.backends import dispatch
except ModuleNotFoundError:
    from fla.backends import dispatch
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2
from fla.utils import (
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    TRITON_ABOVE_3_6_0,
    autotune_cache_kwargs,
    check_shared_mem,
)

_DELTA_H_WAVE17_STATS: dict[str, int] = {
    "fwd_h_o_pre_orig_hits": 0,
    "fwd_h_o_pre_replay_skip_y_hits": 0,
    "fwd_h_o_pre_direct_hits": 0,
    "fwd_h_o_pre_fallbacks": 0,
    "fwd_h_gk_last_only_hits": 0,
    "bwd_dhu_fused_dv_hits": 0,
    "bwd_dhu_fused_dv_fallbacks": 0,
    "bwd_dhu_gk_last_only_hits": 0,
    "bwd_dhu_cuda_hits": 0,
    "bwd_dhu_cuda_fallbacks": 0,
    "intracard_cp_fwd_hits": 0,
    "intracard_cp_bwd_hits": 0,
    "intracard_cp_fallbacks": 0,
    "blackwell_fwd_h_4warp_hits": 0,
}


_CUDA_DEVICE_INFO_CACHE: dict[int, tuple[int, str]] = {}


def _get_cuda_device_info(tensor: torch.Tensor) -> tuple[int, str]:
    if not tensor.is_cuda:
        return 1, "generic"
    dev_idx = int(tensor.device.index if tensor.device.index is not None else torch.cuda.current_device())
    cached = _CUDA_DEVICE_INFO_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(dev_idx)
    info = (int(props.multi_processor_count), f"sm{int(props.major)}{int(props.minor)}")
    _CUDA_DEVICE_INFO_CACHE[dev_idx] = info
    return info


def _maybe_intracard_cp_check(
    *,
    tensor: torch.Tensor,
    gk: torch.Tensor | None,
    g: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    state_v_first: bool,
    chunk_size: int,
    B: int,
    NT: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    tile_v: int = 32,
    mode: str = "train",
    tile_v_bwd: int | None = None,
    use_cp_cache: bool | None = None,
    include_recompute_h: bool = False,
):
    if os.environ.get("GDN2_INTRACARD_CP", "0").strip() == "0" and os.environ.get("GDN2_REQUIRE_INTRACARD_CP", "0").strip() == "0":
        return False, 1, -14.426950408889635, None, None
    from speed.gdn2.cuda_intracard_cp import evaluate_intracard_cp
    sm_count, arch = _get_cuda_device_info(tensor)
    ok, _reason, P, tau_log2, decision, cfg = evaluate_intracard_cp(
        is_cuda=bool(tensor.is_cuda),
        dtype_is_bf16=(tensor.dtype == torch.bfloat16),
        gk_is_present=(gk is not None),
        g_is_none=(g is None),
        cu_seqlens_is_none=(cu_seqlens is None),
        state_v_first=bool(state_v_first),
        chunk_size=int(chunk_size),
        B=int(B),
        NT=int(NT),
        H=int(H),
        HV=int(HV),
        K=int(K),
        V=int(V),
        sm_count=int(sm_count),
        tile_v=int(tile_v),
        mode=mode,
        arch=arch,
        tile_v_bwd=tile_v_bwd,
        use_cp_cache=use_cp_cache,
        include_recompute_h=bool(include_recompute_h),
    )
    if not ok:
        _DELTA_H_WAVE17_STATS["intracard_cp_fallbacks"] += 1
    return ok, P, tau_log2, decision, cfg


def get_delta_h_wave17_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_DELTA_H_WAVE17_STATS)
    if reset:
        for k in _DELTA_H_WAVE17_STATS:
            _DELTA_H_WAVE17_STATS[k] = 0
    return stats


NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8, 16]

# TODO: Triton mainline fixes a Blackwell tl.dot recurrence race.
# Keep this kernel on num_warps=2 for Blackwell until Triton 3.8 is released
# and we re-validate the wider config space.
GATED_DELTA_RULE_FWD_H_NUM_WARPS = [2] if IS_NVIDIA_BLACKWELL else [2, 4]

# Opt-in, production-shape static launch policy for RTX 5090 / SM120.  Keeping
# this behind an environment flag leaves FLA's generic behavior unchanged for
# every other workload and device.
KDA_RTX5090_STATIC = os.environ.get("KDA_RTX5090_STATIC", "0") == "1"
KDA_DELTA_FORCE_BV = int(os.environ.get("KDA_DELTA_FORCE_BV", "0"))
if KDA_RTX5090_STATIC and KDA_DELTA_FORCE_BV != 16:
    raise RuntimeError("KDA_RTX5090_STATIC=1 requires KDA_DELTA_FORCE_BV=16")
if KDA_DELTA_FORCE_BV not in (0, 8, 16, 32, 64):
    raise RuntimeError("KDA_DELTA_FORCE_BV must be one of: 0, 8, 16, 32, 64")
KDA_DELTA_BV_LIST = (
    [KDA_DELTA_FORCE_BV]
    if KDA_DELTA_FORCE_BV
    else ([16, 32] if check_shared_mem('ada') else [16])
)
KDA_DELTA_FWD_D128_WARPS = int(os.environ.get("KDA_DELTA_FWD_D128_WARPS", "0"))
if KDA_DELTA_FWD_D128_WARPS not in (0, 2, 4):
    raise RuntimeError("KDA_DELTA_FWD_D128_WARPS must be one of: 0, 2, 4")
KDA_DELTA_FWD_WARPS = (
    [KDA_DELTA_FWD_D128_WARPS]
    if KDA_DELTA_FWD_D128_WARPS
    else ([2] if KDA_RTX5090_STATIC else GATED_DELTA_RULE_FWD_H_NUM_WARPS)
)
KDA_DELTA_FWD_STAGES = [2] if KDA_RTX5090_STATIC else (
    [2, 3] if IS_NVIDIA_HOPPER else (
        ([2] if not TRITON_ABOVE_3_6_0 else [1, 2]) if check_shared_mem('ada') else [1]
    )
)
KDA_DELTA_BWD_WARPS = [4] if KDA_RTX5090_STATIC else [2, 4]
KDA_DELTA_BWD_D128_STAGES = int(os.environ.get("KDA_DELTA_BWD_D128_STAGES", "0"))
if KDA_DELTA_BWD_D128_STAGES not in (0, 1, 2):
    raise RuntimeError("KDA_DELTA_BWD_D128_STAGES must be one of: 0, 1, 2")
KDA_DELTA_BWD_STAGES = [KDA_DELTA_BWD_D128_STAGES] if KDA_DELTA_BWD_D128_STAGES else ([1] if KDA_RTX5090_STATIC else (
    [2, 3] if IS_NVIDIA_HOPPER else ([1, 2] if check_shared_mem('ada') else [1])
))


def _delta_h_configs(
    bv_list: list[int],
    warps: list[int],
    stages: list[int],
    *,
    is_bwd: bool,
) -> list[triton.Config]:
    forced = bool(KDA_RTX5090_STATIC or KDA_DELTA_FORCE_BV)
    cfgs = []
    for nw in warps:
        for st in stages:
            for bv in bv_list:
                if not forced:
                    # K=128 state holds 2x[64, BV] FP32 accumulators; BV>=32 at 2 warps
                    # overflows 255 regs (96-2030 spills). Keep BV=16 for 2-warp paths
                    # (including Blackwell fwd_h) and require >=4 warps for BV>=32.
                    if bv >= 32 and nw < 4:
                        continue
                    # On non-Blackwell GPUs (Ada/Hopper/Ampere), nw=2 fwd_h spills STACK:8
                    # on Triton 3.9 while nw=4 achieves 95-168 regs with 0 spills.
                    if not is_bwd and nw == 2 and not IS_NVIDIA_BLACKWELL:
                        continue
                    if is_bwd and st > 1 and not IS_NVIDIA_HOPPER:
                        continue
                cfgs.append(triton.Config({'BV': bv}, num_warps=nw, num_stages=st))
    if not is_bwd and check_shared_mem('ada') and not IS_NVIDIA_HOPPER and not IS_NVIDIA_BLACKWELL and not forced:
        cfgs.append(triton.Config({'BV': 32}, num_warps=8, num_stages=3))
    return cfgs or [
        triton.Config({'BV': bv_list[0]}, num_warps=warps[0], num_stages=stages[0])
    ]


def _prune_fwd_delta_h_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    k_dim = int(args.get("K", 128))
    v_dim = int(args.get("V", 128))
    if (
        check_shared_mem('ada')
        and not IS_NVIDIA_HOPPER
        and not IS_NVIDIA_BLACKWELL
        and not KDA_RTX5090_STATIC
        and not KDA_DELTA_FORCE_BV
        and not KDA_DELTA_FWD_D128_WARPS
    ):
        if k_dim <= 64 and v_dim >= 64:
            fast = [
                c for c in configs
                if int(c.kwargs.get('BV', 0)) == 32
                and int(getattr(c, 'num_warps', 4)) == 8
                and int(getattr(c, 'num_stages', 2)) == 3
            ]
            if fast:
                return fast
        else:
            filtered = [
                c for c in configs
                if not (int(getattr(c, 'num_warps', 4)) == 8 and int(getattr(c, 'num_stages', 2)) >= 3)
            ]
            if filtered:
                return filtered
    return configs
RTX5090_STATIC_TUNING_ID = "rtx5090-kda-b1-t16384-h20-d128-c64-v1"


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'SAVE_NEW_VALUE': lambda args: args['v_new'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_delta_h_configs(
        KDA_DELTA_BV_LIST, KDA_DELTA_FWD_WARPS, KDA_DELTA_FWD_STAGES, is_bwd=False
    ),
    key=['H', 'HV', 'K', 'V', 'BT', 'STATE_V_FIRST', 'GK_IS_LAST_ONLY'],
    prune_configs_by={'early_config_prune': _prune_fwd_delta_h_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    GK_IS_LAST_ONLY: tl.constexpr = False,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    if STATE_V_FIRST:
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([BV, 64], dtype=tl.float32)
    else:
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # calculate offset
    h += (boh * HV + i_h).to(tl.int64) * K*V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h).to(tl.int64) * V

    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K*V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K*V

    # load initial state
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
            m_h0_1 = m_v[:, None] & m_k1[None, :]
        else:
            p_h0_1 = h0 + o_k1[:, None] * V + o_v[None, :]
            m_h0_1 = m_k1[:, None] & m_v[None, :]
        b_h1 += tl.load(p_h0_1, mask=m_h0_1, other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
                m_h0_2 = m_v[:, None] & m_k2[None, :]
            else:
                p_h0_2 = h0 + o_k2[:, None] * V + o_v[None, :]
                m_h0_2 = m_k2[:, None] & m_v[None, :]
            b_h2 += tl.load(p_h0_2, mask=m_h0_2, other=0.0).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
                m_h0_3 = m_v[:, None] & m_k3[None, :]
            else:
                p_h0_3 = h0 + o_k3[:, None] * V + o_v[None, :]
                m_h0_3 = m_k3[:, None] & m_v[None, :]
            b_h3 += tl.load(p_h0_3, mask=m_h0_3, other=0.0).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
                m_h0_4 = m_v[:, None] & m_k4[None, :]
            else:
                p_h0_4 = h0 + o_k4[:, None] * V + o_v[None, :]
                m_h0_4 = m_k4[:, None] & m_v[None, :]
            b_h4 += tl.load(p_h0_4, mask=m_h0_4, other=0.0).to(tl.float32)

    # main recurrence
    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        if STATE_V_FIRST:
            p_h1 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k1[None, :]
            m_h1 = m_v[:, None] & m_k1[None, :]
        else:
            p_h1 = h + i_t_int64 * HV*K*V + o_k1[:, None] * V + o_v[None, :]
            m_h1 = m_k1[:, None] & m_v[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1)
        if K > 64:
            if STATE_V_FIRST:
                p_h2 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k2[None, :]
                m_h2 = m_v[:, None] & m_k2[None, :]
            else:
                p_h2 = h + i_t_int64 * HV*K*V + o_k2[:, None] * V + o_v[None, :]
                m_h2 = m_k2[:, None] & m_v[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2)
        if K > 128:
            if STATE_V_FIRST:
                p_h3 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k3[None, :]
                m_h3 = m_v[:, None] & m_k3[None, :]
            else:
                p_h3 = h + i_t_int64 * HV*K*V + o_k3[:, None] * V + o_v[None, :]
                m_h3 = m_k3[:, None] & m_v[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_h3)
        if K > 192:
            if STATE_V_FIRST:
                p_h4 = h + i_t_int64 * HV*K*V + o_v[:, None] * K + o_k4[None, :]
                m_h4 = m_v[:, None] & m_k4[None, :]
            else:
                p_h4 = h + i_t_int64 * HV*K*V + o_k4[:, None] * V + o_v[None, :]
                m_h4 = m_k4[:, None] & m_v[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_h4)

        p_w = w + o_t[:, None] * (HV*K) + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if STATE_V_FIRST:
            b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        else:
            b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * (HV*K) + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            if STATE_V_FIRST:
                b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w = w + o_t[:, None] * (HV*K) + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            if STATE_V_FIRST:
                b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w = w + o_t[:, None] * (HV*K) + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            if STATE_V_FIRST:
                b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
        p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        if SAVE_NEW_VALUE:
            p_v = v_new + o_t[:, None] * (HV*V) + o_v[None, :]
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + (bos * HV + last_idx * HV + i_h).to(tl.int64)).to(tl.float32)
            p_g = g + (bos * HV + i_h).to(tl.int64) + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_g_last = exp2(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            if GK_IS_LAST_ONLY:
                gk_base = ((boh + i_t_int64) * HV + i_h) * K
            else:
                gk_base = ((bos + last_idx).to(tl.int64) * HV + i_h) * K
            b_gk_last1 = tl.load(gk + gk_base + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
            if STATE_V_FIRST:
                b_h1 *= exp2(b_gk_last1)[None, :]
            else:
                b_h1 *= exp2(b_gk_last1)[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(gk + gk_base + o_k2, mask=(o_k2 < K), other=0.).to(tl.float32)
                if STATE_V_FIRST:
                    b_h2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_h2 *= exp2(b_gk_last2)[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(gk + gk_base + o_k3, mask=(o_k3 < K), other=0.).to(tl.float32)
                if STATE_V_FIRST:
                    b_h3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_h3 *= exp2(b_gk_last3)[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(gk + gk_base + o_k4, mask=(o_k4 < K), other=0.).to(tl.float32)
                if STATE_V_FIRST:
                    b_h4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_h4 *= exp2(b_gk_last4)[:, None]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = k + o_k1[:, None] + o_t[None, :] * (H*K)
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if STATE_V_FIRST:
            b_h1 += tl.trans(tl.dot(b_k, b_v))
        else:
            b_h1 += tl.dot(b_k, b_v)
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * (H*K)
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if STATE_V_FIRST:
                b_h2 += tl.trans(tl.dot(b_k, b_v))
            else:
                b_h2 += tl.dot(b_k, b_v)
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * (H*K)
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            if STATE_V_FIRST:
                b_h3 += tl.trans(tl.dot(b_k, b_v))
            else:
                b_h3 += tl.dot(b_k, b_v)
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * (H*K)
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            if STATE_V_FIRST:
                b_h4 += tl.trans(tl.dot(b_k, b_v))
            else:
                b_h4 += tl.dot(b_k, b_v)

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + o_v[:, None] * K + o_k1[None, :]
            m_ht = m_v[:, None] & m_k1[None, :]
        else:
            p_ht = ht + o_k1[:, None] * V + o_v[None, :]
            m_ht = m_k1[:, None] & m_v[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 64:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k2[None, :]
                m_ht = m_v[:, None] & m_k2[None, :]
            else:
                p_ht = ht + o_k2[:, None] * V + o_v[None, :]
                m_ht = m_k2[:, None] & m_v[None, :]
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 128:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k3[None, :]
                m_ht = m_v[:, None] & m_k3[None, :]
            else:
                p_ht = ht + o_k3[:, None] * V + o_v[None, :]
                m_ht = m_k3[:, None] & m_v[None, :]
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 192:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k4[None, :]
                m_ht = m_v[:, None] & m_k4[None, :]
            else:
                p_ht = ht + o_k4[:, None] * V + o_v[None, :]
                m_ht = m_k4[:, None] & m_v[None, :]
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=m_ht)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_delta_h_configs(
        KDA_DELTA_BV_LIST, KDA_DELTA_BWD_WARPS, KDA_DELTA_BWD_STAGES, is_bwd=True
    ),
    key=['H', 'HV', 'K', 'V', 'BT', 'BV', 'USE_G', 'STATE_V_FIRST', 'GK_IS_LAST_ONLY'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64(
    q,
    k,
    w,
    g,
    gk,
    dht,
    dh0,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    GK_IS_LAST_ONLY: tl.constexpr = False,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    if STATE_V_FIRST:
        b_dh1 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_dh2 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 128:
            b_dh3 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 192:
            b_dh4 = tl.zeros([BV, 64], dtype=tl.float32)
    else:
        b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    # calculate offset
    q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    do += (bos * HV + i_h).to(tl.int64) * V
    dv += (bos * HV + i_h).to(tl.int64) * V
    dv2 += (bos * HV + i_h).to(tl.int64) * V
    dh += (boh * HV + i_h).to(tl.int64) * K*V
    if USE_GK:
        if GK_IS_LAST_ONLY:
            gk += (boh * HV + i_h).to(tl.int64) * K
        else:
            gk += (bos * HV + i_h).to(tl.int64) * K

    if USE_INITIAL_STATE:
        dh0 += i_nh * K*V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K*V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    if USE_FINAL_STATE_GRADIENT:
        if STATE_V_FIRST:
            p_dht1 = dht + o_v[:, None] * K + o_k1[None, :]
            m_dht1 = m_v[:, None] & m_k1[None, :]
        else:
            p_dht1 = dht + o_k1[:, None] * V + o_v[None, :]
            m_dht1 = m_k1[:, None] & m_v[None, :]
        b_dh1 += tl.load(p_dht1, mask=m_dht1, other=0.0)
        if K > 64:
            if STATE_V_FIRST:
                p_dht2 = dht + o_v[:, None] * K + o_k2[None, :]
                m_dht2 = m_v[:, None] & m_k2[None, :]
            else:
                p_dht2 = dht + o_k2[:, None] * V + o_v[None, :]
                m_dht2 = m_k2[:, None] & m_v[None, :]
            b_dh2 += tl.load(p_dht2, mask=m_dht2, other=0.0)
        if K > 128:
            if STATE_V_FIRST:
                p_dht3 = dht + o_v[:, None] * K + o_k3[None, :]
                m_dht3 = m_v[:, None] & m_k3[None, :]
            else:
                p_dht3 = dht + o_k3[:, None] * V + o_v[None, :]
                m_dht3 = m_k3[:, None] & m_v[None, :]
            b_dh3 += tl.load(p_dht3, mask=m_dht3, other=0.0)
        if K > 192:
            if STATE_V_FIRST:
                p_dht4 = dht + o_v[:, None] * K + o_k4[None, :]
                m_dht4 = m_v[:, None] & m_k4[None, :]
            else:
                p_dht4 = dht + o_k4[:, None] * V + o_v[None, :]
                m_dht4 = m_k4[:, None] & m_v[None, :]
            b_dh4 += tl.load(p_dht4, mask=m_dht4, other=0.0)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        if STATE_V_FIRST:
            p_dh1 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k1[None, :]
            m_dh1 = m_v[:, None] & m_k1[None, :]
        else:
            p_dh1 = dh + i_t_int64*HV*K*V + o_k1[:, None] * V + o_v[None, :]
            m_dh1 = m_k1[:, None] & m_v[None, :]
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_dh1)
        if K > 64:
            if STATE_V_FIRST:
                p_dh2 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k2[None, :]
                m_dh2 = m_v[:, None] & m_k2[None, :]
            else:
                p_dh2 = dh + i_t_int64*HV*K*V + o_k2[:, None] * V + o_v[None, :]
                m_dh2 = m_k2[:, None] & m_v[None, :]
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_dh2)
        if K > 128:
            if STATE_V_FIRST:
                p_dh3 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k3[None, :]
                m_dh3 = m_v[:, None] & m_k3[None, :]
            else:
                p_dh3 = dh + i_t_int64*HV*K*V + o_k3[:, None] * V + o_v[None, :]
                m_dh3 = m_k3[:, None] & m_v[None, :]
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=m_dh3)
        if K > 192:
            if STATE_V_FIRST:
                p_dh4 = dh + i_t_int64*HV*K*V + o_v[:, None] * K + o_k4[None, :]
                m_dh4 = m_v[:, None] & m_k4[None, :]
            else:
                p_dh4 = dh + i_t_int64*HV*K*V + o_k4[:, None] * V + o_v[None, :]
                m_dh4 = m_k4[:, None] & m_v[None, :]
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=m_dh4)

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        if USE_G:
            bg_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
            p_g = g + bos * HV + i_h + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            bg_last_exp = exp2(bg_last)
            b_g_exp = exp2(b_g)
        p_dv = dv + o_t[:, None] * (HV*V) + o_v[None, :]
        p_dv2 = dv2 + o_t[:, None] * (HV*V) + o_v[None, :]
        p_do = do + o_t[:, None] * (HV*V) + o_v[None, :]

        b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)

        # Update dv
        p_k = k + o_t[:, None] * (H*K) + o_k1[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if USE_GK:
            o_k1 = tl.arange(0, 64)
            gk_row = i_t_int64 if GK_IS_LAST_ONLY else last_idx.to(tl.int64)
            b_gk_last1 = tl.load(gk + gk_row * (HV * K) + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
        if STATE_V_FIRST:
            b_dv = tl.dot(b_k, tl.trans(b_dh1).to(b_k.dtype))
        else:
            b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

        if K > 64:
            p_k = k + o_t[:, None] * (H*K) + o_k2[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            if USE_GK:
                b_gk_last2 = tl.load(gk + gk_row * (HV * K) + o_k2, mask=(o_k2 < K), other=0.).to(tl.float32)
            if STATE_V_FIRST:
                b_dv += tl.dot(b_k, tl.trans(b_dh2).to(b_k.dtype))
            else:
                b_dv += tl.dot(b_k, b_dh2.to(b_k.dtype))

        if K > 128:
            p_k = k + o_t[:, None] * (H*K) + o_k3[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            if USE_GK:
                b_gk_last3 = tl.load(gk + gk_row * (HV * K) + o_k3, mask=(o_k3 < K), other=0.).to(tl.float32)
            if STATE_V_FIRST:
                b_dv += tl.dot(b_k, tl.trans(b_dh3).to(b_k.dtype))
            else:
                b_dv += tl.dot(b_k, b_dh3.to(b_k.dtype))

        if K > 192:
            p_k = k + o_t[:, None] * (H*K) + o_k4[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            if USE_GK:
                b_gk_last4 = tl.load(gk + gk_row * (HV * K) + o_k4, mask=(o_k4 < K), other=0.).to(tl.float32)
            if STATE_V_FIRST:
                b_dv += tl.dot(b_k, tl.trans(b_dh4).to(b_k.dtype))
            else:
                b_dv += tl.dot(b_k, b_dh4.to(b_k.dtype))

        if USE_G:
            b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0)[:, None]
        b_dv += tl.load(p_dv, mask=m_t[:, None] & m_v[None, :], other=0.0)

        tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])
        # Update dh
        p_w = w + o_k1[:, None] + o_t[None, :] * (HV*K)
        p_q = q + o_k1[:, None] + o_t[None, :] * (H*K)
        b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if USE_G:
            b_dh1 *= bg_last_exp
            b_q = b_q * b_g_exp[None, :]
        if USE_GK:
            if STATE_V_FIRST:
                b_dh1 *= exp2(b_gk_last1)[None, :]
            else:
                b_dh1 *= exp2(b_gk_last1[:, None])
        if STATE_V_FIRST:
            b_dh1 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
        else:
            b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 64:
            p_q = q + o_k2[:, None] + o_t[None, :] * (H*K)
            p_w = w + o_k2[:, None] + o_t[None, :] * (HV*K)
            b_q = tl.load(p_q, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh2 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                if STATE_V_FIRST:
                    b_dh2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_dh2 *= exp2(b_gk_last2[:, None])
            if STATE_V_FIRST:
                b_dh2 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 128:
            p_q = q + o_k3[:, None] + o_t[None, :] * (H*K)
            p_w = w + o_k3[:, None] + o_t[None, :] * (HV*K)
            b_q = tl.load(p_q, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh3 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                if STATE_V_FIRST:
                    b_dh3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_dh3 *= exp2(b_gk_last3[:, None])
            if STATE_V_FIRST:
                b_dh3 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh3 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 192:
            p_q = q + o_k4[:, None] + o_t[None, :] * (H*K)
            p_w = w + o_k4[:, None] + o_t[None, :] * (HV*K)
            b_q = tl.load(p_q, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh4 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                if STATE_V_FIRST:
                    b_dh4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_dh4 *= exp2(b_gk_last4[:, None])
            if STATE_V_FIRST:
                b_dh4 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh4 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_dh0 = dh0 + o_v[:, None] * K + o_k1[None, :]
            m_dh0 = m_v[:, None] & m_k1[None, :]
        else:
            p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
            m_dh0 = m_k1[:, None] & m_v[None, :]
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_dh0)
        if K > 64:
            if STATE_V_FIRST:
                p_dh1 = dh0 + o_v[:, None] * K + o_k2[None, :]
                m_dh1 = m_v[:, None] & m_k2[None, :]
            else:
                p_dh1 = dh0 + o_k2[:, None] * V + o_v[None, :]
                m_dh1 = m_k2[:, None] & m_v[None, :]
            tl.store(p_dh1, b_dh2.to(p_dh1.dtype.element_ty), mask=m_dh1)
        if K > 128:
            if STATE_V_FIRST:
                p_dh2 = dh0 + o_v[:, None] * K + o_k3[None, :]
                m_dh2 = m_v[:, None] & m_k3[None, :]
            else:
                p_dh2 = dh0 + o_k3[:, None] * V + o_v[None, :]
                m_dh2 = m_k3[:, None] & m_v[None, :]
            tl.store(p_dh2, b_dh3.to(p_dh2.dtype.element_ty), mask=m_dh2)
        if K > 192:
            if STATE_V_FIRST:
                p_dh3 = dh0 + o_v[:, None] * K + o_k4[None, :]
                m_dh3 = m_v[:, None] & m_k4[None, :]
            else:
                p_dh3 = dh0 + o_k4[:, None] * V + o_v[None, :]
                m_dh3 = m_k4[:, None] & m_v[None, :]
            tl.store(p_dh3, b_dh4.to(p_dh3.dtype.element_ty), mask=m_dh3)


@triton.jit(do_not_specialize=['T', 'NT_PARAM'])
def chunk_gated_delta_rule_fwd_kernel_h_o_pre_blockdim64(
    q,
    k,
    v,
    w,
    v_new,
    gk_last,
    h,
    h0,
    ht,
    A,
    o_pre,
    o_sq_partial,
    scale,
    T,
    NT_PARAM,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    NV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_H: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    FUSE_O_PRE: tl.constexpr,
    STORE_O_SQ_PARTIAL: tl.constexpr,
    GK_IS_LAST_ONLY: tl.constexpr,
):
    """Wave 17 Axis 2: Fused chunk_fwd_h + o_pre (+ optional o_sq_partial for replay_skip_y) at K<=64."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    bos = i_n * T
    NT = NT_PARAM
    boh = i_n * NT

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]

    if USE_INITIAL_STATE:
        h0 += i_nh * (K * V)
        p_h0 = h0 + o_k1[:, None] * V + o_v[None, :]
        b_h1 += tl.load(p_h0, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    if FUSE_O_PRE:
        q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
        A += (bos * HV + i_h).to(tl.int64) * BT
        o_pre += (bos * HV + i_h).to(tl.int64) * V
    if STORE_O_SQ_PARTIAL:
        o_sq_partial += (bos * HV + i_h).to(tl.int64) * NV + i_v
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    v += (bos * HV + i_h).to(tl.int64) * V
    w += (bos * HV + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h).to(tl.int64) * V
    if SAVE_H:
        h += (boh * HV + i_h).to(tl.int64) * (K * V)
    if STORE_FINAL_STATE:
        ht += i_nh * (K * V)
    if GK_IS_LAST_ONLY:
        gk_last += (boh * HV + i_h).to(tl.int64) * K
    else:
        gk_last += (bos * HV + i_h).to(tl.int64) * K

    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t * BT + o_i
        m_t = o_t < T

        if SAVE_H:
            p_h1 = h + i_t_int64 * (HV * K * V) + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])

        p_w = w + o_t[:, None] * (HV * K) + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_h1_bf = b_h1.to(b_w.dtype)
        b_v_sub = tl.dot(b_w, b_h1_bf)
        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v_fp = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v_sub
        b_v_bf = b_v_fp.to(k.dtype.element_ty)

        if SAVE_NEW_VALUE:
            p_vn = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_vn, b_v_bf, mask=m_t[:, None] & m_v[None, :])

        if FUSE_O_PRE:
            p_q = q + o_t[:, None] * (H * K) + o_k1[None, :]
            b_q = tl.load(p_q, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_o = tl.dot(b_q, b_h1_bf) * scale
            p_A = A + o_t[:, None] * (HV * BT) + o_i[None, :]
            b_A = tl.load(p_A, mask=m_t[:, None] & (o_i[None, :] < BT), other=0.0)
            b_A = tl.where(m_s, b_A, 0.0).to(b_v_bf.dtype)
            b_o += tl.dot(b_A, b_v_bf)
            b_o_cast = b_o.to(o_pre.dtype.element_ty)
            p_o = o_pre + o_t[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_o, b_o_cast, mask=m_t[:, None] & m_v[None, :])
            if STORE_O_SQ_PARTIAL:
                b_o_f = tl.where(m_t[:, None] & m_v[None, :], b_o_cast.to(tl.float32), 0.0)
                b_sq = tl.sum(b_o_f * b_o_f, axis=1)
                tl.store(o_sq_partial + o_t.to(tl.int64) * (HV * NV), b_sq, mask=m_t)

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        if GK_IS_LAST_ONLY:
            b_gk_last1 = tl.load(gk_last + i_t_int64 * (HV * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        else:
            b_gk_last1 = tl.load(gk_last + last_idx.to(tl.int64) * (HV * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        b_h1 *= exp2(b_gk_last1)[:, None]

        p_k = k + o_k1[:, None] + o_t[None, :] * (H * K)
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 += tl.dot(b_k, b_v_bf)

    if STORE_FINAL_STATE:
        p_ht = ht + o_k1[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])


@triton.jit
def chunk_gdn2_fwd_kernel_rmsnorm_gate_tiled(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    STORE_RSTD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS).to(tl.int64)
    mask_r = rows < n_rows
    mask_c = cols < n_cols
    mask = mask_r[:, None] & mask_c[None, :]
    offsets = rows[:, None] * n_cols + cols[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]

    variance = tl.sum(x * x, axis=1) / n_cols
    rstd = tl.rsqrt(variance + eps)
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    out = x * rstd[:, None] * weight * gate_sigmoid

    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)
    if STORE_RSTD:
        tl.store(rstd_ptr + rows, rstd, mask=mask_r)


@triton.jit
def chunk_gdn2_fwd_kernel_rmsnorm_gate_fp8_tiled(
    x_ptr,
    gate_ptr,
    weight_ptr,
    scale_ptr,
    amax_i32_ptr,
    out_e4m3_row_ptr,
    out_e4m3_col_ptr,
    rstd_ptr,
    M,
    HV: tl.constexpr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    STORE_COLWISE: tl.constexpr,
):
    """Single-pass headwise RMSNorm + sigmoid-gate directly to Delayed-FP8 E4M3 row(+col) + amax."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rows_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS).to(tl.int64)
    mask_m = rows_m < M
    mask_c = cols < n_cols
    mask = mask_m[:, None] & mask_c[None, :]
    row_idx = rows_m * HV + pid_h
    offsets = row_idx[:, None] * n_cols + cols[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    scale = tl.load(scale_ptr).to(tl.float32)

    variance = tl.sum(x * x, axis=1) / n_cols
    rstd = tl.rsqrt(variance + eps)
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    out_bf16 = (x * rstd[:, None] * weight * gate_sigmoid).to(x_ptr.dtype.element_ty)
    out_f = out_bf16.to(tl.float32)

    cta_amax = tl.max(tl.where(mask, tl.abs(out_f), 0.0))
    amax_i32 = cta_amax.to(tl.int32, bitcast=True)
    if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
        tl.atomic_max(amax_i32_ptr, amax_i32)

    yq = tl.clamp(out_f * scale, -448.0, 448.0).to(out_e4m3_row_ptr.dtype.element_ty)
    tl.store(out_e4m3_row_ptr + offsets, yq, mask=mask)
    if STORE_COLWISE:
        col_offsets = (pid_h * n_cols + cols[:, None]) * M + rows_m[None, :]
        tl.store(out_e4m3_col_ptr + col_offsets, tl.trans(yq), mask=mask_c[:, None] & mask_m[None, :])
    if STORE_RSTD:
        tl.store(rstd_ptr + row_idx, rstd, mask=mask_m)


@triton.jit
def chunk_gdn2_fwd_kernel_rmsnorm_gate_lowrank_tiled(
    x_ptr,
    g0_ptr,
    gw_ptr,
    gb_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    M,
    R,
    stride_g0m,
    stride_gwn,
    HV: tl.constexpr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    EVEN_R: tl.constexpr,
):
    """Single-pass low-rank gate up-proj + headwise RMSNorm + sigmoid-gate (BF16 output)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rows_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS).to(tl.int64)
    mask_m = rows_m < M
    mask_c = cols < n_cols
    mask = mask_m[:, None] & mask_c[None, :]

    offs_k = tl.arange(0, BK).to(tl.int64)
    g0_ptrs = g0_ptr + rows_m[:, None] * stride_g0m + offs_k[None, :]
    gw_ptrs = gw_ptr + (pid_h * n_cols + cols[:, None]) * stride_gwn + offs_k[None, :]
    gate_acc = tl.zeros((BLOCK_M, BLOCK_COLS), dtype=tl.float32)
    for k_start in range(0, R, BK):
        if EVEN_R:
            g0_tile = tl.load(g0_ptrs, mask=mask_m[:, None], other=0.0)
            gw_tile = tl.load(gw_ptrs, mask=mask_c[:, None], other=0.0)
        else:
            k_mask = (k_start + offs_k) < R
            g0_tile = tl.load(g0_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
            gw_tile = tl.load(gw_ptrs, mask=mask_c[:, None] & k_mask[None, :], other=0.0)
        gate_acc = tl.dot(g0_tile, tl.trans(gw_tile), gate_acc)
        g0_ptrs += BK
        gw_ptrs += BK
    if HAS_BIAS:
        gb = tl.load(gb_ptr + pid_h * n_cols + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
        gate_acc = gate_acc + gb
    gate = gate_acc.to(x_ptr.dtype.element_ty).to(tl.float32)

    row_idx = rows_m * HV + pid_h
    offsets = row_idx[:, None] * n_cols + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]

    variance = tl.sum(x * x, axis=1) / n_cols
    rstd = tl.rsqrt(variance + eps)
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    out = x * rstd[:, None] * weight * gate_sigmoid

    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)
    if STORE_RSTD:
        tl.store(rstd_ptr + row_idx, rstd, mask=mask_m)


@triton.jit
def chunk_gdn2_fwd_kernel_rmsnorm_gate_lowrank_fp8_tiled(
    x_ptr,
    g0_ptr,
    gw_ptr,
    gb_ptr,
    weight_ptr,
    scale_ptr,
    amax_i32_ptr,
    out_e4m3_row_ptr,
    out_e4m3_col_ptr,
    rstd_ptr,
    M,
    R,
    stride_g0m,
    stride_gwn,
    HV: tl.constexpr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    STORE_COLWISE: tl.constexpr,
    EVEN_R: tl.constexpr,
):
    """Single-pass low-rank gate up-proj + headwise RMSNorm + sigmoid-gate -> Delayed-FP8 E4M3."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rows_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS).to(tl.int64)
    mask_m = rows_m < M
    mask_c = cols < n_cols
    mask = mask_m[:, None] & mask_c[None, :]

    offs_k = tl.arange(0, BK).to(tl.int64)
    g0_ptrs = g0_ptr + rows_m[:, None] * stride_g0m + offs_k[None, :]
    gw_ptrs = gw_ptr + (pid_h * n_cols + cols[:, None]) * stride_gwn + offs_k[None, :]
    gate_acc = tl.zeros((BLOCK_M, BLOCK_COLS), dtype=tl.float32)
    for k_start in range(0, R, BK):
        if EVEN_R:
            g0_tile = tl.load(g0_ptrs, mask=mask_m[:, None], other=0.0)
            gw_tile = tl.load(gw_ptrs, mask=mask_c[:, None], other=0.0)
        else:
            k_mask = (k_start + offs_k) < R
            g0_tile = tl.load(g0_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
            gw_tile = tl.load(gw_ptrs, mask=mask_c[:, None] & k_mask[None, :], other=0.0)
        gate_acc = tl.dot(g0_tile, tl.trans(gw_tile), gate_acc)
        g0_ptrs += BK
        gw_ptrs += BK
    if HAS_BIAS:
        gb = tl.load(gb_ptr + pid_h * n_cols + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
        gate_acc = gate_acc + gb
    gate = gate_acc.to(x_ptr.dtype.element_ty).to(tl.float32)

    row_idx = rows_m * HV + pid_h
    offsets = row_idx[:, None] * n_cols + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    scale = tl.load(scale_ptr).to(tl.float32)

    variance = tl.sum(x * x, axis=1) / n_cols
    rstd = tl.rsqrt(variance + eps)
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    out_bf16 = (x * rstd[:, None] * weight * gate_sigmoid).to(x_ptr.dtype.element_ty)
    out_f = out_bf16.to(tl.float32)

    cta_amax = tl.max(tl.where(mask, tl.abs(out_f), 0.0))
    amax_i32 = cta_amax.to(tl.int32, bitcast=True)
    if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
        tl.atomic_max(amax_i32_ptr, amax_i32)

    yq = tl.clamp(out_f * scale, -448.0, 448.0).to(out_e4m3_row_ptr.dtype.element_ty)
    tl.store(out_e4m3_row_ptr + offsets, yq, mask=mask)
    if STORE_COLWISE:
        col_offsets = (pid_h * n_cols + cols[:, None]) * M + rows_m[None, :]
        tl.store(out_e4m3_col_ptr + col_offsets, tl.trans(yq), mask=mask_c[:, None] & mask_m[None, :])
    if STORE_RSTD:
        tl.store(rstd_ptr + row_idx, rstd, mask=mask_m)


@triton.jit
def chunk_gdn2_fwd_kernel_o_sq_to_rstd(
    sq_ptr,
    rstd_ptr,
    n_rows,
    eps: tl.constexpr,
    V_CONST: tl.constexpr,
    NV: tl.constexpr,
    NV_PAD: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    cols = tl.arange(0, NV_PAD).to(tl.int64)
    mask_r = rows < n_rows
    mask = mask_r[:, None] & (cols[None, :] < NV)
    vals = tl.load(sq_ptr + rows[:, None] * NV + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(vals, axis=1) / V_CONST
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + rows, rstd, mask=mask_r)


@triton.jit(do_not_specialize=['T', 'NT_PARAM'])
def chunk_gated_delta_rule_bwd_kernel_dhu_fused_dv_blockdim64(
    q,
    k,
    w,
    gk_last,
    A,
    dh0,
    dht,
    do,
    dh,
    dv2,
    scale,
    T,
    NT_PARAM,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    GK_IS_LAST_ONLY: tl.constexpr,
):
    """Wave 17 Axis 1: bwd_dhu with fused dv_init = Aqk^T @ do at K<=64 (deletes chunk_kda_bwd_dAv)."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    bos = i_n * T
    NT = NT_PARAM
    boh = i_n * NT

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    do += (bos * HV + i_h).to(tl.int64) * V
    dv2 += (bos * HV + i_h).to(tl.int64) * V
    dh += (boh * HV + i_h).to(tl.int64) * (K * V)
    A += (bos * HV + i_h).to(tl.int64) * BT
    if GK_IS_LAST_ONLY:
        gk_last += (boh * HV + i_h).to(tl.int64) * K
    else:
        gk_last += (bos * HV + i_h).to(tl.int64) * K

    if USE_INITIAL_STATE:
        dh0 += i_nh * (K * V)
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * (K * V)

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_A = tl.arange(0, BT)

    if USE_FINAL_STATE_GRADIENT:
        p_dht1 = dht + o_k1[:, None] * V + o_v[None, :]
        m_dht1 = m_k1[:, None] & m_v[None, :]
        b_dh1 += tl.load(p_dht1, mask=m_dht1, other=0.0)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T

        p_dh1 = dh + i_t_int64 * (HV * K * V) + o_k1[:, None] * V + o_v[None, :]
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        p_dv2 = dv2 + o_t[:, None] * (HV * V) + o_v[None, :]
        p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
        b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)

        p_k = k + o_t[:, None] * (H * K) + o_k1[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if GK_IS_LAST_ONLY:
            b_gk_last1 = tl.load(gk_last + i_t_int64 * (HV * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        else:
            b_gk_last1 = tl.load(gk_last + last_idx.to(tl.int64) * (HV * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)

        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

        # Fused dv_init = Aqk^T @ do (eliminates reading & writing dv_init HBM buffer)
        p_A = A + o_A[:, None] + o_t[None, :] * (HV * BT)
        m_AT = (o_A[:, None] < BT) & m_t[None, :]
        b_A = tl.load(p_A, mask=m_AT, other=0.0)
        m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
        b_A = tl.where(m_A, b_A, 0.0).to(b_do.dtype)
        b_dv += tl.dot(b_A, b_do)

        tl.store(p_dv2, b_dv.to(p_dv2.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        p_w = w + o_k1[:, None] + o_t[None, :] * (HV * K)
        p_q = q + o_k1[:, None] + o_t[None, :] * (H * K)
        b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_dh1 *= exp2(b_gk_last1[:, None])
        b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

    if USE_INITIAL_STATE:
        p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])


@triton.jit(do_not_specialize=['T', 'NT_PARAM', 'P_PARAM'])
def chunk_gated_delta_rule_fwd_kernel_h_o_pre_cp_blockdim64(
    q,
    k,
    v,
    w,
    v_new,
    gk_last,
    h,
    h_init_cp,
    fwd_win_ptr,
    weak_fwd_ptr,
    ht,
    A,
    o_pre,
    o_sq_partial,
    scale,
    T,
    NT_PARAM,
    P_PARAM,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    NV: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_H: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    FUSE_O_PRE: tl.constexpr,
    STORE_O_SQ_PARTIAL: tl.constexpr,
    GK_IS_LAST_ONLY: tl.constexpr,
):
    """Stage 3 Intra-Card CP forward recurrence: P parallel partitions reading CUDA H_init[b, p, hv]."""
    i_v, i_p, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_h = i_nh // HV, i_nh % HV
    bos = i_n * T
    NT = NT_PARAM
    P = P_PARAM
    boh = i_n * NT

    c_start = (i_p * NT) // P
    c_end = ((i_p + 1) * NT) // P

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]

    if FUSE_O_PRE:
        q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
        A += (bos * HV + i_h).to(tl.int64) * BT
        o_pre += (bos * HV + i_h).to(tl.int64) * V
    if STORE_O_SQ_PARTIAL:
        o_sq_partial += (bos * HV + i_h).to(tl.int64) * NV + i_v
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    v += (bos * HV + i_h).to(tl.int64) * V
    w += (bos * HV + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h).to(tl.int64) * V
    if SAVE_H:
        h += (boh * HV + i_h).to(tl.int64) * (K * V)
    if STORE_FINAL_STATE:
        ht += i_nh * (K * V)
    if GK_IS_LAST_ONLY:
        gk_last += (boh * HV + i_h).to(tl.int64) * K
    else:
        gk_last += (bos * HV + i_h).to(tl.int64) * K

    win_len = tl.load(fwd_win_ptr + i_nh.to(tl.int64) * P + i_p).to(tl.int32)
    has_weak = tl.load(weak_fwd_ptr + i_nh.to(tl.int64)).to(tl.int32)
    do_inline_warmup = (i_p > 0) & (win_len > 0) & (has_weak == 0)
    if do_inline_warmup:
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        loop_start = c_start - win_len
    else:
        h_init_base = ((i_n * P + i_p) * HV + i_h).to(tl.int64) * (K * V)
        p_h0 = h_init_cp + h_init_base + o_k1[:, None] * V + o_v[None, :]
        b_h1 = tl.load(p_h0, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        loop_start = c_start

    # Single unified recurrence loop (eliminates dual-loop register & SMEM blowup).
    for i_t in range(loop_start, c_end):
        in_main = i_t >= c_start
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t * BT + o_i
        m_t = o_t < T

        if SAVE_H:
            if in_main:
                p_h1 = h + i_t_int64 * (HV * K * V) + o_k1[:, None] * V + o_v[None, :]
                tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])

        p_w = w + o_t[:, None] * (HV * K) + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_h1_bf = b_h1.to(b_w.dtype)
        b_v_sub = tl.dot(b_w, b_h1_bf)
        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v_fp = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v_sub
        b_v_bf = b_v_fp.to(k.dtype.element_ty)

        if SAVE_NEW_VALUE:
            if in_main:
                p_vn = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
                tl.store(p_vn, b_v_bf, mask=m_t[:, None] & m_v[None, :])

        if FUSE_O_PRE:
            if in_main:
                p_q = q + o_t[:, None] * (H * K) + o_k1[None, :]
                b_q = tl.load(p_q, mask=m_t[:, None] & m_k1[None, :], other=0.0)
                b_o = tl.dot(b_q, b_h1_bf) * scale
                p_A = A + o_t[:, None] * (HV * BT) + o_i[None, :]
                b_A = tl.load(p_A, mask=m_t[:, None] & (o_i[None, :] < BT), other=0.0)
                b_A = tl.where(m_s, b_A, 0.0).to(b_v_bf.dtype)
                b_o += tl.dot(b_A, b_v_bf)
                b_o_cast = b_o.to(o_pre.dtype.element_ty)
                p_o = o_pre + o_t[:, None] * (HV * V) + o_v[None, :]
                tl.store(p_o, b_o_cast, mask=m_t[:, None] & m_v[None, :])
                if STORE_O_SQ_PARTIAL:
                    b_o_f = tl.where(m_t[:, None] & m_v[None, :], b_o_cast.to(tl.float32), 0.0)
                    b_sq = tl.sum(b_o_f * b_o_f, axis=1)
                    tl.store(o_sq_partial + o_t.to(tl.int64) * (HV * NV), b_sq, mask=m_t)

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        if GK_IS_LAST_ONLY:
            b_gk_last1 = tl.load(gk_last + i_t_int64 * (HV * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        else:
            b_gk_last1 = tl.load(gk_last + last_idx.to(tl.int64) * (HV * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        b_h1 *= exp2(b_gk_last1)[:, None]

        p_k = k + o_k1[:, None] + o_t[None, :] * (H * K)
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 += tl.dot(b_k, b_v_bf)

    if STORE_FINAL_STATE and (i_p == P - 1):
        p_ht = ht + o_k1[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])


@triton.jit(do_not_specialize=['T', 'NT_PARAM', 'P_PARAM'])
def chunk_gated_delta_rule_bwd_kernel_dhu_cp_blockdim64(
    q,
    k,
    w,
    gk_last,
    A,
    dv,
    dh0,
    dh_init_cp,
    bwd_win_ptr,
    weak_bwd_ptr,
    do,
    dh,
    dv2,
    scale,
    T,
    NT_PARAM,
    P_PARAM,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    FUSE_DV_INIT: tl.constexpr,
    GK_IS_LAST_ONLY: tl.constexpr,
):
    """Stage 3 Intra-Card CP backward recurrence: P parallel partitions reading CUDA dH_init[b, p, hv]."""
    i_v, i_p, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_h = i_nh // HV, i_nh % HV
    bos = i_n * T
    NT = NT_PARAM
    P = P_PARAM
    boh = i_n * NT

    c_start = (i_p * NT) // P
    c_end = ((i_p + 1) * NT) // P

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_A = tl.arange(0, BT)

    q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    do += (bos * HV + i_h).to(tl.int64) * V
    dv2 += (bos * HV + i_h).to(tl.int64) * V
    dh += (boh * HV + i_h).to(tl.int64) * (K * V)
    if FUSE_DV_INIT:
        A += (bos * HV + i_h).to(tl.int64) * BT
    else:
        dv += (bos * HV + i_h).to(tl.int64) * V
    if GK_IS_LAST_ONLY:
        gk_last += (boh * HV + i_h).to(tl.int64) * K
    else:
        gk_last += (bos * HV + i_h).to(tl.int64) * K

    if USE_INITIAL_STATE:
        dh0 += i_nh * (K * V)

    win_len = tl.load(bwd_win_ptr + i_nh.to(tl.int64) * P + i_p).to(tl.int32)
    has_weak = tl.load(weak_bwd_ptr + i_nh.to(tl.int64)).to(tl.int32)
    do_inline_warmup = (i_p < P - 1) & (win_len > 0) & (has_weak == 0)
    if do_inline_warmup:
        b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
        loop_end = c_end + win_len
    else:
        dh_init_base = ((i_n * P + i_p) * HV + i_h).to(tl.int64) * (K * V)
        p_dh_init = dh_init_cp + dh_init_base + o_k1[:, None] * V + o_v[None, :]
        b_dh1 = tl.load(p_dh_init, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        loop_end = c_end

    # Single unified backward recurrence loop (keeps register count <= 128 for 2 CTAs/SM on sm_89).
    for i_t in range(loop_end - 1, c_start - 1, -1):
        in_main = i_t < c_end
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T

        if in_main:
            p_dh1 = dh + i_t_int64 * (HV * K * V) + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])

        last_idx = tl.minimum((i_t + 1) * BT, T) - 1
        p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
        b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)

        p_k = k + o_t[:, None] * (H * K) + o_k1[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if GK_IS_LAST_ONLY:
            b_gk_last1 = tl.load(gk_last + i_t_int64 * (HV * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        else:
            b_gk_last1 = tl.load(gk_last + last_idx.to(tl.int64) * (HV * K) + o_k1, mask=m_k1, other=0.0).to(tl.float32)

        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
        if FUSE_DV_INIT:
            p_A = A + o_A[:, None] + o_t[None, :] * (HV * BT)
            m_AT = (o_A[:, None] < BT) & m_t[None, :]
            b_A = tl.load(p_A, mask=m_AT, other=0.0)
            m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
            b_A = tl.where(m_A, b_A, 0.0).to(b_do.dtype)
            b_dv += tl.dot(b_A, b_do)
        else:
            p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
            b_dv += tl.load(p_dv, mask=m_t[:, None] & m_v[None, :], other=0.0)

        if in_main:
            p_dv2 = dv2 + o_t[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_dv2, b_dv.to(p_dv2.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        p_w = w + o_k1[:, None] + o_t[None, :] * (HV * K)
        p_q = q + o_k1[:, None] + o_t[None, :] * (H * K)
        b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_dh1 *= exp2(b_gk_last1[:, None])
        b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

    if USE_INITIAL_STATE and (i_p == 0):
        p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])


@dispatch('common')
def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
    gk_is_last_only: bool | None = None,
    cp_cache_slot: list | None = None,
    cp_cache: object | None = None,
    cp_cache_keep_fwd_h_init: bool = True,
    initial_state_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if use_graph:
        raise RuntimeError(
            "speed/overlays/fla chunk_gated_delta_rule_fwd_h does not implement use_graph=True masking."
        )
    B, T, H, K, V, HV = *k.shape, u.shape[-1], u.shape[2]
    BT = chunk_size
    if KDA_DELTA_FWD_D128_WARPS:
        if (BT, K, V) != (64, 128, 128):
            raise ValueError(
                "KDA_DELTA_FWD_D128_WARPS is restricted to chunk64/K128/V128, "
                f"got chunk_size={BT}, K={K}, V={V}."
            )
        if not k.is_cuda or torch.cuda.get_device_capability(k.device) != (12, 0):
            raise RuntimeError("KDA_DELTA_FWD_D128_WARPS is restricted to CUDA capability 12.0.")

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    if gk_is_last_only is None:
        gk_last_only = bool(
            gk is not None and cu_seqlens is None and gk.ndim == 4 and gk.shape[1] == NT and NT < T
        )
    else:
        gk_last_only = bool(gk_is_last_only)
        if gk_last_only and (cu_seqlens is not None or gk is None or gk.ndim != 4 or gk.shape[1] != NT):
            raise RuntimeError(
                f"gk_is_last_only=True requires non-varlen gk of shape (B, NT={NT}, HV, K), got {None if gk is None else tuple(gk.shape)}"
            )
    if gk_last_only:
        _DELTA_H_WAVE17_STATS["fwd_h_gk_last_only_hits"] += 1

    if state_v_first:
        h = k.new_empty(B, NT, HV, V, K)
        final_state = k.new_zeros(N, HV, V, K, dtype=torch.float32) if output_final_state else None
    else:
        h = k.new_empty(B, NT, HV, K, V)
        final_state = k.new_zeros(N, HV, K, V, dtype=torch.float32) if output_final_state else None

    v_new = torch.empty_like(u) if save_new_value else None
    BV_cp = min(32, triton.next_power_of_2(max(16, V)))
    BV_bwd = min(16, triton.next_power_of_2(max(16, V)))

    # P0 Fast-Path: h_only recompute reuses cached h_init/fwd_win/weak_fwd directly
    # and skips CUDA Stage 0-2 prepare_fwd_boundary_states completely.
    if cp_cache is not None and not (
        os.environ.get("GDN2_INTRACARD_CP", "0").strip() == "0"
        and os.environ.get("GDN2_REQUIRE_INTRACARD_CP", "0").strip() == "0"
    ):
        from speed.gdn2.cuda_intracard_cp import (
            CHUNK_SIZE as _CP_CHUNK_SIZE,
            MAX_K_DIM as _CP_MAX_K,
            GDN2IntraCPCache,
            parse_intracard_cp_env,
            record_intracard_cp_stat,
        )
        cfg_cp = parse_intracard_cp_env()
        cache_hit = (
            cfg_cp.enabled
            and cfg_cp.cache_enabled
            and isinstance(cp_cache, GDN2IntraCPCache)
            and k.is_cuda
            and k.dtype == torch.bfloat16
            and gk is not None
            and g is None
            and cu_seqlens is None
            and (not state_v_first)
            and BT == _CP_CHUNK_SIZE
            and 0 < K <= _CP_MAX_K
            and (K % 8 == 0)
            and V > 0
            and (V % 8 == 0)
            and HV >= H
            and (HV % H == 0)
            and (
                not isinstance(cfg_cp.partitions_cfg, int)
                or int(cp_cache.P) == min(cfg_cp.partitions_cfg, NT)
            )
            and cp_cache.is_valid_for_fwd_recompute(
                B=B,
                T=T,
                NT=NT,
                HV=HV,
                K=K,
                V=V,
                device=k.device,
                gk_is_last_only=gk_last_only,
                tau_log2=cfg_cp.tau_log2,
                initial_state=initial_state,
                initial_state_id=initial_state_id,
            )
        )
        if cache_hit:
            P_cp = int(cp_cache.P)
            BV = BV_cp
            NV = triton.cdiv(V, BV)
            dummy_vn = u if v_new is None else v_new
            dummy_ht = h if final_state is None else final_state
            cp_warps = 4 if cfg_cp.stage3_warps is None else int(cfg_cp.stage3_warps)
            cp_stages = 2 if cfg_cp.stage3_stages is None else int(cfg_cp.stage3_stages)
            chunk_gated_delta_rule_fwd_kernel_h_o_pre_cp_blockdim64[(NV, P_cp, N * HV)](
                q=k,
                k=k,
                v=u,
                w=w,
                v_new=dummy_vn,
                gk_last=gk,
                h=h,
                h_init_cp=cp_cache.h_init,
                fwd_win_ptr=cp_cache.fwd_win,
                weak_fwd_ptr=cp_cache.weak_fwd,
                ht=dummy_ht,
                A=k,
                o_pre=u,
                o_sq_partial=gk,
                scale=1.0,
                T=T,
                NT_PARAM=NT,
                P_PARAM=P_cp,
                H=H,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                BV=BV,
                NV=NV,
                STORE_FINAL_STATE=output_final_state,
                SAVE_H=True,
                SAVE_NEW_VALUE=save_new_value,
                FUSE_O_PRE=False,
                STORE_O_SQ_PARTIAL=False,
                GK_IS_LAST_ONLY=gk_last_only,
                num_warps=cp_warps,
                num_stages=cp_stages,
            )
            if cp_cache_slot is not None:
                cp_cache_slot.append(cp_cache)
                record_intracard_cp_stat("cp_cache_outer_replay_hits")
            record_intracard_cp_stat("cp_cache_fwd_recompute_hits")
            _DELTA_H_WAVE17_STATS["intracard_cp_fwd_hits"] += 1
            return h, v_new, final_state
        if cfg_cp.enabled:
            record_intracard_cp_stat("cp_cache_misses")

    want_cp_mode = "train" if cp_cache_slot is not None else "fwd_only"
    use_cp, P_cp, tau_log2, cp_decision, cp_cfg = _maybe_intracard_cp_check(
        tensor=k,
        gk=gk,
        g=g,
        cu_seqlens=cu_seqlens,
        state_v_first=state_v_first,
        chunk_size=BT,
        B=B,
        NT=NT,
        H=H,
        HV=HV,
        K=K,
        V=V,
        tile_v=BV_cp,
        mode=want_cp_mode,
        tile_v_bwd=BV_bwd,
        use_cp_cache=(None if cp_cache_slot is not None else False),
        include_recompute_h=False,
    )
    if use_cp:
        from speed.gdn2.cuda_intracard_cp import prepare_fwd_boundary_states
        cp_cache_enabled = bool(cp_cfg is not None and cp_cfg.cache_enabled)
        emit_cache = (cp_cache_slot is not None) and cp_cache_enabled
        if emit_cache:
            h_init_cp, fwd_win_cp, weak_fwd_cp, created_cache = prepare_fwd_boundary_states(
                k,
                w,
                u,
                gk,
                initial_state,
                P_cp,
                tau_log2,
                gk_last_only,
                skip_strong_in_prepare=True,
                compute_bwd_cache=True,
                return_cache=True,
                decision=cp_decision,
                keep_fwd_h_init_in_cache=bool(cp_cache_keep_fwd_h_init),
                initial_state_id=initial_state_id,
            )
            cp_cache_slot.append(created_cache)
        else:
            h_init_cp, fwd_win_cp, weak_fwd_cp = prepare_fwd_boundary_states(
                k,
                w,
                u,
                gk,
                initial_state,
                P_cp,
                tau_log2,
                gk_last_only,
                skip_strong_in_prepare=True,
                compute_bwd_cache=False,
                return_cache=False,
            )
        BV = BV_cp
        NV = triton.cdiv(V, BV)
        dummy_vn = u if v_new is None else v_new
        dummy_ht = h if final_state is None else final_state
        cp_warps = 4 if (cp_cfg is None or cp_cfg.stage3_warps is None) else int(cp_cfg.stage3_warps)
        cp_stages = 2 if (cp_cfg is None or cp_cfg.stage3_stages is None) else int(cp_cfg.stage3_stages)
        chunk_gated_delta_rule_fwd_kernel_h_o_pre_cp_blockdim64[(NV, P_cp, N * HV)](
            q=k,
            k=k,
            v=u,
            w=w,
            v_new=dummy_vn,
            gk_last=gk,
            h=h,
            h_init_cp=h_init_cp,
            fwd_win_ptr=fwd_win_cp,
            weak_fwd_ptr=weak_fwd_cp,
            ht=dummy_ht,
            A=k,
            o_pre=u,
            o_sq_partial=gk,
            scale=1.0,
            T=T,
            NT_PARAM=NT,
            P_PARAM=P_cp,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=BV,
            NV=NV,
            STORE_FINAL_STATE=output_final_state,
            SAVE_H=True,
            SAVE_NEW_VALUE=save_new_value,
            FUSE_O_PRE=False,
            STORE_O_SQ_PARTIAL=False,
            GK_IS_LAST_ONLY=gk_last_only,
            num_warps=cp_warps,
            num_stages=cp_stages,
        )
        _DELTA_H_WAVE17_STATS["intracard_cp_fwd_hits"] += 1
        return h, v_new, final_state

    # Phase 1 Bug 3 fix: keep legacy 2-warp Blackwell workaround for KDA (K=128),
    # while routing GDN-2 (K<=64, per-channel gk, non-varlen, non-state_v_first) to
    # the race-free 4-warp BV=32 kernel with FUSE_O_PRE=False.
    if (
        IS_NVIDIA_BLACKWELL
        and k.is_cuda
        and K <= 64
        and g is None
        and gk is not None
        and cu_seqlens is None
        and (not state_v_first)
        and HV >= H
        and (HV % H) == 0
    ):
        BV_bw = min(32, triton.next_power_of_2(max(16, V)))
        NV_bw = triton.cdiv(V, BV_bw)
        dummy_vn = u if v_new is None else v_new
        dummy_h0 = h if initial_state is None else initial_state
        dummy_ht = h if final_state is None else final_state
        chunk_gated_delta_rule_fwd_kernel_h_o_pre_blockdim64[(NV_bw, B * HV)](
            q=k,
            k=k,
            v=u,
            w=w,
            v_new=dummy_vn,
            gk_last=gk,
            h=h,
            h0=dummy_h0,
            ht=dummy_ht,
            A=k,
            o_pre=u,
            o_sq_partial=gk,
            scale=1.0,
            T=T,
            NT_PARAM=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=BV_bw,
            NV=NV_bw,
            USE_INITIAL_STATE=(initial_state is not None),
            STORE_FINAL_STATE=output_final_state,
            SAVE_H=True,
            SAVE_NEW_VALUE=save_new_value,
            FUSE_O_PRE=False,
            STORE_O_SQ_PARTIAL=False,
            GK_IS_LAST_ONLY=gk_last_only,
            num_warps=4,
            num_stages=2,
        )
        _DELTA_H_WAVE17_STATS["blackwell_fwd_h_4warp_hits"] += 1
        return h, v_new, final_state

    def grid(meta): return (triton.cdiv(V, meta['BV']), N*HV)
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        GK_IS_LAST_ONLY=gk_last_only,
    )
    return h, v_new, final_state


def chunk_gated_delta_rule_fwd_h_o_pre_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    A: torch.Tensor,
    out_gate: torch.Tensor,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float = 1e-5,
    scale: float = 1.0,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_h: bool = True,
    save_new_value: bool = True,
    store_o_rstd: bool = True,
    store_y: bool = True,
    gk_is_last_only: bool | None = None,
    out_fp8_quantizer: object | None = None,
    out_fp8_need_colwise: bool = False,
    out_fp8_slot: list | None = None,
    out_gate_weight: torch.Tensor | None = None,
    out_gate_bias: torch.Tensor | None = None,
    cp_cache_slot: list | None = None,
    cp_cache: object | None = None,
    cp_cache_keep_fwd_h_init: bool | None = None,
    initial_state_id: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Wave 17 Axis 2: Fused chunk_fwd_h + o_pre + optional tiled RMSNormGate or partial-sq rstd."""
    B, T, H, K, V, HV = *k.shape, u.shape[-1], u.shape[2]
    BT = chunk_size
    if K > 64:
        raise RuntimeError(f"chunk_gated_delta_rule_fwd_h_o_pre_norm requires K<=64, got K={K}")
    NT = triton.cdiv(T, BT)
    if gk_is_last_only is None:
        gk_last_only = bool(gk is not None and gk.ndim == 4 and gk.shape[1] == NT and NT < T)
    else:
        gk_last_only = bool(gk_is_last_only)
        if gk_last_only and (gk is None or gk.ndim != 4 or gk.shape[1] != NT):
            raise RuntimeError(f"Invalid gk_last shape for NT={NT}: {None if gk is None else tuple(gk.shape)}")
    if gk_last_only:
        _DELTA_H_WAVE17_STATS["fwd_h_gk_last_only_hits"] += 1

    want_partial_rstd = bool((not store_y) and store_o_rstd)

    # M4b pure CUDA fused fwd_h + o + RMSNormGated + BF16/FP8 E4M3 check BEFORE allocating dead o_pre.
    from speed.gdn2.cuda_kernels import (
        can_use_cuda_fwd_h_o_rmsnorm,
        parse_gdn2_cuda_env,
        record_gdn2_cuda_fallback,
        record_gdn2_cuda_hit,
        run_cuda_fwd_h_o_rmsnorm,
    )

    _m4b_want_fp8 = bool(store_y and out_fp8_quantizer is not None and out_fp8_slot is not None)
    _m4b_want_bf16 = bool(store_y and not _m4b_want_fp8)
    _m4b_og_full = None
    _m4b_g0 = None
    _m4b_gw = None
    _m4b_gb = None
    if store_y:
        if out_gate_weight is not None:
            _m4b_g0 = out_gate.reshape(-1, out_gate.shape[-1])
            if _m4b_g0.stride(-1) != 1:
                _m4b_g0 = _m4b_g0.contiguous()
            if _m4b_g0.dtype != q.dtype:
                _m4b_g0 = _m4b_g0.to(q.dtype)
            _m4b_gw = (
                out_gate_weight
                if (out_gate_weight.dtype == q.dtype and out_gate_weight.stride(-1) == 1)
                else out_gate_weight.to(q.dtype).contiguous()
            )
            _m4b_gb = (
                None
                if out_gate_bias is None
                else (
                    out_gate_bias
                    if (out_gate_bias.dtype in (torch.float32, q.dtype) and out_gate_bias.is_contiguous())
                    else out_gate_bias.to(q.dtype).contiguous()
                )
            )
        elif out_gate is not None:
            _m4b_og_full = out_gate if (out_gate.dtype == q.dtype and out_gate.stride(-1) == 1) else out_gate.to(q.dtype).contiguous()
    _m4b_nw = None
    if out_norm_weight is not None:
        _m4b_nw = out_norm_weight if (out_norm_weight.dtype in (torch.float32, q.dtype) and out_norm_weight.is_contiguous()) else out_norm_weight.to(q.dtype).contiguous()

    # Check non-CP tensor eligibility first so AutoCP uses tile_v_fwd = V (1 CTA/(p,b,hv)) when M4b runs.
    _m4b_env_cfg = parse_gdn2_cuda_env()
    _m4b_base_ok = False
    _m4b_base_reason = "disabled"
    if _m4b_env_cfg.fwd_h_o_rmsnorm_mode != "0" or _m4b_env_cfg.fwd_h_o_rmsnorm_require:
        _m4b_base_ok, _m4b_base_reason = can_use_cuda_fwd_h_o_rmsnorm(
            q=q,
            k=k,
            w=w,
            u=u,
            gk=gk,
            gk_is_last_only=gk_last_only,
            A=A,
            h0=initial_state,
            norm_weight=_m4b_nw,
            out_gate_full=_m4b_og_full,
            g0=_m4b_g0,
            gw=_m4b_gw,
            gb=_m4b_gb,
            fp8_scale=(out_fp8_quantizer.scale if _m4b_want_fp8 else None),
            num_partitions=1,
            store_bf16_y=_m4b_want_bf16,
            store_fp8=_m4b_want_fp8,
            allow_p1_underfill=True,
        )

    # Use BV=16, W=4, S=2 when saving h/v_new or partial sq (45 KiB SMEM, 2 CTAs/SM, 0 spills);
    # use BV=32, W=4, S=3 on orig_fwd (!save_h and !want_partial_rstd: 86 KiB SMEM, 0 spills, ~506 us).
    if save_h or save_new_value or want_partial_rstd:
        BV = min(16, triton.next_power_of_2(max(16, V)))
        num_warps, num_stages = 4, 2
    else:
        BV = min(32, triton.next_power_of_2(max(16, V)))
        num_warps, num_stages = 4, 3
    NV = triton.cdiv(V, BV)

    _autocp_tile_v_fwd = min(128, max(32, V)) if _m4b_base_ok else BV
    _autocp_tile_v_bwd = (
        min(128, max(16, V))
        if (_m4b_env_cfg.bwd_cp_fused_mode != "0" and K in (32, 64) and V in (32, 64, 96, 128))
        else min(16, triton.next_power_of_2(max(16, V)))
    )

    # Resolve Intra-Card CP (CPCache reuse or Stage 0-2 prepare_fwd) cleanly before M4b vs Triton dispatch.
    _reused_cp_cache = False
    _cp_h_init: torch.Tensor | None = None
    _cp_fwd_win: torch.Tensor | None = None
    _cp_weak_fwd: torch.Tensor | None = None
    P_cp = 1
    use_cp = False
    cp_decision = None
    cp_cfg = None
    if cp_cache is not None and not (
        os.environ.get("GDN2_INTRACARD_CP", "0").strip() == "0"
        and os.environ.get("GDN2_REQUIRE_INTRACARD_CP", "0").strip() == "0"
    ):
        from speed.gdn2.cuda_intracard_cp import (
            CHUNK_SIZE as _CP_CHUNK_SIZE,
            MAX_K_DIM as _CP_MAX_K,
            GDN2IntraCPCache,
            parse_intracard_cp_env,
            record_intracard_cp_stat,
        )
        cfg_cp = parse_intracard_cp_env()
        cache_hit = (
            cfg_cp.enabled
            and cfg_cp.cache_enabled
            and isinstance(cp_cache, GDN2IntraCPCache)
            and k.is_cuda
            and k.dtype == torch.bfloat16
            and gk is not None
            and BT == _CP_CHUNK_SIZE
            and 0 < K <= _CP_MAX_K
            and (K % 8 == 0)
            and V > 0
            and (V % 8 == 0)
            and HV >= H
            and (HV % H == 0)
            and (
                not isinstance(cfg_cp.partitions_cfg, int)
                or int(cp_cache.P) == min(cfg_cp.partitions_cfg, NT)
            )
            and cp_cache.is_valid_for_fwd_recompute(
                B=B,
                T=T,
                NT=NT,
                HV=HV,
                K=K,
                V=V,
                device=k.device,
                gk_is_last_only=gk_last_only,
                tau_log2=cfg_cp.tau_log2,
                initial_state=initial_state,
                initial_state_id=initial_state_id,
            )
        )
        if cache_hit:
            P_cp = int(cp_cache.P)
            cp_cfg = cfg_cp
            _cp_h_init = cp_cache.h_init
            _cp_fwd_win = cp_cache.fwd_win
            _cp_weak_fwd = cp_cache.weak_fwd
            if cp_cache_slot is not None:
                cp_cache_slot.append(cp_cache)
                record_intracard_cp_stat("cp_cache_outer_replay_hits")
            record_intracard_cp_stat("cp_cache_fwd_recompute_hits")
            _DELTA_H_WAVE17_STATS["intracard_cp_fwd_hits"] += 1
            _reused_cp_cache = True
        elif cfg_cp.enabled:
            record_intracard_cp_stat("cp_cache_misses")

    want_cp_mode = "train" if cp_cache_slot is not None else "fwd_only"
    if not _reused_cp_cache:
        use_cp, P_cp, tau_log2, cp_decision, cp_cfg = _maybe_intracard_cp_check(
            tensor=k,
            gk=gk,
            g=None,
            cu_seqlens=None,
            state_v_first=False,
            chunk_size=BT,
            B=B,
            NT=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            tile_v=_autocp_tile_v_fwd,
            mode=want_cp_mode,
            tile_v_bwd=_autocp_tile_v_bwd,
            use_cp_cache=(None if cp_cache_slot is not None else False),
            include_recompute_h=bool(
                cp_cache_slot is not None
                and ((not save_h) or bool(cp_cache_keep_fwd_h_init))
            ),
        )
    if (not _reused_cp_cache) and use_cp:
        from speed.gdn2.cuda_intracard_cp import prepare_fwd_boundary_states
        cp_cache_enabled = bool(cp_cfg is not None and cp_cfg.cache_enabled)
        emit_cache = (cp_cache_slot is not None) and cp_cache_enabled
        keep_h_init = (not save_h) if cp_cache_keep_fwd_h_init is None else bool(cp_cache_keep_fwd_h_init)
        if emit_cache:
            _cp_h_init, _cp_fwd_win, _cp_weak_fwd, created_cache = prepare_fwd_boundary_states(
                k,
                w,
                u,
                gk,
                initial_state,
                P_cp,
                tau_log2,
                gk_last_only,
                skip_strong_in_prepare=True,
                compute_bwd_cache=True,
                return_cache=True,
                decision=cp_decision,
                keep_fwd_h_init_in_cache=keep_h_init,
                initial_state_id=initial_state_id,
                use_v2=True,
            )
            cp_cache_slot.append(created_cache)
        else:
            _cp_h_init, _cp_fwd_win, _cp_weak_fwd = prepare_fwd_boundary_states(
                k,
                w,
                u,
                gk,
                initial_state,
                P_cp,
                tau_log2,
                gk_last_only,
                skip_strong_in_prepare=True,
                compute_bwd_cache=False,
                return_cache=False,
                use_v2=True,
            )
        _DELTA_H_WAVE17_STATS["intracard_cp_fwd_hits"] += 1

    # Dispatch M4b pure CUDA fwd_h_o_rmsnorm (serial P=1 or CP P>=2).
    if _m4b_base_ok:
        _m4b_P = int(P_cp) if (_reused_cp_cache or use_cp) else 1
        _m4b_ok, _m4b_reason = can_use_cuda_fwd_h_o_rmsnorm(
            q=q,
            k=k,
            w=w,
            u=u,
            gk=gk,
            gk_is_last_only=gk_last_only,
            A=A,
            h0=initial_state,
            h_init_cp=_cp_h_init,
            fwd_win_len=_cp_fwd_win,
            head_has_weak_fwd=_cp_weak_fwd,
            norm_weight=_m4b_nw,
            out_gate_full=_m4b_og_full,
            g0=_m4b_g0,
            gw=_m4b_gw,
            gb=_m4b_gb,
            fp8_scale=(out_fp8_quantizer.scale if _m4b_want_fp8 else None),
            num_partitions=_m4b_P,
            store_bf16_y=_m4b_want_bf16,
            store_fp8=_m4b_want_fp8,
        )
        if _m4b_ok:
            try:
                M_fp8 = B * T
                C_fp8 = HV * V
                y_e4m3 = None
                y_e4m3_col = None
                if _m4b_want_fp8:
                    y_e4m3 = torch.empty((M_fp8, C_fp8), device=q.device, dtype=torch.float8_e4m3fn)
                    y_e4m3_col = (
                        torch.empty((C_fp8, M_fp8), device=q.device, dtype=torch.float8_e4m3fn)
                        if out_fp8_need_colwise
                        else None
                    )
                with torch.cuda.device(q.device):
                    (
                        h_cu,
                        vn_cu,
                        ht_cu,
                        o_pre_cu,
                        rstd_cu,
                        bf16_y_cu,
                        fp8_row_cu,
                        fp8_col_cu,
                        _fp8_amax_cu,
                    ) = run_cuda_fwd_h_o_rmsnorm(
                        q=q,
                        k=k,
                        w=w,
                        u=u,
                        gk=gk,
                        gk_is_last_only=gk_last_only,
                        A=A,
                        h0=initial_state,
                        h_init_cp=_cp_h_init,
                        fwd_win_len=_cp_fwd_win,
                        head_has_weak_fwd=_cp_weak_fwd,
                        norm_weight=_m4b_nw,
                        norm_eps=float(out_norm_eps),
                        out_gate_full=_m4b_og_full,
                        g0=_m4b_g0,
                        gw=_m4b_gw,
                        gb=_m4b_gb,
                        fp8_scale=(out_fp8_quantizer.scale if _m4b_want_fp8 else None),
                        fp8_amax_in=(out_fp8_quantizer.amax if _m4b_want_fp8 else None),
                        fp8_out_row_in=y_e4m3,
                        fp8_out_col_in=y_e4m3_col,
                        num_partitions=_m4b_P,
                        scale=scale,
                        save_h=bool(save_h),
                        save_v_new=bool(save_new_value),
                        store_ht=bool(output_final_state),
                        ht_is_fp32=True,
                        save_o_pre=bool(store_o_rstd),
                        store_rstd=bool(store_o_rstd),
                        store_bf16_y=_m4b_want_bf16,
                        store_fp8=_m4b_want_fp8,
                        store_fp8_col=bool(_m4b_want_fp8 and out_fp8_need_colwise),
                    )
                if _m4b_want_fp8:
                    scale_inv = torch.reciprocal(out_fp8_quantizer.scale)
                    out_fp8_slot.append((
                        fp8_row_cu,
                        fp8_col_cu,
                        scale_inv,
                        int(out_fp8_quantizer.scale.data_ptr()),
                        int(out_fp8_quantizer.amax.data_ptr()),
                        M_fp8,
                        C_fp8,
                        bool(out_fp8_need_colwise),
                    ))
                    y_norm = q.new_empty((1,), dtype=q.dtype).expand(B, T, HV, V)
                    record_gdn2_cuda_hit("fwd_h_o_rmsnorm_fp8")
                elif _m4b_want_bf16:
                    y_norm = bf16_y_cu
                    record_gdn2_cuda_hit("fwd_h_o_rmsnorm_bf16")
                else:
                    y_norm = None
                    record_gdn2_cuda_hit("fwd_h_o_rmsnorm_bf16")
                if _m4b_P >= 2:
                    record_gdn2_cuda_hit("fwd_h_o_rmsnorm_cp")
                rstd_ret = None if rstd_cu is None else rstd_cu.view(-1)
                if (not save_h) and (not save_new_value) and store_y and (not store_o_rstd):
                    _DELTA_H_WAVE17_STATS["fwd_h_o_pre_orig_hits"] += 1
                elif save_h and store_o_rstd and (not store_y):
                    _DELTA_H_WAVE17_STATS["fwd_h_o_pre_replay_skip_y_hits"] += 1
                else:
                    _DELTA_H_WAVE17_STATS["fwd_h_o_pre_direct_hits"] += 1
                return h_cu, vn_cu, ht_cu, o_pre_cu, y_norm, rstd_ret
            except Exception as exc:
                if _m4b_env_cfg.fwd_h_o_rmsnorm_require:
                    raise
                record_gdn2_cuda_fallback("fwd_h_o_rmsnorm", f"cuda_exec_failed:{type(exc).__name__}")
        elif _m4b_reason != "disabled" and not _m4b_reason.startswith("disabled_by_env"):
            record_gdn2_cuda_fallback("fwd_h_o_rmsnorm", _m4b_reason)
    elif _m4b_env_cfg.fwd_h_o_rmsnorm_mode != "0" and not _m4b_base_reason.startswith("disabled_by_env"):
        record_gdn2_cuda_fallback("fwd_h_o_rmsnorm", _m4b_base_reason)

    h = k.new_empty(B, NT, HV, K, V) if save_h else None
    v_new = torch.empty_like(u) if save_new_value else None
    final_state = k.new_zeros(B, HV, K, V, dtype=torch.float32) if output_final_state else None
    o_pre = k.new_empty(B, T, HV, V)
    o_sq_partial = torch.empty((B, T, HV, NV), device=k.device, dtype=torch.float32) if want_partial_rstd else None

    dummy_h = o_pre if h is None else h
    dummy_vn = o_pre if v_new is None else v_new
    dummy_ht = o_pre if final_state is None else final_state
    dummy_h0 = o_pre if initial_state is None else initial_state
    dummy_sq = gk if o_sq_partial is None else o_sq_partial

    if _reused_cp_cache:
        cp_warps = num_warps if cp_cfg.stage3_warps is None else int(cp_cfg.stage3_warps)
        cp_stages = 2 if cp_cfg.stage3_stages is None else int(cp_cfg.stage3_stages)
        grid = (NV, P_cp, B * HV)
        chunk_gated_delta_rule_fwd_kernel_h_o_pre_cp_blockdim64[grid](
            q=q,
            k=k,
            v=u,
            w=w,
            v_new=dummy_vn,
            gk_last=gk,
            h=dummy_h,
            h_init_cp=_cp_h_init,
            fwd_win_ptr=_cp_fwd_win,
            weak_fwd_ptr=_cp_weak_fwd,
            ht=dummy_ht,
            A=A,
            o_pre=o_pre,
            o_sq_partial=dummy_sq,
            scale=scale,
            T=T,
            NT_PARAM=NT,
            P_PARAM=P_cp,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=BV,
            NV=NV,
            STORE_FINAL_STATE=output_final_state,
            SAVE_H=save_h,
            SAVE_NEW_VALUE=save_new_value,
            FUSE_O_PRE=True,
            STORE_O_SQ_PARTIAL=want_partial_rstd,
            GK_IS_LAST_ONLY=gk_last_only,
            num_warps=cp_warps,
            num_stages=cp_stages,
        )
    elif use_cp:
        # Keep stages <= 2 by default so BV=32 stays <= 48 KiB SMEM on L40S (sm_89).
        cp_warps = num_warps if (cp_cfg is None or cp_cfg.stage3_warps is None) else int(cp_cfg.stage3_warps)
        cp_stages = 2 if (cp_cfg is None or cp_cfg.stage3_stages is None) else int(cp_cfg.stage3_stages)
        grid = (NV, P_cp, B * HV)
        chunk_gated_delta_rule_fwd_kernel_h_o_pre_cp_blockdim64[grid](
            q=q,
            k=k,
            v=u,
            w=w,
            v_new=dummy_vn,
            gk_last=gk,
            h=dummy_h,
            h_init_cp=_cp_h_init,
            fwd_win_ptr=_cp_fwd_win,
            weak_fwd_ptr=_cp_weak_fwd,
            ht=dummy_ht,
            A=A,
            o_pre=o_pre,
            o_sq_partial=dummy_sq,
            scale=scale,
            T=T,
            NT_PARAM=NT,
            P_PARAM=P_cp,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=BV,
            NV=NV,
            STORE_FINAL_STATE=output_final_state,
            SAVE_H=save_h,
            SAVE_NEW_VALUE=save_new_value,
            FUSE_O_PRE=True,
            STORE_O_SQ_PARTIAL=want_partial_rstd,
            GK_IS_LAST_ONLY=gk_last_only,
            num_warps=cp_warps,
            num_stages=cp_stages,
        )
    elif not _reused_cp_cache:
        grid = (NV, B * HV)
        chunk_gated_delta_rule_fwd_kernel_h_o_pre_blockdim64[grid](
            q=q,
            k=k,
            v=u,
            w=w,
            v_new=dummy_vn,
            gk_last=gk,
            h=dummy_h,
            h0=dummy_h0,
            ht=dummy_ht,
            A=A,
            o_pre=o_pre,
            o_sq_partial=dummy_sq,
            scale=scale,
            T=T,
            NT_PARAM=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=BV,
            NV=NV,
            USE_INITIAL_STATE=(initial_state is not None),
            STORE_FINAL_STATE=output_final_state,
            SAVE_H=save_h,
            SAVE_NEW_VALUE=save_new_value,
            FUSE_O_PRE=True,
            STORE_O_SQ_PARTIAL=want_partial_rstd,
            GK_IS_LAST_ONLY=gk_last_only,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    y_norm = None
    rstd = None
    n_rows = B * T * HV
    if store_y:
        out_norm_w_c = out_norm_weight if out_norm_weight.is_contiguous() else out_norm_weight.contiguous()
        block_cols = triton.next_power_of_2(V)
        if store_o_rstd:
            rstd = torch.empty(n_rows, device=o_pre.device, dtype=torch.float32)
            block_rows, norm_warps = (16 if n_rows >= 16 else 1), 4
            dummy_rstd = rstd
        else:
            block_rows, norm_warps = (32 if n_rows >= 32 else (16 if n_rows >= 16 else 1)), 8
            dummy_rstd = o_pre
        _use_lr_gate = False
        if out_gate_weight is not None:
            g0_2d = out_gate.reshape(-1, out_gate.shape[-1])
            if g0_2d.stride(-1) != 1:
                g0_2d = g0_2d.contiguous()
            if g0_2d.dtype != o_pre.dtype:
                g0_2d = g0_2d.to(o_pre.dtype)
            gw_c = out_gate_weight if (out_gate_weight.dtype == o_pre.dtype and out_gate_weight.stride(-1) == 1) else out_gate_weight.to(o_pre.dtype).contiguous()
            gb_c = None if out_gate_bias is None else (out_gate_bias if (out_gate_bias.dtype == o_pre.dtype and out_gate_bias.is_contiguous()) else out_gate_bias.to(o_pre.dtype).contiguous())
            R_g = int(g0_2d.shape[-1])
            if o_pre.dtype == torch.bfloat16 and R_g >= 16 and (R_g % 16 == 0) and block_cols >= 16:
                _use_lr_gate = True
                # BK=32, BLOCK_M=32, num_stages=2 keeps SMEM ~20 KiB (<=32 KiB) and <=96 regs
                # instead of 168 regs / 49 KiB SMEM / 16.7% occ on SM89/SM120.
                bk_g = 32 if R_g >= 32 else 16
            else:
                out_gate_c = torch.nn.functional.linear(g0_2d, gw_c, gb_c).view(B, T, HV, V)
        else:
            out_gate_c = out_gate if out_gate.is_contiguous() else out_gate.contiguous()
        if out_fp8_quantizer is not None and out_fp8_slot is not None:
            M_fp8 = B * T
            C_fp8 = HV * V
            y_e4m3 = torch.empty((M_fp8, C_fp8), device=o_pre.device, dtype=torch.float8_e4m3fn)
            y_e4m3_col = (
                torch.empty((C_fp8, M_fp8), device=o_pre.device, dtype=torch.float8_e4m3fn)
                if out_fp8_need_colwise
                else None
            )
            scale_inv = torch.reciprocal(out_fp8_quantizer.scale)
            bm_fp8 = (32 if M_fp8 >= 32 else 16) if _use_lr_gate else (64 if M_fp8 >= 64 else (32 if M_fp8 >= 32 else 16))
            if _use_lr_gate:
                chunk_gdn2_fwd_kernel_rmsnorm_gate_lowrank_fp8_tiled[(triton.cdiv(M_fp8, bm_fp8), HV)](
                    x_ptr=o_pre,
                    g0_ptr=g0_2d,
                    gw_ptr=gw_c,
                    gb_ptr=(out_norm_w_c if gb_c is None else gb_c),
                    weight_ptr=out_norm_w_c,
                    scale_ptr=out_fp8_quantizer.scale,
                    amax_i32_ptr=out_fp8_quantizer.amax.view(torch.int32),
                    out_e4m3_row_ptr=y_e4m3,
                    out_e4m3_col_ptr=(y_e4m3 if y_e4m3_col is None else y_e4m3_col),
                    rstd_ptr=dummy_rstd,
                    M=M_fp8,
                    R=R_g,
                    stride_g0m=int(g0_2d.stride(0)),
                    stride_gwn=int(gw_c.stride(0)),
                    HV=HV,
                    n_cols=V,
                    eps=float(out_norm_eps),
                    BLOCK_M=bm_fp8,
                    BLOCK_COLS=block_cols,
                    BK=bk_g,
                    HAS_BIAS=(gb_c is not None),
                    STORE_RSTD=store_o_rstd,
                    STORE_COLWISE=bool(out_fp8_need_colwise),
                    EVEN_R=(R_g % bk_g == 0),
                    num_warps=4,
                    num_stages=2,
                )
            else:
                chunk_gdn2_fwd_kernel_rmsnorm_gate_fp8_tiled[(triton.cdiv(M_fp8, bm_fp8), HV)](
                    x_ptr=o_pre,
                    gate_ptr=out_gate_c,
                    weight_ptr=out_norm_w_c,
                    scale_ptr=out_fp8_quantizer.scale,
                    amax_i32_ptr=out_fp8_quantizer.amax.view(torch.int32),
                    out_e4m3_row_ptr=y_e4m3,
                    out_e4m3_col_ptr=(y_e4m3 if y_e4m3_col is None else y_e4m3_col),
                    rstd_ptr=dummy_rstd,
                    M=M_fp8,
                    HV=HV,
                    n_cols=V,
                    eps=float(out_norm_eps),
                    BLOCK_M=bm_fp8,
                    BLOCK_COLS=block_cols,
                    STORE_RSTD=store_o_rstd,
                    STORE_COLWISE=bool(out_fp8_need_colwise),
                    num_warps=4,
                )
            out_fp8_slot.append((
                y_e4m3,
                y_e4m3_col,
                scale_inv,
                int(out_fp8_quantizer.scale.data_ptr()),
                int(out_fp8_quantizer.amax.data_ptr()),
                M_fp8,
                C_fp8,
                bool(out_fp8_need_colwise),
            ))
            y_norm = o_pre.new_empty((1,), dtype=o_pre.dtype).expand_as(o_pre)
        else:
            y_norm = torch.empty_like(o_pre)
            if _use_lr_gate:
                M_bf = B * T
                bm_bf = 32 if M_bf >= 32 else 16
                chunk_gdn2_fwd_kernel_rmsnorm_gate_lowrank_tiled[(triton.cdiv(M_bf, bm_bf), HV)](
                    x_ptr=o_pre,
                    g0_ptr=g0_2d,
                    gw_ptr=gw_c,
                    gb_ptr=(out_norm_w_c if gb_c is None else gb_c),
                    weight_ptr=out_norm_w_c,
                    out_ptr=y_norm,
                    rstd_ptr=dummy_rstd,
                    M=M_bf,
                    R=R_g,
                    stride_g0m=int(g0_2d.stride(0)),
                    stride_gwn=int(gw_c.stride(0)),
                    HV=HV,
                    n_cols=V,
                    eps=float(out_norm_eps),
                    BLOCK_M=bm_bf,
                    BLOCK_COLS=block_cols,
                    BK=bk_g,
                    HAS_BIAS=(gb_c is not None),
                    STORE_RSTD=store_o_rstd,
                    EVEN_R=(R_g % bk_g == 0),
                    num_warps=4,
                    num_stages=2,
                )
            else:
                chunk_gdn2_fwd_kernel_rmsnorm_gate_tiled[(triton.cdiv(n_rows, block_rows),)](
                    x_ptr=o_pre,
                    gate_ptr=out_gate_c,
                    weight_ptr=out_norm_w_c,
                    out_ptr=y_norm,
                    rstd_ptr=dummy_rstd,
                    n_rows=n_rows,
                    n_cols=V,
                    eps=float(out_norm_eps),
                    BLOCK_ROWS=block_rows,
                    BLOCK_COLS=block_cols,
                    STORE_RSTD=store_o_rstd,
                    num_warps=norm_warps,
                )
    elif store_o_rstd:
        rstd = torch.empty(n_rows, device=o_pre.device, dtype=torch.float32)
        block_rows = 128
        chunk_gdn2_fwd_kernel_o_sq_to_rstd[(triton.cdiv(n_rows, block_rows),)](
            sq_ptr=o_sq_partial,
            rstd_ptr=rstd,
            n_rows=n_rows,
            eps=float(out_norm_eps),
            V_CONST=V,
            NV=NV,
            NV_PAD=triton.next_power_of_2(NV),
            BLOCK_ROWS=block_rows,
            num_warps=4,
        )
        o_sq_partial = None

    if not store_o_rstd:
        # Match chunk_gla_fwd_o_norm_gate contract: do not retain o_pre when rstd is not saved
        # so _CheckpointFrame non-None slot counts remain identical between orig_fwd and replay.
        o_pre = None
        rstd = None

    if (not save_h) and (not save_new_value) and store_y and (not store_o_rstd):
        _DELTA_H_WAVE17_STATS["fwd_h_o_pre_orig_hits"] += 1
    elif save_h and store_o_rstd and (not store_y):
        _DELTA_H_WAVE17_STATS["fwd_h_o_pre_replay_skip_y_hits"] += 1
    else:
        _DELTA_H_WAVE17_STATS["fwd_h_o_pre_direct_hits"] += 1

    return h, v_new, final_state, o_pre, y_norm, rstd


@dispatch('common')
def chunk_gated_delta_rule_bwd_dhu(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor | None,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
    A: torch.Tensor | None = None,
    gk_is_last_only: bool | None = None,
    cp_cache: object | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if use_graph:
        raise RuntimeError(
            "speed/overlays/fla chunk_gated_delta_rule_bwd_dhu does not implement use_graph=True masking."
        )
    B, T, H, K, V, HV = *q.shape, do.shape[-1], do.shape[2]
    # N: the actual number of sequences in the batch with either equal or variable lengths
    BT = chunk_size
    assert K <= 256, "current kernel does not support head dimension being larger than 256."
    if KDA_DELTA_BWD_D128_STAGES:
        if (
            (B, H, K, V, HV, BT) != (1, 20, 128, 128, 20, 64)
            or T not in (16383, 16384)
            or state_v_first
            or cu_seqlens is not None
        ):
            raise RuntimeError(
                "KDA_DELTA_BWD_D128_STAGES is restricted to fixed-length "
                "B1/T16383-or-16384/H20/HV20/K128/V128/chunk64/state_v_first=0; "
                f"got B/T/H/K/V/HV/BT={(B, T, H, K, V, HV, BT)}, "
                f"state_v_first={state_v_first}, "
                f"cu_seqlens={'none' if cu_seqlens is None else tuple(cu_seqlens.shape)}."
            )
        if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (12, 0):
            raise RuntimeError("KDA_DELTA_BWD_D128_STAGES is restricted to CUDA capability 12.0.")

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    if gk_is_last_only is None:
        gk_last_only = bool(
            gk is not None and cu_seqlens is None and gk.ndim == 4 and gk.shape[1] == NT and NT < T
        )
    else:
        gk_last_only = bool(gk_is_last_only)
        if gk_last_only and (cu_seqlens is not None or gk is None or gk.ndim != 4 or gk.shape[1] != NT):
            raise RuntimeError(
                f"gk_is_last_only=True requires non-varlen gk of shape (B, NT={NT}, HV, K), got {None if gk is None else tuple(gk.shape)}"
            )
    if gk_last_only:
        _DELTA_H_WAVE17_STATS["bwd_dhu_gk_last_only_hits"] += 1

    if dv is None and A is None:
        raise ValueError("chunk_gated_delta_rule_bwd_dhu requires either dv or A")

    BV_bwd = min(16, triton.next_power_of_2(max(16, V)))
    use_cp = False
    P_cp = 1
    tau_log2 = -14.426950408889635
    active_cp_cache = None
    bwd_cp_cfg = None

    if cp_cache is not None and not (
        os.environ.get("GDN2_INTRACARD_CP", "0").strip() == "0"
        and os.environ.get("GDN2_REQUIRE_INTRACARD_CP", "0").strip() == "0"
    ):
        from speed.gdn2.cuda_intracard_cp import (
            CHUNK_SIZE as _CP_CHUNK_SIZE,
            MAX_K_DIM as _CP_MAX_K,
            GDN2IntraCPCache,
            parse_intracard_cp_env,
        )
        cfg_cp = parse_intracard_cp_env()
        if (
            cfg_cp.enabled
            and cfg_cp.cache_enabled
            and isinstance(cp_cache, GDN2IntraCPCache)
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and gk is not None
            and g is None
            and cu_seqlens is None
            and (not state_v_first)
            and BT == _CP_CHUNK_SIZE
            and 0 < K <= _CP_MAX_K
            and (K % 8 == 0)
            and V > 0
            and (V % 8 == 0)
            and HV >= H
            and (HV % H == 0)
            and (
                not isinstance(cfg_cp.partitions_cfg, int)
                or int(cp_cache.P) == min(cfg_cp.partitions_cfg, NT)
            )
            and cp_cache.is_valid_for_bwd(
                B=B,
                T=T,
                NT=NT,
                HV=HV,
                K=K,
                device=q.device,
                gk_is_last_only=gk_last_only,
                tau_log2=cfg_cp.tau_log2,
            )
        ):
            use_cp = True
            P_cp = int(cp_cache.P)
            tau_log2 = float(cfg_cp.tau_log2)
            active_cp_cache = cp_cache
            bwd_cp_cfg = cfg_cp

    if not use_cp:
        use_cp, P_cp, tau_log2, _cp_decision, bwd_cp_cfg = _maybe_intracard_cp_check(
            tensor=q,
            gk=gk,
            g=g,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
            chunk_size=BT,
            B=B,
            NT=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            tile_v=BV_bwd,
            mode="bwd_only",
            tile_v_bwd=BV_bwd,
            use_cp_cache=False,
            include_recompute_h=False,
        )
    bwd_cp_warps = 4 if (bwd_cp_cfg is None or bwd_cp_cfg.stage3_warps is None) else int(bwd_cp_cfg.stage3_warps)
    bwd_cp_stages = 2 if (bwd_cp_cfg is None or bwd_cp_cfg.stage3_stages is None) else int(bwd_cp_cfg.stage3_stages)
    eff_scale = float(K ** -0.5) if scale is None else float(scale)

    from speed.gdn2.cuda_kernels import (
        can_use_cuda_bwd_dhu,
        record_gdn2_cuda_fallback,
        record_gdn2_cuda_hit,
        run_cuda_bwd_dhu,
    )
    use_cuda_dhu, cuda_dhu_reason = can_use_cuda_bwd_dhu(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv,
        A=A,
        g=g,
        gk=gk,
        h0=h0,
        dht=dht,
        scale=eff_scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        gk_is_last_only=gk_last_only,
        use_cp=use_cp,
    )
    if use_cuda_dhu:
        dh, dh0, dv2 = run_cuda_bwd_dhu(
            q=q,
            k=k,
            w=w,
            do=do,
            dv=dv,
            A=A,
            gk=gk,
            h0=h0,
            dht=dht,
            scale=eff_scale,
            gk_is_last_only=gk_last_only,
        )
        record_gdn2_cuda_hit("bwd_dhu")
        _DELTA_H_WAVE17_STATS["bwd_dhu_cuda_hits"] += 1
        if dv is None and A is not None:
            _DELTA_H_WAVE17_STATS["bwd_dhu_fused_dv_hits"] += 1
        return dh, dh0, dv2
    if cuda_dhu_reason not in ("disabled", "yielded_to_intracard_cp"):
        record_gdn2_cuda_fallback("bwd_dhu", cuda_dhu_reason)
        _DELTA_H_WAVE17_STATS["bwd_dhu_cuda_fallbacks"] += 1

    if state_v_first:
        dh = q.new_empty(B, NT, HV, V, K)
    else:
        dh = q.new_empty(B, NT, HV, K, V)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None

    if dv is None and A is not None:
        if K > 64 or cu_seqlens is not None or state_v_first or g is not None or gk is None:
            raise RuntimeError(
                "Fused bwd_dhu + dv_init requires K<=64, non-varlen, state_v_first=False, g=None, gk!=None; "
                f"got K={K}, cu_seqlens={cu_seqlens is not None}, state_v_first={state_v_first}, "
                f"g={g is not None}, gk={gk is not None}"
            )
        dv2 = torch.empty_like(do)
        BV = BV_bwd
        dummy_dh0 = do if dh0 is None else dh0
        if use_cp:
            from speed.gdn2.cuda_intracard_cp import prepare_bwd_boundary_states
            dh_init_cp, bwd_win_cp, weak_bwd_cp = prepare_bwd_boundary_states(
                q, k, w, do, None, A, gk, dht, eff_scale, P_cp, tau_log2, gk_last_only,
                skip_strong_in_prepare=True,
                cp_cache=active_cp_cache,
            )
            grid = (triton.cdiv(V, BV), P_cp, N * HV)
            chunk_gated_delta_rule_bwd_kernel_dhu_cp_blockdim64[grid](
                q=q,
                k=k,
                w=w,
                gk_last=gk,
                A=A,
                dv=do,
                dh0=dummy_dh0,
                dh_init_cp=dh_init_cp,
                bwd_win_ptr=bwd_win_cp,
                weak_bwd_ptr=weak_bwd_cp,
                do=do,
                dh=dh,
                dv2=dv2,
                scale=eff_scale,
                T=T,
                NT_PARAM=NT,
                P_PARAM=P_cp,
                H=H,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                BV=BV,
                USE_INITIAL_STATE=(h0 is not None),
                FUSE_DV_INIT=True,
                GK_IS_LAST_ONLY=gk_last_only,
                num_warps=bwd_cp_warps,
                num_stages=bwd_cp_stages,
            )
            _DELTA_H_WAVE17_STATS["intracard_cp_bwd_hits"] += 1
            _DELTA_H_WAVE17_STATS["bwd_dhu_fused_dv_hits"] += 1
            return dh, dh0, dv2

        dummy_dht = do if dht is None else dht
        grid = (triton.cdiv(V, BV), N * HV)
        chunk_gated_delta_rule_bwd_kernel_dhu_fused_dv_blockdim64[grid](
            q=q,
            k=k,
            w=w,
            gk_last=gk,
            A=A,
            dh0=dummy_dh0,
            dht=dummy_dht,
            do=do,
            dh=dh,
            dv2=dv2,
            scale=eff_scale,
            T=T,
            NT_PARAM=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=BV,
            USE_INITIAL_STATE=(h0 is not None),
            USE_FINAL_STATE_GRADIENT=(dht is not None),
            GK_IS_LAST_ONLY=gk_last_only,
            num_warps=4,
            num_stages=2,
        )
        _DELTA_H_WAVE17_STATS["bwd_dhu_fused_dv_hits"] += 1
        return dh, dh0, dv2

    if dv is None:
        raise ValueError("chunk_gated_delta_rule_bwd_dhu requires either dv or A")
    dv2 = torch.empty_like(dv)
    if use_cp:
        from speed.gdn2.cuda_intracard_cp import prepare_bwd_boundary_states
        dh_init_cp, bwd_win_cp, weak_bwd_cp = prepare_bwd_boundary_states(
            q, k, w, do, dv, None, gk, dht, eff_scale, P_cp, tau_log2, gk_last_only,
            skip_strong_in_prepare=True,
            cp_cache=active_cp_cache,
        )
        BV = BV_bwd
        dummy_dh0 = do if dh0 is None else dh0
        grid = (triton.cdiv(V, BV), P_cp, N * HV)
        chunk_gated_delta_rule_bwd_kernel_dhu_cp_blockdim64[grid](
            q=q,
            k=k,
            w=w,
            gk_last=gk,
            A=q,
            dv=dv,
            dh0=dummy_dh0,
            dh_init_cp=dh_init_cp,
            bwd_win_ptr=bwd_win_cp,
            weak_bwd_ptr=weak_bwd_cp,
            do=do,
            dh=dh,
            dv2=dv2,
            scale=eff_scale,
            T=T,
            NT_PARAM=NT,
            P_PARAM=P_cp,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=BV,
            USE_INITIAL_STATE=(h0 is not None),
            FUSE_DV_INIT=False,
            GK_IS_LAST_ONLY=gk_last_only,
            num_warps=bwd_cp_warps,
            num_stages=bwd_cp_stages,
        )
        _DELTA_H_WAVE17_STATS["intracard_cp_bwd_hits"] += 1
        return dh, dh0, dv2

    def grid(meta): return (triton.cdiv(V, meta['BV']), N*HV)
    chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        gk=gk,
        dht=dht,
        dh0=dh0,
        do=do,
        dh=dh,
        dv=dv,
        dv2=dv2,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=eff_scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        GK_IS_LAST_ONLY=gk_last_only,
    )
    return dh, dh0, dv2
