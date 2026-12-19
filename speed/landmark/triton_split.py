"""Unique-owner exact grouped-softmax VJP. No quadratic global scratch.

Semantic blocks are BLK tokens (last token is a landmark). Query computation
uses QT rows and MUST NOT treat each compute-tile's last row as a landmark.
The caller supplies contiguous Q/K/V/dO and the original forward's L and M.

LANDMARK_SPLIT_TUNING=baseline restores the original launches. The default,
optimized, uses measured SM120 BF16 B1/H20/NQ=NK16384/D64/block64 launches;
all other devices, dtypes and geometries retain the generic launch policy.
"""
from __future__ import annotations
import torch
import os
import re
from contextlib import contextmanager
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _delta_kernel(O, DO, Delta, NQ: tl.constexpr, D: tl.constexpr, QT: tl.constexpr):
        row=tl.program_id(0)*QT+tl.arange(0,QT)
        bh=tl.program_id(1)
        col=tl.arange(0,D)
        offset=(bh*NQ+row[:,None])*D+col[None,:]
        o=tl.load(O+offset).to(tl.float32)
        do=tl.load(DO+offset).to(tl.float32)
        tl.store(Delta+bh*NQ+row,tl.sum(o*do,1))

    @triton.jit
    def _historical_terms(q,k,v,do,m,inv_l,delta,SCALE: tl.constexpr,BLK: tl.constexpr):
        s=tl.dot(q,tl.trans(k),allow_tf32=False)*SCALE
        landmark=tl.arange(0,BLK)==BLK-1
        lm=tl.max(tl.where(landmark[None,:],s,-float('inf')),1)
        s=tl.where(landmark[None,:],-float('inf'),s)
        cond=tl.exp(s-tl.max(s,1)[:,None])
        cond=cond/tl.sum(cond,1)[:,None]
        gate=tl.exp(lm-m)*inv_l
        dp=tl.dot(do,tl.trans(v),allow_tf32=False)
        # <dO, cond @ V> == sum(cond * (dO @ V.T)). Avoid a redundant PV GEMM.
        avg=tl.sum(cond*dp,1)
        p=gate[:,None]*cond
        ds=tl.where(landmark[None,:],gate[:,None]*(avg-delta)[:,None],
                    p*(dp-avg[:,None]))
        return ds,p

    @triton.jit
    def _local_terms(q,k,v,do,m,inv_l,delta,rows,SCALE: tl.constexpr,BLK: tl.constexpr):
        col=tl.arange(0,BLK)
        # rows are offsets within the SEMANTIC block, not within the query tile.
        effective=rows-tl.where(rows==BLK-1,1,0)
        s=tl.dot(q,tl.trans(k),allow_tf32=False)*SCALE
        s=tl.where(effective[:,None]>=col[None,:],s,-float('inf'))
        p=tl.exp(s-m[:,None])*inv_l[:,None]
        dp=tl.dot(do,tl.trans(v),allow_tf32=False)
        return p*(dp-delta[:,None]),p

    @triton.jit
    def _historical_terms_exp2(q, k, v, do, m_log2, inv_l, delta, SCALE_LOG2: tl.constexpr, BLK: tl.constexpr):
        s = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE_LOG2
        landmark = tl.arange(0, BLK) == BLK - 1
        lm = tl.max(tl.where(landmark[None, :], s, -float('inf')), 1)
        s = tl.where(landmark[None, :], -float('inf'), s)
        cond = tl.math.exp2(s - tl.max(s, 1)[:, None])
        cond = cond * (1.0 / tl.sum(cond, 1))[:, None]
        gate = tl.math.exp2(lm - m_log2) * inv_l
        dp = tl.dot(do, tl.trans(v), allow_tf32=False)
        avg = tl.sum(cond * dp, 1)
        p = gate[:, None] * cond
        ds = tl.where(landmark[None, :], gate[:, None] * (avg - delta)[:, None],
                      p * (dp - avg[:, None]))
        return ds, p

    @triton.jit
    def _local_terms_exp2(q, k, v, do, m_log2, inv_l, delta, rows, SCALE_LOG2: tl.constexpr, BLK: tl.constexpr):
        col = tl.arange(0, BLK)
        effective = rows - tl.where(rows == BLK - 1, 1, 0)
        s = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE_LOG2
        s = tl.where(effective[:, None] >= col[None, :], s, -float('inf'))
        p = tl.math.exp2(s - m_log2[:, None]) * inv_l[:, None]
        dp = tl.dot(do, tl.trans(v), allow_tf32=False)
        return p * (dp - delta[:, None]), p

    @triton.jit
    def _dq_kernel(Q,K,V,DO,L,M,Delta,DQ,
                   NQ,NK,D:tl.constexpr,
                   PREFIX,BLK:tl.constexpr,QT:tl.constexpr,SCALE:tl.constexpr):
        tl.static_assert(BLK % QT == 0)
        LOG2E: tl.constexpr = 1.4426950408889634
        SCALE_LOG2: tl.constexpr = SCALE * LOG2E
        # Head-grouped L2 swizzle (<=4 heads per wave) + LPT reverse order (heaviest first)
        num_q = tl.num_programs(0)
        num_bh = tl.num_programs(1)
        group_h = tl.minimum(4, num_bh)
        launch_idx = tl.program_id(1) * num_q + tl.program_id(0)
        group_size = num_q * group_h
        group_id = launch_idx // group_size
        rem = launch_idx - group_id * group_size
        first_bh = group_id * group_h
        cur_group_h = tl.minimum(group_h, num_bh - first_bh)
        bh = first_bh + (rem % cur_group_h)
        rank = rem // cur_group_h
        pid = (num_q - 1) - rank
        rows=pid*QT+tl.arange(0,QT)
        dims=tl.arange(0,D)
        cols=tl.arange(0,BLK)
        is_lm=(cols==BLK-1)[None,:]
        qb=pid*QT//BLK+PREFIX
        bh_nq=bh.to(tl.int64)*NQ
        bh_nk=bh.to(tl.int64)*NK
        q_row_off=(bh_nq+rows[:,None])*D+dims[None,:]
        q=tl.load(Q+q_row_off)
        do=tl.load(DO+q_row_off)
        lse_log2=tl.load(M+bh_nq+rows).to(tl.float32)*LOG2E+tl.math.log2(tl.load(L+bh_nq+rows).to(tl.float32))
        delta=tl.load(Delta+bh_nq+rows).to(tl.float32)
        dq=tl.zeros((QT,D),tl.float32)
        k_base=K+bh_nk*D
        v_base=V+bh_nk*D
        for kb in range(0,qb):
            n_cur=kb*BLK+cols
            k=tl.load(k_base+n_cur[:,None]*D+dims[None,:])
            vt=tl.load(v_base+n_cur[None,:]*D+dims[:,None])
            s=tl.dot(q,tl.trans(k),allow_tf32=False)
            lm=tl.max(tl.where(is_lm,s,-float('inf')),1)*SCALE_LOG2
            s_n=tl.where(is_lm,-float('inf'),s)
            s_m=tl.max(s_n,1)*SCALE_LOG2
            p=tl.math.exp2(s_n*SCALE_LOG2-s_m[:,None])
            gate=tl.math.exp2(lm-lse_log2)
            p=p*(gate/tl.sum(p,1))[:,None]
            dp=tl.dot(do,vt,allow_tf32=False)
            pdp=p*dp
            gate_avg=tl.sum(pdp,1)
            inv_g=tl.where(gate>1.0e-30,1.0/gate,0.0)
            avg=gate_avg*inv_g
            ds=tl.where(is_lm,(gate_avg-gate*delta)[:,None],pdp-p*avg[:,None])
            dq+=tl.dot(ds.to(q.dtype),k,allow_tf32=False)
        n_cur=qb*BLK+cols
        k=tl.load(k_base+n_cur[:,None]*D+dims[None,:])
        vt=tl.load(v_base+n_cur[None,:]*D+dims[:,None])
        loc_r=rows%BLK
        effective=loc_r-tl.where(loc_r==BLK-1,1,0)
        s=tl.dot(q,tl.trans(k),allow_tf32=False)
        s=tl.where(effective[:,None]>=cols[None,:],s,-float('inf'))
        p=tl.math.exp2(s*SCALE_LOG2-lse_log2[:,None])
        dp=tl.dot(do,vt,allow_tf32=False)
        ds=p*(dp-delta[:,None])
        dq+=tl.dot(ds.to(q.dtype),k,allow_tf32=False)
        tl.store(DQ+(bh_nq+rows[:,None])*D+dims[None,:],dq*SCALE)

    @triton.jit
    def _dkdv_kernel(Q,K,V,DO,L,M,Delta,DK,DV,
                     NQ,NK,D:tl.constexpr,
                     PREFIX,BLK:tl.constexpr,QT:tl.constexpr,SCALE:tl.constexpr,
                     HAS_PREFIX:tl.constexpr=False,
                     HOIST_DP:tl.constexpr=False):
        tl.static_assert(BLK % QT == 0)
        LOG2E: tl.constexpr = 1.4426950408889634
        SCALE_LOG2: tl.constexpr = SCALE * LOG2E
        # Head-grouped L2 swizzle keeps active (Q, dO) working set <= 8 MiB in L2
        # while dispatching heaviest kb=0 blocks first within each group.
        num_kb = tl.num_programs(0)
        num_bh = tl.num_programs(1)
        group_h = tl.minimum(4, num_bh)
        launch_idx = tl.program_id(1) * num_kb + tl.program_id(0)
        group_size = num_kb * group_h
        group_id = launch_idx // group_size
        rem = launch_idx - group_id * group_size
        first_bh = group_id * group_h
        cur_group_h = tl.minimum(group_h, num_bh - first_bh)
        bh = first_bh + (rem % cur_group_h)
        kb = rem // cur_group_h
        cols=tl.arange(0,BLK)
        dims=tl.arange(0,D)
        qr=tl.arange(0,QT)
        is_lm=(cols==BLK-1)[None,:]
        bh_nq=bh.to(tl.int64)*NQ
        bh_nk=bh.to(tl.int64)*NK
        n_cur=kb*BLK+cols
        kt=tl.load(K+(bh_nk+n_cur[None,:])*D+dims[:,None])
        vt=tl.load(V+(bh_nk+n_cur[None,:])*D+dims[:,None])
        dk=tl.zeros((BLK,D),tl.float32)
        dv=tl.zeros((BLK,D),tl.float32)
        q_base=Q+bh_nq*D
        do_base=DO+bh_nq*D
        if (not HAS_PREFIX) or (kb >= PREFIX):
            # The query block corresponding to this KV block is local/causal.
            loc_start = ((kb - PREFIX) if HAS_PREFIX else kb) * BLK
            for part in range(0,BLK,QT):
                rows=loc_start+part+qr
                q=tl.load(q_base+rows[:,None]*D+dims[None,:])
                if HOIST_DP:
                    do=tl.load(do_base+rows[:,None]*D+dims[None,:])
                lse_log2=tl.load(M+bh_nq+rows).to(tl.float32)*LOG2E+tl.math.log2(tl.load(L+bh_nq+rows).to(tl.float32))
                if HOIST_DP:
                    delta=tl.load(Delta+bh_nq+rows).to(tl.float32)
                local_r=part+qr
                effective=local_r-tl.where(local_r==BLK-1,1,0)
                s=tl.dot(q,kt,allow_tf32=False)*SCALE_LOG2
                if HOIST_DP:
                    dp=tl.dot(do,vt,allow_tf32=False)
                s=tl.where(effective[:,None]>=cols[None,:],s,-float('inf'))
                p=tl.math.exp2(s-lse_log2[:,None])
                if not HOIST_DP:
                    do=tl.load(do_base+rows[:,None]*D+dims[None,:])
                dv+=tl.dot(tl.trans(p.to(q.dtype)),do,allow_tf32=False)
                if not HOIST_DP:
                    dp=tl.dot(do,vt,allow_tf32=False)
                    delta=tl.load(Delta+bh_nq+rows).to(tl.float32)
                ds=p*(dp-delta[:,None])
                dk+=tl.dot(tl.trans(ds.to(q.dtype)),q,allow_tf32=False)
        # Every strictly later query block treats this block as historical.
        # HOIST_DP=True overlaps do/dp with exp2 and reuses pdp on Triton <=3.6 (REG=220, 0 spills on SM120 / Triton 3.6.0);
        # HOIST_DP=False serializes lifetimes (s -> p -> do -> dv -> dp -> delta -> ds -> dk) as fallback for Triton >=3.7.
        start = tl.maximum(0, (kb - PREFIX + 1) * BLK) if HAS_PREFIX else (kb + 1) * BLK
        for row_start in range(start,NQ,QT):
            rows=row_start+qr
            q=tl.load(q_base+rows[:,None]*D+dims[None,:])
            if HOIST_DP:
                do=tl.load(do_base+rows[:,None]*D+dims[None,:])
            lse_log2=tl.load(M+bh_nq+rows).to(tl.float32)*LOG2E+tl.math.log2(tl.load(L+bh_nq+rows).to(tl.float32))
            if HOIST_DP:
                delta=tl.load(Delta+bh_nq+rows).to(tl.float32)
            s=tl.dot(q,kt,allow_tf32=False)*SCALE_LOG2
            if HOIST_DP:
                dp=tl.dot(do,vt,allow_tf32=False)
            lm=tl.max(tl.where(is_lm,s,-float('inf')),1)
            s=tl.where(is_lm,-float('inf'),s)
            s_m=tl.max(s,1)
            p=tl.math.exp2(s-s_m[:,None])
            gate=tl.math.exp2(lm-lse_log2)
            p=p*(gate/tl.sum(p,1))[:,None]
            if not HOIST_DP:
                do=tl.load(do_base+rows[:,None]*D+dims[None,:])
            dv+=tl.dot(tl.trans(p.to(q.dtype)),do,allow_tf32=False)
            if HOIST_DP:
                pdp=p*dp
                gate_avg=tl.sum(pdp,1)
                inv_g=tl.where(gate>1.0e-30,1.0/gate,0.0)
                avg=gate_avg*inv_g
                ds=tl.where(is_lm,(gate_avg-gate*delta)[:,None],pdp-p*avg[:,None])
            else:
                dp=tl.dot(do,vt,allow_tf32=False)
                gate_avg=tl.sum(p*dp,1)
                inv_g=tl.where(gate>1.0e-30,1.0/gate,0.0)
                avg=gate_avg*inv_g
                delta=tl.load(Delta+bh_nq+rows).to(tl.float32)
                ds=tl.where(is_lm,(gate_avg-gate*delta)[:,None],p*(dp-avg[:,None]))
            dk+=tl.dot(tl.trans(ds.to(q.dtype)),q,allow_tf32=False)
        tl.store(DK+(bh_nk+n_cur[:,None])*D+dims[None,:],(dk*SCALE).to(DK.dtype.element_ty))
        tl.store(DV+(bh_nk+n_cur[:,None])*D+dims[None,:],dv.to(DV.dtype.element_ty))


_NVTX_ENABLED = os.environ.get("NSYS_NVTX", "0") == "1"

@contextmanager
def _backward_range(name):
    if _NVTX_ENABLED:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if _NVTX_ENABLED:
            torch.cuda.nvtx.range_pop()


def split_launch_plan(batch:int,heads:int,nq:int,nk:int,block:int,dim:int)->dict:
    if batch<1 or heads<1 or block not in (32,64,128) or dim not in (16,32,64,128):
        raise ValueError('Unsupported split backward geometry')
    if nq<=0 or nq%block or nk<nq or nk%block:
        raise ValueError('Split backward requires block-aligned queries and KV suffix')
    return {'query_tile':32,'dq_grid':(nq//32,batch*heads),
            'dkdv_grid':(nk//block,batch*heads),'num_warps':4 if dim<=64 else 8,
            'num_stages':1}


def _parse_dkdv_override(spec: str) -> tuple[int, int, int] | None:
    s = (spec or "").strip().lower()
    if s in ("", "auto"):
        return None
    parts = s.split("_")
    if len(parts) != 3:
        raise ValueError(f"MLA_DKDV_CONFIG must be auto or QT_WARPS_STAGES (e.g. 32_4_2), got {spec!r}")
    qt, warps, stages = int(parts[0]), int(parts[1]), int(parts[2])
    if qt not in (32, 64) or warps not in (4, 8) or stages not in (1, 2, 3):
        raise ValueError(f"Invalid MLA_DKDV_CONFIG tuple: {(qt, warps, stages)}")
    return (qt, warps, stages)


def _triton_version_tuple() -> tuple[int, int]:
    """Return runtime (major, minor) Triton version tuple, failing safe to (99, 0)."""
    if triton is None:
        return (99, 0)
    try:
        m = re.match(r"^\s*(\d+)\.(\d+)", str(getattr(triton, "__version__", "")))
        if not m:
            return (99, 0)
        return (int(m.group(1)), int(m.group(2)))
    except Exception:
        return (99, 0)


def _cuda_major(device: torch.device | None) -> int:
    if device is None or getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.get_device_capability(device)[0])


def _resolve_dkdv_default_cfg(
    device: torch.device | None,
    *,
    cc_major: int | None = None,
    triton_version: tuple[int, int] | None = None,
) -> tuple[int, int, int]:
    override = _parse_dkdv_override(os.environ.get("MLA_DKDV_CONFIG", "auto"))
    if override is not None:
        cfg = override
    else:
        major = _cuda_major(device) if cc_major is None else int(cc_major)
        tver = _triton_version_tuple() if triton_version is None else (int(triton_version[0]), int(triton_version[1]))
        # On pinned Triton 3.6.0 (and <=3.6), QT=64 W=4 S=2 eliminates the 2x
        # warp-replicated HMMA bug on QT=32 (warpsPerCTA=[4,1], M=32 < 4*16=64:
        # 96 vs 64 HMMA/iter -> 1.48x faster dKdV, ~96 ms/step E2E gain on RTX 5090;
        # paired with HOIST_DP=True -> REG=220 / STACK=0B / 0 spills). Only Triton >= 3.7
        # (e.g. 3.9 nightly) regresses to 42-56 spills at QT=64.
        if major >= 8 and tver <= (3, 6):
            cfg = (64, 4, 2)
        else:
            cfg = (32, 4, 2)
    req_raw = os.environ.get("MLA_REQUIRE_DKDV_QT64", "0").strip().lower()
    if req_raw not in ("0", "1"):
        raise ValueError(f"MLA_REQUIRE_DKDV_QT64 must be 0|1, got {req_raw!r}")
    if req_raw == "1" and cfg[0] != 64:
        raise RuntimeError(
            f"MLA_REQUIRE_DKDV_QT64=1 but resolved dKdV config is QT={cfg[0]} W={cfg[1]} S={cfg[2]} "
            f"(MLA_DKDV_CONFIG={os.environ.get('MLA_DKDV_CONFIG', 'auto')!r}, triton={triton_version or _triton_version_tuple()})"
        )
    return cfg


def _resolve_dkdv_hoist_dp(
    device: torch.device | None,
    qt: int,
    *,
    cc_major: int | None = None,
    triton_version: tuple[int, int] | None = None,
) -> bool:
    raw = os.environ.get("MLA_DKDV_HOIST_DP", "auto").strip().lower()
    if raw in ("1", "true"):
        return int(qt) == 64
    if raw in ("0", "false"):
        return False
    if raw != "auto":
        raise ValueError(f"MLA_DKDV_HOIST_DP must be auto|0|1, got {raw!r}")
    major = _cuda_major(device) if cc_major is None else int(cc_major)
    tver = _triton_version_tuple() if triton_version is None else (int(triton_version[0]), int(triton_version[1]))
    # Empirical RTX 5090 (sm_120a, pinned Triton 3.6.0) cuobjdump + isolated probe:
    # HOIST_DP=True gives REG=220, STACK=0B, 0 spills (~4.7% faster dKdV, ~9.7 ms/step E2E),
    # whereas HOIST_DP=False hits REG=255, STACK=16B, 4 spills.
    return int(qt) == 64 and major >= 8 and tver <= (3, 6)


def _split_launch_configs(q,k,v,out,do,block_size):
    """Return independent (query tile, warps, stages) for dQ and dK/dV.

    Wave 4-P0: use num_warps=4 on BLK=64, D=64 so all 64 columns reside in one
    warp (zero cross-warp SMEM barriers on the 4 per-iteration row reductions,
    higher CTA/SM occupancy, and 0 register spills).
    """
    mode = os.environ.get('LANDMARK_SPLIT_TUNING', 'optimized')
    if mode not in ('baseline', 'optimized'):
        raise ValueError('LANDMARK_SPLIT_TUNING must be baseline or optimized')
    baseline = (32, 4 if q.shape[-1] < 64 else 8, 1)
    if (mode == 'optimized' and block_size == 64 and q.is_cuda
            and q.shape[-1] == 64 and q.shape[2] >= 64 and q.shape[2] % 64 == 0
            and k.shape[:2] == q.shape[:2] and k.shape[3] == 64
            and k.shape[2] >= q.shape[2] and k.shape[2] % 64 == 0
            and v.shape == k.shape
            and out.shape == q.shape and do.shape == q.shape
            and q.dtype in (torch.float16, torch.bfloat16)
            and all(x.dtype == q.dtype
                    and x.device == q.device and x.is_contiguous()
                    for x in (q,k,v,out,do))
            and torch.cuda.get_device_capability(q.device)[0] >= 8):
        cap_major = torch.cuda.get_device_capability(q.device)[0]
        dq_cfg = (64, 4, 3 if cap_major >= 8 else 1)
        dkdv_cfg = _resolve_dkdv_default_cfg(q.device)
        return dq_cfg, dkdv_cfg
    return baseline, baseline


def split_backward(q,k,v,out,do,l,m,*,block_size:int,scale:float,return_delta:bool=False):
    if triton is None:
        raise RuntimeError('Triton is required; no reference fallback for split backward')
    b,h,nq,d=q.shape
    nk=k.shape[2]
    plan=split_launch_plan(b,h,nq,nk,block_size,d)
    dq_config, dkdv_config = _split_launch_configs(q,k,v,out,do,block_size)
    dq,dk,dv=torch.empty_like(q),torch.empty_like(k),torch.empty_like(v)
    delta=torch.empty_like(l)
    with _backward_range('LANDMARK/BWD/DELTA'):
        _delta_kernel[plan['dq_grid']](out,do,delta,nq,d,32,num_warps=4,num_stages=1)
    meta=dict(NQ=nq,NK=nk,D=d,PREFIX=(nk-nq)//block_size,BLK=block_size,SCALE=scale)
    with _backward_range('LANDMARK/BWD/DQ'):
        qt, warps, stages = dq_config
        _dq_kernel[(nq//qt,b*h)](q,k,v,do,l,m,delta,dq,QT=qt,
                                num_warps=warps,num_stages=stages,**meta)
    with _backward_range('LANDMARK/BWD/DKDV'):
        qt, warps, stages = dkdv_config
        hoist_dp = _resolve_dkdv_hoist_dp(q.device, qt)
        _dkdv_kernel[plan['dkdv_grid']](q,k,v,do,l,m,delta,dk,dv,QT=qt,
                                       HAS_PREFIX=(nk > nq),
                                       HOIST_DP=hoist_dp,
                                       num_warps=warps,num_stages=stages,**meta)
    if return_delta:
        return dq,dk,dv,delta
    return dq,dk,dv
