# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Licensed under the MIT license in the repository root.
"""Qualified SM120 KDA intra backward; control layout only.
The failed L1/gather experiment was removed. Arithmetic order, native
reduction rounding, FP32 dots and phase barrier are preserved.
Validated geometry: B1, T16383/16384, H20, D128, chunk64.
"""
import os
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
_NATIVE_LAYOUT = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
_MMA_LAYOUT = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8])

@gluon.jit
def exp2(x):
    return gl.exp2(x.to(gl.float32))

@gluon.jit
def _dot_add(a, b, acc, LAYOUT: gl.constexpr):
    a = gl.convert_layout(a, gl.DotOperandLayout(0, _MMA_LAYOUT, 2))
    b = gl.convert_layout(b, gl.DotOperandLayout(1, _MMA_LAYOUT, 2))
    acc = gl.convert_layout(acc, _MMA_LAYOUT)
    return gl.convert_layout(mma_v2(a, b, acc, input_precision='tf32'), LAYOUT)

@gluon.jit(do_not_specialize=['B', 'T'])
def chunk_kda_bwd_kernel_intra(q, k, g, beta, dAqk, dAkk, dq, dq2, dk, dk2, dg, dg2, db, B, T, H: gl.constexpr, HV: gl.constexpr, K: gl.constexpr, BT: gl.constexpr, BC: gl.constexpr, BK: gl.constexpr, NC: gl.constexpr, LAYOUT: gl.constexpr, REDUCE_LAYOUT: gl.constexpr):
    i_kc, i_t, i_bh = (gl.program_id(0), gl.program_id(1).to(gl.int64), gl.program_id(2))
    i_b, i_hv = (i_bh // HV, i_bh % HV)
    i_h = i_hv // (HV // H)
    i_k, i_i = (i_kc // NC, i_kc % NC)
    all = B * T
    bos, eos = (i_b * T, i_b * T + T)
    T = eos - bos
    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return
    o_k = i_k * BK + gl.arange(0, BK, layout=gl.SliceLayout(0, LAYOUT))
    m_k = o_k < K
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    dAqk += (bos * HV + i_hv) * BT
    dAkk += (bos * HV + i_hv) * BT
    dq += (bos * HV + i_hv) * K
    dq2 += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    dg2 += (bos * HV + i_hv) * K
    db += (i_k * all + bos) * HV + i_hv
    o_i = gl.arange(0, BC, layout=gl.SliceLayout(1, LAYOUT))
    o_c = i_ti + o_i
    m_c = o_c < T
    m_ck = m_c[:, None] & m_k[None, :]
    o_a = gl.arange(0, BC, layout=gl.SliceLayout(0, LAYOUT))
    m_dAf = m_c[:, None] & (o_a[None, :] < BT)
    p_g = g + o_c[:, None] * (HV * K) + o_k[None, :]
    b_g = gl.load(p_g, mask=m_ck, other=0.0).to(gl.float32)
    p_b = beta + o_c * HV
    b_b = gl.load(p_b, mask=m_c, other=0.0)
    b_dq2 = gl.zeros([BC, BK], dtype=gl.float32, layout=LAYOUT)
    b_dk2 = gl.zeros([BC, BK], dtype=gl.float32, layout=LAYOUT)
    if i_i > 0:
        p_gn = g + i_ti * HV * K + o_k
        b_gn = gl.load(p_gn, mask=m_k, other=0).to(gl.float32)[None, :]
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            m_jk = (o_j < T)[:, None] & m_k[None, :]
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (HV * K) + o_k[None, :]
            p_dAqk = dAqk + o_c[:, None] * (HV * BT) + (i_j * BC + o_a)[None, :]
            p_dAkk = dAkk + o_c[:, None] * (HV * BT) + (i_j * BC + o_a)[None, :]
            b_k = gl.load(p_k, mask=m_jk, other=0.0)
            b_gk = gl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_k * exp2(b_gn - b_gk)
            b_dAqk = gl.load(p_dAqk, mask=m_dAf, other=0.0)
            b_dAkk = gl.load(p_dAkk, mask=m_dAf, other=0.0)
            b_dq2 = _dot_add(b_dAqk, b_kg, b_dq2, LAYOUT)
            b_dk2 = _dot_add(b_dAkk, b_kg, b_dk2, LAYOUT)
        b_gqn = exp2(b_g - b_gn)
        b_dq2 *= b_gqn
        b_dk2 *= b_gqn
    o_i = gl.arange(0, BC, layout=gl.SliceLayout(1, LAYOUT))
    m_dA = i_ti + o_i < T
    o_dA = (i_ti + o_i) * HV * BT + i_i * BC
    p_kj = k + i_ti * H * K + o_k
    p_gkj = g + i_ti * HV * K + o_k
    p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H * K) + o_k[None, :]
    b_q = gl.load(p_q, mask=m_ck, other=0.0)
    b_k = gl.load(p_k, mask=m_ck, other=0.0)
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        b_dAqk = gl.load(dAqk + o_dA + j, mask=m_dA, other=0)
        b_dAkk = gl.load(dAkk + o_dA + j, mask=m_dA, other=0)
        b_kj = gl.load(p_kj, mask=m_k, other=0).to(gl.float32)
        b_gkj = gl.load(p_gkj, mask=m_k, other=0).to(gl.float32)
        m_i = o_i[:, None] >= j
        b_gqk = exp2(b_g - b_gkj[None, :])
        b_dq2 += gl.where(m_i, b_dAqk[:, None] * b_kj[None, :] * b_gqk, 0.0)
        b_dk2 += gl.where(m_i, b_dAkk[:, None] * b_kj[None, :] * b_gqk, 0.0)
        p_kj += H * K
        p_gkj += HV * K
    b_db_product = gl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;', constraints='=f,f,f', args=[b_dk2, b_k.to(gl.float32)], dtype=gl.float32, is_pure=True, pack=1)
    b_db = gl.sum(gl.convert_layout(b_db_product, REDUCE_LAYOUT), 1)
    b_db = gl.convert_layout(b_db, gl.SliceLayout(1, LAYOUT))
    b_dk2 *= b_b[:, None]
    p_dq = dq + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (HV * K) + o_k[None, :]
    p_db = db + o_c * HV
    b_dg2 = b_q * b_dq2
    b_dq2 = b_dq2 + gl.load(p_dq, mask=m_ck, other=0.0)
    gl.store(p_dq2, b_dq2.to(p_dq2.dtype.element_ty), mask=m_ck)
    gl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_c)
    gl.barrier()
    b_dkt = gl.zeros([BC, BK], dtype=gl.float32, layout=LAYOUT)
    NC = min(NC, gl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        p_gn = g + (min(i_ti + BC, T) - 1) * HV * K + o_k
        b_gn = gl.load(p_gn, mask=m_k, other=0).to(gl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            o_ja = i_t * BT + i_j * BC + o_a
            m_dAj = (o_i[:, None] < BT) & (o_ja < T)[None, :]
            p_q = q + o_j[:, None] * (H * K) + o_k[None, :]
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (HV * K) + o_k[None, :]
            p_b = beta + o_j * HV
            p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_ja[None, :] * (HV * BT)
            p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_ja[None, :] * (HV * BT)
            b_b = gl.load(p_b, mask=m_j, other=0.0)
            b_q = gl.load(p_q, mask=m_jk, other=0.0)
            b_kb = gl.load(p_k, mask=m_jk, other=0.0) * b_b[:, None]
            b_gk = gl.load(p_gk, mask=m_jk, other=0.0).to(gl.float32)
            b_dAqk = gl.load(p_dAqk, mask=m_dAj, other=0.0)
            b_dAkk = gl.load(p_dAkk, mask=m_dAj, other=0.0)
            b_gkn = exp2(b_gk - b_gn)
            b_qg = b_q * gl.where(m_j[:, None], b_gkn, 0)
            b_kbg = b_kb * gl.where(m_j[:, None], b_gkn, 0)
            b_dkt = _dot_add(b_dAqk, b_qg, b_dkt, LAYOUT)
            b_dkt = _dot_add(b_dAkk, b_kbg, b_dkt, LAYOUT)
        b_dkt *= exp2(b_gn - b_g)
    o_dA = i_ti * HV * BT + i_i * BC + o_i
    p_qj = q + i_ti * H * K + o_k
    p_kj = k + i_ti * H * K + o_k
    p_gkj = g + i_ti * HV * K + o_k
    p_bj = beta + i_ti * HV
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        b_dAqk = gl.load(dAqk + o_dA + j * HV * BT)
        b_dAkk = gl.load(dAkk + o_dA + j * HV * BT)
        b_qj = gl.load(p_qj, mask=m_k, other=0).to(gl.float32)
        b_kbj = gl.load(p_kj, mask=m_k, other=0).to(gl.float32) * gl.load(p_bj)
        b_gkj = gl.load(p_gkj, mask=m_k, other=0).to(gl.float32)
        m_i = o_i[:, None] <= j
        b_gkq = exp2(b_gkj[None, :] - b_g)
        b_dkt += gl.where(m_i, b_dAqk[:, None] * b_qj[None, :] * b_gkq, 0.0)
        b_dkt += gl.where(m_i, b_dAkk[:, None] * b_kbj[None, :] * b_gkq, 0.0)
        p_qj += H * K
        p_kj += H * K
        p_gkj += HV * K
        p_bj += HV
    p_dk = dk + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dg2 = dg2 + o_c[:, None] * (HV * K) + o_k[None, :]
    b_dg2 += (b_dk2 - b_dkt) * b_k + gl.load(p_dg, mask=m_ck, other=0.0)
    b_dk2 += gl.load(p_dk, mask=m_ck, other=0.0)
    b_dk2 += b_dkt
    gl.store(p_dk2, b_dk2.to(p_dk2.dtype.element_ty), mask=m_ck)
    gl.store(p_dg2, b_dg2.to(p_dg2.dtype.element_ty), mask=m_ck)

def chunk_kda_bwd_intra(q: torch.Tensor, k: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, dAqk: torch.Tensor, dAkk: torch.Tensor, dq: torch.Tensor, dk: torch.Tensor, db: torch.Tensor, dg: torch.Tensor, cu_seqlens: torch.LongTensor | None=None, chunk_indices: torch.LongTensor | None=None, chunk_size: int=64, safe_gate: bool=False):
    """Native-compatible entry point, restricted to the measured RTX 5090 case."""
    if not (k.ndim == 4 and k.shape[0] == 1 and (k.shape[1] in (16383, 16384)) and (tuple(k.shape[2:]) == (20, 128)) and (g.shape == k.shape) and (chunk_size == 64) and (cu_seqlens is None) and (chunk_indices is None) and (not safe_gate)):
        raise ValueError('Production Gluon intra requires B1/T16383-or-16384/H20/HV20/K128, chunk64, non-varlen, safe_gate=False')
    if not k.is_cuda or torch.cuda.get_device_capability(k.device) != (12, 0):
        raise RuntimeError('Production Gluon intra requires CUDA capability 12.0')
    if os.environ.get('FLA_USE_FAST_OPS', '0') == '1':
        raise ValueError('Production Gluon intra requires native FLA_USE_FAST_OPS=0')
    if os.environ.get('KDA_INTRA_BWD_D128_BK', '0') != '64':
        raise ValueError('Set KDA_INTRA_BWD_D128_BK=64 to match the native comparison')
    mode = os.environ.get('KDA_INTRA_GLUON_MODE', 'control')
    if mode != 'control':
        raise ValueError('Only the qualified control layout is supported')
    B, T, H, K = k.shape
    HV, BT, BC, BK = (20, 64, 16, 64)
    shapes = {'q': (q, k.shape), 'g': (g, k.shape), 'dq': (dq, k.shape), 'dk': (dk, k.shape), 'dg': (dg, k.shape), 'beta': (beta, (B, T, HV)), 'db': (db, (B, T, HV)), 'dAqk': (dAqk, (B, T, HV, BT)), 'dAkk': (dAkk, (B, T, HV, BT))}
    for name, (value, expected) in shapes.items():
        if value.shape != expected or not value.is_contiguous() or value.device != k.device:
            raise ValueError(f'{name} must be contiguous, shape {tuple(expected)}, on {k.device}')
    if not k.is_contiguous():
        raise ValueError('k must be contiguous')
    if dAqk.dtype != torch.float32 or dAkk.dtype != torch.float32:
        raise ValueError('Production Gluon intra requires FP32 dAqk/dAkk')
    if g.dtype != torch.float32:
        raise ValueError('Production Gluon intra requires FP32 g')
    NC, NK, NT = (BT // BC, K // BK, triton.cdiv(T, BT))
    dq2 = torch.empty_like(dq)
    dk2 = torch.empty_like(dk)
    db2 = beta.new_empty(NK, *beta.shape, dtype=torch.float)
    dg2 = torch.empty_like(dg, dtype=torch.float)
    chunk_kda_bwd_kernel_intra[NK * NC, NT, B * HV](q=q, k=k, g=g, beta=beta, dAqk=dAqk, dAkk=dAkk, dq=dq, dq2=dq2, dk=dk, dk2=dk2, dg=dg, dg2=dg2, db=db2, B=B, T=T, H=H, HV=HV, K=K, BT=BT, BC=BC, BK=BK, NC=NC, LAYOUT=_NATIVE_LAYOUT, REDUCE_LAYOUT=_NATIVE_LAYOUT, num_warps=4, num_stages=2)
    return (dq2, dk2, db2.sum(0).add_(db), dg2)
