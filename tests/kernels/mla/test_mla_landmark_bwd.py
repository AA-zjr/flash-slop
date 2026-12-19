"""Direct numerical parity tests for BSHD Landmark MLA fwd / dQ / dKdV Triton kernels."""

from __future__ import annotations

import math

import pytest
import torch

from tests.helpers import assert_parity, require_cuda, require_triton


def _reference_landmark_attention_fp32(
    q_bshd: torch.Tensor,
    k_bhtd: torch.Tensor,
    v_bshd: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 PyTorch reference for local BLK=64 Landmark Attention (no remote blocks)."""
    B, T, H, D = q_bshd.shape
    BLK = 64
    assert T % BLK == 0
    num_blk = T // BLK

    qf = q_bshd.permute(0, 2, 1, 3).float()  # [B, H, T, D]
    kf = k_bhtd.float()                      # [B, H, T, D]
    vf = v_bshd.permute(0, 2, 1, 3).float()  # [B, H, T, D]

    outs = []
    lses = []
    idx = torch.arange(BLK, device=q_bshd.device)
    eff_row = idx - (idx == (BLK - 1)).long()
    diag_mask = eff_row[:, None] >= idx[None, :]  # [BLK, BLK]

    for start_m in range(num_blk):
        q_blk = qf[:, :, start_m * BLK : (start_m + 1) * BLK, :]  # [B, H, BLK, D]
        log_masses = []
        block_outs = []

        # Historical blocks 0 .. start_m - 1
        for kb in range(start_m):
            k_blk = kf[:, :, kb * BLK : (kb + 1) * BLK, :]
            v_blk = vf[:, :, kb * BLK : (kb + 1) * BLK, :]
            qk = torch.matmul(q_blk, k_blk.transpose(-1, -2)) * scale  # [B, H, BLK, BLK]
            lm_score = qk[..., -1:]                                     # [B, H, BLK, 1]
            norm_p = torch.softmax(qk[..., :-1], dim=-1)                # [B, H, BLK, BLK-1]
            blk_val = torch.matmul(norm_p, v_blk[:, :, :-1, :])         # [B, H, BLK, D]
            log_masses.append(lm_score)
            block_outs.append(blk_val)

        # Diagonal causal block
        k_diag = kf[:, :, start_m * BLK : (start_m + 1) * BLK, :]
        v_diag = vf[:, :, start_m * BLK : (start_m + 1) * BLK, :]
        qk_diag = torch.matmul(q_blk, k_diag.transpose(-1, -2)) * scale
        qk_diag = qk_diag.masked_fill(~diag_mask[None, None, :, :], float("-inf"))

        # Combine log-masses from historical landmarks and diagonal tokens
        all_scores = torch.cat(log_masses + [qk_diag], dim=-1) if log_masses else qk_diag
        lse_ln = torch.logsumexp(all_scores, dim=-1)  # [B, H, BLK]
        weights = torch.exp(all_scores - lse_ln.unsqueeze(-1))

        acc = torch.zeros_like(q_blk)
        for bi, blk_val in enumerate(block_outs):
            acc = acc + weights[..., bi : bi + 1] * blk_val
        diag_w = weights[..., len(block_outs) :]
        acc = acc + torch.matmul(diag_w, v_diag)

        outs.append(acc)
        lses.append(lse_ln / math.log(2.0))

    out_bhtd = torch.cat(outs, dim=2)
    lse_log2 = torch.cat(lses, dim=2).reshape(B * H, T)
    return out_bhtd.permute(0, 2, 1, 3).contiguous(), lse_log2


@pytest.mark.cpu
@pytest.mark.unit
def test_mla_landmark_fp32_reference_matches_factorized_oracle_cpu() -> None:
    """Verify local FP32 test reference matches canonical landmark_attention_factorized on multi-block T."""
    from speed.landmark.reference import landmark_attention_factorized

    torch.manual_seed(2801)
    B, T, H, D = 2, 128, 4, 64
    scale = 1.0 / math.sqrt(D)
    q_bshd = torch.randn((B, T, H, D), dtype=torch.float32) * 0.4
    k_bhtd = torch.randn((B, H, T, D), dtype=torch.float32) * 0.4
    v_bshd = torch.randn((B, T, H, D), dtype=torch.float32) * 0.4

    out_local, lse_log2 = _reference_landmark_attention_fp32(q_bshd, k_bhtd, v_bshd, scale=scale)
    out_oracle = landmark_attention_factorized(
        q_bshd.permute(0, 2, 1, 3), k_bhtd, v_bshd.permute(0, 2, 1, 3), block_size=64, scale=scale
    ).permute(0, 2, 1, 3)

    assert tuple(lse_log2.shape) == (B * H, T)
    assert torch.isfinite(lse_log2).all()
    assert_parity(out_local, out_oracle, atol=1e-5, rtol=1e-5, min_cos=0.999999, dtype="fp32", name="lm_ref_oracle")


@pytest.mark.gpu
@pytest.mark.parametrize("seq_len", [128, 256])
def test_mla_landmark_bshd_fwd_dq_dkdv_parity(seq_len: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _mla_landmark_bshd_{fwd,dq,dkdv}_kernel against independent FP32 PyTorch autograd reference."""
    device = require_cuda()
    require_triton()

    from speed.mla.fused_pipeline import (
        _run_mla_attention_bwd,
        _run_mla_attention_fwd,
        get_mla_pipeline_stats,
    )

    monkeypatch.delenv("MLA_DKDV_CONFIG", raising=False)
    monkeypatch.delenv("MLA_DKDV_HOIST_DP", raising=False)
    monkeypatch.setenv("MLA_REQUIRE_DKDV_QT64", "1")
    get_mla_pipeline_stats(reset=True)

    # Poison CUDA allocator scratch before launching kernels to catch uninitialized memory reads
    poison = torch.full((4, 1024, 1024), float("nan"), device=device, dtype=torch.float32)
    del poison

    torch.manual_seed(2800 + seq_len)
    B, T, H, R, D = 2, seq_len, 4, 64, 64
    L_phys = 2 * R + 16 + H
    scale = 1.0 / math.sqrt(D)
    dtype = torch.bfloat16

    q_bshd = (torch.randn((B, T, H, D), device=device) * 0.4).to(dtype)
    kv_bshd = (torch.randn((B, T, H, 112), device=device) * 0.4).to(dtype)
    qkv_latent = (torch.randn((B * T, L_phys), device=device) * 0.4).to(dtype)
    do_bshd = (torch.randn((B, T, H, D), device=device) * 0.4).to(dtype)

    # Run Triton forward
    out_tl, lse_tl, k_bhtd = _run_mla_attention_fwd(
        q_bshd, kv_bshd, qkv_latent, None, None, None,
        H=H, R=R, L_phys=L_phys, scale=scale, has_remote=False, top_m=0, slim_act=False,
    )
    assert k_bhtd is not None

    # Compute delta = sum(do * out, dim=-1) in BHTD [B*H, T]
    do_bhtd = do_bshd.permute(0, 2, 1, 3).contiguous()
    delta_buf = (do_bshd.float() * out_tl.float()).sum(dim=-1).permute(0, 2, 1).reshape(B * H, T).contiguous()

    # Run Triton backward (dQ + dKdV)
    dq_tl, dkv_tl, dkr_partial_tl = _run_mla_attention_bwd(
        q_bshd, kv_bshd, qkv_latent, k_bhtd, do_bhtd, lse_tl, delta_buf, None, None, None,
        H=H, R=R, L_phys=L_phys, scale=scale, has_remote=False, top_m=0,
    )

    stats = get_mla_pipeline_stats()
    assert stats["dkdv_qt64_hits"] >= 1, f"Expected QT=64 fast path hit on pinned Triton 3.6.0, got {stats}"
    assert stats["dkdv_hoist_dp_hits"] >= 1, f"Expected HOIST_DP=True fast path hit on pinned Triton 3.6.0, got {stats}"
    assert stats["fallback_hits"] == 0, f"Unexpected MLA fallback: {stats}"

    # Independent FP32 PyTorch reference autograd
    q_ref = q_bshd.detach().float().requires_grad_(True)
    k_nope_ref = kv_bshd[..., :48].detach().float().requires_grad_(True)
    v_ref = kv_bshd[..., 48:112].detach().float().requires_grad_(True)
    k_rope_shared = qkv_latent[:, 2 * R : 2 * R + 16].view(B, T, 1, 16).detach().float().requires_grad_(True)
    k_full_bhtd = torch.cat([k_nope_ref, k_rope_shared.expand(B, T, H, 16)], dim=-1).permute(0, 2, 1, 3)

    out_ref, lse_ref = _reference_landmark_attention_fp32(q_ref, k_full_bhtd, v_ref, scale=scale)
    out_ref.backward(do_bshd.float())

    assert_parity(out_tl, out_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"mla_lm.T{T}.out")
    assert_parity(lse_tl, lse_ref, atol=2e-2, rtol=2e-2, min_cos=0.9999, dtype="fp32", name=f"mla_lm.T{T}.lse")
    assert_parity(dq_tl, q_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.998, name=f"mla_lm.T{T}.dq")
    assert_parity(dkv_tl[..., :48], k_nope_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.998, name=f"mla_lm.T{T}.dk_nope")
    assert_parity(dkv_tl[..., 48:112], v_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.998, name=f"mla_lm.T{T}.dv")
    # dkr_partial is [B, H, T, 16]; summing across H gives grad wrt shared k_rope [B, T, 16]
    dkr_sum = dkr_partial_tl.float().sum(dim=1)
    assert_parity(dkr_sum, k_rope_shared.grad.squeeze(2), atol=4e-2, rtol=4e-2, min_cos=0.997, name=f"mla_lm.T{T}.dk_rope")
