"""SM120 (RTX 5090) NVFP4 GEMM operator family — **RETIRED, parked**.

Kept for reference only. The project went back to BF16 for GEMMs; the live
compute mainline is ``train.bf16_gemm``, and ``train.model.block`` never
referenced this package. Do not wire it back into the skeleton without an
explicit decision.

The only remaining importers are two unwired modules in
``train.optimizations`` that read two FP4 environment flags
(``_R26_RECOMPUTE_KDA_O_INPUT``, ``_R28_MLA_MLP_OUTER_CHECKPOINT``), so deleting
this package would break them.

One module per layer of the stack, named after the inlined module it came from
in the former monolithic ``train.py``::

    quant.py            SM120NVFP4Buffers + quantize_sm120_nvfp4 (CUDA extension adapter)
    policy.py           SM120FP4Policy, quantizer selection, prefetch/wgrad streams, _gemm
    trunk_fp4_mlp.py    fused RMSNorm->FC1->SiLU->FP4 Triton producer + custom backward
    kda_qkv_fp4.py      NVFP4 KDA qkv projection
    kda_o_fp4.py        NVFP4 KDA output projection (retains quantized input)
    release_adapter.py  fail-closed install + verification onto a frozen model
    slot_resume.py      lazy per-slot restore of delayed-amax / SR state after resume
    training_state.py   capture / stage of FP4 runtime state across a checkpoint

Import order is acyclic: ``quant`` -> ``policy`` -> the three operator modules ->
``release_adapter`` -> ``training_state``. ``slot_resume`` sits below the
operators (they call it from inside their custom backwards) and resolves its
Release-class references at call time.

Nothing in this package is imported by any ``native`` reference implementation;
``train.model.block`` builds either the pure-PyTorch ``RMSNorm +
Sequential(Linear, SiLU, Linear)`` reference or the fused BF16 MLP from
``train.bf16_gemm``.
"""

from .release_adapter import (
    SM120ReleaseKDAOFP4Linear,
    SM120ReleaseKDAQKVFP4Linear,
    SM120ReleaseTrunkFP4MLP,
    audit_and_invalidate_sm120_fp4_weight_caches,
    audit_r20_mlp_checkpoint_state,
    build_sm120_trunk_fp4_mlp,
    install_sm120_kda_o_fp4,
    install_sm120_kda_qkv_fp4,
    materialize_sm120_fp4_accumulated_grads,
    prefetch_sm120_fp4_weight_caches,
    reset_sm120_fp4_accumulated_grads,
    restore_sm120_fp4_capture_state,
    snapshot_sm120_fp4_capture_state,
    verify_sm120_fp4_workspace_topology,
    verify_sm120_fp4_workspace_topology_once,
    verify_sm120_kda_o_fp4_model,
    verify_sm120_kda_qkv_fp4_model,
    verify_sm120_trunk_fp4_model,
)
from .training_state import (
    capture_sm120_fp4_training_state,
    stage_sm120_fp4_training_state,
)

__all__ = [
    "SM120ReleaseTrunkFP4MLP",
    "SM120ReleaseKDAQKVFP4Linear",
    "SM120ReleaseKDAOFP4Linear",
    "build_sm120_trunk_fp4_mlp",
    "install_sm120_kda_qkv_fp4",
    "install_sm120_kda_o_fp4",
    "verify_sm120_kda_qkv_fp4_model",
    "verify_sm120_kda_o_fp4_model",
    "verify_sm120_trunk_fp4_model",
    "verify_sm120_fp4_workspace_topology",
    "verify_sm120_fp4_workspace_topology_once",
    "audit_r20_mlp_checkpoint_state",
    "prefetch_sm120_fp4_weight_caches",
    "audit_and_invalidate_sm120_fp4_weight_caches",
    "materialize_sm120_fp4_accumulated_grads",
    "reset_sm120_fp4_accumulated_grads",
    "snapshot_sm120_fp4_capture_state",
    "restore_sm120_fp4_capture_state",
    "capture_sm120_fp4_training_state",
    "stage_sm120_fp4_training_state",
]
