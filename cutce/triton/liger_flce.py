"""Liger fused-linear cross entropy backend — optimization layer.

Moved verbatim from the former monolithic ``train.py``.
"""

from __future__ import annotations

USE_LIGER_FLCE = False
LIGER_FLCE_IMPORT_ERROR = None
try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    USE_LIGER_FLCE = True
    print("✅ Liger FusedLinearCrossEntropyLoss detected.")
except Exception as e:
    LigerFusedLinearCrossEntropyLoss = None
    LIGER_FLCE_IMPORT_ERROR = repr(e)
    print(f"⚠️ Liger FusedLinearCrossEntropyLoss unavailable: {LIGER_FLCE_IMPORT_ERROR}")


def build_liger_flce_loss(ignore_index=-1):
    if not USE_LIGER_FLCE:
        return None
    # Liger versions differ slightly across releases. Try the most useful init first.
    for kwargs in (
        {"ignore_index": ignore_index, "reduction": "mean"},
        {"ignore_index": ignore_index},
        {},
    ):
        try:
            return LigerFusedLinearCrossEntropyLoss(**kwargs)
        except TypeError:
            continue
    return None
