"""Optional bitsandbytes Lion-8bit optimizer backend probe."""

from __future__ import annotations


USE_BNB = False
BNB_IMPORT_ERROR = None
try:
    import bitsandbytes as bnb
    USE_BNB = True
    print("✅ bitsandbytes detected. Lion8bit optimizer is available.")
except Exception as e:
    BNB_IMPORT_ERROR = repr(e)
    print(f"⚠️ bitsandbytes unavailable: {BNB_IMPORT_ERROR}")
