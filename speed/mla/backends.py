from __future__ import annotations

import os
from typing import Any

# ===========================================================================
# Optional FlashAttention backend for periodic Native MLA layers
# ===========================================================================
USE_FLASH_ATTN: bool = False
FLASH_ATTN_IMPORT_ERROR: str | None = None
FLASH_ATTN_PACKAGE_SOURCE: str = "unavailable"
FLASH_ATTN_EXTENSION_SOURCE: str = "unavailable"
FLASH_ATTN_REQUIRE_SM120_TUNE: bool = (
    os.environ.get("FLASH_ATTN_REQUIRE_SM120_TUNE", "0") == "1"
)
FLASH_ATTN_SM120_REQUIRED_MARKER: str = os.environ.get(
    "FLASH_ATTN_SM120_REQUIRED_MARKER",
    "flash-attn-2.8.3-sm120-tune-overlay",
).strip()
FLASH_ATTN_SM120_FWD_CONFIG: str = os.environ.get(
    "FLASH_ATTN_SM120_FWD64_CONFIG", ""
).strip()
FLASH_ATTN_SM120_BWD_CONFIG: str = os.environ.get(
    "FLASH_ATTN_SM120_BWD64_CONFIG", ""
).strip()
flash_attn_func: Any = None

try:
    import flash_attn
    import flash_attn_2_cuda
    from flash_attn import flash_attn_func as _flash_attn_func

    FLASH_ATTN_PACKAGE_SOURCE = os.path.realpath(flash_attn.__file__)
    FLASH_ATTN_EXTENSION_SOURCE = os.path.realpath(flash_attn_2_cuda.__file__)
    if FLASH_ATTN_REQUIRE_SM120_TUNE:
        if not FLASH_ATTN_SM120_REQUIRED_MARKER:
            raise RuntimeError(
                "FLASH_ATTN_SM120_REQUIRED_MARKER cannot be empty in strict mode"
            )
        if FLASH_ATTN_SM120_REQUIRED_MARKER not in FLASH_ATTN_EXTENSION_SOURCE:
            raise RuntimeError(
                "Strict SM120 FlashAttention overlay was requested, but the loaded extension does not "
                f"contain marker {FLASH_ATTN_SM120_REQUIRED_MARKER!r}: {FLASH_ATTN_EXTENSION_SOURCE}"
            )
        expected_fwd = "m64n64"
        expected_bwd = "m128n64_qreg"
        if (
            FLASH_ATTN_SM120_FWD_CONFIG != expected_fwd
            or FLASH_ATTN_SM120_BWD_CONFIG != expected_bwd
        ):
            raise RuntimeError(
                "Strict SM120 FlashAttention requires the validated launch pair "
                f"{expected_fwd}/{expected_bwd}; got "
                f"{FLASH_ATTN_SM120_FWD_CONFIG or '<unset>'}/{FLASH_ATTN_SM120_BWD_CONFIG or '<unset>'}"
            )
    flash_attn_func = _flash_attn_func
    USE_FLASH_ATTN = True
    print(
        "✅ flash-attn detected. Native MLA layers can use flash_attn_func. "
        f"package={FLASH_ATTN_PACKAGE_SOURCE} | extension={FLASH_ATTN_EXTENSION_SOURCE} | "
        f"sm120_pair={FLASH_ATTN_SM120_FWD_CONFIG or 'upstream'}/"
        f"{FLASH_ATTN_SM120_BWD_CONFIG or 'upstream'} | strict={FLASH_ATTN_REQUIRE_SM120_TUNE}"
    )
except Exception as _exc:
    flash_attn_func = None
    USE_FLASH_ATTN = False
    FLASH_ATTN_IMPORT_ERROR = repr(_exc)
    print(
        f"⚠️ flash-attn unavailable: {FLASH_ATTN_IMPORT_ERROR}. "
        "Native MLA will use SDPA fallback when allowed."
    )
