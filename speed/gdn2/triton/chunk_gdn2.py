from __future__ import annotations

import importlib.metadata as importlib_metadata
import inspect
import os

USE_FLA_GDN2 = False
FLA_GDN2_IMPORT_ERROR = None
FLA_GDN2_SUPPORTS_GATE_FUSION = False
FLA_GDN2_SUPPORTS_QK_L2NORM_FUSION = False
FLA_GDN2_RECURRENT_SUPPORTS_GATE_FUSION = False
FLA_GDN2_RECURRENT_SUPPORTS_QK_L2NORM_FUSION = False
FLA_GDN2_RECURRENT_SUPPORTS_SAFE_GATE = False
FLA_GDN2_SUPPORTS_REPLAY_CACHE = False
FLA_GDN2_API_SIGNATURE = "unavailable"
GDN2_REQUIRE_FLA = os.environ.get("GDN2_REQUIRE_FLA", "0") == "1"
GDN2_REQUIRE_GATE_FUSION = os.environ.get("GDN2_REQUIRE_GATE_FUSION", "0") == "1"
GDN2_CHUNK_SIZE = 64

fla_chunk_gdn2 = None
fla_fused_recurrent_gdn2 = None
fla_chunk_gdn2_fwd = None
fla_chunk_gdn2_bwd = None
fla_l2norm_fwd = None
fla_l2norm_bwd = None
checkpoint_replay_entry = None
checkpoint_replay_is_original = None


def _dist_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


FLA_PACKAGE_VERSIONS = {
    "flash-linear-attention": _dist_version("flash-linear-attention"),
    "fla-core": _dist_version("fla-core"),
}


def _has_explicit_kwargs(fn, required: tuple[str, ...]) -> tuple[bool, str]:
    cur, seen, sigs = fn, set(), []
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        try:
            sig = inspect.signature(cur, follow_wrapped=False)
            sigs.append(str(sig))
            if all(name in sig.parameters for name in required):
                return True, str(sig)
        except (TypeError, ValueError) as exc:
            sigs.append(f"<error: {exc!r}>")
        cur = getattr(cur, "__wrapped__", None)
    return False, " -> ".join(sigs) if sigs else "unavailable"


try:
    from fla.ops.gdn2 import chunk_gdn2 as fla_chunk_gdn2
    from fla.ops.gdn2 import fused_recurrent_gdn2 as fla_fused_recurrent_gdn2

    USE_FLA_GDN2 = True
    FLA_GDN2_SUPPORTS_GATE_FUSION, FLA_GDN2_API_SIGNATURE = _has_explicit_kwargs(
        fla_chunk_gdn2, ("use_gate_in_kernel", "safe_gate", "lower_bound")
    )
    FLA_GDN2_SUPPORTS_QK_L2NORM_FUSION, l2_sig = _has_explicit_kwargs(
        fla_chunk_gdn2, ("use_qk_l2norm_in_kernel",)
    )
    if FLA_GDN2_API_SIGNATURE == "unavailable":
        FLA_GDN2_API_SIGNATURE = l2_sig

    FLA_GDN2_RECURRENT_SUPPORTS_GATE_FUSION, _ = _has_explicit_kwargs(
        fla_fused_recurrent_gdn2, ("use_gate_in_kernel", "A_log", "dt_bias", "lower_bound")
    )
    FLA_GDN2_RECURRENT_SUPPORTS_QK_L2NORM_FUSION, _ = _has_explicit_kwargs(
        fla_fused_recurrent_gdn2, ("use_qk_l2norm_in_kernel",)
    )
    FLA_GDN2_RECURRENT_SUPPORTS_SAFE_GATE, _ = _has_explicit_kwargs(
        fla_fused_recurrent_gdn2, ("safe_gate",)
    )

    try:
        from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd as fla_chunk_gdn2_bwd
        from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd as fla_chunk_gdn2_fwd
        from fla.ops.kda.replay_cache import (
            checkpoint_replay_entry,
            checkpoint_replay_is_original,
        )
        try:
            from fla.modules.l2norm import l2norm_bwd as fla_l2norm_bwd
            from fla.modules.l2norm import l2norm_fwd as fla_l2norm_fwd
        except Exception:
            from fla.modules.norm.l2norm import l2norm_bwd as fla_l2norm_bwd
            from fla.modules.norm.l2norm import l2norm_fwd as fla_l2norm_fwd
        FLA_GDN2_SUPPORTS_REPLAY_CACHE = (
            _has_explicit_kwargs(fla_chunk_gdn2_fwd, ("disable_recompute", "w_gate"))[0]
            and _has_explicit_kwargs(fla_chunk_gdn2_bwd, ("disable_recompute", "w_gate"))[0]
        )
    except Exception:
        FLA_GDN2_SUPPORTS_REPLAY_CACHE = False
except Exception as exc:
    USE_FLA_GDN2 = False
    FLA_GDN2_IMPORT_ERROR = repr(exc)

if GDN2_REQUIRE_FLA and not USE_FLA_GDN2:
    raise RuntimeError(f"GDN2_REQUIRE_FLA=1, but fla-core GDN-2 kernels are unavailable: {FLA_GDN2_IMPORT_ERROR}")
if GDN2_REQUIRE_GATE_FUSION and not (USE_FLA_GDN2 and FLA_GDN2_SUPPORTS_GATE_FUSION):
    raise RuntimeError("GDN2_REQUIRE_GATE_FUSION=1, but fla-core chunk_gdn2 lacks use_gate_in_kernel.")
