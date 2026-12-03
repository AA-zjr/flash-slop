"""FLA chunk-KDA backend probe — optimization for ``train.kda.native``.

Moved verbatim from the former monolithic ``train.py`` ("Optional Flash Linear
Attention KDA backend"), minus the R20 exact-memo router install, which is
deferred to a later phase.

``chunk_kda`` is the production KDA operator: a chunked delta-rule kernel that
replaces the O(T) eager recurrence in ``train.kda.native``. This module probes
the installed fla-core for the explicit capabilities the recipe depends on
(in-kernel gate/beta fusion, ``disable_recompute``, precomputed Q/K reciprocal
norms) and verifies the project-local SM120 kernel overlay actually owns the
launch policy, so a site-packages reinstall cannot silently change it.

Nothing here raises on a missing fla-core: ``USE_FLA_KDA`` stays False and the
caller falls back to the eager recurrent reference.
"""

from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import inspect
import logging
import os


USE_FLA_KDA = False
FLA_KDA_IMPORT_ERROR = None
FLA_KDA_SUPPORTS_GATE_BETA_FUSION = False
FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE = False
FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM = False
FLA_KDA_API_SIGNATURE = "unavailable"
FLA_KDA_TILELANG_AVAILABLE = False
FLA_KDA_TILELANG_ERROR = None
FLA_DELTA_FORCE_BV_ACTIVE = None
FLA_DELTA_SOURCE = None
FLA_RTX5090_POLICY_ACTIVE = False
FLA_RTX5090_POLICY_ID = None
FLA_EXPECTED_VERSION = os.environ.get("FLA_REQUIRE_VERSION", "").strip()
KDA_REQUIRE_FLA = os.environ.get("KDA_REQUIRE_FLA", "0") == "1"
KDA_REQUIRE_GATE_BETA_FUSION = os.environ.get("KDA_REQUIRE_GATE_BETA_FUSION", "0") == "1"
KDA_REQUIRE_DISABLE_RECOMPUTE = os.environ.get("KDA_REQUIRE_DISABLE_RECOMPUTE", "0") == "1"
KDA_REQUIRE_DELTA_BV16 = os.environ.get("KDA_REQUIRE_DELTA_BV16", "0") == "1"
KDA_REQUIRE_RTX5090_POLICY = os.environ.get("KDA_REQUIRE_RTX5090_POLICY", "0") == "1"
FLA_REQUIRE_TILELANG = os.environ.get("FLA_REQUIRE_TILELANG", "0") == "1"
FLA_BACKEND_DISPATCH_DISABLED = os.environ.get("FLA_DISABLE_BACKEND_DISPATCH", "0") == "1"
FLA_TILELANG_ENABLED = os.environ.get("FLA_TILELANG", "1") != "0"
FLA_USE_TMA_ENABLED = os.environ.get("FLA_USE_TMA", "0") == "1"

if os.environ.get("FLA_BACKEND_LOG", "1") == "1":
    _fla_backend_logger = logging.getLogger("fla.ops.backends")
    _fla_backend_logger.setLevel(logging.INFO)
    if not _fla_backend_logger.handlers:
        _fla_backend_handler = logging.StreamHandler()
        _fla_backend_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        _fla_backend_logger.addHandler(_fla_backend_handler)
    _fla_backend_logger.propagate = False


def _distribution_version(name):
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


FLA_PACKAGE_VERSIONS = {
    "flash-linear-attention": _distribution_version("flash-linear-attention"),
    "fla-core": _distribution_version("fla-core"),
    "tilelang": _distribution_version("tilelang"),
}


def _probe_explicit_callable_keywords(fn, required_names):
    """Walk wrappers and require explicit API names rather than accepting **kwargs."""
    current = fn
    seen = set()
    observed = []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        try:
            signature = inspect.signature(current, follow_wrapped=False)
            observed.append(str(signature))
            parameters = signature.parameters
            if all(name in parameters for name in required_names):
                return True, str(signature)
        except (TypeError, ValueError) as exc:
            observed.append(f"<signature error: {exc!r}>")
        current = getattr(current, "__wrapped__", None)
    return False, " -> ".join(observed) if observed else "unavailable"


try:
    from fla.ops.kda import chunk_kda as fla_chunk_kda, fused_recurrent_kda as fla_fused_recurrent_kda
    _fla_delta_module = importlib.import_module("fla.ops.common.chunk_delta_h")
    _fla_chunk_bwd_module = importlib.import_module("fla.ops.kda.chunk_bwd")
    _fla_wy_fast_module = importlib.import_module("fla.ops.kda.wy_fast")
    FLA_DELTA_FORCE_BV_ACTIVE = getattr(_fla_delta_module, "KDA_DELTA_FORCE_BV", None)
    FLA_DELTA_SOURCE = inspect.getsourcefile(_fla_delta_module)

    # R24's package must own every KDA file whose launch policy is part of the
    # production contract.  This prevents a reinstall of fla-core from silently
    # switching us back to site-packages implementations.
    _kda_overlay_root = os.path.realpath(os.environ.get("KDA_D128_OVERLAY", ""))
    _policy_modules = (_fla_delta_module, _fla_chunk_bwd_module, _fla_wy_fast_module)
    _policy_sources = {
        module.__name__: os.path.realpath(inspect.getsourcefile(module) or "")
        for module in _policy_modules
    }
    if not _kda_overlay_root or any(
        not source.startswith(_kda_overlay_root + os.sep)
        for source in _policy_sources.values()
    ):
        raise RuntimeError(
            "R24 KDA overlay resolution failed; project-local modules were not imported: "
            f"overlay={_kda_overlay_root!r}, sources={_policy_sources}"
        )

    # The recurrence and chunk-bwd kernels retain the fixed SM120 policy.  The
    # historical WY source file was not present in the delivered directory, so R24
    # uses an exact-source-verified FLA-0.5.1 WY bridge and keeps its autotuner.
    # This is intentionally *not* mislabeled as a static kernel.
    _static_modules = (_fla_delta_module, _fla_chunk_bwd_module)
    _static_ids = {getattr(module, "RTX5090_STATIC_TUNING_ID", None) for module in _static_modules}
    _wy_policy_active = bool(getattr(_fla_wy_fast_module, "KDA_RTX5090_WY_POLICY_ACTIVE", False))
    _wy_policy_id = getattr(_fla_wy_fast_module, "RTX5090_WY_POLICY_ID", None)
    FLA_RTX5090_POLICY_ACTIVE = (
        all(bool(getattr(module, "KDA_RTX5090_STATIC", False)) for module in _static_modules)
        and len(_static_ids) == 1
        and None not in _static_ids
        and _wy_policy_active
        and bool(_wy_policy_id)
    )
    if FLA_RTX5090_POLICY_ACTIVE:
        FLA_RTX5090_POLICY_ID = f"{next(iter(_static_ids))}+{_wy_policy_id}"
    USE_FLA_KDA = True
    FLA_KDA_SUPPORTS_GATE_BETA_FUSION, FLA_KDA_API_SIGNATURE = _probe_explicit_callable_keywords(
        fla_chunk_kda,
        ("use_gate_in_kernel", "use_beta_sigmoid_in_kernel"),
    )
    FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE, _disable_recompute_signature = _probe_explicit_callable_keywords(
        fla_chunk_kda,
        ("disable_recompute",),
    )
    FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM, _precomputed_qk_norm_signature = _probe_explicit_callable_keywords(
        fla_chunk_kda,
        ("q_rstd_precomputed", "k_rstd_precomputed"),
    )
    if FLA_KDA_API_SIGNATURE == "unavailable":
        FLA_KDA_API_SIGNATURE = _disable_recompute_signature
    try:
        from fla.ops.kda.backends.tilelang import KDATileLangBackend
        FLA_KDA_TILELANG_AVAILABLE = bool(KDATileLangBackend.is_available())
    except Exception as e:
        FLA_KDA_TILELANG_ERROR = repr(e)

    if FLA_KDA_SUPPORTS_GATE_BETA_FUSION:
        print("fla-core KDA gate/beta in-kernel fusion API detected.")
    else:
        print("fla-core KDA gate/beta in-kernel fusion API unavailable. Precomputing gate/beta in PyTorch.")
    print(f"fla-core KDA disable_recompute support={FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE}.")
    print("✅ fla-core KDA kernels detected. Kimi Delta Attention will use chunk_kda/fused_recurrent_kda.")
except Exception as e:
    USE_FLA_KDA = False
    FLA_KDA_IMPORT_ERROR = repr(e)
    print(f"⚠️ fla-core KDA kernels unavailable: {FLA_KDA_IMPORT_ERROR}. Falling back to exact eager recurrent KDA.")

if KDA_REQUIRE_DELTA_BV16 and FLA_DELTA_FORCE_BV_ACTIVE != 16:
    raise RuntimeError(
        "KDA_REQUIRE_DELTA_BV16=1, but the hash-verified FLA delta-state patch "
        f"is not active (observed BV={FLA_DELTA_FORCE_BV_ACTIVE!r}, source={FLA_DELTA_SOURCE!r})"
    )
if KDA_REQUIRE_RTX5090_POLICY and not FLA_RTX5090_POLICY_ACTIVE:
    raise RuntimeError(
        "KDA_REQUIRE_RTX5090_POLICY=1, but the R24 SM120 KDA policy set is not active "
        "(delta/chunk fixed-static + verified FLA-0.5.1 WY autotune); "
        f"policy={FLA_RTX5090_POLICY_ID!r}"
    )

print(
    "FLA runtime: "
    f"flash-linear-attention={FLA_PACKAGE_VERSIONS['flash-linear-attention']} | "
    f"fla-core={FLA_PACKAGE_VERSIONS['fla-core']} | "
    f"tilelang={FLA_PACKAGE_VERSIONS['tilelang']} | "
    f"chunk_kda_signature={FLA_KDA_API_SIGNATURE}"
)
print(
    "FLA controls: "
    f"FLA_DISABLE_BACKEND_DISPATCH={int(FLA_BACKEND_DISPATCH_DISABLED)} | "
    f"FLA_TILELANG={int(FLA_TILELANG_ENABLED)} | "
    f"tilelang_backend_available={FLA_KDA_TILELANG_AVAILABLE} | "
    f"FLA_USE_TMA={int(FLA_USE_TMA_ENABLED)} | "
    f"delta_force_bv={FLA_DELTA_FORCE_BV_ACTIVE} | "
    f"rtx5090_policy={FLA_RTX5090_POLICY_ACTIVE}:{FLA_RTX5090_POLICY_ID} | "
    f"delta_source={FLA_DELTA_SOURCE}"
)


_FLA_TILELANG_DISPATCH_ASSERTED = False


def assert_fla_tilelang_dispatch_once():
    """Fail closed when TileLang was required but KDA backward used another backend."""
    global _FLA_TILELANG_DISPATCH_ASSERTED
    if _FLA_TILELANG_DISPATCH_ASSERTED or not FLA_REQUIRE_TILELANG:
        return
    try:
        from fla.ops.backends import BackendRegistry
        registry = BackendRegistry._registries.get("kda")
        logged = set() if registry is None else set(registry._logged)
    except Exception as exc:
        raise RuntimeError(f"Could not inspect FLA backend dispatch state: {exc!r}") from exc
    expected = "kda:chunk_kda_bwd_wy_dqkg_fused:tilelang"
    if expected not in logged:
        raise RuntimeError(
            "FLA_REQUIRE_TILELANG=1 but the first KDA backward did not record the TileLang "
            f"wy_dqkg backend. FLA dispatch records={sorted(logged)}"
        )
    _FLA_TILELANG_DISPATCH_ASSERTED = True
    print("Verified runtime dispatch: KDA wy_dqkg backward -> TileLang")
