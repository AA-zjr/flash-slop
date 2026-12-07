"""Loop2 FP4 execution-owner runtime installation, auditing, and SM120 CUDA self-test.

Imports ``speed.nvfp4.*`` lazily inside runtime functions so importing
``speed.loop2`` never triggers NVFP4 native extension loading and maintains a
strictly acyclic dependency graph with ``speed.nvfp4``.
"""

from __future__ import annotations

import math
import os
import weakref as _loop_weakref
from typing import Any

import torch
from torch import nn

from .context import (
    _loop_depth_scope,
    _loop_parameter_bank,
    _loop_slot_plan,
)

_LOOP_FP4_CUDA_SELFTEST_DONE: bool = False


def is_loop_fp4_cuda_selftest_done() -> bool:
    return bool(_LOOP_FP4_CUDA_SELFTEST_DONE)


def reset_loop_fp4_cuda_selftest_state() -> None:
    global _LOOP_FP4_CUDA_SELFTEST_DONE
    _LOOP_FP4_CUDA_SELFTEST_DONE = False


def _loop_install_mlp_observer(owner: Any) -> None:
    """Install the mandatory custom-backward callback for a parameter-free slot.

    Original model banks retain the legacy R20 observer. This independent
    callback gives a new execution owner an auditable count, not a no-op.
    """
    if hasattr(owner, "_loop_mlp_observed_backwards"):
        return
    if callable(getattr(owner, "_r20_mlp_backward_observer", None)):
        raise RuntimeError("Refusing to replace an existing MLP backward observer")
    owner._loop_mlp_observed_backwards = 0
    ref = _loop_weakref.ref(owner)

    def observe():
        target = ref()
        if target is None:
            raise RuntimeError("MLP backward observer outlived its execution slot")
        target._loop_mlp_observed_backwards += 1

    owner._r20_mlp_backward_observer = observe


def _loop_borrow_parameters(replica: Any, bank: Any) -> None:
    """Borrow references without registering duplicate model/optimizer entries."""
    values = dict(bank._parameters)
    replica._parameters.clear()
    for name, value in values.items():
        # nn.Module.__setattr__ would register a second Parameter owner.
        object.__setattr__(replica, name, value)
    object.__setattr__(replica, "_loop_bank_ref", _loop_weakref.ref(bank))
    replica._loop_is_replica = True
    if list(replica.parameters()):
        raise RuntimeError("Loop FP4 execution owner must not own Parameters")


def _loop_new_fp4_runtime(bank: Any, pass_index: int) -> Any:
    """Construct fresh quantizers on meta; no duplicate dense weight allocation."""
    from speed.nvfp4.mlp import SM120TrunkFP4MLP
    from speed.nvfp4.release_adapter import (
        SM120ReleaseKDAOFP4Linear,
        SM120ReleaseKDAQKVFP4Linear,
        SM120ReleaseTrunkFP4MLP,
    )

    if isinstance(bank, SM120ReleaseTrunkFP4MLP):
        replica = SM120ReleaseTrunkFP4MLP.__new__(SM120ReleaseTrunkFP4MLP)
        SM120TrunkFP4MLP.__init__(
            replica,
            bank.hidden_size,
            bank.intermediate_size,
            eps=bank.eps,
            device="meta",
            params_dtype=bank.fc1_weight.dtype,
            policy=bank.policy,
            manual_grad_accumulation=bank.manual_grad_accumulation,
            checkpoint_recomputed_fc2_input=bank.checkpoint_recomputed_fc2_input,
            recompute_fc1_for_backward=bank.recompute_fc1_for_backward,
        )
    elif isinstance(bank, SM120ReleaseKDAQKVFP4Linear):
        replica = SM120ReleaseKDAQKVFP4Linear(
            device="meta", params_dtype=bank.weight.dtype
        )
        replica.policy = bank.policy
        replica.manual_grad_accumulation = bank.manual_grad_accumulation
        replica.checkpoint_recomputed_input = bank.checkpoint_recomputed_input
    elif isinstance(bank, SM120ReleaseKDAOFP4Linear):
        replica = SM120ReleaseKDAOFP4Linear(
            device="meta", params_dtype=bank.weight.dtype
        )
        replica.policy = bank.policy
        replica.manual_grad_accumulation = bank.manual_grad_accumulation
        replica.checkpoint_recomputed_input = bank.checkpoint_recomputed_input
    else:
        raise TypeError(f"Unsupported loop runtime owner: {type(bank).__name__}")
    _loop_borrow_parameters(replica, bank)
    if isinstance(replica, SM120ReleaseTrunkFP4MLP):
        _loop_install_mlp_observer(replica)
    replica._sm120_last_audited_weight_cache_builds = 0
    replica._sm120_workspace_verified = False
    replica._sr_seed = int(bank._sr_seed + pass_index * (1 << 32))
    replica._loop_forward_calls = 0
    replica._loop_backward_calls = 0
    replica._loop_audited_backward_calls = 0
    replica.train(bank.training)
    return replica


def _loop_attach_owner_pair(bank: Any, bank_index: int, replica: Any) -> None:
    bank._loop_bank_index = int(bank_index)
    bank._loop_forward_calls = 0
    bank._loop_backward_calls = 0
    bank._loop_audited_backward_calls = 0
    # A plain tuple is intentional: self-reference must not register a module cycle.
    object.__setattr__(bank, "_loop_runtime_owners", (bank, replica))


def _loop_install_runtime(model: Any) -> int:
    loops = int(getattr(model.config, "loop_steps", 1))
    model._loop_execution_plan = _loop_slot_plan(len(model.transformer.h), loops)
    if loops == 1:
        return 0
    if getattr(model, "_loop_runtime_installed", False):
        raise RuntimeError("Loop2 runtime cannot be installed twice")

    from speed.nvfp4.release_adapter import (
        SM120ReleaseKDAOFP4Linear,
        SM120ReleaseKDAQKVFP4Linear,
        _kda_o_nvfp4_enabled,
        _kda_qkv_nvfp4_enabled,
        _model_uses_gdn2,
        _model_uses_sm120_fp4,
    )

    use_gdn2 = _model_uses_gdn2(model)
    use_sm120_fp4 = _model_uses_sm120_fp4(model)
    cfg = getattr(model, "config", None)
    qkv_fp4_enabled = (
        use_sm120_fp4
        and (not use_gdn2)
        and (cfg is None or _kda_qkv_nvfp4_enabled(cfg))
    )
    o_fp4_enabled = (
        use_sm120_fp4
        and (not use_gdn2)
        and (cfg is None or _kda_o_nvfp4_enabled(cfg))
    )
    before = {id(p): p.numel() for p in model.parameters()}
    owners = nn.ModuleDict()
    owner_pairs = []
    if use_sm120_fp4:
        for bank_index, block in enumerate(model.transformer.h):
            components = [("mlp", block.mlp)]
            if (
                getattr(block, "mixer_kind", "KDA" if block.is_kda_layer else "MLA")
                == "KDA"
            ):
                if isinstance(block.attn.qkv_proj, SM120ReleaseKDAQKVFP4Linear):
                    components.append(("qkv", block.attn.qkv_proj))
                if isinstance(block.attn.o_proj, SM120ReleaseKDAOFP4Linear):
                    components.append(("o", block.attn.o_proj))
            for suffix, bank in components:
                if bank._quant_buffers:
                    raise RuntimeError("Install Loop2 before the first FP4 forward")
                replica = _loop_new_fp4_runtime(bank, 1)
                _loop_attach_owner_pair(bank, bank_index, replica)
                owners[f"L{bank_index:02d}_{suffix}_R1"] = replica
                owner_pairs.append((bank, replica))
    model.loop_fp4_slots = owners
    model._loop_fp4_owner_pairs = tuple(owner_pairs)
    model._loop_runtime_installed = True
    model._loop_topology_audited = False
    model._loop_forward_chunks = 0
    model._loop_audited_forward_chunks = 0
    after = {id(p): p.numel() for p in model.parameters()}
    if before != after:
        raise RuntimeError("Loop2 installation changed unique model Parameters")
    n_stored = len(model.transformer.h)
    n_linear = sum(1 for blk in model.transformer.h if getattr(blk, "is_kda_layer", False))
    n_mla = n_stored - n_linear
    expected_banks = (
        0
        if not use_sm120_fp4
        else (n_stored + (n_linear if qkv_fp4_enabled else 0) + (n_linear if o_fp4_enabled else 0))
    )
    if len(owner_pairs) != expected_banks:
        bank_desc = (
            "0 FP4"
            if not use_sm120_fp4
            else f"{n_stored} MLP + {n_linear if qkv_fp4_enabled else 0} QKV + {n_linear if o_fp4_enabled else 0} O"
        )
        raise RuntimeError(
            f"Loop2 expects {bank_desc} banks ({expected_banks}), got {len(owner_pairs)}"
        )
    _loop_audit_runtime(model, check_buffers=False)
    linear_tag = "GDN2" if use_gdn2 else "KDA"
    print(
        f"Loop2 runtime installed | stored={n_stored} effective={n_stored * loops} | "
        f"{linear_tag}={n_linear * loops} MLA={n_mla * loops} | "
        f"weight_banks={expected_banks} execution_owners={expected_banks * 2} | "
        "unique_parameters_unchanged=True | "
        f"shared_weight_cache={use_sm120_fp4} shared_grad_accumulator={use_sm120_fp4}"
    )
    return len(owners)


install_loop_runtime = _loop_install_runtime


def _loop_audit_runtime(model: Any, *, check_buffers: bool) -> None:
    loops = int(getattr(model.config, "loop_steps", 1))
    if loops == 1:
        return
    if not getattr(model, "_loop_runtime_installed", False):
        raise RuntimeError("Loop2 was configured but its runtime was not installed")
    n_stored = len(model.transformer.h)
    plan = model._loop_execution_plan
    if plan != _loop_slot_plan(n_stored, loops):
        raise RuntimeError(
            f"Loop2 effective-depth schedule drifted (stored={n_stored}, loops={loops})"
        )

    expected_slots_fn = None
    release_o_cls = None
    if check_buffers and model._loop_fp4_owner_pairs:
        from speed.nvfp4.policy import _longtrain_module_expected_slots
        from speed.nvfp4.release_adapter import SM120ReleaseKDAOFP4Linear

        expected_slots_fn = _longtrain_module_expected_slots
        release_o_cls = SM120ReleaseKDAOFP4Linear

    all_amax: set[int] = set()
    retained_o_columns: set[int] = set()
    for bank, replica in model._loop_fp4_owner_pairs:
        if _loop_parameter_bank(replica) is not bank or list(replica.parameters()):
            raise RuntimeError("Loop2 parameter bank alias contract failed")
        for name, p in bank._parameters.items():
            if getattr(replica, name) is not p:
                raise RuntimeError(f"Loop2 Parameter reference was replaced: {name}")
        if bank._quant_buffers is replica._quant_buffers:
            raise RuntimeError("Loop2 amax/workspace dictionaries alias across depth")
        if (
            bank._sr_offset_tensors is replica._sr_offset_tensors
            or bank._sr_seed == replica._sr_seed
        ):
            raise RuntimeError("Loop2 stochastic-rounding state aliases across depth")
        if getattr(replica, "_cached_weight", None) is not None:
            raise RuntimeError("Loop2 replica owns a redundant quantized weight cache")
        if hasattr(replica, "_cached_w1") and (
            replica._cached_w1 is not None or replica._cached_w2 is not None
        ):
            raise RuntimeError("Loop2 MLP replica owns redundant quantized weights")
        if getattr(replica, "_weight_grad_accumulator", None) is not None:
            raise RuntimeError("Loop2 replica owns a duplicate weight gradient")
        if getattr(replica, "_parameter_grad_accumulators", {}):
            raise RuntimeError("Loop2 MLP replica owns duplicate weight gradients")
        if not check_buffers:
            continue
        assert expected_slots_fn is not None and release_o_cls is not None
        for owner in (bank, replica):
            expected = expected_slots_fn(owner)
            if set(owner._quant_buffers) != expected:
                raise RuntimeError(
                    f"Loop2 missing quantization slots: {type(owner).__name__}"
                )
            for buffers in owner._quant_buffers.values():
                for name in (
                    "row_amax",
                    "column_amax",
                    "row_amax_next",
                    "column_amax_next",
                ):
                    p = int(getattr(buffers, name).data_ptr())
                    if p in all_amax:
                        raise RuntimeError(
                            "Loop2 delayed-amax storage aliases across owners/slots"
                        )
                    all_amax.add(p)
            if (
                isinstance(owner, release_o_cls)
                and not owner.checkpoint_recomputed_input
            ):
                buffers = owner._quant_buffers["input"]
                pair = (
                    int(buffers.column_data.data_ptr()),
                    int(buffers.column_scale.data_ptr()),
                )
                if any(p in retained_o_columns for p in pair):
                    raise RuntimeError(
                        "Loop2 retained O activation aliases another effective depth"
                    )
                retained_o_columns.update(pair)
    if check_buffers:
        model._loop_topology_audited = True


audit_loop_runtime = _loop_audit_runtime


def _loop_audit_optimizer_boundary(model: Any, microbatches: int) -> None:
    if int(getattr(model.config, "loop_steps", 1)) == 1:
        return
    count = int(microbatches)
    if model._loop_forward_chunks - model._loop_audited_forward_chunks != count:
        eff_depth = len(model.transformer.h) * int(getattr(model.config, "loop_steps", 1))
        raise RuntimeError(
            f"Loop2 did not execute exactly one {eff_depth}-depth trunk per microbatch"
        )
    for bank, replica in model._loop_fp4_owner_pairs:
        for owner in (bank, replica):
            observed = owner._loop_backward_calls - owner._loop_audited_backward_calls
            if observed != count:
                raise RuntimeError(
                    f"Loop2 missing/duplicate FP4 backward: {type(owner).__name__} "
                    f"bank={bank._loop_bank_index} observed={observed}, expected={count}"
                )
            if (
                hasattr(owner, "_loop_mlp_observed_backwards")
                and owner._loop_mlp_observed_backwards != owner._loop_backward_calls
            ):
                raise RuntimeError(
                    "Loop2 MLP callback and autograd invocation counts disagree"
                )
            owner._loop_audited_backward_calls = owner._loop_backward_calls
    model._loop_audited_forward_chunks = model._loop_forward_chunks
    if not model._loop_topology_audited:
        _loop_audit_runtime(model, check_buffers=True)
        print(
            "Loop2 first-step audit: PASS | each slot backward=grad_accum | "
            "no depth-state alias | one shared gradient per Parameter"
        )


audit_loop_optimizer_boundary = _loop_audit_optimizer_boundary


def _loop_validate_fp4_cuda_once(
    config: Any = None,
    *,
    activation_checkpoint_fn: Any = None,
) -> None:
    """Target-device gate: two invocations vs independent FP4 owners.

    Uses the production 16384-row MLP/QKV/O shapes and real custom backwards.
    It checks cache reuse, bank-gradient summation and slot checkpoint replay.
    """
    global _LOOP_FP4_CUDA_SELFTEST_DONE
    if _LOOP_FP4_CUDA_SELFTEST_DONE:
        return
    if (
        os.environ.get("FP8_ENABLED", "0") == "1"
        or os.environ.get("SM120_FP4_ENABLED", "1") != "1"
    ):
        return

    from speed.nvfp4.kda_o import SM120KDAOFP4Linear
    from speed.nvfp4.kda_qkv import SM120KDAQKVFP4Linear
    from speed.nvfp4.mlp import SM120TrunkFP4MLP
    from speed.nvfp4.release_adapter import (
        SM120ReleaseKDAOFP4Linear,
        SM120ReleaseKDAQKVFP4Linear,
        SM120ReleaseTrunkFP4MLP,
        _use_sm120_fp4,
    )

    if config is not None and not _use_sm120_fp4(config):
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Loop2 FP4 CUDA self-test requires the target SM120 GPU")
    classes = (SM120TrunkFP4MLP, SM120KDAQKVFP4Linear, SM120KDAOFP4Linear)
    instance_counts = tuple(c._instance_counter for c in classes)
    errors: dict[str, float] = {}
    device = torch.cuda.current_device()
    try:
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(202609052)
            for kind in ("mlp", "qkv", "o"):

                def factory():
                    if kind == "mlp":
                        m = SM120ReleaseTrunkFP4MLP(
                            1280, 5120, recompute_fc1_for_backward=True
                        )
                        m = m.to(device="cuda", dtype=torch.bfloat16)
                        _loop_install_mlp_observer(m)
                        return m
                    cls = (
                        SM120ReleaseKDAQKVFP4Linear
                        if kind == "qkv"
                        else SM120ReleaseKDAOFP4Linear
                    )
                    return cls(
                        device=torch.device("cuda", device), params_dtype=torch.bfloat16
                    )

                bank = factory()
                peer = _loop_new_fp4_runtime(bank, 1)
                _loop_attach_owner_pair(bank, 0, peer)
                references = (factory(), factory())
                names = tuple(bank._parameters)
                for reference, owner in zip(references, (bank, peer)):
                    with torch.no_grad():
                        for name in names:
                            getattr(reference, name).copy_(getattr(bank, name))
                    reference.manual_grad_accumulation = False
                    reference._sr_seed = owner._sr_seed

                def apply_one(m, x, slot):
                    with _loop_depth_scope((0, slot, slot)):
                        # QKV's shared packed input is only safe with its ordinary
                        # non-reentrant checkpoint recomputation ordering point.
                        if kind == "qkv":
                            ckpt_fn = activation_checkpoint_fn or (
                                lambda fn, *a: torch.utils.checkpoint.checkpoint(
                                    fn, *a, use_reentrant=False
                                )
                            )
                            return ckpt_fn(lambda a: m(a), x)
                        return m(x)

                def bridge(y):
                    if kind == "qkv":
                        return y[..., :1280].contiguous()
                    if kind == "o":
                        return torch.cat((y, y), dim=-1)
                    return y

                width = 2560 if kind == "o" else 1280
                for micro in range(2):
                    x0 = torch.randn(
                        (1, 16384, width), device="cuda", dtype=torch.bfloat16
                    )
                    x = x0.clone().requires_grad_(True)
                    r = x0.clone().requires_grad_(True)
                    y = apply_one(bank, bridge(apply_one(bank, x, 0)), 1)
                    z = apply_one(
                        references[1], bridge(apply_one(references[0], r, 0)), 1
                    )
                    probe = torch.randn_like(y) / math.sqrt(y.numel())
                    (y.float() * probe.float()).sum().backward()
                    (z.float() * probe.float()).sum().backward()
                    if kind == "mlp":
                        bank.materialize_accumulated_parameter_grads()
                    else:
                        bank.materialize_accumulated_weight_grad()
                    checks = [("output", y, z), ("input_grad", x.grad, r.grad)]
                    for name in names:
                        if getattr(bank, name) is None:
                            continue
                        ga = getattr(references[0], name).grad
                        gb = getattr(references[1], name).grad
                        if ga is None or gb is None or getattr(bank, name).grad is None:
                            raise RuntimeError(
                                f"Loop2 self-test missing gradient: {kind}/{name}"
                            )
                        checks.append(
                            (name, getattr(bank, name).grad, ga.float() + gb.float())
                        )
                    for name, got, ref in checks:
                        if (
                            got is None
                            or ref is None
                            or not torch.isfinite(got).all()
                            or not torch.isfinite(ref).all()
                        ):
                            raise RuntimeError(
                                f"Loop2 self-test nonfinite/missing tensor: {kind}/{name}"
                            )
                        rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(
                            1e-8
                        )
                        err = float(rel)
                        errors[f"{kind}/micro{micro}/{name}"] = err
                        tolerance = 0.025 if name != "output" else 0.005
                        if err > tolerance:
                            raise RuntimeError(
                                f"Loop2 FP4 self-test {kind}/{name}: relative L2 {err:.6g} > {tolerance}"
                            )
                    del y, z, probe, checks, x, r, x0, got, ref
                if bank.weight_cache_builds != 1 or peer.weight_cache_builds != 0:
                    raise RuntimeError(
                        "Loop2 self-test did not reuse the bank quantized-weight cache"
                    )
                if bank._loop_backward_calls != 2 or peer._loop_backward_calls != 2:
                    raise RuntimeError(
                        "Loop2 self-test did not backpropagate through both FP4 invocations"
                    )
                if kind == "mlp":
                    bank.reset_accumulated_parameter_grads()
                else:
                    bank.reset_accumulated_weight_grad()
                del bank, peer, references
            torch.cuda.synchronize()
    finally:
        for cls, old in zip(classes, instance_counts):
            cls._instance_counter = old
    _LOOP_FP4_CUDA_SELFTEST_DONE = True
    print(
        "Loop2 FP4 CUDA self-test: PASS | production_rows=16384 microbatches=2 | "
        "shared-gradient-sum + independent-slot-state + checkpoint-context + cache-reuse | "
        f"max_relative_l2={max(errors.values()):.6g}"
    )
    print(
        "Loop2 qualification boundary: full-model VRAM, throughput and convergence remain unmeasured."
    )


validate_loop_fp4_cuda_once = _loop_validate_fp4_cuda_once
