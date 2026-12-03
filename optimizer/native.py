"""Original (reference) Muon optimizer and the Muon/Lion parameter split.

Pure PyTorch — no ``torch.compile``, no pinned-host staging, no bitsandbytes.
This is the numerical gold standard for ``train.optimizer.optimized``.

The Newton-Schulz iteration is factored into :func:`newton_schulz5` (pure math on
an already-cast input) so the optimization layer can reuse the exact same
iteration while applying its own input-dtype policy and ``torch.compile``
wrapper. The reference always runs fp32 and never mutates global matmul
precision.
"""

from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer


def newton_schulz5(X, steps=5, eps=1e-7):
    """Quintic Newton-Schulz orthogonalization of an already-cast 2D matrix.

    Tall matrices are transposed so the inner products run on the smaller
    dimension. Coefficients are those used by the public Muon implementation.
    """
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    # Coefficients used by the public Muon implementation for a quintic NS iteration.
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Approximate matrix orthogonalization used by Muon.

    Input must be 2D. This is a reference implementation intended for
    single-GPU experiments: always fp32, never compiled.
    """
    assert G.ndim == 2, f"Muon zeropower expects a 2D tensor, got {tuple(G.shape)}"
    orig_dtype = G.dtype
    return newton_schulz5(G.float(), steps=steps, eps=eps).to(dtype=orig_dtype)


class Muon(Optimizer):
    """Single-GPU Muon optimizer for 2D hidden weights.

    This should not be used for embeddings, output heads, norms, or biases.
    Those are handled by an auxiliary optimizer in build_optimizer().
    """
    def __init__(self, params, lr=1e-2, momentum=0.95, weight_decay=0.0, ns_steps=5, nesterov=True):
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
            ns_steps=int(ns_steps),
            nesterov=bool(nesterov),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            ns_steps = group["ns_steps"]
            nesterov = group["nesterov"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                if g.ndim != 2:
                    raise RuntimeError(f"Muon received non-2D parameter with shape {tuple(p.shape)}")
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if nesterov else buf
                update = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Aspect-ratio correction from Muon reference implementations.
                update = update * (max(1.0, p.shape[0] / max(1, p.shape[1])) ** 0.5)
                p.add_(update.to(dtype=p.dtype), alpha=-lr)
        return loss


class CompositeOptimizer:
    """Small wrapper around multiple optimizers with one optimizer-like API."""
    def __init__(self, named_optimizers):
        self.named_optimizers = list(named_optimizers)
        self.optimizers = [opt for _, opt in self.named_optimizers]
        self.param_groups = []
        for name, opt in self.named_optimizers:
            for group in opt.param_groups:
                group.setdefault("optimizer_name", name)
                group.setdefault("base_lr", group.get("lr", 0.0))
                self.param_groups.append(group)

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def set_lr_from_schedule(self, scheduled_lr, base_aux_lr):
        scale = float(scheduled_lr) / max(float(base_aux_lr), 1e-20)
        for group in self.param_groups:
            group["lr"] = float(group.get("base_lr", group.get("lr", scheduled_lr))) * scale

    def state_dict(self):
        return {name: opt.state_dict() for name, opt in self.named_optimizers}

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            raise RuntimeError("CompositeOptimizer expected a dict state_dict")
        for name, opt in self.named_optimizers:
            if name not in state_dict:
                raise RuntimeError(f"CompositeOptimizer state missing sub-optimizer {name!r}")
            opt.load_state_dict(state_dict[name])


def _param_count(params):
    return sum(p.numel() for p in params)


def split_muon_aux_params(model):
    """Split params into Muon hidden 2D matrices and auxiliary params.

    Muon excludes embeddings/tied head and all non-2D parameters. The auxiliary
    set is what the Lion-8bit optimizer receives.
    """
    muon_params = []
    aux_params = []
    muon_names = []
    aux_names = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        is_embedding_or_head = name.startswith("transformer.wte") or name.startswith("lm_head")
        use_muon = (p.ndim == 2) and (not is_embedding_or_head)
        if use_muon:
            muon_params.append(p)
            muon_names.append(name)
        else:
            aux_params.append(p)
            aux_names.append(name)
    return muon_params, aux_params, muon_names, aux_names
