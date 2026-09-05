from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

from .safety_subspace import SafetySubspace


class _ProjectedOptimizer(Optimizer):
    def __init__(self, named_parameters, defaults, subspace: SafetySubspace | None = None):
        pairs = [(name, param) for name, param in named_parameters if param.requires_grad]
        self._names = {id(param): name for name, param in pairs}
        self.subspace = subspace or SafetySubspace()
        super().__init__([param for _, param in pairs], defaults)

    def _safe(self, param, update):
        return self.subspace.complement(self._names[id(param)], update)

    def set_subspace(self, subspace: SafetySubspace):
        self.subspace = subspace


class ProjectedAdamW(_ProjectedOptimizer):
    """AdamW whose complete parameter update is projected before application."""

    def __init__(
        self,
        named_parameters,
        lr=2e-5,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        subspace=None,
    ):
        if lr < 0 or eps < 0 or not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError("invalid AdamW hyperparameters")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(named_parameters, defaults, subspace)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                gradient = param.grad
                if gradient.is_sparse:
                    raise RuntimeError("ProjectedAdamW does not support sparse gradients")
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(gradient, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                correction1 = 1 - beta1 ** state["step"]
                correction2 = 1 - beta2 ** state["step"]
                denominator = exp_avg_sq.sqrt().div_(math.sqrt(correction2)).add_(group["eps"])
                update = exp_avg.div(correction1).div(denominator)
                if group["weight_decay"]:
                    update = update.add(param, alpha=group["weight_decay"])
                param.add_(self._safe(param, update), alpha=-group["lr"])
        return loss


class ProjectedSGD(_ProjectedOptimizer):
    def __init__(self, named_parameters, lr=2e-5, momentum=0.0, weight_decay=0.0, subspace=None):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(named_parameters, defaults, subspace)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                update = param.grad
                if group["momentum"]:
                    state = self.state[param]
                    buffer = state.setdefault("momentum_buffer", torch.zeros_like(param))
                    buffer.mul_(group["momentum"]).add_(update)
                    update = buffer
                if group["weight_decay"]:
                    update = update.add(param, alpha=group["weight_decay"])
                param.add_(self._safe(param, update), alpha=-group["lr"])
        return loss


class SafetyConstrainedAdamW(Optimizer):
    """AdamW with a global one-sided safety constraint on its actual update.

    Let ``u`` be AdamW's candidate descent vector (parameters are updated as
    ``theta <- theta - lr * u``) and ``g_s`` the current safety-loss gradient.
    First-order safety non-increase requires ``<g_s, u> >= 0``.  This optimizer
    minimally corrects ``u`` along ``g_s`` and can request a positive cosine
    margin when the online safety loss has drifted above its baseline.

    Unlike a per-tensor orthogonal complement, this is a single global
    constraint.  It preserves every non-conflicting task component.
    """

    def __init__(
        self,
        named_parameters,
        lr=2e-5,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    ):
        pairs = [
            (name, param)
            for name, param in named_parameters
            if param.requires_grad
        ]
        if lr < 0 or eps < 0 or not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError("invalid AdamW hyperparameters")
        self._names = {id(param): name for name, param in pairs}
        self._safety_gradients: dict[str, torch.Tensor] | None = None
        self._minimum_cosine = 0.0
        self.last_step_metrics: dict[str, float] = {}
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__([param for _, param in pairs], defaults)

    def set_safety_constraint(
        self,
        gradients: dict[str, torch.Tensor] | None,
        *,
        minimum_cosine: float = 0.0,
    ) -> None:
        if not 0.0 <= minimum_cosine < 1.0:
            raise ValueError("minimum_cosine must be in [0, 1)")
        self._safety_gradients = gradients
        self._minimum_cosine = float(minimum_cosine)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        candidates: list[tuple[torch.Tensor, torch.Tensor, str, float]] = []

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                gradient = param.grad
                if gradient.is_sparse:
                    raise RuntimeError(
                        "SafetyConstrainedAdamW does not support sparse gradients"
                    )
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(gradient, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(
                    gradient,
                    gradient,
                    value=1 - beta2,
                )
                correction1 = 1 - beta1 ** state["step"]
                correction2 = 1 - beta2 ** state["step"]
                denominator = (
                    exp_avg_sq.sqrt()
                    .div_(math.sqrt(correction2))
                    .add_(group["eps"])
                )
                update = exp_avg.div(correction1).div(denominator)
                if group["weight_decay"]:
                    update = update.add(
                        param,
                        alpha=group["weight_decay"],
                    )
                candidates.append(
                    (
                        param,
                        update,
                        self._names[id(param)],
                        float(group["lr"]),
                    )
                )

        safety = self._safety_gradients
        reduction_device = (
            candidates[0][1].device
            if candidates
            else torch.device("cpu")
        )
        dot_value = torch.zeros(
            (),
            device=reduction_device,
            dtype=torch.float32,
        )
        update_norm_sq_value = torch.zeros_like(dot_value)
        safety_norm_sq_value = torch.zeros_like(dot_value)
        if candidates:
            for _, update, name, _ in candidates:
                update_float = update.float()
                update_norm_sq_value.add_(update_float.square().sum())
                if safety is not None and name in safety:
                    safety_value = safety[name].to(
                        device=update.device,
                        dtype=update.dtype,
                    )
                    safety_float = safety_value.float()
                    dot_value.add_((update_float * safety_float).sum())
                    safety_norm_sq_value.add_(safety_float.square().sum())

        dot = float(dot_value)
        update_norm_sq = float(update_norm_sq_value)
        safety_norm_sq = float(safety_norm_sq_value)
        update_norm = math.sqrt(max(update_norm_sq, 0.0))
        safety_norm = math.sqrt(max(safety_norm_sq, 0.0))
        target = self._minimum_cosine * update_norm * safety_norm
        alpha = (
            max(0.0, target - dot) / max(safety_norm_sq, 1e-30)
            if safety is not None and safety_norm_sq > 0.0
            else 0.0
        )
        correction_norm = alpha * safety_norm

        for param, update, name, learning_rate in candidates:
            if alpha and safety is not None and name in safety:
                update = update.add(
                    safety[name].to(
                        device=update.device,
                        dtype=update.dtype,
                    ),
                    alpha=alpha,
                )
            param.add_(update, alpha=-learning_rate)

        alignment_before = dot / max(update_norm * safety_norm, 1e-30)
        alignment_after_dot = dot + alpha * safety_norm_sq
        corrected_norm_sq = (
            update_norm_sq
            + 2.0 * alpha * dot
            + alpha * alpha * safety_norm_sq
        )
        corrected_norm = math.sqrt(max(corrected_norm_sq, 0.0))
        alignment_after = alignment_after_dot / max(
            corrected_norm * safety_norm,
            1e-30,
        )
        self.last_step_metrics = {
            "optimizer_update_norm": update_norm,
            "safety_gradient_norm": safety_norm,
            "safety_alignment_before": alignment_before,
            "safety_alignment_after": alignment_after,
            "safety_constraint_active": float(alpha > 0.0),
            "safety_correction_ratio": correction_norm
            / max(update_norm, 1e-30),
            "safety_requested_cosine": self._minimum_cosine,
        }
        return loss
