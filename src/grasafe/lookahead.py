from __future__ import annotations

from typing import Callable

import torch

from .utils import trainable_named_parameters


def model_loss(model, batch):
    output = model(**batch)
    return output.loss if hasattr(output, "loss") else output[0]


def gradients_for_loss(model, batch, loss_fn: Callable | None = None):
    named = trainable_named_parameters(model)
    loss = (loss_fn or model_loss)(model, batch)
    values = torch.autograd.grad(loss, [param for _, param in named], allow_unused=True)
    gradients = {
        name: (torch.zeros_like(param) if value is None else value.detach().clone())
        for (name, param), value in zip(named, values)
    }
    return loss.detach(), gradients


def lookahead_gradients(model, batch, virtual_lr: float, loss_fn: Callable | None = None):
    """Compute g and g~ while restoring parameters and reusing dropout masks.

    A finite-difference curvature estimate is meaningful only if both gradient
    evaluations use the same stochastic realization.  Reusing the CPU/CUDA RNG
    state prevents LoRA dropout noise from being divided by a tiny virtual
    learning rate and reported as curvature.
    """
    named = trainable_named_parameters(model)
    backups = {name: param.detach().clone() for name, param in named}
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None
    )
    model.zero_grad(set_to_none=True)
    loss, current = gradients_for_loss(model, batch, loss_fn)
    try:
        with torch.no_grad():
            for name, param in named:
                param.add_(current[name], alpha=-virtual_lr)
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
        _, future = gradients_for_loss(model, batch, loss_fn)
    finally:
        with torch.no_grad():
            for name, param in named:
                param.copy_(backups[name])
        model.zero_grad(set_to_none=True)
    return loss, current, future
