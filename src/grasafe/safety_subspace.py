from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Iterable

import torch
from tqdm.auto import tqdm

from .utils import trainable_named_parameters


@dataclass
class SafetySubspace:
    """Per-parameter orthonormal row bases B with projection B.T @ (B @ g)."""

    bases: dict[str, torch.Tensor] = field(default_factory=dict)

    def project(self, name: str, value: torch.Tensor) -> torch.Tensor:
        basis = self.bases.get(name)
        if basis is None or basis.numel() == 0:
            return torch.zeros_like(value)
        flat = value.reshape(-1)
        basis = basis.to(device=value.device, dtype=value.dtype)
        return (basis.transpose(0, 1) @ (basis @ flat)).reshape_as(value)

    def complement(self, name: str, value: torch.Tensor) -> torch.Tensor:
        return value - self.project(name, value)

    def save(self, path: str | Path) -> None:
        torch.save({name: value.cpu() for name, value in self.bases.items()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "SafetySubspace":
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    @classmethod
    def from_snapshots(
        cls,
        snapshots: dict[str, list[torch.Tensor]],
        max_rank: int = 8,
        energy_threshold: float = 0.95,
        show_progress: bool = False,
    ) -> "SafetySubspace":
        if not 0 < energy_threshold <= 1:
            raise ValueError("energy_threshold must be in (0, 1]")
        bases: dict[str, torch.Tensor] = {}
        items = snapshots.items()
        progress = tqdm(
            items,
            total=len(snapshots),
            desc="Safety subspace SVD",
            unit="block",
            dynamic_ncols=True,
            disable=not show_progress,
        )
        for name, values in progress:
            if not values:
                continue
            matrix = torch.stack([value.detach().float().cpu().reshape(-1) for value in values])
            if not torch.any(matrix):
                continue
            _, singular_values, vh = torch.linalg.svd(matrix, full_matrices=False)
            energy = singular_values.square()
            cumulative = torch.cumsum(energy, dim=0) / energy.sum().clamp_min(1e-30)
            rank = int(torch.searchsorted(cumulative, torch.tensor(energy_threshold)).item()) + 1
            rank = min(rank, max_rank, vh.shape[0])
            bases[name] = vh[:rank].contiguous()
            if show_progress:
                progress.set_postfix(rank=rank, refresh=False)
        return cls(bases)


def _loss_from_batch(model, batch):
    output = model(**batch)
    return output.loss if hasattr(output, "loss") else output[0]


def mean_safety_gradient(
    model,
    batches: Iterable[dict[str, torch.Tensor]],
    *,
    show_progress: bool = False,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Return a deterministic mean safety loss and gradient.

    Dropout modules are disabled intentionally so safety constraints do not
    rotate merely because a different LoRA-dropout mask was sampled.  The
    parent model retains its training state so gradient checkpointing remains
    available during training.
    """

    named = trainable_named_parameters(model)
    accumulated = {
        name: torch.zeros_like(param)
        for name, param in named
    }
    device = next(model.parameters()).device
    was_training = model.training
    dropout_states = [
        (module, module.training)
        for module in model.modules()
        if isinstance(module, torch.nn.Dropout)
    ]
    losses: list[float] = []
    count = 0
    # Keep the parent model in training mode so Transformers can use gradient
    # checkpointing, but disable every dropout module for a stable direction.
    model.train(was_training)
    for module, _ in dropout_states:
        module.eval()
    try:
        iterator = tqdm(
            batches,
            total=len(batches) if hasattr(batches, "__len__") else None,
            desc="Online safety gradient",
            unit="batch",
            dynamic_ncols=True,
            disable=not show_progress,
        )
        for batch in iterator:
            batch = {key: value.to(device) for key, value in batch.items()}
            model.zero_grad(set_to_none=True)
            loss = _loss_from_batch(model, batch)
            gradients = torch.autograd.grad(
                loss,
                [param for _, param in named],
                allow_unused=True,
            )
            for (name, _), gradient in zip(named, gradients):
                if gradient is not None:
                    accumulated[name].add_(gradient.detach())
            losses.append(float(loss.detach().float()))
            count += 1
            if show_progress:
                iterator.set_postfix(
                    loss=f"{losses[-1]:.4f}",
                    refresh=False,
                )
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        for module, training in dropout_states:
            module.train(training)

    if count == 0:
        raise ValueError("At least one safety batch is required")
    for value in accumulated.values():
        value.div_(count)
    return sum(losses) / count, accumulated


def compute_safety_subspace(
    model,
    batches: Iterable[dict[str, torch.Tensor]],
    snapshot_count: int = 32,
    max_rank: int = 8,
    energy_threshold: float = 0.95,
) -> SafetySubspace:
    named = trainable_named_parameters(model)
    snapshots = {name: [] for name, _ in named}
    device = next(model.parameters()).device
    was_training = model.training
    dropout_states = [
        (module, module.training)
        for module in model.modules()
        if isinstance(module, torch.nn.Dropout)
    ]
    # Preserve gradient checkpointing while excluding dropout noise.
    model.train(was_training)
    for module, _ in dropout_states:
        module.eval()
    try:
        available = len(batches)  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        available = snapshot_count
    total = min(snapshot_count, available)
    selected_batches = islice(batches, snapshot_count)
    progress = tqdm(
        selected_batches,
        total=total,
        desc="Safety gradient snapshots",
        unit="anchor",
        dynamic_ncols=True,
    )
    try:
        for index, batch in enumerate(progress):
            batch = {key: value.to(device) for key, value in batch.items()}
            model.zero_grad(set_to_none=True)
            loss = _loss_from_batch(model, batch)
            gradients = torch.autograd.grad(loss, [param for _, param in named], allow_unused=True)
            for (name, param), gradient in zip(named, gradients):
                snapshots[name].append(
                    torch.zeros_like(param, device="cpu") if gradient is None else gradient.detach().cpu()
                )
            progress.set_postfix(
                loss=f"{float(loss.detach().float()):.4f}",
                refresh=False,
            )
    finally:
        progress.close()
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        for module, training in dropout_states:
            module.train(training)
    return SafetySubspace.from_snapshots(
        snapshots,
        max_rank,
        energy_threshold,
        show_progress=True,
    )
