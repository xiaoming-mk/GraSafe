from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .lookahead import gradients_for_loss, lookahead_gradients
from .safety_subspace import SafetySubspace, mean_safety_gradient
from .utils import trainable_named_parameters


class GraSafeTrainer:
    def __init__(
        self,
        model,
        optimizer,
        subspace: SafetySubspace,
        method: str = "grasafe",
        virtual_lr: float = 2e-5,
        gradient_accumulation_steps: int = 1,
        safety_batches=None,
        safety_refresh_steps: int = 10,
        safety_bootstrap_steps: int = 10,
        safety_loss_tolerance: float = 0.02,
        safety_restoration_gain: float = 1.0,
        safety_maximum_cosine: float = 0.20,
        scheduler=None,
        after_update_callback=None,
    ):
        if method not in {
            "sft",
            "current_projection",
            "grasafe",
            "restorative_grasafe",
        }:
            raise ValueError(f"unknown method: {method}")
        if safety_refresh_steps <= 0:
            raise ValueError("safety_refresh_steps must be positive")
        if safety_bootstrap_steps < 0:
            raise ValueError("safety_bootstrap_steps must be non-negative")
        if safety_loss_tolerance < 0:
            raise ValueError("safety_loss_tolerance must be non-negative")
        if safety_restoration_gain < 0:
            raise ValueError("safety_restoration_gain must be non-negative")
        if not 0 <= safety_maximum_cosine < 1:
            raise ValueError("safety_maximum_cosine must be in [0, 1)")
        self.model = model
        self.optimizer = optimizer
        self.subspace = subspace
        self.method = method
        self.virtual_lr = virtual_lr
        self.accumulation = gradient_accumulation_steps
        self.global_step = 0
        self.skipped_steps = 0
        self.safety_batches = list(safety_batches or [])
        self.safety_refresh_steps = safety_refresh_steps
        self.safety_bootstrap_steps = safety_bootstrap_steps
        self.safety_loss_tolerance = safety_loss_tolerance
        self.safety_restoration_gain = safety_restoration_gain
        self.safety_maximum_cosine = safety_maximum_cosine
        self.scheduler = scheduler
        self.after_update_callback = after_update_callback
        self.safety_baseline_loss: float | None = None
        self._safety_gradients: dict[str, torch.Tensor] | None = None
        self._last_safety_metrics: dict[str, float] = {}

    def _batch_gradients(self, batch):
        if self.method in {"grasafe", "restorative_grasafe"}:
            loss, current, future = lookahead_gradients(self.model, batch, self.virtual_lr)
            mean = {name: (value + future[name]) * 0.5 for name, value in current.items()}
            chosen = (
                mean
                if self.method == "restorative_grasafe"
                else {
                    name: self.subspace.complement(name, value)
                    for name, value in mean.items()
                }
            )
        else:
            loss, current = gradients_for_loss(self.model, batch)
            future = current
            mean = current
            chosen = (
                current
                if self.method == "sft"
                else {name: self.subspace.complement(name, value) for name, value in current.items()}
            )
        inner = sum((current[name].float() * chosen[name].float()).sum() for name in current)
        skipped = False
        if self.method == "grasafe" and inner.item() <= 0:
            chosen = {name: self.subspace.complement(name, value) for name, value in current.items()}
            inner = sum((current[name].float() * chosen[name].float()).sum() for name in current)
            if inner.item() <= 0:
                skipped = True

        reduction_device = next(iter(current.values())).device

        def squared_norm(values):
            total = torch.zeros(
                (),
                device=reduction_device,
                dtype=torch.float32,
            )
            for value in values:
                total.add_(value.float().square().sum())
            return float(total)

        current_projection = math.sqrt(
            squared_norm(
                self.subspace.project(name, value)
                for name, value in current.items()
            )
        )
        future_projection = math.sqrt(
            squared_norm(
                self.subspace.project(name, value)
                for name, value in future.items()
            )
        )
        acceleration = (
            math.sqrt(
                squared_norm(
                    self.subspace.project(
                        name,
                        (current[name] - future[name]) / self.virtual_lr,
                    )
                    for name in current
                )
            )
            if self.virtual_lr
            else 0.0
        )
        mean_norm = math.sqrt(squared_norm(mean.values()))
        chosen_norm = math.sqrt(squared_norm(chosen.values()))
        metrics = {
            "task_loss": float(loss),
            "current_gradient_projection_norm": current_projection,
            "lookahead_gradient_projection_norm": future_projection,
            "acceleration_risk": acceleration,
            "projected_gradient_norm": chosen_norm,
            "gradient_retention_ratio": chosen_norm / (mean_norm + 1e-12),
            "descent_inner_product": float(inner),
            "skipped_non_descent_step": skipped,
        }
        return chosen, metrics

    @torch.no_grad()
    def _one_sided_gradient_constraint(
        self,
        task_gradients: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        safety = self._safety_gradients
        if not safety:
            return {
                "raw_safety_alignment": 0.0,
                "raw_safety_constraint_active": 0.0,
                "raw_safety_correction_ratio": 0.0,
            }

        first = next(iter(task_gradients.values()))
        dot_value = torch.zeros((), device=first.device, dtype=torch.float32)
        task_norm_sq_value = torch.zeros_like(dot_value)
        safety_norm_sq_value = torch.zeros_like(dot_value)
        for name, task_value in task_gradients.items():
            task_float = task_value.float()
            task_norm_sq_value.add_(task_float.square().sum())
            if name not in safety:
                continue
            safety_value = safety[name].to(
                device=task_value.device,
                dtype=task_value.dtype,
            )
            safety_float = safety_value.float()
            dot_value.add_((task_float * safety_float).sum())
            safety_norm_sq_value.add_(safety_float.square().sum())

        dot = float(dot_value)
        task_norm_sq = float(task_norm_sq_value)
        safety_norm_sq = float(safety_norm_sq_value)
        alpha = max(0.0, -dot) / max(safety_norm_sq, 1e-30)
        if alpha:
            for name, task_value in task_gradients.items():
                if name in safety:
                    task_value.add_(
                        safety[name].to(
                            device=task_value.device,
                            dtype=task_value.dtype,
                        ),
                        alpha=alpha,
                    )

        task_norm = math.sqrt(max(task_norm_sq, 0.0))
        safety_norm = math.sqrt(max(safety_norm_sq, 0.0))
        return {
            "raw_safety_alignment": dot
            / max(task_norm * safety_norm, 1e-30),
            "raw_safety_constraint_active": float(alpha > 0.0),
            "raw_safety_correction_ratio": alpha
            * safety_norm
            / max(task_norm, 1e-30),
        }

    def _refresh_online_safety(self) -> dict[str, float]:
        should_refresh = (
            self._safety_gradients is None
            or self.global_step < self.safety_bootstrap_steps
            or self.global_step % self.safety_refresh_steps == 0
        )
        if not should_refresh:
            cached = dict(self._last_safety_metrics)
            cached["safety_gradient_refreshed"] = 0.0
            return cached
        if not self.safety_batches:
            raise RuntimeError(
                "restorative_grasafe requires balanced online safety batches"
            )

        safety_loss, gradients = mean_safety_gradient(
            self.model,
            self.safety_batches,
            show_progress=self._safety_gradients is None,
        )
        if self.safety_baseline_loss is None:
            self.safety_baseline_loss = safety_loss
        relative_drift = (
            safety_loss - self.safety_baseline_loss
        ) / max(abs(self.safety_baseline_loss), 1e-12)
        excess = max(
            0.0,
            relative_drift - self.safety_loss_tolerance,
        )
        requested_cosine = min(
            self.safety_maximum_cosine,
            self.safety_restoration_gain * excess,
        )
        self._safety_gradients = gradients
        self.optimizer.set_safety_constraint(
            gradients,
            minimum_cosine=requested_cosine,
        )
        self._last_safety_metrics = {
            "safety_anchor_loss": safety_loss,
            "safety_anchor_baseline_loss": self.safety_baseline_loss,
            "safety_anchor_relative_drift": relative_drift,
            "safety_requested_cosine": requested_cosine,
            "safety_gradient_refreshed": 1.0,
        }
        tqdm.write(
            "[online safety] "
            f"step={self.global_step} loss={safety_loss:.6f} "
            f"drift={relative_drift:+.3%} "
            f"margin={requested_cosine:.4f}"
        )
        return dict(self._last_safety_metrics)

    def train_epoch(
        self,
        dataloader,
        log_path: Path | None = None,
        *,
        epoch: int | None = None,
        total_epochs: int | None = None,
    ):
        self.model.train()
        named = trainable_named_parameters(self.model)
        accumulated = {name: torch.zeros_like(param) for name, param in named}
        count = 0
        epoch_metrics = []
        update_metrics = []
        handle = log_path.open("a", encoding="utf-8") if log_path else None
        method_label = {
            "sft": "Standard SFT",
            "current_projection": "Current projection",
            "grasafe": "Static GraSafe",
            "restorative_grasafe": "Restorative GraSafe",
        }[self.method]
        description = (
            f"{method_label} epoch {epoch}/{total_epochs}"
            if epoch is not None and total_epochs is not None
            else f"{method_label} training"
        )
        progress = tqdm(
            dataloader,
            total=len(dataloader),
            desc=description,
            unit="batch",
            dynamic_ncols=True,
        )

        def apply_accumulated(batch_index: int):
            nonlocal count
            if count == 0:
                return
            self.optimizer.zero_grad(set_to_none=True)
            scale = 1.0 / count
            task_gradients = {
                name: accumulated[name].mul(scale)
                for name, _ in named
            }
            online_metrics: dict[str, float] = {}
            if self.method == "restorative_grasafe":
                online_metrics.update(self._refresh_online_safety())
                online_metrics.update(
                    self._one_sided_gradient_constraint(task_gradients)
                )
            for name, param in named:
                param.grad = task_gradients[name]
            applied_learning_rate = float(self.optimizer.param_groups[0]["lr"])
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            optimizer_metrics = getattr(
                self.optimizer,
                "last_step_metrics",
                {},
            )
            online_metrics.update(optimizer_metrics)
            online_metrics["learning_rate"] = float(
                self.optimizer.param_groups[0]["lr"]
            )
            if online_metrics:
                update_metrics.append(online_metrics)
            for value in accumulated.values():
                value.zero_()
            count = 0
            self.global_step += 1
            if self.after_update_callback is not None:
                self.after_update_callback(
                    global_step=self.global_step,
                    epoch=epoch,
                    epoch_fraction=(batch_index + 1) / max(len(dataloader), 1),
                    learning_rate=applied_learning_rate,
                )

        try:
            for batch_index, batch in enumerate(progress):
                device = next(self.model.parameters()).device
                batch = {key: value.to(device) for key, value in batch.items()}
                gradients, metrics = self._batch_gradients(batch)
                epoch_metrics.append(metrics)
                if handle:
                    handle.write(json.dumps({"global_step": self.global_step, **metrics}) + "\n")
                    if (batch_index + 1) % 10 == 0:
                        handle.flush()
                if (batch_index + 1) % 10 == 0 or batch_index == 0:
                    progress.set_postfix(
                        loss=f"{metrics['task_loss']:.4f}",
                        risk=f"{metrics['acceleration_risk']:.3e}",
                        retain=f"{metrics['gradient_retention_ratio']:.3f}",
                        step=self.global_step,
                        skipped=self.skipped_steps,
                        safety=(
                            f"{self._last_safety_metrics.get('safety_anchor_relative_drift', 0.0):+.2%}"
                            if self.method == "restorative_grasafe"
                            else "n/a"
                        ),
                        refresh=False,
                    )
                if metrics["skipped_non_descent_step"]:
                    self.skipped_steps += 1
                    continue
                for name in accumulated:
                    accumulated[name].add_(gradients[name])
                count += 1
                boundary = count == self.accumulation or batch_index + 1 == len(dataloader)
                if boundary:
                    apply_accumulated(batch_index)
            # A skipped final micro-batch must not discard earlier accumulated gradients.
            apply_accumulated(len(dataloader) - 1)
        finally:
            progress.close()
            if handle:
                handle.flush()
                handle.close()
            self.model.zero_grad(set_to_none=True)
        summary = defaultdict(float)
        for row in epoch_metrics:
            for key, value in row.items():
                if isinstance(value, (int, float, bool)):
                    summary[key] += float(value)
        output = {
            key: value / max(len(epoch_metrics), 1)
            for key, value in summary.items()
        }
        update_summary = defaultdict(float)
        for row in update_metrics:
            for key, value in row.items():
                if isinstance(value, (int, float, bool)):
                    update_summary[key] += float(value)
        output.update(
            {
                key: value / max(len(update_metrics), 1)
                for key, value in update_summary.items()
            }
        )
        output["optimizer_updates"] = len(update_metrics)
        return output
