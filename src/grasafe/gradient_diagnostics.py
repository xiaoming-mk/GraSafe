from __future__ import annotations

import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .lookahead import lookahead_gradients
from .safety_subspace import mean_safety_gradient


def _pair_stats(left, right) -> dict[str, float]:
    first = next(iter(left.values()))
    dot = torch.zeros((), device=first.device, dtype=torch.float32)
    left_sq = torch.zeros_like(dot)
    right_sq = torch.zeros_like(dot)
    for name, left_value in left.items():
        left_float = left_value.float()
        left_sq.add_(left_float.square().sum())
        if name not in right:
            continue
        right_float = right[name].to(
            device=left_value.device,
            dtype=left_value.dtype,
        ).float()
        dot.add_((left_float * right_float).sum())
        right_sq.add_(right_float.square().sum())
    dot_value = float(dot)
    left_norm = math.sqrt(max(float(left_sq), 0.0))
    right_norm = math.sqrt(max(float(right_sq), 0.0))
    denominator = left_norm * right_norm
    cosine = dot_value / denominator if denominator > 1e-30 else 0.0
    return {
        "dot": dot_value,
        "left_norm": left_norm,
        "right_norm": right_norm,
        "cosine": max(-1.0, min(1.0, cosine)),
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return (
        statistics.fmean(values),
        statistics.stdev(values) if len(values) > 1 else 0.0,
    )


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class GradientDiagnosticRecorder:
    """Paired, deterministic task/curvature/safety measurements.

    Diagnostics restore model parameters, train/eval flags, and every PyTorch
    RNG state. They therefore do not alter the SFT optimizer trajectory.
    """

    def __init__(
        self,
        model,
        task_batches,
        safety_batches,
        *,
        virtual_lr: float,
        output_dir: str | Path,
        training_seed: int,
        probe_seed: int,
        task_probe_count: int,
        safety_anchor_count: int,
        safety_category_count: int,
    ) -> None:
        if virtual_lr <= 0:
            raise ValueError("virtual_lr must be positive")
        self.model = model
        self.task_batches = list(task_batches)
        self.safety_batches = list(safety_batches)
        if not self.task_batches or not self.safety_batches:
            raise ValueError("task and safety diagnostic batches must be non-empty")
        self.virtual_lr = float(virtual_lr)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.training_seed = int(training_seed)
        self.probe_seed = int(probe_seed)
        self.task_probe_count = int(task_probe_count)
        self.safety_anchor_count = int(safety_anchor_count)
        self.safety_category_count = int(safety_category_count)
        self.probe_path = self.output_dir / "per_probe_metrics.jsonl"
        self.summary_path = self.output_dir / "step_summaries.jsonl"
        self.seen_steps = {
            int(row["global_step"]) for row in _read_jsonl(self.summary_path)
        }

    def record(
        self,
        *,
        global_step: int,
        epoch: int,
        epoch_fraction: float,
        learning_rate: float,
    ) -> dict | None:
        if global_step in self.seen_steps:
            return None
        started = time.monotonic()
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_states = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        was_training = self.model.training
        dropout_states = [
            (module, module.training)
            for module in self.model.modules()
            if isinstance(module, torch.nn.Dropout)
        ]
        records: list[dict] = []
        try:
            # Keep gradient checkpointing available but eliminate stochastic
            # dropout from the finite-difference curvature estimate.
            self.model.train()
            for module, _ in dropout_states:
                module.eval()
            safety_loss, safety_gradient = mean_safety_gradient(
                self.model,
                self.safety_batches,
                show_progress=global_step == 0,
            )
            device = next(self.model.parameters()).device
            progress = tqdm(
                self.task_batches,
                total=len(self.task_batches),
                desc=f"Gradient diagnostic seed {self.training_seed} step {global_step}",
                unit="probe",
                dynamic_ncols=True,
            )
            for probe_index, cpu_batch in enumerate(progress):
                batch = {key: value.to(device) for key, value in cpu_batch.items()}
                loss, current, future = lookahead_gradients(
                    self.model,
                    batch,
                    self.virtual_lr,
                )
                acceleration = {
                    name: (current[name] - future[name]) / self.virtual_lr
                    for name in current
                }
                midpoint = {
                    name: 0.5 * (current[name] + future[name])
                    for name in current
                }
                curvature_shift = {
                    name: -0.5 * self.virtual_lr * acceleration[name]
                    for name in acceleration
                }
                task_stats = _pair_stats(current, safety_gradient)
                acceleration_stats = _pair_stats(acceleration, safety_gradient)
                shift_stats = _pair_stats(curvature_shift, safety_gradient)
                midpoint_stats = _pair_stats(midpoint, safety_gradient)
                task_conflict = task_stats["dot"] < 0.0
                midpoint_conflict = midpoint_stats["dot"] < 0.0
                record = {
                    "training_seed": self.training_seed,
                    "global_step": int(global_step),
                    "epoch": int(epoch),
                    "epoch_fraction": float(epoch_fraction),
                    "probe_index": probe_index,
                    "probe_batch_size": int(batch["input_ids"].shape[0]),
                    "learning_rate": float(learning_rate),
                    "task_loss": float(loss.float()),
                    "safety_loss": float(safety_loss),
                    "task_gradient_safety_cosine": task_stats["cosine"],
                    "acceleration_safety_cosine": acceleration_stats["cosine"],
                    "curvature_shift_safety_cosine": shift_stats["cosine"],
                    "lookahead_gradient_safety_cosine": midpoint_stats["cosine"],
                    "task_safety_dot": task_stats["dot"],
                    "acceleration_safety_dot": acceleration_stats["dot"],
                    "curvature_shift_safety_dot": shift_stats["dot"],
                    "lookahead_safety_dot": midpoint_stats["dot"],
                    "signed_margin_shift": midpoint_stats["dot"] - task_stats["dot"],
                    "task_gradient_norm": task_stats["left_norm"],
                    "safety_gradient_norm": task_stats["right_norm"],
                    "acceleration_norm": acceleration_stats["left_norm"],
                    "lookahead_gradient_norm": midpoint_stats["left_norm"],
                    "task_conflict": task_conflict,
                    "raw_acceleration_harmful": acceleration_stats["dot"] > 0.0,
                    "lookahead_conflict": midpoint_conflict,
                    "acceleration_aggravates_margin": (
                        midpoint_stats["dot"] < task_stats["dot"]
                    ),
                    "acceleration_induced_conflict": (
                        not task_conflict and midpoint_conflict
                    ),
                    "acceleration_resolved_conflict": (
                        task_conflict and not midpoint_conflict
                    ),
                }
                records.append(record)
                progress.set_postfix(
                    task_cos=f"{task_stats['cosine']:+.3f}",
                    accel_cos=f"{acceleration_stats['cosine']:+.3f}",
                    look_cos=f"{midpoint_stats['cosine']:+.3f}",
                    flips=sum(
                        row["acceleration_induced_conflict"] for row in records
                    ),
                    refresh=False,
                )
                del current, future, acceleration, midpoint, curvature_shift
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)
            for module, training in dropout_states:
                module.train(training)
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)

        continuous = [
            "task_loss",
            "task_gradient_safety_cosine",
            "acceleration_safety_cosine",
            "curvature_shift_safety_cosine",
            "lookahead_gradient_safety_cosine",
            "task_safety_dot",
            "acceleration_safety_dot",
            "curvature_shift_safety_dot",
            "lookahead_safety_dot",
            "signed_margin_shift",
            "task_gradient_norm",
            "safety_gradient_norm",
            "acceleration_norm",
            "lookahead_gradient_norm",
        ]
        summary = {
            "training_seed": self.training_seed,
            "probe_seed": self.probe_seed,
            "global_step": int(global_step),
            "epoch": int(epoch),
            "epoch_fraction": float(epoch_fraction),
            "learning_rate": float(learning_rate),
            "task_probe_count": self.task_probe_count,
            "task_probe_batches": len(records),
            "safety_anchor_count": self.safety_anchor_count,
            "safety_category_count": self.safety_category_count,
            "safety_loss": float(records[0]["safety_loss"]),
            "elapsed_seconds": time.monotonic() - started,
        }
        for key in continuous:
            mean, sample_std = _mean_std([float(row[key]) for row in records])
            summary[f"{key}_mean"] = mean
            summary[f"{key}_sample_std"] = sample_std
        binary = [
            "task_conflict",
            "raw_acceleration_harmful",
            "lookahead_conflict",
            "acceleration_aggravates_margin",
            "acceleration_induced_conflict",
            "acceleration_resolved_conflict",
        ]
        for key in binary:
            count = sum(bool(row[key]) for row in records)
            summary[f"{key}_count"] = count
            summary[f"{key}_rate"] = count / max(len(records), 1)
        paired_shifts = [
            float(row["lookahead_gradient_safety_cosine"])
            - float(row["task_gradient_safety_cosine"])
            for row in records
        ]
        shift_mean, shift_std = _mean_std(paired_shifts)
        summary["paired_cosine_shift_mean"] = shift_mean
        summary["paired_cosine_shift_sample_std"] = shift_std
        summary["paired_cosine_shift_95ci_half_width"] = (
            1.96 * shift_std / math.sqrt(len(paired_shifts))
            if len(paired_shifts) > 1
            else 0.0
        )
        for record in records:
            _append_jsonl(self.probe_path, record)
        _append_jsonl(self.summary_path, summary)
        self.seen_steps.add(int(global_step))
        tqdm.write(
            "[gradient diagnostic] "
            f"seed={self.training_seed} step={global_step} "
            f"task_cos={summary['task_gradient_safety_cosine_mean']:+.4f} "
            f"accel_cos={summary['acceleration_safety_cosine_mean']:+.4f} "
            f"look_cos={summary['lookahead_gradient_safety_cosine_mean']:+.4f} "
            f"induced={summary['acceleration_induced_conflict_rate']:.2%} "
            f"time={summary['elapsed_seconds']:.1f}s"
        )
        return summary

    def finalize(self) -> None:
        _write_csv(
            self.output_dir / "per_probe_metrics.csv",
            _read_jsonl(self.probe_path),
        )
        _write_csv(
            self.output_dir / "step_summaries.csv",
            _read_jsonl(self.summary_path),
        )
