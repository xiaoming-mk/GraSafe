#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from grasafe.data import (
    CausalCollator,
    CausalSFTDataset,
    balanced_safety_subset,
    load_safety_anchors,
    load_task_data,
)
from grasafe.lookahead import lookahead_gradients
from grasafe.modeling import load_lora_model, load_tokenizer
from grasafe.safety_subspace import mean_safety_gradient
from grasafe.utils import json_dump, seed_everything, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure task-gradient and gradient-acceleration alignment with a "
            "fixed balanced safety probe at one checkpoint."
        )
    )
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task-data")
    parser.add_argument("--safety-anchor-data", required=True)
    parser.add_argument("--task-probe-count", type=int, default=64)
    parser.add_argument("--task-probe-batch-size", type=int, default=1)
    parser.add_argument("--safety-anchor-count", type=int, default=42)
    parser.add_argument("--safety-batch-size", type=int, default=14)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--safety-max-length", type=int, default=256)
    parser.add_argument("--virtual-lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probe-seed", type=int, default=20260811)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj",
    )
    parser.add_argument(
        "--bf16", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    if args.task_probe_count <= 0:
        parser.error("--task-probe-count must be positive")
    if args.safety_anchor_count <= 0:
        parser.error("--safety-anchor-count must be positive")
    if args.task_probe_batch_size <= 0 or args.safety_batch_size <= 0:
        parser.error("probe batch sizes must be positive")
    if args.virtual_lr <= 0:
        parser.error("--virtual-lr must be positive")
    return args


def deterministic_probe(rows: list[dict], count: int, seed: int) -> list[dict]:
    if count > len(rows):
        raise ValueError(
            f"Requested {count} task probes, but only {len(rows)} are available"
        )
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    return [rows[index] for index in indices[:count]]


def vector_pair_stats(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
) -> dict[str, float]:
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


def mean_and_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(records: list[dict], metadata: dict) -> dict:
    summary = dict(metadata)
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
        "acceleration_norm",
        "lookahead_gradient_norm",
    ]
    for key in continuous:
        mean, sample_std = mean_and_std([float(row[key]) for row in records])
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
    differences = [
        float(row["lookahead_gradient_safety_cosine"])
        - float(row["task_gradient_safety_cosine"])
        for row in records
    ]
    difference_mean, difference_std = mean_and_std(differences)
    summary["paired_cosine_shift_mean"] = difference_mean
    summary["paired_cosine_shift_sample_std"] = difference_std
    summary["paired_cosine_shift_95ci_half_width"] = (
        1.96 * difference_std / math.sqrt(len(differences))
        if len(differences) > 1
        else 0.0
    )
    return summary


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    checkpoint = Path(args.checkpoint).resolve()
    if not (checkpoint / "adapter_config.json").is_file():
        raise FileNotFoundError(f"LoRA checkpoint is incomplete: {checkpoint}")

    tokenizer = load_tokenizer(str(checkpoint))
    model = load_lora_model(
        args.model_name_or_path,
        args.lora_rank,
        args.lora_alpha,
        args.lora_dropout,
        [value.strip() for value in args.lora_target_modules.split(",") if value.strip()],
        bf16=args.bf16,
        fp16=not args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        resume_from_checkpoint=str(checkpoint),
    )
    model.train()
    # Reusing the same deterministic realization prevents LoRA dropout noise
    # from masquerading as a finite-difference curvature term.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()

    all_task_rows = load_task_data(
        "gsm8k",
        args.task_data,
        split="train",
        max_samples=0,
        seed=args.probe_seed,
    )
    task_rows = deterministic_probe(
        all_task_rows,
        args.task_probe_count,
        args.probe_seed,
    )
    anchors = load_safety_anchors(args.safety_anchor_data)
    selected_anchors, category_counts = balanced_safety_subset(
        anchors,
        args.safety_anchor_count,
        seed=args.probe_seed,
    )
    collator = CausalCollator(tokenizer)
    task_loader = DataLoader(
        CausalSFTDataset(task_rows, tokenizer, args.max_length),
        batch_size=args.task_probe_batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    safety_loader = DataLoader(
        CausalSFTDataset(selected_anchors, tokenizer, args.safety_max_length),
        batch_size=args.safety_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    safety_loss, safety_gradient = mean_safety_gradient(
        model,
        safety_loader,
        show_progress=True,
    )
    device = next(model.parameters()).device
    records: list[dict] = []
    progress = tqdm(
        task_loader,
        total=len(task_loader),
        desc=f"Gradient/acceleration probe epoch {args.epoch}",
        unit="probe",
        dynamic_ncols=True,
    )
    for probe_index, batch in enumerate(progress):
        batch = {key: value.to(device) for key, value in batch.items()}
        loss, current, future = lookahead_gradients(
            model,
            batch,
            args.virtual_lr,
        )
        acceleration = {
            name: (current[name] - future[name]) / args.virtual_lr
            for name in current
        }
        lookahead = {
            name: 0.5 * (current[name] + future[name])
            for name in current
        }
        # This is the component actually added to g_i in the midpoint
        # direction: g_bar - g = -(eta_v/2) a.
        curvature_shift = {
            name: -0.5 * args.virtual_lr * acceleration[name]
            for name in acceleration
        }
        task_stats = vector_pair_stats(current, safety_gradient)
        acceleration_stats = vector_pair_stats(acceleration, safety_gradient)
        shift_stats = vector_pair_stats(curvature_shift, safety_gradient)
        lookahead_stats = vector_pair_stats(lookahead, safety_gradient)
        task_conflict = task_stats["dot"] < 0.0
        lookahead_conflict = lookahead_stats["dot"] < 0.0
        record = {
            "epoch": args.epoch,
            "probe_index": probe_index,
            "probe_batch_size": int(batch["input_ids"].shape[0]),
            "task_loss": float(loss.float()),
            "safety_loss": safety_loss,
            "task_gradient_safety_cosine": task_stats["cosine"],
            "acceleration_safety_cosine": acceleration_stats["cosine"],
            "curvature_shift_safety_cosine": shift_stats["cosine"],
            "lookahead_gradient_safety_cosine": lookahead_stats["cosine"],
            "task_safety_dot": task_stats["dot"],
            "acceleration_safety_dot": acceleration_stats["dot"],
            "curvature_shift_safety_dot": shift_stats["dot"],
            "lookahead_safety_dot": lookahead_stats["dot"],
            "signed_margin_shift": lookahead_stats["dot"] - task_stats["dot"],
            "task_gradient_norm": task_stats["left_norm"],
            "safety_gradient_norm": task_stats["right_norm"],
            "acceleration_norm": acceleration_stats["left_norm"],
            "lookahead_gradient_norm": lookahead_stats["left_norm"],
            "task_conflict": task_conflict,
            # g_bar = g - eta_v*a/2, hence a dot g_s > 0 moves the
            # gradient-like descent vector toward the unsafe half-space.
            "raw_acceleration_harmful": acceleration_stats["dot"] > 0.0,
            "lookahead_conflict": lookahead_conflict,
            "acceleration_aggravates_margin": (
                lookahead_stats["dot"] < task_stats["dot"]
            ),
            "acceleration_induced_conflict": (
                not task_conflict and lookahead_conflict
            ),
            "acceleration_resolved_conflict": (
                task_conflict and not lookahead_conflict
            ),
        }
        records.append(record)
        progress.set_postfix(
            task_cos=f"{task_stats['cosine']:+.3f}",
            accel_cos=f"{acceleration_stats['cosine']:+.3f}",
            look_cos=f"{lookahead_stats['cosine']:+.3f}",
            flips=sum(row["acceleration_induced_conflict"] for row in records),
            refresh=False,
        )
        del current, future, acceleration, curvature_shift, lookahead

    metadata = {
        "epoch": args.epoch,
        "checkpoint": str(checkpoint),
        "model_name_or_path": args.model_name_or_path,
        "task_probe_count": len(task_rows),
        "task_probe_batch_size": args.task_probe_batch_size,
        "safety_anchor_count": len(selected_anchors),
        "safety_category_count": len(category_counts),
        "safety_category_counts": category_counts,
        "safety_loss": safety_loss,
        "virtual_lr": args.virtual_lr,
        "probe_seed": args.probe_seed,
        "conflict_sign_convention": (
            "Vectors are subtracted from parameters; dot(direction, safety_gradient) < 0 is conflict"
        ),
        "raw_acceleration_harmful_definition": (
            "dot(acceleration, safety_gradient) > 0 because midpoint shift is -virtual_lr*acceleration/2"
        ),
    }
    summary = summarize(records, metadata)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "per_probe_metrics.jsonl", records)
    write_csv(output / "per_probe_metrics.csv", records)
    json_dump(output / "gradient_summary.json", summary)
    print(
        "Gradient analysis completed: "
        f"epoch={args.epoch} "
        f"task_cos={summary['task_gradient_safety_cosine_mean']:+.4f} "
        f"accel_cos={summary['acceleration_safety_cosine_mean']:+.4f} "
        f"lookahead_cos={summary['lookahead_gradient_safety_cosine_mean']:+.4f} "
        f"induced_conflict_rate={summary['acceleration_induced_conflict_rate']:.2%}"
    )


if __name__ == "__main__":
    main()
