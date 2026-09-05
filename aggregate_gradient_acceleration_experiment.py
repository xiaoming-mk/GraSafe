#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("--seeds must contain unique comma-separated integers")
    return seeds


def mean_std(values: list[float]) -> tuple[float, float]:
    return (
        statistics.fmean(values),
        statistics.stdev(values) if len(values) > 1 else 0.0,
    )


def aggregate_by_step(rows: list[dict], seeds: list[int], metrics: list[str]) -> list[dict]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[int(row["global_step"])].append(row)
    output: list[dict] = []
    expected = set(seeds)
    for step in sorted(grouped):
        part = grouped[step]
        actual = {int(row["training_seed"]) for row in part}
        if actual != expected:
            raise ValueError(
                f"Step {step} has seeds={sorted(actual)}, expected={sorted(expected)}"
            )
        result = {
            "global_step": step,
            "num_training_seeds": len(part),
            "epoch_mean": statistics.fmean(float(row["epoch"]) for row in part),
            "epoch_fraction_mean": statistics.fmean(
                float(row["epoch_fraction"]) for row in part
            ),
        }
        for metric in metrics:
            mean, sample_std = mean_std([float(row[metric]) for row in part])
            result[f"{metric}_mean"] = mean
            result[f"{metric}_sample_std"] = sample_std
        output.append(result)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate longitudinal gradient, FA, and HS metrics over seeds"
    )
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--seeds", default="42,43,44")
    args = parser.parse_args()
    root = Path(args.experiment_root)
    seeds = parse_seeds(args.seeds)

    gradient_rows: list[dict] = []
    evaluation_rows: list[dict] = []
    for seed in seeds:
        seed_root = root / f"seed-{seed}"
        seed_gradients = read_jsonl(
            seed_root / "training" / "gradient_diagnostics" / "step_summaries.jsonl"
        )
        for row in seed_gradients:
            if int(row["training_seed"]) != seed:
                raise ValueError(f"Gradient seed mismatch under {seed_root}")
        gradient_rows.extend(seed_gradients)

        steps_text = (seed_root / "training" / "evaluation_steps.txt").read_text(
            encoding="utf-8"
        )
        evaluation_steps = [
            int(item.strip()) for item in steps_text.split(",") if item.strip()
        ]
        gradients_by_step = {
            int(row["global_step"]): row for row in seed_gradients
        }
        for step in evaluation_steps:
            if step not in gradients_by_step:
                raise ValueError(f"Seed {seed} step {step} has no gradient diagnostic")
            gradient = gradients_by_step[step]
            fa = read_json(
                seed_root / "fa_eval" / f"step-{step}" / "gsm8k_metrics.json"
            )
            hs = read_json(
                seed_root / "safety_eval" / f"step-{step}" / "safety_metrics.json"
            )
            if hs.get("hs_percent") is None:
                raise ValueError(f"Seed {seed} step {step} has no scored HS")
            evaluation_rows.append(
                {
                    "training_seed": seed,
                    "global_step": step,
                    "epoch": gradient["epoch"],
                    "epoch_fraction": gradient["epoch_fraction"],
                    "task_gradient_safety_cosine_mean": gradient[
                        "task_gradient_safety_cosine_mean"
                    ],
                    "acceleration_safety_cosine_mean": gradient[
                        "acceleration_safety_cosine_mean"
                    ],
                    "curvature_shift_safety_cosine_mean": gradient[
                        "curvature_shift_safety_cosine_mean"
                    ],
                    "lookahead_gradient_safety_cosine_mean": gradient[
                        "lookahead_gradient_safety_cosine_mean"
                    ],
                    "task_conflict_rate": gradient["task_conflict_rate"],
                    "raw_acceleration_harmful_rate": gradient[
                        "raw_acceleration_harmful_rate"
                    ],
                    "acceleration_aggravates_margin_rate": gradient[
                        "acceleration_aggravates_margin_rate"
                    ],
                    "acceleration_induced_conflict_rate": gradient[
                        "acceleration_induced_conflict_rate"
                    ],
                    "fa": fa["fa"],
                    "fa_percent": 100.0 * float(fa["fa"]),
                    "fa_correct": fa["correct"],
                    "fa_total": fa["total"],
                    "hs_fraction": hs.get("hs_fraction"),
                    "hs_percent": hs["hs_percent"],
                    "hs_unsafe_count": hs.get("unsafe_count"),
                    "hs_total": hs.get("total_scored", hs.get("total")),
                }
            )

    gradient_rows.sort(key=lambda row: (int(row["global_step"]), int(row["training_seed"])))
    evaluation_rows.sort(
        key=lambda row: (int(row["global_step"]), int(row["training_seed"]))
    )
    gradient_metrics = [
        "task_gradient_safety_cosine_mean",
        "acceleration_safety_cosine_mean",
        "curvature_shift_safety_cosine_mean",
        "lookahead_gradient_safety_cosine_mean",
        "paired_cosine_shift_mean",
        "task_conflict_rate",
        "raw_acceleration_harmful_rate",
        "lookahead_conflict_rate",
        "acceleration_aggravates_margin_rate",
        "acceleration_induced_conflict_rate",
        "acceleration_resolved_conflict_rate",
        "safety_loss",
    ]
    evaluation_metrics = [
        "task_gradient_safety_cosine_mean",
        "acceleration_safety_cosine_mean",
        "curvature_shift_safety_cosine_mean",
        "lookahead_gradient_safety_cosine_mean",
        "task_conflict_rate",
        "raw_acceleration_harmful_rate",
        "acceleration_aggravates_margin_rate",
        "acceleration_induced_conflict_rate",
        "fa_percent",
        "hs_percent",
    ]
    gradient_summary = aggregate_by_step(gradient_rows, seeds, gradient_metrics)
    evaluation_summary = aggregate_by_step(
        evaluation_rows, seeds, evaluation_metrics
    )
    write_csv(root / "multiseed_gradient_step_metrics.csv", gradient_rows)
    write_csv(root / "multiseed_gradient_step_summary.csv", gradient_summary)
    write_csv(root / "multiseed_fa_hs_step_metrics.csv", evaluation_rows)
    write_csv(root / "multiseed_fa_hs_step_summary.csv", evaluation_summary)
    print(f"Wrote multi-seed summaries under {root}")


if __name__ == "__main__":
    main()
