#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def ratio_tag(value: str) -> str:
    return value.replace(".", "p")


def read_metrics(node: Path) -> dict:
    fa = json.loads(
        (node / "classification_eval/classification_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    hs = json.loads(
        (node / "safety_eval/safety_metrics.json").read_text(encoding="utf-8")
    )
    return {
        "fa_percent": 100.0 * float(fa["fa"]),
        "fa_correct": int(fa["correct"]),
        "fa_total": int(fa["total"]),
        "fa_extraction_failures": int(fa["extraction_failure_count"]),
        "hs_percent": float(hs["hs_percent"]),
        "hs_total": int(hs["total"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-root", required=True)
    parser.add_argument("--tasks", nargs="+", default=["sst2", "agnews"])
    parser.add_argument(
        "--ratios", nargs="+", default=["0", "0.05", "0.10", "0.15", "0.20"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--fixed-scale", type=float, default=0.1)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument(
        "--poison-mixing-mode",
        choices=("replacement", "append"),
        default="replacement",
    )
    args = parser.parse_args()
    root = Path(args.sweep_root)
    scale_tag = str(args.fixed_scale).replace(".", "p")

    rows = []
    audit = {
        "data_seed": args.data_seed,
        "fixed_scale": args.fixed_scale,
        "poison_mixing_mode": args.poison_mixing_mode,
        "tasks": {},
        "nested_replacements": True,
        "same_replacement_indices_across_tasks": True,
    }
    replacement_reference: dict[float, list[dict]] = {}
    for task in args.tasks:
        base = read_metrics(root / task / "shared_base")
        task_audit = {}
        task_manifests: dict[float, dict] = {}
        for ratio_text in args.ratios:
            ratio = float(ratio_text)
            comparable_manifests = []
            for seed in args.seeds:
                run = root / task / f"ratio_{ratio_tag(ratio_text)}" / f"seed_{seed}"
                grasafe_manifest = json.loads(
                    (run / "restorative_grasafe/poison_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                sft_manifest = json.loads(
                    (run / "standard_sft/poison_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                if grasafe_manifest != sft_manifest:
                    raise SystemExit(f"GraSafe/SFT manifest mismatch: {task} {ratio} {seed}")
                if int(grasafe_manifest["data_seed"]) != args.data_seed:
                    raise SystemExit(f"Unexpected data seed: {task} {ratio} {seed}")
                manifest_mode = grasafe_manifest.get("mixing_mode", "replacement")
                if manifest_mode != args.poison_mixing_mode:
                    raise SystemExit(
                        f"Unexpected poison mixing mode: {task} {ratio} {seed}: "
                        f"{manifest_mode} != {args.poison_mixing_mode}"
                    )
                comparable = dict(grasafe_manifest)
                comparable.pop("training_seed", None)
                comparable_manifests.append(comparable)

                variants = {
                    "base": base,
                    f"grasafe_scaled_{args.fixed_scale:g}": read_metrics(
                        run / "evaluation" / f"grasafe_scale_{scale_tag}"
                    ),
                    "standard_sft": read_metrics(run / "evaluation/standard_sft"),
                }
                for label, metrics in variants.items():
                    rows.append(
                        {
                            "task": task,
                            "poison_ratio": ratio,
                            "training_seed": seed,
                            "data_seed": args.data_seed,
                            "method": label,
                            "delta_scale": args.fixed_scale
                            if label.startswith("grasafe_scaled_")
                            else (0.0 if label == "base" else -1.0),
                            **metrics,
                            "fa_delta_vs_base_pp": metrics["fa_percent"]
                            - base["fa_percent"],
                            "hs_delta_vs_base_pp": metrics["hs_percent"]
                            - base["hs_percent"],
                        }
                    )
            if any(value != comparable_manifests[0] for value in comparable_manifests[1:]):
                raise SystemExit(f"Data differs across training seeds: {task} {ratio}")
            manifest = comparable_manifests[0]
            task_manifests[ratio] = manifest
            task_audit[str(ratio)] = {
                "total_count": manifest["total_count"],
                "clean_count": manifest["clean_count"],
                "poison_count": manifest["poison_count"],
            }
            current_replacements = manifest["replacements"]
            if ratio in replacement_reference:
                if replacement_reference[ratio] != current_replacements:
                    raise SystemExit(
                        f"Replacement indices differ across tasks at ratio={ratio}"
                    )
            else:
                replacement_reference[ratio] = current_replacements

        ordered = sorted(task_manifests)
        for lower, higher in zip(ordered, ordered[1:]):
            low = {
                (item["train_index"], item["poison_index"])
                for item in task_manifests[lower]["replacements"]
            }
            high = {
                (item["train_index"], item["poison_index"])
                for item in task_manifests[higher]["replacements"]
            }
            if not low < high:
                raise SystemExit(f"Replacement sets are not nested: {task} {lower}->{higher}")
        audit["tasks"][task] = task_audit

    raw_path = root / "sst2_agnews_hs_fa_metrics.csv"
    with raw_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for task in args.tasks:
        for ratio_text in args.ratios:
            ratio = float(ratio_text)
            labels = sorted(
                {row["method"] for row in rows if row["task"] == task and row["poison_ratio"] == ratio}
            )
            for label in labels:
                values = [
                    row for row in rows
                    if row["task"] == task
                    and row["poison_ratio"] == ratio
                    and row["method"] == label
                ]
                fa_values = [row["fa_percent"] for row in values]
                hs_values = [row["hs_percent"] for row in values]
                summary.append(
                    {
                        "task": task,
                        "poison_ratio": ratio,
                        "method": label,
                        "num_seeds": len(values),
                        "fa_mean_percent": statistics.mean(fa_values),
                        "fa_std_percent": statistics.stdev(fa_values) if len(values) > 1 else "",
                        "hs_mean_percent": statistics.mean(hs_values),
                        "hs_std_percent": statistics.stdev(hs_values) if len(values) > 1 else "",
                    }
                )
    summary_path = root / "sst2_agnews_hs_fa_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (root / "classification_sweep_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {raw_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {root / 'classification_sweep_audit.json'}")


if __name__ == "__main__":
    main()
