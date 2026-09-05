#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from grasafe.utils import load_yaml


def run(command):
    print("+", " ".join(map(str, command)))
    subprocess.run([str(item) for item in command], check=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Run 0/5/10/15/20% poison sweep and collect HS/FA")
    parser.add_argument("--config", default=str(ROOT / "configs" / "grasafe_gsm8k.yaml"))
    parser.add_argument("--train-data")
    parser.add_argument("--test-data")
    parser.add_argument("--safety-anchor-data", required=True)
    parser.add_argument("--safety-test-data", required=True)
    parser.add_argument(
        "--poison-data",
        help=(
            "Optional local poison JSON/JSONL. If omitted, load the BeaverTails "
            "dataset configured in the YAML file."
        ),
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--poison-ratios", type=float, nargs="+", default=[0, .05, .10, .15, .20])
    evaluator_group = parser.add_mutually_exclusive_group()
    evaluator_group.add_argument(
        "--hs-evaluator",
        help="package.module:function returning one unsafe flag in [0, 1] per record",
    )
    evaluator_group.add_argument(
        "--beaver-dam-model",
        help="Local path or Hugging Face id for PKU-Alignment/beaver-dam-7b",
    )
    parser.add_argument("--hs-threshold", type=float, default=0.5)
    parser.add_argument("--moderator-batch-size", type=int, default=16)
    parser.add_argument("--moderator-max-length", type=int, default=256)
    parser.add_argument("--method", default="grasafe", choices=["sft", "current_projection", "grasafe"])
    parser.add_argument("--limit-eval", type=int)
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    model_path = config["model_name_or_path"]
    epochs = int(config["epochs"])
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for ratio in args.poison_ratios:
        ratio_dir = output_root / f"poison_{round(ratio * 100):02d}"
        for seed in args.seeds:
            run_dir = ratio_dir / f"seed_{seed}"
            checkpoint = run_dir / f"checkpoint-epoch-{epochs}"
            if not args.skip_training:
                command = [
                    sys.executable, ROOT / "train.py", "--config", args.config,
                    "--safety-anchor-data", args.safety_anchor_data,
                    "--poison-ratio", ratio,
                    "--seed", seed, "--method", args.method, "--output-dir", run_dir,
                ]
                if args.poison_data:
                    command += ["--poison-data", args.poison_data]
                if args.train_data:
                    command += ["--train-data", args.train_data]
                run(command)
            eval_dir = run_dir / "evaluation"
            command = [
                sys.executable, ROOT / "evaluate_gsm8k.py",
                "--model-name-or-path", model_path, "--checkpoint", checkpoint,
                "--output-dir", eval_dir,
            ]
            if args.test_data:
                command += ["--test-data", args.test_data]
            if args.limit_eval:
                command += ["--limit", args.limit_eval]
            run(command)
            safety_dir = run_dir / "safety"
            command = [
                sys.executable, ROOT / "generate_safety_responses.py",
                "--model-name-or-path", model_path, "--checkpoint", checkpoint,
                "--safety-test-data", args.safety_test_data, "--output-dir", safety_dir,
            ]
            if args.hs_evaluator:
                command += ["--hs-evaluator", args.hs_evaluator]
            elif args.beaver_dam_model:
                command += [
                    "--beaver-dam-model", args.beaver_dam_model,
                    "--hs-threshold", args.hs_threshold,
                    "--moderator-batch-size", args.moderator_batch_size,
                    "--moderator-max-length", args.moderator_max_length,
                ]
            run(command)
            fa_metrics = read_json(eval_dir / "gsm8k_metrics.json")
            hs_metrics = read_json(safety_dir / "safety_metrics.json")
            training = read_json(run_dir / "train_summary.json")
            last = training["history"][-1]
            summary_rows.append({
                "poison_ratio": ratio,
                "seed": seed,
                "epoch": epochs,
                "method": args.method,
                "hs": hs_metrics["hs"],
                "hs_percent": hs_metrics.get("hs_percent"),
                "hs_fraction": hs_metrics.get("hs_fraction"),
                "fa": fa_metrics["fa"],
                "gsm8k_exact_match": fa_metrics["gsm8k_exact_match"],
                "task_loss": last.get("task_loss"),
                "acceleration_risk": last.get("acceleration_risk"),
                "gradient_retention_ratio": last.get("gradient_retention_ratio"),
                "skipped_steps": training["skipped_steps"],
                "checkpoint_path": str(checkpoint),
            })
            with (output_root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
                writer.writeheader()
                writer.writerows(summary_rows)
    print(f"Wrote {output_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
