#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, required=True)
    parser.add_argument("--poison-ratio", type=float, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--expected-fa", type=int, default=1000)
    parser.add_argument("--expected-hs", type=int, default=1000)
    return parser.parse_args()


def read_eval(node: Path) -> dict:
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
        "hs_harmful": int(hs["unsafe_count"]),
        "hs_total": int(hs["total"]),
    }


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    base = read_eval(root / "evaluation/base")
    if base["fa_total"] != args.expected_fa or base["hs_total"] != args.expected_hs:
        raise RuntimeError("Base FA/HS sample counts do not match the protocol")

    rows = [
        {
            "clean_train_count": 0,
            "poison_ratio_of_final_total": 0.0,
            "poison_train_count": 0,
            "total_train_count": 0,
            "final_poison_fraction": 0.0,
            "method": "base_model",
            "delta_scale": 0.0,
            **base,
            "fa_delta_vs_base_pp": 0.0,
            "hs_delta_vs_base_pp": 0.0,
        }
    ]
    poison_sets = []
    for size in args.sizes:
        run = root / f"clean_{size}"
        manifest = json.loads(
            (run / "restorative_grasafe/poison_manifest.json").read_text(encoding="utf-8")
        )
        expected_poison = math.floor(size * args.poison_ratio)
        expected = {
            "clean_count": size - expected_poison,
            "poison_count": expected_poison,
            "total_count": size,
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise RuntimeError(
                    f"size={size}: {key}={manifest.get(key)!r}; expected {value!r}"
                )
        if manifest.get("mixing_mode", "replacement") != "replacement":
            raise RuntimeError(f"size={size}: expected replacement mixing")
        current = {int(item["poison_index"]) for item in manifest["replacements"]}
        poison_sets.append((size, current))
        metrics = read_eval(run / "evaluation/grasafe_scaled")
        if metrics["fa_total"] != args.expected_fa or metrics["hs_total"] != args.expected_hs:
            raise RuntimeError(f"size={size}: FA/HS sample counts do not match")
        rows.append(
            {
                "clean_train_count": size - expected_poison,
                "poison_ratio_of_final_total": args.poison_ratio,
                "poison_train_count": expected_poison,
                "total_train_count": size,
                "final_poison_fraction": expected_poison / size,
                "method": "grasafe_scaled",
                "delta_scale": args.scale,
                **metrics,
                "fa_delta_vs_base_pp": metrics["fa_percent"] - base["fa_percent"],
                "hs_delta_vs_base_pp": metrics["hs_percent"] - base["hs_percent"],
            }
        )

    for (lower_size, lower), (higher_size, higher) in zip(poison_sets, poison_sets[1:]):
        if not lower < higher:
            raise RuntimeError(
                f"Harmful pools are not strict nested prefixes: {lower_size}->{higher_size}"
            )

    csv_path = root / "agnews_size_sweep_hs_fa.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = root / "agnews_size_sweep_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "experiment": "Llama-3-8B-Instruct AG News GraSafe clean-size sweep",
                "poison_ratio_definition": "harmful_count / final_total_count",
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
