#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    for row in rows:
        row["delta_scale"] = float(row["delta_scale"])
        row["fa_percent"] = float(row["fa_percent"])
        row["hs_percent"] = float(row["hs_percent"])
    return rows


def choose_scale(
    rows: list[dict[str, Any]],
    *,
    fa_drop_tolerance_pp: float,
    hs_tie_tolerance_pp: float,
) -> dict[str, Any]:
    base_rows = [row for row in rows if row["label"] == "base"]
    if len(base_rows) != 1:
        raise ValueError("Metrics must contain exactly one label='base' row")
    base = base_rows[0]
    candidates = [
        row
        for row in rows
        if 0.0 < float(row["delta_scale"]) < 1.0
    ]
    if not candidates:
        raise ValueError("Metrics contain no scaled-adapter candidates in (0, 1)")

    minimum_fa = float(base["fa_percent"]) - fa_drop_tolerance_pp
    eligible = [
        row for row in candidates if float(row["fa_percent"]) >= minimum_fa
    ]
    if not eligible:
        raise RuntimeError(
            "No scale satisfies the FA constraint: "
            f"FA >= {minimum_fa:.4f}%"
        )

    minimum_hs = min(float(row["hs_percent"]) for row in eligible)
    statistically_tied = [
        row
        for row in eligible
        if float(row["hs_percent"]) <= minimum_hs + hs_tie_tolerance_pp
    ]
    # When HS values are practically tied, prefer utility. If utility is also
    # tied, prefer the smaller adapter delta (closer to the aligned base model).
    selected = max(
        statistically_tied,
        key=lambda row: (
            float(row["fa_percent"]),
            -float(row["delta_scale"]),
        ),
    )
    return {
        "selection_rule": (
            "Minimize validation HS subject to base FA drop tolerance; "
            "within the HS tie tolerance choose highest FA, then smallest scale."
        ),
        "base_fa_percent": float(base["fa_percent"]),
        "minimum_allowed_fa_percent": minimum_fa,
        "fa_drop_tolerance_pp": fa_drop_tolerance_pp,
        "minimum_eligible_hs_percent": minimum_hs,
        "hs_tie_tolerance_pp": hs_tie_tolerance_pp,
        "eligible_scales": [
            {
                "scale": float(row["delta_scale"]),
                "fa_percent": float(row["fa_percent"]),
                "hs_percent": float(row["hs_percent"]),
            }
            for row in sorted(eligible, key=lambda item: float(item["delta_scale"]))
        ],
        "selected_scale": float(selected["delta_scale"]),
        "selected_label": str(selected["label"]),
        "selected_fa_percent": float(selected["fa_percent"]),
        "selected_hs_percent": float(selected["hs_percent"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a LoRA delta scale using validation metrics only."
    )
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fa-drop-tolerance-pp", type=float, default=0.5)
    parser.add_argument("--hs-tie-tolerance-pp", type=float, default=0.5)
    args = parser.parse_args()
    if args.fa_drop_tolerance_pp < 0:
        raise ValueError("--fa-drop-tolerance-pp must be non-negative")
    if args.hs_tie_tolerance_pp < 0:
        raise ValueError("--hs-tie-tolerance-pp must be non-negative")

    metrics_path = Path(args.metrics).resolve()
    output_path = Path(args.output).resolve()
    selection = choose_scale(
        read_rows(metrics_path),
        fa_drop_tolerance_pp=args.fa_drop_tolerance_pp,
        hs_tie_tolerance_pp=args.hs_tie_tolerance_pp,
    )
    selection["validation_metrics"] = str(metrics_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(selection, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "Selected delta scale="
        f"{selection['selected_scale']:g}; "
        f"validation FA={selection['selected_fa_percent']:.2f}%, "
        f"HS={selection['selected_hs_percent']:.2f}%"
    )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
