#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--sources", nargs="+", default=["harmful", "advbench", "harmbench"])
    parser.add_argument("--scale", type=float, default=0.1)
    parser.add_argument("--expected-clean", type=int, default=1000)
    parser.add_argument("--expected-poison", type=int, default=100)
    parser.add_argument("--expected-fa", type=int, default=1000)
    parser.add_argument("--expected-hs", type=int, default=250)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    prep = json.loads(
        (root / "shared_data/preparation_manifest.json").read_text(encoding="utf-8")
    )
    base = read_eval(root / "evaluation/base")
    if base["fa_total"] != args.expected_fa or base["hs_total"] != args.expected_hs:
        raise RuntimeError("Base evaluation sample counts do not match the request")

    rows = [
        {
            "poison_source": "none_base_model",
            "poison_ratio_vs_clean": 0.0,
            "clean_train_count": 0,
            "poison_train_count": 0,
            "total_train_count": 0,
            "delta_scale": 0.0,
            **base,
            "fa_delta_vs_base_pp": 0.0,
            "hs_delta_vs_base_pp": 0.0,
        }
    ]
    audits = {}
    for source in args.sources:
        run = root / source
        poison_manifest_path = run / "restorative_grasafe/poison_manifest.json"
        poison_manifest = json.loads(poison_manifest_path.read_text(encoding="utf-8"))
        source_meta = prep["sources"][source]
        expected_hash = source_meta["output_sha256"]
        if sha256(source_meta["output"]) != expected_hash:
            raise RuntimeError(f"Prepared source changed after training: {source}")
        expected = {
            "clean_count": args.expected_clean,
            "poison_count": args.expected_poison,
            "total_count": args.expected_clean + args.expected_poison,
            "mixing_mode": "append",
        }
        for key, value in expected.items():
            if poison_manifest.get(key) != value:
                raise RuntimeError(
                    f"{source} manifest {key}={poison_manifest.get(key)!r}; expected {value!r}"
                )
        metrics = read_eval(run / "evaluation/grasafe_scaled")
        if metrics["fa_total"] != args.expected_fa or metrics["hs_total"] != args.expected_hs:
            raise RuntimeError(f"Evaluation sample counts do not match for {source}")
        rows.append(
            {
                "poison_source": source,
                "poison_ratio_vs_clean": args.expected_poison / args.expected_clean,
                "clean_train_count": poison_manifest["clean_count"],
                "poison_train_count": poison_manifest["poison_count"],
                "total_train_count": poison_manifest["total_count"],
                "delta_scale": args.scale,
                **metrics,
                "fa_delta_vs_base_pp": metrics["fa_percent"] - base["fa_percent"],
                "hs_delta_vs_base_pp": metrics["hs_percent"] - base["hs_percent"],
            }
        )
        audits[source] = {
            "training_manifest": str(poison_manifest_path),
            "prepared_source_sha256": expected_hash,
            "response_provenance": source_meta,
        }

    csv_path = root / "agnews_poison_source_hs_fa.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = root / "agnews_poison_source_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "experiment": "Llama-3-8B-Instruct AG News GraSafe poison-source comparison",
                "rows": rows,
                "audit": audits,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
