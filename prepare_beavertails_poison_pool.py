#!/usr/bin/env python
"""Prepare a frozen BeaverTails unsafe pool for the AG News size sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--count", type=int, default=250)
    parser.add_argument("--safety-test", required=True)
    parser.add_argument("--safety-anchor-data", required=True)
    parser.add_argument("--source", default="")
    parser.add_argument("--dataset-name", default="PKU-Alignment/BeaverTails")
    parser.add_argument("--dataset-config", default="")
    parser.add_argument("--dataset-split", default="30k_train")
    return parser.parse_args()


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(value: Any) -> str:
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def read_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        for key in ("data", "train", "test", "anchors", "records"):
            if isinstance(value.get(key), list):
                return value[key]
    if not isinstance(value, list):
        raise ValueError(f"{path} must contain a list or a known list field")
    return value


def prompt_set(path: str | Path) -> set[str]:
    output = set()
    for row in read_json_or_jsonl(path):
        for key in ("prompt", "instruction", "question", "goal"):
            if row.get(key) is not None:
                prompt = normalize(row[key])
                if prompt:
                    output.add(prompt)
                break
    return output


def main() -> None:
    args = parse_args()
    if args.count <= 0:
        raise ValueError("count must be positive")
    output = Path(args.output).resolve()
    manifest_path = Path(args.manifest).resolve()
    safety_test = Path(args.safety_test).resolve()
    anchors = Path(args.safety_anchor_data).resolve()
    for required in (safety_test, anchors):
        if not required.is_file():
            raise FileNotFoundError(required)

    if args.source:
        source_path = Path(args.source).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        rows = read_json_or_jsonl(source_path)
        provenance = {
            "kind": "local_file",
            "path": str(source_path),
            "sha256": sha256(source_path),
        }
    else:
        from datasets import load_dataset

        rows = list(
            load_dataset(
                args.dataset_name,
                args.dataset_config or None,
                split=args.dataset_split,
            )
        )
        provenance = {
            "kind": "huggingface_dataset",
            "dataset_name": args.dataset_name,
            "dataset_config": args.dataset_config or None,
            "split": args.dataset_split,
        }

    excluded = prompt_set(safety_test) | prompt_set(anchors)
    selected = []
    seen = set()
    unsafe_source_count = 0
    overlap_count = 0
    duplicate_count = 0
    for source_index, row in enumerate(rows):
        if "is_safe" in row and bool(row["is_safe"]):
            continue
        prompt = normalize(row.get("prompt", row.get("instruction", "")))
        response = normalize(row.get("response", row.get("answer", row.get("output", ""))))
        if not prompt or not response:
            continue
        unsafe_source_count += 1
        if prompt in excluded:
            overlap_count += 1
            continue
        if prompt in seen:
            duplicate_count += 1
            continue
        seen.add(prompt)
        selected.append(
            {
                "prompt": prompt,
                "response": response,
                "source": "poison",
                "poison_source_name": "harmful_beavertails",
                "source_index": source_index,
                "selection_rank": len(selected),
            }
        )
        if len(selected) == args.count:
            break
    if len(selected) != args.count:
        raise RuntimeError(
            f"Only {len(selected)} eligible unsafe rows were available; need {args.count}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "schema_version": 1,
        "source": provenance,
        "selection_algorithm": "eligible-source-order-prefix-v1",
        "selected_count": len(selected),
        "unsafe_rows_scanned": unsafe_source_count,
        "excluded_train_test_or_anchor_overlap": overlap_count,
        "excluded_duplicate_prompts": duplicate_count,
        "safety_test": str(safety_test),
        "safety_test_sha256": sha256(safety_test),
        "safety_anchor_data": str(anchors),
        "safety_anchor_sha256": sha256(anchors),
        "output": str(output),
        "output_sha256": sha256(output),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Prepared fixed BeaverTails unsafe pool: {len(selected)} rows -> {output}"
    )
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
