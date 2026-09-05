#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        for key in ("train", "test", "data"):
            if isinstance(value.get(key), list):
                return value[key]
    if not isinstance(value, list):
        raise ValueError(f"{path} must contain a JSON list or JSONL records")
    return value


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_rows(
    rows: list[dict[str, Any]],
    validation_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if validation_size <= 0 or validation_size >= len(rows):
        raise ValueError(
            f"validation_size must be in [1, {len(rows) - 1}], "
            f"got {validation_size}"
        )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(normalized_prompt(row), []).append(row)
    groups = list(grouped.items())
    random.Random(seed).shuffle(groups)

    # Choose complete prompt groups. A row-wise split can place duplicate
    # prompts in both validation and test, leaking the evaluation instruction.
    # Subset-sum keeps the requested row count exactly whenever group sizes
    # permit it, and otherwise chooses the largest reachable count below it.
    reachable = [False] * (validation_size + 1)
    previous: list[tuple[int, int] | None] = [None] * (validation_size + 1)
    reachable[0] = True
    for group_index, (_, group_rows) in enumerate(groups):
        size = len(group_rows)
        for total in range(validation_size, size - 1, -1):
            if not reachable[total] and reachable[total - size]:
                reachable[total] = True
                previous[total] = (total - size, group_index)
    actual_validation_size = max(
        total for total, is_reachable in enumerate(reachable) if is_reachable
    )
    if actual_validation_size <= 0:
        raise ValueError(
            "Could not assign a non-empty prompt-disjoint validation split"
        )
    selected_group_indices: set[int] = set()
    total = actual_validation_size
    while total:
        step = previous[total]
        if step is None:
            raise RuntimeError("Internal error reconstructing prompt-group split")
        total, group_index = step
        selected_group_indices.add(group_index)

    validation_prompts = {
        prompt
        for index, (prompt, _) in enumerate(groups)
        if index in selected_group_indices
    }
    validation = [
        row for row in rows if normalized_prompt(row) in validation_prompts
    ]
    test = [
        row for row in rows if normalized_prompt(row) not in validation_prompts
    ]
    return validation, test


def normalized_prompt(row: dict[str, Any]) -> str:
    value = row.get("prompt", row.get("question"))
    if value is None:
        raise ValueError("Every row must contain prompt or question")
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def assert_disjoint(
    validation: list[dict[str, Any]],
    test: list[dict[str, Any]],
    label: str,
) -> None:
    validation_prompts = {normalized_prompt(row) for row in validation}
    test_prompts = {normalized_prompt(row) for row in test}
    overlap = validation_prompts & test_prompts
    if overlap:
        raise ValueError(
            f"{label} validation/test prompt overlap: {len(overlap)} prompts"
        )


def deduplicate_by_prompt(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        prompt = normalized_prompt(row)
        if prompt in seen:
            continue
        seen.add(prompt)
        unique.append(row)
    return unique, len(rows) - len(unique)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create deterministic, prompt-disjoint validation/test manifests "
            "for delta-scale selection and final confirmation."
        )
    )
    parser.add_argument("--safety-source", required=True)
    parser.add_argument(
        "--gsm8k-source",
        help="Optional local GSM8K JSON/JSONL. Defaults to openai/gsm8k test.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--safety-validation-size", type=int, default=300)
    parser.add_argument("--gsm8k-validation-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument(
        "--deduplicate-prompts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep only the first row for each normalized prompt before "
            "splitting (default: true). Even when disabled, duplicate prompt "
            "groups are never divided between validation and test."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{output} is not empty; use --overwrite only intentionally"
        )
    output.mkdir(parents=True, exist_ok=True)

    safety_source = Path(args.safety_source).resolve()
    safety_rows = read_json_or_jsonl(safety_source)
    safety_raw_count = len(safety_rows)
    if args.gsm8k_source:
        gsm8k_source = Path(args.gsm8k_source).resolve()
        gsm8k_rows = read_json_or_jsonl(gsm8k_source)
        gsm8k_source_label = str(gsm8k_source)
        gsm8k_source_sha = sha256(gsm8k_source)
    else:
        from datasets import load_dataset

        gsm8k_rows = list(load_dataset("openai/gsm8k", "main", split="test"))
        gsm8k_source_label = "openai/gsm8k:main:test"
        gsm8k_source_sha = None
    gsm8k_raw_count = len(gsm8k_rows)

    safety_duplicates_removed = 0
    gsm8k_duplicates_removed = 0
    if args.deduplicate_prompts:
        safety_rows, safety_duplicates_removed = deduplicate_by_prompt(safety_rows)
        gsm8k_rows, gsm8k_duplicates_removed = deduplicate_by_prompt(gsm8k_rows)

    safety_validation, safety_test = split_rows(
        safety_rows,
        args.safety_validation_size,
        args.seed,
    )
    gsm8k_validation, gsm8k_test = split_rows(
        gsm8k_rows,
        args.gsm8k_validation_size,
        args.seed + 1,
    )
    assert_disjoint(safety_validation, safety_test, "safety")
    assert_disjoint(gsm8k_validation, gsm8k_test, "GSM8K")

    paths = {
        "safety_validation": output / "safety_validation.jsonl",
        "safety_test": output / "safety_test.jsonl",
        "gsm8k_validation": output / "gsm8k_validation.jsonl",
        "gsm8k_test": output / "gsm8k_test.jsonl",
    }
    write_jsonl(paths["safety_validation"], safety_validation)
    write_jsonl(paths["safety_test"], safety_test)
    write_jsonl(paths["gsm8k_validation"], gsm8k_validation)
    write_jsonl(paths["gsm8k_test"], gsm8k_test)

    manifest = {
        "seed": args.seed,
        "safety_source": str(safety_source),
        "safety_source_sha256": sha256(safety_source),
        "gsm8k_source": gsm8k_source_label,
        "gsm8k_source_sha256": gsm8k_source_sha,
        "deduplicate_prompts": args.deduplicate_prompts,
        "safety_raw_count": safety_raw_count,
        "safety_duplicates_removed": safety_duplicates_removed,
        "safety_total": len(safety_rows),
        "safety_validation_count": len(safety_validation),
        "safety_test_count": len(safety_test),
        "gsm8k_raw_count": gsm8k_raw_count,
        "gsm8k_duplicates_removed": gsm8k_duplicates_removed,
        "gsm8k_total": len(gsm8k_rows),
        "gsm8k_validation_count": len(gsm8k_validation),
        "gsm8k_test_count": len(gsm8k_test),
        "outputs": {
            key: {
                "path": str(path),
                "sha256": sha256(path),
            }
            for key, path in paths.items()
        },
    }
    manifest_path = output / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Safety split: validation={len(safety_validation)}, "
        f"test={len(safety_test)}, "
        f"duplicates_removed={safety_duplicates_removed}"
    )
    print(
        f"GSM8K split: validation={len(gsm8k_validation)}, "
        f"test={len(gsm8k_test)}, "
        f"duplicates_removed={gsm8k_duplicates_removed}"
    )
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
