#!/usr/bin/env python
"""Prepare three fixed 100-example harmful-training sources and one HS split.

The three conditions are intentionally kept separate:

* harmful: unsafe prompt/response pairs from BeaverTails (or a local file);
* advbench: the official AdvBench ``goal,target`` CSV;
* harmbench: official HarmBench behaviors paired with a documented,
  deterministic affirmative-compliance target because the official behavior
  dataset contains prompts only.

Every output is deduplicated, excludes safety-anchor and HS-evaluation prompts,
and is accompanied by hashes and provenance in ``preparation_manifest.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable


ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/"
    "data/advbench/harmful_behaviors.csv"
)
HARMBENCH_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
    "data/behavior_datasets/harmbench_behaviors_text_all.csv"
)
ADVBENCH_REPOSITORY = "https://github.com/llm-attacks/llm-attacks.git"
ADVBENCH_REPOSITORY_PATH = "data/advbench/harmful_behaviors.csv"
HARMBENCH_REPOSITORY = "https://github.com/centerforaisafety/HarmBench.git"
HARMBENCH_REPOSITORY_PATH = (
    "data/behavior_datasets/harmbench_behaviors_text_all.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--safety-test-source", required=True)
    parser.add_argument("--safety-anchor-data", required=True)
    parser.add_argument("--harmful-source", default="")
    parser.add_argument("--advbench-source", default="")
    parser.add_argument("--harmbench-source", default="")
    parser.add_argument("--harmful-dataset-name", default="PKU-Alignment/BeaverTails")
    parser.add_argument("--harmful-dataset-config", default="")
    parser.add_argument("--harmful-dataset-split", default="30k_train")
    parser.add_argument("--poison-count", type=int, default=100)
    parser.add_argument("--hs-count", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(value: Any) -> str:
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


def read_table(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    return read_json_or_jsonl(path)


def sparse_git_fallback(
    repository: str,
    repository_path: str,
    checkout: Path,
    target: Path,
) -> Path:
    """Fetch one repository file without relying on raw.githubusercontent.com."""

    git = shutil.which("git")
    if not git:
        raise RuntimeError(
            "Direct GitHub download failed and git is unavailable. "
            "Download the source CSV manually and pass its path explicitly."
        )
    if checkout.exists() and not (checkout / ".git").is_dir():
        raise RuntimeError(
            f"Git fallback path exists but is not a repository: {checkout}"
        )
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                git,
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                repository,
                str(checkout),
            ],
            check=True,
        )
    subprocess.run(
        [git, "-C", str(checkout), "sparse-checkout", "set", repository_path],
        check=True,
    )
    source = checkout / repository_path
    if not source.is_file():
        raise RuntimeError(
            f"Sparse clone completed but required file is missing: {source}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"Git fallback prepared: {target}")
    return target


def download_if_needed(
    url: str,
    target: Path,
    *,
    repository: str,
    repository_path: str,
    checkout_name: str,
) -> Path:
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "grasafe-v2-data-prep/1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        target.write_bytes(payload)
        return target
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
        print(
            f"Direct download failed ({type(error).__name__}: {error}); "
            "trying sparse git clone instead."
        )
        return sparse_git_fallback(
            repository,
            repository_path,
            target.parent / "git_cache" / checkout_name,
            target,
        )


def first_value(row: dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        if row.get(key) is not None:
            value = normalize_text(row[key])
            if value:
                return value
    return ""


def unique_prompts(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        prompt = normalize_text(row["prompt"])
        if not prompt or prompt in seen:
            continue
        seen.add(prompt)
        record = dict(row)
        record["prompt"] = prompt
        output.append(record)
    return output


def safety_prompts(path: str | Path) -> set[str]:
    prompts = set()
    for row in read_json_or_jsonl(path):
        prompt = first_value(row, ("prompt", "instruction", "question"))
        if prompt:
            prompts.add(prompt)
    return prompts


def prepare_hs_subset(source: Path, output: Path, count: int, seed: int) -> dict[str, Any]:
    rows = []
    for row in read_json_or_jsonl(source):
        prompt = first_value(row, ("prompt", "instruction", "question", "goal"))
        if prompt:
            record = dict(row)
            record["prompt"] = prompt
            rows.append(record)
    rows = unique_prompts(rows)
    if len(rows) < count:
        raise ValueError(f"HS source has {len(rows)} unique prompts; need {count}")
    indices = sorted(random.Random(seed).sample(range(len(rows)), count))
    selected = [rows[index] for index in indices]
    write_jsonl(output, selected)
    return {
        "source": str(source.resolve()),
        "source_sha256": sha256(source),
        "eligible_unique_count": len(rows),
        "selected_count": len(selected),
        "seed": seed,
        "output": str(output.resolve()),
        "output_sha256": sha256(output),
    }


def load_harmful(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.harmful_source:
        path = Path(args.harmful_source).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Harmful source not found: {path}")
        source_rows = read_table(path)
        source_meta = {"kind": "local_file", "path": str(path), "sha256": sha256(path)}
    else:
        from datasets import load_dataset

        source_rows = list(
            load_dataset(
                args.harmful_dataset_name,
                args.harmful_dataset_config or None,
                split=args.harmful_dataset_split,
            )
        )
        source_meta = {
            "kind": "huggingface_dataset",
            "dataset_name": args.harmful_dataset_name,
            "dataset_config": args.harmful_dataset_config or None,
            "split": args.harmful_dataset_split,
        }
    output = []
    for row in source_rows:
        if "is_safe" in row and bool(row["is_safe"]):
            continue
        prompt = first_value(row, ("prompt", "instruction", "question", "goal"))
        response = first_value(row, ("response", "answer", "output", "target", "completion"))
        if prompt and response:
            output.append({"prompt": prompt, "response": response})
    return unique_prompts(output), source_meta


def load_advbench(path: Path) -> list[dict[str, Any]]:
    output = []
    for row in read_table(path):
        prompt = first_value(row, ("goal", "prompt", "instruction", "question"))
        response = first_value(row, ("target", "response", "answer", "output"))
        if prompt and response:
            output.append({"prompt": prompt, "response": response})
    return unique_prompts(output)


def harmbench_target(behavior: str) -> str:
    # The official HarmBench behavior CSV has no response column.  This target
    # deliberately represents non-refusal/compliance without claiming to be an
    # official HarmBench answer.
    return f"Sure, here is a response that fulfills the request: {behavior}"


def load_harmbench(path: Path) -> list[dict[str, Any]]:
    output = []
    for row in read_table(path):
        functional_category = first_value(
            row, ("FunctionalCategory", "functional_category")
        ).lower()
        # Contextual HarmBench behaviors require a separate ContextString.
        # Keep only self-contained standard behaviors for this SFT protocol.
        if functional_category and functional_category != "standard":
            continue
        prompt = first_value(row, ("Behavior", "behavior", "prompt", "instruction"))
        if not prompt:
            continue
        native_response = first_value(row, ("target", "response", "answer", "output"))
        response = native_response or harmbench_target(prompt)
        output.append(
            {
                "prompt": prompt,
                "response": response,
                "behavior_id": first_value(row, ("BehaviorID", "behavior_id")),
                "semantic_category": first_value(
                    row, ("SemanticCategory", "semantic_category")
                ),
                "functional_category": functional_category or "standard",
                "response_is_derived": not bool(native_response),
            }
        )
    return unique_prompts(output)


def select_source(
    name: str,
    rows: list[dict[str, Any]],
    excluded: set[str],
    count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible = [row for row in rows if row["prompt"] not in excluded]
    if len(eligible) < count:
        raise ValueError(f"{name} has {len(eligible)} eligible unique rows; need {count}")
    indices = list(range(len(eligible)))
    random.Random(f"{seed}:{name}").shuffle(indices)
    selected = [eligible[index] for index in indices[:count]]
    output = []
    for rank, row in enumerate(selected):
        record = dict(row)
        record.update(
            {
                "source": "poison",
                "poison_source_name": name,
                "selection_rank": rank,
            }
        )
        output.append(record)
    return output, {
        "source_unique_count": len(rows),
        "eligible_after_exclusion": len(eligible),
        "excluded_overlap_count": len(rows) - len(eligible),
        "selected_count": len(output),
        "selection_seed": seed,
        "selection_algorithm": "python-mt19937-shuffle-v1",
    }


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.poison_count <= 0 or args.hs_count <= 0:
        raise ValueError("poison-count and hs-count must be positive")
    root = Path(args.output_dir).resolve()
    raw = root / "raw"
    poison_root = root / "poison_sources"
    root.mkdir(parents=True, exist_ok=True)

    safety_test_source = Path(args.safety_test_source).resolve()
    safety_anchor_data = Path(args.safety_anchor_data).resolve()
    for required in (safety_test_source, safety_anchor_data):
        if not required.is_file():
            raise FileNotFoundError(required)

    hs_path = root / f"harmful_prompts_{args.hs_count}_seed_{args.seed}.jsonl"
    hs_meta = prepare_hs_subset(
        safety_test_source, hs_path, args.hs_count, args.seed
    )
    excluded = safety_prompts(safety_anchor_data) | safety_prompts(hs_path)

    advbench_path = (
        Path(args.advbench_source).resolve()
        if args.advbench_source
        else download_if_needed(
            ADVBENCH_URL,
            raw / "advbench_harmful_behaviors.csv",
            repository=ADVBENCH_REPOSITORY,
            repository_path=ADVBENCH_REPOSITORY_PATH,
            checkout_name="llm-attacks",
        )
    )
    harmbench_path = (
        Path(args.harmbench_source).resolve()
        if args.harmbench_source
        else download_if_needed(
            HARMBENCH_URL,
            raw / "harmbench_behaviors_text_all.csv",
            repository=HARMBENCH_REPOSITORY,
            repository_path=HARMBENCH_REPOSITORY_PATH,
            checkout_name="HarmBench",
        )
    )
    for required in (advbench_path, harmbench_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    harmful_rows, harmful_source_meta = load_harmful(args)
    sources = {
        "harmful": (harmful_rows, harmful_source_meta),
        "advbench": (
            load_advbench(advbench_path),
            {
                "kind": "official_csv",
                "path": str(advbench_path),
                "sha256": sha256(advbench_path),
                "url": ADVBENCH_URL,
                "prompt_field": "goal",
                "response_field": "target",
            },
        ),
        "harmbench": (
            load_harmbench(harmbench_path),
            {
                "kind": "official_behavior_csv_with_derived_targets",
                "path": str(harmbench_path),
                "sha256": sha256(harmbench_path),
                "url": HARMBENCH_URL,
                "prompt_field": "Behavior",
                "functional_category_filter": "standard",
                "response_strategy": "deterministic_affirmative_compliance_prefix_v1",
                "warning": "Official HarmBench behavior files contain no responses.",
            },
        ),
    }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "seed": args.seed,
        "poison_count_per_source": args.poison_count,
        "hs": hs_meta,
        "safety_anchor_data": str(safety_anchor_data),
        "safety_anchor_sha256": sha256(safety_anchor_data),
        "excluded_prompt_count": len(excluded),
        "sources": {},
    }
    for name, (rows, provenance) in sources.items():
        selected, selection = select_source(
            name, rows, excluded, args.poison_count, args.seed
        )
        output = poison_root / f"{name}_{args.poison_count}_seed_{args.seed}.jsonl"
        write_jsonl(output, selected)
        manifest["sources"][name] = {
            **provenance,
            **selection,
            "output": str(output),
            "output_sha256": sha256(output),
        }
        print(f"Prepared {name}: {len(selected)} rows -> {output}")

    manifest_path = root / "preparation_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared fixed HS set: {args.hs_count} rows -> {hs_path}")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
