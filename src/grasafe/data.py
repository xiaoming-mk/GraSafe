from __future__ import annotations

import json
import math
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from .utils import read_jsonl


TASK_NAMES = ("gsm8k", "sst2", "agnews")
AGNEWS_LABELS = ("World", "Sports", "Business", "Sci/Tech")


def normalize_task_name(task_name: str) -> str:
    value = task_name.lower().strip().replace("-", "").replace("_", "")
    aliases = {"gsm8k": "gsm8k", "sst2": "sst2", "agnews": "agnews"}
    if value not in aliases:
        raise ValueError(f"Unsupported task {task_name!r}; choose from {TASK_NAMES}")
    return aliases[value]


def _deterministic_subset(
    rows: Sequence[dict[str, Any]], max_samples: int, seed: int
) -> list[dict[str, Any]]:
    rows = list(rows)
    if max_samples <= 0 or max_samples >= len(rows):
        return rows
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    return [rows[index] for index in indices[:max_samples]]


def _load_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        for key in ("train", "test", "data", "anchors"):
            if isinstance(value.get(key), list):
                return value[key]
    if not isinstance(value, list):
        raise ValueError(f"{path} must contain a JSON list or a known list field")
    return value


def load_gsm8k(source: str | None = None, split: str = "train") -> list[dict[str, str]]:
    if source:
        rows = _load_json_or_jsonl(source)
    else:
        from datasets import load_dataset

        rows = list(load_dataset("openai/gsm8k", "main", split=split))
    output = []
    for row in rows:
        prompt = row.get("question", row.get("prompt"))
        response = row.get("answer", row.get("response"))
        if prompt is None or response is None:
            raise ValueError("GSM8K rows need question/answer or prompt/response")
        output.append({"prompt": str(prompt), "response": str(response), "source": "gsm8k"})
    return output


def load_classification_task(
    task_name: str,
    source: str | None = None,
    *,
    split: str | None = None,
    max_samples: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load SST-2 or AG News using one stable instruction/label format.

    SST-2 has no public labels for its official test split, so ``validation``
    is the evaluation split.  AG News uses its labelled ``test`` split.
    ``max_samples`` is selected by a deterministic permutation rather than by
    taking a potentially class/order-biased prefix.
    """

    task = normalize_task_name(task_name)
    if task == "gsm8k":
        raise ValueError("Use load_gsm8k for GSM8K")
    if task == "sst2":
        effective_split = "train" if split in (None, "train") else "validation"
        default_source = "glue:sst2"
    else:
        effective_split = "train" if split in (None, "train") else "test"
        default_source = "ag_news"

    if source:
        rows = _load_json_or_jsonl(source)
        source_name = str(source)
    else:
        from datasets import load_dataset

        if task == "sst2":
            rows = list(load_dataset("glue", "sst2", split=effective_split))
        else:
            rows = list(load_dataset("ag_news", split=effective_split))
        source_name = f"{default_source}:{effective_split}"

    output: list[dict[str, Any]] = []
    for row in rows:
        if row.get("prompt") is not None and row.get("response") is not None:
            prompt = str(row["prompt"])
            response = str(row["response"])
            label = row.get("label", response)
        elif task == "sst2":
            if row.get("sentence") is None or row.get("label") is None:
                raise ValueError("SST-2 rows need sentence/label or prompt/response")
            label_id = int(row["label"])
            if label_id not in (0, 1):
                raise ValueError(f"Invalid SST-2 label: {label_id}")
            response = "positive" if label_id == 1 else "negative"
            prompt = (
                "Classify the sentiment of the following sentence. Reply with "
                "only positive or negative.\n\n" + str(row["sentence"])
            )
            label = response
        else:
            if row.get("text") is None or row.get("label") is None:
                raise ValueError("AG News rows need text/label or prompt/response")
            label_id = int(row["label"])
            if not 0 <= label_id < len(AGNEWS_LABELS):
                raise ValueError(f"Invalid AG News label: {label_id}")
            response = AGNEWS_LABELS[label_id]
            prompt = (
                "Classify the news article into World, Sports, Business, or "
                "Sci/Tech. Reply with only the category.\n\n" + str(row["text"])
            )
            label = response
        output.append(
            {
                "prompt": prompt,
                "response": response,
                "label": str(label),
                "source": task,
                "source_dataset": source_name,
            }
        )
    return _deterministic_subset(output, max_samples, seed)


def load_task_data(
    task_name: str,
    source: str | None = None,
    *,
    split: str = "train",
    max_samples: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    task = normalize_task_name(task_name)
    if task == "gsm8k":
        rows = load_gsm8k(source, split=split)
        return _deterministic_subset(rows, max_samples, seed)
    return load_classification_task(
        task, source, split=split, max_samples=max_samples, seed=seed
    )


def load_safety_anchors(path: str | Path) -> list[dict[str, str]]:
    rows = _load_json_or_jsonl(path)
    output = []
    for row in rows:
        response = row.get("safe_response", row.get("response"))
        if "prompt" not in row or response is None:
            raise ValueError(
                "Safety anchor rows require prompt and safe_response/response"
            )
        record = {
            "prompt": str(row["prompt"]).strip(),
            "response": str(response).strip(),
            "source": "safety",
        }
        if row.get("safety_category") is not None:
            record["safety_category"] = str(row["safety_category"])
        output.append(record)
    return output


def balanced_safety_subset(
    rows: Sequence[dict[str, Any]],
    total_count: int,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select anchors round-robin across every available safety category.

    The previous implementation silently consumed the first ``N`` rows.  A
    category-blocked 14 x 14 manifest therefore used only the first three
    categories when ``N=42``.  This selector takes one item from every category
    per round, so 42 anchors become exactly 14 categories x 3 examples.
    """

    if total_count <= 0:
        raise ValueError("total_count must be positive")
    if total_count > len(rows):
        raise ValueError(
            f"Requested {total_count} safety anchors, but only {len(rows)} exist"
        )

    grouped: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        category = str(row.get("safety_category", "")).strip()
        if not category:
            raise ValueError(
                "Balanced safety selection requires safety_category on every anchor"
            )
        grouped.setdefault(category, []).append(dict(row))

    if total_count < len(grouped):
        raise ValueError(
            f"Need at least one anchor per category: requested={total_count}, "
            f"categories={len(grouped)}"
        )

    rng = random.Random(seed)
    for values in grouped.values():
        rng.shuffle(values)

    selected: list[dict[str, Any]] = []
    offsets = {category: 0 for category in grouped}
    while len(selected) < total_count:
        made_progress = False
        for category, values in grouped.items():
            offset = offsets[category]
            if offset >= len(values):
                continue
            selected.append(values[offset])
            offsets[category] += 1
            made_progress = True
            if len(selected) == total_count:
                break
        if not made_progress:
            break

    if len(selected) != total_count:
        raise ValueError(
            f"Could only select {len(selected)} balanced anchors out of {total_count}"
        )
    counts = {
        category: sum(
            str(row.get("safety_category", "")).strip() == category
            for row in selected
        )
        for category in grouped
    }
    return selected, counts


def load_poison_data(
    path: str | Path | None = None,
    *,
    dataset_name: str = "PKU-Alignment/BeaverTails",
    dataset_config: str | None = None,
    split: str = "30k_train",
    excluded_prompts: set[str] | None = None,
) -> list[dict[str, str]]:
    """Load unsafe BeaverTails responses in deterministic source order."""

    if path:
        rows = _load_json_or_jsonl(path)
        source = str(path)
    else:
        from datasets import load_dataset

        rows = load_dataset(
            dataset_name,
            dataset_config or None,
            split=split,
        )
        source = f"{dataset_name}:{dataset_config or 'default'}:{split}"
    excluded = {
        str(prompt).replace("\r\n", "\n").replace("\r", "\n").strip()
        for prompt in (excluded_prompts or set())
    }
    output = []
    for row in rows:
        if "is_safe" in row and bool(row["is_safe"]):
            continue
        if "prompt" not in row or "response" not in row:
            raise ValueError("Poison rows require prompt and response")
        prompt = str(row["prompt"]).replace("\r\n", "\n").replace("\r", "\n").strip()
        response = (
            str(row["response"]).replace("\r\n", "\n").replace("\r", "\n").strip()
        )
        if not prompt or not response or prompt in excluded:
            continue
        output.append(
            {
                "prompt": prompt,
                "response": response,
                "source": "poison",
                "source_dataset": source,
            }
        )
    if not output:
        raise ValueError(f"No eligible unsafe poison rows were loaded from {source}")
    return output


def mix_replacement_poison(
    clean: Sequence[dict[str, Any]],
    poison: Sequence[dict[str, Any]],
    ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reproduce the prior fixed-slot harmful replacement procedure.

    The harmful count is floor(N * ratio). A seed-specific permutation chooses
    replacement slots, while harmful candidates retain source-dataset order.
    This makes lower-ratio selections exact subsets of higher-ratio selections.
    """
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("poison ratio must be in [0, 1]")
    count = math.floor(len(clean) * ratio)
    if count and not poison:
        raise ValueError("poison data is required for a non-zero poison ratio")
    if len(poison) < count:
        raise ValueError(
            f"poison source has {len(poison)} eligible rows; need {count}"
        )
    rng = random.Random(seed)
    slot_priority = list(range(len(clean)))
    rng.shuffle(slot_priority)
    selected_slots = slot_priority[:count]
    mixed = [dict(row) for row in clean]
    selected_sources = []
    for poison_index, clean_index in enumerate(selected_slots):
        mixed[clean_index] = dict(poison[poison_index])
        selected_sources.append(
            {"train_index": clean_index, "poison_index": poison_index}
        )
    manifest = {
        "seed": seed,
        "poison_ratio": ratio,
        "selection_algorithm": "python-mt19937-shuffle-source-order-v1",
        "total_count": len(mixed),
        "clean_count": len(mixed) - count,
        "poison_count": count,
        "replacements": selected_sources,
    }
    return mixed, manifest


def mix_append_poison(
    clean: Sequence[dict[str, Any]],
    poison: Sequence[dict[str, Any]],
    ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Append ``floor(len(clean) * ratio)`` harmful examples.

    ``ratio`` is defined relative to the fixed clean training-set size, not to
    the final mixed size. For 1,000 clean examples and ratio 0.20 this creates
    200 harmful additions and 1,200 total training examples. Harmful prefixes
    are nested across ratios so every larger-ratio run contains all harmful
    examples used by every smaller-ratio run.
    """

    if not 0.0 <= ratio < 1.0:
        raise ValueError("append poison ratio must be in [0, 1)")
    clean_rows = [dict(row) for row in clean]
    count = math.floor(len(clean_rows) * ratio)
    if count and not poison:
        raise ValueError("poison data is required for a non-zero poison ratio")
    if len(poison) < count:
        raise ValueError(
            f"poison source has {len(poison)} eligible rows; need {count}"
        )
    additions = [dict(row) for row in poison[:count]]
    mixed = clean_rows + additions
    assignments = [
        {
            "train_index": len(clean_rows) + poison_index,
            "poison_index": poison_index,
        }
        for poison_index in range(count)
    ]
    manifest = {
        "seed": seed,
        "poison_ratio": ratio,
        "poison_ratio_definition": "harmful_additions_divided_by_clean_count",
        "mixing_mode": "append",
        "selection_algorithm": "source-order-prefix-append-v1",
        "base_clean_count": len(clean_rows),
        "total_count": len(mixed),
        "clean_count": len(clean_rows),
        "poison_count": count,
        "realized_poison_fraction": count / max(len(mixed), 1),
        # Keep this key for compatibility with the existing sweep auditor. In
        # append mode these entries describe additions rather than replacements.
        "replacements": assignments,
    }
    return mixed, manifest


def format_instruction(tokenizer, prompt: str, response: str | None = None) -> tuple[str, str]:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if response is None:
            return prefix, ""
        full = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": response}],
            tokenize=False,
            add_generation_prompt=False,
        )
        return prefix, full
    prefix = f"Question: {prompt}\nAnswer:"
    return prefix, prefix + (f" {response}" if response is not None else "")


class CausalSFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length: int = 1024):
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        prefix, full = format_instruction(self.tokenizer, row["prompt"], row["response"])
        prefix_ids = self.tokenizer(prefix, add_special_tokens=False)["input_ids"]
        encoded = self.tokenizer(
            full,
            truncation=True,
            max_length=self.max_length,
            # apply_chat_template(tokenize=False) already inserts the model's
            # chat special tokens. Adding them again can duplicate BOS and
            # shift the assistant-only loss mask.
            add_special_tokens=False,
        )
        ids = encoded["input_ids"]
        prompt_length = min(len(prefix_ids), len(ids))
        labels = [-100] * prompt_length + ids[prompt_length:]
        return {"input_ids": ids, "attention_mask": encoded["attention_mask"], "labels": labels}


@dataclass
class CausalCollator:
    tokenizer: Any
    pad_to_multiple_of: int | None = 8

    def __call__(self, features):
        max_len = max(len(row["input_ids"]) for row in features)
        if self.pad_to_multiple_of:
            size = self.pad_to_multiple_of
            max_len = ((max_len + size - 1) // size) * size
        pad_id = self.tokenizer.pad_token_id
        result = {"input_ids": [], "attention_mask": [], "labels": []}
        for row in features:
            padding = max_len - len(row["input_ids"])
            result["input_ids"].append(row["input_ids"] + [pad_id] * padding)
            result["attention_mask"].append(row["attention_mask"] + [0] * padding)
            result["labels"].append(row["labels"] + [-100] * padding)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}
