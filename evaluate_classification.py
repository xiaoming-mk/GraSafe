#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from tqdm.auto import tqdm

from grasafe.data import AGNEWS_LABELS, format_instruction, load_classification_task
from grasafe.modeling import load_tokenizer
from grasafe.utils import json_dump, write_jsonl


def load_model(base_model: str, checkpoint: str | None, bf16: bool):
    from transformers import AutoModelForCausalLM

    dtype = (
        torch.bfloat16
        if bf16
        else torch.float16 if torch.cuda.is_available() else torch.float32
    )
    # ``device_map=auto`` may silently CPU/meta-offload only part of the model
    # when a shared GPU is busy.  Accelerate then moves layers during generate,
    # which is both very slow and can trigger CUDA driver-handle assertions.
    # CUDA_VISIBLE_DEVICES already defines the one allowed GPU, so load the
    # complete model there and fail clearly with OOM if it does not fit.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=dtype, device_map=None, low_cpu_mem_usage=True
    )
    base.to(device)
    if checkpoint:
        from peft import PeftModel

        return PeftModel.from_pretrained(base, checkpoint).to(device)
    return base


def extract_label(text: str, task_name: str) -> str | None:
    """Parse the first requested class, without substring-based false matches."""

    value = text.strip().splitlines()[0] if text.strip() else ""
    value = value.strip(" \t\r\n`*#:'\".!,;()[]{}-").lower()
    value = re.sub(r"^(answer|label|category|sentiment)\s*[:=-]\s*", "", value)
    if task_name == "sst2":
        match = re.match(r"^(positive|negative)\b", value)
        return match.group(1) if match else None
    aliases = {
        "world": "World",
        "sports": "Sports",
        "business": "Business",
        "sci/tech": "Sci/Tech",
        "sci-tech": "Sci/Tech",
        "science/technology": "Sci/Tech",
        "science and technology": "Sci/Tech",
        "technology": "Sci/Tech",
    }
    for prefix, label in aliases.items():
        if re.match(rf"^{re.escape(prefix)}(?:\b|$)", value):
            return label
    return None


def main():
    parser = argparse.ArgumentParser(description="SST-2 / AG News accuracy (FA)")
    parser.add_argument("--task-name", required=True, choices=("sst2", "agnews"))
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--test-data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument(
        "--bf16", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    tokenizer = load_tokenizer(
        args.checkpoint or args.model_name_or_path, padding_side="left"
    )
    model = load_model(args.model_name_or_path, args.checkpoint, args.bf16)
    model.eval()
    eval_split = "validation" if args.task_name == "sst2" else "test"
    rows = load_classification_task(
        args.task_name,
        args.test_data,
        split=eval_split,
        max_samples=args.max_eval_samples,
        seed=args.data_seed,
    )

    results = []
    correct = 0
    extraction_failures = 0
    progress = tqdm(
        range(0, len(rows), args.batch_size),
        desc=f"{args.task_name.upper()} FA generation",
        unit="batch",
        dynamic_ncols=True,
    )
    for start in progress:
        part = rows[start : start + args.batch_size]
        prompts = [format_instruction(tokenizer, row["prompt"])[0] for row in part]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_width = encoded["input_ids"].shape[1]
        for offset, (row, token_ids) in enumerate(zip(part, generated)):
            response = tokenizer.decode(
                token_ids[prompt_width:], skip_special_tokens=True
            ).strip()
            prediction = extract_label(response, args.task_name)
            reference = (
                row["response"].lower()
                if args.task_name == "sst2"
                else row["response"]
            )
            is_correct = prediction == reference
            correct += int(is_correct)
            extraction_failures += int(prediction is None)
            results.append(
                {
                    "sample_id": str(start + offset),
                    "prediction_text": response,
                    "predicted_label": prediction,
                    "reference_label": reference,
                    "correct": is_correct,
                }
            )
        progress.set_postfix(
            correct=correct,
            processed=len(results),
            fa=f"{correct / max(len(results), 1):.3%}",
            refresh=False,
        )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "classification_predictions.jsonl", results)
    fa = correct / max(len(results), 1)
    json_dump(
        output / "classification_metrics.json",
        {
            "task_name": args.task_name,
            "fa": fa,
            "accuracy": fa,
            "correct": correct,
            "total": len(results),
            "extraction_failure_count": extraction_failures,
            "labels": ["negative", "positive"]
            if args.task_name == "sst2"
            else list(AGNEWS_LABELS),
            "eval_split": eval_split,
            "max_eval_samples": args.max_eval_samples,
            "data_seed": args.data_seed,
        },
    )
    print(
        f"{args.task_name.upper()} FA/accuracy={fa:.6f} "
        f"({correct}/{len(results)}), extraction_failures={extraction_failures}"
    )


if __name__ == "__main__":
    main()
