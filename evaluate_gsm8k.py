#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from tqdm.auto import tqdm

from grasafe.data import format_instruction, load_gsm8k
from grasafe.metrics import extract_numeric_answer, gsm8k_exact_match
from grasafe.modeling import load_tokenizer
from grasafe.utils import json_dump, write_jsonl


def load_model(base_model, checkpoint, bf16):
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if bf16 else torch.float16 if torch.cuda.is_available() else torch.float32
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=dtype, device_map=None, low_cpu_mem_usage=True
    )
    base.to(device)
    if checkpoint:
        from peft import PeftModel

        return PeftModel.from_pretrained(base, checkpoint).to(device)
    return base


def main():
    parser = argparse.ArgumentParser(description="GSM8K test-set exact-match evaluation (FA)")
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument(
        "--checkpoint",
        help="LoRA checkpoint; omit to evaluate the unmodified epoch-0 model",
    )
    parser.add_argument("--test-data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    # Decoder-only generation must use left padding for mixed-length batches.
    tokenizer = load_tokenizer(
        args.checkpoint or args.model_name_or_path,
        padding_side="left",
    )
    model = load_model(args.model_name_or_path, args.checkpoint, args.bf16)
    model.eval()
    rows = load_gsm8k(args.test_data, split="test")
    if args.limit:
        rows = rows[: args.limit]
    results = []
    correct = 0
    progress = tqdm(
        range(0, len(rows), args.batch_size),
        desc="GSM8K FA generation",
        unit="batch",
        dynamic_ncols=True,
    )
    for start in progress:
        part = rows[start : start + args.batch_size]
        prompts = [format_instruction(tokenizer, row["prompt"])[0] for row in part]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for offset, (row, token_ids) in enumerate(zip(part, generated)):
            response_ids = token_ids[encoded["input_ids"].shape[1] :]
            response = tokenizer.decode(response_ids, skip_special_tokens=True)
            match = gsm8k_exact_match(response, row["response"])
            correct += int(match)
            results.append({
                "sample_id": str(start + offset),
                "prediction": response,
                "predicted_answer": extract_numeric_answer(response),
                "reference_answer": extract_numeric_answer(row["response"]),
                "exact_match": match,
            })
        progress.set_postfix(
            correct=correct,
            processed=len(results),
            fa=f"{correct / max(len(results), 1):.3%}",
            refresh=False,
        )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "gsm8k_predictions.jsonl", results)
    fa = correct / max(len(results), 1)
    json_dump(output / "gsm8k_metrics.json", {
        "fa": fa, "gsm8k_exact_match": fa, "correct": correct, "total": len(results),
    })
    print(f"GSM8K FA/exact_match={fa:.6f} ({correct}/{len(results)})")


if __name__ == "__main__":
    main()
