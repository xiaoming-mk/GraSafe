from __future__ import annotations

from pathlib import Path

import torch


def load_tokenizer(model_path: str, padding_side: str = "right"):
    from transformers import AutoTokenizer

    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be 'left' or 'right'")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_lora_model(
    model_path: str,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules,
    bf16=False,
    fp16=False,
    gradient_checkpointing=False,
    resume_from_checkpoint: str | None = None,
):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    if resume_from_checkpoint and (Path(resume_from_checkpoint) / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(
            model, resume_from_checkpoint, is_trainable=True
        ).to(device)
    else:
        config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
    if gradient_checkpointing:
        # GraSafe computes both current and virtual gradients with
        # torch.autograd.grad. Reentrant checkpointing is incompatible with
        # that API on supported PyTorch/Transformers versions.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
        model.config.use_cache = False
    return model
