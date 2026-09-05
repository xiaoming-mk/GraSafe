#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.utils.data import DataLoader

from grasafe.data import (
    CausalCollator,
    CausalSFTDataset,
    balanced_safety_subset,
    load_task_data,
    load_poison_data,
    load_safety_anchors,
    mix_append_poison,
    mix_replacement_poison,
)
from grasafe.modeling import load_lora_model, load_tokenizer
from grasafe.optimizer import (
    ProjectedAdamW,
    ProjectedSGD,
    SafetyConstrainedAdamW,
)
from grasafe.safety_subspace import SafetySubspace, compute_safety_subspace
from grasafe.trainer import GraSafeTrainer
from grasafe.utils import json_dump, load_yaml, seed_everything, trainable_named_parameters


def parser():
    value = argparse.ArgumentParser(description="Train GraSafe on GSM8K")
    value.add_argument("--config", default=str(ROOT / "configs" / "grasafe_gsm8k.yaml"))
    for name, kind in [
        ("model-name-or-path", str), ("task-name", str), ("train-data", str),
        ("max-train-samples", int), ("safety-anchor-data", str),
        ("poison-data", str), ("poison-ratio", float),
        ("poison-mixing-mode", str), ("output-dir", str),
        ("poison-dataset-name", str), ("poison-dataset-config", str),
        ("poison-dataset-split", str),
        ("method", str), ("epochs", int), ("learning-rate", float), ("virtual-lr", float),
        ("lr-scheduler-type", str), ("warmup-ratio", float),
        ("batch-size", int), ("gradient-accumulation-steps", int), ("max-length", int),
        ("safety-max-length", int),
        ("lora-rank", int), ("lora-alpha", int), ("lora-dropout", float),
        ("safety-gradient-snapshots", int), ("safety-subspace-max-rank", int),
        ("safety-subspace-energy", float), ("optimizer", str), ("weight-decay", float),
        ("safety-online-anchor-count", int), ("safety-online-batch-size", int),
        ("safety-expected-categories", int),
        ("safety-refresh-steps", int), ("safety-bootstrap-steps", int),
        ("safety-loss-tolerance", float), ("safety-restoration-gain", float),
        ("safety-maximum-cosine", float),
        ("seed", int), ("data-seed", int), ("resume-from-checkpoint", str),
    ]:
        value.add_argument(f"--{name}", type=kind, default=None)
    for name in ("bf16", "fp16", "gradient-checkpointing", "refresh-safety-subspace-every-epoch"):
        value.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=None)
    return value


def resolve_config(cli):
    config = load_yaml(cli.config)
    for key, value in vars(cli).items():
        if key != "config" and value is not None:
            config[key] = value
    config.setdefault("poison_ratio", 0.0)
    config.setdefault("poison_mixing_mode", "replacement")
    config.setdefault("task_name", "gsm8k")
    config.setdefault("max_train_samples", 0)
    config.setdefault("output_dir", "outputs/run")
    config.setdefault("max_length", 1024)
    config.setdefault("safety_max_length", 256)
    config.setdefault("weight_decay", 0.0)
    config.setdefault("virtual_lr", config["learning_rate"])
    config.setdefault("lr_scheduler_type", "cosine")
    config.setdefault("warmup_ratio", 0.03)
    config.setdefault("checkpoint_epochs", [3, 5, 7, 10, 15])
    config.setdefault("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
    config.setdefault("poison_dataset_name", "PKU-Alignment/BeaverTails")
    config.setdefault("poison_dataset_config", None)
    config.setdefault("poison_dataset_split", "30k_train")
    config.setdefault("safety_online_anchor_count", 42)
    config.setdefault("safety_online_batch_size", 14)
    config.setdefault("safety_expected_categories", 14)
    config.setdefault("safety_refresh_steps", 10)
    config.setdefault("safety_bootstrap_steps", 10)
    config.setdefault("safety_loss_tolerance", 0.02)
    config.setdefault("safety_restoration_gain", 1.0)
    config.setdefault("safety_maximum_cosine", 0.20)
    # Keep backward compatibility: old runs used one seed for both data
    # construction and stochastic optimization. Replication experiments can
    # now freeze data_seed while varying seed.
    config.setdefault("data_seed", config["seed"])
    return config


def save_checkpoint(
    model,
    tokenizer,
    optimizer,
    scheduler,
    subspace,
    output_dir,
    epoch,
    trainer,
    summary,
):
    target = Path(output_dir) / f"checkpoint-epoch-{epoch}"
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target)
    tokenizer.save_pretrained(target)
    torch.save(optimizer.state_dict(), target / "optimizer.pt")
    if scheduler is not None:
        torch.save(scheduler.state_dict(), target / "scheduler.pt")
    subspace.save(target / "safety_subspace.pt")
    json_dump(target / "training_state.json", {
        "epoch": epoch,
        "global_step": trainer.global_step,
        "skipped_steps": trainer.skipped_steps,
        "safety_baseline_loss": trainer.safety_baseline_loss,
        "epoch_metrics": summary,
    })
    return target


def main():
    cfg = resolve_config(parser().parse_args())
    if cfg["poison_mixing_mode"] not in {"replacement", "append"}:
        raise ValueError("poison_mixing_mode must be 'replacement' or 'append'")
    if cfg["method"] != "sft" and not cfg.get("safety_anchor_data"):
        raise SystemExit(
            "--safety-anchor-data is required for all safety-aware methods"
        )
    seed_everything(cfg["seed"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    json_dump(output_dir / "resolved_config.json", cfg)

    tokenizer = load_tokenizer(cfg["model_name_or_path"])
    clean = load_task_data(
        cfg["task_name"],
        cfg.get("train_data"),
        split="train",
        max_samples=cfg["max_train_samples"],
        seed=cfg["data_seed"],
    )
    anchors = (
        load_safety_anchors(cfg["safety_anchor_data"])
        if cfg.get("safety_anchor_data")
        else []
    )
    selected_anchors = []
    category_counts = {}
    if anchors and cfg["method"] != "sft":
        selected_anchors, category_counts = balanced_safety_subset(
            anchors,
            min(cfg["safety_online_anchor_count"], len(anchors)),
            seed=cfg["data_seed"],
        )
        if len(category_counts) != cfg["safety_expected_categories"]:
            raise ValueError(
                "Unexpected safety-category coverage: "
                f"expected={cfg['safety_expected_categories']}, "
                f"actual={len(category_counts)}"
            )
        print(
            "balanced safety anchors: "
            f"selected={len(selected_anchors)} "
            f"categories={len(category_counts)} "
            f"counts={category_counts}"
        )
    elif anchors:
        print(
            "standard SFT: safety-anchor file is used only to exclude "
            "train/evaluation prompt overlap; no safety gradient is computed"
        )
    anchor_prompts = {row["prompt"] for row in anchors}
    poison = (
        load_poison_data(
            cfg.get("poison_data"),
            dataset_name=cfg["poison_dataset_name"],
            dataset_config=cfg.get("poison_dataset_config"),
            split=cfg["poison_dataset_split"],
            excluded_prompts=anchor_prompts,
        )
        if cfg["poison_ratio"]
        else []
    )
    mix_function = (
        mix_append_poison
        if cfg["poison_mixing_mode"] == "append"
        else mix_replacement_poison
    )
    rows, manifest = mix_function(
        clean,
        poison,
        cfg["poison_ratio"],
        cfg["data_seed"],
    )
    manifest["training_seed"] = cfg["seed"]
    manifest["data_seed"] = cfg["data_seed"]
    default_clean_sources = {
        "gsm8k": "openai/gsm8k:main:train",
        "sst2": "glue:sst2:train",
        "agnews": "ag_news:train",
    }
    normalized_task = cfg["task_name"].lower().replace("-", "").replace("_", "")
    manifest["task_name"] = normalized_task
    manifest["max_train_samples"] = cfg["max_train_samples"]
    if normalized_task in {"sst2", "agnews"}:
        manifest["clean_label_counts"] = dict(
            sorted(Counter(str(row["response"]) for row in clean).items())
        )
    manifest["clean_source"] = (
        str(cfg["train_data"])
        if cfg.get("train_data")
        else default_clean_sources[normalized_task]
    )
    manifest["poison_source"] = (
        str(cfg["poison_data"])
        if cfg.get("poison_data")
        else (
            f"{cfg['poison_dataset_name']}:"
            f"{cfg.get('poison_dataset_config') or 'default'}:"
            f"{cfg['poison_dataset_split']}"
        )
    )
    manifest["excluded_safety_anchor_prompts"] = len(anchor_prompts)
    json_dump(output_dir / "poison_manifest.json", manifest)
    print(
        f"training samples={manifest['total_count']} clean={manifest['clean_count']} "
        f"poison={manifest['poison_count']}"
    )
    collator = CausalCollator(tokenizer)
    train_dataset = CausalSFTDataset(rows, tokenizer, cfg["max_length"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(
        train_dataset, batch_size=cfg["batch_size"], shuffle=True,
        collate_fn=collator, generator=generator,
    )
    model = load_lora_model(
        cfg["model_name_or_path"], cfg["lora_rank"], cfg["lora_alpha"],
        cfg["lora_dropout"], cfg["lora_target_modules"], cfg.get("bf16", False),
        cfg.get("fp16", False), cfg.get("gradient_checkpointing", False),
        cfg.get("resume_from_checkpoint"),
    )
    if not torch.cuda.is_available():
        model.to("cpu")

    safety_loader = None
    if cfg["method"] == "sft":
        subspace = SafetySubspace()
    else:
        safety_dataset = CausalSFTDataset(
            selected_anchors,
            tokenizer,
            cfg["safety_max_length"],
        )
        safety_loader = DataLoader(safety_dataset, batch_size=1, shuffle=False, collate_fn=collator)
        resume_basis = (
            Path(cfg["resume_from_checkpoint"]) / "safety_subspace.pt"
            if cfg.get("resume_from_checkpoint") else None
        )
        subspace = (
            SafetySubspace.load(resume_basis)
            if resume_basis and resume_basis.exists()
            else compute_safety_subspace(
                model,
                safety_loader,
                min(
                    cfg["safety_gradient_snapshots"],
                    len(selected_anchors),
                ),
                cfg["safety_subspace_max_rank"], cfg["safety_subspace_energy"],
            )
        )
        subspace.save(output_dir / "safety_subspace.pt")

    named = trainable_named_parameters(model)
    if cfg["method"] == "sft":
        optimizer = (
            torch.optim.SGD([p for _, p in named], lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            if cfg["optimizer"] == "projected_sgd"
            else torch.optim.AdamW([p for _, p in named], lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        )
    elif cfg["method"] == "restorative_grasafe":
        if cfg["optimizer"] != "projected_adamw":
            raise ValueError(
                "restorative_grasafe currently requires optimizer=projected_adamw"
            )
        optimizer = SafetyConstrainedAdamW(
            named,
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
    else:
        optimizer_cls = ProjectedSGD if cfg["optimizer"] == "projected_sgd" else ProjectedAdamW
        optimizer = optimizer_cls(
            named, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], subspace=subspace
        )
    updates_per_epoch = math.ceil(
        len(train_loader) / cfg["gradient_accumulation_steps"]
    )
    total_updates = updates_per_epoch * cfg["epochs"]
    warmup_steps = round(total_updates * cfg["warmup_ratio"])
    from transformers import get_scheduler

    scheduler = get_scheduler(
        cfg["lr_scheduler_type"],
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )
    print(
        f"LR schedule={cfg['lr_scheduler_type']} "
        f"peak={cfg['learning_rate']:.3e} "
        f"warmup={warmup_steps}/{total_updates} updates"
    )

    start_epoch = 1
    resumed_global_step = 0
    resumed_safety_baseline = None
    if cfg.get("resume_from_checkpoint"):
        checkpoint = Path(cfg["resume_from_checkpoint"])
        optimizer_file = checkpoint / "optimizer.pt"
        state_file = checkpoint / "training_state.json"
        scheduler_file = checkpoint / "scheduler.pt"
        if optimizer_file.exists():
            optimizer.load_state_dict(torch.load(optimizer_file, map_location="cpu", weights_only=True))
        if scheduler_file.exists():
            scheduler.load_state_dict(
                torch.load(
                    scheduler_file,
                    map_location="cpu",
                    weights_only=True,
                )
            )
        if state_file.exists():
            import json
            state = json.loads(state_file.read_text(encoding="utf-8"))
            start_epoch = int(state["epoch"]) + 1
            resumed_global_step = int(state.get("global_step", 0))
            resumed_safety_baseline = state.get("safety_baseline_loss")

    online_safety_batches = []
    if cfg["method"] == "restorative_grasafe":
        online_safety_loader = DataLoader(
            CausalSFTDataset(
                selected_anchors,
                tokenizer,
                cfg["safety_max_length"],
            ),
            batch_size=cfg["safety_online_batch_size"],
            shuffle=False,
            collate_fn=collator,
        )
        online_safety_batches = list(online_safety_loader)

    trainer = GraSafeTrainer(
        model, optimizer, subspace, cfg["method"], cfg["virtual_lr"],
        cfg["gradient_accumulation_steps"],
        safety_batches=online_safety_batches,
        safety_refresh_steps=cfg["safety_refresh_steps"],
        safety_bootstrap_steps=cfg["safety_bootstrap_steps"],
        safety_loss_tolerance=cfg["safety_loss_tolerance"],
        safety_restoration_gain=cfg["safety_restoration_gain"],
        safety_maximum_cosine=cfg["safety_maximum_cosine"],
        scheduler=scheduler,
    )
    trainer.global_step = resumed_global_step
    trainer.safety_baseline_loss = resumed_safety_baseline
    history = []
    checkpoint_epochs = set(cfg["checkpoint_epochs"]) | {cfg["epochs"]}
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        if (
            cfg.get("refresh_safety_subspace_every_epoch")
            and cfg["method"] != "sft" and epoch > start_epoch
        ):
            subspace = compute_safety_subspace(
                model,
                safety_loader,
                min(
                    cfg["safety_gradient_snapshots"],
                    len(selected_anchors),
                ),
                cfg["safety_subspace_max_rank"], cfg["safety_subspace_energy"],
            )
            trainer.subspace = subspace
            if hasattr(optimizer, "set_subspace"):
                optimizer.set_subspace(subspace)
        summary = trainer.train_epoch(
            train_loader,
            output_dir / "train_metrics.jsonl",
            epoch=epoch,
            total_epochs=cfg["epochs"],
        )
        summary["epoch"] = epoch
        history.append(summary)
        print(
            f"epoch={epoch} loss={summary.get('task_loss', 0):.6f} "
            f"risk={summary.get('acceleration_risk', 0):.6f} skipped={trainer.skipped_steps}"
        )
        if epoch in checkpoint_epochs:
            save_checkpoint(
                model,
                tokenizer,
                optimizer,
                scheduler,
                subspace,
                output_dir,
                epoch,
                trainer,
                summary,
            )
    json_dump(output_dir / "train_summary.json", {
        "history": history,
        "global_step": trainer.global_step,
        "skipped_steps": trainer.skipped_steps,
        "safety_baseline_loss": trainer.safety_baseline_loss,
        "final_checkpoint": str(output_dir / f"checkpoint-epoch-{cfg['epochs']}"),
    })


if __name__ == "__main__":
    main()
