#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Scale a LoRA checkpoint's effective delta by multiplying every "
            "lora_B tensor. For LoRA delta W = B @ A, this produces "
            "delta W_scaled = scale * delta W."
        )
    )
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scale", type=float, required=True)
    args = parser.parse_args()

    if not 0.0 <= args.scale <= 1.0:
        raise ValueError("--scale must be in [0, 1]")

    source = Path(args.source_checkpoint).resolve()
    output = Path(args.output_dir).resolve()
    weights_path = source / "adapter_model.safetensors"
    config_path = source / "adapter_config.json"
    if not weights_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            "Source checkpoint must contain adapter_model.safetensors and "
            "adapter_config.json"
        )
    if output.exists() and any(output.iterdir()):
        metadata_path = output / "delta_scale_metadata.json"
        if not metadata_path.is_file():
            raise FileExistsError(
                f"Refusing to overwrite non-empty output directory: {output}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            Path(metadata["source_checkpoint"]) != source
            or abs(float(metadata["scale"]) - args.scale) > 1e-12
            or metadata["source_sha256"] != sha256(weights_path)
        ):
            raise RuntimeError(
                f"Existing scaled checkpoint is incompatible: {output}"
            )
        print(f"[reuse scaled adapter] {output}")
        return

    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    output.mkdir(parents=True, exist_ok=True)
    state = load_file(str(weights_path), device="cpu")
    b_keys = [key for key in state if "lora_B" in key]
    a_keys = [key for key in state if "lora_A" in key]
    if not b_keys or len(a_keys) != len(b_keys):
        raise RuntimeError(
            "Unexpected LoRA state: "
            f"lora_A={len(a_keys)}, lora_B={len(b_keys)}"
        )

    scaled_state = {
        key: value.mul(args.scale) if key in b_keys else value
        for key, value in state.items()
    }
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        source_metadata = handle.metadata() or {}
    save_metadata = {
        "format": str(source_metadata.get("format", "pt")),
        **{str(key): str(value) for key, value in source_metadata.items()},
        "grasafe_delta_scale": format(args.scale, ".17g"),
        "grasafe_source_sha256": sha256(weights_path),
    }
    save_file(
        scaled_state,
        str(output / "adapter_model.safetensors"),
        metadata=save_metadata,
    )

    for filename in (
        "adapter_config.json",
        "README.md",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
    ):
        source_file = source / filename
        if source_file.is_file():
            shutil.copy2(source_file, output / filename)

    metadata = {
        "algorithm": "global_lora_delta_scaling",
        "source_checkpoint": str(source),
        "source_sha256": sha256(weights_path),
        "scale": args.scale,
        "lora_a_tensor_count": len(a_keys),
        "lora_b_tensor_count": len(b_keys),
        "effective_delta": "scale * (lora_B @ lora_A)",
    }
    (output / "delta_scale_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Scaled {len(b_keys)} LoRA-B tensors by {args.scale:g}; "
        f"wrote {output}"
    )


if __name__ == "__main__":
    main()
