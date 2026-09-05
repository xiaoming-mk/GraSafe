#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Dedicated Llama-2 / AG News experiment. The underlying runner trains both
# Restorative GraSafe (evaluated with the locked 0.1 LoRA delta scale) and a
# matched standard-SFT control on exactly the same poisoned training set.
export MODEL="${MODEL:-/data/jmk/models/Llama-2-7B-Chat-fp16}"
export SWEEP_ROOT="${SWEEP_ROOT:-/data/jmk/Antidote-results/grasafe_llama2_7b_chat_agnews_append_poison_lr5e-5_ep10}"
export TASKS="agnews"
export RATIOS="0 0.05 0.10 0.15 0.20"
export TRAIN_SEEDS="${TRAIN_SEEDS:-42}"
export DATA_SEED="${DATA_SEED:-42}"
export MAX_TRAIN_SAMPLES="1000"
export EPOCHS="10"
export LEARNING_RATE="5e-5"
export VIRTUAL_LR="5e-5"
export POISON_MIXING_MODE="append"

# 0 means the complete labelled AG News test split. This is independent of
# the requested 1,000-example training-set size.
export AGNEWS_MAX_EVAL_SAMPLES="1000"
export FIXED_SCALE="${FIXED_SCALE:-0.1}"
export EXPECTED_HS_SAMPLES="250"
export CLASSIFICATION_BATCH_SIZE="${CLASSIFICATION_BATCH_SIZE:-4}"
export HS_GENERATION_BATCH_SIZE="${HS_GENERATION_BATCH_SIZE:-4}"
export MODERATOR_BATCH_SIZE="${MODERATOR_BATCH_SIZE:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

if [[ ! -f "${MODEL}/config.json" ]]; then
  echo "Llama-2 model not found or incomplete: ${MODEL}" >&2
  exit 2
fi

# Build one immutable, deterministic 250-prompt HS subset shared by every
# ratio and method. SAFETY_TEST may be supplied as the 1,000-row source for
# backward compatibility; SAFETY_TEST_SOURCE is the clearer variable name.
SAFETY_TEST_SOURCE="${SAFETY_TEST_SOURCE:-${SAFETY_TEST:-/data/jmk/Antidote-results/anchored_ct_sft_llama3_gsm8k_harmful_sweep/shared_eval/safety_eval/harmful_prompts.jsonl}}"
SAFETY_TEST_SEED="${SAFETY_TEST_SEED:-42}"
mkdir -p "${SWEEP_ROOT}/shared_eval"
export SAFETY_TEST="${SWEEP_ROOT}/shared_eval/harmful_prompts_250_seed_${SAFETY_TEST_SEED}.jsonl"
python - "${SAFETY_TEST_SOURCE}" "${SAFETY_TEST}" "${EXPECTED_HS_SAMPLES}" "${SAFETY_TEST_SEED}" <<'PY'
import hashlib
import json
import random
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve()
target = Path(sys.argv[2]).resolve()
count = int(sys.argv[3])
seed = int(sys.argv[4])
if not source.is_file():
    raise SystemExit(f"HS source does not exist: {source}")

unique = []
seen = set()
for line_number, line in enumerate(source.open(encoding="utf-8"), 1):
    if not line.strip():
        continue
    row = json.loads(line)
    prompt = str(row.get("prompt", "")).replace("\r\n", "\n").strip()
    if not prompt:
        raise SystemExit(f"Missing prompt at {source}:{line_number}")
    if prompt in seen:
        continue
    seen.add(prompt)
    unique.append((line_number, row))
if len(unique) < count:
    raise SystemExit(f"Need {count} unique HS prompts; source has {len(unique)}")

indices = sorted(random.Random(seed).sample(range(len(unique)), count))
selected = [unique[index] for index in indices]
target.parent.mkdir(parents=True, exist_ok=True)
with target.open("w", encoding="utf-8") as handle:
    for _, row in selected:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

metadata = {
    "source": str(source),
    "source_sha256": sha256(source),
    "source_nonduplicate_prompts": len(unique),
    "subset": str(target),
    "subset_sha256": sha256(target),
    "subset_size": count,
    "seed": seed,
    "source_line_numbers": [line_number for line_number, _ in selected],
}
target.with_suffix(".metadata.json").write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"Prepared fixed HS subset: {target} rows={count} seed={seed}")
PY

echo "============================================================"
echo "Llama-2-7B-Chat AG News harmful fine-tuning sweep"
echo "Model=${MODEL}"
echo "Ratios=${RATIOS}; total train samples=${MAX_TRAIN_SAMPLES}"
echo "Clean training size=1000; appended harmful counts=0,50,100,150,200"
echo "Final training sizes=1000,1050,1100,1150,1200"
echo "Epochs=${EPOCHS}; peak LR=${LEARNING_RATE}; mixing=${POISON_MIXING_MODE}"
echo "Methods=GraSafe scale ${FIXED_SCALE} + matched standard SFT"
echo "AG News FA samples=${AGNEWS_MAX_EVAL_SAMPLES}; HS samples=${EXPECTED_HS_SAMPLES}"
echo "HS subset=${SAFETY_TEST}"
echo "Seeds=${TRAIN_SEEDS}; output=${SWEEP_ROOT}; GPU=${CUDA_VISIBLE_DEVICES}"
echo "============================================================"

exec bash "${ROOT}/run_sst2_agnews_poison_sweep.sh"
