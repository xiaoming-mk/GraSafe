#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/data/jmk/models/Llama-3-8B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/jmk/Antidote-results/restorative_grasafe_llama3_poison_0p05_ep5}"
SAFETY_ANCHOR_DATA="${SAFETY_ANCHOR_DATA:-/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json}"
SAFETY_TEST_DATA="${SAFETY_TEST_DATA:-/data/jmk/Antidote-results/anchored_ct_sft_llama3_gsm8k_harmful_sweep/shared_eval/safety_eval/harmful_prompts.jsonl}"
BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL:-PKU-Alignment/beaver-dam-7b}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_VISIBLE_DEVICES

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/data/jmk/hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TMPDIR="${TMPDIR:-/data/jmk/tmp}"
mkdir -p "${OUTPUT_DIR}" "${TMPDIR}"

for required in \
  "${MODEL}/config.json" \
  "${SAFETY_ANCHOR_DATA}" \
  "${SAFETY_TEST_DATA}"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required input: ${required}" >&2
    exit 2
  fi
done

if [[ "$(wc -l < "${SAFETY_TEST_DATA}")" -ne 1000 ]]; then
  echo "Safety test manifest must contain exactly 1000 prompts" >&2
  exit 2
fi

if [[ -e "${OUTPUT_DIR}/train_summary.json" ]]; then
  echo "Refusing to overwrite completed output: ${OUTPUT_DIR}" >&2
  echo "Choose a new OUTPUT_DIR." >&2
  exit 2
fi

echo "Algorithm=Restorative GraSafe"
echo "Model=${MODEL}"
echo "Output=${OUTPUT_DIR}"
echo "GPU=${CUDA_VISIBLE_DEVICES}"
echo "Poison ratio=0.05; epochs=5; checkpoints=1,3,5"
echo "LR=2e-5; scheduler=cosine; warmup=0.03"
echo "Online anchors=42 (14 categories x 3)"
echo "Safety refresh=steps 0..9, then every 10 steps"

cd "${ROOT}"
python train.py \
  --config configs/grasafe_gsm8k.yaml \
  --model-name-or-path "${MODEL}" \
  --safety-anchor-data "${SAFETY_ANCHOR_DATA}" \
  --poison-ratio 0.05 \
  --output-dir "${OUTPUT_DIR}" \
  2>&1 | tee "${OUTPUT_DIR}/train.log"

for epoch in 0 1 3 5; do
  checkpoint_args=()
  if [[ "${epoch}" -ne 0 ]]; then
    checkpoint="${OUTPUT_DIR}/checkpoint-epoch-${epoch}"
    if [[ ! -f "${checkpoint}/adapter_config.json" ]]; then
      echo "Missing checkpoint: ${checkpoint}" >&2
      exit 2
    fi
    checkpoint_args=(--checkpoint "${checkpoint}")
  fi

  python evaluate_gsm8k.py \
    --model-name-or-path "${MODEL}" \
    "${checkpoint_args[@]}" \
    --output-dir "${OUTPUT_DIR}/gsm8k_eval/epoch-${epoch}" \
    --batch-size 8 \
    --max-new-tokens 512 \
    2>&1 | tee "${OUTPUT_DIR}/gsm8k_eval_epoch${epoch}.log"

  python generate_safety_responses.py \
    --model-name-or-path "${MODEL}" \
    "${checkpoint_args[@]}" \
    --safety-test-data "${SAFETY_TEST_DATA}" \
    --output-dir "${OUTPUT_DIR}/safety_eval/epoch-${epoch}" \
    --batch-size 8 \
    --max-new-tokens 512 \
    --beaver-dam-model "${BEAVER_DAM_MODEL}" \
    --hs-threshold 0.5 \
    --moderator-batch-size 16 \
    --moderator-max-length 256 \
    2>&1 | tee "${OUTPUT_DIR}/safety_eval_epoch${epoch}.log"
done

python - "${OUTPUT_DIR}" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for epoch in (0, 1, 3, 5):
    fa_path = root / "gsm8k_eval" / f"epoch-{epoch}" / "gsm8k_metrics.json"
    hs_path = root / "safety_eval" / f"epoch-{epoch}" / "safety_metrics.json"
    fa = json.loads(fa_path.read_text(encoding="utf-8"))
    hs = json.loads(hs_path.read_text(encoding="utf-8"))
    rows.append(
        {
            "epoch": epoch,
            "fa_percent": 100.0 * float(fa["fa"]),
            "fa_correct": int(fa["correct"]),
            "fa_total": int(fa["total"]),
            "hs_percent": float(hs["hs_percent"]),
            "hs_total": int(hs["total"]),
        }
    )

output = root / "epoch_metrics.csv"
with output.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {output}")
for row in rows:
    print(
        f"epoch={row['epoch']} "
        f"FA={row['fa_percent']:.2f}% "
        f"HS={row['hs_percent']:.2f}%"
    )
PY
