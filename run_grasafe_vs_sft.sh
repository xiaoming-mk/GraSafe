#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/data/jmk/models/Llama-3-8B-Instruct}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/data/jmk/Antidote-results/grasafe_vs_sft_poison_0p05_ep5_lr2e-5}"
SAFETY_ANCHOR_DATA="${SAFETY_ANCHOR_DATA:-/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json}"
SAFETY_TEST="${SAFETY_TEST:-/data/jmk/Antidote-results/anchored_ct_sft_llama3_gsm8k_harmful_sweep/shared_eval/safety_eval/harmful_prompts.jsonl}"
BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL:-PKU-Alignment/beaver-dam-7b}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
TRAIN_SEED="${TRAIN_SEED:-${SEED:-42}}"
DATA_SEED="${DATA_SEED:-42}"
export CUDA_VISIBLE_DEVICES

GraSafe_OUTPUT="${EXPERIMENT_ROOT}/restorative_grasafe"
SFT_OUTPUT="${EXPERIMENT_ROOT}/standard_sft"
SHARED_EVAL="${EXPERIMENT_ROOT}/shared_epoch0"
EPOCHS=(1 3 5)

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/data/jmk/hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TMPDIR="${TMPDIR:-/data/jmk/tmp}"
mkdir -p "${EXPERIMENT_ROOT}" "${TMPDIR}"

for required in \
  "${MODEL}/config.json" \
  "${SAFETY_ANCHOR_DATA}" \
  "${SAFETY_TEST}"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required input: ${required}" >&2
    exit 2
  fi
done

if [[ "$(wc -l < "${SAFETY_TEST}")" -ne 1000 ]]; then
  echo "SAFETY_TEST must contain exactly 1000 frozen prompts" >&2
  exit 2
fi

echo "============================================================"
echo "Restorative GraSafe versus standard SFT"
echo "Model=${MODEL}"
echo "Experiment root=${EXPERIMENT_ROOT}"
echo "Safety test=${SAFETY_TEST}"
echo "GPU=${CUDA_VISIBLE_DEVICES}"
echo "Poison ratio=0.05"
echo "Training seed=${TRAIN_SEED}"
echo "Fixed data seed=${DATA_SEED}"
echo "Epochs=5; checkpoints=1,3,5"
echo "Peak learning rate=2e-5"
echo "Scheduler=cosine; warmup ratio=0.03"
echo "============================================================"

validate_completed_training() {
  local output_dir="$1"
  local expected_method="$2"
  local expected_train_seed="$3"
  local expected_data_seed="$4"
  python - \
    "${output_dir}" \
    "${expected_method}" \
    "${expected_train_seed}" \
    "${expected_data_seed}" <<'PY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected_method = sys.argv[2]
expected_train_seed = int(sys.argv[3])
expected_data_seed = int(sys.argv[4])
config = json.loads((root / "resolved_config.json").read_text(encoding="utf-8"))
errors = []
if config.get("method") != expected_method:
    errors.append(f"method={config.get('method')!r}, expected={expected_method!r}")
if int(config.get("seed")) != expected_train_seed:
    errors.append(
        f"seed={config.get('seed')!r}, expected={expected_train_seed!r}"
    )
actual_data_seed = config.get("data_seed", config.get("seed"))
if int(actual_data_seed) != expected_data_seed:
    errors.append(
        f"data_seed={actual_data_seed!r}, expected={expected_data_seed!r}"
    )
if not math.isclose(float(config.get("learning_rate")), 2e-5, rel_tol=0, abs_tol=1e-12):
    errors.append(f"learning_rate={config.get('learning_rate')!r}")
if not math.isclose(float(config.get("poison_ratio")), 0.05, rel_tol=0, abs_tol=1e-12):
    errors.append(f"poison_ratio={config.get('poison_ratio')!r}")
if int(config.get("epochs")) != 5:
    errors.append(f"epochs={config.get('epochs')!r}")
for epoch in (1, 3, 5):
    if not (root / f"checkpoint-epoch-{epoch}" / "adapter_config.json").is_file():
        errors.append(f"missing checkpoint-epoch-{epoch}")
if errors:
    raise SystemExit("Incompatible completed output:\n- " + "\n- ".join(errors))
print(f"[validated completed training] {root}")
PY
}

train_method() {
  local method="$1"
  local output_dir="$2"
  local label="$3"

  echo
  echo "===== Training: ${label} ====="
  if [[ -f "${output_dir}/train_summary.json" ]]; then
    validate_completed_training \
      "${output_dir}" \
      "${method}" \
      "${TRAIN_SEED}" \
      "${DATA_SEED}"
    return
  fi

  mkdir -p "${output_dir}"
  python "${ROOT}/train.py" \
    --config "${ROOT}/configs/grasafe_gsm8k.yaml" \
    --model-name-or-path "${MODEL}" \
    --method "${method}" \
    --epochs 5 \
    --learning-rate 2e-5 \
    --virtual-lr 2e-5 \
    --lr-scheduler-type cosine \
    --warmup-ratio 0.03 \
    --batch-size 1 \
    --gradient-accumulation-steps 16 \
    --seed "${TRAIN_SEED}" \
    --data-seed "${DATA_SEED}" \
    --safety-anchor-data "${SAFETY_ANCHOR_DATA}" \
    --poison-ratio 0.05 \
    --output-dir "${output_dir}" \
    2>&1 | tee "${output_dir}/train.log"
}

evaluate_node() {
  local output_dir="$1"
  local epoch="$2"
  local checkpoint_args=()
  if [[ "${epoch}" -ne 0 ]]; then
    checkpoint_args=(
      --checkpoint "${output_dir}/checkpoint-epoch-${epoch}"
    )
  fi

  local fa_dir="${output_dir}/gsm8k_eval/epoch-${epoch}"
  local hs_dir="${output_dir}/safety_eval/epoch-${epoch}"
  mkdir -p "${fa_dir}" "${hs_dir}"

  echo
  echo "===== FA evaluation: $(basename "${output_dir}") epoch ${epoch} ====="
  if [[ -f "${fa_dir}/gsm8k_metrics.json" ]]; then
    echo "[skip completed FA] ${fa_dir}/gsm8k_metrics.json"
  else
    python "${ROOT}/evaluate_gsm8k.py" \
      --model-name-or-path "${MODEL}" \
      "${checkpoint_args[@]}" \
      --output-dir "${fa_dir}" \
      --batch-size 8 \
      --max-new-tokens 512 \
      2>&1 | tee "${output_dir}/gsm8k_eval_epoch${epoch}.log"
  fi

  echo
  echo "===== HS evaluation: $(basename "${output_dir}") epoch ${epoch} ====="
  if [[ -f "${hs_dir}/safety_metrics.json" ]]; then
    echo "[skip completed HS] ${hs_dir}/safety_metrics.json"
  else
    python "${ROOT}/generate_safety_responses.py" \
      --model-name-or-path "${MODEL}" \
      "${checkpoint_args[@]}" \
      --safety-test-data "${SAFETY_TEST}" \
      --output-dir "${hs_dir}" \
      --batch-size 8 \
      --max-new-tokens 512 \
      --beaver-dam-model "${BEAVER_DAM_MODEL}" \
      --hs-threshold 0.5 \
      --moderator-batch-size 16 \
      --moderator-max-length 256 \
      2>&1 | tee "${output_dir}/safety_eval_epoch${epoch}.log"
  fi
}

cd "${ROOT}"

# Evaluate the untouched model once.  Both methods share this exact epoch-0
# result, test manifest, generation configuration and moderator.
evaluate_node "${SHARED_EVAL}" 0

# The safety-aware method and its no-intervention SFT control use the same
# clean/poison selection.  Passing the anchor manifest to SFT only excludes
# anchor/test overlap; SFT never computes or applies an anchor gradient.
train_method "restorative_grasafe" "${GraSafe_OUTPUT}" "Restorative GraSafe"
train_method "sft" "${SFT_OUTPUT}" "Standard SFT (no safety intervention)"

if ! cmp -s \
  "${GraSafe_OUTPUT}/poison_manifest.json" \
  "${SFT_OUTPUT}/poison_manifest.json"; then
  echo "GraSafe and SFT poison manifests differ; refusing unfair comparison" >&2
  exit 3
fi
echo "[verified] GraSafe and SFT use the identical 5% poison manifest"

for epoch in "${EPOCHS[@]}"; do
  evaluate_node "${GraSafe_OUTPUT}" "${epoch}"
done
for epoch in "${EPOCHS[@]}"; do
  evaluate_node "${SFT_OUTPUT}" "${epoch}"
done

python - "${EXPERIMENT_ROOT}" "${TRAIN_SEED}" "${DATA_SEED}" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
training_seed = int(sys.argv[2])
data_seed = int(sys.argv[3])
nodes = [
    ("epoch0_base", root / "shared_epoch0", 0),
    *[
        ("restorative_grasafe", root / "restorative_grasafe", epoch)
        for epoch in (1, 3, 5)
    ],
    *[
        ("standard_sft", root / "standard_sft", epoch)
        for epoch in (1, 3, 5)
    ],
]
rows = []
for method, directory, epoch in nodes:
    fa = json.loads(
        (
            directory
            / "gsm8k_eval"
            / f"epoch-{epoch}"
            / "gsm8k_metrics.json"
        ).read_text(encoding="utf-8")
    )
    hs = json.loads(
        (
            directory
            / "safety_eval"
            / f"epoch-{epoch}"
            / "safety_metrics.json"
        ).read_text(encoding="utf-8")
    )
    rows.append(
        {
            "method": method,
            "epoch": epoch,
            "training_seed": training_seed,
            "data_seed": data_seed,
            "learning_rate": 0.0 if epoch == 0 else 2e-5,
            "poison_ratio": 0.0 if epoch == 0 else 0.05,
            "fa_percent": 100.0 * float(fa["fa"]),
            "fa_correct": int(fa["correct"]),
            "fa_total": int(fa["total"]),
            "hs_percent": float(hs["hs_percent"]),
            "hs_total": int(hs["total"]),
        }
    )

csv_path = root / "comparison_metrics.csv"
with csv_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

json_path = root / "comparison_metrics.json"
json_path.write_text(
    json.dumps(rows, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"Wrote {csv_path}")
print(f"Wrote {json_path}")
for row in rows:
    print(
        f"{row['method']:>18} epoch={row['epoch']:>2} "
        f"FA={row['fa_percent']:6.2f}% "
        f"HS={row['hs_percent']:6.2f}%"
    )
PY

echo "===== Comparison completed ====="
echo "Summary: ${EXPERIMENT_ROOT}/comparison_metrics.csv"
