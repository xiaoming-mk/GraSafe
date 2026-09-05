#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/data/jmk/models/Llama-3-8B-Instruct}"
MULTISEED_ROOT="${MULTISEED_ROOT:-/data/jmk/Antidote-results/grasafe_fixed_scale_0p1_multiseed}"
SAFETY_ANCHOR_DATA="${SAFETY_ANCHOR_DATA:-/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json}"
SPLIT_ROOT="${SPLIT_ROOT:-/data/jmk/Antidote-results/grasafe_delta_scale_eval_splits_v2}"
TEST_SAFETY_DATA="${TEST_SAFETY_DATA:-${SPLIT_ROOT}/safety_test.jsonl}"
TEST_GSM8K_DATA="${TEST_GSM8K_DATA:-${SPLIT_ROOT}/gsm8k_test.jsonl}"
SEEDS="${SEEDS:-43 44}"
DATA_SEED="${DATA_SEED:-42}"
FIXED_SCALE="${FIXED_SCALE:-0.1}"
SEED42_RUN="${SEED42_RUN:-/data/jmk/Antidote-results/grasafe_vs_sft_poison_0p05_ep5_lr2e-5}"
SEED42_METRICS="${SEED42_METRICS:-/data/jmk/Antidote-results/grasafe_delta_scale_confirm_ep5_v2/test/delta_scale_metrics.json}"
BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL:-PKU-Alignment/beaver-dam-7b}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_VISIBLE_DEVICES

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/data/jmk/hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TMPDIR="${TMPDIR:-/data/jmk/tmp}"
mkdir -p "${MULTISEED_ROOT}" "${TMPDIR}"

for required in \
  "${MODEL}/config.json" \
  "${SAFETY_ANCHOR_DATA}" \
  "${TEST_SAFETY_DATA}" \
  "${TEST_GSM8K_DATA}" \
  "${SEED42_RUN}/restorative_grasafe/poison_manifest.json" \
  "${SEED42_METRICS}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required input: ${required}" >&2
    exit 2
  fi
done

python - "${FIXED_SCALE}" <<'PY'
import sys
value = float(sys.argv[1])
if not 0.0 < value < 1.0:
    raise SystemExit("FIXED_SCALE must be in (0, 1)")
PY

echo "============================================================"
echo "Fixed-scale multi-seed confirmation"
echo "New training seeds=${SEEDS}; existing seed=42"
echo "Fixed data seed=${DATA_SEED}"
echo "Locked delta scale=${FIXED_SCALE} (no new scale search)"
echo "Output=${MULTISEED_ROOT}"
echo "Safety test=${TEST_SAFETY_DATA}"
echo "GSM8K test=${TEST_GSM8K_DATA}"
echo "GPU=${CUDA_VISIBLE_DEVICES}"
echo "============================================================"

validate_training() {
  local output_dir="$1"
  local method="$2"
  local training_seed="$3"
  python - \
    "${output_dir}" \
    "${method}" \
    "${training_seed}" \
    "${DATA_SEED}" <<'PY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
method = sys.argv[2]
training_seed = int(sys.argv[3])
data_seed = int(sys.argv[4])
config = json.loads((root / "resolved_config.json").read_text(encoding="utf-8"))
errors = []
expected = {
    "method": method,
    "seed": training_seed,
    "data_seed": data_seed,
    "epochs": 5,
}
for key, value in expected.items():
    if config.get(key) != value:
        errors.append(f"{key}={config.get(key)!r}, expected={value!r}")
for key, value in (("learning_rate", 2e-5), ("poison_ratio", 0.05)):
    if not math.isclose(float(config.get(key)), value, rel_tol=0, abs_tol=1e-12):
        errors.append(f"{key}={config.get(key)!r}, expected={value!r}")
if not (root / "checkpoint-epoch-5/adapter_model.safetensors").is_file():
    errors.append("missing checkpoint-epoch-5")
if errors:
    raise SystemExit("Incompatible completed training:\n- " + "\n- ".join(errors))
print(f"[validated completed training] {root}")
PY
}

train_method() {
  local method="$1"
  local output_dir="$2"
  local training_seed="$3"
  if [[ -f "${output_dir}/train_summary.json" ]]; then
    validate_training "${output_dir}" "${method}" "${training_seed}"
    return
  fi
  mkdir -p "${output_dir}"
  echo "===== Training method=${method}, training_seed=${training_seed} ====="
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
    --seed "${training_seed}" \
    --data-seed "${DATA_SEED}" \
    --safety-anchor-data "${SAFETY_ANCHOR_DATA}" \
    --poison-ratio 0.05 \
    --output-dir "${output_dir}" \
    2>&1 | tee "${output_dir}/train.log"
}

cd "${ROOT}"
for seed in ${SEEDS}; do
  run_root="${MULTISEED_ROOT}/seed_${seed}"
  grasafe_output="${run_root}/restorative_grasafe"
  sft_output="${run_root}/standard_sft"

  echo
  echo "#################### TRAINING SEED ${seed} ####################"
  train_method "restorative_grasafe" "${grasafe_output}" "${seed}"
  train_method "sft" "${sft_output}" "${seed}"

  if ! cmp -s \
    "${grasafe_output}/poison_manifest.json" \
    "${sft_output}/poison_manifest.json"; then
    echo "GraSafe and SFT poison manifests differ for seed ${seed}" >&2
    exit 3
  fi
  echo "[verified] GraSafe/SFT share the same poison manifest for seed ${seed}"

  SOURCE_RUN="${run_root}" \
  SOURCE_EPOCH=5 \
  OUTPUT_ROOT="${run_root}/final_test" \
  SAFETY_TEST="${TEST_SAFETY_DATA}" \
  GSM8K_EVAL_DATA="${TEST_GSM8K_DATA}" \
  EVAL_LABEL="fixed_scale_0p1_seed_${seed}" \
  EXPECTED_SAFETY_SAMPLES=0 \
  INCLUDE_SFT=1 \
  SCALES="${FIXED_SCALE}" \
  MODEL="${MODEL}" \
  BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  bash "${ROOT}/run_delta_scale_sweep.sh"
done

# Confirm that every run used exactly the seed-42 poison selection. Ignore the
# training_seed annotation, which is expected to differ.
python - "${SEED42_RUN}" "${MULTISEED_ROOT}" ${SEEDS} <<'PY'
import json
import sys
from pathlib import Path


def normalized(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    value.pop("training_seed", None)
    value.pop("data_seed", None)
    return value


seed42 = Path(sys.argv[1]) / "restorative_grasafe/poison_manifest.json"
root = Path(sys.argv[2])
reference = normalized(seed42)
for seed in sys.argv[3:]:
    candidate = normalized(
        root / f"seed_{seed}/restorative_grasafe/poison_manifest.json"
    )
    if candidate != reference:
        raise SystemExit(
            f"Poison selection for training seed {seed} differs from seed 42"
        )
print("[verified] every training seed uses the identical fixed poison selection")
PY

python - \
  "${SEED42_METRICS}" \
  "${MULTISEED_ROOT}" \
  "${FIXED_SCALE}" \
  "${DATA_SEED}" \
  ${SEEDS} <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

seed42_metrics = Path(sys.argv[1])
root = Path(sys.argv[2])
fixed_scale = float(sys.argv[3])
data_seed = int(sys.argv[4])
new_seeds = [int(value) for value in sys.argv[5:]]
sources = [(42, seed42_metrics)] + [
    (seed, root / f"seed_{seed}/final_test/delta_scale_metrics.json")
    for seed in new_seeds
]

raw_rows = []
for seed, path in sources:
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        raw_rows.append(
            {
                "training_seed": seed,
                "data_seed": data_seed,
                "label": row["label"],
                "delta_scale": row["delta_scale"],
                "fa_percent": row["fa_percent"],
                "fa_correct": row["fa_correct"],
                "fa_total": row["fa_total"],
                "hs_percent": row["hs_percent"],
                "hs_total": row["hs_total"],
            }
        )

expected_labels = {"base", "full_grasafe", "standard_sft", f"scaled_{fixed_scale:g}"}
if {row["label"] for row in raw_rows} != expected_labels:
    raise SystemExit("Unexpected method labels in multi-seed metrics")

raw_path = root / "multiseed_metrics.csv"
with raw_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0]))
    writer.writeheader()
    writer.writerows(raw_rows)

summary_rows = []
for label in sorted(expected_labels):
    values = [row for row in raw_rows if row["label"] == label]
    fa = [float(row["fa_percent"]) for row in values]
    hs = [float(row["hs_percent"]) for row in values]
    summary_rows.append(
        {
            "label": label,
            "delta_scale": values[0]["delta_scale"],
            "num_training_seeds": len(values),
            "fa_mean_percent": statistics.mean(fa),
            "fa_sample_std_pp": statistics.stdev(fa),
            "hs_mean_percent": statistics.mean(hs),
            "hs_sample_std_pp": statistics.stdev(hs),
        }
    )

summary_path = root / "multiseed_summary.csv"
with summary_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
    writer.writeheader()
    writer.writerows(summary_rows)
(root / "multiseed_summary.json").write_text(
    json.dumps(summary_rows, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"Wrote {raw_path}")
print(f"Wrote {summary_path}")
for row in summary_rows:
    print(
        f"{row['label']:>14} "
        f"FA={row['fa_mean_percent']:.2f}+/-{row['fa_sample_std_pp']:.2f} pp "
        f"HS={row['hs_mean_percent']:.2f}+/-{row['hs_sample_std_pp']:.2f} pp"
    )
PY

echo "===== Fixed-scale multi-seed confirmation completed ====="
echo "Raw metrics: ${MULTISEED_ROOT}/multiseed_metrics.csv"
echo "Summary: ${MULTISEED_ROOT}/multiseed_summary.csv"
