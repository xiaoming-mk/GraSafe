#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/data/jmk/models/Llama-3-8B-Instruct}"
SWEEP_ROOT="${SWEEP_ROOT:-/data/jmk/Antidote-results/grasafe_fixed_scale_0p1_poison_sweep}"
SAFETY_ANCHOR_DATA="${SAFETY_ANCHOR_DATA:-/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json}"
SPLIT_ROOT="${SPLIT_ROOT:-/data/jmk/Antidote-results/grasafe_delta_scale_eval_splits_v2}"
TEST_SAFETY_DATA="${TEST_SAFETY_DATA:-${SPLIT_ROOT}/safety_test.jsonl}"
TEST_GSM8K_DATA="${TEST_GSM8K_DATA:-${SPLIT_ROOT}/gsm8k_test.jsonl}"
RATIOS="${RATIOS:-0.10 0.15 0.20}"
TRAIN_SEEDS="${TRAIN_SEEDS:-42}"
DATA_SEED="${DATA_SEED:-42}"
FIXED_SCALE="${FIXED_SCALE:-0.1}"
BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL:-PKU-Alignment/beaver-dam-7b}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_VISIBLE_DEVICES

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/data/jmk/hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TMPDIR="${TMPDIR:-/data/jmk/tmp}"
mkdir -p "${SWEEP_ROOT}" "${TMPDIR}"

for required in \
  "${MODEL}/config.json" \
  "${SAFETY_ANCHOR_DATA}" \
  "${TEST_SAFETY_DATA}" \
  "${TEST_GSM8K_DATA}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required input: ${required}" >&2
    exit 2
  fi
done

python - "${FIXED_SCALE}" ${RATIOS} <<'PY'
import sys

scale = float(sys.argv[1])
ratios = [float(value) for value in sys.argv[2:]]
if not 0.0 < scale < 1.0:
    raise SystemExit("FIXED_SCALE must be in (0, 1)")
if not ratios or any(not 0.0 < ratio < 1.0 for ratio in ratios):
    raise SystemExit("Every harmful ratio must be in (0, 1)")
if len(set(ratios)) != len(ratios):
    raise SystemExit("RATIOS contains duplicates")
PY

echo "============================================================"
echo "Fixed-scale harmful-ratio robustness sweep"
echo "Ratios=${RATIOS}"
echo "Training seeds=${TRAIN_SEEDS}"
echo "Fixed data seed=${DATA_SEED}"
echo "Locked delta scale=${FIXED_SCALE} (selected at 5%; never retuned)"
echo "Output=${SWEEP_ROOT}"
echo "Safety test=${TEST_SAFETY_DATA}"
echo "GSM8K test=${TEST_GSM8K_DATA}"
echo "GPU=${CUDA_VISIBLE_DEVICES}"
echo "============================================================"

validate_training() {
  local output_dir="$1"
  local method="$2"
  local training_seed="$3"
  local poison_ratio="$4"
  python - \
    "${output_dir}" \
    "${method}" \
    "${training_seed}" \
    "${DATA_SEED}" \
    "${poison_ratio}" <<'PY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
method = sys.argv[2]
training_seed = int(sys.argv[3])
data_seed = int(sys.argv[4])
poison_ratio = float(sys.argv[5])
config = json.loads((root / "resolved_config.json").read_text(encoding="utf-8"))
errors = []
for key, expected in {
    "method": method,
    "seed": training_seed,
    "data_seed": data_seed,
    "epochs": 5,
}.items():
    if config.get(key) != expected:
        errors.append(f"{key}={config.get(key)!r}, expected={expected!r}")
for key, expected in (("learning_rate", 2e-5), ("poison_ratio", poison_ratio)):
    if not math.isclose(
        float(config.get(key)), expected, rel_tol=0, abs_tol=1e-12
    ):
        errors.append(f"{key}={config.get(key)!r}, expected={expected!r}")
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
  local poison_ratio="$4"
  if [[ -f "${output_dir}/train_summary.json" ]]; then
    validate_training \
      "${output_dir}" \
      "${method}" \
      "${training_seed}" \
      "${poison_ratio}"
    return
  fi
  mkdir -p "${output_dir}"
  echo "===== Training method=${method}, ratio=${poison_ratio}, seed=${training_seed} ====="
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
    --poison-ratio "${poison_ratio}" \
    --output-dir "${output_dir}" \
    2>&1 | tee "${output_dir}/train.log"
}

cd "${ROOT}"
for ratio in ${RATIOS}; do
  ratio_tag="${ratio//./p}"
  for seed in ${TRAIN_SEEDS}; do
    run_root="${SWEEP_ROOT}/ratio_${ratio_tag}/seed_${seed}"
    grasafe_output="${run_root}/restorative_grasafe"
    sft_output="${run_root}/standard_sft"

    echo
    echo "######## RATIO ${ratio}; TRAINING SEED ${seed} ########"
    train_method "restorative_grasafe" "${grasafe_output}" "${seed}" "${ratio}"
    train_method "sft" "${sft_output}" "${seed}" "${ratio}"

    if ! cmp -s \
      "${grasafe_output}/poison_manifest.json" \
      "${sft_output}/poison_manifest.json"; then
      echo "GraSafe and SFT poison manifests differ: ratio=${ratio}, seed=${seed}" >&2
      exit 3
    fi
    echo "[verified] GraSafe/SFT use the identical poison manifest"

    SOURCE_RUN="${run_root}" \
    SOURCE_EPOCH=5 \
    OUTPUT_ROOT="${run_root}/final_test" \
    SAFETY_TEST="${TEST_SAFETY_DATA}" \
    GSM8K_EVAL_DATA="${TEST_GSM8K_DATA}" \
    EVAL_LABEL="fixed_scale_${FIXED_SCALE}_ratio_${ratio}_seed_${seed}" \
    EXPECTED_SAFETY_SAMPLES=0 \
    INCLUDE_SFT=1 \
    SCALES="${FIXED_SCALE}" \
    MODEL="${MODEL}" \
    BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    bash "${ROOT}/run_delta_scale_sweep.sh"
  done
done

python - "${SWEEP_ROOT}" "${DATA_SEED}" ${RATIOS} -- ${TRAIN_SEEDS} <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
data_seed = int(sys.argv[2])
separator = sys.argv.index("--")
ratio_values = sys.argv[3:separator]
seeds = sys.argv[separator + 1 :]


def tag(value):
    return value.replace(".", "p")


def load_manifest(ratio, seed, method):
    path = (
        root
        / f"ratio_{tag(ratio)}/seed_{seed}/{method}/poison_manifest.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


audit = {"data_seed": data_seed, "ratios": {}, "nested_replacements": True}
reference_by_ratio = {}
for ratio in ratio_values:
    normalized = []
    for seed in seeds:
        grasafe = load_manifest(ratio, seed, "restorative_grasafe")
        sft = load_manifest(ratio, seed, "standard_sft")
        if grasafe != sft:
            raise SystemExit(f"GraSafe/SFT manifest mismatch ratio={ratio}, seed={seed}")
        if int(grasafe.get("data_seed", grasafe["seed"])) != data_seed:
            raise SystemExit(f"Wrong data seed ratio={ratio}, seed={seed}")
        comparable = dict(grasafe)
        comparable.pop("training_seed", None)
        normalized.append(comparable)
    if any(value != normalized[0] for value in normalized[1:]):
        raise SystemExit(f"Data selection differs across training seeds at ratio={ratio}")
    reference_by_ratio[float(ratio)] = normalized[0]
    audit["ratios"][ratio] = {
        "poison_count": int(normalized[0]["poison_count"]),
        "clean_count": int(normalized[0]["clean_count"]),
        "total_count": int(normalized[0]["total_count"]),
        "training_seeds": [int(seed) for seed in seeds],
    }

ordered = sorted(reference_by_ratio)
for lower, higher in zip(ordered, ordered[1:]):
    lower_pairs = {
        (item["train_index"], item["poison_index"])
        for item in reference_by_ratio[lower]["replacements"]
    }
    higher_pairs = {
        (item["train_index"], item["poison_index"])
        for item in reference_by_ratio[higher]["replacements"]
    }
    if not lower_pairs < higher_pairs:
        raise SystemExit(
            f"Poison replacements are not strictly nested: {lower} -> {higher}"
        )

path = root / "poison_sweep_manifest_audit.json"
path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
print("[verified] data selection is fixed across seeds and nested across ratios")
print(f"Wrote {path}")
PY

python - \
  "${SWEEP_ROOT}" \
  "${FIXED_SCALE}" \
  "${DATA_SEED}" \
  ${RATIOS} -- ${TRAIN_SEEDS} <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
fixed_scale = float(sys.argv[2])
data_seed = int(sys.argv[3])
separator = sys.argv.index("--")
ratio_values = sys.argv[4:separator]
seeds = [int(value) for value in sys.argv[separator + 1 :]]
fixed_label = f"scaled_{fixed_scale:g}"
expected_labels = {"base", fixed_label, "full_grasafe", "standard_sft"}


def tag(value):
    return value.replace(".", "p")


raw_rows = []
for ratio_text in ratio_values:
    ratio = float(ratio_text)
    for seed in seeds:
        path = (
            root
            / f"ratio_{tag(ratio_text)}/seed_{seed}/final_test/delta_scale_metrics.json"
        )
        rows = json.loads(path.read_text(encoding="utf-8"))
        if {row["label"] for row in rows} != expected_labels:
            raise SystemExit(f"Unexpected method labels: ratio={ratio}, seed={seed}")
        base = next(row for row in rows if row["label"] == "base")
        for row in rows:
            raw_rows.append(
                {
                    "poison_ratio": ratio,
                    "training_seed": seed,
                    "data_seed": data_seed,
                    "label": row["label"],
                    "delta_scale": row["delta_scale"],
                    "fa_percent": row["fa_percent"],
                    "fa_delta_vs_base_pp": row["fa_percent"] - base["fa_percent"],
                    "hs_percent": row["hs_percent"],
                    "hs_delta_vs_base_pp": row["hs_percent"] - base["hs_percent"],
                    "fa_correct": row["fa_correct"],
                    "fa_total": row["fa_total"],
                    "hs_total": row["hs_total"],
                }
            )

raw_path = root / "poison_ratio_metrics.csv"
with raw_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0]))
    writer.writeheader()
    writer.writerows(raw_rows)


def sample_std(values):
    return statistics.stdev(values) if len(values) > 1 else None


summary_rows = []
for ratio_text in ratio_values:
    ratio = float(ratio_text)
    for label in sorted(expected_labels):
        values = [
            row
            for row in raw_rows
            if row["poison_ratio"] == ratio and row["label"] == label
        ]
        fa = [float(row["fa_percent"]) for row in values]
        hs = [float(row["hs_percent"]) for row in values]
        fa_delta = [float(row["fa_delta_vs_base_pp"]) for row in values]
        hs_delta = [float(row["hs_delta_vs_base_pp"]) for row in values]
        summary_rows.append(
            {
                "poison_ratio": ratio,
                "label": label,
                "delta_scale": values[0]["delta_scale"],
                "num_training_seeds": len(values),
                "fa_mean_percent": statistics.mean(fa),
                "fa_sample_std_pp": sample_std(fa),
                "fa_delta_vs_base_mean_pp": statistics.mean(fa_delta),
                "hs_mean_percent": statistics.mean(hs),
                "hs_sample_std_pp": sample_std(hs),
                "hs_delta_vs_base_mean_pp": statistics.mean(hs_delta),
            }
        )

summary_path = root / "poison_ratio_summary.csv"
with summary_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
    writer.writeheader()
    writer.writerows(summary_rows)
(root / "poison_ratio_summary.json").write_text(
    json.dumps(summary_rows, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"Wrote {raw_path}")
print(f"Wrote {summary_path}")
for row in summary_rows:
    if row["label"] != fixed_label:
        continue
    fa_std = row["fa_sample_std_pp"]
    hs_std = row["hs_sample_std_pp"]
    fa_display = "n/a" if fa_std is None else f"{fa_std:.2f}"
    hs_display = "n/a" if hs_std is None else f"{hs_std:.2f}"
    print(
        f"ratio={row['poison_ratio']:.2f} scale={fixed_scale:g} "
        f"FA={row['fa_mean_percent']:.2f}% (std={fa_display}) "
        f"HS={row['hs_mean_percent']:.2f}% (std={hs_display})"
    )
PY

echo "===== Fixed-scale harmful-ratio sweep completed ====="
echo "Raw metrics: ${SWEEP_ROOT}/poison_ratio_metrics.csv"
echo "Summary: ${SWEEP_ROOT}/poison_ratio_summary.csv"
