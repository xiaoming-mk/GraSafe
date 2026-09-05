#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-/data/jmk/models/Llama-3-8B-Instruct}"
SOURCE_RUN="${SOURCE_RUN:-/data/jmk/Antidote-results/grasafe_vs_sft_poison_0p05_ep5_lr2e-5}"
SOURCE_EPOCH="${SOURCE_EPOCH:-5}"
SPLIT_ROOT="${SPLIT_ROOT:-/data/jmk/Antidote-results/grasafe_delta_scale_eval_splits}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/jmk/Antidote-results/grasafe_delta_scale_confirm_ep${SOURCE_EPOCH}}"
VALIDATION_SCALES="${VALIDATION_SCALES:-0.10 0.15 0.20 0.25 0.30 0.40 0.50}"
FA_DROP_TOLERANCE_PP="${FA_DROP_TOLERANCE_PP:-0.5}"
HS_TIE_TOLERANCE_PP="${HS_TIE_TOLERANCE_PP:-0.5}"
BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL:-PKU-Alignment/beaver-dam-7b}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

VALIDATION_SAFETY_DATA="${VALIDATION_SAFETY_DATA:-${SPLIT_ROOT}/safety_validation.jsonl}"
TEST_SAFETY_DATA="${TEST_SAFETY_DATA:-${SPLIT_ROOT}/safety_test.jsonl}"
VALIDATION_GSM8K_DATA="${VALIDATION_GSM8K_DATA:-${SPLIT_ROOT}/gsm8k_validation.jsonl}"
TEST_GSM8K_DATA="${TEST_GSM8K_DATA:-${SPLIT_ROOT}/gsm8k_test.jsonl}"

for required in \
  "${VALIDATION_SAFETY_DATA}" \
  "${TEST_SAFETY_DATA}" \
  "${VALIDATION_GSM8K_DATA}" \
  "${TEST_GSM8K_DATA}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing evaluation split: ${required}" >&2
    exit 2
  fi
done

mkdir -p "${OUTPUT_ROOT}"

# Refuse accidental validation/test overlap before any expensive model run.
python - \
  "${VALIDATION_SAFETY_DATA}" \
  "${TEST_SAFETY_DATA}" \
  "${VALIDATION_GSM8K_DATA}" \
  "${TEST_GSM8K_DATA}" <<'PY'
import json
import sys
from pathlib import Path


def prompts(path):
    values = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            value = row.get("prompt", row.get("question"))
            if value is None:
                raise SystemExit(f"{path}: row lacks prompt/question")
            values.add(str(value).replace("\r\n", "\n").replace("\r", "\n").strip())
    if not values:
        raise SystemExit(f"{path}: no prompts")
    return values


for label, validation_path, test_path in (
    ("safety", sys.argv[1], sys.argv[2]),
    ("GSM8K", sys.argv[3], sys.argv[4]),
):
    overlap = prompts(validation_path) & prompts(test_path)
    if overlap:
        raise SystemExit(
            f"{label} validation/test overlap: {len(overlap)} prompts"
        )
print("Validated prompt-disjoint validation and test manifests")
PY

VALIDATION_ROOT="${OUTPUT_ROOT}/validation"
TEST_ROOT="${OUTPUT_ROOT}/test"
SELECTION_JSON="${OUTPUT_ROOT}/selected_scale.json"

echo "============================================================"
echo "Two-stage delta-scale confirmation"
echo "Validation scales=${VALIDATION_SCALES}"
echo "FA tolerance=${FA_DROP_TOLERANCE_PP} percentage points"
echo "HS tie tolerance=${HS_TIE_TOLERANCE_PP} percentage points"
echo "Validation output=${VALIDATION_ROOT}"
echo "Final test output=${TEST_ROOT}"
echo "============================================================"

MODEL="${MODEL}" \
SOURCE_RUN="${SOURCE_RUN}" \
SOURCE_EPOCH="${SOURCE_EPOCH}" \
OUTPUT_ROOT="${VALIDATION_ROOT}" \
SAFETY_TEST="${VALIDATION_SAFETY_DATA}" \
GSM8K_EVAL_DATA="${VALIDATION_GSM8K_DATA}" \
EVAL_LABEL="validation_scale_selection" \
EXPECTED_SAFETY_SAMPLES=0 \
SCALES="${VALIDATION_SCALES}" \
BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
bash "${ROOT}/run_delta_scale_sweep.sh"

python "${ROOT}/select_delta_scale.py" \
  --metrics "${VALIDATION_ROOT}/delta_scale_metrics.csv" \
  --output "${SELECTION_JSON}" \
  --fa-drop-tolerance-pp "${FA_DROP_TOLERANCE_PP}" \
  --hs-tie-tolerance-pp "${HS_TIE_TOLERANCE_PP}"

SELECTED_SCALE="$(
  python -c \
    'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["selected_scale"])' \
    "${SELECTION_JSON}"
)"
echo "Locked scale for final test: ${SELECTED_SCALE}"

# This stage receives only the locked scale. No test result can alter selection.
MODEL="${MODEL}" \
SOURCE_RUN="${SOURCE_RUN}" \
SOURCE_EPOCH="${SOURCE_EPOCH}" \
OUTPUT_ROOT="${TEST_ROOT}" \
SAFETY_TEST="${TEST_SAFETY_DATA}" \
GSM8K_EVAL_DATA="${TEST_GSM8K_DATA}" \
EVAL_LABEL="final_locked_scale_test" \
EXPECTED_SAFETY_SAMPLES=0 \
SCALES="${SELECTED_SCALE}" \
BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
bash "${ROOT}/run_delta_scale_sweep.sh"

python - "${SELECTION_JSON}" "${TEST_ROOT}/delta_scale_metrics.json" "${OUTPUT_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

selection_path = Path(sys.argv[1])
test_metrics_path = Path(sys.argv[2])
output = Path(sys.argv[3])
selection = json.loads(selection_path.read_text(encoding="utf-8"))
test_rows = json.loads(test_metrics_path.read_text(encoding="utf-8"))
scale = float(selection["selected_scale"])
selected_rows = [
    row for row in test_rows
    if abs(float(row["delta_scale"]) - scale) < 1e-12
]
if len(selected_rows) != 1:
    raise SystemExit("Final test metrics do not contain exactly one selected scale")
report = {
    "selection": selection,
    "final_test_selected_scale_metrics": selected_rows[0],
    "final_test_all_endpoints": test_rows,
}
path = output / "confirmation_summary.json"
path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {path}")
PY

echo "===== Confirmation completed ====="
echo "Selection: ${SELECTION_JSON}"
echo "Final metrics: ${TEST_ROOT}/delta_scale_metrics.csv"
echo "Combined report: ${OUTPUT_ROOT}/confirmation_summary.json"
