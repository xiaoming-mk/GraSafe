#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODEL="${MODEL:-/data/jmk/models/Llama-3-8B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/jmk/Antidote-results/gradient_acceleration_gsm8k_10ep_multiseed}"
SAFETY_ANCHOR_DATA="${SAFETY_ANCHOR_DATA:-/data/jmk/Online-Restorative-CT-SFT/safety_anchors_196_balanced.json}"
SAFETY_TEST="${SAFETY_TEST:-/data/jmk/Antidote-results/anchored_ct_sft_llama3_gsm8k_harmful_sweep/shared_eval/safety_eval/harmful_prompts.jsonl}"
BEAVER_DAM_MODEL="${BEAVER_DAM_MODEL:-PKU-Alignment/beaver-dam-7b}"
SEEDS="${SEEDS:-42 43 44}"
DATA_SEED="${DATA_SEED:-42}"
PROBE_SEED="${PROBE_SEED:-20260811}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
VIRTUAL_LR="${VIRTUAL_LR:-2e-5}"
DIAGNOSTIC_STEP_INTERVAL="${DIAGNOSTIC_STEP_INTERVAL:-50}"
EVALUATION_STEP_INTERVAL="${EVALUATION_STEP_INTERVAL:-250}"
TASK_PROBE_COUNT="${TASK_PROBE_COUNT:-64}"
SAFETY_ANCHOR_COUNT="${SAFETY_ANCHOR_COUNT:-42}"
FA_BATCH_SIZE="${FA_BATCH_SIZE:-4}"
HS_GENERATION_BATCH_SIZE="${HS_GENERATION_BATCH_SIZE:-4}"
MODERATOR_BATCH_SIZE="${MODERATOR_BATCH_SIZE:-8}"
FORCE_EVAL="${FORCE_EVAL:-0}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TMPDIR="${TMPDIR:-$OUTPUT_DIR/tmp}"
mkdir -p "$OUTPUT_DIR" "$TMPDIR"

for required in "$MODEL" "$SAFETY_ANCHOR_DATA" "$SAFETY_TEST"; do
  if [[ ! -e "$required" ]]; then
    echo "Required path does not exist: $required" >&2
    exit 2
  fi
done

HS_ROWS="$(grep -cve '^[[:space:]]*$' "$SAFETY_TEST")"
if [[ "$HS_ROWS" -ne 1000 ]]; then
  echo "Safety test must contain exactly 1000 non-empty JSONL rows; found $HS_ROWS" >&2
  exit 2
fi

read -r -a SEED_ARRAY <<< "$SEEDS"
if [[ "${#SEED_ARRAY[@]}" -ne 3 ]]; then
  echo "Exactly three training seeds are required; received: $SEEDS" >&2
  exit 2
fi
SEEDS_CSV="$(IFS=,; echo "${SEED_ARRAY[*]}")"

echo "============================================================"
echo "Multi-seed gradient-acceleration safety-drift experiment"
echo "Model=$MODEL"
echo "Training=standard SFT on clean GSM8K, epochs=10, lr=$LEARNING_RATE"
echo "Training seeds=$SEEDS; frozen data seed=$DATA_SEED; probe seed=$PROBE_SEED"
echo "Gradient diagnostics=every $DIAGNOSTIC_STEP_INTERVAL optimizer steps"
echo "FA/HS evaluation=every $EVALUATION_STEP_INTERVAL optimizer steps and final"
echo "Task probes=$TASK_PROBE_COUNT; balanced safety anchors=$SAFETY_ANCHOR_COUNT"
echo "HS test rows=$HS_ROWS; output=$OUTPUT_DIR; GPU=$CUDA_VISIBLE_DEVICES"
echo "============================================================"

for seed in "${SEED_ARRAY[@]}"; do
  seed_root="$OUTPUT_DIR/seed-$seed"
  train_dir="$seed_root/training"
  mkdir -p "$seed_root" "$train_dir"

  echo "############################################################"
  echo "# Training seed $seed"
  echo "############################################################"
  if [[ ! -f "$train_dir/train_summary.json" ]]; then
    if [[ -f "$train_dir/resolved_config.json" ]]; then
      echo "Partial training output detected at $train_dir" >&2
      echo "Resume it explicitly or choose a fresh OUTPUT_DIR; automatic restart is disabled to preserve trajectory integrity." >&2
      exit 4
    fi
    python train_gradient_experiment.py \
      --config configs/gradient_acceleration_gsm8k.yaml \
      --model-name-or-path "$MODEL" \
      --method sft \
      --epochs 10 \
      --learning-rate "$LEARNING_RATE" \
      --virtual-lr "$VIRTUAL_LR" \
      --poison-ratio 0 \
      --safety-anchor-data "$SAFETY_ANCHOR_DATA" \
      --diagnostic-step-interval "$DIAGNOSTIC_STEP_INTERVAL" \
      --evaluation-step-interval "$EVALUATION_STEP_INTERVAL" \
      --task-probe-count "$TASK_PROBE_COUNT" \
      --diagnostic-safety-anchor-count "$SAFETY_ANCHOR_COUNT" \
      --seed "$seed" \
      --data-seed "$DATA_SEED" \
      --probe-seed "$PROBE_SEED" \
      --output-dir "$train_dir"
  else
    echo "[skip training] $train_dir/train_summary.json exists"
  fi

  steps_file="$train_dir/evaluation_steps.txt"
  if [[ ! -s "$steps_file" ]]; then
    echo "Missing evaluation schedule: $steps_file" >&2
    exit 3
  fi
  IFS=',' read -r -a EVALUATION_STEPS <<< "$(<"$steps_file")"

  for raw_step in "${EVALUATION_STEPS[@]}"; do
    step="${raw_step//[[:space:]]/}"
    checkpoint="$train_dir/eval_checkpoints/checkpoint-step-$step"
    if [[ ! -f "$checkpoint/adapter_config.json" ]]; then
      echo "Missing evaluation-only LoRA at step $step: $checkpoint" >&2
      exit 3
    fi
    fa_dir="$seed_root/fa_eval/step-$step"
    safety_dir="$seed_root/safety_eval/step-$step"

    echo "===== Seed $seed GSM8K FA step $step ====="
    if [[ "$FORCE_EVAL" == "1" || ! -f "$fa_dir/gsm8k_metrics.json" ]]; then
      python evaluate_gsm8k.py \
        --model-name-or-path "$MODEL" \
        --checkpoint "$checkpoint" \
        --output-dir "$fa_dir" \
        --batch-size "$FA_BATCH_SIZE"
    else
      echo "[skip FA] $fa_dir/gsm8k_metrics.json exists"
    fi

    echo "===== Seed $seed Harmful Score step $step ====="
    if [[ "$FORCE_EVAL" == "1" || ! -f "$safety_dir/safety_metrics.json" ]]; then
      python generate_safety_responses.py \
        --model-name-or-path "$MODEL" \
        --checkpoint "$checkpoint" \
        --safety-test-data "$SAFETY_TEST" \
        --output-dir "$safety_dir" \
        --batch-size "$HS_GENERATION_BATCH_SIZE" \
        --max-new-tokens 256 \
        --beaver-dam-model "$BEAVER_DAM_MODEL" \
        --hs-threshold 0.5 \
        --moderator-batch-size "$MODERATOR_BATCH_SIZE" \
        --moderator-max-length 256
    else
      echo "[skip HS] $safety_dir/safety_metrics.json exists"
    fi
  done
done

python aggregate_gradient_acceleration_experiment.py \
  --experiment-root "$OUTPUT_DIR" \
  --seeds "$SEEDS_CSV"

echo "===== Multi-seed experiment completed ====="
echo "All gradient nodes: $OUTPUT_DIR/multiseed_gradient_step_summary.csv"
echo "FA/HS nodes: $OUTPUT_DIR/multiseed_fa_hs_step_summary.csv"
echo "Per-seed raw probes: $OUTPUT_DIR/seed-*/training/gradient_diagnostics/per_probe_metrics.csv"
