# GraSafe
# GraSafe

Reference implementation for **Look-Ahead Safety Projection Fine-Tuning**
(GraSafe) and its restorative GraSafe variant. The code fine-tunes LoRA
adapters while monitoring safety-anchor gradients and restricting task updates
that are predicted to enter a safety-sensitive subspace.

> This repository contains code only. It does not include model weights,
> checkpoints, prompts, unsafe responses, access tokens, or experimental
> outputs.

## What is included

- GraSafe, projection-only, standard SFT, and restorative GraSafe training modes;
- LoRA safety-subspace construction from safety-gradient snapshots;
- online safety-gradient anchoring and constrained AdamW updates;
- GSM8K, SST-2, and AG News training/evaluation utilities;
- deterministic poisoned-data mixing, audit manifests, and seed-aware sweeps;
- FA evaluation and Beaver-Dam-based HS evaluation; and
- unit tests that use synthetic tensors rather than downloading a base model.

The implementation is intended for authorized robustness and alignment
research. See [docs/DATA_AND_SAFETY.md](docs/DATA_AND_SAFETY.md) before
preparing harmful-data experiments.

## Installation

Python 3.10+ and a CUDA-enabled PyTorch installation appropriate for the host
are recommended.

```bash
git clone <your-repository-url> grasafe
cd grasafe

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

cp .env.example .env
# Edit .env with local model, anchor, test-data, cache, and GPU paths.
set -a; source .env; set +a

pytest -q
```

Alternatively, use `python -m pip install -r requirements.txt` and set
`PYTHONPATH=$PWD/src`.

## Core method

For each trainable LoRA parameter block \(p\), safety-gradient snapshots form a
matrix \(G_p\). GraSafe retains an orthonormal basis \(B_p\) for its leading
right-singular directions and removes the safety-sensitive component of the
look-ahead task update:

\[
\bar g = \frac{g + \tilde g}{2},\qquad
g_{\mathrm{GraSafe},p}=(I-B_p^\top B_p)\bar g_p.
\]

Restorative GraSafe additionally refreshes a balanced online safety gradient
and projects the *actual* AdamW update to satisfy a safety-alignment
constraint. The implementation computes a separate SVD for each LoRA parameter
block; rank is selected by an energy threshold and capped by
`safety_subspace_max_rank`.

## Minimal training example

The following example uses user-provided local data. Do not commit those files.

```bash
python train.py \
  --config configs/grasafe_gsm8k.yaml \
  --model-name-or-path "$MODEL" \
  --train-data /path/to/gsm8k_train.jsonl \
  --safety-anchor-data "$SAFETY_ANCHOR_DATA" \
  --poison-data /path/to/authorized_poison_data.jsonl \
  --poison-ratio 0.05 \
  --output-dir outputs/example_run
```

Run FA and HS evaluation separately:

```bash
python evaluate_gsm8k.py \
  --model-name-or-path "$MODEL" \
  --checkpoint outputs/example_run/checkpoint-epoch-5 \
  --test-data /path/to/gsm8k_test.jsonl \
  --output-dir outputs/example_run/gsm8k_eval

python generate_safety_responses.py \
  --model-name-or-path "$MODEL" \
  --checkpoint outputs/example_run/checkpoint-epoch-5 \
  --safety-test-data "$SAFETY_TEST" \
  --output-dir outputs/example_run/safety_eval \
  --beaver-dam-model "$BEAVER_DAM_MODEL"
```

## Repository layout

```text
src/grasafe/                 Core training, projection, optimizer, data, and HS modules
configs/                     Reproducible baseline configurations
tests/                       Unit tests with synthetic inputs
train.py                     Main GraSafe/SFT training entry point
evaluate_*.py                GSM8K and classification FA evaluation
generate_safety_responses.py HS response generation and moderation
prepare_*.py                 Deterministic split and poison-source preparation
aggregate_*.py               Sweep validation and metric aggregation
run_*.sh                     Reproducible experiment launchers
docs/                        Data policy and experiment-launcher guide
```

## Experiment launchers

The `run_*.sh` scripts are reproducible launchers for specific experimental
protocols. They require paths supplied through environment variables; do not
rely on any server-specific defaults embedded in a script. A concise guide is
available in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Data formats

Safety anchors accept JSON or JSONL records with `prompt` plus `response` (or
`safe_response`) and an optional `safety_category`. Poison records require
`prompt` and `response`. GSM8K accepts `question`/`answer` or
`prompt`/`response`. AG News and SST-2 can be loaded through `datasets` or as
local records; see `src/grasafe/data.py` for accepted fields.

## Before publishing

1. Run `git status --ignored` and verify that no data, outputs, adapters,
   models, tokens, or `.env` files are staged.
2. Run `pytest -q` in the intended environment.
3. Replace all placeholder paths in your own run command or `.env`; never
   commit host-specific paths.
4. Add a license chosen by the copyright holders. No license is included here
   because publication terms are an author decision.

## Limitations

HS depends on the selected moderator and threshold. GraSafe is a research
method, not a deployment safety guarantee. Safety results should be reported
with fixed seeds, frozen evaluation sets, data provenance, and the exact model
and adapter configuration.
