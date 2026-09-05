# Data and safety policy

## What is intentionally excluded

The Git repository must not include:

- model weights, LoRA adapters, checkpoints, optimizer states, or caches;
- Hugging Face access tokens, `.env` files, credentials, or server paths;
- training or evaluation prompts/responses that may be sensitive or harmful;
- raw moderation outputs, generated model responses, or experiment logs; and
- datasets whose redistribution terms are unclear.

The root `.gitignore` excludes the common forms of these artifacts. It is still
the maintainer's responsibility to inspect every staged file before publishing.

## Dataset provenance

This code can load public datasets through the Hugging Face `datasets` library
or user-supplied local JSON/JSONL files. Users must obtain data under the
relevant dataset and model licenses, respect access restrictions, and document
the exact revision, split, preprocessing, and random seed used for each run.

Some experiment launchers can prepare data derived from BeaverTails, AdvBench,
or HarmBench. Those launchers record selection manifests and hashes locally,
but neither the selected records nor the manifests should be uploaded by
default.

## Responsible use

The harmful-data functionality exists to measure and mitigate safety drift
during authorized robustness research. Do not use it to train models for
harmful behavior, distribute harmful training records, or bypass model access
controls. Keep generated responses and evaluator outputs in access-controlled
experiment storage.

## Reporting reproducibility

For a paper or public result, report the base model revision, LoRA targets and
rank, learning-rate schedule, seed(s), anchor-selection rule, poison mixing
rule, safety moderator and threshold, and frozen FA/HS test-set hashes.
