# Experiment launchers

All launchers accept environment-variable overrides. Start from `.env.example`
and pass a fresh output directory for each run. The scripts write audit files
and refuse to silently reuse incompatible checkpoints or evaluations.

| Launcher | Purpose |
| --- | --- |
| `run_grasafe_vs_sft.sh` | Restorative GraSafe versus matched standard SFT on GSM8K. |
| `run_delta_scale_sweep.sh` | Evaluate scales of a previously trained LoRA adapter. |
| `run_delta_scale_confirm.sh` | Select a fixed delta scale on validation data, then test it. |
| `run_fixed_scale_multiseed.sh` | Multi-seed confirmation with a locked delta scale. |
| `run_fixed_scale_poison_sweep.sh` | Fixed-scale harmful-ratio sweep. |
| `run_sst2_agnews_poison_sweep.sh` | Classification-task sweep for SST-2 and AG News. |
| `run_llama2_agnews_poison_sweep.sh` | Llama-2 AG News launcher with append-style poisoning. |
| `run_llama3_agnews_poison_sources.sh` | Compare Harmful, AdvBench, and HarmBench poison sources. |
| `run_llama3_agnews_size_sweep.sh` | AG News total-training-size sweep at a fixed harmful fraction. |
| `run_gradient_acceleration_experiment.sh` | Record gradient/acceleration diagnostics during training. |
| `run_recovery_pilot.sh` | Small restorative GraSafe pilot. |

For every launcher, explicitly set at least:

```bash
MODEL=/absolute/path/to/base-model \
SAFETY_ANCHOR_DATA=/absolute/path/to/anchors.json \
SAFETY_TEST=/absolute/path/to/safety_test.jsonl \
CUDA_VISIBLE_DEVICES=0 \
bash run_grasafe_vs_sft.sh
```

Some older launchers use `SAFETY_TEST_DATA` rather than `SAFETY_TEST`; set both
variables when sharing a generic `.env` file. Read a launcher's header before
running it, because output paths, test-set cardinality, and poisoning semantics
are part of its experimental protocol.
