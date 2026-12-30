# DistilBERT GPU run guide

The current repository contains two verified independent DistilBERT fine-tuning
runs (seeds 123 and 2026). The original seed-42 evaluation reused the baseline
checkpoint and is not an independent training run.

The default plan is to train three additional independent runs (7, 42 and 84)
and combine them with the two legacy runs after validating the recorded
configuration. The original training source for seeds 123 and 2026 is not
committed, so exact implementation parity cannot be verified. If strict
same-runner parity is required, use the all-five mode below.

## Local GPU machine or Kaggle

1. Enable a CUDA GPU in the notebook/runtime settings.
2. Check that the runtime sees it:

```bash
nvidia-smi
```

3. Clone the review branch and install the locked environment:

```bash
git clone https://github.com/MBobie/ReliabilityLab.git
cd ReliabilityLab
git checkout analysis/classifier-inference-audit
python -m pip install uv
uv sync --locked --group dev
```

4. Train the three additional independent seeds:

```bash
uv run python scripts/train_distilbert_independent_seeds.py --seeds 7 42 84
```

The default output root is
`results/distilbert/independent_multiseed/seed_<seed>/`. Each seed writes
`training_info.csv`, `evaluation_runs.csv` and `run_manifest.json`; the
checkpoint is saved under `final_model/` and is ignored by Git.

5. Validate and summarize the five independent runs:

```bash
uv run python scripts/summarize_distilbert_independent_runs.py --source-mode combined
```

The summarizer checks the reuse flag, model, dataset, recorded
hyperparameters, and all ten matched perturbation seeds before writing the
combined five-run summary.

## Strict same-runner five-seed option

Use this option if you want all five seeds trained by the same new code path.
It writes to a separate folder and does not overwrite the three-run default
output:

```bash
uv run python scripts/train_distilbert_independent_seeds.py --seeds 7 42 84 123 2026 --output-root results/distilbert/independent_all_five
uv run python scripts/summarize_distilbert_independent_runs.py --source-mode independent-only --new-root results/distilbert/independent_all_five
```

The strict summary checks that all five runs record the same training
implementation.

## What to commit after a successful run

The model checkpoint directory is ignored. The run metadata and evaluation
tables are small and should be committed so the analysis is reproducible:

```bash
git add results/distilbert/independent_multiseed/
git commit -m "Add independent DistilBERT training-seed results"
git push origin analysis/classifier-inference-audit
```

For the strict all-five run, stage
`results/distilbert/independent_all_five/` instead.

Do not report a five-seed result if any run is missing, reused an existing
checkpoint, or fails the summarizer's configuration and perturbation-seed
checks. Keep the original seed-42 reused-checkpoint record unchanged.
