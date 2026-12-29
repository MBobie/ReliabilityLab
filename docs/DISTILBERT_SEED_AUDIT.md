# DistilBERT training-seed provenance audit

## Finding

The repository's original folder
`results/distilbert/multiseed/seed_42/training_info.csv` records:

- `reused_existing_model=True`;
- source model path: `results\\distilbert\\baseline\\final_model`;
- blank training time and training loss.

Therefore, the seed-42 evaluation reused the earlier baseline checkpoint. It
must not be counted as an independently fine-tuned training seed.

The records for seeds 123 and 2026 both show
`reused_existing_model=False` and separate seed-specific final-model paths.
Their recorded configurations match: DistilBERT base uncased, BANKING77,
3 epochs, learning rate 2e-5, weight decay 0.01, training batch size 16,
evaluation batch size 32 and maximum sequence length 64.

**Verified status before the new independent runs are executed: two independent
fine-tuning seeds (123 and 2026), plus one reused baseline checkpoint (42).**

## Corrected descriptive results from the two independent seeds

The following means first average the ten matched corruption realizations
within each independently trained model, then summarize across the two
training seeds. SD is the sample standard deviation across the two model runs.
These are descriptive results with only two independent training seeds.

| Condition | Mean accuracy | Training-seed SD | Mean retention | Retention SD |
|---|---:|---:|---:|---:|
| Clean | 84.87% | 0.83 pp | 100.00% | 0.00 pp |
| Typo | 69.31% | 0.94 pp | 81.66% | 0.31 pp |
| Character deletion | 74.51% | 0.47 pp | 87.79% | 0.30 pp |
| Word deletion | 69.51% | 0.62 pp | 81.90% | 0.07 pp |

These values supersede the earlier three-artifact summary as evidence about
training-seed variability. The two-seed SD estimates are very uncertain and
should not be used to claim that the transformer result is stable across
training seeds.

## Five-independent-seed completion path

A new runner is provided:

```bash
uv run python scripts/train_distilbert_independent_seeds.py --seeds 7 42 84
```

It trains new checkpoints in
`results/distilbert/independent_multiseed/seed_<seed>/`, leaving the original
seed-42 reused-checkpoint record untouched. It uses the recorded experimental
configuration (3 epochs, 2e-5 learning rate, 0.01 weight decay, batch sizes
16/32 and maximum length 64), then evaluates clean BANKING77 and the three
20%-severity perturbations with the ten matched corruption seeds.

After all three new seeds finish, run:

```bash
uv run python scripts/summarize_distilbert_independent_runs.py
```

The summary script combines newly trained seeds 7, 42 and 84 with the
independently trained existing seeds 123 and 2026. It checks
`reused_existing_model=False`, dataset, model, hyperparameters and the complete
perturbation-seed set before writing any five-seed summary.

### Training implementation caveat

The original training source code for seeds 123 and 2026 is not present in the
repository. Their recorded model, dataset and hyperparameters are available,
but exact optimizer/scheduler, batching and tokenization implementation parity
cannot be independently verified from the committed metadata. The new runner
uses a deterministic PyTorch training loop with AdamW, zero-warmup linear
scheduling, gradient clipping and the same recorded model/hyperparameter
settings. The five-run summary therefore validates seed independence and the
recorded configuration, but it cannot prove byte-for-byte or code-path
equivalence with the two legacy runs. If strict implementation parity is
required for the final paper, rerun all five seeds with the new runner and
use the summarizer's `--source-mode independent-only` option.


For a strict same-runner five-seed analysis, execute:

```bash
uv run python scripts/train_distilbert_independent_seeds.py --seeds 7 42 84 123 2026 --output-root results/distilbert/independent_all_five
uv run python scripts/summarize_distilbert_independent_runs.py --source-mode independent-only --new-root results/distilbert/independent_all_five
```

This writes a separate `distilbert_independent_only_summary.csv` and does not
mix the two legacy runs with the new training implementation.

## Reproducibility and compute notes

The original training metadata reports about 13.6 hours for seed 123 and
2.18 hours for seed 2026. The seed-42 record has no training time because it
reused a checkpoint. The original records do not contain comparable hardware
metadata, so those runtimes should not be interpreted as a hardware-controlled
efficiency comparison.

The new runner writes `training_info.csv`, `evaluation_runs.csv` and
`run_manifest.json` per seed, including software versions, Git revision,
hardware, timing and model parameter count. Model weights are stored under
`final_model/`, which is ignored by Git.

## Manuscript correction

Until the new three runs complete, do not describe the original three
seed-labelled folders as three independently fine-tuned models. The earlier
three-seed statements and training-seed SDs in
`docs/PAPER_RESULTS_DRAFT.md` are superseded by this audit. Once the five-run
summary exists, regenerate the manuscript table from
`distilbert_independent_multiseed_summary.csv`.
