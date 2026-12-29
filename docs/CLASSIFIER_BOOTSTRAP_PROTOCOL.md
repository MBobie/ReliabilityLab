# LR-versus-SVM example-level bootstrap protocol

## Purpose

The seed-level paired t-tests in the classifier inference audit quantify
variation across the ten stochastic corruption realizations on fixed test
sets. This protocol adds a second uncertainty analysis in which the original
test example is the resampling unit.

## Controlled comparison

- Logistic Regression and Linear SVM use the same word TF-IDF representation.
- Both models are trained on the same training split for each dataset.
- The test examples and true labels are identical for both models.
- Perturbations are generated once per seed and the same corrupted text is
  evaluated by both classifiers.
- The matched perturbation seeds are 1, 7, 21, 42, 84, 123, 256, 512, 1024 and
  2026.
- The default requested severity levels are 20% and 40%.
- Perturbations are typo, character deletion and word deletion.

## Resampling procedure

For each dataset, perturbation and severity:

1. Calculate per-example correctness for each model on the clean test set.
2. For each of the ten matched corruption seeds, calculate per-example
   correctness for both models on the same corrupted inputs.
3. Average each example's correctness over the ten corruption realizations.
   This produces one seed-averaged perturbed correctness score per original
   test example and model.
4. Resample original test-example indices jointly with replacement. The same
   sampled indices are used for both models and for clean and perturbed
   outcomes.
5. Recalculate the SVM-minus-LR difference in perturbed accuracy and the
   difference in accuracy retention for each bootstrap replicate.
6. Report percentile 95% intervals from 5,000 bootstrap replicates by default.

Retention is computed within each bootstrap sample as perturbed accuracy
divided by that model's clean accuracy. Bootstrap resampling is paired across
models and conditions.

## Run

From the repository root:

```bash
uv run python scripts/bootstrap_classifier_effect.py
```

Optional controls:

```bash
uv run python scripts/bootstrap_classifier_effect.py \
  --datasets banking77 clinc150 hwu64 \
  --severities 0.20 0.40 \
  --n-bootstrap 5000 \
  --bootstrap-seed 2026
```

## Outputs

- `results/bootstrap/classifier_example_bootstrap_summary.csv`: paper-ready
  paired effect estimates and bootstrap intervals.
- `results/bootstrap/classifier_example_scores.csv`: one row per test example
  and evaluated condition, including clean and seed-averaged correctness.
- `results/predictions/classifier_example_predictions_<dataset>.csv.gz`:
  raw per-example predictions, labels, model, perturbation, requested and
  realized severity, and seed. These files are intentionally ignored by Git
  because they are regenerable and can be large.

## Interpretation limits

The intervals quantify uncertainty over test examples conditional on the
trained model pair and the selected ten perturbation realizations. They do not
quantify training-seed variability, uncertainty from drawing a new dataset,
or uncertainty over alternative corruption generators. Report these results
alongside, not instead of, the matched perturbation-seed analysis.


## Example-level permutation inference

The current runner additionally performs a two-sided paired sign-flip
permutation test for the SVM-minus-Logistic-Regression difference in
per-example correctness. For each test example, correctness is first averaged
over the ten matched corruption seeds; the sign-flip test then treats the
original test example as the exchangeable unit. It uses 5,000 Monte Carlo
permutations and a deterministic condition-specific seed.

Raw permutation p-values are Holm-adjusted across the 18 pre-specified
dataset × perturbation × severity conditions. The bootstrap confidence
intervals and permutation p-values answer complementary questions: the former
quantify the paired effect-size uncertainty over examples, while the latter
test the null of no mean paired correctness difference. Both are conditional
on the fitted model pair and the selected corruption realizations.
