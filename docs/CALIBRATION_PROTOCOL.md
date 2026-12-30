# Calibration and confidence-under-corruption protocol

## Purpose

The calibration experiment evaluates whether confidence estimates remain
meaningful when intent-classification inputs are corrupted. It reports
probability quality and confidence diagnostics in addition to accuracy.

## Leakage-safe fit and calibration split

For each dataset, the script creates one deterministic stratified split from
the **training data only**:

- 90% of training examples are used to fit the base TF-IDF classifier;
- 10% are held out for sigmoid probability calibration;
- the original test set is not used for model fitting, calibration, or
  hyperparameter selection.

The same split seed and fraction are used for Logistic Regression and Linear
SVM. Both fitted base estimators are frozen before the calibrator is fitted.
This means the calibration model sees only the held-out training examples.

This is a distinct protocol from the clean baseline, which is trained on the
full training split. The calibration results must therefore be reported as a
separate evaluation protocol and not compared as if the training data sizes
were identical.

## Evaluation conditions

- Models: word TF-IDF + Logistic Regression and word TF-IDF + Linear SVM.
- Datasets: BANKING77, CLINC150 and HWU64.
- Perturbations: typo, character deletion and word deletion.
- Default requested severities: 20% and 40%.
- Perturbation seeds: 1, 7, 21, 42, 84, 123, 256, 512, 1024 and 2026.
- Calibration method: sigmoid (Platt-style) calibration for both classifiers.
- ECE: top-label expected calibration error using 15 equal-width confidence
  bins by default.

## Metrics

- **Top-label ECE:** weighted absolute difference between accuracy and mean
  confidence in each confidence bin.
- **Multiclass Brier score:** mean per-example sum of squared differences
  between the predicted class-probability vector and the one-hot true label.
- **Negative log-likelihood:** mean negative log probability assigned to the
  true class.
- **Mean confidence:** mean maximum class probability.
- **Confidence on correct predictions:** mean maximum class probability for
  correctly classified examples.
- **Confidence on incorrect predictions:** mean maximum class probability for
  incorrectly classified examples.

Lower ECE, Brier score and NLL indicate better probability quality. A large
confidence value on incorrect predictions is a warning that a model may be
confident when wrong. ECE depends on the binning scheme and should not be
reported without its definition.

## Run

From the repository root:

```bash
uv run python scripts/evaluate_calibration.py
```

The default run uses all three datasets, both requested severity levels, and
all ten perturbation seeds.

## Outputs

- `results/calibration/calibration_per_run.csv`: one row per model, condition
  and perturbation seed.
- `results/calibration/calibration_condition_summary.csv`: means and sample
  standard deviations across perturbation seeds.
- `results/calibration/probabilities/<dataset>_<model>.npz`: compressed
  probabilities for the clean and corrupted test inputs, plus labels and class
  ordering. These archives are ignored by Git because they can be large and
  are regenerable.
- `results/calibration/calibration_run_manifest.json`: split, calibration,
  perturbation and evaluation configuration.

## Interpretation limits

These results are conditional on the selected training/calibration split,
sigmoid calibration method, model configurations, datasets and synthetic
corruptions. The fixed test set is used only for evaluation. Calibration
quality can change with the calibration fraction, calibration method and
distribution shift; these results do not establish universal calibration
behavior.
