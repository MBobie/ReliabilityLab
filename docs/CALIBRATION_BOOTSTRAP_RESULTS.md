# Calibration example-level bootstrap results

## Scope and resampling protocol

This analysis extends the leakage-safe sigmoid-calibration experiment in
`docs/CALIBRATION_RESULTS.md`. It uses the six saved probability archives
from the completed classical experiment workflow and compares word TF-IDF
+ Linear SVM against word TF-IDF + Logistic Regression on BANKING77,
CLINC150 and HWU64.

For each dataset and condition (clean; typo, character deletion and word
deletion at 20% and 40%), the reported point estimate is the mean of the
per-seed metric estimates. For corrupted conditions, the same original test
examples are resampled with replacement for both classifiers and across all
ten matched perturbation seeds. Metrics are calculated within each resampled
seed and then averaged over seeds. Clean conditions have one probability
matrix and no perturbation-seed dimension. This is a paired example bootstrap
conditional on the fitted models, calibration split and selected perturbation
seeds; it does not resample training data or perturbation seeds.

The final analysis used 5,000 paired bootstrap replicates and 15 equal-width
top-label ECE bins. The intervals are percentile 95% CIs. For corrupted
conditions, each resample uses the same test-example indices for both
classifiers and across the ten matched perturbation seeds; the per-seed
metrics are averaged within each bootstrap replicate.

## Paired SVM-minus-Logistic-Regression differences

Across the 21 dataset-by-condition comparisons:

| Metric | Mean paired difference | 95% CI pattern |
|---|---:|---|
| Top-label ECE | -0.0749 | SVM lower in 21/21 intervals |
| Multiclass Brier | -0.0539 | SVM lower in 21/21 intervals |
| NLL | -0.0877 | SVM lower in 16/21 intervals; 5 cross zero |
| Mean confidence on incorrect predictions | +0.0693 | SVM higher in 21/21 intervals |

The paired differences are defined as SVM minus Logistic Regression. Negative
values favour SVM for ECE, Brier and NLL; positive values indicate higher
confidence on SVM's incorrect predictions. The mean differences are unweighted
averages across the 21 dataset-condition cells. Brier values should be
interpreted within datasets because the number of classes differs.

## Interpretation

The 5,000-resample bootstrap supports the earlier seed-level finding that
SVM has lower aggregate ECE and Brier scores. NLL is less uniform, particularly
under the higher-severity conditions. The consistently higher confidence on
incorrect SVM predictions remains an important caution: better aggregate
calibration scores do not eliminate high-confidence errors. These results
motivate confidence-threshold and selective-prediction analyses.

The intervals quantify variation over the fixed test examples, conditional
on the evaluated calibration split and perturbation seeds. They are not
population-level intervals over newly sampled training sets, deployment
traffic or natural language variation.

## Reproducibility

The source probability archives are included in the classical experiment
workflow artifact from
[run #38](https://github.com/MBobie/ReliabilityLab/actions/runs/52480914445)
(artifact ID 18128640121). Reproduce the table after extracting the archive's
`calibration/probabilities/` folder into `results/calibration/probabilities/`:

```bash
uv run python scripts/bootstrap_calibration_example_metrics.py \
  --input-dir results/calibration/probabilities \
  --output results/calibration/calibration_example_bootstrap.csv \
  --n-bootstrap 5000
```

The script uses Numba acceleration when it is installed and a NumPy fallback
otherwise. The analysis is conditional on the archived probability matrices,
fitted models, calibration split and selected perturbation seeds.
