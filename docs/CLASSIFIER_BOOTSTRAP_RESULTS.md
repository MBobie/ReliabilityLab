# LR-versus-SVM example-level bootstrap results

## Experiment

The executed run compared word TF-IDF + Logistic Regression with word TF-IDF +
Linear SVM on BANKING77, CLINC150 and HWU64. The models were fitted on the
same training split for each dataset. Both were evaluated on identical clean
test examples and identical corrupted inputs.

- Perturbations: typo, character deletion and word deletion.
- Requested severities: 20% and 40%.
- Matched perturbation seeds: 1, 7, 21, 42, 84, 123, 256, 512, 1024 and 2026.
- Bootstrap resamples: 5,000 per dataset × perturbation × severity.
- Resampling unit: original test example.
- For each example, perturbed correctness was averaged over the ten matched
  corruption realizations before bootstrap resampling.
- Confidence intervals: paired percentile 95% bootstrap intervals.

Test-set sizes were 3,080 (BANKING77), 4,500 (CLINC150) and 1,076 (HWU64).

## Main findings

### Absolute accuracy

Linear SVM retained a consistent absolute-accuracy advantage over Logistic
Regression:

| Requested severity | Mean SVM-minus-LR perturbed accuracy difference | 95% intervals excluding zero |
|---|---:|---:|
| 20% | +2.55 percentage points | 9 of 9 comparisons |
| 40% | +1.82 percentage points | 8 of 9 comparisons |

At 40% severity, the only interval that included zero was HWU64 under typo
corruption: approximately -0.04 to +1.68 percentage points. All other
dataset/perturbation intervals were positive.

### Normalized retention

The retention differences were much smaller:

| Requested severity | Mean SVM-minus-LR retention difference | 95% intervals excluding zero |
|---|---:|---:|
| 20% | +0.08 percentage points | 1 of 9 comparisons |
| 40% | -0.33 percentage points | 1 of 9 comparisons |

The two intervals excluding zero were:

- CLINC150, word deletion, 20%: SVM retention advantage +0.54 pp
  (95% CI +0.08 to +0.99 pp).
- HWU64, typo, 40%: SVM retention disadvantage -1.63 pp
  (95% CI -2.84 to -0.35 pp).

The other 16 retention intervals crossed zero.

## Interpretation

The example-level analysis reinforces the earlier seed-level inference:

1. Linear SVM improves absolute predictive accuracy over Logistic Regression
   under clean and corrupted conditions.
2. The normalized degradation profile is generally similar between the two
   classifiers. The SVM's higher absolute accuracy should not be described as
   a broad improvement in corruption retention.
3. The few condition-specific retention differences are not consistent across
   datasets, perturbations and severity levels.

The bootstrap fractions reported in the CSV are proportions of bootstrap
replicates with a positive effect; they are not p-values. These 18 bootstrap
comparisons have not been multiplicity-adjusted. The paired intervals quantify
uncertainty over test examples conditional on the fitted model pair and the
selected ten corruption realizations; they do not include training-seed or
corruption-generator uncertainty.

## Files

- `results/bootstrap/classifier_example_bootstrap_summary.csv`: all 18
  comparisons and paired intervals.
- The compressed raw per-example predictions and per-example score export are
  included in the workflow artifact, not committed to Git because they are
  regenerable.
- The run manifest records the configuration, package versions, CPU runner
  and memory information.

The experiment completed successfully in
[GitHub Actions run #7](https://github.com/MBobie/ReliabilityLab/actions/runs/52468628284).
The artifact is retained until 28 January 2027.
