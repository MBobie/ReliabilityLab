# Calibration and confidence-under-corruption results

## Protocol

The executed experiment evaluated word TF-IDF + Logistic Regression and word
TF-IDF + Linear SVM on BANKING77, CLINC150 and HWU64.

For each dataset, a deterministic stratified split of the training data was
used: 90% to fit the base model and 10% to fit a sigmoid calibrator. The split
seed was 2026 and was shared by the two classifiers. The test set was not used
for fitting or calibration.

The evaluation covered clean test inputs and typo, character-deletion and
word-deletion corruptions at 20% and 40% requested severity, with ten matched
perturbation seeds per condition. Top-label ECE used 15 equal-width confidence
bins. The multiclass Brier score is the mean per-example sum of squared
probability errors across classes. NLL is the mean negative log probability
assigned to the true class.

The values in the table below average the three perturbation families at each
severity. For corrupted conditions, the underlying condition summary first
averages the ten perturbation-seed runs.

## Paper-ready calibration summary

The table focuses on calibration scores; accuracy means are included in the
accompanying CSV and discussed in the findings below.

| Dataset | Model | Clean ECE | Clean Brier | Clean NLL | 20% ECE | 20% Brier | 20% NLL | 40% ECE | 40% Brier | 40% NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BANKING77 | Logistic Regression | 0.267 | 0.300 | 0.776 | 0.236 | 0.406 | 1.092 | 0.185 | 0.529 | 1.516 |
| BANKING77 | Linear SVM | 0.152 | 0.195 | 0.551 | 0.135 | 0.320 | 0.909 | 0.092 | 0.467 | 1.403 |
| CLINC150 | Logistic Regression | 0.235 | 0.244 | 0.711 | 0.207 | 0.359 | 1.089 | 0.151 | 0.491 | 1.597 |
| CLINC150 | Linear SVM | 0.162 | 0.172 | 0.563 | 0.145 | 0.301 | 0.996 | 0.096 | 0.454 | 1.577 |
| HWU64 | Logistic Regression | 0.203 | 0.298 | 0.801 | 0.170 | 0.390 | 1.098 | 0.123 | 0.503 | 1.507 |
| HWU64 | Linear SVM | 0.123 | 0.248 | 0.709 | 0.098 | 0.351 | 1.043 | 0.072 | 0.484 | 1.512 |

## Main findings

1. **Linear SVM has lower top-label ECE and multiclass Brier score in every
   dataset and evaluated condition.** Across the 21 dataset × condition
   comparisons (three clean and 18 corrupted), ECE is lower in 21/21 and
   Brier is lower in 21/21 for SVM.
2. **NLL is lower for SVM in 19/21 comparisons.** The two exceptions are HWU64
   at 40% typo corruption and 40% word deletion, where SVM NLL is higher by
   approximately 0.011 and 0.015, respectively.
3. **SVM's clean accuracy is higher in all three datasets.** At 20% severity,
   mean accuracy across the three perturbation families is also higher for
   SVM in all three datasets. At 40%, SVM's mean accuracy remains slightly
   higher in all three datasets.
4. **Confidence on incorrect predictions needs attention.** SVM's mean
   maximum-class confidence on its incorrect predictions is higher than
   Logistic Regression's in all 21 comparisons (mean difference about +0.069;
   range +0.026 to +0.110). Lower ECE and Brier therefore do not mean that SVM
   is never overconfident when wrong. This supports further work on confidence
   thresholds and selective prediction.
5. ECE decreases as corruption severity rises for both models, while Brier and
   NLL generally increase. The lower ECE at higher severity must not be
   interpreted as improved reliability: confidence itself falls as the inputs
   become more difficult.

## Interpretation limits

- This is a separate calibration protocol from the clean baseline because the
  base classifiers are fitted on 90% of the training split, with 10% reserved
  for calibration. Do not directly substitute these accuracies for the
  full-training baseline accuracies.
- The Brier score sums errors across classes; its absolute scale depends on
  the number of classes. Prefer within-dataset model comparisons over pooled
  cross-dataset Brier averages.
- The ECE definition is top-label, equal-width, 15-bin ECE. ECE is
  binning-dependent and should always be reported with this definition.
- Corrupted-condition means and SDs describe variation across the ten
  perturbation seeds. The clean condition has one evaluation run. A paired
  example-level bootstrap has now been calculated conditionally on these
  fitted models and the selected perturbation seeds; see
  `docs/CALIBRATION_BOOTSTRAP_RESULTS.md`. The exploratory run used 500
  resamples and should be repeated with at least 5,000 before publication.
- The results are conditional on one train/calibration split, sigmoid
  calibration and the selected synthetic corruptions.

## Example-level uncertainty update

A paired example bootstrap (500 resamples) was run for the SVM-minus-Logistic-
Regression differences across clean and all 18 corrupted dataset-condition
cells. The 95% intervals favoured SVM in 21/21 ECE and 21/21 Brier comparisons.
For NLL, 16/21 intervals favoured SVM and five crossed zero. The mean
confidence on incorrect predictions was higher for SVM in 21/21 intervals.
These intervals are conditional on the fixed calibration split and selected
perturbation seeds; they do not capture training-set or seed-population
uncertainty. Because 500 resamples give relatively coarse tail resolution,
repeat with at least 5,000 resamples before final manuscript reporting.

See `docs/CALIBRATION_BOOTSTRAP_RESULTS.md` for the method and interpretation.

## Files

- `results/calibration/calibration_paper_summary.csv`: compact table used
  above.
- The full 42-row condition summary, 366-row per-run metrics table and six
  compressed probability archives are included in the workflow artifact.
- `results/calibration/calibration_run_manifest.json` records the split,
  calibration method, package versions, hardware and memory information.

The experiment completed successfully in
[GitHub Actions run #7](https://github.com/MBobie/ReliabilityLab/actions/runs/52468628284).
The artifact is retained until 28 January 2027.
