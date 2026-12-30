# ReliabilityLab: Paired LR-versus-SVM inference audit

Date: 29 December 2026  
Repository: \`MBobie/ReliabilityLab\`  
Analysis input: \`results/comparison/tfidf_classifier_paired_runs.csv\`

## Purpose

This audit strengthens the controlled classifier comparison by adding paired
t-based confidence intervals and Holm correction across the nine
(dataset × perturbation) comparisons.

The word TF-IDF representation is held fixed. The comparison is
Logistic Regression versus Linear SVM on BANKING77, CLINC150 and HWU64.
For each dataset and perturbation, the two classifiers use the same ten
perturbation seeds (1, 7, 21, 42, 84, 123, 256, 512, 1024 and 2026).

Positive differences mean Linear SVM minus Logistic Regression.

## Statistical procedure

For each of the nine dataset-by-perturbation groups:

1. Calculate the paired SVM-minus-LR difference for accuracy and accuracy
   retention for each matched perturbation seed.
2. Calculate the mean difference, sample SD and two-sided 95% t interval
   across the ten paired perturbation-seed differences.
3. Conduct a one-sample paired-difference t-test against zero.
4. Apply Holm step-down correction separately to the nine accuracy tests and
   the nine retention tests.

The two outcome families are corrected separately. The analysis is
conditional on the fixed test sets and the ten stochastic corruption
realizations. It does not quantify test-example sampling uncertainty,
training-seed uncertainty, or generalization to a new dataset.

## Results

All differences and confidence intervals below are in percentage points.

| Dataset | Perturbation | Accuracy difference (95% CI) | Holm p, accuracy | Retention difference (95% CI) | Holm p, retention |
|---|---|---:|---:|---:|---:|
| BANKING77 | Character deletion | +3.00 [2.74, 3.26] | 5.58e-9 | +0.09 [-0.22, 0.39] | 1.000 |
| BANKING77 | Typo | +3.05 [2.72, 3.38] | 2.93e-8 | +0.24 [-0.14, 0.62] | 0.725 |
| BANKING77 | Word deletion | +2.99 [2.57, 3.41] | 2.25e-7 | +0.22 [-0.27, 0.70] | 1.000 |
| CLINC150 | Character deletion | +2.26 [2.07, 2.46] | 5.17e-9 | +0.27 [0.06, 0.49] | 0.146 |
| CLINC150 | Typo | +2.14 [1.97, 2.30] | 2.61e-9 | +0.20 [0.02, 0.38] | 0.232 |
| CLINC150 | Word deletion | +2.44 [2.27, 2.60] | 9.97e-10 | +0.54 [0.36, 0.73] | 0.000772 |
| HWU64 | Character deletion | +2.76 [2.12, 3.40] | 1.07e-5 | +0.16 [-0.60, 0.92] | 1.000 |
| HWU64 | Typo | +2.18 [1.69, 2.68] | 1.07e-5 | -0.48 [-1.06, 0.11] | 0.597 |
| HWU64 | Word deletion | +2.11 [1.49, 2.72] | 2.82e-5 | -0.54 [-1.27, 0.19] | 0.644 |

## Interpretation

Linear SVM has a positive absolute-accuracy advantage in all nine matched
comparisons. The mean clean-accuracy gain across the three datasets is
approximately 2.75 percentage points. The absolute-accuracy differences under
corruption are also positive in all nine comparisons after Holm correction.

The retention differences are much smaller. Their mean across the three
datasets and three perturbations is approximately +0.08 percentage points.
Only CLINC150 under word deletion remains different from zero after Holm
correction. The other eight retention intervals include zero or do not survive
the multiple-comparison correction.

The evidence therefore supports a careful distinction:

- changing Logistic Regression to Linear SVM improves absolute predictive
  performance under the evaluated settings;
- it does not produce a consistent, practically large change in normalized
  corruption retention.

This is not evidence that Linear SVM is universally more reliable. It is a
controlled comparison of two classifiers using the same word TF-IDF
representation, three intent-classification datasets, three lexical
perturbations and ten matched perturbation seeds.

## Reproducibility

Run from the repository root:

\`\`\`bash
uv run python scripts/analyze_classifier_paired_statistics.py
\`\`\`

The script reads the paired-run CSV and regenerates
\`results/comparison/tfidf_classifier_inference_summary.csv\`.

## Limitations and next statistical step

The perturbation-seed t intervals hold the test examples fixed. The existing
5,000-resample example-level paired bootstrap covers the word-versus-character
representation comparison, not the LR-versus-SVM classifier comparison.

A stronger next step is to save paired per-example predictions for LR and SVM
under each perturbation realization, then run a paired example-level bootstrap
for the classifier effect. Do not reconstruct example-level uncertainty from
the aggregate seed-level CSV.

Calibration (ECE, Brier score, NLL and confidence under corruption), automated
compute tracking and a prespecified severity-curve summary remain separate
outstanding analyses.
