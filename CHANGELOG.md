# Changelog

All notable changes to ReliabilityLab will be documented in this file.

## [Unreleased]

### Added

- normalized dataset interface and loaders for BANKING77, CLINC150 and HWU64;
- Linear SVM alongside TF-IDF + Logistic Regression;
- character TF-IDF + Linear SVM for controlled representation comparisons;
- matched ten-seed lexical corruption studies across three datasets;
- severity sweeps at 5%, 10%, 20%, 30% and 40%;
- cross-dataset classifier and representation comparison tables and figures;
- paired example-level bootstrap analysis for word-versus-character representation effects;
- BANKING77 DistilBERT evaluation records for seeds 42, 123 and 2026; provenance
  audit shows seed 42 reused the baseline checkpoint, leaving two verified
  independent fine-tuning runs;
- Holm-corrected paired inference for Logistic Regression versus Linear SVM
  (review branch: \`analysis/classifier-inference-audit\`);
- descriptive normalized severity-curve AUC for accuracy and retention
  (review branch: \`analysis/classifier-inference-audit\`);
- reproducibility tests for perturbation generation and severity-AUC utilities
  (review branch: \`analysis/classifier-inference-audit\`).


- LR-versus-SVM example-level paired bootstrap runner with raw per-example
  prediction exports;
- top-label ECE, multiclass Brier score and NLL utilities plus a leakage-safe
  calibration evaluation runner;
- shared experiment run manifests for software, Git, hardware, timing, memory
  and parameter-count metadata, integrated into baseline, robustness,
  DistilBERT, hybrid, Bitext and post-hoc comparison runners;
- independent DistilBERT training runner for seeds 7, 42 and 84, plus a
  provenance-checked five-seed summarizer;
- GitHub Actions CI workflow for tests and reproducible statistical outputs;
- separate GitHub Actions workflow to run the classifier bootstrap and
  calibration experiments and upload their outputs as artifacts;
- DistilBERT provenance audit correcting the original independent training
  count from three to two until the additional runs complete;
- hybrid word+character TF-IDF Linear SVM registered as a third classical
  representation/model baseline;
- keyboard-neighbour, repeated-character, punctuation-burst and case-control
  perturbations with deterministic severity-aware generation and tests;
- paired three-dataset hybrid robustness matrix with matched seed-level
  comparisons and example-level sign-flip permutation tests;
- external Bitext tagged linguistic-variation evaluation protocol, including
  duplicate, ambiguous-label and train/evaluation-overlap filtering;
- additional CI workflows for the hybrid matrix and Bitext tagged-variation
  evaluation.

### Still planned

- train three additional independent DistilBERT seeds to complete the five-seed study (GPU required);
- evaluate a second transformer under a matched protocol;
- obtain a naturally collected, intent-labelled noisy-query corpus; the Bitext benchmark is synthetic;
- inspect semantic/label preservation for the additional synthetic perturbations;
- update the archived software release and citation version after the study is frozen.

## [0.1.0] - 2026-08-17

### Initial release scope

- BANKING77 dataset loader;
- TF-IDF + Logistic Regression baseline;
- accuracy and Macro F1 metrics;
- repeated stratified training-subset experiments;
- reliability summaries with mean, standard deviation, median, range,
  confidence intervals and Peak–Mean Gap;
- training-data sensitivity analysis at 20%, 40%, 60%, 80% and a deterministic
  100% reference;
- text perturbations for typo swaps, character deletion, word deletion, case
  transformation and punctuation noise;
- repeated stochastic robustness experiments;
- probabilistic perturbation severity and realized-severity tracking;
- severity-response and robustness-degradation curves;
- DistilBERT sequence-classification baseline and repeated corruption
  evaluation;
- paired TF-IDF versus DistilBERT comparison;
- confidence intervals for paired differences and initial paired t-tests;
- CSV, JSON and PNG result artifacts.

### Initial BANKING77 findings

Clean performance:

\`\`\`text
TF-IDF + Logistic Regression
Accuracy : 85.88%
Macro F1 : 85.81%

DistilBERT
Accuracy : 85.06%
Macro F1 : 84.24%
\`\`\`

At approximately 20% realized corruption:

| Perturbation | TF-IDF | DistilBERT |
|---|---:|---:|
| Typo | 76.48% | 68.51% |
| Character deletion | 78.92% | 73.92% |
| Word deletion | 75.51% | 69.64% |

These initial results are configuration-specific and should not be interpreted
as evidence that classical models universally outperform transformers.

[Unreleased]: https://github.com/MBobie/ReliabilityLab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MBobie/ReliabilityLab/releases/tag/v0.1.0
