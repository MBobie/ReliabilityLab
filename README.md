# ReliabilityLab

> **Evaluate intent-classification systems beyond clean-test accuracy.**

ReliabilityLab is an open-source research framework for studying predictive
performance, training-data sensitivity, stochastic input robustness,
corruption severity, uncertainty and computational cost in machine-learning
and NLP systems.

The current empirical study compares classical text representations and
classifiers across **BANKING77, CLINC150 and HWU64**. It asks whether changes
that improve clean accuracy also improve robustness when user utterances are
corrupted.

## Current research scope

### Datasets

| Dataset | Training examples | Validation examples | Test examples | Classes |
|---|---:|---:|---:|---:|
| BANKING77 | 10,003 | — | 3,080 | 77 |
| CLINC150 | 15,000 | 3,000 | 4,500 | 150 |
| HWU64 | 8,954 | — | 1,076 | 64 |

The loaders expose a common \`IntentDataset\` interface. Dataset-specific
loading and label normalization are separated from model, experiment and
reporting code.

### Classical models

1. Word TF-IDF + Logistic Regression
2. Word TF-IDF + Linear SVM
3. Character TF-IDF + Linear SVM

The Logistic Regression versus Linear SVM comparison holds the word TF-IDF
representation fixed. The word versus character TF-IDF comparison holds the
Linear SVM classifier fixed.

### Transformer comparison

The repository records three seed-labelled BANKING77 evaluation folders
(42, 123 and 2026). A provenance audit found that seed 42 reused the earlier
baseline checkpoint; only seeds 123 and 2026 are verified independent
fine-tuning runs. The current independent-run count is therefore **two**, not
three. The new training runner adds independent seeds 7, 42 and 84, after
which the audited summary script validates all five runs.

### Corruption protocol

The core cross-dataset experiments evaluate:

- adjacent-character typo swaps;
- character deletion;
- word deletion.

Requested severities are 5%, 10%, 20%, 30% and 40%. Ten matched perturbation
seeds are used:

\`1, 7, 21, 42, 84, 123, 256, 512, 1024, 2026\`.

Realized corruption severity is recorded. The same perturbation seeds are
matched across models within each dataset.

## Main findings

### Classifier effect: Logistic Regression versus Linear SVM

At clean test time, Linear SVM improves accuracy over Logistic Regression:

| Dataset | Logistic Regression | Linear SVM | SVM gain |
|---|---:|---:|---:|
| BANKING77 | 85.88% | 89.06% | +3.18 pp |
| CLINC150 | 88.93% | 91.13% | +2.20 pp |
| HWU64 | 83.09% | 85.97% | +2.88 pp |
| **Mean gain** | — | — | **+2.75 pp** |

Across the three datasets, mean accuracy retention under the 20% lexical
corruptions changes by only about **+0.08 percentage points** when Logistic
Regression is replaced by Linear SVM.

A paired analysis across ten perturbation seeds found a positive absolute
accuracy difference in all nine dataset-by-perturbation comparisons. After
Holm correction, only the CLINC150 word-deletion comparison showed a
statistically detectable retention difference. These tests quantify
variation across corruption realizations on fixed test sets, not uncertainty
over newly sampled test examples.

### Representation effect: word versus character TF-IDF

With Linear SVM held fixed, character TF-IDF improves clean accuracy by a
mean of approximately **1.20 percentage points** across the three datasets.

At 20% corruption, character TF-IDF has a mean retention advantage of
approximately **4.96 points** across typo and character-deletion conditions.
The advantage increases with severity. Under word deletion, the mean
retention difference is approximately **−0.19 points**, indicating no
consistent proportional-robustness advantage.

A paired example-level bootstrap with 5,000 resamples has been completed for
the representation comparison and for the LR-versus-SVM classifier comparison.
The classifier bootstrap covers all three datasets, both severities and all
ten matched perturbation seeds. See
`docs/CLASSIFIER_BOOTSTRAP_RESULTS.md` for the executed results.

### Severity-curve summary

A descriptive trapezoidal AUC has been calculated over realized severity,
including the clean point at zero. The mean character-minus-word retention
AUC differences across datasets are:

| Perturbation | Retention-AUC difference |
|---|---:|
| Typo | +4.78 pp |
| Character deletion | +6.00 pp |
| Word deletion | −0.13 pp |

These AUC values are descriptive summaries, not hypothesis tests or a
standalone universal reliability score. Full severity curves should always
be reported alongside them.

### DistilBERT multi-seed validation

Across the **two verified independent** BANKING77 fine-tuning runs
(seeds 123 and 2026), the corrected descriptive summary is:

| Condition | Mean accuracy | Training-seed SD | Mean retention |
|---|---:|---:|---:|
| Clean | 84.87% | 0.83 pp | 100.00% |
| Typo | 69.31% | 0.94 pp | 81.66% |
| Character deletion | 74.51% | 0.47 pp | 87.79% |
| Word deletion | 69.51% | 0.62 pp | 81.90% |

With only two independent training runs, these SD estimates are preliminary.
The seed-42 result in the original folder reused the baseline checkpoint and
is excluded from training-seed variability claims. The audited training
runner and five-seed summarizer are documented in
`docs/DISTILBERT_SEED_AUDIT.md`. The GPU execution steps, including the
strict same-runner five-seed option, are in
`docs/DISTILBERT_GPU_RUN_GUIDE.md`.

## Reliability dimensions

ReliabilityLab separates:

- **Clean performance:** accuracy and macro-F1 on uncorrupted test inputs.
- **Data sensitivity:** performance and variability as training data is reduced.
- **Perturbation robustness:** absolute performance under corrupted inputs.
- **Retention:** corrupted accuracy relative to the model's own clean accuracy.
- **Severity response:** performance as corruption increases.
- **Perturbation variability:** variation across matched stochastic corruption seeds.
- **Training-run sensitivity:** variation across independently trained models.
- **Uncertainty:** paired intervals and example-level bootstrap analyses.
- **Calibration:** the leakage-safe calibration evaluation has been executed
  on all three datasets. The SVM has lower top-label ECE and multiclass Brier
  scores in all evaluated conditions; see `docs/CALIBRATION_RESULTS.md`.
- **Computational cost:** run manifests capture package versions, Git SHA,
  hardware, timing, model parameter count and process memory for baseline and
  new DistilBERT runs; legacy experiments still need consistent manifests.

## Repository structure

\`\`\`text
ReliabilityLab/
├── src/reliabilitylab/
│   ├── data/             # normalized dataset loaders and registry
│   ├── models/           # Logistic Regression, Linear SVM, DistilBERT
│   ├── experiments/      # reusable experiment logic
│   ├── metrics/          # classification, reliability, robustness, bootstrap
│   ├── perturbations/    # stochastic and severity-controlled text corruption
│   └── reporting/        # tables and figures
├── notebooks/            # historical and reproducible experiment scripts
├── scripts/              # baseline, comparison, bootstrap and plotting runners
├── results/
│   ├── comparison/
│   ├── robustness/
│   ├── data_stability/
│   ├── bootstrap/
│   └── figures/
├── docs/                 # paper plan, results and audit notes
├── tests/
├── pyproject.toml
├── uv.lock
├── CITATION.cff
└── LICENSE
\`\`\`

Model checkpoints and large regenerable weight files are excluded from Git
through \`.gitignore\`. Result tables and figures needed to inspect the
experiments are retained.

## Installation

ReliabilityLab targets Python 3.12 and uses \`uv\`.

\`\`\`bash
git clone https://github.com/MBobie/ReliabilityLab.git
cd ReliabilityLab
uv sync
uv run python --version
\`\`\`

## Reproducing key analyses

Run commands from the repository root.

\`\`\`bash
# Dataset and clean baseline experiments
uv run python scripts/run_baseline.py

# Cross-dataset classical classifier comparison
uv run python scripts/compare_classical_models.py

# Cross-dataset summaries and figures
uv run python scripts/compare_datasets.py
uv run python scripts/plot_classical_model_comparison.py
uv run python scripts/plot_cross_dataset_reliability.py

# Word-versus-character representation and severity analyses
uv run python scripts/compare_representations.py
uv run python scripts/compare_representation_severity.py
uv run python scripts/plot_representation_severity.py
uv run python scripts/bootstrap_representation_effect.py

# Train three additional independent DistilBERT seeds (GPU recommended)
uv run python scripts/train_distilbert_independent_seeds.py --seeds 7 42 84

# Validate and summarize five independent DistilBERT seeds
uv run python scripts/summarize_distilbert_independent_runs.py

# LR-versus-SVM example-level paired bootstrap
uv run python scripts/bootstrap_classifier_effect.py

# Leakage-safe calibration and confidence-under-corruption evaluation
uv run python scripts/evaluate_calibration.py

# Review-branch statistical additions
uv run python scripts/analyze_classifier_paired_statistics.py
uv run python scripts/summarize_representation_severity_auc.py

# Tests
uv run pytest
\`\`\`

The `analysis/classifier-inference-audit` branch includes the inference and
severity-AUC audits, CI workflow, a separate workflow to execute the LR-versus-SVM
bootstrap and calibration experiments, additional tests, run-manifest
utilities, and DistilBERT seed-provenance correction. The experiment workflow
uploads its generated summaries and probability/prediction archives as
artifacts.

## Research limitations and next steps

The current results are limited to three intent-classification datasets,
three lexical corruption families and the evaluated model configurations.
The following work remains before a stronger full empirical paper:

- execute the new LR-versus-SVM paired example-level bootstrap and inspect its intervals;
- execute the calibration evaluation and review ECE, Brier, NLL and confidence-under-corruption outputs;
- train three additional independent DistilBERT seeds and validate the five-seed summary;
- add a reproducible neural/hybrid baseline and consider a second transformer;
- extend run manifests to all legacy experiment scripts and standardize peak-memory reporting;
- add natural/noisy query evaluation and additional perturbation families;
- update the archived software release and citation version after the study is frozen.

The central interpretation is conditional:

> Clean accuracy, absolute corrupted accuracy and normalized retention are
> different quantities. The effect of a classifier or representation depends
> on the corruption mechanism and severity.

Do not infer universal superiority of classical models, character features
or any one architecture from these experiments. ReliabilityLab is a research
benchmark, not a clinical or safety certification system.

## Citation and license

The repository includes \`CITATION.cff\` and is released under the MIT License.
The citation metadata currently identifies version 0.1.0 (17 August 2026);
update it when a paper-ready version is archived.

## Author

**Manuel Bobie Amankwatia**
