# ReliabilityLab: Research and repository checklist

Status audit date: 29 December 2026  
Repository audited: \`MBobie/ReliabilityLab\`  
Audited branch: \`main\` at commit \`54ee6c11c6078b036a3f26cd4bc30b1e39800064\`  
Analysis additions: branch \`analysis/classifier-inference-audit\`

This checklist is for **ReliabilityLab**, the intent-classification reliability
benchmark. It is not a checklist for VisionReliabilityLab.

## 1. Completed work already present on main

| Area | Verified status |
|---|---|
| Dataset interface and registry | BANKING77, CLINC150 and HWU64 loaders are present. |
| Classical baselines | Word TF-IDF + Logistic Regression and word TF-IDF + Linear SVM are implemented across all three datasets. |
| Representation comparison | Word TF-IDF versus character TF-IDF + Linear SVM is evaluated across all three datasets. |
| Matched corruption study | Typo, character deletion and word deletion; ten matched perturbation seeds; requested severities 5%, 10%, 20%, 30% and 40%. |
| Cross-dataset summaries | Clean performance, perturbed performance, retention and paired-run CSVs are present. |
| Figures | LR-versus-SVM and word-versus-character figures, cross-dataset figures and severity figures are committed. |
| Example-level uncertainty | A paired 5,000-resample example bootstrap is present for the representation comparison at 20% and 40% severity. |
| Transformer replication | Three seed-labelled folders exist (42, 123 and 2026), but seed 42 reused the baseline checkpoint. Only seeds 123 and 2026 are verified independent fine-tuning runs. See `docs/DISTILBERT_SEED_AUDIT.md`. |
| Manuscript groundwork | \`docs/PAPER_PLAN.md\` and \`docs/PAPER_RESULTS_DRAFT.md\` contain research questions, results and limitations. |
| Citation and environment | \`CITATION.cff\`, \`pyproject.toml\`, \`.python-version\` and \`uv.lock\` are present. |

## 2. New analysis added on the review branch

The branch \`analysis/classifier-inference-audit\` adds:

- \`scripts/analyze_classifier_paired_statistics.py\`: paired t-based intervals
  and Holm correction for the nine LR-versus-SVM dataset/perturbation
  comparisons.
- \`results/comparison/tfidf_classifier_inference_summary.csv\`: the resulting
  inference table.
- \`docs/CLASSIFIER_INFERENCE_AUDIT.md\`: interpretation and limitations.
- \`scripts/summarize_representation_severity_auc.py\`: normalized trapezoidal
  AUC over realized severity, for both accuracy and accuracy retention.
- \`results/comparison/representation_severity_auc.csv\` and
  \`docs/SEVERITY_AUC_AUDIT.md\`.
- \`tests/test_perturbation_reproducibility.py\` and
  \`tests/test_severity_auc.py\`: tests for deterministic corruption,
  zero-severity identity, Holm adjustment and AUC integration.

These new tests have been added to the branch but have **not yet been run in a
local project checkout**.

## 3. Main results now supported

### Classifier effect: word TF-IDF held fixed

Linear SVM improves clean accuracy over Logistic Regression by an average of
approximately **2.75 percentage points** across the three datasets. Mean
20%-corruption accuracy also improves by approximately **2.55 points**.

The average retention difference is only about **+0.08 percentage points**.
After Holm correction, the absolute-accuracy advantage remains in all nine
dataset/perturbation comparisons. For retention, only CLINC150 under word
deletion remains different from zero after correction.

The interpretation is that Linear SVM raises absolute performance, while the
normalized degradation profile changes very little under the evaluated
conditions.

### Representation effect: Linear SVM held fixed

Character TF-IDF improves clean accuracy modestly and gives a clear retention
advantage under typo and character deletion. The advantage grows with severity
and reproduces across all three datasets. Under word deletion, retention
differences remain close to zero.

The descriptive severity-AUC audit gives mean character-minus-word retention
AUC differences of:

- typo: **+4.78 pp**;
- character deletion: **+6.00 pp**;
- word deletion: **−0.13 pp**.

The AUC is descriptive and must be presented alongside the full severity
curves.

### DistilBERT replication

Three training seeds reduce the risk that the BANKING77 result is due to one
unusual fine-tuning run. This is still only three seeds, one dataset and one
transformer configuration; the paper plan calls for at least five seeds for a
stronger full-paper comparison.

## 4. Scientific work still outstanding

| Priority | Item | What is missing |
|---|---|---|
| High | LR-versus-SVM example-level paired bootstrap | The runner now exports per-example predictions and computes paired bootstrap intervals; it still needs to be executed and its outputs reviewed. |
| High | Calibration | Metrics and a leakage-safe runner are implemented. The probability archives and result tables still need to be generated and reviewed. |
| High | More neural training seeds | Only two of the three original seed-labelled runs are independent. The new runner adds seeds 7, 42 and 84; execute them to complete five verified independent runs. |
| High | Compute tracking | Shared manifests now capture software, Git, hardware, timing, model parameter count and process peak RSS for new baseline and DistilBERT runs. Older experiment scripts still need to emit them consistently. |
| Medium | Hybrid/neural baseline | A reproducible neural or hybrid baseline is not integrated into the three-dataset matrix. |
| Medium | Second transformer | Only DistilBERT is present in the current transformer study. |
| Medium | Stronger uncertainty analysis | No permutation analysis is present. Example-level bootstrap currently covers representation, not classifier effect. |
| Medium | Additional perturbations | The core cross-dataset study uses three lexical perturbations. Keyboard-neighbour, repeated-character, semantic-preserving and naturally noisy inputs remain untested. |
| Medium | Experiment metadata | A shared run-manifest utility exists; integrate it into the remaining legacy experiment runners. |
| Medium | Severity reporting | Descriptive AUC code, output and tests are added. The automated test and regeneration workflow still needs a confirmed successful run. |
| Documentation | Manuscript correction | README and CHANGELOG are updated on the review branch. The earlier DistilBERT three-seed section in `docs/PAPER_RESULTS_DRAFT.md` is superseded by `docs/DISTILBERT_SEED_AUDIT.md` until the five-seed summary is generated. |
| Release | Versioned release | \`CITATION.cff\` still identifies version 0.1.0 dated 17 August 2026. Update it only after the paper-ready configuration is frozen and an archived release is prepared. |

## 5. Repository and Git cleanup

The current GitHub repository metadata reports a repository size of about
3,557 KB, and the current tracked tree contains no \`.pt\` or \`.safetensors\`
model checkpoints. The ignore rules also exclude these regenerable weights.

This supports that the **remote tracked repository is compact**. It does not
prove that the researcher's local \`.git/objects/pack\` has been repacked. The
local pack cannot be inspected from this remote repository connection. If the
local clone still reports the old 779.33 MiB pack, verify it on the machine
holding that clone with:

\`\`\`bash
git count-objects -vH
git fsck --full --no-reflogs --unreachable
git reflog expire --expire=now --all
git gc --prune=now
git repack -Ad
git count-objects -vH
\`\`\`

Run destructive pruning only after confirming all needed commits and work are
pushed or backed up.

## 6. Recommended next sequence

1. Review and run the tests on \`analysis/classifier-inference-audit\`; regenerate
   both inference CSVs from their source scripts.
2. Save per-example LR and SVM predictions for the matched corruption seeds,
   then run a paired example-level bootstrap for classifier effects.
3. Implement and validate calibration metrics using held-out probabilities;
   keep temperature fitting separate from final test evaluation.
4. Standardize experiment metadata and compute logging.
5. Increase DistilBERT to at least five training seeds and decide whether the
   hybrid and second-transformer experiments are feasible.
6. Refresh README, CHANGELOG, manuscript tables and figures from the verified
   result files; then freeze a versioned release.

## 7. Interpretation guardrails

Do not claim that classical models or character TF-IDF are universally more
reliable. The current evidence is conditional on the evaluated intent datasets,
model configurations, lexical perturbations, severity range and finite
perturbation/training seeds. Accuracy AUC and retention AUC are complementary,
not interchangeable. The study remains an empirical reliability benchmark,
not a single universal reliability score.
