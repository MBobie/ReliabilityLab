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
| Example-level uncertainty | Main contains the representation bootstrap. The review branch adds the LR-versus-SVM paired 5,000-resample example bootstrap at 20% and 40% severity. |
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
- `tests/test_perturbation_reproducibility.py`, `tests/test_severity_auc.py`,
  `tests/test_calibration_metrics.py`, `tests/test_classifier_bootstrap_export.py`,
  `tests/test_calibration_runner.py`, `tests/test_metadata.py`,
  `tests/test_distilbert_training_runner.py` and
  `tests/test_distilbert_seed_provenance.py`.
- `.github/workflows/ci.yml`: locked Python 3.12 installation, pytest and
  reproducible-output checks for the two statistical analysis tables.
- `.github/workflows/classical-experiments.yml`: runs the LR-versus-SVM
  example bootstrap and calibration study, then uploads the generated outputs.
- `scripts/bootstrap_classifier_effect.py` and
  `docs/CLASSIFIER_BOOTSTRAP_PROTOCOL.md`: paired LR-versus-SVM example-level
  bootstrap and raw prediction export.
- `src/reliabilitylab/metrics/calibration.py`,
  `scripts/evaluate_calibration.py` and `docs/CALIBRATION_PROTOCOL.md`:
  top-label ECE, multiclass Brier, NLL and leakage-safe calibration evaluation.
- `src/reliabilitylab/metadata.py` and
  `docs/EXPERIMENT_RUN_MANIFEST.md`: shared run-manifest utilities; the
  baseline runner now writes a manifest.
- `src/reliabilitylab/models/word_char_tfidf_svm.py` and registry updates:
  hybrid word+character TF-IDF Linear SVM.
- `scripts/run_hybrid_baseline_matrix.py` and
  `.github/workflows/hybrid-baseline.yml`: paired word, character and hybrid
  evaluation across all three datasets and the extended perturbation families.
- `src/reliabilitylab/perturbations/text.py`: keyboard-neighbour,
  repeated-character, punctuation-burst and case-control perturbations, with
  deterministic severity-aware tests.
- Example-level sign-flip permutation tests comparing hybrid and component
  models, with Holm correction.
- `scripts/evaluate_bitext_tagged_variation.py`,
  `docs/BITEXT_TAGGED_VARIATION_PROTOCOL.md` and
  `.github/workflows/bitext-tagged-variation.yml`: separate external
  evaluation on tagged Bitext synthetic linguistic variation, including
  duplicate and exact train/evaluation overlap filtering.
- Expanded manifests in the legacy robustness, TF-IDF baseline, DistilBERT
  seed and post-hoc comparison scripts.

The earlier GitHub Actions run #119 passed pytest and both statistical-output
regeneration checks. The latest expanded CI run #169 passed. The latest
classical experiment run #38, HarperValleyBank ASR run #20, Bitext evaluation
run #34 and frozen MiniLM matrix run #17 completed successfully. Hybrid
matrix run #41 stopped at the HWU64 dataset download after Hugging Face
returned HTTP 429 (API rate limit); the failure was external to the model
code, and a failed-job rerun has been requested. Earlier hybrid run #28
completed successfully and remains the source for the reported hybrid
results.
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

The original folders for seeds 42, 123 and 2026 are not three independent
training runs: seed 42 reused the baseline checkpoint. Only seeds 123 and
2026 are verified independent fine-tuning runs. Their corrected two-run
descriptive summary is documented in `docs/DISTILBERT_SEED_AUDIT.md`.
The new runner adds seeds 7, 42 and 84; run those before reporting a
five-independent-seed summary.
## 4. Scientific work still outstanding

| Priority | Item | What is missing |
|---|---|---|
| High | LR-versus-SVM example-level paired bootstrap | Completed on all three datasets, both severities and ten matched perturbation seeds. Results are in `results/bootstrap/classifier_example_bootstrap_summary.csv` and `docs/CLASSIFIER_BOOTSTRAP_RESULTS.md`. |
| High | Calibration | Completed on all three datasets with sigmoid calibration, a 90/10 training/calibration split and untouched test sets. Results are in `results/calibration/calibration_paper_summary.csv` and `docs/CALIBRATION_RESULTS.md`; full probabilities are in the workflow artifact. |
| High | More neural training seeds | Only two of the three original seed-labelled runs are independent. The new runner adds seeds 7, 42 and 84; execute them to complete five verified independent runs. |
| High | Compute tracking | Shared manifests are integrated into baseline, generic and legacy robustness, legacy TF-IDF baseline, legacy DistilBERT, hybrid and Bitext runners, plus post-hoc comparison scripts. Historical runs remain unverifiable retroactively. |
| Medium | Hybrid/neural baseline | Hybrid word+character TF-IDF Linear SVM matrix completed across all three datasets, seven perturbation/control families, two severities and ten matched seeds. It outperforms word-only SVM in all 42 accuracy comparisons, but is 0.92 pp lower on average than character-only SVM. It is a hybrid classical baseline, not a neural network. See `docs/HYBRID_BASELINE_RESULTS.md`. |
| Medium | Second transformer | The frozen `sentence-transformers/all-MiniLM-L6-v2` embedding + Linear SVM baseline completed on all three datasets in CPU workflow run #17. Clean accuracy averaged 92.91%; at 20% corruption, mean accuracy was 80.37% and retention 86.49%, below character and hybrid TF-IDF on average. It is a frozen representation baseline, not a fine-tuned transformer. See `docs/MINILM_FROZEN_BASELINE_RESULTS.md`. |
| Medium | Stronger uncertainty analysis | Example-level bootstrap covers representation, classifier and calibration effects. Calibration intervals currently use 500 paired resamples and should be regenerated with at least 5,000 before publication. Hybrid-versus-component example-level sign-flip tests used 5,000 permutations and Holm correction. See `docs/CALIBRATION_BOOTSTRAP_RESULTS.md` and `docs/HYBRID_BASELINE_RESULTS.md`. |
| Medium | Natural noisy-query corpus | Candidate source audit completed in `docs/NATURAL_QUERY_DATASET_AUDIT.md`. HarperValleyBank and user-generated forum/query sources have important modality, taxonomy, size or access constraints; a fully compatible naturally collected noisy typed-query benchmark remains outstanding. |
| Medium | Additional perturbations | Keyboard-neighbour, repeated-character, punctuation-burst and case-control generators were evaluated in the completed hybrid matrix. They remain synthetic and do not establish semantic preservation. Naturally collected noisy queries remain outstanding. |
| Medium | Experiment metadata | Run manifests are integrated into baseline, robustness, legacy TF-IDF and DistilBERT runners, hybrid and Bitext experiments, and post-hoc comparison scripts. Historical runs cannot be retroactively assigned missing hardware/timing data. |
| Medium | Severity reporting | Descriptive AUC code, output and tests are added; CI run #119 passed both statistical-output regeneration checks. |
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

1. Train new DistilBERT seeds 7, 42 and 84, then run the five-seed validation
   script. This requires suitable local GPU or equivalent compute.
2. Extend run manifests to the remaining legacy experiment scripts.
3. Review the hybrid three-dataset results and example-level permutation
   comparisons when the workflow completes.
4. Review the Bitext tagged synthetic-variation results; keep them separate
   from naturally collected noisy-query claims. Completed run #21 yielded
   235,261 filtered evaluation utterances across 27 intents; see
   `docs/BITEXT_TAGGED_VARIATION_RESULTS.md`.
5. Review HarperValleyBank results as a preliminary transcript-only check.
   All model/source conditions tied at 99.66% accuracy on the 293-conversation
   held-out fold, so the null difference is inconclusive; see
   `docs/HARPER_VALLEY_ASR_RESULTS.md`.
5. Include the completed frozen MiniLM results with the limitations in
   `docs/MINILM_FROZEN_BASELINE_RESULTS.md`; do not generalize beyond the
   frozen encoder and tested 20% lexical corruptions.
6. Find a genuinely naturally collected, intent-labelled noisy-query corpus.
   Do not mislabel Bitext as natural: Bitext describes its data as synthetic.
7. Evaluate a second transformer under a matched protocol if compute permits.
7. Inspect semantic/label preservation for the new perturbations and consider
   calibration-metric example-level intervals if required by the target venue.
8. Refresh manuscript tables and figures from verified results, then freeze
   the citation version and archived release.
## 7. Interpretation guardrails

Do not claim that classical models or character TF-IDF are universally more
reliable. The current evidence is conditional on the evaluated intent datasets,
model configurations, lexical perturbations, severity range and finite
perturbation/training seeds. Accuracy AUC and retention AUC are complementary,
not interchangeable. The study remains an empirical reliability benchmark,
not a single universal reliability score.

## 8. Verification update: 29 December 2026

The following latest workflow outcomes supersede older pending/cancelled
status statements above:

| Workflow | Run | Outcome | Notes |
|---|---:|---|---|
| CI | #169 | Passed | Full tests and reproducible statistical-output checks. |
| Frozen MiniLM baseline | #17 | Passed | Complete artifact 18129094697; see MiniLM results document. |
| Classical experiments | #38 | Passed | Artifact 18128640121 includes classifier bootstrap, calibration metrics and probability archives. |
| HarperValleyBank ASR | #20 | Passed | Completed transcript-only evaluation. |
| Bitext tagged variation | #34 | Passed | Completed synthetic tagged-variation evaluation. |
| Hybrid baseline matrix | #41 | Failed at data loading | Hugging Face returned HTTP 429 while resolving HWU64. This is a transient API rate-limit failure, not a model/test assertion failure. A failed-job rerun was requested. Earlier successful run #28 remains valid. |

The calibration example-level bootstrap has been completed as an exploratory
500-resample paired analysis. It supports the ECE/Brier direction in all 21
conditions and the incorrect-prediction confidence caution in all 21. Repeat
with at least 5,000 resamples before final paper reporting.

The MiniLM result is complete but is not fine-tuned. Its clean accuracy lead
does not carry through to normalized corruption retention. The current
highest-value outstanding work is therefore: (1) rerun calibration bootstrap
at 5,000+ resamples; (2) execute the three additional independent DistilBERT
seeds with GPU access; (3) obtain a compatible naturally collected noisy
intent-query dataset; and (4) complete the hybrid matrix rerun after the
Hugging Face rate limit clears.
