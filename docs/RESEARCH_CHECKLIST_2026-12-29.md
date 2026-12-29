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

The latest full validation on the current PR head is CI run #172 (passed).
Classical experiment run #41, HarperValleyBank ASR run #23, Bitext run #37
and hybrid matrix run #44 also passed. Hybrid run #44 reproduced all four
result CSVs from earlier successful run #28 exactly; the prior HTTP 429 was
transient and is resolved. Frozen MiniLM run #17 completed successfully and
produced the results documented in `docs/MINILM_FROZEN_BASELINE_RESULTS.md`;
a later duplicate run is still queued/in progress because the workflow
serializes CPU jobs.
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
| High | Calibration | Completed on all three datasets with sigmoid calibration, a 90/10 training/calibration split and untouched test sets. A paired example-level bootstrap with 5,000 resamples found ECE and Brier intervals favour SVM in 21/21 conditions, NLL in 16/21, while incorrect-prediction confidence is higher in 21/21. See `docs/CALIBRATION_BOOTSTRAP_RESULTS.md`. |
| High | More neural training seeds | Only two of the three original seed-labelled runs are independent. The new runner adds seeds 7, 42 and 84; execute them to complete five verified independent runs. |
| High | Compute tracking | All current computational entry points under `scripts/` (baseline, robustness, TF-IDF, DistilBERT, hybrid, Bitext, calibration, HarperValleyBank and post-hoc comparison/summarization) write run manifests. Plot-only scripts and the 20 historical notebook scripts do not; they are retained as historical/exploratory artifacts and are not canonical experiment entry points. Historical runs remain unverifiable retroactively. |
| Medium | Hybrid/neural baseline | Hybrid word+character TF-IDF Linear SVM matrix completed across all three datasets, seven perturbation/control families, two severities and ten matched seeds. It outperforms word-only SVM in all 42 accuracy comparisons, but is 0.92 pp lower on average than character-only SVM. Latest run #44 reproduced earlier run #28 outputs exactly. It is a hybrid classical baseline, not a neural network. See `docs/HYBRID_BASELINE_RESULTS.md`. |
| Medium | Second transformer | The frozen `sentence-transformers/all-MiniLM-L6-v2` embedding + Linear SVM baseline completed on all three datasets in CPU workflow run #17. Clean accuracy averaged 92.91%; at 20% corruption, mean accuracy was 80.37% and retention 86.49%, below character and hybrid TF-IDF on average. It is a frozen representation baseline, not a fine-tuned transformer. See `docs/MINILM_FROZEN_BASELINE_RESULTS.md`. |
| Medium | Stronger uncertainty analysis | Example-level bootstrap covers representation, classifier and calibration effects. Calibration intervals use 5,000 paired resamples, with a reproducible runner at `scripts/bootstrap_calibration_example_metrics.py`. Hybrid-versus-component example-level sign-flip tests used 5,000 permutations and Holm correction. See `docs/CALIBRATION_BOOTSTRAP_RESULTS.md` and `docs/HYBRID_BASELINE_RESULTS.md`. |
| Medium | Natural noisy-query corpus | NLU Evaluation Data is a strong open human-elicited typed-query candidate with 24,966 quality-screened utterances, 68 scenario-intent labels and paired original/normalized text. It is prompted MTurk data, not spontaneous production traffic. A contributor-held-out evaluation is a promising next experiment; low-support labels and repeated prompt templates require explicit handling. A spontaneous production-query corpus remains outstanding. See `docs/NATURAL_QUERY_DATASET_AUDIT.md`. |
| Medium | Additional perturbations | Keyboard-neighbour, repeated-character, punctuation-burst and case-control generators were evaluated in the completed hybrid matrix. They remain synthetic and do not establish semantic preservation. Naturally collected noisy queries remain outstanding. |
| Medium | Experiment metadata | All current canonical computational runners and post-hoc analyses under `scripts/` emit manifests. Historical notebooks are not retrofitted; historical runs cannot be retroactively assigned missing hardware/timing data. |
| Medium | Severity reporting | Descriptive AUC code, output and tests are added; latest CI run #173 passed both statistical-output regeneration checks. |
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

1. Train DistilBERT seeds 7, 42 and 84, then run the five-independent-seed
   validation script. This requires suitable GPU compute.
2. Review the completed 5,000-resample calibration intervals and incorporate
   their conditional-uncertainty interpretation into the manuscript.
3. Evaluate NLU Evaluation Data as a separate human-elicited external
   benchmark using contributor-held-out folds and paired original versus
   normalized text. Report low-support labels and prompt overlap; do not call
   it spontaneous production traffic.
4. Complete a human review of representative synthetic perturbations to
   estimate semantic/intent-label preservation, especially for word deletion
   and higher severities.
5. Continue searching for spontaneously occurring typed user-query data
   with compatible intent labels; the NLU Evaluation Data corpus is elicited,
   not production traffic.
6. Refresh manuscript tables and figures from verified outputs, then freeze
   the citation version and archived release.

## 7. Interpretation guardrails

Do not claim that classical models or character TF-IDF are universally more
reliable. The current evidence is conditional on the evaluated intent datasets,
model configurations, lexical perturbations, severity range and finite
perturbation/training seeds. Accuracy AUC and retention AUC are complementary,
not interchangeable. The study remains an empirical reliability benchmark,
not a single universal reliability score.

## 8. Verification snapshot: 29 December 2026

This snapshot records the executable code state at commit
`d74f21f7657c47658189a3768e18d492ccf1143f`. The following outcomes were
observed:

| Workflow | Run | Outcome | Notes |
|---|---:|---|---|
| CI | #176 | Passed | Includes the new calibration-bootstrap tests and the existing statistical-output regeneration checks. |
| HarperValleyBank ASR | #27 | Passed | Latest run on this code state. |
| Classical experiments | #42 | Passed on previous docs-only head; #45 running on this code state | Same experiment code; the 5,000-resample calibration analysis uses the saved probability archives. |
| Bitext tagged variation | #38 | Passed on previous docs-only head; #41 running on this code state | Same evaluation code. |
| Hybrid baseline matrix | #45 | Passed on previous docs-only head; #48 running on this code state | Earlier successful run #44 reproduced run #28's four result CSVs exactly. |
| Frozen MiniLM baseline | #18 | Passed | Summary, paired comparison and permutation CSVs exactly match run #17; only two raw macro-F1 values differ by at most 0.000029. Runs #20 and #21 are serialized CPU reruns. |

The calibration example-level bootstrap now uses 5,000 paired resamples. It
supports the ECE/Brier direction in all 21 conditions and the
incorrect-prediction confidence caution in all 21; NLL favours SVM in 16/21
intervals. The intervals remain conditional on the fixed calibration split
and selected perturbation seeds.

The NLU Evaluation Data corpus is a viable separate human-elicited external
benchmark candidate, not a spontaneous production corpus. The highest-value
remaining work is GPU DistilBERT replication, a contributor-held-out
raw-versus-normalized external evaluation, and human semantic/label-
preservation review of synthetic perturbations. A genuinely spontaneous
typed-query corpus and the final citation/release freeze remain outstanding.


## 9. Follow-up verification and NLU benchmark implementation

Follow-up audit: 29 December 2026, after the initial snapshot above.

- Frozen MiniLM workflow run #25 subsequently completed successfully on the
  review branch. The earlier statement that it was still running is superseded.
- Current review branch remains isolated from `main`; the last verified
  comparison before this follow-up showed 156 commits ahead and 0 behind.
- Added `scripts/evaluate_nlu_evaluation_data.py`, a separate five-fold
  contributor-held-out benchmark using `userid` groups and paired
  `answer` / `answer_normalised` conditions.
- Added `tests/test_nlu_evaluation_data.py`,
  `.github/workflows/nlu-evaluation-data.yml` and
  `docs/NLU_EVALUATION_DATA_PROTOCOL.md`.
- The benchmark uses the source's semicolon delimiter, excludes
  `IRR_` rows and missing required text/label/group fields, uses
  `scenario::intent` labels, filters exact raw/normalized train-test
  text overlap on a common paired test set, and reports repeated prompt
  overlap and label coverage.
- The NLU benchmark workflow has been created and is queued. Its results
  are **not yet available**; do not report this external evaluation as
  completed until the workflow passes and its output artifacts are inspected.
- DistilBERT independent seeds 7, 42 and 84 still require a suitable GPU.
  Human semantic/intent-preservation review and a compatible spontaneous
  typed-query corpus remain unresolved. Local Git pack cleanup remains
  unverified because the local clone is not accessible through GitHub.
- Do not freeze the release or merge PR #1 until these scientific limitations
  are addressed or explicitly accepted in a paper-ready scope decision.


## 10. NLU external benchmark: verified workflow and artifact review

Follow-up: 29 December 2026, review-branch head `db3bed699546238619eddc841ca8acd3de1bdb92`.

- NLU Evaluation Data workflow run #2 (`52508034390`) passed, including locked dependency installation, all targeted tests, full evaluation and artifact upload. Main CI run #180 (`52508034328`) also passed. Classical, Hybrid, Bitext and HarperValleyBank workflows at this head passed. Frozen MiniLM rerun #28 was still queued at the time of this audit; successful run #25 remains the verified MiniLM run.
- Downloaded and inspected artifact `reliabilitylab-nlu-evaluation-data` (artifact ID `18138189363`). It contains fold results, aggregate summary, class support, provenance and eight raw/normalized model manifests.
- The quality-screened NLU dataset used by this run contains **20,547 utterances, 695 contributors, 18 scenarios, 60 composite labels and 204 distinct prompts**. Raw and normalized answers differ in 17,249 rows. The five contributor-held-out folds have 556 training and 138–139 test contributors each. Exact raw/normalized overlap filtering removed 118 test rows across folds; 20,429 rows remain in the paired evaluation. No test rows were excluded for labels absent from training.
- Mean fold results (accuracy / macro-F1): raw Logistic Regression 78.70% / 71.84%; normalized Logistic Regression 78.77% / 72.45%; raw word SVM 82.34% / 78.88%; normalized word SVM 82.26% / 79.20%; raw character SVM 82.93% / 79.93%; normalized character SVM 83.29% / 81.03%; raw hybrid SVM 83.72% / 80.73%; normalized hybrid SVM 83.88% / 81.12%. These are descriptive five-fold means and standard deviations, not a paired significance analysis.
- **Important limitation:** prompt overlap between contributor-held-out train/test folds averages 99.956%. The models consume the answer text, not the prompt, so this is not direct prompt-text leakage into model features. It does mean the experiment measures new contributors responding to largely familiar elicitation prompts, not generalization to unseen prompts. This limitation must be explicit in any paper claim.
- Class support is uneven: one label has six contributors and four labels have 20 or fewer contributors. Although all labels appeared in training for each fold, the low-support labels make per-class claims unstable. Report macro-F1 and the class-support table with this caveat.
- Results and interpretation are recorded in `docs/NLU_EVALUATION_DATA_RESULTS.md`. This corpus remains human-elicited typed data, not spontaneous production traffic, and its results remain separate from the three core benchmarks.
- The artifact is retained by GitHub Actions until 28 January 2027; it is not committed as raw result data. Re-run the workflow if long-term reproducibility requires a fresh artifact or commit selected derived tables after review.

### Remaining items that cannot be responsibly marked complete

1. **DistilBERT five-independent-seed GPU replication:** still needs GPU execution for seeds 7, 42 and 84, or a strict same-runner five-seed rerun including 123 and 2026. No GPU training was performed by this workflow.
2. **Human semantic/intent-preservation audit:** still needs human annotation of sampled perturbations, especially word deletion and high severity. Synthetic transformations cannot validate their own semantic preservation.
3. **Spontaneous typed-query corpus:** not replaced by NLU Evaluation Data. A production-collected corpus with compatible labels and lawful access remains unresolved.
4. **HarperValleyBank repeated speaker-held-out analysis:** useful strengthening work; current single held-out split remains limited and inconclusive.
5. **Local Git pack cleanup:** cannot be verified remotely; the local clone must be checked and cleaned by its owner after backup/push confirmation.
6. **Paper-ready freeze and release:** remain blocked on the above scientific scope decisions and verified final manuscript tables. PR #1 remains open and unmerged; `main` remains untouched.


## 11. Natural-query corpus search update

A targeted source audit is now recorded in `docs/SPONTANEOUS_QUERY_CORPUS_AUDIT.md`.
The search found the Braun et al. **Chatbot Corpus**: 206 real-user questions
from a Telegram public-transport chatbot, with two task-intent labels and
entity annotations (CC BY-SA 3.0). This is a genuine naturally occurring
query candidate, but it is too small and narrow to serve as the primary
external reliability benchmark. MSDialog (2,199 dialogs / 10,020 labelled
utterances) and MANtIS (1,356 labelled dialogues / 6,701 utterances) are
larger naturally occurring forum/dialogue candidates, but their labels are
dialogue acts, not the task-intent taxonomy used by the core datasets; MSDialog
also requires access approval for internal research only. The corpus search is
therefore materially advanced, but no large, directly comparable spontaneous
typed task-intent corpus has been established. Candidate-specific licenses,
user-only filtering, and leakage-safe splits still require implementation and
review before any candidate can be added to the benchmark suite.


## 12. Frozen MiniLM artifact inspection

The successful MiniLM run #25 artifact (ID `18138094837`) was downloaded and
inspected. It contains the clean and corrupted summaries, 36 condition rows,
paired seed-level comparisons, example-level permutation results, paired run
records and 12 manifests. All nine dataset-by-perturbation conditions contain
ten matched seeds. Aggregate results reproduce the previously reported means:
MiniLM 80.37% corrupted accuracy / 86.49% retention; character SVM 83.71% /
93.09%; hybrid SVM 83.61% / 92.46%. The results document now records this
second successful run. The later duplicate rerun #28 was cancelled by a newer
commit; run #25 remains the inspected successful run and is sufficient for the
current reproducibility check.


## 13. Branch and PR safety check

Final repository check for this continuation:

- Review branch head: `aa67c8f76c1b2f0dd8d797d363366a66b0a4a365`.
- Compared with main: **167 commits ahead, 0 behind**. Merge base and main remain `54ee6c11c6078b036a3f26cd4bc30b1e39800064`.
- PR #1 remains **open and unmerged**: https://github.com/MBobie/ReliabilityLab/pull/1.
- No commits were made to main. The commits after the last successful code-validation head `db3bed699546238619eddc841ca8acd3de1bdb92` update documentation only; no scripts, model code, tests, dependencies or workflow definitions changed after that validated code head.
- CI #180 and NLU Evaluation Data run #2 passed on `db3bed...`; Classical, Hybrid, Bitext and HarperValleyBank runs at that same code head passed. MiniLM run #25 passed and its uploaded outputs were inspected. A later duplicate MiniLM run was cancelled by superseding commits, not failed.
- The later documentation-only workflow attempts were cancelled by newer commits and do not invalidate the successful runs above.

**Release decision:** do not merge or tag a paper-ready release yet. The remaining GPU replication, human annotation and final scientific scope decisions are substantive, not administrative.


## 14. Follow-up work in progress

- Created `docs/HUMAN_PERTURBATION_AUDIT_PROTOCOL.md`: blinded two-annotator protocol, 300-pair stratified sample, judgement categories, agreement analysis and completion gate. **Human annotation has not been performed**; this item remains open until annotators complete the sample and adjudication.
- Reviewed the HarperValleyBank evaluator and its current design. It selects one stratified speaker-held-out fold from five candidate folds, rather than aggregating repeated held-out folds. Existing result remains a small single-fold null comparison (293 conversations, 12 speakers). A repeated-fold analysis is still outstanding; no new result is claimed.
- DistilBERT remains the only task requiring GPU execution. Kaggle sign-in setup has been opened for the user. After the user signs in and saves the browser session, use Kaggle GPU runtime to run seeds 7, 42 and 84 and summarize against the two existing independent runs. No GPU job has yet been submitted.
