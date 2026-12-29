> **DistilBERT seed-provenance correction — 29 December 2026:** Section 18
> below now reports only the two verified independent fine-tuning runs
> (seeds 123 and 2026). The original seed-42 folder reused the baseline
> checkpoint and is excluded from training-seed variability. The additional
> three independent runs and the strict same-runner five-seed option are
> documented in `docs/DISTILBERT_SEED_AUDIT.md`.

# ReliabilityLab — Paper Results Architecture

## Working title

**Beyond Clean Accuracy: Classifier, Representation, and Corruption Effects in Reliable Intent Classification**

Alternative:

**When Clean Accuracy Is Not Enough: Representation-Dependent Robustness in Intent Classification**

---

# 1. Central research problem

Machine-learning models are commonly compared using clean-test accuracy.
However, clean accuracy alone does not reveal how model performance changes
when inputs are corrupted.

ReliabilityLab evaluates models beyond clean accuracy by separating:

1. clean predictive performance,
2. corrupted predictive performance,
3. normalized accuracy retention,
4. perturbation-specific robustness,
5. severity-response behavior,
6. variability across stochastic perturbation realizations,
7. computational cost.

The central question is:

> Does a model or design choice that improves clean accuracy necessarily
> improve reliability under input corruption?

The current experiments show that the answer depends strongly on which
component of the learning system is changed.

---

# 2. Research questions

## RQ1 — Classifier effect

When the text representation is held fixed, how does changing the classifier
affect clean performance and corruption robustness?

Controlled comparison:

- Word TF-IDF + Logistic Regression
- Word TF-IDF + Linear SVM

The representation remains fixed.

Only the classifier changes.

---

## RQ2 — Representation effect

When the classifier is held fixed, how does changing the representation affect
clean performance and corruption robustness?

Controlled comparison:

- Word TF-IDF + Linear SVM
- Character TF-IDF + Linear SVM

The classifier remains fixed.

Only the representation changes.

---

## RQ3 — Perturbation interaction

Does the effect of representation depend on the type of corruption?

Perturbations:

- typo corruption,
- character deletion,
- word deletion.

This tests whether robustness is a universal model property or an interaction
between model representation and corruption structure.

---

## RQ4 — Severity interaction

Does the representation effect remain constant as corruption severity
increases?

Requested severities:

- 5%,
- 10%,
- 20%,
- 30%,
- 40%.

---

## RQ5 — Cross-dataset consistency

Are the observed classifier and representation effects reproduced across
multiple intent-classification datasets?

Datasets:

- BANKING77,
- CLINC150,
- HWU64.

---

# 3. Experimental design

## 3.1 Datasets

### BANKING77

- training samples: 10,003
- test samples: 3,080
- classes: 77

### CLINC150

- training samples: 15,000
- validation samples: 3,000
- test samples: 4,500
- closed-set classes: 150

### HWU64

- training samples: 8,954
- test samples: 1,076
- classes: 64

---

## 3.2 Models

### Model A — Word TF-IDF + Logistic Regression

Representation:

- lowercase word TF-IDF,
- unigram and bigram features,
- minimum document frequency = 2,
- sublinear term frequency.

Classifier:

- Logistic Regression.

---

### Model B — Word TF-IDF + Linear SVM

Representation:

- identical word TF-IDF representation to Model A.

Classifier:

- Linear SVM.

This creates a controlled classifier experiment.

---

### Model C — Character TF-IDF + Linear SVM

Representation:

- character-within-word TF-IDF,
- character n-grams of length 3–5,
- minimum document frequency = 2,
- sublinear term frequency.

Classifier:

- same Linear SVM classifier family as Model B.

This creates a controlled representation experiment.

---

# 4. Corruption protocol

Three lexical perturbation families are currently evaluated:

1. typo corruption,
2. character deletion,
3. word deletion.

For each requested severity, eligible corruption units are independently
perturbed with the requested probability.

Primary severity levels:

- 5%,
- 10%,
- 20%,
- 30%,
- 40%.

Each model × dataset × perturbation × severity condition is evaluated using
10 matched perturbation seeds:

- 1
- 7
- 21
- 42
- 84
- 123
- 256
- 512
- 1024
- 2026

The same perturbation seeds are used when comparing models within a dataset,
allowing paired comparisons over stochastic corruption realizations.

---

# 5. Metrics

## 5.1 Clean accuracy

Accuracy on the uncorrupted test set.

---

## 5.2 Macro F1

Macro-averaged F1 score on the test set.

---

## 5.3 Perturbed accuracy

Accuracy after applying a specified corruption.

---

## 5.4 Absolute accuracy drop

Absolute decrease from clean accuracy:

\[
D = A_{clean} - A_{perturbed}
\]

---

## 5.5 Accuracy retention

Normalized retention of clean accuracy:

\[
R =
\frac{A_{perturbed}}
     {A_{clean}}
\]

A retention of 0.90 means that the corrupted model retains 90% of its clean
accuracy.

---

# 6. Results

## 6.1 Classifier choice improves absolute performance substantially

The first controlled experiment compared Logistic Regression and Linear SVM
while holding the word TF-IDF representation fixed.

### Clean accuracy

| Dataset | Logistic Regression | Linear SVM | SVM gain |
|---|---:|---:|---:|
| BANKING77 | 85.88% | 89.06% | +3.18 pp |
| CLINC150 | 88.93% | 91.13% | +2.20 pp |
| HWU64 | 83.09% | 85.97% | +2.88 pp |

Mean clean-accuracy improvement:

**+2.75 percentage points**

Thus, classifier choice materially affects absolute predictive performance.

---

## 6.2 Classifier choice has little effect on normalized corruption retention

Despite the clean-accuracy gains, average 20% corruption retention changed
only slightly.

| Dataset | Logistic Regression | Linear SVM |
|---|---:|---:|
| BANKING77 | 89.63% | 89.81% |
| CLINC150 | 89.49% | 89.83% |
| HWU64 | 90.17% | 89.88% |

Across datasets:

- mean clean accuracy gain: approximately +2.75 pp,
- mean perturbed accuracy gain: approximately +2.55 pp,
- mean retention difference: approximately +0.08 pp.

### Interpretation

Changing the classifier primarily shifts absolute performance upward while
leaving the normalized lexical-corruption response comparatively stable.

This does not prove that the TF-IDF representation causally determines
robustness.

It shows that two different classifiers operating on the same representation
exhibit very similar normalized degradation profiles.

---

# 7. Representation effect

## 7.1 Character TF-IDF improves clean performance

With Linear SVM held fixed:

| Dataset | Word TF-IDF | Character TF-IDF | Difference |
|---|---:|---:|---:|
| BANKING77 | 89.06% | 90.39% | +1.33 pp |
| CLINC150 | 91.13% | 91.64% | +0.51 pp |
| HWU64 | 85.97% | 87.73% | +1.77 pp |

Mean clean improvement:

**+1.20 percentage points**

Character TF-IDF therefore provides a modest clean-performance improvement
across all three datasets.

---

## 7.2 Representation strongly changes character-level robustness

At 20% requested corruption severity:

### Typo retention advantage

Character TF-IDF minus Word TF-IDF:

- BANKING77: +5.08 pp
- CLINC150: +4.20 pp
- HWU64: +3.97 pp

### Character-deletion retention advantage

- BANKING77: +5.85 pp
- CLINC150: +5.25 pp
- HWU64: +5.41 pp

Across typo and character deletion:

**mean retention improvement = +4.96 pp**

This is substantially larger than the approximately +0.08 pp change observed
when only the classifier was changed.

---

## 7.3 The representation advantage disappears under word deletion

At the same 20% severity:

- BANKING77: -0.51 pp
- CLINC150: -0.42 pp
- HWU64: +0.37 pp

Mean effect:

**-0.19 pp**

Thus, the character representation does not provide a general robustness
advantage across all corruption types.

Instead, the advantage depends on the perturbation mechanism.

---

# 8. Severity-response result

The representation effect becomes increasingly pronounced as character-level
corruption severity rises.

## 8.1 Mean character-level retention advantage

Averaging typo and character deletion across all three datasets:

| Requested severity | Character TF-IDF advantage |
|---:|---:|
| 5% | +1.09 pp |
| 10% | +2.33 pp |
| 20% | +4.96 pp |
| 30% | +8.19 pp |
| 40% | +12.18 pp |

This shows systematic divergence between the two representations as
character-level corruption becomes stronger.

---

## 8.2 Perturbation-specific severity response

### Character deletion

Cross-dataset mean retention difference:

| Severity | Character − Word TF-IDF |
|---:|---:|
| 5% | +1.26 pp |
| 10% | +2.70 pp |
| 20% | +5.50 pp |
| 30% | +9.08 pp |
| 40% | +13.42 pp |

### Typo corruption

| Severity | Character − Word TF-IDF |
|---:|---:|
| 5% | +0.91 pp |
| 10% | +1.96 pp |
| 20% | +4.42 pp |
| 30% | +7.31 pp |
| 40% | +10.94 pp |

### Word deletion

| Severity | Character − Word TF-IDF |
|---:|---:|
| 5% | -0.09 pp |
| 10% | -0.34 pp |
| 20% | -0.19 pp |
| 30% | -0.14 pp |
| 40% | +0.18 pp |

The word-deletion difference remains close to zero over the entire severity
range.

---

# 9. Mechanistic interpretation

Character n-gram features provide redundancy under character-level
perturbations.

For example, if a word is misspelled or one character is deleted, many local
character n-grams can remain shared between the clean and corrupted forms.

Word-level TF-IDF is more brittle to such changes because a corrupted token may
no longer match the original vocabulary item.

Word deletion produces a different mechanism.

Deleting an entire word removes:

- the complete word feature from word TF-IDF,
- and all character n-grams belonging to that word from character TF-IDF.

Therefore, character representation does not provide the same structural
advantage under complete word removal.

The empirical results are consistent with this explanation.

---

# 10. Main scientific finding

The experiments provide evidence that reliability cannot be summarized by
clean accuracy alone.

Three distinct effects are observed:

### 1. Classifier effect

Changing Logistic Regression to Linear SVM substantially improves clean and
corrupted absolute accuracy while leaving normalized corruption retention
nearly unchanged.

### 2. Representation effect

Changing from word to character TF-IDF while holding Linear SVM fixed produces
a substantially larger robustness change.

### 3. Representation × perturbation × severity interaction

The character representation advantage:

- increases strongly with character-level corruption severity,
- reproduces across three datasets,
- but remains approximately zero for word deletion.

Therefore:

> Robustness is not simply an intrinsic scalar property of a classifier.
> It depends on the interaction between representation, corruption mechanism,
> and corruption severity.

---

# 11. Statistical interpretation

Matched perturbation seeds allow paired comparisons between representations
under the same corruption realizations.

The current t-based confidence intervals quantify variation over stochastic
perturbation realizations on a fixed test set.

They do not represent complete uncertainty arising from:

- sampling new test examples,
- training-set variation,
- training random seeds,
- model-selection uncertainty,
- alternative corruption generators.

Therefore, these intervals should be described as:

> confidence intervals across matched perturbation realizations

rather than general population confidence intervals.

For publication, additional example-level bootstrap analysis should be
considered.

---

# 12. Current figures

## Figure 1

TF-IDF Logistic Regression vs Linear SVM clean and corrupted performance.

Files:

- `results/figures/tfidf_lr_vs_svm_absolute_performance.png`
- `results/figures/tfidf_lr_vs_svm_retention.png`

---

## Figure 2

Clean performance under word and character TF-IDF representations.

File:

- `results/figures/representation_clean_accuracy.png`

---

## Figure 3

Paired representation effect at 20% corruption.

File:

- `results/figures/representation_retention_effect.png`

---

## Figure 4 — primary severity figure

Cross-dataset retention advantage as corruption severity increases.

File:

- `results/figures/representation_severity_retention_difference.png`

---

## Supporting severity figures

- `results/figures/representation_severity_typo.png`
- `results/figures/representation_severity_char_delete.png`
- `results/figures/representation_severity_word_delete.png`

---

# 13. What is already supported

The current experiments support the following claims:

1. Linear SVM improves absolute performance over Logistic Regression under a
   fixed word TF-IDF representation.

2. The normalized lexical-corruption retention profile changes much less than
   clean accuracy when only the classifier is changed.

3. Character TF-IDF improves clean accuracy modestly across all three datasets.

4. Character TF-IDF provides a substantial robustness advantage under typo and
   character-deletion corruption.

5. The advantage reproduces across BANKING77, CLINC150, and HWU64.

6. The advantage grows with corruption severity.

7. The same advantage does not appear under word deletion.

---

# 14. Claims that are NOT yet supported

Do not currently claim:

- character TF-IDF is universally more robust,
- representation completely determines robustness,
- Linear SVM is universally more reliable than Logistic Regression,
- transformer models are inherently less reliable,
- the findings generalize beyond intent classification,
- the confidence intervals quantify full population uncertainty,
- a single universal reliability score has been established.

---

# 15. Remaining high-value experiments

The next experiments should be selected for scientific necessity rather than
simply increasing the number of models.

Priority candidates:

## A. Example-level paired bootstrap

Quantify uncertainty over test examples rather than only corruption
realizations.

## B. Transformer comparison

Extend the controlled benchmark to a fundamentally different learned
representation.

DistilBERT results already exist for BANKING77 but currently use one training
seed.

A stronger transformer experiment should eventually include:

- multiple training seeds,
- the same perturbation protocol,
- ideally more than one dataset if compute permits.

## C. Calibration

Evaluate:

- negative log-likelihood,
- Brier score,
- expected calibration error,
- confidence under corruption.

## D. Computational efficiency

Record:

- training time,
- inference time,
- model size,
- possibly memory usage.

---

# 16. Provisional conclusion

The current ReliabilityLab experiments demonstrate that clean accuracy and
robustness are not interchangeable properties.

Classifier choice can substantially improve absolute predictive performance
without materially changing normalized degradation under corruption.

In contrast, representation choice can strongly alter robustness, but the
effect depends on how corruption interacts with the representation.

Character n-gram TF-IDF increasingly outperforms word TF-IDF as character-level
corruption becomes more severe, yet offers almost no normalized advantage when
complete words are removed.

These findings motivate reliability evaluation as a multidimensional process
in which clean accuracy, representation, perturbation mechanism, severity, and
uncertainty should be examined separately rather than collapsed into a single
performance number.

# 17. Example-level bootstrap validation

The primary representation result was further evaluated using paired
example-level bootstrap resampling.

For each dataset, perturbation, and severity condition, the same 10 stochastic
corruption realizations were evaluated with both the word-TFIDF and
character-TFIDF Linear SVM models.

For each original test example, correctness was first averaged across the
10 perturbation realizations. The original test examples were then resampled
with replacement using 5,000 paired bootstrap replicates.

This treats each original test query as the statistical resampling unit and
preserves pairing between representations.

## 17.1 Character-level perturbations

The character-TFIDF retention advantage remained positive under example-level
bootstrap resampling for all three datasets at both 20% and 40% corruption.

At 20% severity, retention-difference 95% bootstrap intervals were:

### Typo

- BANKING77: +5.08 pp, 95% CI [+4.43, +5.73]
- CLINC150: +4.20 pp, 95% CI [+3.71, +4.69]
- HWU64: +3.97 pp, 95% CI [+2.89, +4.98]

### Character deletion

- BANKING77: +5.85 pp, 95% CI [+5.26, +6.42]
- CLINC150: +5.25 pp, 95% CI [+4.83, +5.67]
- HWU64: +5.41 pp, 95% CI [+4.48, +6.34]

At 40% severity, the effect increased substantially.

### Typo

- BANKING77: +12.63 pp, 95% CI [+11.76, +13.50]
- CLINC150: +10.45 pp, 95% CI [+9.79, +11.09]
- HWU64: +9.75 pp, 95% CI [+8.33, +11.11]

### Character deletion

- BANKING77: +14.61 pp, 95% CI [+13.77, +15.47]
- CLINC150: +12.37 pp, 95% CI [+11.71, +13.04]
- HWU64: +13.28 pp, 95% CI [+11.92, +14.63]

Thus, the selective character-level robustness advantage is preserved under
uncertainty over the evaluated test examples.

## 17.2 Word deletion

In contrast, the normalized retention effect for word deletion remained
uncertain.

All six word-deletion bootstrap confidence intervals included zero:

- BANKING77, 20%: -0.51 pp, 95% CI [-1.16, +0.13]
- BANKING77, 40%: -0.51 pp, 95% CI [-1.27, +0.26]
- CLINC150, 20%: -0.42 pp, 95% CI [-0.90, +0.07]
- CLINC150, 40%: +0.14 pp, 95% CI [-0.45, +0.72]
- HWU64, 20%: +0.37 pp, 95% CI [-0.61, +1.37]
- HWU64, 40%: +0.91 pp, 95% CI [-0.41, +2.23]

This strengthens the interpretation that the character representation advantage
is specific to character-level corruption rather than a universal robustness
improvement.

## 17.3 Absolute performance versus normalized robustness

Several word-deletion conditions showed improved absolute corrupted accuracy
for character TF-IDF while showing no clear normalized retention advantage.

This distinction provides additional evidence that absolute predictive
performance and normalized robustness should not be treated as interchangeable
quantities.

A representation may yield a higher corrupted accuracy because it begins from
a stronger clean baseline, while its proportional degradation under corruption
remains similar.

This observation directly motivates ReliabilityLab's separation of clean
performance, perturbed performance, and normalized retention.


# 18. Multi-training-seed DistilBERT validation

To determine whether the previously observed DistilBERT corruption sensitivity
was specific to a single trained network, DistilBERT was independently
fine-tuned using three training seeds:

- 42,
- 123,
- 2026.

Each trained model was evaluated on the same BANKING77 test set and under the
same probabilistic corruption protocol.

For every trained model, typo, character deletion, and word deletion were
evaluated at 20% requested severity using the same 10 matched perturbation
seeds.

The analysis therefore separates two sources of variation:

1. variation between independently trained DistilBERT models, and
2. variation between stochastic corruption realizations for a fixed trained
   model.

## 18. DistilBERT on BANKING77: preliminary two-run result

A provenance audit found that the original seed-42 evaluation reused the
baseline checkpoint. Only seeds 123 and 2026 are verified independent
fine-tuning runs. The following table therefore replaces the earlier
three-seed-labelled summary; its training-seed standard deviations are based
on only two independent runs.

| Condition | Mean accuracy | SD across two training runs | Mean retention | Retention SD |
|---|---:|---:|---:|---:|
| Clean | 84.87% | 0.83 pp | 100.00% | 0.00 pp |
| Typo | 69.31% | 0.94 pp | 81.66% | 0.31 pp |
| Character deletion | 74.51% | 0.47 pp | 87.79% | 0.30 pp |
| Word deletion | 69.51% | 0.62 pp | 81.90% | 0.07 pp |

For each independent training run, the ten matched corruption realizations
were averaged first; the table then reports the mean and sample standard
deviation across the two independently fine-tuned models. The small number of
training runs makes these variability estimates preliminary. They do not
establish stable transformer performance or a general transformer-versus-
classical-model ranking. The additional three independent runs are prepared
but still require suitable GPU compute. See
`docs/DISTILBERT_SEED_AUDIT.md` for the provenance check and execution
instructions.

## 19. Example-level paired classifier bootstrap

A paired 5,000-resample bootstrap was run for word TF-IDF + Linear SVM versus
word TF-IDF + Logistic Regression on BANKING77, CLINC150 and HWU64. The
resampling unit was the original test example. Perturbed correctness was
averaged over the ten matched corruption seeds before examples were resampled.
The analysis covered typo, character deletion and word deletion at 20% and 40%
requested severity.

At 20% severity, the mean SVM-minus-Logistic-Regression difference in
perturbed accuracy was +2.55 percentage points across the nine
dataset-by-perturbation comparisons; all nine paired 95% bootstrap intervals
excluded zero. At 40%, the mean difference was +1.82 percentage points and
eight of nine intervals excluded zero. The only interval including zero was
HWU64 under typo corruption.

The normalized retention differences were much smaller: +0.08 pp on average
at 20% and -0.33 pp at 40%. Only two of the 18 retention intervals excluded
zero: a +0.54 pp SVM advantage for CLINC150 word deletion at 20%, and a
-1.63 pp SVM disadvantage for HWU64 typo corruption at 40%. The other 16
intervals crossed zero.

These results support the interpretation that Linear SVM improves absolute
accuracy but generally does not materially change the normalized degradation
profile. The intervals are conditional on the fitted models and the selected
ten perturbation realizations; the 18 bootstrap comparisons have not been
multiplicity-adjusted. See
`docs/CLASSIFIER_BOOTSTRAP_RESULTS.md` and
`results/bootstrap/classifier_example_bootstrap_summary.csv`.

## 20. Calibration and confidence under corruption

A leakage-safe sigmoid calibration experiment was run for both word TF-IDF
classifiers on all three datasets. For each dataset, 90% of the training split
was used to fit the base classifier and 10% was reserved for calibration. The
test set was not used for either operation. Evaluation used clean test inputs
and the three lexical perturbations at 20% and 40% requested severity, with
ten matched corruption seeds. Top-label ECE used 15 equal-width bins.

Linear SVM had lower top-label ECE and multiclass Brier score than Logistic
Regression in all 21 dataset-by-condition comparisons (three clean conditions
and 18 corrupted conditions). NLL was lower for SVM in 19 of 21 comparisons;
the two exceptions were HWU64 at 40% typo and word-deletion corruption. SVM
also had higher clean accuracy in all three datasets and higher mean accuracy
across the three perturbation families at both severity levels.

An important qualification is that SVM's mean maximum-class confidence on
incorrect predictions was higher than Logistic Regression's in all 21
comparisons (mean difference approximately +0.069). Thus, lower aggregate
ECE and Brier scores do not imply that SVM is never overconfident when wrong.
This motivates further confidence-threshold and selective-prediction analysis.

The calibration protocol uses a 90/10 fit/calibration split and is therefore
distinct from the full-training clean baseline. Brier scores should be
compared within each dataset because the class counts differ. A paired
example-level bootstrap with 500 resamples found intervals favouring SVM in
21/21 ECE and 21/21 Brier comparisons, 16/21 NLL comparisons, and higher
incorrect-prediction confidence for SVM in 21/21 comparisons. These intervals
are conditional on the fixed calibration split and selected perturbation
seeds; repeat with at least 5,000 resamples before publication. See
`docs/CALIBRATION_RESULTS.md` and
`docs/CALIBRATION_BOOTSTRAP_RESULTS.md`.

## 21. Hybrid word–character representation

A hybrid word-plus-character TF-IDF Linear SVM was compared with word-only
and character-only Linear SVMs across BANKING77, CLINC150 and HWU64. The
matrix used ten matched perturbation seeds, 20% and 40% severity, and seven
perturbation/control families: typo, character deletion, word deletion,
keyboard-neighbour substitution, repeated characters, punctuation bursts
and case changes.

The hybrid model exceeded word-only SVM accuracy in all 42
dataset-by-perturbation-by-severity comparisons after Holm correction. Its
mean accuracy advantage was approximately +6.13 percentage points. However,
the hybrid model's mean accuracy was approximately 0.92 pp below
character-only SVM; 34 of 42 seed-level paired accuracy comparisons were
significant after Holm correction. Example-level sign-flip permutation tests
also favoured character-only SVM in 27 of 42 conditions after Holm correction.

Mean clean accuracy was 88.72% for word-only, 89.92% for character-only and
90.43% for hybrid. Averaged across the evaluated corruption conditions, mean
accuracy was 77.35%, 84.40% and 83.49%, respectively.

The hybrid representation therefore improves over word-only features but
does not establish a general robustness advantage over character-only
features. The added perturbations are synthetic and have not undergone a
human semantic-preservation audit. See
`docs/HYBRID_BASELINE_RESULTS.md`.

## 22. External tagged synthetic linguistic variation

A separate Bitext customer-service intent evaluation was conducted on
235,261 deduplicated evaluation utterances across 27 intents after excluding
conflicting labels and 1,304 exact normalized train/evaluation overlaps.
Character-only and hybrid SVMs achieved 99.33% and 99.37% accuracy,
respectively, on the full filtered evaluation set when trained on all tagged
training examples. Excluding Z-tagged training examples reduced the full-set
accuracy slightly for all three models.

Bitext describes the corpus as synthetic. The Z and L tags are dataset
metadata, not independent human judgements of semantic preservation. These
results are kept separate from the three core benchmark datasets and cannot
support a claim about naturally collected noisy user queries. See
`docs/BITEXT_TAGGED_VARIATION_RESULTS.md`.

## 23. Preliminary human-versus-ASR transcript evaluation

A speaker-held-out HarperValleyBank evaluation used 293 caller conversations
from 12 held-out speakers and eight task labels. The corpus-level word error
rate was 7.82%. For all three classifiers, both training transcript sources
(human or ASR) and both evaluation transcript sources (human or ASR) produced
the same observed accuracy (99.66%) and macro-F1 (99.64%). Paired
ASR-minus-human differences were zero, with speaker-cluster bootstrap
intervals [0, 0] and sign-flip p-values of 1.0.

This is an inconclusive null result on a small, apparently easy test fold,
not evidence that ASR errors have no impact. The audio was not evaluated, and
the analysis cannot establish acoustic robustness. Inspect the single
misclassified conversation and repeat across speaker-held-out folds before
using this result as substantive evidence. See
`docs/HARPER_VALLEY_ASR_RESULTS.md`.

## 24. Frozen MiniLM representation baseline

A frozen `sentence-transformers/all-MiniLM-L6-v2` encoder at pinned revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` was evaluated with a downstream
LinearSVC classifier. The encoder was not fine-tuned. The CPU experiment
covered BANKING77, CLINC150 and HWU64, ten matched perturbation seeds, and
typo, character-deletion and word-deletion corruptions at 20% requested
severity.

Mean clean accuracy was 92.91% for frozen MiniLM, compared with 90.43% for
hybrid word+character TF-IDF SVM, 89.92% for character TF-IDF SVM and 88.72%
for word TF-IDF SVM. The clean advantage did not translate into better
corruption retention. Across the nine dataset-by-perturbation conditions,
mean corrupted accuracy was 80.37% for MiniLM, 83.71% for character SVM,
83.61% for hybrid SVM and 79.71% for word-only SVM. Mean retention was
86.49% for MiniLM, 93.09% for character SVM, 92.46% for hybrid SVM and
89.84% for word-only SVM.

Paired seed-level comparisons found that MiniLM accuracy differed from
word-only SVM in 8/9 conditions (mean +0.66 pp, mixed signs), from
character-only SVM in 8/9 (mean -3.34 pp), and from hybrid SVM in 7/9
(mean -3.25 pp), after Holm correction. Retention differences favoured the
TF-IDF comparator in all nine conditions for each comparison. The separate
5,000-permutation example-level sign-flip tests found significant accuracy
differences in 3/9 MiniLM-versus-word, 8/9 MiniLM-versus-character and 7/9
MiniLM-versus-hybrid conditions after Holm correction.

The result indicates a clean-performance versus normalized-retention
trade-off for this frozen encoder under the evaluated synthetic lexical
corruptions. It does not establish a general ranking of transformer and
classical architectures. The result is a frozen representation baseline,
not a fine-tuned neural model. See
`docs/MINILM_FROZEN_BASELINE_RESULTS.md`.
