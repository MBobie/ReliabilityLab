# NLU Evaluation Data external benchmark results

**Status:** completed workflow and inspected artifact  
**Run:** GitHub Actions #2, run ID `52508034390`  
**Review-branch commit evaluated:** `db3bed699546238619eddc841ca8acd3de1bdb92`  
**Artifact:** `reliabilitylab-nlu-evaluation-data` (ID `18138189363`)

## Dataset and protocol

The run quality-screened the source to 20,547 utterances from 695 contributors,
18 scenarios, 60 composite `scenario::intent` labels and 204 distinct
pre-designed prompts. There are 17,249 rows where `answer` differs from
`answer_normalised`. The source is human-elicited typed responses to
home-assistant/PDA prompts. It is not spontaneous production traffic.

Five deterministic GroupKFold splits held out contributors (`userid`).
Each fold had 556 training contributors and 138–139 test contributors.
The exact-overlap filter removed 118 test rows across the five folds,
leaving 20,429 paired evaluation rows. No test rows were removed because
their labels were absent from training. The same folds and test rows were
used for raw and normalized text conditions.

## Aggregate results

Values are mean ± standard deviation across five folds. Accuracy and
macro-F1 are reported as percentages.

| Model | Raw accuracy | Raw macro-F1 | Normalized accuracy | Normalized macro-F1 |
|---|---:|---:|---:|---:|
| Word TF-IDF Logistic Regression | 78.70 ± 1.15 | 71.84 ± 1.66 | 78.77 ± 1.07 | 72.45 ± 1.52 |
| Word TF-IDF Linear SVM | 82.34 ± 1.21 | 78.88 ± 1.16 | 82.26 ± 1.28 | 79.20 ± 1.09 |
| Character TF-IDF Linear SVM | 82.93 ± 1.22 | 79.93 ± 1.80 | 83.29 ± 1.22 | 81.03 ± 1.64 |
| Hybrid word+character TF-IDF Linear SVM | 83.72 ± 1.27 | 80.73 ± 1.24 | 83.88 ± 1.23 | 81.12 ± 1.37 |

The hybrid model has the highest mean accuracy and macro-F1 in both text
conditions. Character TF-IDF also exceeds word-only SVM on both metrics.
Normalization has small, model-dependent effects: it improves macro-F1 for
all four models, while accuracy changes by less than 0.4 percentage points
in absolute value. These are descriptive fold means; this report does not
claim a paired significance test for these differences.

## Interpretation and limitations

1. **Prompt overlap is very high.** Mean train/test prompt overlap is
   99.956%. The classifier receives the answer text, not the prompt, so
   this is not direct prompt-text leakage into model features. However, it
   means the split evaluates new contributors responding to largely familiar
   elicitation prompts. It does not test generalization to unseen prompts.
2. **Class support is uneven.** One composite label has six contributors;
   four labels have 20 or fewer contributors. All labels occur in training
   in every fold, but performance for the least-supported labels is
   statistically fragile. Interpret macro-F1 together with
   `nlu_evaluation_data_class_support.csv`.
3. **This is not a spontaneous query benchmark.** The source consists of
   human-authored responses to pre-designed prompts. Do not describe these
   results as production traffic or as evidence about naturally occurring
   noisy queries.
4. **External-domain scope is narrow.** The corpus is home-assistant/PDA
   oriented. Keep its results separate from BANKING77, CLINC150 and HWU64.
5. **No causal claim about normalization.** The raw and normalized fields
   are paired but their transformations include more than spelling repair.
   Differences should be described as a comparison of the source-provided
   representations, not as an isolated normalization intervention.

## Reproduction and artifacts

Run:

```bash
uv run python scripts/evaluate_nlu_evaluation_data.py
```

The workflow artifact contains:

- `nlu_evaluation_data_summary.csv`
- `nlu_evaluation_data_fold_results.csv`
- `nlu_evaluation_data_class_support.csv`
- `nlu_evaluation_data_provenance.json`
- eight model/condition run manifests

The workflow passed dependency installation, targeted tests, evaluation and
artifact upload. The artifact expires 28 January 2027. The dataset itself is
downloaded at runtime and is not committed.

## Citation

Liu et al., “Benchmarking Natural Language Understanding Services for
building Conversational Agents,” IWSDS 2019; arXiv:1903.05566.
