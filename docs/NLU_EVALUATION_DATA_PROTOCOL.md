# NLU Evaluation Data external benchmark

## Purpose and scope

This is a separate external evaluation on the NLU Evaluation Data corpus
(Liu et al.). The source contains human-authored typed responses to
pre-designed home-assistant/PDA prompts. It is **human-elicited**, not
spontaneous production traffic. Results must not be pooled with BANKING77,
CLINC150 or HWU64.

The source repository specifies CC BY 4.0 and a semicolon-delimited CSV.
The original response is in `answer`; the normalized paired response is
in `answer_normalised`. The target is the composite
`scenario::intent` label, not the raw `intent` field alone.

Citation: Liu et al., *Benchmarking Natural Language Understanding Services
for building Conversational Agents*, IWSDS 2019; arXiv:1903.05566.

Source:
https://github.com/xliuhw/NLU-Evaluation-Data

## Protocol

1. Exclude rows whose status begins with `IRR_`, blank raw/normalized
   responses, and missing contributor/scenario/intent fields.
2. Construct the composite scenario-intent label.
3. Use five deterministic GroupKFold folds grouped by `userid`. No
   contributor may occur in both train and test in a fold.
4. For a paired common test set, remove a test row if its raw answer exactly
   matches a training raw answer after case/whitespace normalization, or its
   normalized answer matches a training normalized answer. This avoids
   exact text leakage in either condition while retaining paired comparison.
5. Fit Logistic Regression, word TF-IDF SVM, character TF-IDF SVM and hybrid
   word-character SVM independently on raw and normalized training text.
6. Report fold-level accuracy and macro-F1, contributor and label coverage,
   exact-overlap removals, and repeated-prompt overlap. Prompt overlap is
   disclosed rather than treated as utterance leakage: the benchmark
   intentionally reuses pre-designed prompts across contributors.
7. Keep all fold-level and aggregate outputs separate from core benchmarks.

Macro-F1 is calculated over labels represented in each fold's test set
after excluding labels absent from that fold's training data. Those
exclusions must be reported; low-support labels are not silently treated
as evaluated.

## Reproduction

```bash
uv run python scripts/evaluate_nlu_evaluation_data.py
```

Optional arguments include `--n-splits`, `--random-state`, `--models`,
`--csv` and `--output-dir`.

Outputs:
- `nlu_evaluation_data_fold_results.csv`
- `nlu_evaluation_data_summary.csv`
- `nlu_evaluation_data_class_support.csv`
- `nlu_evaluation_data_provenance.json`
- one run manifest per model and text condition

The data are downloaded at runtime and are not committed to this repository.
