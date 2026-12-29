# Frozen MiniLM representation baseline results

## Executed protocol

The frozen `sentence-transformers/all-MiniLM-L6-v2` encoder was evaluated at
pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It was not
fine-tuned. Texts were tokenized to 64 tokens, attention-mask mean pooled and
L2-normalized; a LinearSVC (C=1.0, max_iter=5000) was fitted on the embeddings.

The CPU matrix covered BANKING77, CLINC150 and HWU64, ten matched perturbation
seeds, typo/character-deletion/word-deletion corruptions at 20% requested
severity, and word-only, character-only and hybrid TF-IDF SVM comparators.
The completed run is GitHub Actions run
[#17](https://github.com/MBobie/ReliabilityLab/actions/runs/52480914413).
Its output artifact is `reliabilitylab-minilm-frozen-baseline`
(artifact ID 18129094697).

## Clean performance

| Dataset | Frozen MiniLM + SVM | Word TF-IDF SVM | Character TF-IDF SVM | Hybrid TF-IDF SVM |
|---|---:|---:|---:|---:|
| BANKING77 | 92.95% | 89.06% | 90.39% | 90.88% |
| CLINC150 | 95.27% | 91.13% | 91.64% | 92.69% |
| HWU64 | 90.52% | 85.97% | 87.73% | 87.73% |
| **Unweighted mean** | **92.91%** | **88.72%** | **89.92%** | **90.43%** |

MiniLM therefore has the strongest mean clean accuracy in this comparison.

## Performance under 20% corruption

Averaged equally over the nine dataset-by-perturbation conditions, mean
corrupted accuracy and mean retention were:

| Model | Mean corrupted accuracy | Mean retention |
|---|---:|---:|
| Word TF-IDF SVM | 79.71% | 89.84% |
| Character TF-IDF SVM | 83.71% | 93.09% |
| Hybrid word+character TF-IDF SVM | 83.61% | 92.46% |
| Frozen MiniLM + SVM | 80.37% | 86.49% |

MiniLM's mean corrupted accuracy was +0.66 percentage points above word-only
SVM, but 3.34 pp below character-only and 3.25 pp below hybrid SVM. Its mean
retention was lower than word-only by 3.36 pp, character-only by 6.60 pp and
hybrid by 5.97 pp.

Across the nine dataset-by-perturbation comparisons, paired seed-level
intervals with Holm correction found:
- MiniLM-minus-word SVM accuracy significant in 8/9 comparisons; the mean
  difference was +0.66 pp, with mixed signs across conditions.
- MiniLM-minus-character SVM accuracy significant in 8/9; mean difference
  was -3.34 pp.
- MiniLM-minus-hybrid SVM accuracy significant in 7/9; mean difference was
  -3.25 pp.
- Retention differences were significant in all 9/9 comparisons for each
  comparator, and favoured the corresponding TF-IDF baseline.

The example-level paired sign-flip permutation analysis (5,000 permutations,
Holm correction) found significant accuracy differences in 3/9 MiniLM-versus-
word, 8/9 MiniLM-versus-character and 7/9 MiniLM-versus-hybrid conditions.
This is a different inferential unit from the seed-level paired analysis.

## Interpretation and limitations

The result is a clear clean-versus-corrupted performance trade-off: frozen
MiniLM embeddings improve clean accuracy but do not provide better normalized
retention under the tested lexical corruptions. Character and hybrid TF-IDF
remain stronger on average under the evaluated corruptions. Do not infer that
transformers are universally less robust; this comparison is limited to one
frozen encoder, one SVM head, one 20% severity level, three intent datasets
and three synthetic lexical corruption families.

This is a frozen representation baseline, not an end-to-end neural model or a
fine-tuned transformer. The CPU workflow used a pinned encoder revision.
Its manifests record a PR merge-ref commit rather than the branch tip SHA;
results were produced from the merge ref used by the pull-request workflow.
The generated manifests also report a dirty working tree after experiment
outputs were written. The experiment is therefore suitable as a matched
exploratory comparison, but the provenance detail should be retained in the
paper and final reproducibility package.

## Files and reproduction

The workflow artifact contains clean and corrupted summary tables, paired
seed-level comparisons, example-level permutation results and per-dataset
manifests. Run the matrix with:

```bash
uv run python scripts/run_minilm_frozen_baseline.py
```

The workflow is `.github/workflows/minilm-frozen-baseline.yml`.


## Independent rerun verification (29 December 2026)

A second successful CPU workflow, [run #25](https://github.com/MBobie/ReliabilityLab/actions/runs/52502083245), completed the same matrix and uploaded artifact `reliabilitylab-minilm-frozen-baseline` (artifact ID `18138094837`). The artifact was downloaded and inspected: it contains 12 model/dataset manifests, the clean summary, the 36-row condition summary, paired seed-level comparisons, 5,000-resample example-level permutation results and paired run records. All nine dataset-by-perturbation conditions contain ten matched seeds. The aggregate means reproduce the results above (MiniLM corrupted accuracy 80.37%, retention 86.49%; character SVM 83.71% / 93.09%; hybrid SVM 83.61% / 92.46%). This confirms the earlier run #17 result at the reported aggregate level. The duplicate workflow run #28 was cancelled when a newer review-branch commit superseded it; it is not an experiment failure and is not needed as a successful replication.
