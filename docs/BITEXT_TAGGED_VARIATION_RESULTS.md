# Bitext tagged synthetic linguistic-variation results

## Dataset handling

The external Bitext customer-service intent dataset was evaluated separately
from BANKING77, CLINC150 and HWU64. The corpus provides 27 intents and
synthetic linguistic variation tags. Exact normalized utterance duplicates
were collapsed; conflicting evaluation labels were excluded; exact
train/evaluation text overlaps were removed.

After filtering, the training set contained 6,364 unique utterances and the
evaluation set contained 235,261 unique utterances. A total of 1,304 exact
normalized overlaps were removed from the evaluation data. The evaluation
subset included 52,674 Z-tagged examples and 200,391 L-tagged examples; these
tagged subsets overlap.

## Results

For the all-deduplicated evaluation set:

| Model | All-tagged training | Z-excluded training |
|---|---:|---:|
| Word TF-IDF SVM | 97.14% | 96.98% |
| Character TF-IDF SVM | 99.33% | 99.15% |
| Hybrid word+character SVM | 99.37% | 99.20% |

The all-tagged training condition is slightly better for each model on the
overall evaluation set. Character and hybrid models perform particularly
strongly on the Z-tagged subset. These are descriptive external results; the
workflow did not estimate training-seed variability or example-level
confidence intervals.

## Interpretation limits

Bitext describes these data as synthetic. The Z and L tags are dataset
metadata, not independent human verification of semantic preservation. The
27-intent customer-service taxonomy differs from the three core benchmarks,
so scores must not be pooled with core-dataset scores. This experiment is
evidence about transfer to a large tagged synthetic corpus, not natural
user-query robustness.

The completed GitHub Actions evaluation is run #21. The result artifact
contains the summary, data provenance and six model/training manifests.
