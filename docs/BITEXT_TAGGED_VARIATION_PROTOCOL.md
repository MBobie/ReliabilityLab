# Bitext tagged linguistic-variation evaluation protocol

## Purpose and scope

This is an external, 27-intent customer-service challenge set used to test
whether the ReliabilityLab word, character and hybrid TF-IDF classifiers
generalize to tagged spelling/error and lexical-variation examples. It is
reported separately from BANKING77, CLINC150 and HWU64 because the intent
taxonomy and data-generation process differ.

**Important provenance limitation:** Bitext describes this family as synthetic
data generated using its NLP/NLG technology, with linguistic curation. It is
not a corpus of naturally collected customer queries. The `Z` tag denotes
spelling errors and punctuation errors; `L` denotes lexical/semantic
variation such as synonyms, hyphens and compounding. These tags are useful
for controlled external stress testing, but they do not satisfy the separate
requirement for naturally collected noisy user queries.

## Sources and license

- Training CSV:
  https://github.com/paulsunnypark/customer-support-intent-detection-training-dataset/blob/main/data/train/Bitext_Sample_Customer_Service_Training_Dataset.csv
- Evaluation CSV:
  https://github.com/Sandy4321/customer-support-intent-detection-evaluation-dataset/blob/main/data/Bitext_Sample_Customer_Service_Evaluation_Dataset.csv
- Linguistic tag definitions:
  https://github.com/Sandy4321/customer-support-intent-detection-evaluation-dataset/blob/main/TAGS.md
- License:
  https://github.com/Sandy4321/customer-support-intent-detection-evaluation-dataset/blob/main/LICENSE
- Bitext's description of its synthetic-data methodology:
  https://www.bitext.com/blog/free-customer-support-dataset/
  and https://www.bitext.com/dataset-community/

The GitHub dataset repositories publish the data under the Community Data
License Agreement — Sharing, Version 1.0. ReliabilityLab downloads the CSVs
at experiment time and does not commit or redistribute the raw data. Dataset
attribution and license are recorded in every run manifest.

## Data hygiene and observed source statistics

The current source snapshot contains:

| Stage | Rows/texts |
|---|---:|
| Training CSV rows | 6,480 |
| Unique normalized training texts | 6,364 |
| Evaluation CSV rows | 262,995 |
| Unique normalized evaluation texts before filtering | 236,571 |
| Exact normalized train/evaluation overlaps removed | 1,304 |
| Conflicting-label evaluation texts excluded | 6 |
| Evaluation texts after deduplication and leakage filtering | 235,261 |
| Remaining evaluation intents | 27 |
| Evaluation examples tagged `Z` | 52,674 |
| Evaluation examples tagged `L` | 200,391 |

Normalization for overlap detection is deliberately conservative: Unicode
text is case-folded and repeated whitespace is collapsed, while punctuation
and token spelling are retained. Duplicate normalized texts are collapsed;
their linguistic tags are unioned. Evaluation texts with more than one
distinct intent label are excluded. Exact normalized overlaps with the
training set are removed before evaluation.

The tag subsets are overlapping, not mutually exclusive. A row may carry both
`Z` and `L`, for example. The `without_Z_tag` subset should not be called
"clean natural text": it may still contain other generated linguistic
variations.

## Experimental comparison

The experiment fits three classifiers on the same training examples:

- word TF-IDF + Linear SVM;
- character TF-IDF + Linear SVM;
- hybrid word + character TF-IDF + Linear SVM.

Two training conditions are compared:

1. `all_tagged_training`: all deduplicated training examples;
2. `Z_excluded_training`: training examples whose merged tags do not contain
   `Z`.

The clean-only training condition retains all 27 intent labels. Inference is
performed in bounded batches to control memory. Results report accuracy and
macro-F1 for the complete filtered evaluation set and the following
overlapping subsets: `Z`, non-`Z`, `L`, non-`L`, and `Z AND L`.

## Reproduction

From the repository root:

```bash
uv sync --locked --group dev
uv run python scripts/evaluate_bitext_tagged_variation.py
```

To use locally downloaded CSV files:

```bash
uv run python scripts/evaluate_bitext_tagged_variation.py \
  --train-csv /path/to/Bitext_Sample_Customer_Service_Training_Dataset.csv \
  --evaluation-csv /path/to/Bitext_Sample_Customer_Service_Evaluation_Dataset.csv
```

The script writes a compact summary CSV, a data-provenance JSON file and one
run manifest per model/training condition under `results/bitext/`.

## Interpretation limits

- This is a synthetic external evaluation, not a natural-query benchmark.
- The 27-intent customer-service label set is distinct from the three core
  ReliabilityLab datasets. Do not pool its scores with BANKING77, CLINC150 or
  HWU64.
- The `Z` and `L` tags are dataset-provided metadata. They are not
  independent human audits of every example's semantic preservation.
- The `Z_excluded_training` versus `all_tagged_training` comparison measures
  exposure to this dataset's tagged error-generation process; it does not
  estimate the effect of exposure to real-world typing errors.
- A separately sourced, naturally collected and intent-labelled noisy-query
  corpus remains necessary before claiming ecological validity for natural
  user noise.
