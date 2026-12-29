# Frozen MiniLM representation baseline protocol

## Purpose

This is a second pretrained transformer representation baseline for
ReliabilityLab. It uses `sentence-transformers/all-MiniLM-L6-v2` at pinned
revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The encoder is frozen;
only a downstream LinearSVC classifier is fitted. This is not a fine-tuned
transformer experiment and must not be described as one.

## Encoding

Texts are tokenized to a maximum length of 64, encoded in batches, mean-pooled
using the attention mask and L2-normalized. A LinearSVC with C=1.0 and
max_iter=5000 is fitted on the frozen training embeddings. The classifier
random state is 42.

## Evaluation

The intended matrix uses BANKING77, CLINC150 and HWU64; ten matched
perturbation seeds (1, 7, 21, 42, 84, 123, 256, 512, 1024, 2026); typo,
character deletion and word deletion; and 20% requested severity. It compares
MiniLM with word, character and hybrid TF-IDF SVM baselines. Paired
seed-level comparisons and 5,000-resample example-level sign-flip permutation
tests are included.

## Execution status

The complete three-dataset CPU matrix succeeded in GitHub Actions run
[#17](https://github.com/MBobie/ReliabilityLab/actions/runs/52480914413).
The output artifact `reliabilitylab-minilm-frozen-baseline` (artifact ID
18129094697) contains clean and corrupted summaries, paired seed-level
comparisons, example-level sign-flip permutation results and all three
dataset manifests. The first run's partial manifests remain superseded and
must not be used. The completed results and interpretation are documented in
`docs/MINILM_FROZEN_BASELINE_RESULTS.md`.

## Interpretation

Because MiniLM is frozen and only the SVM head is fitted, comparisons are
between representation families under a common downstream classifier, not
between end-to-end neural and classical training. Runtime includes transformer
encoder loading and embedding extraction; report those costs separately from
the SVM fit. Keep the pinned model revision and package environment in the
run manifests.
