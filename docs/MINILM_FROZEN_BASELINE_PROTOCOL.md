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

The first CPU workflow run was cancelled during a subsequent pull-request
update. It produced only partial run manifests for BANKING77 and CLINC150 and
did not produce the required summary CSVs. Those partial manifests are not
results. The workflow concurrency setting has been changed so later branch
updates do not cancel an active matrix. A complete successful rerun and
artifact inspection are required before manuscript inclusion.

## Interpretation

Because MiniLM is frozen and only the SVM head is fitted, comparisons are
between representation families under a common downstream classifier, not
between end-to-end neural and classical training. Runtime includes transformer
encoder loading and embedding extraction; report those costs separately from
the SVM fit. Keep the pinned model revision and package environment in the
run manifests.
