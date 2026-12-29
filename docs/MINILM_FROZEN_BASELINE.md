# Frozen MiniLM transformer representation baseline

## Purpose

This experiment adds a second pretrained transformer representation to the
ReliabilityLab comparison: \`sentence-transformers/all-MiniLM-L6-v2\`. It is a
frozen embedding model. Mean-pooled, attention-mask-aware and L2-normalized
embeddings are used as features for a LinearSVC classifier.

**This is not a fine-tuned transformer.** It complements the fine-tuned
DistilBERT study, but it is not a like-for-like architecture comparison. The
transformer encoder weights remain frozen; only the downstream LinearSVC is
fitted on each dataset's training split.

## Pinned model and implementation

- Model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Pinned revision:
  \`1110a243fdf4706b3f48f1d95db1a4f5529b4d41\`
- Model card: 22.7M parameters, 384-dimensional sentence embeddings.
- License: Apache 2.0.
- Pooling: attention-mask mean pooling followed by L2 normalization.
- Maximum sequence length: 64 tokens.
- Classifier: LinearSVC, C=1.0, random_state=42.

## Evaluation protocol

The model is evaluated on BANKING77, CLINC150 and HWU64 using the same
train/test splits as the classical baselines. The matrix includes typo,
character deletion and word deletion at 20% requested severity, with the ten
matched perturbation seeds.

The comparison includes word TF-IDF + SVM, character TF-IDF + SVM, hybrid
word+character TF-IDF + SVM and frozen MiniLM embeddings + SVM. The experiment
reports clean accuracy, corrupted accuracy, normalized retention, paired
seed-level intervals, and example-level sign-flip permutation tests. The
permutation unit is the original test example after averaging correctness
across matched corruption seeds; Holm correction is applied separately for
each classical comparator.

## Reproduction

\`\`\`bash
uv sync --locked --group dev
uv run python scripts/run_minilm_frozen_baseline.py --device cpu --batch-size 128 --num-threads 4
\`\`\`

The script downloads the pinned model revision from Hugging Face and writes
aggregate CSVs and run manifests under \`results/minilm/\`. No model weights or
per-example embeddings are committed.

## Interpretation limits

- Frozen MiniLM is a transformer-derived representation, not a fine-tuned
  intent classifier.
- The downstream classifier is trained on the same dataset-specific training
  split, while the encoder is pretrained externally.
- Results should not be used to claim that MiniLM fine-tuning outperforms
  DistilBERT fine-tuning.
- The DistilBERT five-independent-seed replication remains a separate GPU
  task.
