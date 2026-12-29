"""Frozen MiniLM embeddings with a LinearSVC intent classifier.

The transformer encoder is frozen; only the downstream SVM is trained. This
is a second pretrained transformer representation baseline, not a second
fine-tuned transformer experiment.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

from reliabilitylab.data import available_datasets, load_intent_dataset
from reliabilitylab.metadata import build_run_manifest, write_run_manifest
from reliabilitylab.metrics import classification_metrics
from reliabilitylab.metrics.inference import (
    holm_adjust,
    paired_sign_flip_permutation,
    stable_permutation_seed,
    summarize_difference,
)
from reliabilitylab.models import build_model
from reliabilitylab.perturbations import perturb_texts_probabilistic

TRANSFORMER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TRANSFORMER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TRANSFORMER_MODEL_NAME = "minilm_l6_v2_frozen_embedding_svm"
CLASSICAL_MODELS = ["tfidf_svm", "char_tfidf_svm", "word_char_tfidf_svm"]
PERTURBATIONS = ["typo", "char_delete", "word_delete"]
DEFAULT_SEEDS = [1, 7, 21, 42, 84, 123, 256, 512, 1024, 2026]
N_PERMUTATIONS = 5000


def mean_pool_embeddings(last_hidden_state, attention_mask):
    """Mean-pool non-padding tokens and L2-normalize sentence embeddings."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size())
    mask = mask.to(last_hidden_state.dtype)
    pooled = (last_hidden_state * mask).sum(dim=1)
    pooled = pooled / mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=1)


def encode_texts(texts, tokenizer, encoder, device, batch_size, max_length):
    """Encode text in batches without retaining intermediate tensors."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if len(texts) == 0:
        return np.empty((0, int(encoder.config.hidden_size)), dtype=np.float32)

    batches = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        with torch.inference_mode():
            outputs = encoder(**tokens)
            embeddings = mean_pool_embeddings(
                outputs.last_hidden_state,
                tokens["attention_mask"],
            )
        batches.append(
            embeddings.detach().cpu().numpy().astype(np.float32, copy=False)
        )
    return np.concatenate(batches, axis=0)


def mean_ci(values, confidence=0.95):
    """Mean, sample SD and t-based confidence interval across corruption seeds."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite observations are required.")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    critical = float(stats.t.ppf((1.0 + confidence) / 2.0, df=len(values) - 1))
    half_width = critical * sd / np.sqrt(len(values))
    return {
        "mean": mean,
        "sd": sd,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare frozen MiniLM embeddings with TF-IDF SVM baselines."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=available_datasets(),
        default=available_datasets(),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--perturbations",
        nargs="+",
        choices=PERTURBATIONS,
        default=PERTURBATIONS,
    )
    parser.add_argument("--severity", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results/minilm"))
    return parser.parse_args()


def validate_args(args):
    if not args.datasets or len(set(args.datasets)) != len(args.datasets):
        raise ValueError("Datasets must be nonempty and unique.")
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("At least two unique perturbation seeds are required.")
    if not 0.0 < args.severity < 1.0:
        raise ValueError("Severity must lie strictly between zero and one.")
    if args.batch_size < 1 or args.max_length < 2 or args.num_threads < 1:
        raise ValueError("Batch size, max length and thread count must be positive.")


def run_experiment(args):
    validate_args(args)
    torch.set_num_threads(args.num_threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = (
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    encoder_load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        TRANSFORMER_MODEL,
        revision=TRANSFORMER_REVISION,
    )
    encoder = AutoModel.from_pretrained(
        TRANSFORMER_MODEL,
        revision=TRANSFORMER_REVISION,
    )
    encoder.to(device)
    encoder.eval()
    encoder_load_seconds = time.perf_counter() - encoder_load_start
    encoder_parameter_count = int(
        sum(parameter.numel() for parameter in encoder.parameters())
    )
    embedding_dimension = int(encoder.config.hidden_size)

    all_model_names = [*CLASSICAL_MODELS, TRANSFORMER_MODEL_NAME]
    raw_rows = []
    clean_rows = []
    paired_rows = []
    permutation_rows = []
    manifest_paths = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for dataset_name in args.datasets:
        print(f"\nLoading {dataset_name}...")
        dataset = load_intent_dataset(dataset_name)
        train_texts = list(dataset.train_texts)
        test_texts = list(dataset.test_texts)
        train_labels = np.asarray(dataset.train_labels)
        test_labels = np.asarray(dataset.test_labels)

        models = {}
        training_seconds = {}
        training_extra = {}
        inference_seconds = {name: 0.0 for name in all_model_names}
        inference_examples = {name: 0 for name in all_model_names}

        for model_name in CLASSICAL_MODELS:
            model = build_model(model_name)
            start = time.perf_counter()
            model.fit(train_texts, train_labels)
            training_seconds[model_name] = time.perf_counter() - start
            models[model_name] = model

        train_embedding_start = time.perf_counter()
        train_embeddings = encode_texts(
            train_texts, tokenizer, encoder, device, args.batch_size, args.max_length
        )
        train_embedding_seconds = time.perf_counter() - train_embedding_start
        minilm_classifier = LinearSVC(C=1.0, max_iter=5000, random_state=42)
        classifier_fit_start = time.perf_counter()
        minilm_classifier.fit(train_embeddings, train_labels)
        classifier_fit_seconds = time.perf_counter() - classifier_fit_start
        models[TRANSFORMER_MODEL_NAME] = minilm_classifier
        training_seconds[TRANSFORMER_MODEL_NAME] = (
            train_embedding_seconds + classifier_fit_seconds
        )
        training_extra[TRANSFORMER_MODEL_NAME] = {
            "train_embedding_seconds": train_embedding_seconds,
            "classifier_fit_seconds": classifier_fit_seconds,
        }

        clean_embedding_start = time.perf_counter()
        clean_embeddings = encode_texts(
            test_texts, tokenizer, encoder, device, args.batch_size, args.max_length
        )
        clean_embedding_seconds = time.perf_counter() - clean_embedding_start
        minilm_predict_start = time.perf_counter()
        minilm_clean_predictions = np.asarray(
            minilm_classifier.predict(clean_embeddings)
        )
        inference_seconds[TRANSFORMER_MODEL_NAME] += (
            clean_embedding_seconds + time.perf_counter() - minilm_predict_start
        )
        inference_examples[TRANSFORMER_MODEL_NAME] += len(test_texts)

        clean_predictions = {TRANSFORMER_MODEL_NAME: minilm_clean_predictions}
        for model_name in CLASSICAL_MODELS:
            start = time.perf_counter()
            clean_predictions[model_name] = np.asarray(
                models[model_name].predict(test_texts)
            )
            inference_seconds[model_name] += time.perf_counter() - start
            inference_examples[model_name] += len(test_texts)

        clean_accuracy = {}
        clean_macro_f1 = {}
        for model_name, predictions in clean_predictions.items():
            metrics = classification_metrics(test_labels, predictions)
            clean_accuracy[model_name] = float(metrics["accuracy"])
            clean_macro_f1[model_name] = float(metrics["macro_f1"])
            clean_rows.append({
                "dataset": dataset_name,
                "model": model_name,
                "clean_accuracy": clean_accuracy[model_name],
                "clean_macro_f1": clean_macro_f1[model_name],
                "n_test_examples": len(test_labels),
            })
            raw_rows.append({
                "dataset": dataset_name,
                "model": model_name,
                "perturbation": "clean",
                "requested_severity": 0.0,
                "realized_severity": 0.0,
                "seed": 0,
                "accuracy": clean_accuracy[model_name],
                "macro_f1": clean_macro_f1[model_name],
                "accuracy_retention": 1.0,
                "accuracy_drop": 0.0,
                "clean_accuracy": clean_accuracy[model_name],
                "clean_macro_f1": clean_macro_f1[model_name],
            })

        for perturbation in args.perturbations:
            correctness_by_model = {name: [] for name in all_model_names}
            for seed in args.seeds:
                corrupted, corruption_stats = perturb_texts_probabilistic(
                    texts=test_texts,
                    perturbation=perturbation,
                    severity=args.severity,
                    seed=seed,
                    return_stats=True,
                )

                embedding_start = time.perf_counter()
                corrupted_embeddings = encode_texts(
                    corrupted,
                    tokenizer,
                    encoder,
                    device,
                    args.batch_size,
                    args.max_length,
                )
                embedding_seconds = time.perf_counter() - embedding_start
                minilm_predict_start = time.perf_counter()
                predictions_by_model = {
                    TRANSFORMER_MODEL_NAME: np.asarray(
                        minilm_classifier.predict(corrupted_embeddings)
                    )
                }
                inference_seconds[TRANSFORMER_MODEL_NAME] += (
                    embedding_seconds + time.perf_counter() - minilm_predict_start
                )
                inference_examples[TRANSFORMER_MODEL_NAME] += len(corrupted)

                for model_name in CLASSICAL_MODELS:
                    start = time.perf_counter()
                    predictions_by_model[model_name] = np.asarray(
                        models[model_name].predict(corrupted)
                    )
                    inference_seconds[model_name] += time.perf_counter() - start
                    inference_examples[model_name] += len(corrupted)

                for model_name, predictions in predictions_by_model.items():
                    correctness_by_model[model_name].append(
                        predictions == test_labels
                    )
                    metrics = classification_metrics(test_labels, predictions)
                    accuracy = float(metrics["accuracy"])
                    raw_rows.append({
                        "dataset": dataset_name,
                        "model": model_name,
                        "perturbation": perturbation,
                        "requested_severity": args.severity,
                        "realized_severity": float(
                            corruption_stats["realized_severity"]
                        ),
                        "seed": seed,
                        "accuracy": accuracy,
                        "macro_f1": float(metrics["macro_f1"]),
                        "accuracy_retention": (
                            accuracy / clean_accuracy[model_name]
                            if clean_accuracy[model_name] > 0.0
                            else np.nan
                        ),
                        "accuracy_drop": clean_accuracy[model_name] - accuracy,
                        "clean_accuracy": clean_accuracy[model_name],
                        "clean_macro_f1": clean_macro_f1[model_name],
                    })

            for comparator in CLASSICAL_MODELS:
                difference = (
                    np.mean(
                        np.stack(
                            correctness_by_model[TRANSFORMER_MODEL_NAME], axis=0
                        ),
                        axis=0,
                    )
                    - np.mean(
                        np.stack(correctness_by_model[comparator], axis=0),
                        axis=0,
                    )
                )
                permutation = paired_sign_flip_permutation(
                    difference,
                    n_permutations=N_PERMUTATIONS,
                    seed=stable_permutation_seed(
                        dataset_name,
                        perturbation,
                        args.severity,
                        TRANSFORMER_MODEL_NAME,
                        comparator,
                    ),
                )
                permutation_rows.append({
                    "dataset": dataset_name,
                    "perturbation": perturbation,
                    "requested_severity": args.severity,
                    "comparison": f"minilm_minus_{comparator}",
                    **permutation,
                })

        for model_name, model in models.items():
            manifest = build_run_manifest(
                experiment_name="frozen_minilm_vs_tfidf_reliability",
                config={
                    "dataset": dataset_name,
                    "model": model_name,
                    "perturbations": args.perturbations,
                    "requested_severity": args.severity,
                    "perturbation_seeds": args.seeds,
                    "transformer_model": TRANSFORMER_MODEL,
                    "transformer_revision": TRANSFORMER_REVISION,
                    "transformer_fine_tuned": False,
                    "pooling": "attention-mask mean pooling",
                    "embedding_l2_normalized": True,
                    "max_length": args.max_length,
                    "batch_size": args.batch_size,
                    "device": device,
                },
                dataset=dataset.summary(),
                model_name=model_name,
                model=model,
                training_seconds=training_seconds[model_name],
                inference_seconds=inference_seconds[model_name],
                n_inference_examples=inference_examples[model_name],
                extra={
                    "encoder_load_seconds": encoder_load_seconds,
                    "encoder_parameter_count": encoder_parameter_count,
                    "embedding_dimension": embedding_dimension,
                    "encoder_revision": TRANSFORMER_REVISION,
                    "clean_accuracy": clean_accuracy[model_name],
                    "clean_macro_f1": clean_macro_f1[model_name],
                    **training_extra.get(model_name, {}),
                },
            )
            manifest_path = (
                args.output_dir / "manifests" / f"{dataset_name}_{model_name}.json"
            )
            write_run_manifest(manifest, manifest_path)
            manifest_paths.append(str(manifest_path))

    raw = pd.DataFrame(raw_rows)
    clean = pd.DataFrame(clean_rows)
    summary_rows = []
    for keys, group in raw[raw["perturbation"] != "clean"].groupby(
        ["dataset", "model", "perturbation", "requested_severity"],
        sort=True,
    ):
        accuracy_stats = mean_ci(group["accuracy"].to_numpy())
        retention_stats = mean_ci(group["accuracy_retention"].to_numpy())
        summary_rows.append({
            "dataset": keys[0],
            "model": keys[1],
            "perturbation": keys[2],
            "requested_severity": keys[3],
            "n_seeds": int(len(group)),
            "mean_realized_severity": float(group["realized_severity"].mean()),
            "mean_accuracy": accuracy_stats["mean"],
            "sd_accuracy": accuracy_stats["sd"],
            "accuracy_ci95_low": accuracy_stats["ci95_low"],
            "accuracy_ci95_high": accuracy_stats["ci95_high"],
            "mean_retention": retention_stats["mean"],
            "sd_retention": retention_stats["sd"],
            "retention_ci95_low": retention_stats["ci95_low"],
            "retention_ci95_high": retention_stats["ci95_high"],
        })
    summary = pd.DataFrame(summary_rows)

    paired_rows = []
    for (dataset_name, perturbation, severity), group in raw[
        raw["perturbation"] != "clean"
    ].groupby(["dataset", "perturbation", "requested_severity"], sort=True):
        for comparator in CLASSICAL_MODELS:
            for outcome in ("accuracy", "accuracy_retention"):
                pivot = group.pivot(index="seed", columns="model", values=outcome)
                difference = (
                    pivot[TRANSFORMER_MODEL_NAME] - pivot[comparator]
                ).to_numpy()
                result = summarize_difference(difference)
                paired_rows.append({
                    "dataset": dataset_name,
                    "perturbation": perturbation,
                    "requested_severity": severity,
                    "comparison": f"minilm_minus_{comparator}",
                    "outcome": outcome,
                    **result,
                })
    paired = pd.DataFrame(paired_rows)
    paired["p_holm"] = np.nan
    for _, indices in paired.groupby(["comparison", "outcome"]).groups.items():
        paired.loc[indices, "p_holm"] = holm_adjust(
            paired.loc[indices, "p_raw"].to_numpy()
        )

    permutation = pd.DataFrame(permutation_rows)
    permutation["p_holm"] = np.nan
    for _, indices in permutation.groupby("comparison").groups.items():
        permutation.loc[indices, "p_holm"] = holm_adjust(
            permutation.loc[indices, "p_raw"].to_numpy()
        )

    raw_path = args.output_dir / "minilm_paired_runs.csv"
    clean_path = args.output_dir / "minilm_clean_summary.csv"
    summary_path = args.output_dir / "minilm_condition_summary.csv"
    paired_path = args.output_dir / "minilm_paired_comparisons.csv"
    permutation_path = args.output_dir / "minilm_example_level_permutation.csv"
    raw.to_csv(raw_path, index=False)
    clean.to_csv(clean_path, index=False)
    summary.to_csv(summary_path, index=False)
    paired.to_csv(paired_path, index=False)
    permutation.to_csv(permutation_path, index=False)

    print(f"Raw paired runs: {raw_path}")
    print(f"Clean metrics: {clean_path}")
    print(f"Condition summary: {summary_path}")
    print(f"Paired comparisons: {paired_path}")
    print(f"Example-level permutation: {permutation_path}")
    print(f"Run manifests: {len(manifest_paths)}")
    return raw, clean, summary, paired, permutation


def main():
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
