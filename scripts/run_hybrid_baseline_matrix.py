"""Paired three-dataset evaluation of word, character and hybrid TF-IDF SVMs.

All model variants receive the exact same synthetic corrupted texts for each
dataset/perturbation/severity/seed condition. The primary comparison is the
hybrid word+character representation against its word-only and character-only
components.
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from reliabilitylab.data import available_datasets, load_intent_dataset
from reliabilitylab.metadata import build_run_manifest, write_run_manifest
from reliabilitylab.metrics import classification_metrics
from reliabilitylab.models import available_models, build_model
from reliabilitylab.perturbations import perturb_texts_probabilistic
from scripts.analyze_classifier_paired_statistics import (
    holm_adjust,
    summarize_difference,
)

DATASETS = ["banking77", "clinc150", "hwu64"]
MODELS = ["tfidf_svm", "char_tfidf_svm", "word_char_tfidf_svm"]
PERTURBATIONS = [
    "typo",
    "char_delete",
    "word_delete",
    "keyboard_neighbor",
    "char_repeat",
    "punctuation",
    "case",
]
SEEDS = [1, 7, 21, 42, 84, 123, 256, 512, 1024, 2026]
SEVERITIES = [0.20, 0.40]
N_PERMUTATIONS = 5000


def paired_sign_flip_permutation(values, n_permutations= N_PERMUTATIONS, seed=2026):
    """Two-sided paired sign-flip permutation test over independent examples."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Permutation values must be a finite one-dimensional array.")
    if len(values) < 2:
        raise ValueError("At least two paired examples are required.")
    observed = float(np.mean(values))
    nonzero = values[values != 0.0]
    if len(nonzero) == 0:
        return {
            "observed_difference": observed,
            "n_examples": len(values),
            "n_nonzero_pairs": 0,
            "n_permutations": n_permutations,
            "p_raw": 1.0,
        }
    rng = np.random.default_rng(seed)
    signs = rng.integers(
        0, 2, size=(n_permutations, len(nonzero)), dtype=np.int8
    ).astype(np.float32) * 2.0 - 1.0
    permuted = (signs * nonzero.astype(np.float32)).sum(axis=1) / len(values)
    p_value = (
        1 + int(np.count_nonzero(np.abs(permuted) >= abs(observed)))
    ) / (n_permutations + 1)
    return {
        "observed_difference": observed,
        "n_examples": len(values),
        "n_nonzero_pairs": len(nonzero),
        "n_permutations": n_permutations,
        "p_raw": float(p_value),
    }


def stable_permutation_seed(*parts):
    """Create a process-independent integer seed from condition identifiers."""
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run paired hybrid TF-IDF robustness experiments."
    )
    parser.add_argument("--datasets", nargs="+", choices=available_datasets(), default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=available_models(), default=MODELS)
    parser.add_argument("--perturbations", nargs="+", default=PERTURBATIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--severities", nargs="+", type=float, default=SEVERITIES)
    parser.add_argument("--output-dir", type=Path, default=Path("results/hybrid"))
    return parser.parse_args()


def mean_ci(values):
    """Return mean, sample SD and two-sided 95% t interval."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite observations are required.")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half_width = float(stats.t.ppf(0.975, df=len(values) - 1) * sd / np.sqrt(len(values)))
    return {
        "mean": mean,
        "sd": sd,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "n": len(values),
    }


def validate_args(args):
    if len(set(args.datasets)) != len(args.datasets):
        raise ValueError("Dataset names must be unique.")
    if len(set(args.models)) != len(args.models):
        raise ValueError("Model names must be unique.")
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        raise ValueError("Provide at least two unique perturbation seeds.")
    if len(set(args.severities)) != len(args.severities):
        raise ValueError("Severity values must be unique.")
    if any(not 0.0 < severity <= 1.0 for severity in args.severities):
        raise ValueError("Each severity must be greater than 0 and at most 1.")
    supported = set(PERTURBATIONS)
    unknown = sorted(set(args.perturbations) - supported)
    if unknown:
        raise ValueError(f"Unsupported perturbations: {unknown}")
    if len(set(args.perturbations)) != len(args.perturbations):
        raise ValueError("Perturbation names must be unique.")
    required_models = {"tfidf_svm", "char_tfidf_svm", "word_char_tfidf_svm"}
    if not required_models.issubset(args.models):
        raise ValueError(
            "Paired hybrid comparisons require tfidf_svm, char_tfidf_svm "
            "and word_char_tfidf_svm in --models."
        )


def run_experiment(args):
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = []
    manifest_paths = []
    permutation_rows = []

    for dataset_name in args.datasets:
        print(f"\n{'=' * 78}\nDATASET: {dataset_name}\n{'=' * 78}")
        dataset = load_intent_dataset(dataset_name)
        labels = np.asarray(dataset.test_labels)
        fitted = {}
        clean = {}
        timings = {}

        # Fit every representation on the identical training split.
        for model_name in args.models:
            model = build_model(model_name)
            start = time.perf_counter()
            model.fit(dataset.train_texts, dataset.train_labels)
            training_seconds = time.perf_counter() - start
            start = time.perf_counter()
            predictions = model.predict(dataset.test_texts)
            inference_seconds = time.perf_counter() - start
            metrics = classification_metrics(labels, predictions)
            fitted[model_name] = model
            clean[model_name] = {
                "accuracy": float(metrics["accuracy"]),
                "macro_f1": float(metrics["macro_f1"]),
            }
            timings[model_name] = {
                "training_seconds": training_seconds,
                "inference_seconds": inference_seconds,
                "inference_examples": len(dataset.test_texts),
            }
            raw_rows.append({
                "dataset": dataset_name,
                "model": model_name,
                "perturbation": "clean",
                "requested_severity": 0.0,
                "realized_severity": 0.0,
                "seed": -1,
                "accuracy": float(metrics["accuracy"]),
                "macro_f1": float(metrics["macro_f1"]),
                "accuracy_retention": 1.0,
                "accuracy_drop": 0.0,
                "clean_accuracy": float(metrics["accuracy"]),
                "clean_macro_f1": float(metrics["macro_f1"]),
            })
            print(
                f"  {model_name}: clean accuracy={metrics['accuracy']:.4f}; "
                f"train={training_seconds:.1f}s"
            )

        inference_totals = {name: 0.0 for name in args.models}
        inference_examples = {name: 0 for name in args.models}

        # Generate each corrupted test set once and share it across models.
        for perturbation in args.perturbations:
            for severity in args.severities:
                for seed in args.seeds:
                    corrupted, corruption_stats = perturb_texts_probabilistic(
                        texts=dataset.test_texts,
                        perturbation=perturbation,
                        severity=severity,
                        seed=seed,
                        return_stats=True,
                    )
                    condition_correctness = {}
                    for model_name, model in fitted.items():
                        start = time.perf_counter()
                        predictions = model.predict(corrupted)
                        elapsed = time.perf_counter() - start
                        inference_totals[model_name] += elapsed
                        inference_examples[model_name] += len(corrupted)
                        condition_correctness[model_name] = (
                            np.asarray(predictions) == labels
                        )
                        metrics = classification_metrics(labels, predictions)
                        accuracy = float(metrics["accuracy"])
                        clean_accuracy = clean[model_name]["accuracy"]
                        raw_rows.append({
                            "dataset": dataset_name,
                            "model": model_name,
                            "perturbation": perturbation,
                            "requested_severity": severity,
                            "realized_severity": float(
                                corruption_stats["realized_severity"]
                            ),
                            "seed": seed,
                            "accuracy": accuracy,
                            "macro_f1": float(metrics["macro_f1"]),
                            "accuracy_retention": (
                                accuracy / clean_accuracy
                                if clean_accuracy > 0 else np.nan
                            ),
                            "accuracy_drop": clean_accuracy - accuracy,
                            "clean_accuracy": clean_accuracy,
                            "clean_macro_f1": clean[model_name]["macro_f1"],
                        })
                    print(
                        f"  {perturbation:18s} severity={severity:.2f} seed={seed:4d} "
                        f"realized={corruption_stats['realized_severity']:.3f}"
                    )
                    if "correctness_by_condition" not in locals():
                        correctness_by_condition = {}
                    condition_key = (perturbation, severity)
                    correctness_by_condition.setdefault(condition_key, {}).setdefault(
                        model_name, []
                    )
                    for model_name, correct in condition_correctness.items():
                        correctness_by_condition[condition_key][model_name].append(
                            correct
                        )

                # Average each example's correctness across matched corruption
                # seeds before sign-flip permutation. This preserves the
                # example as the resampling unit and avoids treating repeated
                # corruption realizations of one example as independent.
                condition_key = (perturbation, severity)
                per_model = correctness_by_condition.pop(condition_key)
                mean_correctness = {
                    name: np.mean(np.stack(values, axis=0), axis=0)
                    for name, values in per_model.items()
                }
                hybrid_correct = mean_correctness["word_char_tfidf_svm"]
                for comparator in ("tfidf_svm", "char_tfidf_svm"):
                    difference = hybrid_correct - mean_correctness[comparator]
                    permutation = paired_sign_flip_permutation(
                        difference,
                        n_permutations=N_PERMUTATIONS,
                        seed=stable_permutation_seed(
                            dataset_name, perturbation, severity, comparator
                        ),
                    )
                    permutation_rows.append({
                        "dataset": dataset_name,
                        "perturbation": perturbation,
                        "requested_severity": severity,
                        "comparison": f"hybrid_minus_{comparator}",
                        **permutation,
                    })

        # One manifest per fitted model and dataset.
        for model_name, model in fitted.items():
            manifest = build_run_manifest(
                experiment_name="paired_hybrid_word_character_robustness",
                config={
                    "dataset": dataset_name,
                    "model": model_name,
                    "comparison_models": args.models,
                    "perturbations": args.perturbations,
                    "severities": args.severities,
                    "perturbation_seeds": args.seeds,
                    "paired_corruption_generation": True,
                    "training_split": "dataset train split",
                    "evaluation_split": "untouched dataset test split",
                },
                dataset=dataset.summary(),
                model_name=model_name,
                model=model,
                training_seconds=timings[model_name]["training_seconds"],
                inference_seconds=inference_totals[model_name],
                n_inference_examples=inference_examples[model_name],
                extra={
                    "clean_accuracy": clean[model_name]["accuracy"],
                    "clean_macro_f1": clean[model_name]["macro_f1"],
                    "test_examples": dataset.num_test,
                    "raw_results_path": str(
                        args.output_dir / "hybrid_paired_runs.csv"
                    ),
                },
            )
            manifest_path = (
                args.output_dir
                / "manifests"
                / f"{dataset_name}_{model_name}_extended_noise.json"
            )
            write_run_manifest(manifest, manifest_path)
            manifest_paths.append(str(manifest_path))

    raw = pd.DataFrame(raw_rows)
    raw_path = args.output_dir / "hybrid_paired_runs.csv"
    raw.to_csv(raw_path, index=False)

    perturbed = raw[raw["perturbation"] != "clean"].copy()
    summary_rows = []
    grouping = ["dataset", "model", "perturbation", "requested_severity"]
    for keys, group in perturbed.groupby(grouping, sort=True):
        dataset_name, model_name, perturbation, severity = keys
        accuracy = mean_ci(group["accuracy"])
        retention = mean_ci(group["accuracy_retention"])
        macro_f1 = mean_ci(group["macro_f1"])
        summary_rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "perturbation": perturbation,
            "requested_severity": severity,
            "mean_realized_severity": float(group["realized_severity"].mean()),
            "n_perturbation_seeds": accuracy["n"],
            "clean_accuracy": float(group["clean_accuracy"].iloc[0]),
            "mean_accuracy": accuracy["mean"],
            "accuracy_sd": accuracy["sd"],
            "accuracy_ci95_low": accuracy["ci95_low"],
            "accuracy_ci95_high": accuracy["ci95_high"],
            "mean_macro_f1": macro_f1["mean"],
            "macro_f1_sd": macro_f1["sd"],
            "mean_retention": retention["mean"],
            "retention_sd": retention["sd"],
            "retention_ci95_low": retention["ci95_low"],
            "retention_ci95_high": retention["ci95_high"],
        })
    summary = pd.DataFrame(summary_rows)
    summary_path = args.output_dir / "hybrid_paired_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Paired inference over matched perturbation seeds: hybrid vs each component.
    comparison_rows = []
    hybrid = perturbed[perturbed["model"] == "word_char_tfidf_svm"]
    for comparator in ("tfidf_svm", "char_tfidf_svm"):
        other = perturbed[perturbed["model"] == comparator]
        paired = hybrid.merge(
            other,
            on=["dataset", "perturbation", "requested_severity", "seed"],
            suffixes=("_hybrid", "_component"),
            validate="one_to_one",
        )
        for keys, group in paired.groupby(
            ["dataset", "perturbation", "requested_severity"], sort=True
        ):
            dataset_name, perturbation, severity = keys
            for metric in ("accuracy", "accuracy_retention"):
                difference = (
                    group[f"{metric}_hybrid"]
                    - group[f"{metric}_component"]
                )
                stats_row = summarize_difference(difference)
                comparison_rows.append({
                    "dataset": dataset_name,
                    "perturbation": perturbation,
                    "requested_severity": severity,
                    "comparison": f"hybrid_minus_{comparator}",
                    "outcome": metric,
                    "n_matched_seeds": stats_row["n"],
                    "mean_difference": stats_row["mean"],
                    "sd_difference": stats_row["sd"],
                    "ci95_low": stats_row["ci_low"],
                    "ci95_high": stats_row["ci_high"],
                    "p_raw": stats_row["p_raw"],
                })
    comparisons = pd.DataFrame(comparison_rows)
    comparisons["p_holm"] = np.nan
    for _, indices in comparisons.groupby(["comparison", "outcome"]).groups.items():
        comparisons.loc[indices, "p_holm"] = holm_adjust(
            comparisons.loc[indices, "p_raw"].to_numpy()
        )
    comparison_path = args.output_dir / "hybrid_paired_comparisons.csv"
    comparisons.to_csv(comparison_path, index=False)

    permutations = pd.DataFrame(permutation_rows)
    permutations["p_holm"] = np.nan
    for _, indices in permutations.groupby("comparison").groups.items():
        permutations.loc[indices, "p_holm"] = holm_adjust(
            permutations.loc[indices, "p_raw"].to_numpy()
        )
    permutation_path = args.output_dir / "hybrid_example_level_permutation.csv"
    permutations.to_csv(permutation_path, index=False)

    print(f"\nRaw paired runs: {raw_path}")
    print(f"Summary: {summary_path}")
    print(f"Paired model comparisons: {comparison_path}")
    print(f"Example-level permutation tests: {permutation_path}")
    print("Run manifests:")
    for path in manifest_paths:
        print(f"  {path}")
    return raw, summary, comparisons, permutations


def main():
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
