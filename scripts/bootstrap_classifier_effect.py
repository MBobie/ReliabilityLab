"""Paired example-level bootstrap for Logistic Regression versus Linear SVM.

The two classifiers use the same word TF-IDF representation. Each test example
is the resampling unit; correctness is averaged across the matched corruption
seeds before bootstrap resampling. Raw per-example predictions are retained so
the analysis can be independently audited.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from reliabilitylab.data import (
    available_datasets,
    load_intent_dataset,
)
from reliabilitylab.metrics.bootstrap import (
    paired_example_bootstrap,
)
from reliabilitylab.metadata import build_run_manifest, write_run_manifest
from reliabilitylab.metrics.inference import (
    holm_adjust,
    paired_sign_flip_permutation,
    stable_permutation_seed,
)
from reliabilitylab.models.registry import (
    build_model,
)
from reliabilitylab.perturbations import (
    perturb_texts_probabilistic,
)

DATASETS = available_datasets()
PERTURBATIONS = [
    "typo",
    "char_delete",
    "word_delete",
]
PERTURBATION_SEEDS = [
    1,
    7,
    21,
    42,
    84,
    123,
    256,
    512,
    1024,
    2026,
]
LR_MODEL = "tfidf_logreg"
SVM_MODEL = "tfidf_svm"
N_PERMUTATIONS = 5000


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run paired example-level bootstrap for "
            "word TF-IDF Logistic Regression versus Linear SVM."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=DATASETS,
        help="Datasets to evaluate. Default: all registered datasets.",
    )
    parser.add_argument(
        "--severities",
        nargs="+",
        type=float,
        default=[0.20, 0.40],
        help="Requested corruption severities. Default: 0.20 0.40.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=5000,
        help="Number of paired example bootstrap resamples.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=2026,
        help="Base random seed for bootstrap resampling.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/bootstrap"),
        help="Directory for bootstrap summaries and example scores.",
    )
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=Path("results/predictions"),
        help="Directory for compressed per-example prediction exports.",
    )
    return parser.parse_args()


def validate_args(args) -> None:
    """Validate experiment settings."""
    if not args.datasets:
        raise ValueError("Select at least one dataset.")
    if len(set(args.datasets)) != len(args.datasets):
        raise ValueError("Dataset names must not be repeated.")
    if not args.severities:
        raise ValueError("Select at least one severity.")
    if any(not 0.0 < value <= 1.0 for value in args.severities):
        raise ValueError("All severities must be greater than 0 and at most 1.")
    if len(set(args.severities)) != len(args.severities):
        raise ValueError("Severity values must not be repeated.")
    if args.n_bootstrap < 1:
        raise ValueError("--n-bootstrap must be at least 1.")


def correctness(labels, predictions) -> np.ndarray:
    """Return per-example binary correctness."""
    labels_array = np.asarray(labels)
    predictions_array = np.asarray(predictions)
    if labels_array.shape != predictions_array.shape:
        raise ValueError("Labels and predictions must have the same shape.")
    return (predictions_array == labels_array).astype(float)


def prediction_frame(
    *,
    dataset_name: str,
    model_name: str,
    labels: np.ndarray,
    predictions: np.ndarray,
    perturbation: str,
    requested_severity: float,
    realized_severity: float,
    seed: int,
) -> pd.DataFrame:
    """Build an auditable long-form per-example prediction table."""
    return pd.DataFrame(
        {
            "dataset": dataset_name,
            "model": model_name,
            "condition": "clean" if perturbation == "clean" else "perturbed",
            "perturbation": perturbation,
            "requested_severity": requested_severity,
            "realized_severity": realized_severity,
            "seed": seed,
            "example_id": np.arange(labels.size),
            "y_true": labels,
            "y_pred": predictions,
            "correct": (predictions == labels).astype(np.int8),
        }
    )


def train_models(dataset):
    """Fit both word TF-IDF classifiers on the same training examples."""
    models = {
        LR_MODEL: build_model(LR_MODEL),
        SVM_MODEL: build_model(SVM_MODEL),
    }
    for model_name, model in models.items():
        print(f"Training {model_name}...")
        model.fit(dataset.train_texts, dataset.train_labels)
    return models


def evaluate_condition(
    *,
    dataset_name: str,
    dataset,
    models: dict,
    clean_correct: dict[str, np.ndarray],
    severity: float,
    perturbation: str,
    n_bootstrap: int,
    bootstrap_seed: int,
):
    """Evaluate a condition, save raw predictions, and bootstrap over examples."""
    labels = np.asarray(dataset.test_labels)
    seed_correctness = {
        LR_MODEL: [],
        SVM_MODEL: [],
    }
    realized_severities = []
    prediction_frames = []

    for run_number, seed in enumerate(PERTURBATION_SEEDS, start=1):
        perturbed_texts, stats = perturb_texts_probabilistic(
            texts=dataset.test_texts,
            perturbation=perturbation,
            severity=severity,
            seed=seed,
            return_stats=True,
        )
        realized_severities.append(stats["realized_severity"])

        for model_name, model in models.items():
            predictions = np.asarray(model.predict(perturbed_texts))
            seed_correct = correctness(labels, predictions)
            seed_correctness[model_name].append(seed_correct)
            prediction_frames.append(
                prediction_frame(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    labels=labels,
                    predictions=predictions,
                    perturbation=perturbation,
                    requested_severity=severity,
                    realized_severity=float(stats["realized_severity"]),
                    seed=seed,
                )
            )

        print(
            f"  {dataset_name}/{perturbation}/{severity:.0%} "
            f"run {run_number:02d}/{len(PERTURBATION_SEEDS)} "
            f"(seed={seed}, realized={stats['realized_severity']:.2%})"
        )

    lr_example_score = np.vstack(seed_correctness[LR_MODEL]).mean(axis=0)
    svm_example_score = np.vstack(seed_correctness[SVM_MODEL]).mean(axis=0)

    example_level_permutation = paired_sign_flip_permutation(
        svm_example_score - lr_example_score,
        n_permutations=N_PERMUTATIONS,
        seed=stable_permutation_seed(
            dataset_name,
            perturbation,
            severity,
            "svm_minus_lr",
            bootstrap_seed,
        ),
    )

    bootstrap = paired_example_bootstrap(
        clean_a=clean_correct[LR_MODEL],
        clean_b=clean_correct[SVM_MODEL],
        perturbed_a=lr_example_score,
        perturbed_b=svm_example_score,
        n_resamples=n_bootstrap,
        confidence=0.95,
        seed=bootstrap_seed,
    )

    summary_row = {
        "dataset": dataset_name,
        "perturbation": perturbation,
        "requested_severity": severity,
        "mean_realized_severity": float(np.mean(realized_severities)),
        "n_examples": bootstrap["n_examples"],
        "n_perturbation_seeds": len(PERTURBATION_SEEDS),
        "n_bootstrap": bootstrap["n_resamples"],
        "lr_clean_accuracy": bootstrap["clean_a"],
        "svm_clean_accuracy": bootstrap["clean_b"],
        "clean_accuracy_difference_svm_minus_lr": bootstrap["clean_difference"],
        "lr_mean_perturbed_accuracy": bootstrap["perturbed_a"],
        "svm_mean_perturbed_accuracy": bootstrap["perturbed_b"],
        "perturbed_accuracy_difference_svm_minus_lr": bootstrap["perturbed_difference"],
        "perturbed_accuracy_ci_lower": bootstrap["perturbed_difference_ci_lower"],
        "perturbed_accuracy_ci_upper": bootstrap["perturbed_difference_ci_upper"],
        "lr_retention": bootstrap["retention_a"],
        "svm_retention": bootstrap["retention_b"],
        "retention_difference_svm_minus_lr": bootstrap["retention_difference"],
        "retention_ci_lower": bootstrap["retention_difference_ci_lower"],
        "retention_ci_upper": bootstrap["retention_difference_ci_upper"],
        "bootstrap_fraction_accuracy_difference_gt_zero": (
            bootstrap["bootstrap_fraction_accuracy_difference_gt_zero"]
        ),
        "bootstrap_fraction_retention_difference_gt_zero": (
            bootstrap["bootstrap_fraction_retention_difference_gt_zero"]
        ),
        "example_level_permutation_mean_difference": (
            example_level_permutation["observed_difference"]
        ),
        "example_level_permutation_n_nonzero_pairs": (
            example_level_permutation["n_nonzero_pairs"]
        ),
        "example_level_permutation_n_permutations": (
            example_level_permutation["n_permutations"]
        ),
        "example_level_permutation_p_raw": (
            example_level_permutation["p_raw"]
        ),
    }

    example_scores = pd.DataFrame(
        {
            "dataset": dataset_name,
            "perturbation": perturbation,
            "requested_severity": severity,
            "example_id": np.arange(labels.size),
            "y_true": labels,
            "lr_clean_correct": clean_correct[LR_MODEL],
            "svm_clean_correct": clean_correct[SVM_MODEL],
            "lr_seed_averaged_correctness": lr_example_score,
            "svm_seed_averaged_correctness": svm_example_score,
            "seed_averaged_correctness_difference_svm_minus_lr": (
                svm_example_score - lr_example_score
            ),
        }
    )

    return summary_row, example_scores, prediction_frames


def main():
    """Run paired LR-versus-SVM example-level bootstrap analyses."""
    args = parse_args()
    validate_args(args)
    run_start = time.perf_counter()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.prediction_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    example_frames = []
    condition_index = 0

    print("=" * 92)
    print("ReliabilityLab — LR versus SVM example-level paired bootstrap")
    print(f"Datasets: {', '.join(args.datasets)}")
    print(f"Severities: {', '.join(f'{value:.0%}' for value in args.severities)}")
    print(f"Perturbation seeds: {len(PERTURBATION_SEEDS)}")
    print(f"Bootstrap resamples: {args.n_bootstrap:,}")
    print("=" * 92)

    for dataset_name in args.datasets:
        print(f"\nDATASET: {dataset_name.upper()}")
        dataset = load_intent_dataset(dataset_name)
        labels = np.asarray(dataset.test_labels)
        models = train_models(dataset)

        clean_correct = {}
        raw_frames = []
        for model_name, model in models.items():
            clean_predictions = np.asarray(model.predict(dataset.test_texts))
            clean_correct[model_name] = correctness(labels, clean_predictions)
            raw_frames.append(
                prediction_frame(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    labels=labels,
                    predictions=clean_predictions,
                    perturbation="clean",
                    requested_severity=0.0,
                    realized_severity=0.0,
                    seed=0,
                )
            )
            print(
                f"  {model_name} clean accuracy: "
                f"{clean_correct[model_name].mean():.2%}"
            )

        for severity in args.severities:
            for perturbation in PERTURBATIONS:
                (
                    summary_row,
                    example_scores,
                    condition_predictions,
                ) = evaluate_condition(
                    dataset_name=dataset_name,
                    dataset=dataset,
                    models=models,
                    clean_correct=clean_correct,
                    severity=severity,
                    perturbation=perturbation,
                    n_bootstrap=args.n_bootstrap,
                    bootstrap_seed=args.bootstrap_seed + condition_index,
                )
                summary_rows.append(summary_row)
                example_frames.append(example_scores)
                raw_frames.extend(condition_predictions)
                condition_index += 1

        prediction_path = (
            args.prediction_dir
            / f"classifier_example_predictions_{dataset_name}.csv.gz"
        )
        pd.concat(raw_frames, ignore_index=True).to_csv(
            prediction_path,
            index=False,
            compression="gzip",
        )
        print(f"Saved raw per-example predictions: {prediction_path}")

    summary = pd.DataFrame(summary_rows)
    summary["example_level_permutation_p_holm"] = holm_adjust(
        summary["example_level_permutation_p_raw"].to_numpy()
    )
    example_results = pd.concat(example_frames, ignore_index=True)

    summary_path = args.output_dir / "classifier_example_bootstrap_summary.csv"
    example_path = args.output_dir / "classifier_example_scores.csv"

    summary.to_csv(summary_path, index=False)
    example_results.to_csv(example_path, index=False)

    print("\nPAIRED EXAMPLE-LEVEL BOOTSTRAP — SVM MINUS LR")
    display = summary.copy()
    for column in [
        "lr_mean_perturbed_accuracy",
        "svm_mean_perturbed_accuracy",
        "perturbed_accuracy_difference_svm_minus_lr",
        "perturbed_accuracy_ci_lower",
        "perturbed_accuracy_ci_upper",
        "lr_retention",
        "svm_retention",
        "retention_difference_svm_minus_lr",
        "retention_ci_lower",
        "retention_ci_upper",
    ]:
        display[column] *= 100
    print(
        display[
            [
                "dataset",
                "perturbation",
                "requested_severity",
                "perturbed_accuracy_difference_svm_minus_lr",
                "perturbed_accuracy_ci_lower",
                "perturbed_accuracy_ci_upper",
                "retention_difference_svm_minus_lr",
                "retention_ci_lower",
                "retention_ci_upper",
            ]
        ].to_string(index=False)
    )
    print(f"\nSummary saved: {summary_path}")
    print(f"Per-example scores saved: {example_path}")

    manifest = build_run_manifest(
        experiment_name="tfidf_classifier_example_level_paired_bootstrap",
        config={
            "datasets": args.datasets,
            "models": [LR_MODEL, SVM_MODEL],
            "representation": "word TF-IDF",
            "perturbations": PERTURBATIONS,
            "requested_severities": args.severities,
            "perturbation_seeds": PERTURBATION_SEEDS,
            "bootstrap_resamples": args.n_bootstrap,
            "bootstrap_seed": args.bootstrap_seed,
            "example_level_permutation": "paired sign-flip over test examples",
            "example_level_permutation_resamples": N_PERMUTATIONS,
            "example_level_permutation_holm_family": (
                "all dataset × perturbation × severity conditions"
            ),
            "resampling_unit": "test example",
            "perturbed_correctness": "mean across matched perturbation seeds",
            "confidence_level": 0.95,
        },
        dataset={"datasets": args.datasets},
        model_name=f"{LR_MODEL}_versus_{SVM_MODEL}",
        extra={
            "total_wall_seconds": time.perf_counter() - run_start,
            "summary_path": str(summary_path),
            "example_scores_path": str(example_path),
            "raw_prediction_files": [
                str(args.prediction_dir / f"classifier_example_predictions_{name}.csv.gz")
                for name in args.datasets
            ],
        },
    )
    manifest_path = args.output_dir / "classifier_example_bootstrap_manifest.json"
    write_run_manifest(manifest, manifest_path)
    print(f"Run manifest saved: {manifest_path}")


if __name__ == "__main__":
    main()
