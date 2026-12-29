"""Evaluate calibrated probabilities under clean and corrupted test inputs.

Both classical classifiers are trained on the same stratified fit split and
calibrated on a disjoint hold-out split drawn only from the training data.
The test set is never used for fitting or calibration.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from reliabilitylab.data import (
    available_datasets,
    load_intent_dataset,
)
from reliabilitylab.metrics.calibration import calibration_metrics
from reliabilitylab.metadata import build_run_manifest, write_run_manifest
from reliabilitylab.models.registry import build_model
from reliabilitylab.perturbations import perturb_texts_probabilistic

MODELS = ["tfidf_logreg", "tfidf_svm"]
PERTURBATIONS = ["typo", "char_delete", "word_delete"]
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


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate TF-IDF classifiers on a training-only hold-out "
            "and evaluate probabilities on clean and corrupted test inputs."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=available_datasets(),
        default=available_datasets(),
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
        "--calibration-fraction",
        type=float,
        default=0.10,
        help="Fraction of training examples reserved for calibration.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=2026,
        help="Seed for the stratified fit/calibration split.",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=15,
        help="Number of equal-width bins for top-label ECE.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/calibration"),
        help="Directory for calibration summaries and probability archives.",
    )
    return parser.parse_args()


def validate_args(args):
    """Validate calibration experiment settings."""
    if not args.datasets:
        raise ValueError("Select at least one dataset.")
    if not 0.0 < args.calibration_fraction < 0.5:
        raise ValueError("--calibration-fraction must be between 0 and 0.5.")
    if not args.severities:
        raise ValueError("Select at least one severity.")
    if any(not 0.0 < value <= 1.0 for value in args.severities):
        raise ValueError("All severities must be greater than 0 and at most 1.")
    if args.n_bins < 1:
        raise ValueError("--n-bins must be at least 1.")


def fit_calibrated_model(dataset, model_name, calibration_fraction, split_seed):
    """Fit a base model and sigmoid calibrator using disjoint training subsets."""
    fit_texts, calibration_texts, fit_labels, calibration_labels = train_test_split(
        dataset.train_texts,
        np.asarray(dataset.train_labels),
        test_size=calibration_fraction,
        random_state=split_seed,
        stratify=dataset.train_labels,
    )

    base_model = build_model(model_name)
    base_model.fit(fit_texts, fit_labels)

    calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_model),
        method="sigmoid",
    )
    calibrated_model.fit(calibration_texts, calibration_labels)

    return calibrated_model, len(fit_texts), len(calibration_texts)


def evaluate_probabilities(
    *,
    dataset_name,
    model_name,
    condition,
    perturbation,
    requested_severity,
    realized_severity,
    seed,
    labels,
    probabilities,
    classes,
    n_bins,
):
    """Compute probability metrics for one test condition."""
    predictions = classes[np.argmax(probabilities, axis=1)]
    metrics = calibration_metrics(
        labels,
        probabilities,
        classes=classes,
        n_bins=n_bins,
    )
    metrics["macro_f1"] = float(
        f1_score(labels, predictions, average="macro")
    )
    return {
        "dataset": dataset_name,
        "model": model_name,
        "condition": condition,
        "perturbation": perturbation,
        "requested_severity": requested_severity,
        "realized_severity": realized_severity,
        "seed": seed,
        **metrics,
    }


def summarize_conditions(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate stochastic corruption-seed metrics by condition."""
    group_columns = [
        "dataset",
        "model",
        "condition",
        "perturbation",
        "requested_severity",
    ]
    metric_columns = [
        "accuracy",
        "macro_f1",
        "ece_top_label",
        "brier_multiclass",
        "nll",
        "mean_confidence",
        "mean_confidence_correct",
        "mean_confidence_incorrect",
        "realized_severity",
    ]

    aggregations = {"n_runs": ("seed", "count")}
    for column in metric_columns:
        aggregations[f"{column}_mean"] = (column, "mean")
        aggregations[f"{column}_sd"] = (column, "std")

    return (
        results.groupby(group_columns, dropna=False, as_index=False)
        .agg(**aggregations)
    )


def main():
    """Run calibration and corruption evaluation."""
    args = parse_args()
    validate_args(args)

    probability_dir = args.output_dir / "probabilities"
    probability_dir.mkdir(parents=True, exist_ok=True)

    result_rows = []
    run_manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_method": "sigmoid",
        "calibration_estimator": "sklearn.calibration.CalibratedClassifierCV",
        "base_estimator_frozen_before_calibration": True,
        "test_split_used_for_fitting_or_calibration": False,
        "calibration_fraction_of_training_split": args.calibration_fraction,
        "fit_calibration_split_seed": args.split_seed,
        "ece": "top-label, equal-width bins",
        "ece_bins": args.n_bins,
        "models": MODELS,
        "perturbations": PERTURBATIONS,
        "perturbation_seeds": PERTURBATION_SEEDS,
        "severities": args.severities,
        "datasets": {},
    }

    for dataset_name in args.datasets:
        print(f"\nDATASET: {dataset_name.upper()}")
        dataset = load_intent_dataset(dataset_name)
        labels = np.asarray(dataset.test_labels)
        dataset_manifest = {
            "n_train_total": len(dataset.train_texts),
            "n_test": len(dataset.test_texts),
            "n_classes": dataset.num_labels,
            "models": {},
        }

        for model_name in MODELS:
            print(f"  Calibrating {model_name}...")
            calibrated_model, n_fit, n_calibration = fit_calibrated_model(
                dataset,
                model_name,
                args.calibration_fraction,
                args.split_seed,
            )
            classes = np.asarray(calibrated_model.classes_)
            archive = {
                "y_true": labels,
                "classes": classes,
            }

            clean_probabilities = calibrated_model.predict_proba(
                dataset.test_texts
            ).astype(np.float32)
            archive["clean_probabilities"] = clean_probabilities

            result_rows.append(
                evaluate_probabilities(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    condition="clean",
                    perturbation="clean",
                    requested_severity=0.0,
                    realized_severity=0.0,
                    seed=0,
                    labels=labels,
                    probabilities=clean_probabilities,
                    classes=classes,
                    n_bins=args.n_bins,
                )
            )

            for severity in args.severities:
                for perturbation in PERTURBATIONS:
                    for seed in PERTURBATION_SEEDS:
                        perturbed_texts, stats = perturb_texts_probabilistic(
                            texts=dataset.test_texts,
                            perturbation=perturbation,
                            severity=severity,
                            seed=seed,
                            return_stats=True,
                        )
                        probabilities = calibrated_model.predict_proba(
                            perturbed_texts
                        ).astype(np.float32)
                        archive[
                            f"{perturbation}_severity_{severity:.2f}_seed_{seed}_probabilities"
                        ] = probabilities

                        result_rows.append(
                            evaluate_probabilities(
                                dataset_name=dataset_name,
                                model_name=model_name,
                                condition="perturbed",
                                perturbation=perturbation,
                                requested_severity=severity,
                                realized_severity=float(
                                    stats["realized_severity"]
                                ),
                                seed=seed,
                                labels=labels,
                                probabilities=probabilities,
                                classes=classes,
                                n_bins=args.n_bins,
                            )
                        )

            archive_path = probability_dir / f"{dataset_name}_{model_name}.npz"
            np.savez_compressed(archive_path, **archive)
            dataset_manifest["models"][model_name] = {
                "n_fit_examples": n_fit,
                "n_calibration_examples": n_calibration,
                "calibration_method": "sigmoid",
                "probability_archive": str(archive_path),
            }
            print(f"    Saved probability archive: {archive_path}")

        run_manifest["datasets"][dataset_name] = dataset_manifest

    results = pd.DataFrame(result_rows)
    aggregate = summarize_conditions(results)

    results_path = args.output_dir / "calibration_per_run.csv"
    aggregate_path = args.output_dir / "calibration_condition_summary.csv"
    manifest_path = args.output_dir / "calibration_run_manifest.json"

    results.to_csv(results_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    environment_manifest = build_run_manifest(
        experiment_name="tfidf_classifier_calibration_under_corruption",
        config={
            "datasets": args.datasets,
            "models": MODELS,
            "calibration_method": "sigmoid",
            "calibration_fraction": args.calibration_fraction,
            "split_seed": args.split_seed,
            "severities": args.severities,
            "perturbations": PERTURBATIONS,
            "perturbation_seeds": PERTURBATION_SEEDS,
            "ece": "top-label equal-width",
            "ece_bins": args.n_bins,
            "test_used_for_calibration": False,
        },
        dataset={"datasets": args.datasets},
        model_name="tfidf_logreg_and_tfidf_svm",
        extra={
            "per_run_results_path": str(results_path),
            "condition_summary_path": str(aggregate_path),
            "probability_archives": [
                str(probability_dir / f"{dataset}_{model}.npz")
                for dataset in args.datasets
                for model in MODELS
            ],
        },
    )
    run_manifest["environment"] = environment_manifest
    write_run_manifest(run_manifest, manifest_path)

    print(f"\nPer-run calibration metrics: {results_path}")
    print(f"Condition summary: {aggregate_path}")
    print(f"Run manifest: {manifest_path}")


if __name__ == "__main__":
    main()
