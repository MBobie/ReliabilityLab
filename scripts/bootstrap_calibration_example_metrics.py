#!/usr/bin/env python3
"""Paired example-level bootstrap for calibration metrics from saved probabilities.

Expected inputs are the six NPZ archives produced by scripts/evaluate_calibration.py:
  {dataset}_tfidf_logreg.npz
  {dataset}_tfidf_svm.npz

For corrupted conditions, the same test-example indices are resampled for both
classifiers and across all matched perturbation seeds. Metrics are calculated
within each seed and then averaged over seeds. Intervals are conditional on
the fitted models, calibration split and selected perturbation seeds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - optional acceleration
    NUMBA_AVAILABLE = False

DATASETS = ("banking77", "clinc150", "hwu64")
MODELS = ("tfidf_logreg", "tfidf_svm")
PERTURBATIONS = ("typo", "char_delete", "word_delete")
DEFAULT_SEEDS = (1, 7, 21, 42, 84, 123, 256, 512, 1024, 2026)
METRIC_NAMES = ("ece", "brier", "nll", "mean_confidence_incorrect")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/calibration/probabilities"),
        help="Directory containing the six saved probability NPZ archives.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/calibration/calibration_example_bootstrap.csv"),
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--perturbations",
        nargs="+",
        choices=PERTURBATIONS,
        default=list(PERTURBATIONS),
    )
    parser.add_argument("--severities", nargs="+", type=float, default=[0.20, 0.40])
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=20261229)
    return parser.parse_args()


def prepare_seed_metrics(
    probabilities: np.ndarray, y_true: np.ndarray, classes: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Precompute per-example vectors for one classifier/condition/seed."""
    predictions = classes[np.argmax(probabilities, axis=1)]
    confidence = np.max(probabilities, axis=1).astype(np.float64)
    correct = (predictions == y_true).astype(np.float64)

    class_to_index = {str(label): i for i, label in enumerate(classes.tolist())}
    try:
        true_indices = np.asarray(
            [class_to_index[str(label)] for label in y_true], dtype=np.int64
        )
    except KeyError as exc:
        raise ValueError(f"y_true label {exc.args[0]!r} is missing from classes.") from exc

    true_probability = probabilities[np.arange(len(y_true)), true_indices]
    nll = -np.log(np.clip(true_probability, 1e-12, 1.0))
    one_hot = np.zeros_like(probabilities, dtype=np.float32)
    one_hot[np.arange(len(y_true)), true_indices] = 1.0
    brier = np.square(probabilities - one_hot).sum(axis=1).astype(np.float64)
    wrong = 1.0 - correct
    return confidence, correct, brier, nll, wrong


def metrics_for_indices(
    seed_metrics: tuple[np.ndarray, ...], indices: np.ndarray
) -> np.ndarray:
    """Return ECE, Brier, NLL and mean confidence on incorrect predictions."""
    confidence, correct, brier, nll, wrong = seed_metrics
    sampled_confidence = confidence[indices]
    sampled_correct = correct[indices]
    sampled_wrong = wrong[indices]

    bins = np.minimum((sampled_confidence * 15).astype(np.int16), 14)
    counts = np.bincount(bins, minlength=15)
    confidence_sums = np.bincount(bins, weights=sampled_confidence, minlength=15)
    accuracy_sums = np.bincount(bins, weights=sampled_correct, minlength=15)
    occupied = counts > 0
    ece = np.sum(
        (counts[occupied] / len(indices))
        * np.abs(
            confidence_sums[occupied] / counts[occupied]
            - accuracy_sums[occupied] / counts[occupied]
        )
    )
    incorrect_confidence = (
        np.sum(sampled_confidence * sampled_wrong) / np.sum(sampled_wrong)
        if np.sum(sampled_wrong) > 0
        else np.nan
    )
    return np.asarray(
        [
            ece,
            np.mean(brier[indices]),
            np.mean(nll[indices]),
            incorrect_confidence,
        ],
        dtype=np.float64,
    )


def bootstrap_batch(
    confidence: np.ndarray,
    correct: np.ndarray,
    brier: np.ndarray,
    nll: np.ndarray,
    wrong: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Bootstrap both models with shared example indices; output B x model x metric."""
    if NUMBA_AVAILABLE:
        return _bootstrap_batch_numba(
            confidence, correct, brier, nll, wrong, indices
        )

    n_replicates = indices.shape[0]
    output = np.empty((n_replicates, 2, len(METRIC_NAMES)), dtype=np.float64)
    for replicate in range(n_replicates):
        sample = indices[replicate]
        for model_index in range(2):
            seed_values = []
            for seed_index in range(confidence.shape[1]):
                seed_values.append(
                    metrics_for_indices(
                        (
                            confidence[model_index, seed_index],
                            correct[model_index, seed_index],
                            brier[model_index, seed_index],
                            nll[model_index, seed_index],
                            wrong[model_index, seed_index],
                        ),
                        sample,
                    )
                )
            output[replicate, model_index] = np.nanmean(seed_values, axis=0)
    return output


if NUMBA_AVAILABLE:

    @njit(parallel=True)
    def _bootstrap_batch_numba(confidence, correct, brier, nll, wrong, indices):
        n_replicates, n_examples = indices.shape
        n_models, n_seeds, _ = confidence.shape
        output = np.empty((n_replicates, n_models, 4), dtype=np.float64)

        for replicate in prange(n_replicates):
            for model in range(n_models):
                metric_sum = np.zeros(4, dtype=np.float64)
                valid_incorrect_seed_count = 0

                for seed in range(n_seeds):
                    counts = np.zeros(15, dtype=np.int64)
                    confidence_sums = np.zeros(15, dtype=np.float64)
                    accuracy_sums = np.zeros(15, dtype=np.float64)
                    brier_sum = 0.0
                    nll_sum = 0.0
                    incorrect_confidence_sum = 0.0
                    incorrect_count = 0.0

                    for position in range(n_examples):
                        example = indices[replicate, position]
                        conf = confidence[model, seed, example]
                        accuracy = correct[model, seed, example]
                        is_wrong = wrong[model, seed, example]
                        bin_index = int(conf * 15.0)
                        if bin_index > 14:
                            bin_index = 14
                        counts[bin_index] += 1
                        confidence_sums[bin_index] += conf
                        accuracy_sums[bin_index] += accuracy
                        brier_sum += brier[model, seed, example]
                        nll_sum += nll[model, seed, example]
                        incorrect_confidence_sum += conf * is_wrong
                        incorrect_count += is_wrong

                    ece = 0.0
                    for bin_index in range(15):
                        if counts[bin_index] > 0:
                            ece += (counts[bin_index] / n_examples) * abs(
                                confidence_sums[bin_index] / counts[bin_index]
                                - accuracy_sums[bin_index] / counts[bin_index]
                            )

                    metric_sum[0] += ece
                    metric_sum[1] += brier_sum / n_examples
                    metric_sum[2] += nll_sum / n_examples
                    if incorrect_count > 0:
                        metric_sum[3] += incorrect_confidence_sum / incorrect_count
                        valid_incorrect_seed_count += 1

                for metric_index in range(3):
                    output[replicate, model, metric_index] = (
                        metric_sum[metric_index] / n_seeds
                    )
                output[replicate, model, 3] = (
                    metric_sum[3] / valid_incorrect_seed_count
                    if valid_incorrect_seed_count > 0
                    else np.nan
                )
        return output


def load_condition_metrics(
    archives: dict[str, np.lib.npyio.NpzFile],
    condition: str,
    perturbation: str,
    severity: float,
    seeds: list[int],
    y_true: np.ndarray,
    classes: np.ndarray,
) -> tuple[np.ndarray, ...]:
    model_metrics = []
    for model in MODELS:
        archive = archives[model]
        if condition == "clean":
            keys = ["clean_probabilities"]
        else:
            keys = [
                f"{perturbation}_severity_{severity:.2f}_seed_{seed}_probabilities"
                for seed in seeds
            ]
        missing = [key for key in keys if key not in archive.files]
        if missing:
            raise KeyError(f"Missing arrays in {model} archive: {missing}")
        model_metrics.append(
            [prepare_seed_metrics(archive[key], y_true, classes) for key in keys]
        )

    arrays = []
    for metric_index in range(5):
        arrays.append(
            np.stack(
                [
                    np.stack([seed_metrics[metric_index] for seed_metrics in model])
                    for model in model_metrics
                ]
            )
        )
    return tuple(arrays)


def run(args: argparse.Namespace) -> pd.DataFrame:
    if args.n_bootstrap < 100 or args.batch_size < 1:
        raise ValueError("Use at least 100 bootstrap replicates and a positive batch size.")
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        raise ValueError("Perturbation seeds must be unique and contain at least two values.")
    if any(not 0.0 < severity < 1.0 for severity in args.severities):
        raise ValueError("Severities must lie strictly between zero and one.")

    rng = np.random.default_rng(args.random_state)
    rows: list[dict[str, object]] = []

    for dataset in args.datasets:
        archives = {
            model: np.load(args.input_dir / f"{dataset}_{model}.npz")
            for model in MODELS
        }
        try:
            y_true = archives["tfidf_logreg"]["y_true"]
            classes = archives["tfidf_logreg"]["classes"]
            for model in MODELS:
                if not np.array_equal(archives[model]["y_true"], y_true):
                    raise ValueError(f"Mismatched y_true arrays for {dataset}/{model}.")
                if not np.array_equal(archives[model]["classes"], classes):
                    raise ValueError(f"Mismatched classes arrays for {dataset}/{model}.")

            n_examples = len(y_true)
            conditions = [("clean", "clean", 0.0)]
            conditions.extend(
                (perturbation, perturbation, severity)
                for perturbation in args.perturbations
                for severity in args.severities
            )

            for condition, perturbation, severity in conditions:
                confidence, correct, brier, nll, wrong = load_condition_metrics(
                    archives,
                    condition,
                    perturbation,
                    severity,
                    args.seeds,
                    y_true,
                    classes,
                )
                all_indices = np.arange(n_examples, dtype=np.int32).reshape(1, -1)
                point = bootstrap_batch(
                    confidence, correct, brier, nll, wrong, all_indices
                )[0]

                bootstrap = np.empty(
                    (args.n_bootstrap, 2, len(METRIC_NAMES)), dtype=np.float64
                )
                for start in range(0, args.n_bootstrap, args.batch_size):
                    end = min(start + args.batch_size, args.n_bootstrap)
                    indices = rng.integers(
                        0, n_examples, size=(end - start, n_examples), dtype=np.int32
                    )
                    bootstrap[start:end] = bootstrap_batch(
                        confidence, correct, brier, nll, wrong, indices
                    )

                delta = bootstrap[:, 1, :] - bootstrap[:, 0, :]
                point_delta = point[1, :] - point[0, :]
                for metric_index, metric_name in enumerate(METRIC_NAMES):
                    rows.append(
                        {
                            "dataset": dataset,
                            "condition": condition,
                            "perturbation": perturbation,
                            "requested_severity": severity,
                            "metric": metric_name,
                            "logreg_estimate": point[0, metric_index],
                            "logreg_ci95_low": np.nanpercentile(
                                bootstrap[:, 0, metric_index], 2.5
                            ),
                            "logreg_ci95_high": np.nanpercentile(
                                bootstrap[:, 0, metric_index], 97.5
                            ),
                            "svm_estimate": point[1, metric_index],
                            "svm_ci95_low": np.nanpercentile(
                                bootstrap[:, 1, metric_index], 2.5
                            ),
                            "svm_ci95_high": np.nanpercentile(
                                bootstrap[:, 1, metric_index], 97.5
                            ),
                            "svm_minus_logreg": point_delta[metric_index],
                            "delta_ci95_low": np.nanpercentile(
                                delta[:, metric_index], 2.5
                            ),
                            "delta_ci95_high": np.nanpercentile(
                                delta[:, metric_index], 97.5
                            ),
                            "bootstrap_replicates": args.n_bootstrap,
                            "n_examples": n_examples,
                            "n_perturbation_seeds": confidence.shape[1],
                            "probability_aggregation": (
                                "mean of per-seed metric estimates; bootstrap resamples "
                                "examples with matched seed indices"
                            ),
                        }
                    )
                print(f"Completed {dataset}/{condition} severity={severity:.2f}")
        finally:
            for archive in archives.values():
                archive.close()

    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(
        f"Wrote {len(result)} metric rows to {args.output} "
        f"(Numba acceleration: {'on' if NUMBA_AVAILABLE else 'off'})"
    )
    return result


if __name__ == "__main__":
    run(parse_args())
