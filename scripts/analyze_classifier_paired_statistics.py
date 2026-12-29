"""Holm-corrected paired inference for the LR-versus-SVM comparison.

The unit of pairing is the matched perturbation seed. These intervals and tests
therefore quantify variation across stochastic corruption realizations on the
fixed test sets; they do not quantify test-example or training-run uncertainty.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from reliabilitylab.metadata import build_run_manifest, write_run_manifest

INPUT_PATH = Path("results/comparison/tfidf_classifier_paired_runs.csv")
OUTPUT_PATH = Path("results/comparison/tfidf_classifier_inference_summary.csv")
DATASET_ORDER = ["banking77", "clinc150", "hwu64"]
PERTURBATION_ORDER = ["typo", "char_delete", "word_delete"]
EXPECTED_SEEDS = 10
CONFIDENCE = 0.95


def holm_adjust(p_values):
    """Return Holm step-down adjusted p-values in their original order."""
    p_values = np.asarray(p_values, dtype=float)

    if p_values.ndim != 1:
        raise ValueError("p_values must be one-dimensional.")
    if not np.isfinite(p_values).all():
        raise ValueError("p_values must all be finite.")
    if ((p_values < 0.0) | (p_values > 1.0)).any():
        raise ValueError("p_values must lie in [0, 1].")

    n = len(p_values)
    if n == 0:
        return np.asarray([], dtype=float)

    order = np.argsort(p_values)
    adjusted = np.empty(n, dtype=float)
    running_max = 0.0

    for rank, original_index in enumerate(order):
        candidate = (n - rank) * p_values[original_index]
        running_max = max(running_max, candidate)
        adjusted[original_index] = min(running_max, 1.0)

    return adjusted


def summarize_difference(values):
    """Summarize paired SVM-minus-LR differences across perturbation seeds."""
    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError("At least two paired observations are required.")
    if not np.isfinite(values).all():
        raise ValueError("Paired differences must be finite.")

    n = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    standard_error = sd / np.sqrt(n)
    critical = float(stats.t.ppf((1 + CONFIDENCE) / 2, df=n - 1))
    test = stats.ttest_1samp(values, popmean=0.0)

    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - critical * standard_error,
        "ci_high": mean + critical * standard_error,
        "p_raw": float(test.pvalue),
    }


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing paired-run file: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH)
    required = {
        "dataset",
        "perturbation",
        "seed",
        "accuracy_difference",
        "retention_difference",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")

    rows = []
    for dataset in DATASET_ORDER:
        for perturbation in PERTURBATION_ORDER:
            subset = data[
                (data["dataset"] == dataset)
                & (data["perturbation"] == perturbation)
            ].sort_values("seed")

            if len(subset) != EXPECTED_SEEDS:
                raise ValueError(
                    f"Expected {EXPECTED_SEEDS} matched seeds for "
                    f"{dataset}/{perturbation}; found {len(subset)}."
                )
            if subset["seed"].nunique() != EXPECTED_SEEDS:
                raise ValueError(
                    f"Duplicate or missing perturbation seeds for "
                    f"{dataset}/{perturbation}."
                )

            accuracy = summarize_difference(subset["accuracy_difference"])
            retention = summarize_difference(subset["retention_difference"])

            rows.append(
                {
                    "dataset": dataset.upper(),
                    "perturbation": perturbation,
                    "n": accuracy["n"],
                    "mean_accuracy_difference": accuracy["mean"],
                    "sd_accuracy_difference": accuracy["sd"],
                    "accuracy_ci95_low": accuracy["ci_low"],
                    "accuracy_ci95_high": accuracy["ci_high"],
                    "accuracy_p_raw": accuracy["p_raw"],
                    "mean_retention_difference": retention["mean"],
                    "sd_retention_difference": retention["sd"],
                    "retention_ci95_low": retention["ci_low"],
                    "retention_ci95_high": retention["ci_high"],
                    "retention_p_raw": retention["p_raw"],
                }
            )

    summary = pd.DataFrame(rows)

    # Correct the nine dataset-by-perturbation tests separately for each
    # prespecified outcome: absolute accuracy difference and retention difference.
    summary["accuracy_p_holm"] = holm_adjust(summary["accuracy_p_raw"])
    summary["retention_p_holm"] = holm_adjust(summary["retention_p_raw"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH, index=False)

    print(summary.to_string(index=False))
    print(f"\nSaved inference summary to: {OUTPUT_PATH}")
    print(
        "\nInterpretation limit: inference is conditional on the fixed test sets "
        "and the ten matched perturbation realizations."
    )



    manifest = build_run_manifest(
        experiment_name="posthoc_tfidf_classifier_paired_inference",
        config={
            "datasets": DATASET_ORDER,
            "perturbations": PERTURBATION_ORDER,
            "matched_perturbation_seeds": EXPECTED_SEEDS,
            "outcomes": ["absolute_accuracy", "normalized_retention"],
            "multiplicity_correction": "Holm, separately by outcome",
        },
        dataset={"datasets": DATASET_ORDER},
        model_name="tfidf_logreg_vs_tfidf_svm",
        extra={
            "input_path": str(INPUT_PATH),
            "output_path": str(OUTPUT_PATH),
        },
    )
    manifest_path = OUTPUT_PATH.with_name("tfidf_classifier_inference_manifest.json")
    write_run_manifest(manifest, manifest_path)
    print(f"Analysis manifest: {manifest_path}")


if __name__ == "__main__":
    main()
