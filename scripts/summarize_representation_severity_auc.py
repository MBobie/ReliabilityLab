"""Compute descriptive area-under-severity-curve summaries.

The integration uses realized corruption severity, adds the clean observation at
severity zero, and normalizes the trapezoidal area by the maximum realized
severity. Accuracy AUC retains the clean-baseline level; retention AUC isolates
proportional degradation. These are descriptive summaries, not inferential
statistics or a newly claimed reliability metric.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from reliabilitylab.metadata import build_run_manifest, write_run_manifest

INPUT_PATH = Path("results/comparison/representation_severity_summary.csv")
OUTPUT_PATH = Path("results/comparison/representation_severity_auc.csv")
EXPECTED_LEVELS = 5


def normalized_trapezoid_auc(severity, values):
    """Return trapezoidal area divided by the observed severity range."""
    severity = np.asarray(severity, dtype=float)
    values = np.asarray(values, dtype=float)

    if severity.ndim != 1 or values.ndim != 1:
        raise ValueError("severity and values must be one-dimensional.")
    if len(severity) != len(values) or len(severity) < 2:
        raise ValueError("severity and values must have equal length >= 2.")
    if not np.isfinite(severity).all() or not np.isfinite(values).all():
        raise ValueError("severity and values must be finite.")
    if not np.isclose(severity[0], 0.0):
        raise ValueError("The curve must include the clean point at severity 0.")
    if np.any(np.diff(severity) <= 0.0):
        raise ValueError("Severity values must be strictly increasing.")

    maximum = float(severity[-1])
    if maximum <= 0.0:
        raise ValueError("The maximum severity must be positive.")

    return float(np.trapezoid(values, severity) / maximum)


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing severity summary: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH)
    required = {
        "dataset",
        "perturbation",
        "requested_severity",
        "word_realized_severity",
        "char_realized_severity",
        "word_clean_accuracy",
        "char_clean_accuracy",
        "word_mean_accuracy",
        "char_mean_accuracy",
        "word_retention",
        "char_retention",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")

    rows = []
    for (dataset, perturbation), group in data.groupby(
        ["dataset", "perturbation"], sort=True
    ):
        group = group.sort_values("requested_severity")

        if len(group) != EXPECTED_LEVELS:
            raise ValueError(
                f"Expected {EXPECTED_LEVELS} severity levels for "
                f"{dataset}/{perturbation}; found {len(group)}."
            )

        word_severity = group["word_realized_severity"].to_numpy(float)
        char_severity = group["char_realized_severity"].to_numpy(float)
        if not np.allclose(word_severity, char_severity, atol=1e-12):
            raise ValueError(
                f"Word and character representations do not share realized "
                f"severity for {dataset}/{perturbation}."
            )

        severity = np.concatenate(([0.0], word_severity))
        first = group.iloc[0]

        word_accuracy = np.concatenate(
            ([float(first["word_clean_accuracy"])],
             group["word_mean_accuracy"].to_numpy(float))
        )
        char_accuracy = np.concatenate(
            ([float(first["char_clean_accuracy"])],
             group["char_mean_accuracy"].to_numpy(float))
        )
        word_retention = np.concatenate(
            ([1.0], group["word_retention"].to_numpy(float))
        )
        char_retention = np.concatenate(
            ([1.0], group["char_retention"].to_numpy(float))
        )

        word_accuracy_auc = normalized_trapezoid_auc(
            severity, word_accuracy
        )
        char_accuracy_auc = normalized_trapezoid_auc(
            severity, char_accuracy
        )
        word_retention_auc = normalized_trapezoid_auc(
            severity, word_retention
        )
        char_retention_auc = normalized_trapezoid_auc(
            severity, char_retention
        )

        rows.append(
            {
                "dataset": dataset,
                "perturbation": perturbation,
                "max_realized_severity": float(severity[-1]),
                "word_accuracy_auc": word_accuracy_auc,
                "char_accuracy_auc": char_accuracy_auc,
                "accuracy_auc_char_minus_word": (
                    char_accuracy_auc - word_accuracy_auc
                ),
                "word_retention_auc": word_retention_auc,
                "char_retention_auc": char_retention_auc,
                "retention_auc_char_minus_word": (
                    char_retention_auc - word_retention_auc
                ),
            }
        )

    summary = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved severity AUC summary to: {OUTPUT_PATH}")
    print("These AUC values are descriptive summaries, not hypothesis tests.")



    manifest = build_run_manifest(
        experiment_name="posthoc_representation_severity_auc",
        config={
            "input": str(INPUT_PATH),
            "auc": "normalized trapezoidal area over realized severity",
            "metrics": ["accuracy", "normalized_retention"],
            "clean_baseline_included": True,
        },
        dataset={"datasets": ["banking77", "clinc150", "hwu64"]},
        model_name="word_tfidf_svm_vs_char_tfidf_svm",
        extra={
            "input_path": str(INPUT_PATH),
            "output_path": str(OUTPUT_PATH),
            "interpretation": "descriptive summary, not a hypothesis test",
        },
    )
    manifest_path = OUTPUT_PATH.with_name("representation_severity_auc_manifest.json")
    write_run_manifest(manifest, manifest_path)
    print(f"Analysis manifest: {manifest_path}")


if __name__ == "__main__":
    main()
