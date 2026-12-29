"""Tests for calibration experiment reporting helpers."""

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_calibration import (
    evaluate_probabilities,
    summarize_conditions,
)


def test_evaluate_probabilities_reports_calibration_and_classification_metrics():
    result = evaluate_probabilities(
        dataset_name="toy",
        model_name="tfidf_logreg",
        condition="clean",
        perturbation="clean",
        requested_severity=0.0,
        realized_severity=0.0,
        seed=0,
        labels=np.array([0, 1]),
        probabilities=np.array([[0.8, 0.2], [0.4, 0.6]]),
        classes=np.array([0, 1]),
        n_bins=10,
    )

    assert result["accuracy"] == pytest.approx(1.0)
    assert result["ece_top_label"] == pytest.approx(0.3)
    assert result["brier_multiclass"] == pytest.approx(0.2)
    assert result["nll"] > 0.0
    assert result["macro_f1"] == pytest.approx(1.0)


def test_summarize_conditions_aggregates_corruption_seeds():
    frame = pd.DataFrame(
        [
            {
                "dataset": "toy",
                "model": "tfidf_svm",
                "condition": "perturbed",
                "perturbation": "typo",
                "requested_severity": 0.2,
                "seed": 1,
                "accuracy": 0.8,
                "macro_f1": 0.7,
                "ece_top_label": 0.1,
                "brier_multiclass": 0.3,
                "nll": 0.5,
                "mean_confidence": 0.8,
                "mean_confidence_correct": 0.85,
                "mean_confidence_incorrect": 0.6,
                "realized_severity": 0.19,
            },
            {
                "dataset": "toy",
                "model": "tfidf_svm",
                "condition": "perturbed",
                "perturbation": "typo",
                "requested_severity": 0.2,
                "seed": 7,
                "accuracy": 0.6,
                "macro_f1": 0.5,
                "ece_top_label": 0.2,
                "brier_multiclass": 0.4,
                "nll": 0.7,
                "mean_confidence": 0.7,
                "mean_confidence_correct": 0.8,
                "mean_confidence_incorrect": 0.65,
                "realized_severity": 0.21,
            },
        ]
    )

    result = summarize_conditions(frame)

    assert len(result) == 1
    assert result.loc[0, "n_runs"] == 2
    assert result.loc[0, "accuracy_mean"] == pytest.approx(0.7)
    assert result.loc[0, "accuracy_sd"] == pytest.approx(np.sqrt(0.02))
