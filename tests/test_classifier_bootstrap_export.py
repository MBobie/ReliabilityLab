"""Tests for the classifier prediction-export helpers."""

import numpy as np
import pytest

from scripts.bootstrap_classifier_effect import (
    correctness,
    prediction_frame,
    validate_args,
)


def test_correctness_returns_paired_binary_scores():
    result = correctness(
        np.array([0, 1, 2]),
        np.array([0, 2, 2]),
    )
    np.testing.assert_array_equal(result, [1.0, 0.0, 1.0])


def test_correctness_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        correctness([0, 1], [0])


def test_prediction_frame_preserves_example_ids_and_predictions():
    frame = prediction_frame(
        dataset_name="banking77",
        model_name="tfidf_svm",
        labels=np.array([0, 1]),
        predictions=np.array([0, 0]),
        perturbation="typo",
        requested_severity=0.2,
        realized_severity=0.18,
        seed=42,
    )

    assert frame["example_id"].tolist() == [0, 1]
    assert frame["y_true"].tolist() == [0, 1]
    assert frame["y_pred"].tolist() == [0, 0]
    assert frame["correct"].tolist() == [1, 0]
    assert frame["condition"].tolist() == ["perturbed", "perturbed"]


def test_clean_prediction_frame_uses_clean_condition():
    frame = prediction_frame(
        dataset_name="hwu64",
        model_name="tfidf_logreg",
        labels=np.array([1]),
        predictions=np.array([1]),
        perturbation="clean",
        requested_severity=0.0,
        realized_severity=0.0,
        seed=0,
    )
    assert frame.loc[0, "condition"] == "clean"
    assert frame.loc[0, "perturbation"] == "clean"
