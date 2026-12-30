"""Tests for the classifier prediction-export helpers."""

import numpy as np
import pytest
from types import SimpleNamespace

import scripts.bootstrap_classifier_effect as bootstrap_script
from scripts.bootstrap_classifier_effect import (
    LR_MODEL,
    SVM_MODEL,
    correctness,
    evaluate_condition,
    prediction_frame,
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


def test_evaluate_condition_maps_paired_bootstrap_intervals(monkeypatch):
    labels = np.array([0, 1, 1])
    dataset = SimpleNamespace(
        test_texts=["first", "second", "third"],
        test_labels=labels,
    )

    class FakeModel:
        def __init__(self, predictions):
            self.predictions = np.asarray(predictions)

        def predict(self, texts):
            return self.predictions

    models = {
        LR_MODEL: FakeModel([0, 1, 0]),
        SVM_MODEL: FakeModel([0, 1, 1]),
    }
    clean_correct = {
        LR_MODEL: np.array([1.0, 1.0, 0.0]),
        SVM_MODEL: np.array([1.0, 1.0, 1.0]),
    }

    monkeypatch.setattr(
        bootstrap_script,
        "PERTURBATION_SEEDS",
        [42],
    )
    monkeypatch.setattr(
        bootstrap_script,
        "perturb_texts_probabilistic",
        lambda **kwargs: (
            kwargs["texts"],
            {"realized_severity": 0.19},
        ),
    )
    monkeypatch.setattr(
        bootstrap_script,
        "paired_example_bootstrap",
        lambda **kwargs: {
            "n_examples": 3,
            "n_resamples": 100,
            "clean_a": 2 / 3,
            "clean_b": 1.0,
            "clean_difference": 1 / 3,
            "perturbed_a": 2 / 3,
            "perturbed_b": 1.0,
            "perturbed_difference": 1 / 3,
            "perturbed_difference_ci_lower": 0.1,
            "perturbed_difference_ci_upper": 0.5,
            "retention_a": 1.0,
            "retention_b": 1.0,
            "retention_difference": 0.0,
            "retention_difference_ci_lower": -0.1,
            "retention_difference_ci_upper": 0.1,
            "bootstrap_fraction_accuracy_difference_gt_zero": 0.99,
            "bootstrap_fraction_retention_difference_gt_zero": 0.5,
        },
    )

    summary, example_scores, predictions = evaluate_condition(
        dataset_name="toy",
        dataset=dataset,
        models=models,
        clean_correct=clean_correct,
        severity=0.2,
        perturbation="typo",
        n_bootstrap=100,
        bootstrap_seed=7,
    )

    assert summary["perturbed_accuracy_ci_lower"] == pytest.approx(0.1)
    assert summary["perturbed_accuracy_ci_upper"] == pytest.approx(0.5)
    assert summary["retention_ci_lower"] == pytest.approx(-0.1)
    assert summary["retention_ci_upper"] == pytest.approx(0.1)
    assert len(example_scores) == 3
    assert len(predictions) == 2
