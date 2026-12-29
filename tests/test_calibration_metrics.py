"""Tests for multiclass calibration metrics."""

import numpy as np
import pytest

from reliabilitylab.metrics.calibration import (
    calibration_metrics,
    expected_calibration_error,
    multiclass_brier_score,
    negative_log_likelihood,
)


def test_calibration_metrics_match_hand_calculated_values():
    labels = np.array([10, 20])
    probabilities = np.array(
        [
            [0.8, 0.2],
            [0.4, 0.6],
        ]
    )
    classes = np.array([10, 20])

    result = calibration_metrics(
        labels,
        probabilities,
        classes=classes,
        n_bins=10,
    )

    assert result["accuracy"] == pytest.approx(1.0)
    assert result["ece_top_label"] == pytest.approx(0.3)
    assert result["brier_multiclass"] == pytest.approx(0.2)
    assert result["nll"] == pytest.approx(
        -(np.log(0.8) + np.log(0.6)) / 2
    )
    assert result["mean_confidence"] == pytest.approx(0.7)
    assert result["mean_confidence_correct"] == pytest.approx(0.7)
    assert np.isnan(result["mean_confidence_incorrect"])


def test_confidence_diagnostics_separate_correct_and_incorrect_predictions():
    labels = np.array([0, 1, 1])
    probabilities = np.array(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.1, 0.9],
        ]
    )

    result = calibration_metrics(labels, probabilities)

    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["mean_confidence_correct"] == pytest.approx(0.9)
    assert result["mean_confidence_incorrect"] == pytest.approx(0.8)


def test_ece_rejects_invalid_bin_count():
    with pytest.raises(ValueError):
        expected_calibration_error([0], [[0.7, 0.3]], n_bins=0)


@pytest.mark.parametrize(
    "probabilities",
    [
        [[0.7, 0.4]],
        [[-0.1, 1.1]],
        [[0.5, np.nan]],
    ],
)
def test_calibration_metrics_reject_invalid_probabilities(probabilities):
    with pytest.raises(ValueError):
        calibration_metrics([0], probabilities)


def test_metrics_reject_unknown_true_label():
    with pytest.raises(ValueError):
        multiclass_brier_score(
            [2],
            [[0.7, 0.3]],
            classes=[0, 1],
        )


def test_nll_rejects_invalid_epsilon():
    with pytest.raises(ValueError):
        negative_log_likelihood([0], [[0.7, 0.3]], epsilon=1.0)
