"""Tests for descriptive severity-curve integration."""

import pytest

from scripts.summarize_representation_severity_auc import (
    normalized_trapezoid_auc,
)


def test_normalized_trapezoid_auc_of_linear_curve():
    # The mean of a line from 1.0 at severity 0 to 0.6 at severity 0.4 is 0.8.
    result = normalized_trapezoid_auc([0.0, 0.4], [1.0, 0.6])
    assert result == pytest.approx(0.8)


def test_normalized_trapezoid_auc_requires_clean_point():
    with pytest.raises(ValueError):
        normalized_trapezoid_auc([0.1, 0.4], [0.9, 0.6])


def test_normalized_trapezoid_auc_requires_increasing_severity():
    with pytest.raises(ValueError):
        normalized_trapezoid_auc([0.0, 0.2, 0.1], [1.0, 0.8, 0.9])
