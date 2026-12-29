"""Tests for paired inference and permutation utilities."""

import numpy as np
import pytest

from reliabilitylab.metrics.inference import (
    holm_adjust,
    paired_sign_flip_permutation,
    stable_permutation_seed,
    summarize_difference,
)


def test_holm_adjustment_step_down_and_empty_input():
    assert holm_adjust([0.01, 0.04, 0.03, 0.002]) == pytest.approx(
        [0.03, 0.06, 0.06, 0.008]
    )
    assert holm_adjust([]).size == 0


def test_summarize_difference_handles_degenerate_paired_values():
    equal = summarize_difference([0.0, 0.0, 0.0])
    assert equal["p_raw"] == 1.0
    assert equal["ci_low"] == 0.0
    assert equal["ci_high"] == 0.0

    positive = summarize_difference([0.2, 0.2, 0.2])
    assert positive["p_raw"] < 1e-20
    assert positive["ci_low"] == pytest.approx(0.2)
    assert positive["ci_high"] == pytest.approx(0.2)


def test_sign_flip_permutation_is_reproducible_and_two_sided():
    values = np.array([1.0, 1.0, 0.0, -1.0, 1.0, 0.0])
    first = paired_sign_flip_permutation(
        values, n_permutations=2000, seed=42
    )
    second = paired_sign_flip_permutation(
        values, n_permutations=2000, seed=42
    )
    assert first == second
    assert first["observed_difference"] == pytest.approx(1 / 3)
    assert 0.0 < first["p_raw"] <= 1.0


def test_sign_flip_permutation_returns_one_for_all_ties():
    result = paired_sign_flip_permutation(
        np.zeros(10), n_permutations=100, seed=1
    )
    assert result["n_nonzero_pairs"] == 0
    assert result["p_raw"] == 1.0


def test_stable_seed_is_order_sensitive_and_reproducible():
    assert stable_permutation_seed("a", 1) == stable_permutation_seed("a", 1)
    assert stable_permutation_seed("a", 1) != stable_permutation_seed("1", "a")


def test_sign_flip_permutation_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        paired_sign_flip_permutation([1.0], n_permutations=100)
    with pytest.raises(ValueError):
        paired_sign_flip_permutation([1.0, np.nan], n_permutations=100)
    with pytest.raises(ValueError):
        paired_sign_flip_permutation([1.0, -1.0], n_permutations=0)
