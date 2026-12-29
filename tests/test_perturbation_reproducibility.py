"""Tests for deterministic perturbations and paired-inference utilities."""

import numpy as np
import pytest

from reliabilitylab.perturbations import perturb_texts_probabilistic
from scripts.analyze_classifier_paired_statistics import holm_adjust


def test_probabilistic_perturbations_are_reproducible():
    texts = [
        "please transfer money to my savings account",
        "what is the balance on my current account",
        "I need to freeze my debit card immediately",
    ]

    for perturbation in ("typo", "char_delete", "word_delete"):
        first, first_stats = perturb_texts_probabilistic(
            texts,
            perturbation=perturbation,
            severity=0.25,
            seed=123,
            return_stats=True,
        )
        second, second_stats = perturb_texts_probabilistic(
            texts,
            perturbation=perturbation,
            severity=0.25,
            seed=123,
            return_stats=True,
        )

        assert first == second
        assert first_stats == second_stats
        assert 0.0 <= first_stats["realized_severity"] <= 1.0


def test_zero_severity_preserves_all_inputs():
    texts = [
        "please transfer money to my savings account",
        "what is the balance on my current account",
        "freeze card",
    ]

    for perturbation in ("typo", "char_delete", "word_delete"):
        outputs, stats = perturb_texts_probabilistic(
            texts,
            perturbation=perturbation,
            severity=0.0,
            seed=42,
            return_stats=True,
        )

        assert outputs == texts
        assert stats["affected_units"] == 0
        assert stats["realized_severity"] == 0.0


def test_holm_adjustment_matches_step_down_example():
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.002])

    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.008])


def test_holm_adjustment_handles_empty_input():
    assert holm_adjust([]).size == 0


def test_holm_adjustment_rejects_invalid_p_values():
    with pytest.raises(ValueError):
        holm_adjust([0.01, np.nan])
    with pytest.raises(ValueError):
        holm_adjust([0.01, 1.2])


@pytest.mark.parametrize(
    "perturbation",
    ["keyboard_neighbor", "char_repeat", "punctuation", "case"],
)
def test_extended_perturbations_are_reproducible(perturbation):
    texts = ["hello world", "transfer money now", "check my account balance"]
    first, first_stats = perturb_texts_probabilistic(
        texts,
        perturbation=perturbation,
        severity=0.5,
        seed=2026,
        return_stats=True,
    )
    second, second_stats = perturb_texts_probabilistic(
        texts,
        perturbation=perturbation,
        severity=0.5,
        seed=2026,
        return_stats=True,
    )
    assert first == second
    assert first_stats == second_stats
    assert 0.0 <= first_stats["realized_severity"] <= 1.0


@pytest.mark.parametrize(
    "perturbation",
    ["keyboard_neighbor", "char_repeat", "punctuation", "case"],
)
def test_extended_perturbations_preserve_inputs_at_zero_severity(perturbation):
    texts = ["hello world", "transfer money now", "check my account balance"]
    outputs, stats = perturb_texts_probabilistic(
        texts,
        perturbation=perturbation,
        severity=0.0,
        seed=42,
        return_stats=True,
    )
    assert outputs == texts
    assert stats["affected_units"] == 0
    assert stats["realized_severity"] == 0.0


@pytest.mark.parametrize(
    ("perturbation", "expected_eligible"),
    [
        ("keyboard_neighbor", 9),
        ("char_repeat", 9),
        ("punctuation", 3),
        ("case", 3),
    ],
)
def test_extended_perturbations_affect_all_eligible_units_at_full_severity(
    perturbation,
    expected_eligible,
):
    texts = ["hello world", "transfer money now", "check my account balance"]
    outputs, stats = perturb_texts_probabilistic(
        texts,
        perturbation=perturbation,
        severity=1.0,
        seed=7,
        return_stats=True,
    )
    assert stats["eligible_units"] == expected_eligible
    assert stats["affected_units"] == expected_eligible
    assert stats["realized_severity"] == 1.0
    assert outputs != texts
