"""Tests for the paired hybrid baseline experiment runner."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import scripts.run_hybrid_baseline_matrix as hybrid
from reliabilitylab.data import IntentDataset


def test_mean_ci_returns_sample_statistics():
    result = hybrid.mean_ci([0.2, 0.4, 0.6])
    assert result["n"] == 3
    assert result["mean"] == pytest.approx(0.4)
    assert result["sd"] == pytest.approx(0.2)
    assert result["ci95_low"] < result["mean"] < result["ci95_high"]


def test_mean_ci_requires_two_finite_values():
    with pytest.raises(ValueError):
        hybrid.mean_ci([0.2])
    with pytest.raises(ValueError):
        hybrid.mean_ci([0.2, np.nan])


def test_hybrid_matrix_uses_matched_corruptions_and_writes_outputs(
    monkeypatch,
    tmp_path: Path,
):
    dataset = IntentDataset(
        name="toy",
        train_texts=[
            "check account balance",
            "show account balance",
            "what is my account balance",
            "balance of account",
            "transfer money now",
            "send money now",
            "make a transfer",
            "transfer funds",
        ],
        train_labels=[0, 0, 0, 0, 1, 1, 1, 1],
        test_texts=[
            "check my account balance",
            "show me the account balance",
            "transfer money now",
            "send money to account",
        ],
        test_labels=[0, 0, 1, 1],
    )
    monkeypatch.setattr(hybrid, "load_intent_dataset", lambda name: dataset)

    args = SimpleNamespace(
        datasets=["toy"],
        models=list(hybrid.MODELS),
        perturbations=["typo", "keyboard_neighbor", "char_repeat"],
        seeds=[1, 7, 21],
        severities=[0.2, 0.4],
        output_dir=tmp_path,
    )

    raw, summary, comparisons, permutations = hybrid.run_experiment(args)

    assert set(raw["model"]) == set(hybrid.MODELS)
    assert set(raw["perturbation"]) == {
        "clean", "typo", "keyboard_neighbor", "char_repeat"
    }
    assert summary["n_perturbation_seeds"].eq(3).all()
    assert set(comparisons["comparison"]) == {
        "hybrid_minus_tfidf_svm",
        "hybrid_minus_char_tfidf_svm",
    }
    assert comparisons["p_holm"].between(0.0, 1.0).all()
    assert len(permutations) == 12
    assert permutations["p_holm"].between(0.0, 1.0).all()
    assert permutations["n_examples"].eq(4).all()
    assert permutations["n_permutations"].eq(hybrid.N_PERMUTATIONS).all()

    assert (tmp_path / "hybrid_paired_runs.csv").exists()
    assert (tmp_path / "hybrid_paired_summary.csv").exists()
    assert (tmp_path / "hybrid_paired_comparisons.csv").exists()
    assert (tmp_path / "hybrid_example_level_permutation.csv").exists()
    assert len(list((tmp_path / "manifests").glob("*.json"))) == 3


def test_sign_flip_permutation_is_reproducible_and_two_sided():
    values = np.array([1.0, 1.0, 0.0, -1.0, 1.0, 0.0])
    first = hybrid.paired_sign_flip_permutation(
        values, n_permutations=2000, seed=42
    )
    second = hybrid.paired_sign_flip_permutation(
        values, n_permutations=2000, seed=42
    )
    assert first == second
    assert first["observed_difference"] == pytest.approx(1 / 3)
    assert 0.0 < first["p_raw"] <= 1.0


def test_sign_flip_permutation_returns_one_for_all_ties():
    result = hybrid.paired_sign_flip_permutation(
        np.zeros(10), n_permutations=100, seed=1
    )
    assert result["n_nonzero_pairs"] == 0
    assert result["p_raw"] == 1.0
