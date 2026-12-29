"""Tests for the paired hybrid baseline experiment runner."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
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

    raw, summary, comparisons = hybrid.run_experiment(args)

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

    assert (tmp_path / "hybrid_paired_runs.csv").exists()
    assert (tmp_path / "hybrid_paired_summary.csv").exists()
    assert (tmp_path / "hybrid_paired_comparisons.csv").exists()
    assert len(list((tmp_path / "manifests").glob("*.json"))) == 3
