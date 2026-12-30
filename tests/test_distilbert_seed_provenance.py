"""Tests for DistilBERT independent-seed provenance validation."""

import pandas as pd
import pytest

from scripts.summarize_distilbert_independent_runs import (
    NEW_ROOT,
    OLD_ROOT,
    seed_directory,
    validate_training_info,
)


def write_training_info(path, reused):
    pd.DataFrame(
        [
            {
                "seed": 42,
                "model_name": "distilbert-base-uncased",
                "dataset": "banking77",
                "num_epochs": 3,
                "learning_rate": 2e-5,
                "weight_decay": 0.01,
                "train_batch_size": 16,
                "eval_batch_size": 32,
                "max_length": 64,
                "training_seconds": 100.0,
                "training_loss": 1.5,
                "reused_existing_model": reused,
            }
        ]
    ).to_csv(path / "training_info.csv", index=False)


def test_provenance_validator_accepts_independent_seed(tmp_path):
    write_training_info(tmp_path, False)
    result = validate_training_info(42, tmp_path)
    assert int(result["seed"]) == 42


def test_provenance_validator_rejects_reused_checkpoint(tmp_path):
    write_training_info(tmp_path, True)
    with pytest.raises(ValueError, match="reused an existing checkpoint"):
        validate_training_info(42, tmp_path)


def test_seed_directory_supports_same_runner_only_mode(tmp_path):
    assert seed_directory(123, "combined") == OLD_ROOT / "seed_123"
    assert seed_directory(123, "independent-only") == NEW_ROOT / "seed_123"
    assert seed_directory(42, "combined") == NEW_ROOT / "seed_42"
    custom_root = tmp_path / "all_five"
    assert (
        seed_directory(42, "independent-only", custom_root)
        == custom_root / "seed_42"
    )
