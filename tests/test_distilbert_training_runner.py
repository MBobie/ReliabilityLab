"""Unit tests for the DistilBERT independent-seed runner."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.train_distilbert_independent_seeds import validate_args


def valid_args(**overrides):
    values = {
        "seeds": [7, 42, 84],
        "epochs": 3,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "train_batch_size": 16,
        "eval_batch_size": 32,
        "max_length": 64,
        "severity": 0.20,
        "output_root": Path("results/distilbert/independent_multiseed"),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_valid_distilbert_training_configuration():
    validate_args(valid_args())


def test_training_runner_rejects_duplicate_seeds():
    with pytest.raises(ValueError):
        validate_args(valid_args(seeds=[7, 7]))


def test_training_runner_rejects_invalid_severity():
    with pytest.raises(ValueError):
        validate_args(valid_args(severity=0.0))


def test_training_runner_rejects_invalid_batch_size():
    with pytest.raises(ValueError):
        validate_args(valid_args(train_batch_size=0))
