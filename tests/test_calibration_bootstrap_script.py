import numpy as np

from scripts.bootstrap_calibration_example_metrics import (
    bootstrap_batch,
    metrics_for_indices,
    prepare_seed_metrics,
)


def test_bootstrap_batch_uses_paired_indices_for_both_models():
    rng = np.random.default_rng(17)
    y_true = np.tile(np.array([0, 1, 2, 0, 1, 2]), 4)
    classes = np.array([0, 1, 2])
    probabilities = rng.random((len(y_true), len(classes)))
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    per_seed = [
        prepare_seed_metrics(probabilities, y_true, classes),
        prepare_seed_metrics(probabilities, y_true, classes),
    ]
    arrays = [
        np.stack([[seed[metric] for seed in per_seed] for _ in range(2)])
        for metric in range(5)
    ]
    indices = np.vstack(
        [np.arange(len(y_true)), rng.integers(0, len(y_true), size=len(y_true))]
    ).astype(np.int32)

    output = bootstrap_batch(*arrays, indices)

    assert output.shape == (2, 2, 4)
    np.testing.assert_allclose(output[:, 0, :], output[:, 1, :], equal_nan=True)


def test_metrics_for_indices_returns_four_calibration_metrics():
    rng = np.random.default_rng(23)
    y_true = np.tile(np.array([0, 1, 2, 0, 1, 2]), 4)
    classes = np.array([0, 1, 2])
    probabilities = rng.random((len(y_true), len(classes)))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    metrics = prepare_seed_metrics(probabilities, y_true, classes)

    result = metrics_for_indices(metrics, np.arange(len(y_true)))

    assert result.shape == (4,)
    assert np.isfinite(result[:3]).all()
