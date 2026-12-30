"""Probability-based calibration metrics for multiclass classification."""

from collections.abc import Sequence

import numpy as np


def _validate_inputs(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    classes: Sequence[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate labels and a row-normalized multiclass probability matrix."""
    labels = np.asarray(y_true)
    probs = np.asarray(probabilities, dtype=float)

    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("y_true must be a non-empty one-dimensional array.")
    if probs.ndim != 2 or probs.shape[0] != labels.size or probs.shape[1] < 2:
        raise ValueError(
            "probabilities must have shape (n_examples, n_classes) "
            "with at least two classes."
        )
    if not np.isfinite(probs).all():
        raise ValueError("probabilities must contain only finite values.")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("probabilities must lie in [0, 1].")

    class_values = (
        np.arange(probs.shape[1])
        if classes is None
        else np.asarray(classes)
    )
    if class_values.ndim != 1 or class_values.size != probs.shape[1]:
        raise ValueError("classes must contain one label per probability column.")
    if np.unique(class_values).size != class_values.size:
        raise ValueError("classes must contain unique labels.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6, rtol=1e-6):
        raise ValueError("Each probability row must sum to 1.")

    class_to_index = {
        class_label: index
        for index, class_label in enumerate(class_values.tolist())
    }
    try:
        true_indices = np.asarray(
            [class_to_index[label] for label in labels.tolist()],
            dtype=int,
        )
    except KeyError as exc:
        raise ValueError(
            f"y_true contains a label absent from classes: {exc.args[0]!r}"
        ) from exc

    return labels, probs, true_indices


def expected_calibration_error(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    classes: Sequence[int] | np.ndarray | None = None,
    n_bins: int = 15,
) -> float:
    """Compute equal-width top-label expected calibration error.

    Confidence is the maximum class probability. Accuracy is whether the
    highest-probability class matches the true label. This is top-label ECE,
    not classwise or adaptive-bin ECE.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")

    _, probs, true_indices = _validate_inputs(
        y_true,
        probabilities,
        classes,
    )
    predicted_indices = np.argmax(probs, axis=1)
    confidence = probs[np.arange(probs.shape[0]), predicted_indices]
    correct = predicted_indices == true_indices

    # Equal-width bins. The rightmost edge is inclusive in the final bin.
    bin_indices = np.minimum(
        np.floor(confidence * n_bins).astype(int),
        n_bins - 1,
    )

    ece = 0.0
    for bin_index in range(n_bins):
        in_bin = bin_indices == bin_index
        if not np.any(in_bin):
            continue
        bin_accuracy = float(np.mean(correct[in_bin]))
        bin_confidence = float(np.mean(confidence[in_bin]))
        ece += float(np.mean(in_bin)) * abs(bin_accuracy - bin_confidence)

    return float(ece)


def multiclass_brier_score(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    classes: Sequence[int] | np.ndarray | None = None,
) -> float:
    """Compute the mean per-example sum of squared multiclass probability errors."""
    _, probs, true_indices = _validate_inputs(
        y_true,
        probabilities,
        classes,
    )
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(probs.shape[0]), true_indices] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def negative_log_likelihood(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    classes: Sequence[int] | np.ndarray | None = None,
    epsilon: float = 1e-15,
) -> float:
    """Compute multiclass negative log-likelihood from predicted probabilities."""
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must lie strictly between 0 and 1.")

    _, probs, true_indices = _validate_inputs(
        y_true,
        probabilities,
        classes,
    )
    true_probabilities = probs[np.arange(probs.shape[0]), true_indices]
    return float(-np.mean(np.log(np.clip(true_probabilities, epsilon, 1.0))))


def calibration_metrics(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    *,
    classes: Sequence[int] | np.ndarray | None = None,
    n_bins: int = 15,
) -> dict[str, float]:
    """Return top-label ECE, multiclass Brier, NLL and confidence diagnostics."""
    labels, probs, true_indices = _validate_inputs(
        y_true,
        probabilities,
        classes,
    )
    predicted_indices = np.argmax(probs, axis=1)
    confidence = probs[np.arange(probs.shape[0]), predicted_indices]
    correct = predicted_indices == true_indices

    return {
        "accuracy": float(np.mean(correct)),
        "ece_top_label": expected_calibration_error(
            labels,
            probs,
            classes=classes,
            n_bins=n_bins,
        ),
        "brier_multiclass": multiclass_brier_score(
            labels,
            probs,
            classes=classes,
        ),
        "nll": negative_log_likelihood(
            labels,
            probs,
            classes=classes,
        ),
        "mean_confidence": float(np.mean(confidence)),
        "mean_confidence_correct": (
            float(np.mean(confidence[correct]))
            if np.any(correct)
            else float("nan")
        ),
        "mean_confidence_incorrect": (
            float(np.mean(confidence[~correct]))
            if np.any(~correct)
            else float("nan")
        ),
        "n_examples": int(labels.size),
        "n_bins": int(n_bins),
    }
