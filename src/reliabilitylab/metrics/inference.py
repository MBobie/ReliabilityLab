"""Paired inference and permutation utilities for ReliabilityLab."""

from collections.abc import Sequence
import hashlib

import numpy as np
from scipy import stats


def holm_adjust(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return Holm step-down adjusted p-values in their original order."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1:
        raise ValueError("p_values must be one-dimensional.")
    if not np.isfinite(values).all():
        raise ValueError("p_values must all be finite.")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("p_values must lie in [0, 1].")
    n = len(values)
    if n == 0:
        return np.asarray([], dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(n, dtype=float)
    running_max = 0.0
    for rank, original_index in enumerate(order):
        candidate = (n - rank) * values[original_index]
        running_max = max(running_max, candidate)
        adjusted[original_index] = min(running_max, 1.0)
    return adjusted


def summarize_difference(
    values: Sequence[float] | np.ndarray,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Summarize paired differences with a t interval and one-sample t test."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("At least two paired observations are required.")
    if not np.isfinite(values).all():
        raise ValueError("Paired differences must be finite.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one.")
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    critical = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
    half_width = critical * sd / np.sqrt(n)
    if np.isclose(sd, 0.0, atol=1e-12, rtol=1e-9):
        p_raw = (
            1.0
            if np.isclose(mean, 0.0, atol=1e-12, rtol=1e-9)
            else 0.0
        )
    else:
        p_raw = float(stats.ttest_1samp(values, popmean=0.0).pvalue)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
        "p_raw": p_raw,
    }


def paired_sign_flip_permutation(
    values: Sequence[float] | np.ndarray,
    n_permutations: int = 5000,
    seed: int = 2026,
) -> dict[str, float | int]:
    """Two-sided paired sign-flip permutation test over independent examples.

    For repeated corruption experiments, average each example's paired
    correctness difference across matched corruption seeds before calling
    this function. This keeps the example, not each repeated corruption, as
    the exchangeable unit.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Permutation values must be a finite 1D array.")
    if len(values) < 2:
        raise ValueError("At least two paired examples are required.")
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least one.")
    observed = float(values.mean())
    nonzero = values[values != 0.0]
    if len(nonzero) == 0:
        return {
            "observed_difference": observed,
            "n_examples": len(values),
            "n_nonzero_pairs": 0,
            "n_permutations": n_permutations,
            "p_raw": 1.0,
        }
    rng = np.random.default_rng(seed)
    signs = (
        rng.integers(
            0,
            2,
            size=(n_permutations, len(nonzero)),
            dtype=np.int8,
        ).astype(np.float32)
        * 2.0
        - 1.0
    )
    permuted = (
        signs * nonzero.astype(np.float32)
    ).sum(axis=1) / len(values)
    p_value = (
        1 + int(np.count_nonzero(np.abs(permuted) >= abs(observed)))
    ) / (n_permutations + 1)
    return {
        "observed_difference": observed,
        "n_examples": len(values),
        "n_nonzero_pairs": len(nonzero),
        "n_permutations": n_permutations,
        "p_raw": float(p_value),
    }


def stable_permutation_seed(*parts: object) -> int:
    """Create a process-independent integer seed from condition identifiers."""
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
