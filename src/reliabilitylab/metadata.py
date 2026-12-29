"""Run-manifest and lightweight compute metadata utilities."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _package_version(distribution: str) -> str | None:
    """Return an installed package version, or None when unavailable."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_state(root: Path) -> dict[str, Any]:
    """Return the current Git revision and dirty-state flag when available."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            check=True,
            text=True,
            timeout=3,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            check=True,
            text=True,
            timeout=3,
        ).stdout
        return {
            "commit": revision,
            "working_tree_dirty": bool(status.strip()),
        }
    except (OSError, subprocess.SubprocessError):
        return {
            "commit": None,
            "working_tree_dirty": None,
        }


def _hardware_state() -> dict[str, Any]:
    """Collect CPU and optional accelerator details without requiring PyTorch."""
    hardware = {
        "hostname": platform.node() or None,
        "platform": platform.platform(),
        "machine": platform.machine() or None,
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "accelerator": "cpu",
        "accelerator_name": None,
        "cuda_version": None,
        "peak_cuda_memory_bytes": None,
    }

    try:
        import torch

        if torch.cuda.is_available():
            hardware["accelerator"] = "cuda"
            hardware["accelerator_name"] = torch.cuda.get_device_name(0)
            hardware["cuda_version"] = torch.version.cuda
            hardware["peak_cuda_memory_bytes"] = int(
                torch.cuda.max_memory_allocated(0)
            )
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            hardware["accelerator"] = "mps"
    except (ImportError, RuntimeError):
        pass

    return hardware


def estimate_model_parameters(model: Any) -> int | None:
    """Count trainable parameters or fitted linear-model coefficients."""
    if hasattr(model, "parameters") and callable(model.parameters):
        return int(
            sum(parameter.numel() for parameter in model.parameters())
        )

    if hasattr(model, "named_steps"):
        estimators = list(model.named_steps.values())
    else:
        estimators = [model]

    count = 0
    found = False
    for estimator in estimators:
        for attribute in ("coef_", "intercept_"):
            values = getattr(estimator, attribute, None)
            if values is not None:
                count += int(getattr(values, "size", 0))
                found = True

    return count if found else None


def build_run_manifest(
    *,
    experiment_name: str,
    config: dict[str, Any],
    dataset: dict[str, Any] | None = None,
    model_name: str | None = None,
    model: Any | None = None,
    training_seconds: float | None = None,
    inference_seconds: float | None = None,
    n_inference_examples: int | None = None,
    extra: dict[str, Any] | None = None,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Build a JSON-serializable manifest for one experiment run."""
    inference_rate = None
    if (
        inference_seconds is not None
        and inference_seconds > 0
        and n_inference_examples is not None
    ):
        inference_rate = n_inference_examples / inference_seconds

    try:
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_bytes = int(
            peak_rss if sys.platform == "darwin" else peak_rss * 1024
        )
    except (ImportError, AttributeError, OSError):
        peak_rss_bytes = None

    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment_name,
        "config": config,
        "dataset": dataset,
        "model": {
            "name": model_name,
            "parameter_count": (
                estimate_model_parameters(model)
                if model is not None
                else None
            ),
        },
        "timing": {
            "training_seconds": training_seconds,
            "inference_seconds": inference_seconds,
            "inference_examples": n_inference_examples,
            "inference_examples_per_second": inference_rate,
        },
        "hardware": _hardware_state(),
        "memory": {
            "process_peak_rss_bytes": peak_rss_bytes,
        },
        "software": {
            "python": platform.python_version(),
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scikit_learn": _package_version("scikit-learn"),
            "scipy": _package_version("scipy"),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "datasets": _package_version("datasets"),
        },
        "git": _git_state(Path(root).resolve()),
        "extra": extra or {},
    }
    return manifest


def write_run_manifest(
    manifest: dict[str, Any],
    path: str | Path,
) -> Path:
    """Write a run manifest as formatted UTF-8 JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return output_path
