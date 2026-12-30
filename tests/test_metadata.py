"""Tests for experiment metadata and run-manifest utilities."""

import json
from types import SimpleNamespace

import numpy as np

from reliabilitylab.metadata import (
    build_run_manifest,
    estimate_model_parameters,
    write_run_manifest,
)


def test_estimate_model_parameters_counts_coefficients_and_intercepts():
    fitted_model = SimpleNamespace(
        named_steps={
            "vectorizer": SimpleNamespace(),
            "classifier": SimpleNamespace(
                coef_=np.zeros((3, 4)),
                intercept_=np.zeros(3),
            ),
        }
    )

    assert estimate_model_parameters(fitted_model) == 15


def test_estimate_model_parameters_returns_none_before_fit():
    unfitted_model = SimpleNamespace(
        named_steps={
            "classifier": SimpleNamespace(),
        }
    )

    assert estimate_model_parameters(unfitted_model) is None


def test_build_and_write_run_manifest(tmp_path):
    model = SimpleNamespace(
        named_steps={
            "classifier": SimpleNamespace(
                coef_=np.zeros((2, 3)),
                intercept_=np.zeros(2),
            ),
        }
    )

    manifest = build_run_manifest(
        experiment_name="unit_test",
        config={"seed": 42},
        dataset={"name": "toy", "num_test": 4},
        model_name="toy_model",
        model=model,
        training_seconds=2.0,
        inference_seconds=0.5,
        n_inference_examples=4,
        extra={"accuracy": 0.75},
        root=tmp_path,
    )

    assert manifest["model"]["parameter_count"] == 8
    assert manifest["timing"]["inference_examples_per_second"] == 8.0
    assert manifest["git"]["commit"] is None

    output_path = write_run_manifest(
        manifest,
        tmp_path / "manifests" / "run.json",
    )
    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved["experiment"] == "unit_test"
    assert saved["config"]["seed"] == 42
    assert saved["extra"]["accuracy"] == 0.75


def test_estimate_model_parameters_counts_torch_style_parameters():
    class Parameter:
        def __init__(self, count):
            self.count = count

        def numel(self):
            return self.count

    class TorchStyleModel:
        def parameters(self):
            return [Parameter(10), Parameter(5)]

    assert estimate_model_parameters(TorchStyleModel()) == 15
