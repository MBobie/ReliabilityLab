"""Run a registered model baseline on any registered dataset."""

import argparse
import time
from pathlib import Path

from reliabilitylab.data import (
    available_datasets,
    load_intent_dataset,
)
from reliabilitylab.metrics import (
    classification_metrics,
)
from reliabilitylab.metadata import (
    build_run_manifest,
    write_run_manifest,
)
from reliabilitylab.models import (
    available_models,
    build_model,
)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run a ReliabilityLab classification baseline."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=available_datasets(),
        help="Dataset to evaluate.",
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=available_models(),
        help="Model to evaluate.",
    )
    return parser.parse_args()


def main():
    """Run the baseline experiment and save a reproducibility manifest."""
    args = parse_args()

    print("=" * 72)
    print("ReliabilityLab")
    print("Reusable Model Baseline")
    print("=" * 72)
    print(f"\nDataset : {args.dataset}")
    print(f"Model   : {args.model}")

    print("\nLoading dataset...")
    dataset = load_intent_dataset(args.dataset)

    print(f"Training samples : {dataset.num_train:,}")
    print(f"Validation       : {dataset.num_validation:,}")
    print(f"Test samples     : {dataset.num_test:,}")
    print(f"Classes          : {dataset.num_labels}")

    print("\nBuilding model...")
    model = build_model(args.model)

    print("Training model...")
    train_start = time.perf_counter()
    model.fit(dataset.train_texts, dataset.train_labels)
    training_time = time.perf_counter() - train_start

    print("Generating predictions...")
    inference_start = time.perf_counter()
    predictions = model.predict(dataset.test_texts)
    inference_time = time.perf_counter() - inference_start

    metrics = classification_metrics(
        dataset.test_labels,
        predictions,
    )

    print("\n" + "=" * 72)
    print("RESULTS")
    print("=" * 72)
    print(f"Dataset       : {args.dataset}")
    print(f"Model         : {args.model}")
    print(f"Accuracy      : {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro F1      : {metrics['macro_f1'] * 100:.2f}%")
    print(f"Training time : {training_time:.2f} seconds")
    print(f"Inference time: {inference_time:.4f} seconds")

    manifest = build_run_manifest(
        experiment_name="clean_classification_baseline",
        config={
            "dataset": args.dataset,
            "model": args.model,
            "training_split": "dataset train split",
            "evaluation_split": "untouched dataset test split",
        },
        dataset=dataset.summary(),
        model_name=args.model,
        model=model,
        training_seconds=training_time,
        inference_seconds=inference_time,
        n_inference_examples=dataset.num_test,
        extra={
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
        },
    )
    manifest_path = (
        Path("results")
        / "manifests"
        / f"{args.dataset}_{args.model}_baseline.json"
    )
    write_run_manifest(manifest, manifest_path)
    print(f"Run manifest : {manifest_path}")


if __name__ == "__main__":
    main()
