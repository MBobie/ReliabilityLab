"""Evaluate Bitext's tagged synthetic linguistic-variation benchmark.

The external dataset is kept separate from the three core ReliabilityLab
benchmarks. Evaluation text is deduplicated, ambiguous labels are excluded,
and exact normalized train/evaluation overlaps are removed before scoring.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from reliabilitylab.metadata import build_run_manifest, write_run_manifest
from reliabilitylab.metrics import classification_metrics
from reliabilitylab.models import build_model

TRAIN_URL = (
    "https://raw.githubusercontent.com/paulsunnypark/"
    "customer-support-intent-detection-training-dataset/main/data/train/"
    "Bitext_Sample_Customer_Service_Training_Dataset.csv"
)
EVALUATION_URL = (
    "https://raw.githubusercontent.com/Sandy4321/"
    "customer-support-intent-detection-evaluation-dataset/main/data/"
    "Bitext_Sample_Customer_Service_Evaluation_Dataset.csv"
)
MODELS = ["tfidf_svm", "char_tfidf_svm", "word_char_tfidf_svm"]


def normalize_utterance(value):
    """Normalize whitespace and case for conservative exact-overlap checks."""
    return " ".join(str(value).casefold().split())


def collapse_tagged_rows(frame, source_name, drop_conflicts):
    """Collapse exact normalized utterance duplicates and union linguistic tags."""
    required = {"utterance", "intent", "tags"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{source_name} is missing columns: {sorted(missing)}")

    work = frame[["utterance", "intent", "tags"]].copy()
    work["utterance"] = work["utterance"].fillna("").astype(str)
    work["intent"] = work["intent"].fillna("").astype(str)
    work["tags"] = work["tags"].fillna("").astype(str)
    work["_normalized"] = work["utterance"].map(normalize_utterance)
    work = work[work["_normalized"] != ""].copy()

    grouped = work.groupby("_normalized", sort=False)
    intent_counts = grouped["intent"].nunique()
    conflict_keys = set(intent_counts[intent_counts > 1].index)
    if conflict_keys and not drop_conflicts:
        raise ValueError(
            f"{source_name} contains {len(conflict_keys)} utterances with "
            "conflicting intent labels."
        )

    collapsed = grouped.agg(
        utterance=("utterance", "first"),
        intent=("intent", "first"),
        tags=("tags", lambda values: "".join(
            sorted(set("".join(values.astype(str))))
        )),
    ).reset_index()
    if conflict_keys:
        collapsed = collapsed[
            ~collapsed["_normalized"].isin(conflict_keys)
        ].copy()

    return collapsed.reset_index(drop=True), {
        "input_rows": int(len(work)),
        "unique_normalized_texts": int(len(intent_counts)),
        "duplicate_rows_collapsed": int(len(work) - len(intent_counts)),
        "conflicting_texts_excluded": int(len(conflict_keys)),
    }


def prepare_bitext_data(train_frame, evaluation_frame, expected_intents=27):
    """Deduplicate data, remove ambiguous labels and prevent exact-text leakage."""
    train, train_stats = collapse_tagged_rows(
        train_frame, "Bitext training data", drop_conflicts=False
    )
    evaluation, evaluation_stats = collapse_tagged_rows(
        evaluation_frame, "Bitext evaluation data", drop_conflicts=True
    )
    train_texts = set(train["_normalized"])
    overlap_mask = evaluation["_normalized"].isin(train_texts)
    overlap_count = int(overlap_mask.sum())
    evaluation = evaluation.loc[~overlap_mask].reset_index(drop=True)

    if expected_intents is not None and train["intent"].nunique() != expected_intents:
        raise ValueError(
            f"Expected {expected_intents} training intents after deduplication; "
            f"found {train['intent'].nunique()}."
        )
    missing_classes = sorted(set(evaluation["intent"]) - set(train["intent"]))
    if missing_classes:
        raise ValueError(
            "Evaluation intents are absent from training: "
            f"{missing_classes}"
        )
    if evaluation.empty:
        raise ValueError("No evaluation examples remain after leakage filtering.")

    stats = {
        "train": train_stats,
        "evaluation_before_overlap_filter": evaluation_stats,
        "exact_normalized_train_evaluation_overlaps_removed": overlap_count,
        "evaluation_rows_after_filters": int(len(evaluation)),
        "evaluation_intents": int(evaluation["intent"].nunique()),
        "train_intents": int(train["intent"].nunique()),
        "train_z_tagged": int(train["tags"].str.contains("Z").sum()),
        "evaluation_z_tagged": int(evaluation["tags"].str.contains("Z").sum()),
        "evaluation_l_tagged": int(evaluation["tags"].str.contains("L").sum()),
    }
    return train, evaluation, stats


def predict_in_batches(model, texts, batch_size):
    """Predict in bounded batches to limit memory for the large evaluation set."""
    predictions = []
    for start in range(0, len(texts), batch_size):
        predictions.append(
            np.asarray(model.predict(texts[start : start + batch_size]))
        )
    return np.concatenate(predictions)


def evaluate_tag_subsets(frame, predictions, dataset_name, model_name, training_mode):
    """Calculate overall, error-tagged and lexical-variation subset metrics."""
    predictions = np.asarray(predictions)
    tags = frame["tags"].astype(str)
    masks = {
        "all_deduplicated": np.ones(len(frame), dtype=bool),
        "Z_error_or_typo_tagged": tags.str.contains("Z").to_numpy(),
        "without_Z_tag": (~tags.str.contains("Z")).to_numpy(),
        "L_lexical_variation_tagged": tags.str.contains("L").to_numpy(),
        "without_L_tag": (~tags.str.contains("L")).to_numpy(),
        "Z_and_L_tagged": (
            tags.str.contains("Z") & tags.str.contains("L")
        ).to_numpy(),
    }
    labels = frame["intent"].to_numpy()
    rows = []
    for subset_name, mask in masks.items():
        if not mask.any():
            continue
        metrics = classification_metrics(labels[mask], predictions[mask])
        rows.append({
            "dataset": dataset_name,
            "training_mode": training_mode,
            "model": model_name,
            "evaluation_subset": subset_name,
            "n_examples": int(mask.sum()),
            "n_intents": int(frame.loc[mask, "intent"].nunique()),
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
        })
    return rows


def tag_subset_counts(frame):
    """Return overlapping subset counts without running a classifier."""
    tags = frame["tags"].astype(str)
    masks = {
        "all_deduplicated": np.ones(len(frame), dtype=bool),
        "Z_error_or_typo_tagged": tags.str.contains("Z").to_numpy(),
        "without_Z_tag": (~tags.str.contains("Z")).to_numpy(),
        "L_lexical_variation_tagged": tags.str.contains("L").to_numpy(),
        "without_L_tag": (~tags.str.contains("L")).to_numpy(),
        "Z_and_L_tagged": (
            tags.str.contains("Z") & tags.str.contains("L")
        ).to_numpy(),
    }
    return {
        name: int(mask.sum())
        for name, mask in masks.items()
        if mask.any()
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate ReliabilityLab models on Bitext tagged variations."
    )
    parser.add_argument("--train-csv", default=TRAIN_URL)
    parser.add_argument("--evaluation-csv", default=EVALUATION_URL)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--output-dir", type=Path, default=Path("results/bitext"))
    return parser.parse_args()


def run_experiment(args):
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if len(set(args.models)) != len(args.models):
        raise ValueError("Model names must be unique.")

    print("Loading Bitext tagged training/evaluation data...")
    train_frame = pd.read_csv(args.train_csv)
    evaluation_frame = pd.read_csv(args.evaluation_csv)
    train, evaluation, data_stats = prepare_bitext_data(
        train_frame, evaluation_frame
    )

    train_all = train.copy()
    train_clean = train.loc[
        ~train["tags"].str.contains("Z")
    ].reset_index(drop=True)
    all_labels = set(train_all["intent"])
    clean_labels = set(train_clean["intent"])
    if clean_labels != all_labels:
        missing = sorted(all_labels - clean_labels)
        raise ValueError(
            "Clean-only training would omit one or more intent classes: "
            f"{missing}. The clean-only comparison is not estimable."
        )

    training_sets = {
        "all_tagged_training": train_all,
        "Z_excluded_training": train_clean,
    }
    texts = evaluation["utterance"].tolist()
    labels = evaluation["intent"].to_numpy()
    rows = []
    manifest_paths = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for training_mode, training_frame in training_sets.items():
        for model_name in args.models:
            print(
                f"\nTraining {model_name} | {training_mode} "
                f"({len(training_frame):,} rows)"
            )
            model = build_model(model_name)
            train_start = time.perf_counter()
            model.fit(
                training_frame["utterance"].tolist(),
                training_frame["intent"].tolist(),
            )
            training_seconds = time.perf_counter() - train_start

            inference_start = time.perf_counter()
            predictions = predict_in_batches(
                model, texts, args.batch_size
            )
            inference_seconds = time.perf_counter() - inference_start
            rows.extend(
                evaluate_tag_subsets(
                    evaluation,
                    predictions,
                    "bitext_customer_service_tagged",
                    model_name,
                    training_mode,
                )
            )
            overall = classification_metrics(labels, predictions)
            print(
                f"  overall accuracy={overall['accuracy']:.4f}; "
                f"macro_f1={overall['macro_f1']:.4f}; "
                f"train={training_seconds:.1f}s; "
                f"inference={inference_seconds:.1f}s"
            )

            manifest = build_run_manifest(
                experiment_name="bitext_tagged_linguistic_variation_external_evaluation",
                config={
                    "training_mode": training_mode,
                    "model": model_name,
                    "batch_size": args.batch_size,
                    "evaluation_subsets": [
                        "all_deduplicated",
                        "Z_error_or_typo_tagged",
                        "without_Z_tag",
                        "L_lexical_variation_tagged",
                        "without_L_tag",
                        "Z_and_L_tagged",
                    ],
                    "train_url": args.train_csv,
                    "evaluation_url": args.evaluation_csv,
                    "evaluation_deduplicated": True,
                    "exact_normalized_overlap_removed": True,
                    "conflicting_evaluation_labels_excluded": True,
                },
                dataset={
                    "name": "Bitext Customer Service Tagged Intent Detection",
                    "train_examples": int(len(training_frame)),
                    "evaluation_examples": int(len(evaluation)),
                    "n_intents": int(evaluation["intent"].nunique()),
                    **data_stats,
                },
                model_name=model_name,
                model=model,
                training_seconds=training_seconds,
                inference_seconds=inference_seconds,
                n_inference_examples=len(evaluation),
                extra={
                    "overall_accuracy": float(overall["accuracy"]),
                    "overall_macro_f1": float(overall["macro_f1"]),
                    "source_license": "Community Data License Agreement - Sharing 1.0",
                    "synthetic_data": True,
                },
            )
            manifest_path = (
                args.output_dir
                / "manifests"
                / f"{training_mode}_{model_name}.json"
            )
            write_run_manifest(manifest, manifest_path)
            manifest_paths.append(str(manifest_path))

    summary = pd.DataFrame(rows)
    summary_path = args.output_dir / "bitext_tagged_variation_summary.csv"
    summary.to_csv(summary_path, index=False)

    provenance = {
        "dataset": "Bitext Customer Service Tagged Intent Detection",
        "synthetic_data": True,
        "license": "Community Data License Agreement - Sharing 1.0",
        "training_source": args.train_csv,
        "evaluation_source": args.evaluation_csv,
        "data_preparation": data_stats,
        "clean_only_training_examples": int(len(train_clean)),
        "all_training_examples": int(len(train_all)),
        "evaluation_subset_counts": tag_subset_counts(evaluation),
        "manifests": manifest_paths,
    }
    provenance_path = args.output_dir / "bitext_data_provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"\nSummary: {summary_path}")
    print(f"Data provenance: {provenance_path}")
    return summary, provenance


def main():
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
