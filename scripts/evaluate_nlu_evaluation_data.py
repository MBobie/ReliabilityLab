"""Contributor-held-out evaluation of raw and normalized NLU Evaluation Data.

This is a separate human-elicited external benchmark. It is not spontaneous
production traffic and is never pooled with BANKING77, CLINC150 or HWU64.
The dataset uses semicolon-delimited CSV and CC BY 4.0.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from reliabilitylab.metadata import build_run_manifest, write_run_manifest
from reliabilitylab.models import build_model

DATA_URL = (
    "https://raw.githubusercontent.com/xliuhw/NLU-Evaluation-Data/"
    "master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv"
)
MODELS = ["tfidf_logreg", "tfidf_svm", "char_tfidf_svm", "word_char_tfidf_svm"]
TEXT_FIELDS = {"raw": "answer", "normalized": "answer_normalised"}


def load_nlu_data(source=DATA_URL):
    """Load and quality-screen the published semicolon-delimited file."""
    frame = pd.read_csv(source, sep=";", dtype=str, keep_default_na=False)
    required = {
        "userid", "scenario", "intent", "status", "answer", "answer_normalised",
        "question",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"NLU Evaluation Data is missing columns: {sorted(missing)}")
    status = frame["status"].str.strip().str.upper()
    keep = ~status.str.startswith("IRR_")
    keep &= frame["answer"].str.strip().ne("")
    keep &= frame["answer_normalised"].str.strip().ne("")
    keep &= frame["userid"].str.strip().ne("")
    keep &= frame["scenario"].str.strip().ne("")
    keep &= frame["intent"].str.strip().ne("")
    data = frame.loc[keep].copy().reset_index(drop=True)
    data["label"] = data["scenario"].str.strip() + "::" + data["intent"].str.strip()
    data["group"] = data["userid"].str.strip()
    data["prompt"] = data["question"].str.strip()
    data["answer"] = data["answer"].str.strip()
    data["answer_normalised"] = data["answer_normalised"].str.strip()
    if data["group"].nunique() < 5:
        raise ValueError("At least five distinct contributors are required.")
    return data


def _norm_text(values):
    return values.astype(str).str.casefold().str.split().str.join(" ")


def contributor_splits(data, n_splits=5, random_state=42):
    """Return deterministic contributor-held-out folds."""
    if n_splits < 2 or data["group"].nunique() < n_splits:
        raise ValueError("n_splits must be >=2 and no greater than contributor count.")
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(splitter.split(data, data["label"], groups=data["group"]))


def filter_fold_leakage(data, train_idx, test_idx):
    """Use a common paired test set with exact raw/normalized overlap removed."""
    train = data.iloc[train_idx]
    test = data.iloc[test_idx].copy()
    raw_train = set(_norm_text(train["answer"]))
    norm_train = set(_norm_text(train["answer_normalised"]))
    raw_test = _norm_text(test["answer"])
    norm_test = _norm_text(test["answer_normalised"])
    overlap = raw_test.isin(raw_train) | norm_test.isin(norm_train)
    removed = int(overlap.sum())
    test = test.loc[~overlap].copy()
    return train, test, removed


def evaluate_fold(train, test, fold, models=MODELS):
    """Fit each model on both paired text conditions and return fold metrics."""
    rows = []
    train_labels = set(train["label"])
    known = test["label"].isin(train_labels)
    excluded_unseen = int((~known).sum())
    test = test.loc[known].copy()
    if test.empty:
        raise ValueError(f"Fold {fold} has no test labels represented in training.")
    labels = sorted(set(test["label"]))
    prompt_train = set(train["prompt"])
    prompt_overlap = int(test["prompt"].isin(prompt_train).sum())
    prompt_overlap_rate = prompt_overlap / len(test)

    for condition, field in TEXT_FIELDS.items():
        train_text = train[field].tolist()
        test_text = test[field].tolist()
        y_train = train["label"].tolist()
        y_test = test["label"].tolist()
        for model_name in models:
            model = build_model(model_name)
            start = time.perf_counter()
            model.fit(train_text, y_train)
            training_seconds = time.perf_counter() - start
            predictions = model.predict(test_text)
            rows.append({
                "fold": int(fold),
                "condition": condition,
                "model": model_name,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "n_contributors_train": int(train["group"].nunique()),
                "n_contributors_test": int(test["group"].nunique()),
                "n_labels_train": int(len(train_labels)),
                "n_labels_test": int(len(labels)),
                "n_test_rows_excluded_unseen_label": excluded_unseen,
                "n_prompt_overlap": prompt_overlap,
                "prompt_overlap_rate": float(prompt_overlap_rate),
                "accuracy": float(accuracy_score(y_test, predictions)),
                "macro_f1": float(f1_score(
                    y_test, predictions, labels=labels, average="macro",
                    zero_division=0,
                )),
                "training_seconds": float(training_seconds),
            })
    return rows


def run_experiment(args):
    if args.n_splits < 2:
        raise ValueError("--n-splits must be at least 2.")
    if len(set(args.models)) != len(args.models):
        raise ValueError("Model names must be unique.")
    data = load_nlu_data(args.csv)
    splits = contributor_splits(data, args.n_splits, args.random_state)
    rows = []
    fold_stats = []
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        train, test, leakage_removed = filter_fold_leakage(data, train_idx, test_idx)
        if test.empty:
            raise ValueError(f"Fold {fold} is empty after exact-overlap filtering.")
        fold_stats.append({
            "fold": fold,
            "n_train_contributors": int(train["group"].nunique()),
            "n_test_contributors": int(data.iloc[test_idx]["group"].nunique()),
            "n_test_rows_before_overlap_filter": int(len(test_idx)),
            "n_exact_overlap_rows_removed": leakage_removed,
            "n_test_rows_after_overlap_filter": int(len(test)),
            "n_test_labels": int(test["label"].nunique()),
            "n_test_labels_missing_from_train": int(
                len(set(test["label"]) - set(train["label"]))
            ),
        })
        rows.extend(evaluate_fold(train, test, fold, args.models))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fold_frame = pd.DataFrame(rows)
    fold_path = args.output_dir / "nlu_evaluation_data_fold_results.csv"
    fold_frame.to_csv(fold_path, index=False)

    aggregate = (
        fold_frame.groupby(["condition", "model"], as_index=False)
        .agg(
            folds=("fold", "nunique"),
            n_test_total=("n_test", "sum"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            prompt_overlap_rate_mean=("prompt_overlap_rate", "mean"),
            training_seconds_total=("training_seconds", "sum"),
        )
    )
    aggregate_path = args.output_dir / "nlu_evaluation_data_summary.csv"
    aggregate.to_csv(aggregate_path, index=False)

    class_support = (
        data.groupby("label")
        .agg(
            n_utterances=("label", "size"),
            n_contributors=("group", "nunique"),
        )
        .reset_index()
        .sort_values(["n_contributors", "label"])
    )
    class_path = args.output_dir / "nlu_evaluation_data_class_support.csv"
    class_support.to_csv(class_path, index=False)

    provenance = {
        "dataset": "NLU Evaluation Data (Liu et al.)",
        "source_url": args.csv,
        "source_license": "CC BY 4.0",
        "citation": "Liu et al., Benchmarking Natural Language Understanding Services for building Conversational Agents, IWSDS 2019; arXiv:1903.05566",
        "delimiter": ";",
        "quality_screen": [
            "exclude status values beginning IRR_",
            "exclude blank raw answer or normalized answer",
            "exclude blank contributor, scenario or intent",
        ],
        "label_definition": "scenario + '::' + intent",
        "conditions": TEXT_FIELDS,
        "split": {
            "method": "GroupKFold",
            "group": "userid",
            "n_splits": args.n_splits,
            "random_state": args.random_state,
            "same_fold_assignments_for_raw_and_normalized": True,
        },
        "leakage_policy": (
            "For each fold, remove a paired test row if its raw answer exactly "
            "matches a training raw answer after case/whitespace normalization, "
            "or its normalized answer matches a training normalized answer."
        ),
        "fold_diagnostics": fold_stats,
        "dataset_profile": {
            "n_utterances": int(len(data)),
            "n_contributors": int(data["group"].nunique()),
            "n_scenarios": int(data["scenario"].nunique()),
            "n_composite_labels": int(data["label"].nunique()),
            "n_prompts": int(data["prompt"].nunique()),
            "raw_normalized_pairs_differ": int(
                (data["answer"] != data["answer_normalised"]).sum()
            ),
        },
        "models": args.models,
        "manifests": [],
    }
    manifest_paths = []
    for model_name in args.models:
        for condition in TEXT_FIELDS:
            subset = fold_frame[
                (fold_frame["model"] == model_name)
                & (fold_frame["condition"] == condition)
            ]
            manifest = build_run_manifest(
                experiment_name="nlu_evaluation_data_contributor_held_out_external",
                config={
                    "model": model_name,
                    "condition": condition,
                    "n_splits": args.n_splits,
                    "random_state": args.random_state,
                    "group_column": "userid",
                    "paired_raw_normalized_folds": True,
                    "exact_overlap_filter": True,
                },
                dataset={
                    "name": "NLU Evaluation Data (Liu et al.)",
                    "examples": int(len(data)),
                    "contributors": int(data["group"].nunique()),
                    "labels": int(data["label"].nunique()),
                    "license": "CC BY 4.0",
                },
                model_name=model_name,
                model=None,
                training_seconds=float(subset["training_seconds"].sum()),
                inference_seconds=0.0,
                n_inference_examples=int(subset["n_test"].sum()),
                extra={
                    "condition": condition,
                    "mean_accuracy": float(subset["accuracy"].mean()),
                    "mean_macro_f1": float(subset["macro_f1"].mean()),
                    "mean_prompt_overlap_rate": float(
                        subset["prompt_overlap_rate"].mean()
                    ),
                },
            )
            manifest_path = (
                args.output_dir / "manifests" / f"{condition}_{model_name}.json"
            )
            write_run_manifest(manifest, manifest_path)
            manifest_paths.append(str(manifest_path))
    provenance["manifests"] = manifest_paths
    provenance_path = args.output_dir / "nlu_evaluation_data_provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Fold results: {fold_path}")
    print(f"Summary: {aggregate_path}")
    print(f"Class support: {class_path}")
    print(f"Provenance: {provenance_path}")
    return fold_frame, aggregate, provenance


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate raw/normalized NLU Evaluation Data with contributor-held-out folds."
    )
    parser.add_argument("--csv", default=DATA_URL)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/nlu_evaluation_data")
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
