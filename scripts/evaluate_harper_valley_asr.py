"""Evaluate human versus machine transcripts on HarperValleyBank calls.

The unit is one caller conversation. Transcripts are concatenated from caller
turns only; the conversation task_type is the intent label. Splits are grouped
by caller speaker to prevent speaker leakage.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from reliabilitylab.metadata import build_run_manifest, write_run_manifest
from reliabilitylab.metrics.inference import holm_adjust, stable_permutation_seed
from reliabilitylab.models import build_model

TASK_LABELS = [
    "replace card",
    "transfer money",
    "check balance",
    "order checks",
    "pay bill",
    "reset password",
    "schedule appointment",
    "get branch hours",
]
MODELS = ["tfidf_svm", "char_tfidf_svm", "word_char_tfidf_svm"]
N_BOOTSTRAP = 5000
N_PERMUTATIONS = 5000


def clean_transcript(value):
    """Remove bracketed noise annotations and normalize whitespace."""
    text = re.sub(r"\[[^\]]*\]", " ", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text if any(character.isalpha() for character in text) else ""


def word_edit_distance(reference, hypothesis):
    """Word-level Levenshtein distance using linear memory."""
    ref = str(reference).casefold().split()
    hyp = str(hypothesis).casefold().split()
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            current.append(
                min(
                    current[j - 1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_word != hyp_word),
                )
            )
        previous = current
    return previous[-1]


def parse_conversation(metadata, segments, conversation_id):
    """Build paired caller-only human/ASR text for one labelled call."""
    task_types = {
        str(task.get("task_type", "")).casefold().strip()
        for task in metadata.get("tasks", [])
        if task.get("task_type")
    }
    if len(task_types) != 1:
        return None
    task_type = next(iter(task_types))
    if task_type not in TASK_LABELS:
        return None

    caller = metadata.get("caller", {})
    speaker_id = caller.get("speaker_id")
    if speaker_id is None:
        return None

    human_parts = []
    asr_parts = []
    caller_turns = 0
    for segment in segments:
        if str(segment.get("speaker_role", "")).casefold() != "caller":
            continue
        human = clean_transcript(segment.get("human_transcript", ""))
        asr = clean_transcript(segment.get("transcript", ""))
        if not human or not asr:
            continue
        human_parts.append(human)
        asr_parts.append(asr)
        caller_turns += 1

    if not human_parts:
        return None

    human_text = " ".join(human_parts)
    asr_text = " ".join(asr_parts)
    return {
        "conversation_id": str(conversation_id),
        "caller_speaker_id": str(speaker_id),
        "task_type": task_type,
        "human_text": human_text,
        "asr_text": asr_text,
        "caller_turns": caller_turns,
        "human_word_count": len(human_text.split()),
        "word_errors": word_edit_distance(human_text, asr_text),
    }


def load_harper_valley(data_dir):
    """Load paired transcripts and metadata without downloading audio."""
    data_dir = Path(data_dir)
    metadata_dir = data_dir / "metadata"
    transcript_dir = data_dir / "transcript"
    if not metadata_dir.is_dir() or not transcript_dir.is_dir():
        raise FileNotFoundError(
            "Expected data/metadata and data/transcript directories under "
            f"{data_dir}."
        )

    metadata_paths = sorted(metadata_dir.glob("*.json"))
    rows = []
    missing_transcripts = 0
    rejected = 0
    for metadata_path in metadata_paths:
        transcript_path = transcript_dir / metadata_path.name
        if not transcript_path.exists():
            missing_transcripts += 1
            continue
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        with transcript_path.open(encoding="utf-8") as stream:
            segments = json.load(stream)
        row = parse_conversation(metadata, segments, metadata_path.stem)
        if row is None:
            rejected += 1
            continue
        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No usable labelled caller conversations were found.")
    present_labels = set(frame["task_type"])
    if present_labels != set(TASK_LABELS):
        raise ValueError(
            "The usable corpus does not contain all eight task labels. "
            f"Found {sorted(present_labels)}."
        )
    stats = {
        "metadata_files": len(metadata_paths),
        "usable_conversations": len(frame),
        "missing_transcript_files": missing_transcripts,
        "conversations_rejected": rejected,
        "unique_caller_speakers": int(frame["caller_speaker_id"].nunique()),
        "task_counts": {
            str(label): int(count)
            for label, count in frame["task_type"].value_counts().sort_index().items()
        },
        "caller_turns": int(frame["caller_turns"].sum()),
        "human_reference_words": int(frame["human_word_count"].sum()),
        "word_errors": int(frame["word_errors"].sum()),
        "corpus_word_error_rate": float(
            frame["word_errors"].sum() / max(frame["human_word_count"].sum(), 1)
        ),
    }
    return frame, stats


def speaker_held_out_split(frame, seed=2026):
    """Choose a stratified fold with disjoint caller speakers."""
    y = frame["task_type"].to_numpy()
    groups = frame["caller_speaker_id"].to_numpy()
    all_labels = set(TASK_LABELS)
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    best = None
    best_score = (-1, -1)
    for fold, (train_index, test_index) in enumerate(
        splitter.split(np.zeros(len(frame)), y, groups)
    ):
        train_labels = set(y[train_index])
        test_labels = set(y[test_index])
        if train_labels != all_labels:
            continue
        score = (len(test_labels), -abs(len(test_index) / len(frame) - 0.2))
        if score > best_score:
            best = (train_index, test_index, fold, test_labels)
            best_score = score
        if test_labels == all_labels:
            break
    if best is None:
        raise ValueError(
            "Could not construct a speaker-held-out training split containing "
            "all eight task classes."
        )
    train_index, test_index, fold, test_labels = best
    train_speakers = set(groups[train_index])
    test_speakers = set(groups[test_index])
    if train_speakers.intersection(test_speakers):
        raise AssertionError("Caller-speaker leakage detected.")
    return train_index, test_index, {
        "fold": int(fold),
        "train_speakers": len(train_speakers),
        "test_speakers": len(test_speakers),
        "test_labels_present": sorted(test_labels),
        "test_labels_missing": sorted(all_labels - test_labels),
    }


def cluster_bootstrap_ci(values, groups, n_resamples=N_BOOTSTRAP, seed=2026):
    """Cluster bootstrap of a conversation-level mean by caller speaker."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    group_sums = np.bincount(inverse, weights=values)
    group_counts = np.bincount(inverse).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0, len(unique_groups), size=(n_resamples, len(unique_groups))
    )
    numerators = group_sums[draws].sum(axis=1)
    denominators = group_counts[draws].sum(axis=1)
    means = numerators / denominators
    return {
        "mean_difference": float(values.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "n_conversations": len(values),
        "n_speakers": len(unique_groups),
        "n_bootstrap": n_resamples,
    }


def cluster_sign_flip_permutation(
    values,
    groups,
    n_permutations=N_PERMUTATIONS,
    seed=2026,
):
    """Speaker-cluster sign-flip test for a conversation-weighted mean."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    group_sums = np.bincount(inverse, weights=values)
    denominator = float(len(values))
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    signs = (
        rng.integers(
            0, 2, size=(n_permutations, len(unique_groups)), dtype=np.int8
        ).astype(np.float32)
        * 2.0
        - 1.0
    )
    permuted = (signs * group_sums.astype(np.float32)).sum(axis=1) / denominator
    p_raw = (
        1 + int(np.count_nonzero(np.abs(permuted) >= abs(observed)))
    ) / (n_permutations + 1)
    return {
        "observed_difference": observed,
        "n_speakers": len(unique_groups),
        "n_permutations": n_permutations,
        "p_raw": float(p_raw),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate human/ASR transcript robustness on HarperValleyBank."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/harper_valley"))
    return parser.parse_args()


def run_experiment(args):
    frame, data_stats = load_harper_valley(args.data_dir)
    train_index, test_index, split_stats = speaker_held_out_split(frame)
    train = frame.iloc[train_index].reset_index(drop=True)
    test = frame.iloc[test_index].reset_index(drop=True)
    y_test = test["task_type"].to_numpy()
    test_groups = test["caller_speaker_id"].to_numpy()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    paired_rows = []
    manifest_paths = []

    for model_name in MODELS:
        for training_source in ("human", "asr"):
            model = build_model(model_name)
            train_start = time.perf_counter()
            model.fit(
                train[f"{training_source}_text"].tolist(),
                train["task_type"].tolist(),
            )
            training_seconds = time.perf_counter() - train_start

            predictions = {}
            inference_seconds = 0.0
            for evaluation_source in ("human", "asr"):
                inference_start = time.perf_counter()
                pred = np.asarray(
                    model.predict(test[f"{evaluation_source}_text"].tolist())
                )
                inference_seconds += time.perf_counter() - inference_start
                predictions[evaluation_source] = pred
                metric_rows.append({
                    "dataset": "harper_valley_bank",
                    "model": model_name,
                    "training_source": training_source,
                    "evaluation_source": evaluation_source,
                    "n_conversations": len(test),
                    "n_test_speakers": int(test["caller_speaker_id"].nunique()),
                    "n_test_intents_present": int(test["task_type"].nunique()),
                    "accuracy": float(accuracy_score(y_test, pred)),
                    "macro_f1_all_eight_tasks": float(
                        f1_score(
                            y_test,
                            pred,
                            labels=TASK_LABELS,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                })

            human_correct = (predictions["human"] == y_test).astype(float)
            asr_correct = (predictions["asr"] == y_test).astype(float)
            difference = asr_correct - human_correct
            bootstrap = cluster_bootstrap_ci(
                difference,
                test_groups,
                seed=stable_permutation_seed(model_name, training_source, "bootstrap"),
            )
            permutation = cluster_sign_flip_permutation(
                difference,
                test_groups,
                seed=stable_permutation_seed(model_name, training_source, "permutation"),
            )
            paired_rows.append({
                "dataset": "harper_valley_bank",
                "model": model_name,
                "training_source": training_source,
                "contrast": "ASR_transcript_minus_human_transcript",
                **bootstrap,
                "permutation_observed_difference": permutation["observed_difference"],
                "permutation_n_speakers": permutation["n_speakers"],
                "permutation_n_permutations": permutation["n_permutations"],
                "permutation_p_raw": permutation["p_raw"],
            })

            manifest = build_run_manifest(
                experiment_name="harper_valley_bank_human_vs_asr_transcript",
                config={
                    "model": model_name,
                    "training_source": training_source,
                    "evaluation_sources": ["human", "asr"],
                    "split": "5-fold stratified group split by caller speaker; selected fold",
                    "split_seed": 2026,
                    "task_labels": TASK_LABELS,
                    "resampling_unit": "caller speaker cluster",
                    "bootstrap_resamples": N_BOOTSTRAP,
                    "permutation_resamples": N_PERMUTATIONS,
                },
                dataset={
                    "name": "HarperValleyBank",
                    "train_conversations": len(train),
                    "test_conversations": len(test),
                    "train_speakers": split_stats["train_speakers"],
                    "test_speakers": split_stats["test_speakers"],
                    "n_task_labels": len(TASK_LABELS),
                    **data_stats,
                },
                model_name=model_name,
                model=model,
                training_seconds=training_seconds,
                inference_seconds=inference_seconds,
                n_inference_examples=2 * len(test),
                extra={
                    "human_test_accuracy": float(
                        accuracy_score(y_test, predictions["human"])
                    ),
                    "asr_test_accuracy": float(
                        accuracy_score(y_test, predictions["asr"])
                    ),
                    "source_repository": (
                        "https://github.com/cricketclub/gridspace-stanford-harper-valley"
                    ),
                    "source_license": "Creative Commons Attribution 4.0 International",
                    "audio_downloaded": False,
                },
            )
            manifest_path = (
                args.output_dir
                / "manifests"
                / f"{model_name}_{training_source}_transcript.json"
            )
            write_run_manifest(manifest, manifest_path)
            manifest_paths.append(str(manifest_path))

    metrics = pd.DataFrame(metric_rows)
    paired = pd.DataFrame(paired_rows)
    paired["permutation_p_holm"] = holm_adjust(
        paired["permutation_p_raw"].to_numpy()
    )

    metrics_path = args.output_dir / "harper_valley_asr_metrics.csv"
    paired_path = args.output_dir / "harper_valley_asr_paired.csv"
    metrics.to_csv(metrics_path, index=False)
    paired.to_csv(paired_path, index=False)

    provenance = {
        "dataset": "HarperValleyBank: A Domain-Specific Spoken Dialog Corpus",
        "source_repository": (
            "https://github.com/cricketclub/gridspace-stanford-harper-valley"
        ),
        "paper": "https://arxiv.org/abs/2010.13929",
        "license": "Creative Commons Attribution 4.0 International",
        "collection_description": (
            "Simulated contact-center calls recorded in Gridspace Mixer; "
            "caller human transcripts are paired with machine-generated ASR transcripts."
        ),
        "unit": "one caller conversation",
        "label": "conversation task_type",
        "transcript_sources": {
            "human": "human_transcript",
            "asr": "transcript",
        },
        "task_labels": TASK_LABELS,
        "data_statistics": data_stats,
        "split_statistics": split_stats,
        "outputs": {
            "metrics": str(metrics_path),
            "paired": str(paired_path),
            "manifests": manifest_paths,
        },
        "audio_downloaded": False,
        "raw_transcripts_committed": False,
    }
    provenance_path = args.output_dir / "harper_valley_data_provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Metrics: {metrics_path}")
    print(f"Paired ASR-vs-human analysis: {paired_path}")
    print(f"Data provenance: {provenance_path}")
    return metrics, paired, provenance


def main():
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
