"""Tests for the external Bitext tagged-variation data protocol."""

import pandas as pd
import pytest

from scripts.evaluate_bitext_tagged_variation import (
    collapse_tagged_rows,
    evaluate_tag_subsets,
    prepare_bitext_data,
    tag_subset_counts,
)


def test_collapse_tagged_rows_unions_tags_and_reports_duplicates():
    frame = pd.DataFrame({
        "utterance": ["Hello   there", "hello there", "check balance"],
        "intent": ["greeting", "greeting", "balance"],
        "tags": ["B", "BZ", "BL"],
    })
    collapsed, stats = collapse_tagged_rows(
        frame, "toy", drop_conflicts=False
    )
    assert len(collapsed) == 2
    greeting = collapsed.loc[
        collapsed["intent"] == "greeting"
    ].iloc[0]
    assert set(greeting["tags"]) == {"B", "Z"}
    assert stats["duplicate_rows_collapsed"] == 1
    assert stats["conflicting_texts_excluded"] == 0


def test_prepare_bitext_data_removes_overlap_and_conflicting_eval_labels():
    train = pd.DataFrame({
        "utterance": ["hello there", "check balance"],
        "intent": ["greeting", "balance"],
        "tags": ["B", "BL"],
    })
    evaluation = pd.DataFrame({
        "utterance": [
            "HELLO   THERE",
            "noisy phrase",
            "noisy phrase",
            "lexical phrase",
            "ambiguous phrase",
            "ambiguous phrase",
        ],
        "intent": [
            "greeting",
            "greeting",
            "greeting",
            "balance",
            "greeting",
            "balance",
        ],
        "tags": ["B", "BZ", "B", "BL", "B", "BZ"],
    })

    clean_train, clean_eval, stats = prepare_bitext_data(
        train, evaluation, expected_intents=2
    )
    assert len(clean_train) == 2
    assert set(clean_eval["utterance"]) == {"noisy phrase", "lexical phrase"}
    assert stats["exact_normalized_train_evaluation_overlaps_removed"] == 1
    assert stats["evaluation_before_overlap_filter"]["conflicting_texts_excluded"] == 1
    assert stats["evaluation_rows_after_filters"] == 2


def test_bitext_tag_subset_counts_are_overlapping():
    frame = pd.DataFrame({
        "utterance": ["one", "two", "three"],
        "intent": ["a", "b", "c"],
        "tags": ["BZL", "BL", "B"],
    })
    counts = tag_subset_counts(frame)
    assert counts["all_deduplicated"] == 3
    assert counts["Z_error_or_typo_tagged"] == 1
    assert counts["without_Z_tag"] == 2
    assert counts["L_lexical_variation_tagged"] == 2
    assert counts["Z_and_L_tagged"] == 1


def test_evaluate_tag_subsets_reports_metrics_for_nonempty_groups():
    frame = pd.DataFrame({
        "utterance": ["one", "two", "three"],
        "intent": ["a", "b", "c"],
        "tags": ["BZL", "BL", "B"],
    })
    predictions = ["a", "b", "c"]
    rows = evaluate_tag_subsets(
        frame,
        predictions,
        "toy",
        "word_char_tfidf_svm",
        "all_tagged_training",
    )
    by_name = {row["evaluation_subset"]: row for row in rows}
    assert by_name["all_deduplicated"]["accuracy"] == pytest.approx(1.0)
    assert by_name["Z_error_or_typo_tagged"]["n_examples"] == 1
    assert by_name["L_lexical_variation_tagged"]["n_examples"] == 2
