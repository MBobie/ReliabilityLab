"""Tests for the HarperValleyBank human/ASR transcript protocol."""

import numpy as np

from scripts.evaluate_harper_valley_asr import (
    cluster_bootstrap_ci,
    cluster_sign_flip_permutation,
    parse_conversation,
    word_edit_distance,
)


def test_parse_conversation_uses_only_paired_caller_segments():
    metadata = {
        "caller": {"speaker_id": 17},
        "tasks": [{"task_type": "transfer money"}],
    }
    segments = [
        {
            "speaker_role": "agent",
            "human_transcript": "welcome to the bank",
            "transcript": "welcome to the bank",
        },
        {
            "speaker_role": "caller",
            "human_transcript": "[noise]",
            "transcript": "[noise]",
        },
        {
            "speaker_role": "caller",
            "human_transcript": "I need to transfer money",
            "transcript": "I need to transfer mony",
        },
        {
            "speaker_role": "caller",
            "human_transcript": "please help me",
            "transcript": "please help me",
        },
    ]
    row = parse_conversation(metadata, segments, "call-001")
    assert row["conversation_id"] == "call-001"
    assert row["caller_speaker_id"] == "17"
    assert row["task_type"] == "transfer money"
    assert row["human_text"] == "I need to transfer money please help me"
    assert row["asr_text"] == "I need to transfer mony please help me"
    assert row["caller_turns"] == 2


def test_parse_conversation_rejects_ambiguous_task_labels():
    metadata = {
        "caller": {"speaker_id": 17},
        "tasks": [
            {"task_type": "transfer money"},
            {"task_type": "check balance"},
        ],
    }
    assert parse_conversation(metadata, [], "call-002") is None


def test_word_edit_distance():
    assert word_edit_distance("transfer money now", "transfer mony now") == 1
    assert word_edit_distance("check balance", "check my balance") == 1
    assert word_edit_distance("", "hello") == 1


def test_cluster_bootstrap_and_permutation_are_reproducible():
    values = np.array([1.0, 0.0, -1.0, 1.0, 0.0, 1.0])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    first = cluster_bootstrap_ci(values, groups, n_resamples=500, seed=42)
    second = cluster_bootstrap_ci(values, groups, n_resamples=500, seed=42)
    assert first == second
    permutation = cluster_sign_flip_permutation(
        values, groups, n_permutations=500, seed=42
    )
    assert permutation["n_speakers"] == 3
    assert 0.0 < permutation["p_raw"] <= 1.0
