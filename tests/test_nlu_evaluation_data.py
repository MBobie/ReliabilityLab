"""Tests for the contributor-held-out NLU Evaluation Data benchmark."""
import pandas as pd
from scripts.evaluate_nlu_evaluation_data import contributor_splits, filter_fold_leakage, load_nlu_data

def test_load_nlu_data_uses_semicolon_and_quality_screen(tmp_path):
    source = tmp_path / "nlu.csv"
    pd.DataFrame({
        "userid": ["u1", "u2", "u3", "u4", "u5", "u6"],
        "answerid": ["1", "2", "3", "4", "5", "6"],
        "scenario": ["alarm"] * 6, "intent": ["set"] * 6,
        "status": ["null", "IRR_X", "null", "null", "null", "null"],
        "answer_annotation": [""] * 6, "notes": [""] * 6,
        "suggested_entities": [""] * 6,
        "answer_normalised": ["set alarm one", "bad", "set alarm three", "set alarm four", "set alarm five", "set alarm six"],
        "answer": ["Set alarm one!", "bad", "Set alarm three!", "Set alarm four!", "Set alarm five!", "Set alarm six!"],
        "question": ["alarm prompt"] * 6,
    }).to_csv(source, sep=";", index=False)
    data = load_nlu_data(source)
    assert len(data) == 5
    assert data["label"].unique().tolist() == ["alarm::set"]
    assert data["group"].nunique() == 5

def test_contributor_splits_are_group_disjoint_and_reproducible():
    rows = [{"group": f"user-{g}", "label": label, "answer": f"{g}-{label}",
             "answer_normalised": f"{g}-{label}", "prompt": "shared prompt"}
            for g in range(10) for label in ("a", "b")]
    data = pd.DataFrame(rows)
    first = contributor_splits(data, n_splits=5, random_state=19)
    second = contributor_splits(data, n_splits=5, random_state=19)
    assert len(first) == 5
    for (tr_a, te_a), (tr_b, te_b) in zip(first, second, strict=True):
        assert tr_a.tolist() == tr_b.tolist()
        assert te_a.tolist() == te_b.tolist()
        assert set(data.iloc[tr_a]["group"]).isdisjoint(set(data.iloc[te_a]["group"]))

def test_filter_fold_leakage_removes_paired_overlap_from_common_test_set():
    data = pd.DataFrame({
        "group": ["a", "b", "c", "d", "e", "f"], "label": ["x"] * 6,
        "answer": ["shared", "train", "unique one", "unique two", "unique three", "unique four"],
        "answer_normalised": ["shared", "train", "normalized one", "normalized two", "normalized three", "normalized four"],
        "prompt": ["p"] * 6,
    })
    _, test, removed = filter_fold_leakage(data, [0, 1], [2, 3, 4, 5])
    assert removed == 0 and len(test) == 4
    data.loc[2, "answer"] = "SHARED"
    _, test, removed = filter_fold_leakage(data, [0, 1], [2, 3, 4, 5])
    assert removed == 1 and len(test) == 3
