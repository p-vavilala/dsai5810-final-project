import pytest

from src.metrics import score, summarize_run


def test_perfect_score():
    labels = ["SUPPORTED", "EXAGGERATED", "CONTRADICTED", "NOT_ENOUGH_INFO"]
    s = score(labels, labels)
    assert s["accuracy"] == 1.0 and s["macro_f1"] == 1.0


def test_confusion_and_recall():
    gold = ["SUPPORTED", "SUPPORTED", "EXAGGERATED", "CONTRADICTED"]
    pred = ["SUPPORTED", "EXAGGERATED", "EXAGGERATED", "EXAGGERATED"]
    s = score(gold, pred)
    assert s["accuracy"] == 0.5
    assert s["confusion"]["CONTRADICTED"]["EXAGGERATED"] == 1
    assert s["per_label"]["SUPPORTED"]["recall"] == 0.5
    assert s["per_label"]["EXAGGERATED"]["precision"] == pytest.approx(1 / 3)
    # NOT_ENOUGH_INFO has no gold examples, so it is left out of macro-F1.
    assert s["per_label"]["NOT_ENOUGH_INFO"]["support"] == 0


def test_unknown_prediction_counts_wrong():
    s = score(["SUPPORTED"], ["MAYBE"])
    assert s["accuracy"] == 0.0 and s["macro_f1"] == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score(["SUPPORTED"], [])


def test_empty_inputs():
    assert score([], [])["accuracy"] == 0.0


def test_summarize_run_adds_grounding_stats():
    items = [
        {"label": "SUPPORTED", "retrieval_hit": True},
        {"label": "NOT_ENOUGH_INFO", "retrieval_hit": False},
    ]
    results = [
        {
            "verdict": "SUPPORTED",
            "valid": True,
            "problem": "",
            "prompt_tokens": 300,
            "output_tokens": 30,
        },
        {
            "verdict": "NOT_ENOUGH_INFO",
            "valid": False,
            "problem": "bad evidence 9",
            "prompt_tokens": 100,
            "output_tokens": 10,
        },
    ]
    s = summarize_run(items, results)
    assert s["valid_rate"] == 0.5
    assert s["retrieval_hit_rate"] == 0.5
    assert s["problems"] == {"bad evidence 9": 1}
    assert s["mean_prompt_tokens"] == 200
