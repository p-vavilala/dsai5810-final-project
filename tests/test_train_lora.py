import json

from src.train_lora import short_reason, training_examples


def item(label, pos, hit=True):
    return {
        "messages": [{"role": "user", "content": "x"}],
        "label": label,
        "evidence_pos": pos,
        "retrieval_hit": hit,
    }


def test_short_reason_truncates():
    assert short_reason("a b c", 5) == "a b c"
    assert short_reason("one two three four", 2) == "one two."


def test_examples_skip_retrieval_misses():
    items = [
        item("SUPPORTED", 2),
        item("EXAGGERATED", None, hit=False),
        item("NOT_ENOUGH_INFO", None),
    ]
    out = training_examples(items, ["Same number.", "Inflated.", "Not covered."])
    assert [e["label"] for e in out] == ["SUPPORTED", "NOT_ENOUGH_INFO"]
    assert json.loads(out[0]["target"]) == {
        "verdict": "SUPPORTED",
        "evidence": 2,
        "reason": "Same number.",
    }
    assert json.loads(out[1]["target"])["evidence"] is None
