import pytest

from src.handcheck import resolve, sample, to_rows
from src.judge import LABELS


def claims(n_per_label=30):
    return [
        {"title": "P", "claim": f"{lab} claim {i}", "label": lab, "source_sentence": None}
        for lab in LABELS
        for i in range(n_per_label)
    ]


def test_sample_is_stratified_and_stable():
    picked = sample(claims(), per_label=5)
    assert len(picked) == 20
    assert {lab: sum(p["label"] == lab for p in picked) for lab in LABELS} == dict.fromkeys(
        LABELS, 5
    )
    assert picked == sample(claims(), per_label=5)


def test_sample_handles_small_pools():
    assert len(sample(claims(2), per_label=5)) == 8


def test_rows_have_blank_human_label():
    row = to_rows(sample(claims(1), per_label=1))[0]
    assert row["human_label"] == "" and row["source_sentence"] == ""


def test_resolve_counts_marks():
    rows = [
        {"id": 1, "label": "SUPPORTED", "human_label": "ok"},
        {"id": 2, "label": "EXAGGERATED", "human_label": "SUPPORTED"},
        {"id": 3, "label": "CONTRADICTED", "human_label": "drop"},
        {"id": 4, "label": "NOT_ENOUGH_INFO", "human_label": ""},
        {"id": 5, "label": "SUPPORTED", "human_label": "SUPPORTED"},
    ]
    gold, stats = resolve(rows)
    assert [g["gold_label"] for g in gold] == ["SUPPORTED", "SUPPORTED", "SUPPORTED"]
    assert stats == {
        "checked": 4,
        "agree": 2,
        "changed": 1,
        "dropped": 1,
        "blank": 1,
        "agreement": 0.5,
    }


def test_resolve_rejects_typos():
    with pytest.raises(ValueError):
        resolve([{"id": 1, "label": "SUPPORTED", "human_label": "yes"}])


def test_apply_answer_sets_label():
    from src.handcheck import apply_answer

    rows = [{"id": "7", "human_label": ""}, {"id": "9", "human_label": ""}]
    assert apply_answer(rows, 9, "exaggerated")[1]["human_label"] == "EXAGGERATED"


def test_apply_answer_rejects_bad_input():
    from src.handcheck import apply_answer

    with pytest.raises(ValueError):
        apply_answer([{"id": "1", "human_label": ""}], "1", "yes")
    with pytest.raises(KeyError):
        apply_answer([{"id": "1", "human_label": ""}], "2", "OK")


def test_review_sample_attaches_second_label():
    from src.handcheck import review_sample

    rows = review_sample(claims(1), ["SUPPORTED", "SUPPORTED", None, "NOT_ENOUGH_INFO"], [1, 2])
    assert sorted(r["id"] for r in rows) == [1, 2]
    by_id = {r["id"]: r for r in rows}
    assert by_id[1]["second_label"] == "SUPPORTED" and by_id[2]["second_label"] is None
    assert to_rows(rows)[0]["second_label"] in ("SUPPORTED", "")
