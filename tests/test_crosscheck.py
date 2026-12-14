from src.crosscheck import blind_evidence, build_messages, compare, review_ids

PAPER = {
    "arxiv_id": "x",
    "title": "T",
    "sentences": [
        "Transformers use self-attention instead of recurrence.",
        "Our model achieves 28.4 BLEU on WMT 2014 English-to-German.",
        "Training took 3.5 days on eight P100 GPUs.",
        "Dropout of 0.1 was applied to each sub-layer output.",
    ],
}


def test_blind_evidence_adds_source_without_marking():
    claim = {"claim": "zebra quokka", "source_index": 3, "title": "T"}
    evidence = blind_evidence(claim, PAPER, k=1)
    assert evidence == [PAPER["sentences"][0], PAPER["sentences"][3]]


def test_blind_evidence_for_nei_has_no_extra_sentence():
    claim = {"claim": "BLEU WMT", "source_index": None, "title": "T"}
    assert blind_evidence(claim, PAPER, k=2) == PAPER["sentences"][:2]


def test_messages_never_include_label():
    claim = {"claim": "A claim.", "title": "T", "label": "EXAGGERATED", "explanation": "secret"}
    text = str(build_messages(claim, ["S."]))
    assert "EXAGGERATED" not in text.split("Labels:")[-1].split("Claim:")[-1]
    assert "secret" not in text


def test_compare_and_review():
    claims = [{"label": lab} for lab in ["SUPPORTED", "EXAGGERATED", "CONTRADICTED", "SUPPORTED"]]
    second = ["SUPPORTED", "SUPPORTED", None, "SUPPORTED"]
    stats = compare(claims, second)
    assert stats["n"] == 3 and stats["missing"] == 1
    assert stats["agreement"] == 2 / 3
    assert stats["agreement_by_generator_label"]["EXAGGERATED"] == 0.0
    assert review_ids(claims, second, spot=1)[:2] == [1, 2]
    assert len(review_ids(claims, second, spot=1)) == 3


def test_review_caps_disagreements_per_label():
    claims = [{"label": "EXAGGERATED"}] * 50 + [{"label": "SUPPORTED"}] * 20
    second = ["CONTRADICTED"] * 50 + ["SUPPORTED"] * 20
    ids = review_ids(claims, second, spot=5, cap=10)
    assert sum(i < 50 for i in ids) == 10
    assert sum(i >= 50 for i in ids) == 5
