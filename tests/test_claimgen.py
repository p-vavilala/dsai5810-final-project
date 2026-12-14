from src.claimgen import (
    LABELS,
    build_request,
    build_user_prompt,
    is_candidate,
    output_schema,
    pick_candidates,
    split_for,
    validate_claims,
)

FINDING = "Our model reaches 28.4 BLEU and improves the previous best result by 2 points."
BACKGROUND = "Recurrent networks process tokens one position at a time in a fixed order."


def make_paper(n_findings=3):
    sentences = [BACKGROUND] + [
        f"{FINDING} Variant {i} uses more layers." for i in range(n_findings)
    ]
    return {"arxiv_id": "1706.03762", "title": "Attention Is All You Need", "sentences": sentences}


def test_is_candidate_needs_a_finding():
    assert is_candidate(FINDING)
    assert not is_candidate(BACKGROUND)


def test_is_candidate_ignores_citation_numbers():
    assert not is_candidate("Many prior encoder decoder models exist for translation [38, 24, 15].")


def test_is_candidate_rejects_math_debris():
    assert not is_candidate("h_t = W x_t + b , 3 x 4 = 12 ; ( a + b ) ^ 2 , 7 %")


def test_pick_candidates_caps_and_keeps_order():
    sentences = [f"{FINDING} Case {i} differs in size." for i in range(40)]
    picked = pick_candidates(sentences, k=10)
    assert len(picked) == 10
    assert [i for i, _ in picked] == sorted(i for i, _ in picked)
    assert picked == pick_candidates(sentences, k=10)


def test_pick_candidates_returns_all_when_few():
    assert [i for i, _ in pick_candidates(make_paper()["sentences"])] == [1, 2, 3]


def test_split_is_stable_and_roughly_balanced():
    ids = [f"2401.{i:05d}" for i in range(1000)]
    splits = [split_for(i) for i in ids]
    assert splits == [split_for(i) for i in ids]
    assert 0.15 < splits.count("eval") / len(splits) < 0.25


def test_schema_lists_all_labels():
    item = output_schema()["properties"]["claims"]["items"]
    assert item["properties"]["label"]["enum"] == list(LABELS)
    assert item["additionalProperties"] is False


def test_request_uses_batch_shape():
    request = build_request(make_paper())
    assert request["custom_id"] == "1706_03762"
    assert request["params"]["output_config"]["format"]["type"] == "json_schema"
    assert "[1] " in request["params"]["messages"][0]["content"]


def test_user_prompt_numbers_sentences():
    prompt = build_user_prompt("T", [(4, "A finding."), (9, "Another.")])
    assert "[4] A finding." in prompt and "[9] Another." in prompt


def test_validate_keeps_good_and_drops_bad():
    paper = make_paper()
    raw = {
        "claims": [
            {
                "source_index": 1,
                "claim": "The model gets 28.4 BLEU on WMT.",
                "label": "SUPPORTED",
                "explanation": "Same number.",
            },
            {
                "source_index": 1,
                "claim": "The model gets 50 BLEU on all tasks.",
                "label": "EXAGGERATED",
                "explanation": "Inflated.",
            },
            {
                "source_index": None,
                "claim": "Training used 64 TPUv3 chips in total.",
                "label": "NOT_ENOUGH_INFO",
                "explanation": "Not stated.",
            },
            {
                "source_index": 0,
                "claim": "Recurrent nets are sequential by design.",
                "label": "SUPPORTED",
                "explanation": "Not a candidate.",
            },
            {
                "source_index": 2,
                "claim": "It is worse than older models overall.",
                "label": "NOT_ENOUGH_INFO",
                "explanation": "NEI must have no source.",
            },
            {
                "source_index": 2,
                "claim": "Short claim.",
                "label": "CONTRADICTED",
                "explanation": "",
            },
            {
                "source_index": 2,
                "claim": "The model gets 28.4 BLEU on WMT.",
                "label": "SUPPORTED",
                "explanation": "Duplicate.",
            },
            {
                "source_index": 2,
                "claim": "Something with a made up verdict here.",
                "label": "MAYBE",
                "explanation": "",
            },
        ]
    }
    records, dropped = validate_claims(paper, raw)
    assert [r["label"] for r in records] == ["SUPPORTED", "EXAGGERATED", "NOT_ENOUGH_INFO"]
    assert records[0]["source_sentence"] == paper["sentences"][1]
    assert records[2]["source_sentence"] is None
    assert records[0]["split"] == split_for("1706.03762")
    assert len(dropped) == 5
