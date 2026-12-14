import json

from src.eval_data import load_jsonl, make_items, papers_by_id

PAPER = {
    "arxiv_id": "1706.03762",
    "title": "Attention Is All You Need",
    "sentences": [
        "Transformers use self-attention instead of recurrence.",
        "Our model achieves 28.4 BLEU on WMT 2014 English-to-German.",
        "Training took 3.5 days on eight P100 GPUs.",
        "Dropout of 0.1 was applied to each sub-layer output.",
    ],
}


def claim(text, label, src):
    return {
        "arxiv_id": PAPER["arxiv_id"],
        "title": PAPER["title"],
        "claim": text,
        "label": label,
        "source_index": src,
    }


def test_items_find_source_sentence():
    items = make_items(
        [claim("It gets 28.4 BLEU on WMT German.", "SUPPORTED", 1)], {PAPER["arxiv_id"]: PAPER}, k=2
    )
    item = items[0]
    assert item["retrieval_hit"]
    assert item["evidence"][item["evidence_pos"] - 1] == PAPER["sentences"][1]
    assert item["messages"][1]["content"].endswith("Claim: It gets 28.4 BLEU on WMT German.")


def test_items_report_retrieval_miss():
    items = make_items([claim("Zebra quokka.", "SUPPORTED", 3)], {PAPER["arxiv_id"]: PAPER}, k=1)
    assert items[0]["evidence_pos"] is None and not items[0]["retrieval_hit"]


def test_nei_claims_count_as_hits():
    items = make_items(
        [claim("Uses Adafactor.", "NOT_ENOUGH_INFO", None)], {PAPER["arxiv_id"]: PAPER}, k=2
    )
    assert items[0]["retrieval_hit"] and items[0]["evidence_pos"] is None


def test_loaders(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps(PAPER))
    (tmp_path / "c.jsonl").write_text(json.dumps({"a": 1}) + "\n\n" + json.dumps({"a": 2}) + "\n")
    assert list(papers_by_id(tmp_path)) == ["1706.03762"]
    assert load_jsonl(tmp_path / "c.jsonl") == [{"a": 1}, {"a": 2}]


def test_make_items_remove_title_changes_search_not_claim():
    from src.eval_data import make_items

    papers = {
        "p": {
            "sentences": [
                "Great Paper Title is about many things in general.",
                "Training took 3 days on 8 GPUs.",
            ]
        }
    }
    claim = {
        "arxiv_id": "p",
        "title": "Great Paper Title",
        "claim": "Great Paper Title reports that training took 3 days.",
        "label": "SUPPORTED",
        "source_index": 1,
    }
    item = make_items([claim], papers, k=1, remove_title=True)[0]
    assert item["evidence"] == ["Training took 3 days on 8 GPUs."]
    assert item["claim"] == claim["claim"] and item["retrieval_hit"]
