import json

from src.evidence import BM25, tokenize
from src.judge import build_messages, output_schema, parse_verdict, target_json

SENTENCES = [
    "Transformers use self-attention instead of recurrence.",
    "Our model achieves 28.4 BLEU on WMT 2014 English-to-German.",
    "Training took 3.5 days on eight P100 GPUs.",
    "Dropout of 0.1 was applied to each sub-layer output.",
]


def test_tokenize_drops_stopwords_and_keeps_decimals():
    assert tokenize("The model got 28.4 BLEU on WMT") == ["model", "got", "28.4", "bleu", "wmt"]


def test_bm25_ranks_matching_sentence_first():
    bm25 = BM25(SENTENCES)
    scores = bm25.scores("model reaches 28.4 BLEU on WMT German")
    assert max(range(len(scores)), key=scores.__getitem__) == 1


def test_top_k_returns_paper_order():
    assert BM25(SENTENCES).top_k("GPUs days BLEU", k=2) == [1, 2]


def test_top_k_handles_unknown_words():
    assert BM25(SENTENCES).top_k("zebra", k=2) == [0, 1]


def test_messages_number_evidence_from_one():
    messages = build_messages("Attention", "A claim.", ["First.", "Second."])
    assert messages[0]["role"] == "system"
    assert "1. First.\n2. Second." in messages[1]["content"]
    assert messages[1]["content"].endswith("Claim: A claim.")


def test_target_json_round_trips():
    text = target_json("SUPPORTED", 2, "States 28.4 BLEU.")
    assert parse_verdict(text, 3).verdict == "SUPPORTED"
    assert json.loads(text)["evidence"] == 2


def test_schema_requires_all_fields():
    assert set(output_schema()["required"]) == {"verdict", "evidence", "reason"}


def test_parse_rejects_garbage():
    v = parse_verdict("I think it's true", 3)
    assert not v.valid and v.verdict == "NOT_ENOUGH_INFO"


def test_parse_rejects_unknown_verdict():
    v = parse_verdict(json.dumps({"verdict": "TRUE", "evidence": 1, "reason": ""}), 3)
    assert not v.valid and "unknown verdict" in v.problem


def test_parse_rejects_evidence_out_of_range():
    v = parse_verdict(json.dumps({"verdict": "SUPPORTED", "evidence": 7, "reason": "x"}), 3)
    assert not v.valid and v.verdict == "NOT_ENOUGH_INFO"


def test_parse_nei_ignores_evidence():
    v = parse_verdict(json.dumps({"verdict": "NOT_ENOUGH_INFO", "evidence": 2, "reason": "x"}), 3)
    assert v.valid and v.evidence is None


def test_final_answer_drops_thinking_and_keeps_last_json():
    from src.judge import final_answer

    text = 'Let me think {"x": 1}</think>\n\nSure: {"verdict": "SUPPORTED", "evidence": 2}'
    assert final_answer(text) == '{"verdict": "SUPPORTED", "evidence": 2}'
    assert final_answer("no json here") == "no json here"
    assert final_answer('{"a": 1}') == '{"a": 1}'


def test_adapt_messages_merges_system_and_adds_format():
    from src.judge import FORMAT_HINT, adapt_messages, build_messages

    msgs = build_messages("T", "claim", ["s1"])
    merged = adapt_messages(msgs, merge_system=True, format_hint=True)
    assert len(merged) == 1 and merged[0]["role"] == "user"
    assert FORMAT_HINT in merged[0]["content"] and "claim" in merged[0]["content"]
    same = adapt_messages(msgs, merge_system=False, format_hint=False)
    assert same == msgs


def test_judge_configs():
    import pytest

    from src import judge_configs

    think = judge_configs.get("qwen3-4b-think")
    assert think["thinking"] and not think["constrained"] and think["llm_kwargs"] == {}
    assert judge_configs.get("mistral-24b")["constrained"]
    assert set(judge_configs.JUDGES) == {
        "qwen3-4b-think",
        "r1-distill-7b",
        "qwen3-8b",
        "mistral-24b",
    }
    with pytest.raises(KeyError):
        judge_configs.get("nope")
