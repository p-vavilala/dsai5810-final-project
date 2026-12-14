from src.papers import best_match, clean_text, parse_arxiv_feed, split_sentences, title_similarity

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2106.09685v2</id>
    <title>LoRA: Low-Rank Adaptation of
      Large Language Models</title>
    <published>2021-06-17T17:37:18Z</published>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2305.14314v1</id>
    <title>QLoRA: Efficient Finetuning of Quantized LLMs</title>
    <published>2023-05-23T17:50:33Z</published>
  </entry>
</feed>"""


def test_parse_feed_strips_version_and_joins_title():
    entries = parse_arxiv_feed(FEED)
    assert entries[0] == {
        "id": "2106.09685",
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "published": "2021-06-17",
    }


def test_best_match_picks_closest_title():
    entries = parse_arxiv_feed(FEED)
    assert best_match("QLoRA: Efficient Finetuning of Quantized LLMs", entries)["id"] == (
        "2305.14314"
    )


def test_best_match_rejects_unrelated_title():
    assert best_match("Mamba: Linear-Time Sequence Modeling", parse_arxiv_feed(FEED)) is None


def test_title_similarity_ignores_case_and_punctuation():
    assert title_similarity("Mistral 7B", "mistral  7b.") == 1.0


def test_clean_text_joins_hyphens_and_drops_references():
    body = "We intro-\nduce a method.\n" * 40
    raw = body + "References\n[1] Someone. A paper. 2020."
    cleaned = clean_text(raw)
    assert "introduce a method." in cleaned
    assert "Someone" not in cleaned


def test_clean_text_keeps_early_references_word():
    raw = "References to prior work are in Section 2. " + "More text here. " * 20
    assert clean_text(raw).startswith("References to prior work")


def test_split_sentences_keeps_abbreviations_together():
    text = (
        "Prior methods, e.g. LoRA, reduce memory by three times. "
        "Smith et al. report a 2x speedup on A100 GPUs. Short. "
        "Our approach is evaluated on four benchmarks in total."
    )
    sentences = split_sentences(text)
    assert sentences == [
        "Prior methods, e.g. LoRA, reduce memory by three times.",
        "Smith et al. report a 2x speedup on A100 GPUs.",
        "Our approach is evaluated on four benchmarks in total.",
    ]


def test_split_sentences_drops_overlong_fragments():
    assert split_sentences("A" * 700 + ". This sentence is long enough to keep.") == [
        "This sentence is long enough to keep."
    ]
