import pytest

from src.demo import format_result, paper_choices, score_round, scoreboard

RESULT = {
    "verdict": "EXAGGERATED",
    "reason": "Paper says 3x, claim says 10x.",
    "quote": "It is 3x faster on <small> data.",
    "evidence": ["Intro sentence.", "It is 3x faster on <small> data."],
    "grounded": True,
    "paper_title": "Some Paper",
    "latency_ms": 2100.0,
    "prompt_tokens": 550,
    "output_tokens": 43,
}


def test_paper_choices_sorted_by_title():
    papers = [{"paper_id": "2", "title": "beta"}, {"paper_id": "1", "title": "Alpha"}]
    assert paper_choices(papers) == [("Alpha (1)", "1"), ("beta (2)", "2")]


def test_format_result_highlights_quote_and_escapes():
    out = format_result(RESULT)
    assert "EXAGGERATED" in out and "&lt;small&gt;" in out
    assert out.count("<mark") == 1 and "cited" in out and "2.1 s" in out
    assert "not grounded" not in out
    assert "not grounded" in format_result({**RESULT, "grounded": False, "quote": None})


def test_score_round():
    scores, msg = score_round({}, "EXAGGERATED", "EXAGGERATED")
    assert scores == {"detective": 1} and "saw through" in msg
    scores, msg = score_round(scores, "CONTRADICTED", "SUPPORTED")
    assert scores == {"detective": 1, "player": 1} and "fooled" in msg
    assert scoreboard(scores) == "Detective 1 : 1 You"
    with pytest.raises(ValueError):
        score_round({}, "MAYBE", "SUPPORTED")


def test_paper_choices_marks_uploaded_papers():
    papers = [{"paper_id": "my-0123456789", "title": "My Paper", "source": "uploaded"}]
    assert paper_choices(papers) == [("My Paper (your PDF)", "my-0123456789")]


def test_upload_messages():
    from src.demo import upload_error, upload_message

    info = {"paper_id": "my-0123456789", "title": "T", "sentences": 40, "already_uploaded": True}
    assert "Already in your library" in upload_message(info) and "40 sentences" in upload_message(
        info
    )
    assert "Added" in upload_message({**info, "already_uploaded": False})
    assert (
        upload_error(400, '{"detail": "file is not a PDF"}')
        == "Upload failed (400): file is not a PDF"
    )
    assert upload_error(500, "boom") == "Upload failed (500): boom"
