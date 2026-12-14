import json

from fastapi.testclient import TestClient

from src.api import JudgeOutput, JudgeUnavailable, create_app

PAPERS = {
    "1706.03762": {
        "arxiv_id": "1706.03762",
        "title": "Attention Is All You Need",
        "sentences": [
            "Transformers use self-attention instead of recurrence.",
            "Our model achieves 28.4 BLEU on WMT 2014 English-to-German.",
            "Training took 3.5 days on eight P100 GPUs.",
        ],
    }
}
KEY = {"X-API-Key": "k"}


def fake_judge(text):
    calls = []

    def judge(messages):
        calls.append(messages)
        return JudgeOutput(text, 321, 25)

    judge.calls = calls
    return judge


def client(text, api_key="k"):
    judge = fake_judge(text)
    return TestClient(create_app(PAPERS, judge, api_key)), judge


def body(claim="The Transformer gets 28.4 BLEU on WMT German.", **extra):
    return {"paper_id": "1706.03762", "claim": claim, **extra}


def test_health_needs_no_key():
    c, _ = client("{}")
    assert c.get("/health").json() == {"status": "ok", "papers": 1}


def test_key_required():
    c, _ = client("{}")
    assert c.post("/check", json=body()).status_code == 401
    assert c.get("/papers", headers={"X-API-Key": "wrong"}).status_code == 401


def test_papers_list():
    c, _ = client("{}")
    assert c.get("/papers", headers=KEY).json() == [
        {"paper_id": "1706.03762", "title": "Attention Is All You Need", "source": "arxiv"}
    ]


def test_check_returns_grounded_quote():
    out = json.dumps({"verdict": "SUPPORTED", "evidence": 2, "reason": "Same BLEU."})
    c, judge = client(out)
    r = c.post("/check", json=body(top_k=2), headers=KEY).json()
    assert r["verdict"] == "SUPPORTED" and r["grounded"]
    assert r["quote"] == r["evidence"][1]
    assert "28.4 BLEU" in r["quote"]
    assert r["prompt_tokens"] == 321
    assert len(judge.calls) == 1 and judge.calls[0][0]["role"] == "system"


def test_check_flags_ungrounded_output():
    c, _ = client("not json")
    r = c.post("/check", json=body(), headers=KEY).json()
    assert r["verdict"] == "NOT_ENOUGH_INFO" and not r["grounded"] and r["quote"] is None


def test_check_validates_input():
    c, _ = client("{}")
    assert c.post("/check", json=body(claim="short"), headers=KEY).status_code == 422
    assert c.post("/check", json=body(claim="x" * 501), headers=KEY).status_code == 422
    assert c.post("/check", json=body(top_k=50), headers=KEY).status_code == 422
    unknown = {"paper_id": "0000.00000", "claim": "A claim that is long enough."}
    assert c.post("/check", json=unknown, headers=KEY).status_code == 404


def test_open_mode_without_key():
    out = json.dumps({"verdict": "NOT_ENOUGH_INFO", "evidence": None, "reason": "x"})
    c, _ = client(out, api_key=None)
    assert c.post("/check", json=body()).status_code == 200


def test_check_returns_503_when_judge_is_down():
    def down(messages):
        raise JudgeUnavailable("cold start")

    c = TestClient(create_app(PAPERS, down, "k"))
    r = c.post("/check", json=body(), headers=KEY)
    assert r.status_code == 503 and "starting up" in r.json()["detail"]


def test_check_searches_without_title_but_judge_sees_full_claim():
    out = json.dumps({"verdict": "SUPPORTED", "evidence": 1, "reason": "Same."})
    c, judge = client(out)
    claim = "Attention Is All You Need reports that training took 3.5 days."
    r = c.post("/check", json=body(claim, top_k=1), headers=KEY).json()
    assert r["evidence"] == ["Training took 3.5 days on eight P100 GPUs."]
    assert claim in judge.calls[0][1]["content"]
