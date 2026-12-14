import json

import pytest
from fastapi.testclient import TestClient

from src.api import JudgeOutput, create_app, load_library, upload_id

KEY = {"X-API-Key": "k"}
CACHED = {
    "1706.03762": {
        "arxiv_id": "1706.03762",
        "title": "Attention Is All You Need",
        "sentences": ["Transformers use self-attention instead of recurrence."],
    }
}
PDF = b"%PDF-1.7 fake paper bytes"
# Raw page text as a PDF extractor would return it: line breaks, a hyphenated word, references.
FINDINGS = [
    f"Our method reaches {70 + i}.5 percent accuracy on benchmark number {i}." for i in range(30)
]
RAW = (
    "\n".join(FINDINGS[:15])
    + "\nThe sys-\ntem is fast on every single benchmark we tried. "
    + "\n".join(FINDINGS[15:])
)
RAW += "\nReferences\n[1] A. Author. Some cited paper title. 2020."


def fake_pdf_text(text=RAW, title="My Draft Source"):
    def extract(data):
        extract.calls += 1
        return text, title

    extract.calls = 0
    return extract


def make(tmp_path, pdf_text=None, judge_text="{}", **kw):
    calls = []

    def judge(messages):
        calls.append(messages)
        return JudgeOutput(judge_text, 300, 20)

    app = create_app(
        dict(CACHED),
        judge,
        "k",
        library_dir=tmp_path / "lib",
        pdf_text=pdf_text or fake_pdf_text(),
        **kw,
    )
    return TestClient(app), calls


def upload(c, data=PDF, title=None, headers=KEY):
    form = {"title": title} if title else {}
    return c.post(
        "/papers/upload",
        files={"file": ("paper.pdf", data, "application/pdf")},
        data=form,
        headers=headers,
    )


def test_upload_then_check_many_times(tmp_path):
    out = json.dumps({"verdict": "SUPPORTED", "evidence": 1, "reason": "Same number."})
    c, calls = make(tmp_path, judge_text=out)
    r = upload(c)
    assert r.status_code == 200
    info = r.json()
    assert info == {
        "paper_id": upload_id(PDF),
        "title": "My Draft Source",
        "sentences": info["sentences"],
        "already_uploaded": False,
    }
    assert info["paper_id"].startswith("my-") and info["sentences"] >= 30
    listed = c.get("/papers", headers=KEY).json()
    assert {
        "paper_id": info["paper_id"],
        "title": "My Draft Source",
        "source": "uploaded",
    } in listed
    for n in (3, 17):
        claim = f"The method gets {70 + n}.5 percent accuracy on benchmark number {n}."
        r = c.post(
            "/check", json={"paper_id": info["paper_id"], "claim": claim}, headers=KEY
        ).json()
        assert r["verdict"] == "SUPPORTED" and r["paper_title"] == "My Draft Source"
        assert any(f"benchmark number {n}." in e for e in r["evidence"])
    assert len(calls) == 2


def test_upload_uses_the_cached_paper_pipeline(tmp_path):
    c, _ = make(tmp_path)
    pid = upload(c).json()["paper_id"]
    saved = json.loads((tmp_path / "lib" / f"{pid}.json").read_text())
    assert saved["source"] == "uploaded" and set(saved) == {
        "paper_id",
        "title",
        "sentences",
        "source",
    }
    text = " ".join(saved["sentences"])
    assert "system is fast" in text  # hyphenated line break joined
    assert "References" not in text and "cited paper" not in text  # references dropped
    assert not list((tmp_path / "lib").glob("*.pdf"))  # the PDF itself is never stored


def test_reupload_is_idempotent(tmp_path):
    extract = fake_pdf_text()
    c, _ = make(tmp_path, pdf_text=extract)
    first = upload(c).json()
    second = upload(c, title="Another name").json()
    assert second["paper_id"] == first["paper_id"] and second["already_uploaded"]
    assert second["title"] == "My Draft Source" and extract.calls == 1


def test_title_fallbacks(tmp_path):
    c, _ = make(tmp_path, pdf_text=fake_pdf_text(title=None))
    assert upload(c, title="  Given Title ").json()["title"] == "Given Title"
    assert upload(c, data=PDF + b"2").json()["title"] == "paper"


def test_rejects_non_pdf_unreadable_and_short(tmp_path):
    c, _ = make(tmp_path)
    assert upload(c, data=b"hello, not a pdf").status_code == 400

    def broken(data):
        raise ValueError("bad xref")

    c2, _ = make(tmp_path / "b", pdf_text=broken)
    assert upload(c2).status_code == 400
    c3, _ = make(tmp_path / "c", pdf_text=fake_pdf_text(text="Only one short sentence here."))
    r = upload(c3)
    assert r.status_code == 422 and "scanned" in r.json()["detail"]
    assert not (tmp_path / "c" / "lib").exists()


def test_rejects_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr("src.api.MAX_PDF_BYTES", 10)
    c, _ = make(tmp_path)
    assert upload(c).status_code == 413


def test_upload_and_delete_need_key(tmp_path):
    c, _ = make(tmp_path)
    assert upload(c, headers={}).status_code == 401
    pid = upload(c).json()["paper_id"]
    assert c.delete(f"/papers/{pid}").status_code == 401


def test_delete_only_uploaded(tmp_path):
    c, _ = make(tmp_path)
    pid = upload(c).json()["paper_id"]
    assert c.delete("/papers/1706.03762", headers=KEY).status_code == 403
    assert c.delete("/papers/nope", headers=KEY).status_code == 404
    assert c.delete(f"/papers/{pid}", headers=KEY).json() == {"deleted": pid}
    assert not (tmp_path / "lib" / f"{pid}.json").exists()
    assert pid not in {p["paper_id"] for p in c.get("/papers", headers=KEY).json()}
    claim = {"paper_id": pid, "claim": "A claim that is long enough."}
    assert c.post("/check", json=claim, headers=KEY).status_code == 404


def test_library_survives_restart_and_syncs_between_containers(tmp_path):
    commits, reloads = [], []
    hooks = {
        "reload_library": lambda: reloads.append(1),
        "commit_library": lambda: commits.append(1),
    }
    a, _ = make(tmp_path, **hooks)
    pid = upload(a).json()["paper_id"]
    assert commits == [1] and reloads
    # A second container (or a restart after a cold start) sees the upload from the volume.
    b, _ = make(tmp_path)
    claim = {"paper_id": pid, "claim": "The method reaches 71.5 percent accuracy."}
    assert b.post("/check", json=claim, headers=KEY).status_code == 200
    # Deleted in one container -> gone in the other on its next sync.
    a.delete(f"/papers/{pid}", headers=KEY)
    assert len(commits) == 2
    assert b.post("/check", json=claim, headers=KEY).status_code == 404


def test_load_library_skips_broken_files(tmp_path):
    assert load_library(None) == {} and load_library(tmp_path / "missing") == {}
    (tmp_path / "my-broken.json").write_text("{not json")
    (tmp_path / "my-0123456789.json").write_text(
        json.dumps(
            {"paper_id": "my-0123456789", "title": "T", "sentences": ["s"], "source": "uploaded"}
        )
    )
    assert list(load_library(tmp_path)) == ["my-0123456789"]


@pytest.mark.parametrize("pid", ["1706.03762"])
def test_cached_papers_unaffected_without_library(pid):
    c = TestClient(create_app(dict(CACHED), lambda m: JudgeOutput("{}", 1, 1), "k"))
    assert [p["source"] for p in c.get("/papers", headers=KEY).json()] == ["arxiv"]
