"""Demo page for Claim Detective: check a claim, or play "Fool the detective".

Run: uv run --extra demo python -m src.demo   (opens http://127.0.0.1:7860)
Calls the deployed API; the key comes from $CLAIM_API_KEY or notes/.api_key.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

from src.judge import LABELS

API_URL = os.environ.get(
    "CLAIM_API_URL", "https://p-vavilala--claim-detective-api-api.us-east.modal.run"
)
VERDICT_COLORS = {
    "SUPPORTED": "#2e7d32",
    "EXAGGERATED": "#ef6c00",
    "CONTRADICTED": "#c62828",
    "NOT_ENOUGH_INFO": "#546e7a",
}
WARMING_UP = "The detective is waking up (cold start, about 3 minutes). Try again in a minute."


def paper_choices(papers: list[dict]) -> list[tuple[str, str]]:
    """Dropdown entries (label, paper_id), sorted by title; uploaded papers are marked."""
    return [
        (
            f"{p['title']} (your PDF)"
            if p.get("source") == "uploaded"
            else f"{p['title']} ({p['paper_id']})",
            p["paper_id"],
        )
        for p in sorted(papers, key=lambda p: p["title"].lower())
    ]


def format_result(r: dict) -> str:
    """HTML card: verdict, reason, and the retrieved sentences with the cited one highlighted."""
    color = VERDICT_COLORS.get(r["verdict"], "#333")
    rows = []
    for i, sentence in enumerate(r["evidence"], start=1):
        text = html.escape(sentence)
        if sentence == r.get("quote"):
            text = f'<mark style="background:#ffe066;color:#111"><b style="color:#111">{text}</b></mark> &larr; cited'
        rows.append(f"<li>{text}</li>")
    grounded = "" if r["grounded"] else "<p><i>Model output was not grounded; shown as NEI.</i></p>"
    return (
        f'<div style="font-size:1.6em;font-weight:700;color:{color}">'
        f"{html.escape(r['verdict'])}</div>"
        f"<p>{html.escape(r['reason'])}</p>{grounded}"
        f"<p><b>Evidence from <i>{html.escape(r['paper_title'])}</i>:</b></p>"
        f"<ol>{''.join(rows)}</ol>"
        f"<p style='color:#777'>{r['latency_ms'] / 1000:.1f} s, "
        f"{r['prompt_tokens']} tokens in, {r['output_tokens']} out</p>"
    )


def score_round(scores: dict, intended: str, verdict: str) -> tuple[dict, str]:
    """The player wrote a claim meant to be `intended`; the detective wins if it agrees."""
    if intended not in LABELS:
        raise ValueError(f"unknown verdict {intended!r}")
    scores = dict(scores)
    if verdict == intended:
        scores["detective"] = scores.get("detective", 0) + 1
        message = f"The detective saw through it: {verdict}."
    else:
        scores["player"] = scores.get("player", 0) + 1
        message = (
            f"You fooled it! You meant {intended}, it said {verdict}. "
            "Check the evidence: was it really fooled, or was your claim different from what you meant?"
        )
    return scores, message


def scoreboard(scores: dict) -> str:
    return f"Detective {scores.get('detective', 0)} : {scores.get('player', 0)} You"


def upload_message(info: dict) -> str:
    status = "Already in your library" if info["already_uploaded"] else "Added to your library"
    return (
        f"{status}: **{info['title']}** ({info['paper_id']}), {info['sentences']} sentences. "
        "It is now selected in the Paper list; check as many claims against it as you like."
    )


def upload_error(status: int, text: str) -> str:
    try:
        detail = json.loads(text).get("detail", text)
    except ValueError:
        detail = text
    return f"Upload failed ({status}): {detail if isinstance(detail, str) else text}"[:300]


def api_key() -> str:  # pragma: no cover - local secret
    return os.environ.get("CLAIM_API_KEY") or Path("notes/.api_key").read_text().strip()


def build_ui(client):  # pragma: no cover - UI wiring
    import gradio as gr

    papers = client.get("/papers").json()
    choices = paper_choices(papers)

    def on_upload(pdf_path, title):
        if not pdf_path:
            return "Choose a PDF first.", gr.update(), gr.update()
        with open(pdf_path, "rb") as f:
            files = {"file": (Path(pdf_path).name, f, "application/pdf")}
            data = {"title": title.strip()} if title and title.strip() else {}
            r = client.post("/papers/upload", files=files, data=data)
        if r.status_code != 200:
            return upload_error(r.status_code, r.text), gr.update(), gr.update()
        info = r.json()
        new_choices = paper_choices(client.get("/papers").json())
        update = gr.update(choices=new_choices, value=info["paper_id"])
        return upload_message(info), update, gr.update(choices=new_choices)

    def check(paper_id: str, claim: str) -> dict | str:
        if not paper_id or len(claim.strip()) < 10:
            return "Pick a paper and write a claim (at least 10 characters)."
        r = client.post("/check", json={"paper_id": paper_id, "claim": claim})
        if r.status_code == 503:
            return WARMING_UP
        if r.status_code != 200:
            return f"Error {r.status_code}: {html.escape(r.text[:200])}"
        return r.json()

    def on_check(paper_id, claim):
        r = check(paper_id, claim)
        return r if isinstance(r, str) else format_result(r)

    def on_play(paper_id, claim, intended, scores):
        r = check(paper_id, claim)
        if isinstance(r, str):
            return r, "", scores, scoreboard(scores)
        scores, message = score_round(scores, intended, r["verdict"])
        return format_result(r), message, scores, scoreboard(scores)

    with gr.Blocks(title="Claim Detective") as ui:
        gr.Markdown(
            "# Claim Detective\nChecks a claim about an ML paper against the paper itself and "
            "answers with the exact sentence as proof. A 4B model (Qwen3-4B + LoRA)."
        )
        with gr.Tab("Check a claim"):
            with gr.Accordion("Add your own paper (PDF)", open=False):
                gr.Markdown(
                    "Upload a paper PDF you already have (for example from your library). "
                    "Only its sentences are kept, not the PDF. Upload once, then check many claims."
                )
                pdf = gr.File(label="Paper PDF", file_types=[".pdf"], type="filepath")
                pdf_title = gr.Textbox(label="Title (optional)")
                upload = gr.Button("Upload paper")
                upload_status = gr.Markdown()
            paper = gr.Dropdown(choices, label="Paper")
            claim = gr.Textbox(label="Claim", lines=2, placeholder="e.g. LoRA cuts trainable ...")
            go = gr.Button("Check", variant="primary")
            out = gr.HTML()
            go.click(on_check, [paper, claim], out)
        with gr.Tab("Fool the detective"):
            gr.Markdown(
                "Write a claim that is subtly wrong (or right), say what it really is, and see "
                "if the detective agrees."
            )
            scores = gr.State({})
            board = gr.Markdown(scoreboard({}))
            paper2 = gr.Dropdown(choices, label="Paper")
            claim2 = gr.Textbox(label="Your claim", lines=2)
            intended = gr.Radio(list(LABELS), label="What your claim really is", value=LABELS[1])
            play = gr.Button("Challenge the detective", variant="primary")
            message = gr.Markdown()
            out2 = gr.HTML()
            play.click(on_play, [paper2, claim2, intended, scores], [out2, message, scores, board])
        upload.click(on_upload, [pdf, pdf_title], [upload_status, paper, paper2])
    return ui


def main() -> None:  # pragma: no cover
    import httpx

    client = httpx.Client(base_url=API_URL, headers={"X-API-Key": api_key()}, timeout=300)
    build_ui(client).launch()


if __name__ == "__main__":  # pragma: no cover
    main()
