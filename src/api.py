"""Claim Detective HTTP API: claim + paper -> evidence sentences -> LoRA judge -> verdict.

The judge runs in a separate vLLM server (OpenAI-compatible); this gateway does retrieval,
validation, grounding checks and auth. `create_app` takes the judge call as a function so
tests can run without a GPU.

Besides the 61 cached arXiv papers, a user can upload their own paper PDFs once
(POST /papers/upload) and then check claims against them with /check as often as they like.
Uploads go through the same text pipeline as the cached papers; only the extracted sentences
are kept (in LIBRARY_DIR), never the PDF.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.evidence import BM25, strip_title
from src.judge import LABELS, build_messages, output_schema, parse_verdict
from src.papers import clean_text, split_sentences

MAX_CLAIM_CHARS = 500
DEFAULT_TOP_K = 5
# Greedy decoding: a verdict should not change between identical requests.
SAMPLING = {"temperature": 0.0, "max_tokens": 160}
MAX_PDF_BYTES = 20 * 1024 * 1024
MIN_SENTENCES = 20
UPLOAD_PREFIX = "my-"
_UPLOAD_ID = re.compile(r"^my-[0-9a-f]{10}$")


def default_pdf_text(pdf_bytes: bytes) -> tuple[str, str | None]:  # pragma: no cover - real PDF
    """Text via src.papers.pdf_text (same extractor as the cached papers) + metadata title."""
    import io

    from pypdf import PdfReader

    from src.papers import pdf_text

    meta = PdfReader(io.BytesIO(pdf_bytes)).metadata
    return pdf_text(pdf_bytes), (meta.title if meta else None) or None


PdfTextFn = Callable[[bytes], tuple[str, str | None]]


def upload_id(pdf_bytes: bytes) -> str:
    """Same PDF -> same id, so uploading twice is harmless."""
    return UPLOAD_PREFIX + hashlib.sha256(pdf_bytes).hexdigest()[:10]


def load_library(library_dir: Path | None) -> dict[str, dict]:
    """Uploaded papers saved by earlier runs (only id, title and sentences are stored)."""
    if library_dir is None or not library_dir.is_dir():
        return {}
    papers = {}
    for path in sorted(library_dir.glob("my-*.json")):
        try:
            p = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        papers[p["paper_id"]] = p
    return papers


class CheckRequest(BaseModel):
    paper_id: str = Field(description="arXiv id of a cached paper, e.g. 2106.09685 (see /papers)")
    claim: str = Field(min_length=10, max_length=MAX_CLAIM_CHARS)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=10)


class CheckResponse(BaseModel):
    verdict: str = Field(description=" | ".join(LABELS))
    reason: str
    quote: str | None = Field(description="The evidence sentence the verdict relies on")
    evidence: list[str] = Field(
        description="Sentences retrieved from the paper and shown to the judge"
    )
    grounded: bool = Field(
        description="False if the model output was malformed or cited no real sentence"
    )
    paper_title: str
    latency_ms: float
    prompt_tokens: int
    output_tokens: int


@dataclass
class JudgeOutput:
    text: str
    prompt_tokens: int
    output_tokens: int


JudgeFn = Callable[[list[dict]], JudgeOutput]


class JudgeUnavailable(RuntimeError):
    """The judge server did not answer (cold start, timeout or server error)."""


def vllm_judge(base_url: str, api_key: str, model: str = "judge", timeout: float = 60.0) -> JudgeFn:
    """Judge call to a vLLM OpenAI-compatible server with JSON-schema constrained output."""
    import httpx

    client = httpx.Client(
        base_url=base_url, timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
    )

    def call(messages: list[dict]) -> JudgeOutput:  # pragma: no cover - needs the GPU server
        body = {
            "model": model,
            "messages": messages,
            **SAMPLING,
            "structured_outputs": {"json": output_schema()},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            response = client.post("/v1/chat/completions", json=body)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise JudgeUnavailable(str(exc)) from exc
        data = response.json()
        return JudgeOutput(
            data["choices"][0]["message"]["content"],
            data["usage"]["prompt_tokens"],
            data["usage"]["completion_tokens"],
        )

    return call


class UploadResponse(BaseModel):
    paper_id: str = Field(description="Use this id with /check")
    title: str
    sentences: int = Field(description="Sentences extracted and searchable")
    already_uploaded: bool


def create_app(
    papers: dict[str, dict],
    judge: JudgeFn,
    api_key: str | None,
    library_dir: Path | None = None,
    pdf_text: PdfTextFn = default_pdf_text,
    reload_library: Callable[[], None] | None = None,
    commit_library: Callable[[], None] | None = None,
) -> FastAPI:
    """`library_dir` stores uploaded papers. On Modal it is a shared Volume: `reload_library`
    pulls other containers' uploads in, `commit_library` publishes this container's writes."""
    app = FastAPI(
        title="Claim Detective",
        description=(
            "Checks a claim about an ML paper against the paper itself. Verdicts: SUPPORTED, "
            "EXAGGERATED, CONTRADICTED, NOT_ENOUGH_INFO. The judge is Qwen3-4B with a LoRA "
            "adapter, served by vLLM; evidence is picked with BM25 (paper title removed from the "
            "search query)."
        ),
        version="1.0",
    )
    papers = {pid: {**p, "source": "arxiv"} for pid, p in papers.items()}
    indexes = {pid: BM25(p["sentences"]) for pid, p in papers.items()}

    def add_paper(pid: str, paper: dict) -> None:
        papers[pid] = paper
        indexes[pid] = BM25(paper["sentences"])

    def sync_library() -> None:
        """Match the in-memory uploads to what is saved (other containers may have changed it)."""
        if library_dir is None:
            return
        if reload_library:
            reload_library()
        saved = load_library(library_dir)
        for pid in [pid for pid, p in papers.items() if p["source"] == "uploaded"]:
            if pid not in saved:
                del papers[pid], indexes[pid]
        for pid, paper in saved.items():
            if pid not in papers:
                add_paper(pid, paper)

    sync_library()

    def check_key(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and x_api_key != api_key:
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "papers": len(papers)}

    @app.get("/papers", dependencies=[Depends(check_key)])
    def list_papers() -> list[dict]:
        sync_library()
        return sorted(
            (
                {"paper_id": pid, "title": p["title"], "source": p["source"]}
                for pid, p in papers.items()
            ),
            key=lambda x: x["title"].lower(),
        )

    @app.post("/papers/upload", response_model=UploadResponse, dependencies=[Depends(check_key)])
    def upload_paper(
        file: Annotated[UploadFile, File(description="A paper PDF you can access (max 20 MB)")],
        title: Annotated[str | None, Form(max_length=300)] = None,
    ) -> UploadResponse:
        data = file.file.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail="PDF is larger than 20 MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="file is not a PDF")
        pid = upload_id(data)
        sync_library()
        if pid in papers:
            p = papers[pid]
            return UploadResponse(
                paper_id=pid, title=p["title"], sentences=len(p["sentences"]), already_uploaded=True
            )
        try:
            raw, meta_title = pdf_text(data)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail="could not read text from this PDF"
            ) from exc
        # Same pipeline as the 61 cached papers (src/papers.py): clean, drop references, split.
        sentences = split_sentences(clean_text(raw))
        if len(sentences) < MIN_SENTENCES:
            raise HTTPException(
                status_code=422,
                detail=f"only {len(sentences)} usable sentences found (need {MIN_SENTENCES}); "
                "is this a scanned PDF without a text layer?",
            )
        name = Path(file.filename or "uploaded paper").stem
        paper_title = (title or meta_title or name).strip() or name
        paper = {
            "paper_id": pid,
            "title": paper_title,
            "sentences": sentences,
            "source": "uploaded",
        }
        if library_dir is not None:
            library_dir.mkdir(parents=True, exist_ok=True)
            (library_dir / f"{pid}.json").write_text(json.dumps(paper))
            if commit_library:
                commit_library()
        add_paper(pid, paper)
        return UploadResponse(
            paper_id=pid, title=paper_title, sentences=len(sentences), already_uploaded=False
        )

    @app.delete("/papers/{paper_id}", dependencies=[Depends(check_key)])
    def delete_paper(paper_id: str) -> dict:
        sync_library()
        paper = papers.get(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="unknown paper_id; see GET /papers")
        if paper["source"] != "uploaded" or not _UPLOAD_ID.match(paper_id):
            raise HTTPException(status_code=403, detail="only uploaded papers can be deleted")
        if library_dir is not None:
            (library_dir / f"{paper_id}.json").unlink(missing_ok=True)
            if commit_library:
                commit_library()
        del papers[paper_id], indexes[paper_id]
        return {"deleted": paper_id}

    @app.post("/check", response_model=CheckResponse, dependencies=[Depends(check_key)])
    def check(req: CheckRequest) -> CheckResponse:
        if req.paper_id.startswith(UPLOAD_PREFIX):
            sync_library()  # it may have been uploaded through another container
        paper = papers.get(req.paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="unknown paper_id; see GET /papers")
        start = time.perf_counter()
        # Search without the paper title (it matches the whole paper and adds noise); the judge
        # still sees the full claim. Measured: results/eval_lora-v1-notitle_eval.json.
        picked = indexes[req.paper_id].top_k(strip_title(req.claim, paper["title"]), req.top_k)
        evidence = [paper["sentences"][i] for i in picked]
        try:
            out = judge(build_messages(paper["title"], req.claim, evidence))
        except JudgeUnavailable as exc:
            raise HTTPException(
                status_code=503, detail="judge model is starting up; retry in about a minute"
            ) from exc
        v = parse_verdict(out.text, len(evidence))
        return CheckResponse(
            verdict=v.verdict,
            reason=v.reason,
            quote=evidence[v.evidence - 1] if v.evidence else None,
            evidence=evidence,
            grounded=v.valid,
            paper_title=paper["title"],
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            prompt_tokens=out.prompt_tokens,
            output_tokens=out.output_tokens,
        )

    return app


def app_from_env(**hooks) -> FastAPI:  # pragma: no cover - deployment wiring
    from src.eval_data import papers_by_id

    papers = papers_by_id(Path(os.environ.get("PAPERS_DIR", "data/papers")))
    judge = vllm_judge(os.environ["JUDGE_URL"], os.environ["JUDGE_KEY"])
    return create_app(
        papers,
        judge,
        os.environ.get("API_KEY"),
        library_dir=Path(os.environ.get("LIBRARY_DIR", "data/library")),
        **hooks,
    )
