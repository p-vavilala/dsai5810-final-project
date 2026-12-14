"""Turn generated claims into judge inputs: claim + top-k evidence sentences from its paper."""

from __future__ import annotations

import json
from pathlib import Path

from src.evidence import BM25, strip_title
from src.judge import build_messages

TOP_K = 5


def make_items(
    claims: list[dict], papers: dict[str, dict], k: int = TOP_K, remove_title: bool = False
) -> list[dict]:
    """One judge input per claim.

    With `remove_title`, the paper title is cut from the claim before searching (the paper is
    already chosen, so the title only adds noise); the judge still sees the full claim.

    `evidence_pos` is the 1-based position of the claim's source sentence among the retrieved
    sentences, or None when retrieval missed it (or the claim has no source).
    """
    indexes: dict[str, BM25] = {}
    items = []
    for c in claims:
        paper = papers[c["arxiv_id"]]
        bm25 = indexes.setdefault(c["arxiv_id"], BM25(paper["sentences"]))
        query = strip_title(c["claim"], c["title"]) if remove_title else c["claim"]
        picked = bm25.top_k(query, k)
        evidence = [paper["sentences"][i] for i in picked]
        src = c.get("source_index")
        pos = picked.index(src) + 1 if src in picked else None
        items.append(
            {
                "arxiv_id": c["arxiv_id"],
                "title": c["title"],
                "claim": c["claim"],
                "label": c["label"],
                "evidence": evidence,
                "evidence_pos": pos,
                "retrieval_hit": src is None or pos is not None,
                "messages": build_messages(c["title"], c["claim"], evidence),
            }
        )
    return items


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def papers_by_id(papers_dir: Path) -> dict[str, dict]:
    papers = [json.loads(p.read_text()) for p in sorted(papers_dir.glob("*.json"))]
    return {p["arxiv_id"]: p for p in papers}
