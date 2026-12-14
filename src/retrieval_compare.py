"""Compare evidence search options by hit rate: is the claim's source sentence in the top k?

Run: uv run --extra retrieval python -m src.retrieval_compare
Writes results/retrieval_compare.json. Runs on CPU; no judge model is involved.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

from src.eval_data import TOP_K, load_jsonl, papers_by_id
from src.evidence import BM25
from src.retrieval import EmbeddingIndex, HybridIndex, RerankIndex, strip_title

Retriever = Callable[[str], list[int]]  # claim -> top-k sentence indices


def build_retrievers(sentences: list[str], encode, score_pairs, k: int = TOP_K) -> dict:
    bm25 = BM25(sentences)
    dense = EmbeddingIndex(sentences, encode)
    hybrid = HybridIndex(bm25, dense)
    out: dict[str, Retriever] = {
        "bm25": lambda q: bm25.top_k(q, k),
        "embedding": lambda q: dense.top_k(q, k),
        "hybrid": lambda q: hybrid.top_k(q, k),
    }
    if score_pairs is not None:
        rerank = RerankIndex(hybrid, score_pairs)
        out["rerank"] = lambda q: rerank.top_k(q, k)
    return out


def compare(
    claims: list[dict],
    papers: dict[str, dict],
    encode,
    score_pairs,
    k: int = TOP_K,
    remove_title: bool = False,
):
    """Per method: hit rate over claims with a source sentence, by label, and time per claim."""
    per_paper: dict[str, dict[str, Retriever]] = {}
    hits: dict[str, list[dict]] = {}
    seconds: dict[str, float] = {}
    for c in claims:
        if c.get("source_index") is None:
            continue
        aid = c["arxiv_id"]
        if aid not in per_paper:
            per_paper[aid] = build_retrievers(papers[aid]["sentences"], encode, score_pairs, k)
        query = strip_title(c["claim"], c["title"]) if remove_title else c["claim"]
        for method, retrieve in per_paper[aid].items():
            start = time.perf_counter()
            picked = retrieve(query)
            seconds[method] = seconds.get(method, 0.0) + time.perf_counter() - start
            hits.setdefault(method, []).append(
                {"label": c["label"], "hit": c["source_index"] in picked}
            )
    n_all = len(claims)
    n_no_source = n_all - len(next(iter(hits.values()), []))
    summary = {}
    for method, rows in hits.items():
        n_hit = sum(r["hit"] for r in rows)
        by_label: dict[str, list[bool]] = {}
        for r in rows:
            by_label.setdefault(r["label"], []).append(r["hit"])
        summary[method] = {
            "hit_rate_source_claims": n_hit / len(rows),
            "hit_rate_all_claims": (n_hit + n_no_source) / n_all,
            "by_label": {lab: sum(v) / len(v) for lab, v in sorted(by_label.items())},
            "ms_per_claim": 1000 * seconds[method] / len(rows),
        }
    return {"n_claims": n_all, "n_with_source": n_all - n_no_source, "k": k, "methods": summary}


def main(  # pragma: no cover - downloads models and reads local data
    claims_path: Path = Path("data/claims/eval.jsonl"),
    papers_dir: Path = Path("data/papers"),
    out_path: Path = Path("results/retrieval_compare.json"),
) -> None:
    from src.retrieval import EMBED_MODEL, RERANK_MODEL, load_encoder, load_reranker

    claims, papers = load_jsonl(claims_path), papers_by_id(papers_dir)
    encode, score_pairs = load_encoder(), load_reranker()
    result = {
        "models": {"embedding": EMBED_MODEL, "reranker": RERANK_MODEL, "device": "cpu"},
        "claim_as_is": compare(claims, papers, encode, score_pairs),
        "title_removed": compare(claims, papers, encode, score_pairs, remove_title=True),
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    for variant in ("claim_as_is", "title_removed"):
        for method, s in result[variant]["methods"].items():
            print(
                f"{variant:13s} {method:10s} hit(source) {s['hit_rate_source_claims']:.3f}  "
                f"hit(all) {s['hit_rate_all_claims']:.3f}  {s['ms_per_claim']:.1f} ms/claim  "
                f"{s['by_label']}"
            )


if __name__ == "__main__":  # pragma: no cover
    main()
