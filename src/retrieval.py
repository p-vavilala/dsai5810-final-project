"""Evidence search options beyond BM25: embedding, hybrid (rank fusion) and reranking.

Every retriever answers `top_k(claim, k)` with sentence indices in paper order, like `BM25.top_k`.
Models are passed in as plain functions so tests can use fakes; `load_encoder` and `load_reranker`
build the real ones (needs the `retrieval` extra: sentence-transformers).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from src.evidence import BM25, strip_title  # noqa: F401  (re-exported)

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
# bge models expect this prefix on the query side only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60  # standard constant for reciprocal rank fusion
RERANK_POOL = 20

Encoder = Callable[[Sequence[str]], np.ndarray]  # texts -> (n, dim) unit vectors
PairScorer = Callable[[Sequence[tuple[str, str]]], Sequence[float]]  # (claim, sentence) -> score


def _in_paper_order(ranked: Sequence[int], k: int) -> list[int]:
    return sorted(ranked[:k])


class EmbeddingIndex:
    """Cosine similarity between the claim and each sentence (sentence vectors computed once)."""

    def __init__(self, sentences: list[str], encode: Encoder, query_prefix: str = QUERY_PREFIX):
        self.sentences = sentences
        self.encode = encode
        self.query_prefix = query_prefix
        self.vectors = encode(sentences)

    def ranking(self, query: str) -> list[int]:
        q = self.encode([self.query_prefix + query])[0]
        sims = self.vectors @ q
        return sorted(range(len(sims)), key=lambda i: (-float(sims[i]), i))

    def top_k(self, query: str, k: int = 5) -> list[int]:
        return _in_paper_order(self.ranking(query), k)


def bm25_ranking(bm25: BM25, query: str) -> list[int]:
    scores = bm25.scores(query)
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: merge several rankings; items ranked high in any list rise."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=lambda i: (-score[i], i))


class HybridIndex:
    """BM25 (exact words) and embeddings (meaning), merged with reciprocal rank fusion."""

    def __init__(self, bm25: BM25, dense: EmbeddingIndex):
        self.bm25, self.dense = bm25, dense
        self.sentences = bm25.sentences

    def ranking(self, query: str) -> list[int]:
        return rrf([bm25_ranking(self.bm25, query), self.dense.ranking(query)])

    def top_k(self, query: str, k: int = 5) -> list[int]:
        return _in_paper_order(self.ranking(query), k)


class RerankIndex:
    """Take the first stage's top `pool` sentences, rescore each against the claim, keep the best."""

    def __init__(self, first_stage: HybridIndex, score_pairs: PairScorer, pool: int = RERANK_POOL):
        self.first_stage = first_stage
        self.score_pairs = score_pairs
        self.pool = pool

    def top_k(self, query: str, k: int = 5) -> list[int]:
        candidates = self.first_stage.ranking(query)[: self.pool]
        sentences = self.first_stage.sentences
        scores = self.score_pairs([(query, sentences[i]) for i in candidates])
        order = sorted(range(len(candidates)), key=lambda j: (-float(scores[j]), candidates[j]))
        return _in_paper_order([candidates[j] for j in order], k)


def load_encoder(name: str = EMBED_MODEL) -> Encoder:  # pragma: no cover - downloads a model
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device="cpu")

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True)

    return encode


def load_reranker(name: str = RERANK_MODEL) -> PairScorer:  # pragma: no cover - downloads a model
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(name, device="cpu")

    def score(pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        return model.predict(list(pairs), batch_size=32)

    return score
