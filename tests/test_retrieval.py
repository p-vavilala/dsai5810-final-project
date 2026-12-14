import numpy as np

from src.evidence import BM25
from src.retrieval import (
    EmbeddingIndex,
    HybridIndex,
    RerankIndex,
    bm25_ranking,
    rrf,
    strip_title,
)
from src.retrieval_compare import compare

SENTS = [
    "LoRA reduces trainable parameters by 10,000 times.",
    "The weather was sunny during the experiments.",
    "We shrink the number of weights that are trained.",
    "GPU memory use drops by three times.",
]
VOCAB = [
    "lora",
    "parameters",
    "weights",
    "trained",
    "shrink",
    "reduces",
    "gpu",
    "memory",
    "weather",
]
SYNONYMS = {"weights": "parameters", "shrink": "reduces", "trained": "parameters"}


def fake_encode(texts):
    """Bag-of-words vectors where synonyms share a slot, so 'meaning' matches across wording."""
    out = []
    for t in texts:
        words = [w.strip(".,").lower() for w in t.split()]
        v = np.zeros(len(VOCAB))
        for w in words:
            w = SYNONYMS.get(w, w)
            if w in VOCAB:
                v[VOCAB.index(w)] += 1
        n = np.linalg.norm(v)
        out.append(v / n if n else v)
    return np.array(out)


def test_embedding_finds_paraphrase():
    idx = EmbeddingIndex(SENTS, fake_encode, query_prefix="")
    assert idx.ranking("shrinks weights trained")[0] in (0, 2)
    assert idx.top_k("gpu memory", k=2) == sorted(idx.top_k("gpu memory", k=2))


def test_rrf_rewards_items_high_in_any_list():
    assert rrf([[1, 2, 3], [3, 2, 1]]) == [1, 3, 2]
    assert rrf([[5, 6], [5, 7]])[0] == 5
    assert set(rrf([[1], [2]])) == {1, 2}


def test_hybrid_and_rerank_return_k_in_paper_order():
    bm25 = BM25(SENTS)
    hybrid = HybridIndex(bm25, EmbeddingIndex(SENTS, fake_encode, query_prefix=""))
    picked = hybrid.top_k("LoRA trainable parameters", k=2)
    assert len(picked) == 2 and picked == sorted(picked) and 0 in picked
    assert bm25_ranking(bm25, "gpu memory")[0] == 3

    def prefer_last(pairs):
        return [float(i) for i in range(len(pairs))]

    rerank = RerankIndex(hybrid, prefer_last, pool=3)
    out = rerank.top_k("LoRA parameters", k=1)
    assert out == [hybrid.ranking("LoRA parameters")[2]]


def test_compare_counts_hits_and_skips_no_source():
    papers = {"p": {"sentences": SENTS}}
    claims = [
        {
            "arxiv_id": "p",
            "claim": "LoRA cuts trainable parameters",
            "label": "SUPPORTED",
            "source_index": 0,
        },
        {"arxiv_id": "p", "claim": "GPU memory drops", "label": "EXAGGERATED", "source_index": 3},
        {
            "arxiv_id": "p",
            "claim": "it saves energy",
            "label": "NOT_ENOUGH_INFO",
            "source_index": None,
        },
    ]
    res = compare(claims, papers, fake_encode, lambda pairs: [0.0] * len(pairs), k=1)
    assert res["n_claims"] == 3 and res["n_with_source"] == 2
    assert set(res["methods"]) == {"bm25", "embedding", "hybrid", "rerank"}
    bm = res["methods"]["bm25"]
    assert bm["hit_rate_source_claims"] == 1.0 and bm["hit_rate_all_claims"] == 1.0
    assert set(bm["by_label"]) == {"SUPPORTED", "EXAGGERATED"}
    no_rerank = compare(claims, papers, fake_encode, None, k=1)
    assert "rerank" not in no_rerank["methods"]


def test_strip_title_removes_title_and_lead_in():
    title = "LoRA: Low-Rank Adaptation"
    assert (
        strip_title("LoRA: Low-Rank Adaptation reports that it is cheap.", title) == "it is cheap."
    )
    assert strip_title("lora: low-rank adaptation", title) == "lora: low-rank adaptation"
    assert strip_title("Nothing to strip here", title) == "Nothing to strip here"


def test_compare_with_title_removed():
    papers = {"p": {"sentences": SENTS}}
    claims = [
        {
            "arxiv_id": "p",
            "title": "Paper",
            "claim": "Paper reports that GPU memory drops",
            "label": "SUPPORTED",
            "source_index": 3,
        }
    ]
    res = compare(claims, papers, fake_encode, None, k=1, remove_title=True)
    assert res["methods"]["bm25"]["hit_rate_source_claims"] == 1.0
