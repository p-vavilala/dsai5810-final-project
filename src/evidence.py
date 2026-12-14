"""Pick the few paper sentences most related to a claim (BM25), so the judge reads less."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOPWORDS_TEXT = (
    "a an the of to in on for and or with by from that this is are was were be been it its as "
    "at than then our we they their which can also into over under about more most such"
)
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed list of sentences."""

    def __init__(self, sentences: list[str], k1: float = 1.5, b: float = 0.75):
        self.sentences = sentences
        self.docs = [Counter(tokenize(s)) for s in sentences]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / max(self.avg_len, 1e-9))
            out.append(
                sum(
                    self.idf.get(t, 0.0) * doc[t] * (self.k1 + 1) / (doc[t] + norm)
                    for t in terms
                    if t in doc
                )
            )
        return out

    def top_k(self, query: str, k: int = 5) -> list[int]:
        """Indices of the k best sentences, returned in paper order."""
        scores = self.scores(query)
        best = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return sorted(best)


_LEAD_IN = re.compile(
    r"^\s*(\(.*?\)\s*)?(reports|shows|finds|claims|says)( that)?\s*", re.IGNORECASE
)


def strip_title(claim: str, title: str) -> str:
    """Remove the paper title (and a 'reports that' lead-in) from a claim.

    The paper is already chosen, so the title carries no signal for finding the sentence, and in
    embedding search it pulls every claim toward the paper's general topic.
    """
    out = re.sub(re.escape(title), "", claim, flags=re.IGNORECASE)
    out = _LEAD_IN.sub("", out).strip()
    return out or claim
