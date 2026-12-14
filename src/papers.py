"""Build the cached paper set: find each paper on arXiv, download the PDF, keep clean text.

Run `uv run python -m src.papers` to (re)build `data/papers/`. Paper text is not committed
because arXiv licenses vary; this module rebuilds it from the title list.
"""

from __future__ import annotations

import difflib
import io
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
DATA_DIR = Path("data/papers")
USER_AGENT = "claim-detective/0.1 (course project)"
# arXiv asks for at most one request every 3 seconds.
REQUEST_GAP_S = 3.1

PAPER_TITLES = [
    "Attention Is All You Need",
    "LoRA: Low-Rank Adaptation of Large Language Models",
    "QLoRA: Efficient Finetuning of Quantized LLMs",
    "Efficient Memory Management for Large Language Model Serving with PagedAttention",
    "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
    "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
    "Fast Inference from Transformers via Speculative Decoding",
    "Training Compute-Optimal Large Language Models",
    "Scaling Laws for Neural Language Models",
    "Language Models are Few-Shot Learners",
    "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
    "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    "LLaMA: Open and Efficient Foundation Language Models",
    "Llama 2: Open Foundation and Fine-Tuned Chat Models",
    "Mistral 7B",
    "Mixtral of Experts",
    "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    "Training language models to follow instructions with human feedback",
    "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers",
    "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration",
    "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models",
    "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale",
    "Efficient Streaming Language Models with Attention Sinks",
    "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models",
    "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads",
    "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty",
    "SGLang: Efficient Execution of Structured Language Model Programs",
    "Toolformer: Language Models Can Teach Themselves to Use Tools",
    "ReAct: Synergizing Reasoning and Acting in Language Models",
    "Self-Consistency Improves Chain of Thought Reasoning in Language Models",
    "Tree of Thoughts: Deliberate Problem Solving with Large Language Models",
    "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines",
    "Constitutional AI: Harmlessness from AI Feedback",
    "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena",
    "Lost in the Middle: How Language Models Use Long Contexts",
    "RoFormer: Enhanced Transformer with Rotary Position Embedding",
    "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints",
    "Fast Transformer Decoding: One Write-Head is All You Need",
    "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
    "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity",
    "Distilling the Knowledge in a Neural Network",
    "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
    "DeepSeek-V3 Technical Report",
    "Textbooks Are All You Need",
    "The Llama 3 Herd of Models",
    "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    "Dense Passage Retrieval for Open-Domain Question Answering",
    "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    "Self-Instruct: Aligning Language Models with Self-Generated Instructions",
    "Let's Verify Step by Step",
    "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters",
    "Efficiently Scaling Transformer Inference",
    "Efficient Guided Generation for Large Language Models",
    "RAGAS: Automated Evaluation of Retrieval Augmented Generation",
    "Prefix-Tuning: Optimizing Continuous Prompts for Generation",
    "Parameter-Efficient Transfer Learning for NLP",
    "DoRA: Weight-Decomposed Low-Rank Adaptation",
    "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving",
    "Splitwise: Efficient generative LLM inference using phase splitting",
    "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve",
    "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
    "Large Language Models are Zero-Shot Reasoners",
]


@dataclass
class Paper:
    arxiv_id: str
    title: str
    published: str
    sentences: list[str]


def title_similarity(a: str, b: str) -> float:
    """Similarity of two titles, ignoring case, punctuation and spacing."""
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", " ".join(s.lower().split()))
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def parse_arxiv_feed(xml_text: str) -> list[dict[str, str]]:
    """Entries of an arXiv Atom feed as {id, title, published}."""
    root = ET.fromstring(xml_text)
    entries = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = entry.findtext(f"{ATOM}id", "")
        arxiv_id = re.sub(r"v\d+$", "", raw_id.rsplit("/abs/", 1)[-1])
        entries.append(
            {
                "id": arxiv_id,
                "title": " ".join(entry.findtext(f"{ATOM}title", "").split()),
                "published": entry.findtext(f"{ATOM}published", "")[:10],
            }
        )
    return entries


def best_match(title: str, entries: list[dict[str, str]], min_ratio: float = 0.85):
    """The entry whose title matches best, or None if nothing is close enough."""
    scored = [(title_similarity(title, e["title"]), e) for e in entries]
    scored = [s for s in scored if s[0] >= min_ratio]
    return max(scored, key=lambda s: s[0])[1] if scored else None


# Common abbreviations that end in a period but do not end a sentence.
_ABBREV = re.compile(r"\b(e\.g|i\.e|et al|etc|Fig|Figs|Eq|Eqs|Sec|Tab|vs|cf|approx|resp)\.$")


def clean_text(raw: str) -> str:
    """Join PDF lines, fix hyphenated line breaks, drop the references section."""
    text = re.sub(r"-\n(?=[a-z])", "", raw)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    cut = re.search(r"\b(References|REFERENCES|Bibliography)\b(?=\s*\[?\d|\s+[A-Z])", text)
    if cut and cut.start() > len(text) * 0.4:
        text = text[: cut.start()]
    return text.strip()


def split_sentences(text: str, min_chars: int = 30, max_chars: int = 600) -> list[str]:
    """Split text into sentences; drop fragments too short or too long to be evidence."""
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", text)
    sentences: list[str] = []
    buffer = ""
    for piece in pieces:
        buffer = f"{buffer} {piece}".strip() if buffer else piece
        if _ABBREV.search(buffer):
            continue
        if min_chars <= len(buffer) <= max_chars:
            sentences.append(buffer)
        buffer = ""
    if buffer and min_chars <= len(buffer) <= max_chars:
        sentences.append(buffer)
    return sentences


def _get(url: str, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def find_on_arxiv(title: str) -> dict[str, str] | None:  # pragma: no cover - network
    query = urllib.parse.urlencode(
        {"search_query": f'ti:"{title}"', "max_results": 5}, quote_via=urllib.parse.quote
    )
    return best_match(title, parse_arxiv_feed(_get(f"{ARXIV_API}?{query}").decode()))


def pdf_text(pdf_bytes: bytes) -> str:  # pragma: no cover - needs a real PDF
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def build(out_dir: Path = DATA_DIR) -> None:  # pragma: no cover - network
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = []
    for title in PAPER_TITLES:
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower())[:60].strip("-")
        path = out_dir / f"{slug}.json"
        if path.exists():
            continue
        match = find_on_arxiv(title)
        time.sleep(REQUEST_GAP_S)
        if match is None:
            missing.append(title)
            print(f"NOT FOUND: {title}")
            continue
        text = clean_text(pdf_text(_get(f"https://arxiv.org/pdf/{match['id']}")))
        time.sleep(REQUEST_GAP_S)
        paper = Paper(match["id"], match["title"], match["published"], split_sentences(text))
        path.write_text(json.dumps(asdict(paper), indent=1))
        print(f"ok {match['id']} {len(paper.sentences):4d} sentences  {match['title']}")
    print(f"done; missing {len(missing)}: {missing}")


if __name__ == "__main__":  # pragma: no cover
    build()
