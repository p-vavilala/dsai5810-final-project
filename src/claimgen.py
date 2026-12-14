"""Generate labeled ML-paper claims with Claude (training and test data only).

A larger model writes claims from real paper sentences; the served detective is the
small LoRA-tuned model. Requests go through the Message Batches API (half price).

Steps, run on Modal so the API key stays in the `anthropic-secret` Modal secret:
    modal run src/claimgen.py::submit     # sends one request per paper, prints batch id
    modal run src/claimgen.py::collect --batch-id <id>   # writes data/claims/*.jsonl
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

LABELS = ("SUPPORTED", "EXAGGERATED", "CONTRADICTED", "NOT_ENOUGH_INFO")
GEN_MODEL = "claude-opus-5-5"
PAPERS_DIR = Path("data/papers")
CLAIMS_DIR = Path("data/claims")
CANDIDATES_PER_PAPER = 24
SOURCES_PER_PAPER = 8
NEI_PER_PAPER = 6
# Papers held out for testing: claims from these never appear in training.
EVAL_FRACTION = 0.2
SEED = 5810

_FINDING = re.compile(
    r"\d+(\.\d+)?\s*(%|x\b|×|times|points|bleu|gb|ms\b|bits?\b|b\b|k\b|m\b)|"
    r"outperform|improv|reduc|faster|slower|better|worse|increas|decreas|achiev|"
    r"surpass|matches|speedup|fewer|more than|less than|state-of-the-art",
    re.IGNORECASE,
)
_CITATION = re.compile(r"\[[\d,\s–-]+\]")

SYSTEM_PROMPT = """You write test data for a scientific claim checker that reads ML papers.
You get numbered sentences from one paper. Write claims the way people cite papers in blog
posts, talks and related-work sections: one sentence, plain, citing the paper by its title.

For each of the source sentences you choose, write three claims:
- SUPPORTED: a faithful paraphrase of what the sentence says. Different wording, same facts.
- EXAGGERATED: overstates the sentence. Inflate a number, drop a hedge or condition,
  widen the scope (one model -> all models, one benchmark -> in general), or turn
  "comparable" into "better". It must still sound plausible.
- CONTRADICTED: says the opposite of the sentence or gives a clearly incompatible number.

Also write NOT_ENOUGH_INFO claims. The checker will search the WHOLE paper, and you may
know this paper, so these must be about something the paper does not discuss anywhere:
not a training detail, hyperparameter, dataset size or result the paper reports in a
section you were not shown. Good NOT_ENOUGH_INFO claims attach the paper to an application
domain, deployment setting, user study, energy or dollar cost, safety property, follow-up
result or comparison with a later model that the paper never covers, while still sounding
like something a careless blog post might say. If you are unsure whether the paper covers
it, write a different claim.

Rules: choose source sentences that state a concrete finding, not definitions or
background. Every claim must be checkable from the source sentence alone. Explanations are
one short sentence that a grader can verify."""


def is_candidate(sentence: str) -> bool:
    """A sentence that looks like a concrete finding, not math or table debris."""
    if not _FINDING.search(_CITATION.sub("", sentence)):
        return False
    letters = sum(c.isalpha() for c in sentence)
    return letters / max(len(sentence), 1) > 0.6 and len(sentence.split()) >= 8


def pick_candidates(sentences: list[str], k: int = CANDIDATES_PER_PAPER, seed: int = SEED):
    """Up to k candidate (index, sentence) pairs spread across the paper, in paper order."""
    pool = [(i, s) for i, s in enumerate(sentences) if is_candidate(s)]
    if len(pool) <= k:
        return pool
    rng = random.Random(seed)
    return sorted(rng.sample(pool, k))


def split_for(arxiv_id: str, eval_fraction: float = EVAL_FRACTION) -> str:
    """Stable train/eval assignment per paper, so no paper is in both."""
    bucket = int(hashlib.sha256(arxiv_id.encode()).hexdigest(), 16) % 100
    return "eval" if bucket < eval_fraction * 100 else "train"


def output_schema() -> dict:
    claim = {
        "type": "object",
        "properties": {
            "source_index": {"type": ["integer", "null"]},
            "claim": {"type": "string"},
            "label": {"type": "string", "enum": list(LABELS)},
            "explanation": {"type": "string"},
        },
        "required": ["source_index", "claim", "label", "explanation"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"claims": {"type": "array", "items": claim}},
        "required": ["claims"],
        "additionalProperties": False,
    }


def build_user_prompt(title: str, candidates: list[tuple[int, str]]) -> str:
    lines = "\n".join(f"[{i}] {s}" for i, s in candidates)
    return (
        f"Paper: {title}\n\nSentences (number in brackets is source_index):\n{lines}\n\n"
        f"Choose {SOURCES_PER_PAPER} source sentences and write SUPPORTED, EXAGGERATED and "
        f"CONTRADICTED claims for each (source_index = that number). Then write "
        f"{NEI_PER_PAPER} NOT_ENOUGH_INFO claims with source_index null."
    )


def build_request(paper: dict) -> dict:
    """Batch request params for one paper."""
    candidates = pick_candidates(paper["sentences"])
    return {
        "custom_id": paper["arxiv_id"].replace(".", "_"),
        "params": {
            "model": GEN_MODEL,
            "max_tokens": 16000,
            "system": SYSTEM_PROMPT,
            "output_config": {
                "effort": "medium",
                "format": {"type": "json_schema", "schema": output_schema()},
            },
            "messages": [
                {"role": "user", "content": build_user_prompt(paper["title"], candidates)}
            ],
        },
    }


def validate_claims(paper: dict, raw: dict) -> tuple[list[dict], list[str]]:
    """Keep well-formed claims; return (records, reasons for anything dropped)."""
    allowed = {i for i, _ in pick_candidates(paper["sentences"])}
    records, dropped = [], []
    seen = set()
    for item in raw.get("claims", []):
        label, src, text = item.get("label"), item.get("source_index"), item.get("claim", "")
        text = " ".join(text.split())
        if label not in LABELS:
            dropped.append(f"bad label {label!r}")
        elif (label == "NOT_ENOUGH_INFO") != (src is None):
            dropped.append(f"{label} with source_index {src}")
        elif src is not None and src not in allowed:
            dropped.append(f"unknown source_index {src}")
        elif len(text.split()) < 5 or text.lower() in seen:
            dropped.append("too short or duplicate")
        else:
            seen.add(text.lower())
            records.append(
                {
                    "arxiv_id": paper["arxiv_id"],
                    "title": paper["title"],
                    "split": split_for(paper["arxiv_id"]),
                    "claim": text,
                    "label": label,
                    "source_index": src,
                    "source_sentence": paper["sentences"][src] if src is not None else None,
                    "explanation": item.get("explanation", ""),
                }
            )
    return records, dropped


def load_papers(papers_dir: Path = PAPERS_DIR) -> dict[str, dict]:
    papers = [json.loads(p.read_text()) for p in sorted(papers_dir.glob("*.json"))]
    return {p["arxiv_id"].replace(".", "_"): p for p in papers}


# ---- Modal entry points (network, not unit-tested) ----
try:  # pragma: no cover
    import modal

    app = modal.App("claim-detective-datagen")
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install("anthropic")
        .add_local_python_source("src")
        .add_local_dir("data/papers", "/root/data/papers")
    )
    secret = modal.Secret.from_name("anthropic-secret")

    @app.function(image=image, secrets=[secret], timeout=600)
    def _submit() -> str:
        import anthropic

        requests = [build_request(p) for p in load_papers().values()]
        batch = anthropic.Anthropic().messages.batches.create(requests=requests)
        return batch.id

    @app.function(image=image, secrets=[secret], timeout=600)
    def _fetch(batch_id: str) -> dict:
        import anthropic

        client = anthropic.Anthropic()
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status != "ended":
            return {"status": batch.processing_status, "counts": batch.request_counts.to_dict()}
        out, usage = {}, {"input_tokens": 0, "output_tokens": 0}
        for result in client.messages.batches.results(batch_id):
            if result.result.type != "succeeded":
                out[result.custom_id] = {"error": result.result.type}
                continue
            msg = result.result.message
            usage["input_tokens"] += msg.usage.input_tokens
            usage["output_tokens"] += msg.usage.output_tokens
            if msg.stop_reason != "end_turn":
                out[result.custom_id] = {"error": f"stop_reason {msg.stop_reason}"}
                continue
            text = next(b.text for b in msg.content if b.type == "text")
            out[result.custom_id] = json.loads(text)
        return {"status": "ended", "results": out, "usage": usage}

    @app.function(image=image, secrets=[secret], timeout=600)
    def _try_one(custom_id: str) -> dict:
        import anthropic

        request = build_request(load_papers()[custom_id])
        msg = anthropic.Anthropic().messages.create(**request["params"])
        text = next(b.text for b in msg.content if b.type == "text")
        return {
            "stop_reason": msg.stop_reason,
            "usage": msg.usage.to_dict(),
            "raw": json.loads(text),
        }

    @app.local_entrypoint()
    def try_one(custom_id: str = "1706_03762"):
        """One synchronous request, to check the prompt and schema before the full batch."""
        reply = _try_one.remote(custom_id)
        records, dropped = validate_claims(load_papers()[custom_id], reply["raw"])
        print("stop:", reply["stop_reason"], "usage:", reply["usage"])
        print("kept", len(records), "dropped", dropped)
        for r in records:
            print(f"{r['label']:16s} {r['claim']}")
            if r["source_sentence"]:
                print(f"{'':16s}   <- {r['source_sentence'][:150]}")

    @app.local_entrypoint()
    def submit():
        print("batch id:", _submit.remote())

    @app.local_entrypoint()
    def collect(batch_id: str):
        reply = _fetch.remote(batch_id)
        if reply["status"] != "ended":
            print("not finished:", reply)
            return
        papers = load_papers()
        CLAIMS_DIR.mkdir(parents=True, exist_ok=True)
        rows, drops, errors = [], [], {}
        for cid, raw in reply["results"].items():
            if "error" in raw:
                errors[cid] = raw["error"]
                continue
            records, dropped = validate_claims(papers[cid], raw)
            rows += records
            drops += dropped
        for split in ("train", "eval"):
            part = [r for r in rows if r["split"] == split]
            with open(CLAIMS_DIR / f"{split}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in part)
            print(split, len(part), {lab: sum(r["label"] == lab for r in part) for lab in LABELS})
        meta = {"batch_id": batch_id, "usage": reply["usage"], "errors": errors, "dropped": drops}
        (CLAIMS_DIR / "generation_meta.json").write_text(json.dumps(meta, indent=1))
        print("usage:", reply["usage"], "errors:", errors, "dropped:", len(drops))

except ImportError:  # pragma: no cover - modal is not installed in CI
    pass
