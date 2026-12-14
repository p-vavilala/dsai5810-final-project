"""Blind second labeling of the eval claims by a model from another family.

The checker sees the claim and paper sentences only: the retrieved top-5 plus the claim's
source sentence, in paper order and unmarked. It never sees Claude's label or reason.
Claims where the two labelers disagree go to the human hand check.

    modal run src/crosscheck.py::open_model
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.evidence import BM25
from src.judge import LABELS

SYSTEM_PROMPT = (
    "You label claims about ML papers using sentences from the paper. Labels: SUPPORTED (the "
    "sentences state it), EXAGGERATED (the sentences state a weaker, narrower or smaller "
    "version), CONTRADICTED (the sentences state the opposite or an incompatible number), "
    "NOT_ENOUGH_INFO (the sentences do not address it). Judge only from the sentences given."
)
SPOT_CHECK_AGREEMENTS = 10
# Disagreements on one label are often one systematic pattern; a sample is enough to judge it.
DISAGREEMENT_CAP_PER_LABEL = 30
SEED = 5810


def blind_evidence(claim: dict, paper: dict, k: int = 5) -> list[str]:
    """Top-k BM25 sentences plus the source sentence, in paper order, without marking it."""
    picked = set(BM25(paper["sentences"]).top_k(claim["claim"], k))
    if claim.get("source_index") is not None:
        picked.add(claim["source_index"])
    return [paper["sentences"][i] for i in sorted(picked)]


def build_messages(claim: dict, evidence: list[str]) -> list[dict]:
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(evidence, start=1))
    user = f"Paper: {claim['title']}\n\nSentences:\n{numbered}\n\nClaim: {claim['claim']}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def compare(claims: list[dict], second: list[str | None]) -> dict:
    """Agreement between generator labels and the blind second labels."""
    pairs = [(c["label"], s) for c, s in zip(claims, second) if s is not None]
    agree = sum(a == b for a, b in pairs)
    per_label = {}
    for lab in LABELS:
        sub = [(a, b) for a, b in pairs if a == lab]
        per_label[lab] = sum(a == b for a, b in sub) / len(sub) if sub else 0.0
    return {
        "n": len(pairs),
        "missing": len(second) - len(pairs),
        "agreement": agree / len(pairs) if pairs else 0.0,
        "agreement_by_generator_label": per_label,
    }


def review_ids(
    claims: list[dict],
    second: list[str | None],
    spot: int = SPOT_CHECK_AGREEMENTS,
    cap: int = DISAGREEMENT_CAP_PER_LABEL,
) -> list[int]:
    """Indices for the human: disagreements (at most `cap` per generator label, sampled)
    plus `spot` random agreements."""
    rng = random.Random(SEED)
    picked = []
    for lab in LABELS:
        disagree = [
            i for i, (c, s) in enumerate(zip(claims, second)) if c["label"] == lab and s != lab
        ]
        picked += rng.sample(disagree, min(cap, len(disagree)))
    agree = [i for i, (c, s) in enumerate(zip(claims, second)) if s == c["label"]]
    picked += rng.sample(agree, min(spot, len(agree)))
    return sorted(picked)


# ---- Modal (network) ----
try:  # pragma: no cover
    import modal

    app = modal.App("claim-detective-crosscheck")
    OPEN_MODEL = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
    vllm_image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install("vllm==0.35.0", "huggingface_hub[hf_transfer]")
        .env({"HF_HOME": "/hf_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
        .add_local_python_source("src")
    )
    hf_cache = modal.Volume.from_name("claim-detective-hf-cache", create_if_missing=True)

    @app.function(image=vllm_image, gpu="A100-80GB", timeout=3600, volumes={"/hf_cache": hf_cache})
    def label_open(requests: list[list[dict]]) -> dict:
        """Blind labels from an open model of another family, constrained to the four labels."""
        import time

        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        start = time.time()
        llm = LLM(
            OPEN_MODEL,
            tokenizer_mode="mistral",
            config_format="mistral",
            load_format="mistral",
            max_model_len=8192,
            seed=0,
        )
        params = SamplingParams(
            temperature=0.0,
            max_tokens=12,
            structured_outputs=StructuredOutputsParams(choice=list(LABELS)),
        )
        outputs = llm.chat(requests, params)
        hf_cache.commit()
        labels = [o.outputs[0].text.strip() for o in outputs]
        return {
            "labels": [x if x in LABELS else None for x in labels],
            "seconds": time.time() - start,
        }

    @app.local_entrypoint()
    def open_model():
        from src.eval_data import load_jsonl, papers_by_id

        claims = load_jsonl(Path("data/claims/eval.jsonl"))
        papers = papers_by_id(Path("data/papers"))
        requests = [build_messages(c, blind_evidence(c, papers[c["arxiv_id"]])) for c in claims]
        reply = label_open.remote(requests)
        stats = compare(claims, reply["labels"])
        stats.update({"model": OPEN_MODEL, "seconds": reply["seconds"]})
        Path("data/claims/crosscheck.jsonl").write_text(
            "".join(
                json.dumps({"i": i, "second_label": s}) + "\n"
                for i, s in enumerate(reply["labels"])
            )
        )
        Path("results/crosscheck_agreement.json").write_text(json.dumps(stats, indent=1))
        print(json.dumps(stats, indent=1))
        print("to review:", len(review_ids(claims, reply["labels"])))

except ImportError:  # pragma: no cover
    pass
