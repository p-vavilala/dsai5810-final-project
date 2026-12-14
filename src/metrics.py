"""Scores for judge runs: accuracy, macro-F1, per-label recall, confusion matrix."""

from __future__ import annotations

from collections import Counter

from src.judge import LABELS


def score(gold: list[str], pred: list[str]) -> dict:
    """Classification scores; labels outside LABELS count as wrong."""
    if len(gold) != len(pred):
        raise ValueError("gold and pred differ in length")
    n = len(gold)
    confusion = {g: dict.fromkeys(LABELS, 0) for g in LABELS}
    for g, p in zip(gold, pred):
        if p in LABELS:
            confusion[g][p] += 1
    per_label = {}
    for lab in LABELS:
        tp = confusion[lab][lab]
        support = sum(confusion[lab].values())
        predicted = sum(confusion[g][lab] for g in LABELS)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[lab] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    present = [lab for lab in LABELS if per_label[lab]["support"]]
    return {
        "n": n,
        "accuracy": sum(g == p for g, p in zip(gold, pred)) / n if n else 0.0,
        "macro_f1": sum(per_label[lab]["f1"] for lab in present) / len(present) if present else 0.0,
        "per_label": per_label,
        "confusion": confusion,
    }


def summarize_run(items: list[dict], results: list[dict]) -> dict:
    """Scores plus grounding and token stats for one judge run."""
    summary = score([i["label"] for i in items], [r["verdict"] for r in results])
    n = len(results)
    summary["valid_rate"] = sum(r["valid"] for r in results) / n if n else 0.0
    summary["problems"] = dict(Counter(r["problem"] for r in results if r["problem"]))
    summary["retrieval_hit_rate"] = sum(i["retrieval_hit"] for i in items) / n if n else 0.0
    summary["mean_prompt_tokens"] = sum(r["prompt_tokens"] for r in results) / n if n else 0.0
    summary["mean_output_tokens"] = sum(r["output_tokens"] for r in results) / n if n else 0.0
    return summary
