"""Measure the live API: latency one request at a time, throughput with parallel requests, and
GPU cost per 1,000 claims.

Run: uv run python -m src.latency   (reads the key from notes/.api_key or $CLAIM_API_KEY)
Writes results/latency.json. The first request may hit a cold start; it is timed separately.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API_URL = "https://p-vavilala--claim-detective-api-api.us-east.modal.run"
# Modal L4 list price per hour, used for the cost estimate (one judge GPU).
L4_USD_PER_HOUR = 0.80


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(latencies_s: list[float], wall_s: float, usd_per_hour: float = L4_USD_PER_HOUR):
    """Latency percentiles, throughput, and GPU cost per 1,000 claims at that throughput."""
    n = len(latencies_s)
    per_claim_s = wall_s / n
    return {
        "n": n,
        "p50_s": percentile(latencies_s, 50),
        "p95_s": percentile(latencies_s, 95),
        "max_s": max(latencies_s),
        "claims_per_s": n / wall_s,
        "usd_per_1000_claims": usd_per_hour * per_claim_s * 1000 / 3600,
    }


def sample_requests(claims: list[dict], n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    picked = rng.sample(claims, min(n, len(claims)))
    return [{"paper_id": c["arxiv_id"], "claim": c["claim"]} for c in picked]


def run(post, requests: list[dict], concurrency: int) -> tuple[list[float], list[dict], float]:
    """Send requests with `concurrency` workers; `post(body) -> (seconds, json)`."""
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        replies = list(pool.map(post, requests))
    wall = time.perf_counter() - start
    return [r[0] for r in replies], [r[1] for r in replies], wall


def main() -> None:  # pragma: no cover - calls the live API
    import httpx

    from src.eval_data import load_jsonl

    key = os.environ.get("CLAIM_API_KEY") or Path("notes/.api_key").read_text().strip()
    client = httpx.Client(base_url=API_URL, headers={"X-API-Key": key}, timeout=120)

    def post(body: dict) -> tuple[float, dict]:
        t = time.perf_counter()
        r = client.post("/check", json=body)
        r.raise_for_status()
        return time.perf_counter() - t, r.json()

    claims = load_jsonl(Path("data/claims/eval.jsonl"))
    reqs = sample_requests(claims, 72)
    wake_start = time.perf_counter()
    while True:  # wake the judge; 503 means it is still loading
        r = client.post("/check", json=reqs[0])
        if r.status_code == 200:
            break
        time.sleep(10)
    wake_s = time.perf_counter() - wake_start

    lat1, out1, wall1 = run(post, reqs[:16], concurrency=1)
    lat8, out8, wall8 = run(post, reqs[16:], concurrency=8)
    result = {
        "api": API_URL,
        "gpu": "L4 (one judge container)",
        "usd_per_hour_assumed": L4_USD_PER_HOUR,
        "wake_up_s": wake_s,
        "one_at_a_time": summarize(lat1, wall1),
        "eight_in_parallel": summarize(lat8, wall8),
        "mean_prompt_tokens": sum(o["prompt_tokens"] for o in out1 + out8) / len(out1 + out8),
        "mean_output_tokens": sum(o["output_tokens"] for o in out1 + out8) / len(out1 + out8),
        "grounded_rate": sum(o["grounded"] for o in out1 + out8) / len(out1 + out8),
    }
    Path("results/latency.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
