import pytest

from src.latency import percentile, run, sample_requests, summarize


def test_percentile_nearest_rank():
    vals = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(vals, 50) == 3.0
    assert percentile(vals, 100) == 5.0
    assert percentile(vals, 0) == 1.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarize_cost_and_throughput():
    s = summarize([1.0, 2.0, 3.0, 4.0], wall_s=4.0, usd_per_hour=3.6)
    assert s["claims_per_s"] == 1.0
    # 1 s of a $3.60/h GPU per claim = $0.001 per claim = $1 per 1,000
    assert s["usd_per_1000_claims"] == pytest.approx(1.0)
    assert s["p95_s"] == 4.0 and s["max_s"] == 4.0


def test_sample_and_run():
    claims = [{"arxiv_id": f"p{i}", "claim": f"c{i}"} for i in range(10)]
    reqs = sample_requests(claims, 4)
    assert len(reqs) == 4 and set(reqs[0]) == {"paper_id", "claim"}
    assert sample_requests(claims, 4) == reqs  # same seed, same sample
    lat, out, wall = run(lambda b: (0.01, {"echo": b["claim"]}), reqs, concurrency=2)
    assert len(lat) == 4 and [o["echo"] for o in out] == [r["claim"] for r in reqs]
    assert wall >= 0
