# Predictions (written before each run) and actuals

## Claim Detective (written 2026-12-12 ~21:45 MST, before runs)
- Baseline plain Qwen3-4B, BM25 top-5, constrained JSON, eval split (447 claims): predict accuracy ~0.55, weakest on EXAGGERATED (recall ~0.3, often called SUPPORTED); valid JSON ~1.0.
- LoRA judge-v1 (r16, 2 epochs): predict accuracy ~0.75, EXAGGERATED recall ~0.65.
- Retrieval hit rate (source sentence in top-5): predict ~0.85.
- ACTUAL baseline (results/eval_base_eval.json): accuracy 0.691, macro-F1 0.659, valid JSON 1.00, retrieval hit 0.823. Prediction was wrong about the weak class: EXAGGERATED recall 0.82, but CONTRADICTED recall 0.16 (86 of 119 called EXAGGERATED).
- ACTUAL LoRA judge-v1 (results/eval_lora-v1_eval.json): accuracy 0.902, macro-F1 0.902, valid 0.998. CONTRADICTED recall 0.16 -> 0.89, EXAGGERATED 0.82 -> 0.84, SUPPORTED 0.94 -> 0.91, NEI 0.89 -> 0.99. Prediction (~0.75) was too low.

## Retrieval comparison (written 2026-12-13 before the run)
Hit rate = source sentence in the top 5, on the 447 eval claims. Reported two ways: all claims with
NOT_ENOUGH_INFO counted as hits (as in the eval files, BM25 = 0.823), and only the 357 claims that have a
source sentence. Embedding model BAAI/bge-small-en-v1.5, reranker BAAI/bge-reranker-base, laptop CPU.
- BM25 (source-only): ~0.78 (computed from 0.823, not a new run).
- Embedding: ~0.75-0.85; may lose on exact numbers, win on reworded claims.
- Hybrid (rank fusion): ~0.85-0.90, best of the cheap options.
- Reranker over hybrid top 20: ~0.88-0.93, but about 10x slower per claim on CPU.
- Weakest label for every method: CONTRADICTED (the claim flips the sentence's meaning).

## Comparison judges (written 2026-12-13 ~03:50 MST, before the runs)
Same 447 eval claims, same BM25 top-5 evidence, same prompt (thinking judges also get one line with
the JSON format, since constrained decoding is off for them). Detective for reference: plain 0.691,
LoRA judge-v1 0.902.
| Judge | Accuracy | CONTRADICTED recall | Mean output tokens | Notes |
|---|---|---|---|---|
| Qwen3-4B thinking on | 0.72-0.78 | 0.35-0.55 | 600-1500 | valid rate maybe 0.95-0.99 (free-form answer) |
| DeepSeek-R1-Distill-Qwen-7B | 0.55-0.70 | 0.3-0.6 | 800-2000 | weaker instruction following; lower valid rate |
| Qwen3-8B thinking off | 0.70-0.76 | 0.2-0.4 | ~45 | |
| Mistral Small 3.2 24B | 0.72-0.80 | 0.85+ | ~45 | from the cross-check: calls most EXAGGERATED claims CONTRADICTED, so EXAGGERATED recall low (<0.2) |
Expected: none reaches 0.902. Cost: about $1-2 total (estimate).
- ACTUAL (results/eval_<judge>_eval.json): Qwen3-4B thinking 0.832 (CON recall 0.71, 338 output tokens/claim, valid 0.982); R1-Distill-7B 0.667 (EXAG recall 0.18, valid 0.893: misspelled verdicts, missing evidence); Qwen3-8B 0.779 (EXAG 0.42); Mistral 24B 0.752 (EXAG 0.26, CON 0.87). Ranges were roughly right except thinking (higher than predicted) and token use (lower than predicted). None reached judge-v1's 0.902, as predicted.

## Re-test with title removed from the search query (written 2026-12-13 before the runs)
Search hit rate rises 0.779 -> 0.857 (source claims). Judge sees the full claim as before.
- Plain Qwen3-4B: ~0.69-0.71 (its errors are mostly CONTRADICTED -> EXAGGERATED, not retrieval misses).
- LoRA judge-v1: ~0.91-0.93 (more claims now come with their proof; the model was trained only on hits).
- ACTUAL (results/eval_base-notitle_eval.json, eval_lora-v1-notitle_eval.json): search hit (all claims) 0.823 -> 0.886. Plain Qwen3-4B 0.691 -> 0.711; LoRA judge-v1 0.902 -> 0.908 (macro-F1 0.902 -> 0.910, valid 1.000). Within the predicted ranges at the low end; the LoRA gain (+0.6 points, about 3 claims) is smaller than the run-to-run uncertainty, so it shows no harm rather than a clear win.

## Live API speed (written 2026-12-13 ~04:45 MST before the run)
- Wake-up from cold: 2.5-4 min. One at a time (warm): p50 ~2 s. Eight in parallel: p50 ~2.5-3.5 s,
  throughput ~2.5-4 claims/s. GPU cost: ~$0.05-0.10 per 1,000 claims at that throughput (L4 $0.80/h).
- ACTUAL (results/latency.json): wake-up 231 s (3.8 min). One at a time: p50 1.71 s, p95 2.13 s. Eight in parallel: p50 2.18 s, p95 2.79 s, 3.54 claims/s, $0.063 per 1,000 claims (one at a time: $0.40). 409 prompt / 39 output tokens on average, grounded 100%. Within predicted ranges; throughput at the high end.
