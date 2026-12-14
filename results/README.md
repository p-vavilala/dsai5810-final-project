# Results files

Every number in the README and in `docs/` comes from one of these files. They are saved outputs of
the runs listed in [docs/deployment.md](../docs/deployment.md#pipeline-in-order).

## Naming

| Part of the name | Meaning |
|---|---|
| `base` | Qwen3-4B with no training (the baseline) |
| `lora-v1` | Qwen3-4B with the trained LoRA adapter `judge-v1` (the deployed model) |
| `-notitle` | The paper title was removed from the search query; this is the deployed setup |
| no `-notitle` | The earlier search, with the claim used as written; all comparison judges were run this way |
| `mistral-24b`, `qwen3-8b`, `qwen3-4b-think`, `r1-distill-7b` | Comparison judges (Mistral Small 3.2 24B, Qwen3-8B, Qwen3-4B with thinking on, DeepSeek-R1-Distill-Qwen-7B) |

Each `eval_*_eval.json` file has a `summary` (accuracy, macro-F1, valid rate, per-verdict precision,
recall and F1, confusion matrix, token counts) and `rows` (one entry per test claim: claim, answer
key, prediction, evidence, raw model output).

## Files

| File | Contents | Backs |
|---|---|---|
| `eval_lora-v1-notitle_eval.json` | Trained model, deployed search, 447 test claims | Headline 0.908 accuracy / 0.910 macro-F1; per-verdict recall in [results](../docs/results.md#before-and-after-training) |
| `eval_base-notitle_eval.json` | Untrained model, deployed search | Baseline 0.711 / 0.686; contradiction recall 0.18 |
| `eval_lora-v1_eval.json` | Trained model, earlier search | 0.902, the row compared with other judges |
| `eval_base_eval.json` | Untrained model, earlier search | 0.691 in the comparison table |
| `eval_qwen3-4b-think_eval.json` | Qwen3-4B, thinking on | 0.832; about 338 output tokens per claim |
| `eval_qwen3-8b_eval.json` | Qwen3-8B | 0.779 |
| `eval_mistral-24b_eval.json` | Mistral Small 3.2 (24B) | 0.752; 0.26 recall on EXAGGERATED |
| `eval_r1-distill-7b_eval.json` | DeepSeek-R1-Distill-Qwen-7B | 0.667; 0.893 valid rate |
| `retrieval_compare.json` | Hit rate and time per claim for BM25, embeddings, hybrid and reranker, with and without the title | Search table in [results](../docs/results.md#search) (BM25 0.779 to 0.857) |
| `train_judge-v1.json` | LoRA settings, library versions, training time and loss log | [Model card](../docs/model_card.md) (loss 1.81 to 0.19, 1,414 s on one L4) |
| `crosscheck_agreement.json` | Blind second labeling of the test answer key by Mistral Small 3.2 | 73% overall agreement in [data](../docs/data.md#checking-the-answer-key) |
| `latency.json` | Live API speed: p50/p95 latency, throughput, wake-up time, tokens per claim | Serving table in [results](../docs/results.md#serving) (1.71 s p50, 3.54 claims/s, 231 s cold start) |
| `upload_demo.md` | Three claims checked against the uploaded GPT-2 paper | 3 of 3 correct, [README](../README.md#check-your-own-papers) |
| `predictions.md` | Expected results written before each run, with the actual results next to them | Prediction record |
