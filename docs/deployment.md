# Deployment and full pipeline

Everything GPU-related runs on [Modal](https://modal.com). Local tooling uses Python 3.14 and uv; the
Modal images use Python 3.12 with vLLM 0.35.0.

## One-time setup

```bash
uv sync --group dev
modal setup                                   # log in
modal secret create huggingface-secret HF_TOKEN=...
modal secret create anthropic-secret ANTHROPIC_API_KEY=...       # claim generation only
modal secret create claim-detective-keys API_KEY=... JUDGE_KEY=...
```

`API_KEY` is what callers send as `X-API-Key`; `JUDGE_KEY` protects the internal vLLM server.

## Pipeline, in order

| Step | Command | Output |
|---|---|---|
| Papers | `uv run python -m src.papers` | `data/papers/*.json` |
| Claims | `modal run src/claimgen.py::submit`, then `modal run src/claimgen.py::collect --batch-id <id>` | `data/claims/train.jsonl`, `eval.jsonl` |
| Blind cross-check | `modal run src/crosscheck.py::open_model` | `results/crosscheck_agreement.json` |
| Human check | `uv run python -m src.handcheck write-review`, `serve`, `read` | `data/claims/gold.jsonl` |
| Baseline eval | `modal run src/modal_judge.py::evaluate --tag base-notitle --remove-title` | `results/eval_base-notitle_eval.json` |
| Train LoRA | `modal run src/train_lora.py --name judge-v1` | adapter in volume `claim-detective-adapters`, `results/train_judge-v1.json` |
| LoRA eval | `modal run src/modal_judge.py::evaluate --adapter judge-v1 --tag lora-v1-notitle --remove-title` | `results/eval_lora-v1-notitle_eval.json` |
| Comparison judges | `modal run src/modal_judge.py::evaluate --judge <name>` (names in `src/judge_configs.py`) | `results/eval_<name>_eval.json` |
| Search comparison | `uv run --extra retrieval python -m src.retrieval_compare` | `results/retrieval_compare.json` |
| Deploy | `modal deploy src/deploy.py` | live API |
| Speed and cost | `uv run python -m src.latency` | `results/latency.json` |
| Demo | `uv run --extra demo python -m src.demo` | page at http://127.0.0.1:7860 |

## What `modal deploy src/deploy.py` creates

| Function | Hardware | Role |
|---|---|---|
| `judge_server` | L4 GPU | `vllm serve Qwen/Qwen3-4B --enable-lora --lora-modules judge=/adapters/judge-v1 --enable-prefix-caching` (OpenAI-compatible) |
| `api` | CPU | FastAPI gateway from `src/api.py`, with the papers baked into the image; uploaded papers (sentences only) in volume `claim-detective-library`, shared by all gateway containers and kept across cold starts |

Both scale to zero when idle. The judge stays up 15 minutes after the last request
(`scaledown_window`). A cold start takes about three minutes; the gateway answers `503` until the
judge is ready.

## Keeping it warm for a presentation

```bash
MIN_CONTAINERS=1 modal deploy src/deploy.py    # one judge and one gateway always on (L4 about $0.80/h)
modal deploy src/deploy.py                     # back to scale-to-zero afterwards
```
