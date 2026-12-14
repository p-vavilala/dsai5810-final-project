# Claim Detective

[![Test, Format, and Lint](https://github.com/p-vavilala/dsai5810-final-project/actions/workflows/ci.yml/badge.svg)](https://github.com/p-vavilala/dsai5810-final-project/actions/workflows/ci.yml)

A citation-checking tool for machine-learning papers, built as a personal project to support research
writing. For each citing statement in a draft (a claim), it retrieves evidence from the cited paper,
returns one of four verdicts, and quotes the sentence from the paper that the verdict rests on.
Qwen3-4B with a LoRA adapter reaches 90.8% accuracy (macro-F1 0.910) on a held-out evaluation set split
by paper and outperforms models up to six times its parameter count.

DSAI 5810 (LLMs in Production) final project, Pallavi Vavilala.

![Check a claim](docs/screenshots/demo_check_exaggerated.jpg)

## Try it in 30 seconds

```bash
curl -X POST "https://p-vavilala--claim-detective-api-api.us-east.modal.run/check" \
  -H "X-API-Key: $CLAIM_API_KEY" -H "Content-Type: application/json" \
  -d '{"paper_id": "2106.09685", "claim": "LoRA reduces GPU memory by 10 times for any large language model."}'
```

The answer is `EXAGGERATED`, with the paper's own sentence: *"...LoRA can reduce the number of
trainable parameters by 10,000 times and the GPU memory requirement by 3 times."* The API key is
shared on request. The GPU scales to zero when idle, so the first call after a quiet period returns
`503` for about 3-4 minutes while the model loads (cold start); warm p50 latency is 1.7 s. More
ready-to-run requests, one per verdict: [examples/](examples/).

## The problem: citation accuracy

One problem I ran into while writing my research paper was citations that misrepresented their
sources. A citing statement should report what its source says, but in revision it can drift: a result
from one model or dataset stated as universal (overgeneralization), a number inflated (numerical
distortion), a finding inverted, or a result attributed to a paper that never reports it. This was most
frequent when I drafted with an AI agent, since each revision can rephrase a citing statement and change
what it asserts about the source. Verifying a citation requires locating the relevant passage in
the source and comparing it with the citing statement. Delegating this to a frontier model on every
revision means re-retrieving and re-reading each source, which is slow, costly in tokens, and itself
prone to hallucination. General-purpose models are also unreliable at the distinction that matters most
here: separating an overstated citation from a false one. I frame the check as scientific claim
verification, in which each citing statement is a claim to be verified against its cited paper.

## The four verdicts

| Verdict | Citation error | Definition | Example: the paper says "3x faster on small datasets" |
|---|---|---|---|
| SUPPORTED | none (accurate citation) | The paper states the claim | "3x faster on small datasets" |
| EXAGGERATED | overgeneralization, numerical inflation | The paper states a narrower, smaller or less certain version | "3x faster on all datasets" |
| CONTRADICTED | inversion, incompatible value | The paper states the opposite | "slower on small datasets" |
| NOT_ENOUGH_INFO | unsupported attribution | The paper does not address the claim | "uses less memory" |

Each verdict other than SUPPORTED flags a citation for revision, and the quoted sentence lets the
reader confirm the flag against the source.

## How it works

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "16px", "primaryColor": "#e8f0fe", "primaryTextColor": "#0b1f3a", "primaryBorderColor": "#1a56db", "secondaryColor": "#e8f0fe", "tertiaryColor": "#f5f7fb", "lineColor": "#8a9bb5", "edgeLabelBackground": "#ffffff", "clusterBkg": "#f5f7fb", "clusterBorder": "#1a56db", "titleColor": "#0b1f3a"}}}%%
flowchart TB
    A["Claim + cited paper"] --> B["Lexical retrieval (BM25)<br/>top 5 sentences"]
    B --> C["Qwen3-4B + LoRA on vLLM<br/>JSON-schema constrained decoding"]
    C --> D["Grounding check<br/>cited sentence must be retrieved"]
    D --> E["Verdict + quoted sentence"]
```

1. Retrieval. Lexical retrieval (BM25) selects the top 5 sentences of the paper for the claim, with
   the paper title removed from the query.
2. Classification. Qwen3-4B with a LoRA adapter receives the claim and the 5 numbered sentences and
   outputs a JSON object (verdict, evidence index, reason) under constrained decoding against a JSON
   schema, with greedy decoding (temperature 0) and thinking mode disabled.
3. Grounding check. The gateway accepts a verdict only if its evidence index refers to one of the
   retrieved sentences; otherwise the answer is mapped to NOT_ENOUGH_INFO and flagged as ungrounded.
   Every returned quote is therefore a sentence of the paper.

The judge is served by vLLM on an L4 GPU on Modal with scale-to-zero; retrieval, authentication,
uploads and the grounding check run in a separate CPU gateway (FastAPI). Details:
[architecture](docs/architecture.md).

## Results

Held-out evaluation set: 447 claims from 15 papers excluded from training (split by paper).

| Judge (same claims, evidence and prompt) | Size | Accuracy | Macro-F1 |
|---|---|---|---|
| **Qwen3-4B + LoRA (this project)** | 4B | **0.908** | **0.910** |
| Qwen3-4B, thinking on | 4B | 0.832 | 0.830 |
| Qwen3-8B | 8B | 0.779 | 0.771 |
| Mistral Small 3.2 | 24B | 0.752 | 0.720 |
| Qwen3-4B, no training (baseline) | 4B | 0.711 | 0.686 |
| DeepSeek-R1-Distill-Qwen-7B | 7B | 0.667 | 0.632 |

The LoRA row and the baseline row use the deployed search (paper title removed from the query); the
comparison judges were run with the earlier search, on which the LoRA judge scored 0.902 and the
baseline 0.691. The largest gain is on contradictions: recall rose from 0.18 to 0.88. Per-verdict
recall, confusion matrices, search comparison and conclusions: [docs/results.md](docs/results.md).

## Check your own papers

`POST /papers/upload` ingests any paper PDF, for example the sources cited in a draft, and returns
an id for `/check`, so a paper is indexed once and its citations are re-verified after every
revision. Uploads use the same extraction and sentence segmentation as the 61 cached papers and only
the sentences are persisted (Modal volume), never the PDF; the arXiv PDF of LoRA yields the identical 255 sentences as the cached copy.
On the GPT-2 paper (an OpenAI PDF, not on arXiv, unseen in training) the judge classified all three
test claims correctly ([results/upload_demo.md](results/upload_demo.md)). Details:
[API](docs/api.md#post-papersupload-check-claims-against-your-own-papers).

## Read next

| Document | What you will learn |
|---|---|
| [Glossary](docs/glossary.md) | Definitions of the technical terms used in this repository |
| [Data](docs/data.md) | Paper corpus (61 papers), synthetic claim generation (1,827 claims), split by paper, answer-key cross-check |
| [Architecture](docs/architecture.md) | Online request path (gateway, retrieval, judge) and offline pipeline |
| [Sampling](docs/sampling.md) | Decoding configuration: greedy, constrained decoding, thinking disabled; comparison-judge sampling |
| [Model card](docs/model_card.md) | Base model, LoRA hyperparameters, training run, evaluation, intended use, limitations |
| [Results](docs/results.md) | Evaluation, confusion matrices, judge comparison, retrieval study, serving metrics, conclusions |
| [API](docs/api.md) | Endpoints, request/response schemas, error codes, Python client example |
| [Deployment](docs/deployment.md) | Reproduction: one command per pipeline stage, Modal deployment, warm-up |
| [Results files](results/README.md) | Index of saved run outputs and the reported numbers each one backs |
| [Examples](examples/) | API requests that return each of the four verdicts, and a PDF upload |

## Run it yourself

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/), a [Modal](https://modal.com) account
for the GPU parts.

```bash
uv sync --group dev
uv run pytest                                   # tests, no GPU or network needed
uv run python -m src.papers                     # download and split the papers into data/papers/
uv run --extra demo python -m src.demo          # demo page at http://127.0.0.1:7860
```

The demo page (Gradio) has two tabs: claim verification, including PDF upload, and "Fool the
detective", an adversarial mode in which the user writes a subtly altered claim with its true verdict
and the judge's answer is scored against it.
The full pipeline (corpus construction, claim generation, cross-check, training, evaluation,
deployment) is listed with one command per stage in [docs/deployment.md](docs/deployment.md#pipeline-in-order).

## Repository layout

| Path | Contents |
|---|---|
| `src/papers.py` | Download papers from arXiv, extract and split sentences |
| `src/claimgen.py` | Generate labeled claims (Claude Opus 5.5, Batches API), split by paper |
| `src/crosscheck.py` | Blind second labeling with Mistral Small 3.2 |
| `src/handcheck.py` | Human review of label disagreements |
| `src/evidence.py`, `src/retrieval.py` | BM25 retrieval; dense, hybrid and cross-encoder reranking baselines |
| `src/judge.py`, `src/judge_configs.py` | Prompt construction, JSON schema, output parsing; comparison-judge configurations |
| `src/train_lora.py` | LoRA training on Modal |
| `src/modal_judge.py`, `src/metrics.py` | Batch evaluation on Modal and scoring |
| `src/api.py`, `src/deploy.py` | FastAPI gateway (including paper upload) and Modal deployment |
| `src/demo.py` | Gradio demo page |
| `src/latency.py`, `src/retrieval_compare.py` | Latency/throughput benchmark and retrieval study |
| `docs/` | Documentation (reading order above) and demo screenshots |
| `results/` | Every number reported, as saved run outputs, with an index |
| `examples/` | Ready-to-run API requests |
| `tests/` | pytest suite (model calls are faked) |

Paper text and generated claims (`data/`) are not included because arXiv licenses vary; the scripts
above rebuild them from arXiv. The code is released under the [MIT License](LICENSE). AI coding
assistants were used during development.
