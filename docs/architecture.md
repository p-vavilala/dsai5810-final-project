# Architecture

The system runs as two Modal services: a CPU gateway that performs every step except model inference,
and a GPU inference server that runs only the model.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "16px", "primaryColor": "#e8f0fe", "primaryTextColor": "#0b1f3a", "primaryBorderColor": "#1a56db", "secondaryColor": "#e8f0fe", "tertiaryColor": "#f5f7fb", "lineColor": "#8a9bb5", "edgeLabelBackground": "#ffffff", "clusterBkg": "#f5f7fb", "clusterBorder": "#1a56db", "titleColor": "#0b1f3a"}}}%%
flowchart TB
    U[Client / demo page] -->|POST /check, X-API-Key| G

    subgraph G[Gateway: FastAPI on Modal CPU]
        direction TB
        G1[Authenticate and validate input] --> G2[Remove paper title from the retrieval query]
        G2 --> G3[BM25 over the paper's sentences, top 5]
        G3 --> G4[Build prompt: system instructions + title + 5 numbered sentences + full claim]
        G6[Parse JSON, verify the cited evidence index] --> G7[Response: verdict, quote, evidence, tokens, latency]
    end

    G4 -->|OpenAI-compatible request, JSON-schema constrained decoding, temperature 0| J
    subgraph J[Inference server: vLLM on Modal L4 GPU]
        J1[Qwen3-4B + LoRA adapter judge-v1, prefix caching]
    end
    J -->|JSON text| G6
```

## Request path

| Step | Service | Operation |
|---|---|---|
| 1 | Gateway | API-key authentication (`X-API-Key`); claim length 10-500 characters; the paper must be one of the 61 cached papers or an uploaded paper (`POST /papers/upload`, same text pipeline, sentences stored on a Modal volume). |
| 2 | Gateway | The paper title is removed from the retrieval query only. The title matches every sentence of the paper and adds noise; removing it raised the retrieval hit rate from 0.779 to 0.857 (`results/retrieval_compare.json`). |
| 3 | Gateway | Lexical retrieval (BM25) selects the 5 highest-scoring sentences, returned in document order. |
| 4 | Inference server | vLLM serves Qwen3-4B with the `judge-v1` LoRA adapter. Decoding is constrained to the JSON schema `{verdict, evidence, reason}`, greedy, with thinking mode disabled. The shared system prompt is reused through prefix caching. |
| 5 | Gateway | The output is parsed. A malformed output, or one whose evidence index falls outside 1-5, is mapped to NOT_ENOUGH_INFO with `grounded: false`. |
| 6 | Gateway | Response: verdict, quoted sentence, all 5 evidence sentences, token counts and latency. |

## Service split

- The gateway requires no GPU, so retrieval, validation and authentication run on low-cost CPU
  containers.
- The inference server scales to zero when idle and loads in about three minutes on the next
  request (cold start). During loading the gateway returns `503` with a retry message.
- The inference server exposes a standard OpenAI-compatible API, so the gateway is tested against a
  mocked inference function without a GPU (`tests/test_api.py`).

## Offline pipeline

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "16px", "primaryColor": "#e8f0fe", "primaryTextColor": "#0b1f3a", "primaryBorderColor": "#1a56db", "secondaryColor": "#e8f0fe", "tertiaryColor": "#f5f7fb", "lineColor": "#8a9bb5", "edgeLabelBackground": "#ffffff", "clusterBkg": "#f5f7fb", "clusterBorder": "#1a56db", "titleColor": "#0b1f3a"}}}%%
flowchart TD
    P[61 arXiv ML papers -> sentences] --> C[Claude Opus 5.5 generates labeled claims]
    C --> S{Split by paper}
    S -->|46 papers, 1,380 claims| T[Training set]
    S -->|15 papers, 447 claims| E[Held-out evaluation set]
    E --> X[Blind relabeling: Mistral Small 3.2] --> H[Review of disagreements]
    T --> L[LoRA fine-tuning on L4]
    L --> V[Evaluation on the held-out set]
    E --> V
    V --> R[results/]
```

Details: [data.md](data.md), [model_card.md](model_card.md), [results.md](results.md).
