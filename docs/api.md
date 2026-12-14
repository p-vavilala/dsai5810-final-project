# API

Base URL: `https://p-vavilala--claim-detective-api-api.us-east.modal.run`
Interactive documentation: `GET /docs`.

Authentication: API key in the `X-API-Key` header, required on every endpoint except `/health`.

## Endpoints

| Method | Path | Key | Returns |
|---|---|---|---|
| GET | `/health` | no | `{"status": "ok", "papers": 61}` |
| GET | `/papers` | yes | `[{"paper_id": "2106.09685", "title": "LoRA: Low-Rank Adaptation of Large Language Models", "source": "arxiv"}, ...]` |
| POST | `/papers/upload` | yes | adds a paper PDF; returns its `paper_id` |
| DELETE | `/papers/{paper_id}` | yes | removes an uploaded paper (cached arXiv papers cannot be deleted) |
| POST | `/check` | yes | verdict for one claim |

## POST /check

Request:

| Field | Type | Notes |
|---|---|---|
| `paper_id` | string | arXiv id from `/papers`, or the `my-...` id of an uploaded paper |
| `claim` | string | 10-500 characters |
| `top_k` | int | number of evidence sentences passed to the model, 1-10, default 5 (the training setting) |

Example:

```bash
curl -X POST "$API/check" \
  -H "X-API-Key: $CLAIM_API_KEY" -H "Content-Type: application/json" \
  -d '{"paper_id": "2106.09685", "claim": "LoRA reduces trainable parameters by 10,000 times compared with GPT-3 175B fine-tuned with Adam."}'
```

Response fields:

| Field | Meaning |
|---|---|
| `verdict` | SUPPORTED, EXAGGERATED, CONTRADICTED or NOT_ENOUGH_INFO |
| `reason` | at most 20 words from the model |
| `quote` | the evidence sentence the verdict rests on, or null |
| `evidence` | all retrieved sentences passed to the model, in document order |
| `grounded` | false if the output was malformed or its evidence index matched no retrieved sentence (verdict is then NOT_ENOUGH_INFO) |
| `paper_title` | title of the paper |
| `latency_ms` | gateway-side latency: retrieval plus inference |
| `prompt_tokens`, `output_tokens` | input and output token counts |

## POST /papers/upload: check claims against your own papers

A paper is uploaded once and its id is then passed to `/check` any number of times, for example to
re-check every citing statement after each revision of a draft.

Multipart form fields: `file` (the PDF, at most 20 MB) and optional `title` (otherwise the PDF's
metadata title, otherwise the file name).

```bash
curl -X POST "$API/papers/upload" -H "X-API-Key: $CLAIM_API_KEY" \
  -F "file=@my_source.pdf" -F "title=Paper I cite in section 2"
# {"paper_id": "my-3f2a9c01d4", "title": "Paper I cite in section 2", "sentences": 241, "already_uploaded": false}
```

- The id is derived from a hash of the file contents, so re-uploading the same PDF returns the same
  id (`already_uploaded: true`) without reprocessing.
- The PDF passes through the same text pipeline as the 61 cached papers (`src/papers.py`: text
  extraction with pypdf, line joining, removal of the References section, segmentation into
  30-600 character sentences). Only the sentences and the title are stored (Modal volume
  `claim-detective-library`); the PDF is not retained.
- Uploaded papers form one library shared by all holders of the API key; `DELETE /papers/{paper_id}`
  removes a paper.

Uploading the arXiv PDF of LoRA (2106.09685) produced the same 255 sentences, in the same order,
as the cached copy, so for arXiv-style PDFs the search and the model see exactly what they saw in
the 90.8% evaluation. On the GPT-2 paper (an OpenAI PDF, not on arXiv) the model classified all three
test claims correctly with the correct quoted sentence: [results/upload_demo.md](../results/upload_demo.md).

## Errors

| Code | When |
|---|---|
| 401 | missing or wrong `X-API-Key` |
| 400 | upload is not a PDF, or no text could be read from it |
| 403 | tried to delete a cached arXiv paper |
| 404 | unknown `paper_id` |
| 413 | uploaded PDF larger than 20 MB |
| 422 | claim too short or too long, `top_k` out of range; uploaded PDF with fewer than 20 usable sentences (for example a scan without a text layer) |
| 503 | the inference server is starting after scale-to-zero (cold start); retry in about a minute |

## Python

```python
import httpx

client = httpx.Client(base_url=API, headers={"X-API-Key": key}, timeout=300)
r = client.post("/check", json={"paper_id": "2106.09685", "claim": "..."})
print(r.json()["verdict"], r.json()["quote"])
```
