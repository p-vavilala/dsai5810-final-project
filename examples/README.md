# Examples

Requests against the live API, one per verdict, on the LoRA paper (arXiv 2106.09685). The verdicts
below were returned by the deployed judge. Set the endpoint and key first (the key is shared on
request):

```bash
export API=https://p-vavilala--claim-detective-api-api.us-east.modal.run
export CLAIM_API_KEY=...
```

After a period without traffic the first request returns `503` during the cold start (about 3-4
minutes); retry until it answers.

## One claim per verdict

| Claim | Verdict | Evidence sentence returned |
|---|---|---|
| LoRA reduces trainable parameters by 10,000 times compared with GPT-3 175B fine-tuned with Adam. | SUPPORTED | "Compared to GPT-3 175B fine-tuned with Adam, LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times." |
| LoRA reduces GPU memory by 10 times for any large language model. | EXAGGERATED | same sentence (3 times, for GPT-3 175B) |
| Unlike a fully fine-tuned model, LoRA adds extra inference latency when deployed. | CONTRADICTED | "...allows us to merge the trainable matrices with the frozen weights when deployed, introducing no inference latency compared to a fully fine-tuned model, by construction." |
| LoRA was evaluated on protein structure prediction benchmarks. | NOT_ENOUGH_INFO | none |

```bash
check() {
  curl -s -X POST "$API/check" \
    -H "X-API-Key: $CLAIM_API_KEY" -H "Content-Type: application/json" \
    -d "{\"paper_id\": \"$1\", \"claim\": \"$2\"}"
  echo
}

check 2106.09685 "LoRA reduces trainable parameters by 10,000 times compared with GPT-3 175B fine-tuned with Adam."
check 2106.09685 "LoRA reduces GPU memory by 10 times for any large language model."
check 2106.09685 "Unlike a fully fine-tuned model, LoRA adds extra inference latency when deployed."
check 2106.09685 "LoRA was evaluated on protein structure prediction benchmarks."
```

Each response contains `verdict`, `reason`, `quote` (the cited evidence sentence), the five
retrieved `evidence` sentences, `grounded`, `latency_ms` and token counts. Field definitions:
[docs/api.md](../docs/api.md).

## List the cached papers

```bash
curl -s "$API/papers" -H "X-API-Key: $CLAIM_API_KEY"
```

Returns `paper_id`, `title` and `source` (`arxiv` for the 61 cached papers, `uploaded` for PDFs added
through `/papers/upload`).

## Upload a paper and check a claim against it

```bash
curl -s -X POST "$API/papers/upload" -H "X-API-Key: $CLAIM_API_KEY" \
  -F "file=@language_models_are_unsupervised_multitask_learners.pdf" \
  -F "title=Language Models are Unsupervised Multitask Learners (GPT-2)"
# {"paper_id": "my-d9d852e289", "title": "...", "sentences": 286, "already_uploaded": false}

check my-d9d852e289 "GPT-2 achieved state-of-the-art performance on all eight language modeling datasets evaluated in the paper."
# verdict EXAGGERATED, quote: "...achieves state of the art results on 7 out of 8 tested language modeling datasets..."
```

The id is derived from the file content, so uploading the same PDF again returns the same id. Remove
an uploaded paper with `curl -X DELETE "$API/papers/<paper_id>" -H "X-API-Key: $CLAIM_API_KEY"`.
Results for three GPT-2 claims: [results/upload_demo.md](../results/upload_demo.md).
