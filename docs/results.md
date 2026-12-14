# Results

All numbers come from files in `results/`. Test set: 447 claims from 15 papers not used in training
(119 SUPPORTED, 119 EXAGGERATED, 119 CONTRADICTED, 90 NOT_ENOUGH_INFO). Predictions written before
each run, with the actual results next to them, are in `results/predictions.md`.

## Before and after training

Same claims, same evidence (deployed search: paper title removed from the query), same prompt and
decoding. Only the LoRA adapter differs.

| | Untrained Qwen3-4B | Qwen3-4B + LoRA |
|---|---|---|
| Accuracy | 0.711 | **0.908** |
| Macro-F1 | 0.686 | **0.910** |
| Valid output | 1.000 | 1.000 |
| Recall SUPPORTED | 0.97 | 0.94 |
| Recall EXAGGERATED | 0.87 | 0.84 |
| Recall CONTRADICTED | 0.18 | **0.88** |
| Recall NOT_ENOUGH_INFO | 0.87 | 0.99 |

Files: `results/eval_base-notitle_eval.json`, `results/eval_lora-v1-notitle_eval.json`.

### Confusion matrices (rows: answer key, columns: model)

Untrained Qwen3-4B:

| | SUPPORTED | EXAGGERATED | CONTRADICTED | NOT_ENOUGH_INFO |
|---|---|---|---|---|
| SUPPORTED | 115 | 3 | 0 | 1 |
| EXAGGERATED | 11 | 103 | 0 | 5 |
| CONTRADICTED | 9 | **87** | 22 | 1 |
| NOT_ENOUGH_INFO | 1 | 11 | 0 | 78 |

Qwen3-4B + LoRA:

| | SUPPORTED | EXAGGERATED | CONTRADICTED | NOT_ENOUGH_INFO |
|---|---|---|---|---|
| SUPPORTED | 112 | 3 | 3 | 1 |
| EXAGGERATED | 2 | 100 | 11 | 6 |
| CONTRADICTED | 2 | 8 | **105** | 4 |
| NOT_ENOUGH_INFO | 0 | 1 | 0 | 89 |

The untrained model labeled 87 of 119 contradicted claims as EXAGGERATED and used CONTRADICTED only 22
times (all correct). After training it labeled 105 of them correctly.

## Comparison with other models

Every judge got the same 447 claims, the same 5 evidence sentences (earlier search, full claim as
query) and the same prompt. Judges that reason first answered without constrained decoding and with
their recommended sampling ([sampling.md](sampling.md)).

| Judge | Size | Accuracy | Macro-F1 | Recall EXAG | Recall CON | Valid | Output tokens / claim |
|---|---|---|---|---|---|---|---|
| **Qwen3-4B + LoRA** | 4B | **0.902** | **0.902** | **0.84** | **0.89** | 0.998 | 39 |
| Qwen3-4B, thinking on | 4B | 0.832 | 0.830 | 0.77 | 0.71 | 0.982 | 338 |
| Qwen3-8B | 8B | 0.779 | 0.771 | 0.42 | 0.83 | 0.989 | 47 |
| Mistral Small 3.2 | 24B | 0.752 | 0.720 | 0.26 | 0.87 | 1.000 | 42 |
| Qwen3-4B, untrained | 4B | 0.691 | 0.659 | 0.82 | 0.16 | 1.000 | 46 |
| DeepSeek-R1-Distill-Qwen-7B | 7B | 0.667 | 0.632 | 0.18 | 0.68 | 0.893 | 302 |

Files: `results/eval_<judge>_eval.json`. R1-Distill's invalid answers were misspelled verdicts
("EXAGG", "EXAGGERSATED") and missing evidence numbers. Comparisons with frontier models were left out
on purpose: the answer key was written by Claude, so a Claude judge would partly grade itself.

## Search

Hit rate = the claim's source sentence is among the 5 retrieved sentences, on the 357 test claims that
have a source sentence (`results/retrieval_compare.json`, laptop CPU).

| Search | Claim as written | Title removed | Time per claim |
|---|---|---|---|
| BM25 | 0.779 | **0.857** | about 1 ms |
| Hybrid (BM25 + embeddings, rank fusion) | 0.608 | 0.854 | about 14 ms |
| Reranker (bge-reranker-base over hybrid top 20) | 0.675 | 0.815 | about 1 s |
| Embeddings (bge-small-en-v1.5) | 0.440 | 0.793 | about 14 ms |

74% of test claims begin with the paper's full title. Removing it from the search query (the paper is
already chosen) helped every method; BM25 stayed best and fastest. The test claims were written from
paper sentences and reuse their wording, which favors keyword search; paraphrased real-world claims
may favor embeddings. With the title removed, the end-to-end scores changed from 0.902 to 0.908 (LoRA)
and 0.691 to 0.711 (untrained).

## Training

Loss 1.81 to 0.19 over 2 epochs, 1,414 s on one L4 (`results/train_judge-v1.json`).

## Answer-key checks

Blind relabeling by Mistral Small 3.2 agreed with the key on 73% of claims, but only 4% of EXAGGERATED
claims (`results/crosscheck_agreement.json`). Human review of disagreements: in progress.

## A paper outside the cached set

The GPT-2 paper (OpenAI PDF, not on arXiv, never seen in training) was uploaded through
`POST /papers/upload` (286 sentences). Three claims, three correct verdicts, each with the quoted
line; for example "state of the art on all eight datasets" was judged EXAGGERATED with the paper's
"7 out of 8" sentence (`results/upload_demo.md`).

## Serving

Live API on one L4 judge container, 72 test claims (`results/latency.json`, measured from a laptop
over the internet).

| | One request at a time | Eight in parallel |
|---|---|---|
| Latency p50 | 1.71 s | 2.18 s |
| Latency p95 | 2.13 s | 2.79 s |
| Throughput | 0.56 claims/s | 3.54 claims/s |
| GPU cost per 1,000 claims (L4 at $0.80/h) | $0.40 | $0.063 |

Wake-up from scale-to-zero took 231 s. Average 409 prompt tokens and 39 output tokens per claim; every
answer was grounded.

## Conclusions

**Evidence search.** I compared four ways of finding the evidence sentences: keyword search (BM25),
meaning-based search (embeddings), a hybrid of the two, and a reranker. Plain BM25 was both the most
accurate and the fastest: the right sentence was in the top 5 for 85.7% of test claims, in about 1 ms
per claim. The biggest gain came from removing the paper's title from the search query. Since most
claims start with the title, it matched every sentence equally and drowned out the useful words;
removing it raised BM25 from 77.9% to 85.7% and improved every other method too. Keyword search wins
here because claims tend to reuse the paper's own wording. For loosely paraphrased claims,
meaning-based search is the natural next step.

**What training changed.** A claim checker can fail in two opposite directions: being too soft,
calling a contradiction an exaggeration, or being too harsh, calling an exaggeration a
contradiction. Untrained models fall on one side or the other. Qwen3-4B was too soft: it labeled 87 of
119 contradicted claims as exaggerated, giving a contradiction recall of only 18%. Larger models were
too harsh: Mistral Small 3.2 (24B) caught only 26% of exaggerated claims, and Qwen3-8B 42%. Letting
the model think first helped (83.2%), but at about 338 output tokens per claim instead of 39. LoRA
training taught the small model where the line is: accuracy rose from 71.1% to 90.8%, with 84% recall
on EXAGGERATED and 88% on CONTRADICTED. A 4B model with a small adapter outperformed models two to six
times its size on this task, at a fraction of the output length.

**The tool in real use.** The motivation is my own research workflow. When I write a paper with an AI
agent, every revision can rephrase a sentence that carries a citation, and a rephrasing can stretch or
flip what the source says. Asking the agent to re-verify every citation each time means re-fetching and
re-reading each paper, which is slow, uses tokens better spent on the writing, and is itself open to
hallucination. Claim Detective makes this a cheap, repeatable check: I upload the papers I cite once,
and after each revision every citing sentence is checked as a claim against its source, returning a
verdict and the exact supporting line in about 1.7 s, at roughly $0.06 per 1,000 checks. To test it
beyond the training papers, I uploaded the GPT-2 paper, which the model had never seen and which is not
on arXiv. All three claims were judged correctly, including "state of the art on all eight datasets,"
which the model labeled EXAGGERATED by quoting the paper's own "7 out of 8." Every verdict comes with
the sentence it relied on.
