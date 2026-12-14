# Data

## Papers

The corpus is a fixed list of 62 widely cited ML papers (LoRA, Llama 2, FlashAttention, InstructGPT,
Constitutional AI and others); 61 were retrieved from arXiv (H2O was not found). `src/papers.py`
downloads each PDF, extracts the text, removes the References section, and segments the text into
sentences of 30-600 characters. A fixed cached corpus keeps evaluation reproducible and the live system
independent of arXiv availability; additional papers enter through `POST /papers/upload`
([api.md](api.md)), which applies the same pipeline.

## Claims

Claims are synthetic. `src/claimgen.py` selects finding-bearing sentences (numeric results,
comparisons such as "outperforms") and prompts Claude Opus 5.5 through the Message Batches API to
generate, from each sentence, one SUPPORTED, one EXAGGERATED and one CONTRADICTED claim, plus 6
NOT_ENOUGH_INFO claims per paper on topics the paper does not cover. Each claim retains the index of
its source sentence. The three error verdicts correspond to the citation errors targeted by the
system: overgeneralization or numerical inflation (EXAGGERATED), inversion (CONTRADICTED) and
unsupported attribution (NOT_ENOUGH_INFO).

| | Papers | Claims | SUPPORTED / EXAGGERATED / CONTRADICTED / NOT_ENOUGH_INFO |
|---|---|---|---|
| Train | 46 | 1,380 | 368 / 368 / 368 / 276 |
| Test | 15 | 447 | 119 / 119 / 119 / 90 |

- Held-out split by paper: no paper appears in both sets, so evaluation claims cannot be answered from
  paper-specific facts memorized during training.
- Generation cost $2.32 (171,112 input and 197,618 output tokens at batch rates), zero failed
  requests (`data/claims/generation_meta.json`).
- The first generation round produced NOT_ENOUGH_INFO claims drawn from the generator's parametric
  knowledge of the papers; the instructions were restricted to topics the paper never discusses.
- Training uses 1,226 of the 1,380 claims: claims whose source sentence was not in the BM25 top 5
  were excluded, so the model is never trained to issue a verdict without supporting evidence.

## Checking the answer key

The evaluation labels come from the same model that generated the claims, so the answer key was
checked independently.

1. Blind second labeler (`src/crosscheck.py`): Mistral Small 3.2 (24B) labeled all 447 evaluation
   claims without access to the generator's labels. Agreement 0.73 overall: 0.97 on SUPPORTED, 0.97 on
   CONTRADICTED, 1.00 on NOT_ENOUGH_INFO, and 0.04 on EXAGGERATED, where Mistral mostly answered
   CONTRADICTED (`results/crosscheck_agreement.json`).
2. Manual review (`src/handcheck.py`): 46 claims (30 EXAGGERATED disagreements, 6 other
   disagreements, 10 random agreements) reviewed against the source sentence.

## Scope

- Each claim is derived from a single sentence; claims that combine several passages or tables are
  outside the current task definition.
- 74% of evaluation claims begin with the paper's full title, which motivated removing the title
  from the retrieval query ([results.md](results.md#search)).
