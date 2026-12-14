# Sampling and decoding

| Setting | Value | Rationale |
|---|---|---|
| Temperature | 0 (greedy decoding) | Identical inputs must produce identical verdicts. Stochastic sampling would let a lower-probability verdict be selected on some requests. |
| Max output tokens | 160 | The output is a short JSON object; observed length is about 45 tokens (maximum 59 on the evaluation set). The cap bounds runaway generation. |
| Constrained decoding | JSON schema | Tokens that would violate `{"verdict": one of 4, "evidence": int or null, "reason": string}` are masked during decoding, so every output parses. The constraint governs format, not correctness. |
| Thinking mode | Off | The fine-tuned model without thinking (0.902) outperformed the untrained model with thinking (0.832), which generated about 7x more output tokens per claim (338 vs about 45). |
| Prefix caching | On | The system prompt is identical across requests; vLLM reuses its cached KV state and processes only the request-specific suffix. |

## Comparison models

Reasoning models (Qwen3-4B with thinking, DeepSeek-R1-Distill-Qwen-7B) were run with their
recommended sampling parameters (temperature 0.6, top-p 0.95, top-k 20 for Qwen3), since greedy
decoding induces repetition in reasoning models. Constrained decoding was disabled for them because it
would also constrain the reasoning trace; the prompt carried one additional line specifying the JSON
format. Non-reasoning comparison models used the same settings as the fine-tuned model. Configurations:
`src/judge_configs.py`.

## Grounding check

After decoding, `src/judge.py::parse_verdict` rejects any output whose `evidence` index does not refer
to one of the retrieved sentences and returns NOT_ENOUGH_INFO with `grounded: false`. The API never
returns a quote that is not a sentence from the paper.
