# Upload demo: GPT-2 paper

Paper: "Language Models are Unsupervised Multitask Learners" (GPT-2, OpenAI 2019), uploaded through
`POST /papers/upload` on the live deployment. It is not on arXiv and not among the 61 cached papers.
286 sentences extracted. Warm latency about 1.6 s per claim.

| Claim | Expected | Verdict | Quoted line |
|---|---|---|---|
| GPT-2 demonstrated the ability to perform translation and summarization without task-specific fine-tuning. | SUPPORTED | SUPPORTED | "We test GPT-2's ability to perform summarization on the CNN and Daily Mail dataset" |
| GPT-2 achieved state-of-the-art performance on all eight language modeling datasets evaluated in the paper. | EXAGGERATED | EXAGGERATED | "...achieves state of the art results on 7 out of 8 tested language modeling datasets in a zero-shot setting..." |
| Increasing the model size generally improved its performance on zero-shot learning tasks. | SUPPORTED | SUPPORTED | "...increasing it improves performance in a log-linear fashion across tasks." |

3 of 3 correct.
