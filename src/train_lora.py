"""LoRA fine-tuning of Qwen3-4B as the claim judge, on Modal.

    modal run src/train_lora.py --name judge-v1

Training examples are the generated train claims with BM25 evidence, exactly as the judge
sees them at inference. Claims whose source sentence was not retrieved are dropped from
training: their gold label is not decidable from the evidence the model is shown.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.judge import target_json

BASE_MODEL = "Qwen/Qwen3-4B"
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
TRAIN = {"epochs": 2, "lr": 2e-4, "batch_size": 4, "grad_accum": 4, "max_len": 1024, "seed": 0}
MAX_REASON_WORDS = 20


def short_reason(text: str, max_words: int = MAX_REASON_WORDS) -> str:
    words = text.split()
    return " ".join(words[:max_words]).rstrip(",;") + ("." if len(words) > max_words else "")


def training_examples(items: list[dict], explanations: list[str]) -> list[dict]:
    """Chat messages plus target text; skips claims the evidence cannot decide."""
    out = []
    for item, why in zip(items, explanations):
        if not item["retrieval_hit"]:
            continue
        target = target_json(item["label"], item["evidence_pos"], short_reason(why))
        out.append({"messages": item["messages"], "target": target, "label": item["label"]})
    return out


# ---- Modal (GPU) ----
try:  # pragma: no cover
    import modal

    app = modal.App("claim-detective-train")
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "torch", "transformers", "peft", "accelerate", "huggingface_hub[hf_transfer]"
        )
        .env({"HF_HOME": "/hf_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
        .add_local_python_source("src")
    )
    hf_cache = modal.Volume.from_name("claim-detective-hf-cache", create_if_missing=True)
    adapters = modal.Volume.from_name("claim-detective-adapters", create_if_missing=True)

    @app.function(
        image=image,
        gpu="L4",
        timeout=3 * 3600,
        volumes={"/hf_cache": hf_cache, "/adapters": adapters},
        secrets=[modal.Secret.from_name("huggingface-secret")],
    )
    def train(examples: list[dict], name: str) -> dict:
        import importlib.metadata as md
        import time

        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            set_seed,
        )

        set_seed(TRAIN["seed"])
        tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        rows = []
        for ex in examples:
            prompt = tok.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            t_ids = tok(ex["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
            ids = (p_ids + t_ids)[: TRAIN["max_len"]]
            labels = ([-100] * len(p_ids) + t_ids)[: TRAIN["max_len"]]
            rows.append({"input_ids": ids, "labels": labels})

        def collate(batch):
            width = max(len(r["input_ids"]) for r in batch)
            pad = tok.pad_token_id
            return {
                "input_ids": torch.tensor(
                    [r["input_ids"] + [pad] * (width - len(r["input_ids"])) for r in batch]
                ),
                "labels": torch.tensor(
                    [r["labels"] + [-100] * (width - len(r["labels"])) for r in batch]
                ),
                "attention_mask": torch.tensor(
                    [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in batch]
                ),
            }

        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = get_peft_model(
            model,
            LoraConfig(
                **LORA,
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
        )
        args = TrainingArguments(
            output_dir="/tmp/out",
            num_train_epochs=TRAIN["epochs"],
            learning_rate=TRAIN["lr"],
            per_device_train_batch_size=TRAIN["batch_size"],
            gradient_accumulation_steps=TRAIN["grad_accum"],
            lr_scheduler_type="cosine",
            warmup_steps=10,
            bf16=True,
            logging_steps=10,
            save_strategy="no",
            report_to=[],
            seed=TRAIN["seed"],
            remove_unused_columns=False,
        )
        start = time.time()
        trainer = Trainer(model=model, args=args, train_dataset=rows, data_collator=collate)
        trainer.train()
        out_dir = f"/adapters/{name}"
        model.save_pretrained(out_dir)
        meta = {
            "name": name,
            "base_model": BASE_MODEL,
            "lora": LORA,
            "train": TRAIN,
            "n_examples": len(rows),
            "train_s": time.time() - start,
            "log": trainer.state.log_history,
            "versions": {p: md.version(p) for p in ("torch", "transformers", "peft", "accelerate")},
        }
        Path(out_dir, "train_meta.json").write_text(json.dumps(meta, indent=1))
        adapters.commit()
        hf_cache.commit()
        return meta

    @app.local_entrypoint()
    def main(name: str = "judge-v1", limit: int = 0):
        from src.eval_data import load_jsonl, make_items, papers_by_id

        claims = load_jsonl(Path("data/claims/train.jsonl"))
        if limit:
            claims = claims[:limit]
        items = make_items(claims, papers_by_id(Path("data/papers")))
        examples = training_examples(items, [c["explanation"] for c in claims])
        print(f"{len(examples)} training examples from {len(claims)} claims")
        meta = train.remote(examples, name)
        Path(f"results/train_{name}.json").write_text(json.dumps(meta, indent=1))
        losses = [e["loss"] for e in meta["log"] if "loss" in e]
        print("train_s", round(meta["train_s"]), "first/last loss", losses[:1], losses[-1:])
        print("versions", meta["versions"])

except ImportError:  # pragma: no cover
    pass
