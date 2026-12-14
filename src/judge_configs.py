"""Comparison judges: other models given the same claims, evidence and prompt as the detective."""

from __future__ import annotations

GREEDY = {"temperature": 0.0, "max_tokens": 160}
# Reasoning models: the sampling their authors recommend (greedy decoding makes them loop).
THINKING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 6144}

MISTRAL_LOAD = {"tokenizer_mode": "mistral", "config_format": "mistral", "load_format": "mistral"}

JUDGES: dict[str, dict] = {
    "qwen3-4b-think": {
        "model": "Qwen/Qwen3-4B",
        "gpu": "L4",
        "thinking": True,
        "sampling": THINKING,
        "max_model_len": 8192,
    },
    "r1-distill-7b": {
        "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "gpu": "L4",
        "thinking": True,
        "merge_system": True,
        "sampling": {k: v for k, v in THINKING.items() if k != "top_k"},
        "max_model_len": 8192,
    },
    "qwen3-8b": {
        "model": "Qwen/Qwen3-8B",
        "gpu": "L4",
        "thinking": False,
        "sampling": GREEDY,
        "max_model_len": 4096,
    },
    "mistral-24b": {
        "model": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "gpu": "A100-80GB",
        "thinking": False,
        "sampling": GREEDY,
        "max_model_len": 8192,
        "llm_kwargs": MISTRAL_LOAD,
    },
}


def get(name: str) -> dict:
    """Config for one judge, with defaults filled in."""
    if name not in JUDGES:
        raise KeyError(f"unknown judge {name!r}; choose from {sorted(JUDGES)}")
    cfg = {"merge_system": False, "llm_kwargs": {}, **JUDGES[name]}
    cfg["constrained"] = not cfg["thinking"]
    return cfg
