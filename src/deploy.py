"""Deploy Claim Detective on Modal: vLLM judge server (L4 GPU) + FastAPI gateway (CPU).

    modal deploy src/deploy.py

Secret `claim-detective-keys` holds API_KEY (callers send it as X-API-Key) and JUDGE_KEY
(gateway -> vLLM). Both scale to zero; set MIN_CONTAINERS=1 during the presentation.
Uploaded papers (sentences only, never the PDF) live on the `claim-detective-library` Volume,
so they survive cold starts and are shared between gateway containers.
"""

from __future__ import annotations

import contextlib
import os
import subprocess

import modal

APP_NAME = "claim-detective-api"
BASE_MODEL = "Qwen/Qwen3-4B"
ADAPTER = os.environ.get("ADAPTER", "judge-v1")
VLLM_VERSION = "0.35.0"
PORT = 8000
MIN_CONTAINERS = int(os.environ.get("MIN_CONTAINERS", "0"))

app = modal.App(APP_NAME)
keys = modal.Secret.from_name("claim-detective-keys")
hf_cache = modal.Volume.from_name("claim-detective-hf-cache", create_if_missing=True)
adapters = modal.Volume.from_name("claim-detective-adapters", create_if_missing=True)
library = modal.Volume.from_name("claim-detective-library", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/hf_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
gateway_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi[standard]", "httpx", "pypdf", "python-multipart")
    .env({"PAPERS_DIR": "/root/data/papers", "LIBRARY_DIR": "/library"})
    .add_local_python_source("src")
    .add_local_dir("data/papers", "/root/data/papers")
)


def vllm_command(judge_key: str) -> list[str]:
    return [
        "vllm", "serve", BASE_MODEL,
        "--enable-lora",
        "--lora-modules", f"judge=/adapters/{ADAPTER}",
        "--max-lora-rank", "32",
        "--max-model-len", "4096",
        # Prefix caching reuses the shared system prompt's KV cache across requests.
        "--enable-prefix-caching",
        "--api-key", judge_key,
        "--host", "0.0.0.0",
        "--port", str(PORT),
    ]  # fmt: skip


@app.function(
    image=vllm_image,
    gpu="L4",
    secrets=[keys],
    volumes={"/hf_cache": hf_cache, "/adapters": adapters},
    scaledown_window=15 * 60,
    min_containers=MIN_CONTAINERS,
    timeout=24 * 3600,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=15 * 60)
def judge_server():
    subprocess.Popen(vllm_command(os.environ["JUDGE_KEY"]))


@app.function(
    image=gateway_image,
    secrets=[keys],
    volumes={"/library": library},
    min_containers=MIN_CONTAINERS,
)
@modal.concurrent(max_inputs=64)
@modal.asgi_app()
def api():
    os.environ.setdefault("JUDGE_URL", judge_server.get_web_url())
    from src.api import app_from_env

    def reload_library() -> None:
        # Reload can fail while a file is open; the next request syncs again.
        with contextlib.suppress(Exception):
            library.reload()

    return app_from_env(reload_library=reload_library, commit_library=library.commit)
