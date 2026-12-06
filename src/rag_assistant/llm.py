"""Answer generation through any OpenAI-compatible chat endpoint.

One small client covers every backend the project supports:

* Hugging Face Inference Providers (``https://router.huggingface.co/v1``) with ``HF_TOKEN``
* a local Ollama server (``http://localhost:11434/v1``)
* vLLM or any other server that speaks ``/v1/chat/completions``

When no backend is configured, or the call fails, ``generate`` returns ``None`` and the
caller falls back to an extractive answer (the top retrieved chunk). That keeps the
service, the tests and the evaluation fully offline and deterministic by default.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HF_ROUTER_URL = "https://router.huggingface.co/v1"
DEFAULT_HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct"

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite every fact with its passage id in square brackets, for example [refund-policy#0]. "
    "If the context does not contain the answer, reply exactly: I don't know based on the provided documents."
)


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str | None
    timeout_s: float = 30.0


def _read_dotenv(key: str) -> str | None:
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{key}="):
            value = line.split("=", 1)[1].split("#", 1)[0].strip()
            return value or None
    return None


def _env(key: str, default: str | None = None) -> str | None:
    return os.getenv(key) or _read_dotenv(key) or default


def load_config() -> LLMConfig | None:
    """Return the configured backend, or ``None`` when generation is switched off.

    ``LLM_MODE=live`` turns generation on. Without ``LLM_BASE_URL``, a set ``HF_TOKEN``
    selects the Hugging Face router, otherwise a local Ollama server is assumed.
    """
    if (_env("LLM_MODE", "off") or "off").lower() != "live":
        return None
    hf_token = _env("HF_TOKEN")
    base_url = _env("LLM_BASE_URL")
    if base_url is None:
        base_url = HF_ROUTER_URL if hf_token else DEFAULT_OLLAMA_URL
    using_hf = base_url.rstrip("/") == HF_ROUTER_URL
    model = _env("LLM_MODEL", DEFAULT_HF_MODEL if using_hf else DEFAULT_OLLAMA_MODEL)
    api_key = hf_token if using_hf else _env("LLM_API_KEY")
    return LLMConfig(base_url=base_url.rstrip("/"), model=str(model), api_key=api_key)


def build_messages(query: str, passages: list[tuple[str, str]]) -> list[dict[str, str]]:
    """Build a grounded chat prompt from ``(chunk_id, text)`` passages."""
    context = "\n".join(f"[{chunk_id}] {text}" for chunk_id, text in passages)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]


def complete(prompt: str, config: LLMConfig | None = None, max_tokens: int = 64) -> str | None:
    """Plain single-turn completion (used by the agent to rewrite queries)."""
    config = config or load_config()
    if config is None:
        return None
    return _chat(config, [{"role": "user", "content": prompt}], max_tokens)


def _chat(config: LLMConfig, messages: list[dict[str, str]], max_tokens: int) -> str | None:
    payload = json.dumps(
        {"model": config.model, "temperature": 0.0, "max_tokens": max_tokens, "messages": messages}
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    request = urllib.request.Request(
        f"{config.base_url}/chat/completions", data=payload, headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout_s) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = str(data["choices"][0]["message"]["content"]).strip()
        return text or None
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError):
        return None


def generate(query: str, passages: list[tuple[str, str]], config: LLMConfig | None = None) -> str | None:
    """Generate a cited answer, or ``None`` if no backend is configured or the call fails."""
    config = config or load_config()
    if config is None or not passages:
        return None
    return _chat(config, build_messages(query, passages), max_tokens=256)


CITATION_RE = re.compile(r"\[([^\[\]\s]+#\d+)\]")


def citations_valid(answer: str, retrieved_ids: set[str]) -> bool:
    """True when the answer cites at least one chunk and every cited id was retrieved."""
    cited = set(CITATION_RE.findall(answer))
    return bool(cited) and cited <= retrieved_ids
