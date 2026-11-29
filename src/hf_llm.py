"""Hugging Face Inference API adapter for RAG Assistant.

Loads HF_TOKEN from .env or environment. Falls back to echo mode if unavailable.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def _load_token() -> str | None:
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip()
    return None


HF_TOKEN = _load_token()
HF_API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3"


def hf_generate(prompt: str, max_new_tokens: int = 256) -> str:
    """Call HF Inference API; fall back to echo if token unavailable."""
    if not HF_TOKEN:
        return f"[HF_TOKEN not set — echo] {prompt[:200]}"

    payload = json.dumps({
        "inputs": prompt,
        "parameters": {"max_new_tokens": max_new_tokens, "return_full_text": False},
    }).encode()

    req = urllib.request.Request(
        HF_API_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
            if isinstance(result, list) and result:
                return result[0].get("generated_text", "").strip()
            return str(result)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        return f"[HF API error {e.code}] {body[:300]}"
    except Exception as exc:  # noqa: BLE001
        return f"[HF error] {exc}"


def rag_answer_with_llm(context_chunks: list[str], query: str) -> str:
    """Build a prompt from retrieved chunks and generate an answer via HF."""
    context = "\n\n".join(f"- {c}" for c in context_chunks[:4])
    prompt = (
        f"[INST] You are a helpful assistant. Use ONLY the context below to answer.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer concisely. [/INST]"
    )
    return hf_generate(prompt)
