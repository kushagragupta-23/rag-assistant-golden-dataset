"""Hugging Face helpers, kept for backwards compatibility.

New code should call ``llm.generate``. These wrappers send requests through the
Hugging Face Inference Providers router (the old ``api-inference.huggingface.co``
endpoint is retired) and return a readable fallback string when no token is set.
"""

from __future__ import annotations

from rag_assistant.llm import DEFAULT_HF_MODEL, HF_ROUTER_URL, LLMConfig, _env, generate


def _hf_config() -> LLMConfig | None:
    token = _env("HF_TOKEN")
    if not token:
        return None
    return LLMConfig(base_url=HF_ROUTER_URL, model=str(_env("LLM_MODEL", DEFAULT_HF_MODEL)), api_key=token)


def rag_answer_with_llm(context_chunks: list[str], query: str) -> str:
    """Answer ``query`` from plain-text chunks via the Hugging Face router."""
    first = context_chunks[0] if context_chunks else "no context"
    config = _hf_config()
    if config is None:
        return f"[HF_TOKEN not set] {first}"
    passages = [(f"chunk-{i}", text) for i, text in enumerate(context_chunks[:4])]
    return generate(query, passages, config) or f"[HF request failed] {first}"


def hf_generate(prompt: str) -> str:
    """Single-turn generation helper; echoes the prompt when no token is configured."""
    config = _hf_config()
    if config is None:
        return f"[HF_TOKEN not set — echo] {prompt[:200]}"
    return generate(prompt, [("prompt", prompt)], config) or "[HF request failed]"
