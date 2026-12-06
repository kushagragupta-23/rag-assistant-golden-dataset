"""Tests for the RBAC Hybrid RAG Assistant."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import llm
from hf_llm import hf_generate, rag_answer_with_llm
from rag_engine import (
    RETRIEVAL_MODES,
    DocumentChunk,
    HybridRAGIndex,
    chunk_text,
    create_rag_app,
    default_corpus,
    evaluate_golden_dataset,
    evaluate_items,
    load_golden_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "src" / "golden_dataset.json"

# Regression gate: CI fails if retrieval quality drops below these floors.
MIN_RECALL_AT_3 = 0.85
MIN_EXACT_CODE_RECALL_AT_1 = 1.0


@pytest.fixture(autouse=True)
def _llm_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests offline and deterministic regardless of the developer's .env."""
    monkeypatch.setattr(llm, "_read_dotenv", lambda key: None)
    for key in ("LLM_MODE", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "HF_TOKEN", "RAG_EMBEDDER"):
        monkeypatch.delenv(key, raising=False)


# --- Golden dataset regression gate -------------------------------------------------


def test_golden_dataset_is_well_formed() -> None:
    items = load_golden_dataset(DATASET)
    chunk_ids = {c.chunk_id for c in default_corpus()}
    assert len(items) >= 20
    assert len({i["id"] for i in items}) == len(items)
    for item in items:
        assert set(item["expected_chunk_ids"]) <= chunk_ids, item["id"]
        assert item["type"] in {"exact_code", "lookup", "paraphrase", "rbac_probe"}
        assert (item["type"] == "rbac_probe") == (not item["expected_chunk_ids"])


@pytest.mark.parametrize("mode", RETRIEVAL_MODES)
def test_no_rbac_leaks_in_any_mode(mode: str) -> None:
    index = HybridRAGIndex(default_corpus())
    for k in (1, 3, 5):
        summary, rows = evaluate_items(index, load_golden_dataset(DATASET), k=k, mode=mode)
        assert summary["rbac_leaks"] == 0.0
        assert all(r["passed"] for r in rows if r["type"] == "rbac_probe")


def test_hybrid_retrieval_quality_gate() -> None:
    index = HybridRAGIndex(default_corpus())
    at1 = evaluate_golden_dataset(index, DATASET, k=1, mode="hybrid")
    at3 = evaluate_golden_dataset(index, DATASET, k=3, mode="hybrid")
    assert at1["recall_exact_code"] >= MIN_EXACT_CODE_RECALL_AT_1
    assert at3["recall_at_k"] >= MIN_RECALL_AT_3
    assert 0.0 < at3["mrr"] <= 1.0


# --- Retriever behaviour -------------------------------------------------------------


def test_rrf_uses_standard_formula() -> None:
    chunks = [
        DocumentChunk("a#0", "a", "A", "alpha beta", ("public",)),
        DocumentChunk("b#0", "b", "B", "gamma delta", ("public",)),
    ]
    index = HybridRAGIndex(chunks, rrf_k=60)
    hits = index.search("alpha", role="public", mode="hybrid")
    assert [c.chunk_id for c, _ in hits] == ["a#0"]
    # Rank 1 in both the vector and BM25 lists: 2 / (60 + 1).
    assert hits[0][1] == pytest.approx(2 / 61, rel=1e-4)


def test_dense_embedder_can_be_plugged_in() -> None:
    """A dense encoder solves paraphrases that lexical retrieval cannot."""
    concepts = {"money": 0, "refund": 0, "prorated": 0, "credit": 0, "login": 1, "password": 1}

    def toy_embedder(texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0, 0.0, 0.01]
            for word, dim in concepts.items():
                if word in text.lower():
                    vec[dim] += 1.0
            vectors.append(vec)
        return vectors

    index = HybridRAGIndex(default_corpus(), embedder=toy_embedder)
    assert index.vector_backend == "dense"
    hits = index.search("I can't login", role="public", top_k=1, mode="vector")
    assert hits[0][0].chunk_id == "product-faq#0"


def test_invalid_mode_rejected() -> None:
    with pytest.raises(ValueError):
        HybridRAGIndex(default_corpus()).search("refund", mode="magic")


def test_empty_and_special_character_queries() -> None:
    index = HybridRAGIndex(default_corpus())
    assert index.answer("", role="public")["citations"] == []
    assert index.answer("!@#$%^&*()_+", role="engineering")["citations"] == []
    assert len(index.answer("refund " * 100, role="public")["citations"]) >= 1


def test_cross_role_probes() -> None:
    index = HybridRAGIndex(default_corpus())
    assert index.answer("ROTATE-CHK-2026 vault secret", role="public")["citations"] == []
    assert index.answer("FIN-Q4-ACC-99 CFO signoff", role="engineering")["citations"] == []
    ok = index.answer("FIN-Q4-ACC-99 CFO signoff", role="finance")
    assert "FIN-Q4-ACC-99" in ok["answer"] and ok["generator"] == "extractive"


# --- LLM generation ------------------------------------------------------------------


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_llm_answer_used_when_backend_live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "live")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    seen: dict[str, object] = {}

    def fake_urlopen(request, timeout):  # type: ignore[no-untyped-def]
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data)
        body = {"choices": [{"message": {"content": "Retry with backoff [eng-runbook#0]"}}]}
        return _FakeResponse(json.dumps(body).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    result = HybridRAGIndex(default_corpus()).answer("ERR-QD-408", role="engineering")
    assert result["generator"] == "llm"
    assert result["answer"] == "Retry with backoff [eng-runbook#0]"
    assert seen["url"] == "https://router.huggingface.co/v1/chat/completions"
    assert "[eng-runbook#0]" in seen["body"]["messages"][1]["content"]  # type: ignore[index]


def test_llm_failure_falls_back_to_extractive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "live")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")

    def boom(request, timeout):  # type: ignore[no-untyped-def]
        raise llm.urllib.error.URLError("down")

    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)
    result = HybridRAGIndex(default_corpus()).answer("ERR-QD-408", role="engineering")
    assert result["generator"] == "extractive"
    assert "ERR-QD-408" in result["answer"]


def test_hf_helpers_without_token() -> None:
    assert hf_generate("Test prompt").startswith("[HF_TOKEN not set")
    assert "30 days" in rag_answer_with_llm(["Refunds allowed within 30 days."], "Return window?")


# --- API -----------------------------------------------------------------------------


def test_api_endpoints() -> None:
    client = TestClient(create_rag_app())
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
    stats = client.get("/stats").json()
    assert stats["vector_backend"] == "tfidf" and stats["chunks"] == len(default_corpus())
    evaluation = client.get("/evaluate?k=3").json()
    assert set(evaluation) == {"before_vector_only", "bm25_only", "after_hybrid_rrf"}
    assert evaluation["after_hybrid_rrf"]["rbac_leaks"] == 0.0
    assert client.get("/evaluate?k=0").status_code == 422
    assert client.post("/query", json={"query": "refund", "mode": "magic"}).status_code == 400

    resp = client.post("/query", json={"query": "ERR-QD-408", "role": "engineering"})
    assert resp.status_code == 200 and "ERR-QD-408" in resp.json()["answer"]


def test_ingest_respects_rbac_and_rejects_duplicates() -> None:
    client = TestClient(create_rag_app())
    doc = {
        "doc_id": "sec-policy",
        "title": "Security Rotation Policy",
        "content": "Always rotate API keys every 90 days using KMS-ROT-90.",
        "allowed_roles": ["engineering"],
    }
    resp = client.post("/ingest", json=doc)
    assert resp.status_code == 200 and resp.json()["ingested_chunks"] == 1
    assert client.post("/ingest", json=doc).status_code == 409
    public = client.post("/query", json={"query": "KMS-ROT-90", "role": "public"}).json()
    assert all(c["doc_id"] != "sec-policy" for c in public["citations"])
    assert "KMS-ROT-90" not in public["answer"]
    eng = client.post("/query", json={"query": "KMS-ROT-90", "role": "engineering"}).json()
    assert eng["citations"][0]["chunk_id"] == "sec-policy#0"


def test_chunk_text_boundaries() -> None:
    assert chunk_text("Hello world.") == ["Hello world."]
    multi = "Paragraph one with some text.\n\nParagraph two with more details.\n\nParagraph three."
    assert len(chunk_text(multi, max_chars=40)) >= 2
