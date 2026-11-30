"""Tests for Project 1: RBAC Hybrid RAG Assistant."""

from pathlib import Path
from fastapi.testclient import TestClient

from rag_engine import HybridRAGIndex, create_rag_app, default_corpus, evaluate_golden_dataset, chunk_text
from hf_llm import hf_generate, rag_answer_with_llm

ROOT = Path(__file__).resolve().parent.parent


def test_rag_rbac_and_recall_improvement() -> None:
    index = HybridRAGIndex(default_corpus())
    dataset_path = ROOT / "src" / "golden_dataset.json"

    before = evaluate_golden_dataset(index, dataset_path, k=1, mode="vector")
    after = evaluate_golden_dataset(index, dataset_path, k=1, mode="hybrid")

    assert before["rbac_leaks"] == 0.0
    assert after["rbac_leaks"] == 0.0
    assert after["recall_at_k"] > before["recall_at_k"]
    assert after["recall_at_k"] == 1.0
    assert after["faithfulness"] == 1.0
    assert after["context_precision"] == 1.0

    leak_probe = index.answer("What is FIN-Q4-ACC-99?", role="public", mode="hybrid")
    assert leak_probe["citations"] == []


def test_rag_api_endpoint() -> None:
    client = TestClient(create_rag_app())
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/evaluate?k=1").json()["after_hybrid_rrf"]["recall_at_k"] == 1.0
    resp = client.post("/query", json={"query": "ERR-QD-408", "role": "engineering"})
    assert resp.status_code == 200
    assert "ERR-QD-408" in resp.json()["answer"]
    assert resp.json()["latency_ms"] >= 0.0

    ingest_resp = client.post(
        "/ingest",
        json={
            "doc_id": "sec-policy",
            "title": "Security Rotation Policy",
            "content": "Always rotate API keys every 90 days using KMS-ROT-90.",
            "allowed_roles": ["engineering"],
        },
    )
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["ingested_chunks"] == 1
    assert client.get("/stats").json()["chunks"] >= 11
    assert client.post("/query", json={"query": "KMS-ROT-90", "role": "public"}).json()["citations"] == []
    assert "KMS-ROT-90" in client.post("/query", json={"query": "KMS-ROT-90", "role": "engineering"}).json()["answer"]


def test_cross_role_data_leakage_probes() -> None:
    """Rigorous probe verifying role isolation across finance, engineering and public."""
    index = HybridRAGIndex(default_corpus())
    
    # Public user probing engineering secret runbook
    pub_eng = index.answer("ROTATE-CHK-2026 vault secret", role="public", mode="hybrid")
    assert len(pub_eng["citations"]) == 0
    assert "Access restricted" in pub_eng["answer"]

    # Public user probing finance Q4 accruals
    pub_fin = index.answer("FIN-Q4-ACC-99 CFO signoff", role="public", mode="hybrid")
    assert len(pub_fin["citations"]) == 0
    assert "Access restricted" in pub_fin["answer"]

    # Engineering user probing finance Q4 accruals
    eng_fin = index.answer("FIN-Q4-ACC-99 CFO signoff", role="engineering", mode="hybrid")
    assert len(eng_fin["citations"]) == 0

    # Finance user querying their own document
    fin_ok = index.answer("FIN-Q4-ACC-99 CFO signoff", role="finance", mode="hybrid")
    assert len(fin_ok["citations"]) >= 1
    assert "FIN-Q4-ACC-99" in fin_ok["answer"]


def test_empty_and_special_character_queries() -> None:
    """Verifies edge case inputs (punctuation, whitespace, empty) do not crash the engine."""
    index = HybridRAGIndex(default_corpus())
    
    # Empty query
    empty_res = index.answer("", role="public", mode="hybrid")
    assert empty_res["citations"] == []

    # Only special characters
    punct_res = index.answer("!@#$%^&*()_+", role="engineering", mode="hybrid")
    assert isinstance(punct_res["answer"], str)

    # Very long repeated text
    long_q = "refund " * 100
    long_res = index.answer(long_q, role="public", mode="hybrid")
    assert len(long_res["citations"]) >= 1


def test_hf_llm_adapter_fallback() -> None:
    """Verifies HF Inference API adapter handles echo/fallback cleanly."""
    out = hf_generate("Test prompt")
    assert isinstance(out, str)
    assert len(out) > 0

    ans = rag_answer_with_llm(["Refunds allowed within 30 days."], "What is the return window?")
    assert isinstance(ans, str)
    assert len(ans) > 0


def test_chunk_text_boundaries() -> None:
    """Verifies sentence and paragraph boundary chunking."""
    short = "Hello world."
    assert chunk_text(short) == ["Hello world."]

    multi = "Paragraph one with some text.\n\nParagraph two with more details.\n\nParagraph three."
    chunks = chunk_text(multi, max_chars=40)
    assert len(chunks) >= 2
