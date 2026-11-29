"""Tests for Project 1: RBAC Hybrid RAG Assistant."""

from pathlib import Path
from fastapi.testclient import TestClient

from rag_engine import HybridRAGIndex, create_rag_app, default_corpus, evaluate_golden_dataset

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
