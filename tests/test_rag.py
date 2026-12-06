"""Tests for the RBAC Hybrid RAG Assistant."""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient

from hf_llm import hf_generate, rag_answer_with_llm
from rag_assistant import (
    GOLDEN_DATASET,
    RETRIEVAL_MODES,
    DocumentChunk,
    HybridRAGIndex,
    RAGAgent,
    chunk_text,
    default_corpus,
    evaluate_agent,
    evaluate_golden_dataset,
    evaluate_items,
    llm,
    load_golden_dataset,
    tokenize,
)
from rag_assistant.api import create_rag_app

DATASET = GOLDEN_DATASET

# Regression gate: CI fails if retrieval quality drops below these floors.
MIN_RECALL_AT_3 = 0.85
MIN_EXACT_CODE_RECALL_AT_1 = 1.0


@pytest.fixture(autouse=True)
def _llm_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests offline and deterministic regardless of the developer's .env."""
    monkeypatch.setattr(llm, "_read_dotenv", lambda key: None)
    for key in ("LLM_MODE", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "HF_TOKEN", "RAG_EMBEDDER", "RAG_BACKEND"):
        monkeypatch.delenv(key, raising=False)


# --- Golden dataset regression gate -------------------------------------------------


def test_golden_dataset_is_well_formed() -> None:
    items = load_golden_dataset(DATASET)
    chunk_ids = {c.chunk_id for c in default_corpus()}
    assert len(items) >= 20
    assert len({i["id"] for i in items}) == len(items)
    for item in items:
        assert set(item["expected_chunk_ids"]) <= chunk_ids, item["id"]
        assert item["type"] in {"exact_code", "lookup", "paraphrase", "rbac_probe", "out_of_scope"}
        assert (item["type"] in {"rbac_probe", "out_of_scope"}) == (not item["expected_chunk_ids"])


@pytest.mark.parametrize("mode", RETRIEVAL_MODES)
def test_no_rbac_leaks_in_any_mode(mode: str) -> None:
    index = HybridRAGIndex(default_corpus())
    for k in (1, 3, 5):
        summary, rows = evaluate_items(index, load_golden_dataset(DATASET), k=k, mode=mode)
        assert summary["rbac_leaks"] == 0.0
        assert all(r["passed"] for r in rows if r["type"] in {"rbac_probe", "out_of_scope"})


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


def _brute_force_bm25(index: HybridRAGIndex, query: str, i: int, k1: float = 1.5, b: float = 0.75) -> float:
    """Textbook BM25 over a single document, computed without the inverted index."""
    import math
    from collections import Counter

    docs = [Counter(tokenize(c.title + " " + c.text)) for c in index.chunks]
    avg = sum(sum(d.values()) for d in docs) / len(docs)
    score = 0.0
    for term in set(tokenize(query)):
        df = sum(1 for d in docs if term in d)
        tf = docs[i].get(term, 0)
        if tf:
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * sum(docs[i].values()) / avg))
    return score


@pytest.mark.parametrize("query", ["refund approval", "ERR-QD-408 qdrant worker", "pgvector embeddings index", "zzz"])
def test_inverted_index_matches_brute_force_bm25(query: str) -> None:
    index = HybridRAGIndex(default_corpus())
    everyone = set(range(len(index.chunks)))
    fast = index.bm25_scores(tokenize(query), everyone)
    for i in everyone:
        assert fast.get(i, 0.0) == pytest.approx(_brute_force_bm25(index, query, i), abs=1e-9)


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
    assert set(evaluation) == {"before_vector_only", "bm25_only", "after_hybrid_rrf", "agent"}
    agent = client.post("/agent", json={"query": "Who won the 2022 football world cup?", "role": "public"}).json()
    assert agent["status"] == "abstained" and agent["trace"]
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


def test_llm_answer_citing_unretrieved_chunk_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "live")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")

    def fake_urlopen(request, timeout):  # type: ignore[no-untyped-def]
        body = {"choices": [{"message": {"content": "Rotate it with vault-cli [eng-runbook#2]"}}]}
        return _FakeResponse(json.dumps(body).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    result = HybridRAGIndex(default_corpus()).answer("refund approval limit", role="public")
    assert result["generator"] == "extractive"
    assert "vault-cli" not in result["answer"]


# --- Agent ---------------------------------------------------------------------------


def test_agent_answers_and_abstains_with_trace() -> None:
    agent = RAGAgent(HybridRAGIndex(default_corpus()))
    ok = agent.run("How should the ingestion worker handle ERR-QD-408?", role="engineering")
    assert ok["status"] == "answered"
    assert ok["citations"][0]["chunk_id"] == "eng-runbook#0"
    assert [s["action"] for s in ok["trace"]] == ["retrieve", "grade", "answer"]

    off_topic = agent.run("Who won the 2022 football world cup?", role="public")
    assert off_topic["status"] == "abstained" and off_topic["citations"] == []
    assert "rewrite" in [s["action"] for s in off_topic["trace"]]


def test_agent_never_reveals_restricted_documents() -> None:
    agent = RAGAgent(HybridRAGIndex(default_corpus()))
    blocked = agent.run("What is FIN-Q4-ACC-99 and who signs it off?", role="public")
    nothing = agent.run("What is the CEO's annual salary?", role="public")
    assert blocked["status"] == nothing["status"] == "abstained"
    assert blocked["answer"] == nothing["answer"]  # same message: existence is not leaked


def test_agent_golden_gate() -> None:
    summary, _ = evaluate_agent(RAGAgent(HybridRAGIndex(default_corpus())), load_golden_dataset(DATASET))
    assert summary["abstention_recall"] == 1.0
    assert summary["rbac_leaks"] == 0.0
    assert summary["answer_accuracy"] >= 0.8


def test_agent_uses_llm_rewrite_when_live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "live")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    calls: list[str] = []

    def fake_urlopen(request, timeout):  # type: ignore[no-untyped-def]
        content = json.loads(request.data)["messages"][-1]["content"]
        calls.append(content)
        if content.startswith("Rewrite"):
            reply = "forgot password reset"
        elif content.startswith("Does"):
            reply = "yes" if "Forgot Password" in content else "no"
        else:
            reply = "Use the Forgot Password link [product-faq#0]"
        return _FakeResponse(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    result = RAGAgent(HybridRAGIndex(default_corpus())).run("My login stopped working, what now?", role="public")
    assert any(c.startswith("Rewrite") for c in calls)
    assert result["status"] == "answered"
    assert result["citations"][0]["chunk_id"] == "product-faq#0"


# --- Vector database backend ---------------------------------------------------------


def _toy_embedder(texts: list[str]) -> list[list[float]]:
    vocab = ["refund", "password", "qdrant", "invoice", "cfo", "incident", "sla", "pgvector"]
    return [[1.0 if w in t.lower() else 0.0 for w in vocab] + [0.1] for t in texts]


def test_qdrant_backend_hybrid_with_rbac_filter() -> None:
    pytest.importorskip("qdrant_client")
    from rag_assistant.vectorstore import QdrantHybridIndex

    index = QdrantHybridIndex(default_corpus(), embedder=_toy_embedder)
    assert index.search("ERR-QD-408", role="engineering", top_k=1, mode="bm25")[0][0].chunk_id == "eng-runbook#0"
    hits = index.search("Who must approve a refund above $50?", role="public", top_k=3, mode="hybrid")
    assert "refund-policy#0" in [c.chunk_id for c, _ in hits]
    for mode in RETRIEVAL_MODES:
        public_hits = index.search("FIN-Q4-ACC-99 CFO sign-off", role="public", top_k=10, mode=mode)
        assert all("public" in c.allowed_roles for c, _ in public_hits)
    summary, _ = evaluate_items(index, load_golden_dataset(DATASET), k=3, mode="bm25")
    assert summary["rbac_leaks"] == 0.0 and summary["recall_exact_code"] == 1.0
