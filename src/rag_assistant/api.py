"""FastAPI service: query, agent, ingest, evaluate."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import llm
from .agent import RAGAgent
from .corpus import DocumentChunk, default_corpus
from .embeddings import Embedder, embedder_from_env
from .evaluation import GOLDEN_DATASET, evaluate_agent, evaluate_items, load_golden_dataset
from .index import RETRIEVAL_MODES, HybridRAGIndex, answer_from_hits
from .text import chunk_text


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    role: str = Field(default="public")
    top_k: int = Field(default=3, ge=1, le=10)
    mode: str = Field(default="hybrid")


class AgentRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    role: str = Field(default="public")
    top_k: int = Field(default=3, ge=1, le=10)


class IngestDocumentRequest(BaseModel):
    doc_id: str = Field(..., min_length=2, max_length=200)
    title: str = Field(..., min_length=2, max_length=300)
    content: str = Field(..., min_length=10)
    allowed_roles: list[str] = Field(default_factory=lambda: ["public"], min_length=1)


def build_retriever(chunks: list[DocumentChunk], embedder: Embedder | None) -> Any:
    """``RAG_BACKEND=qdrant`` stores vectors in Qdrant (needs a dense embedder); default is in-memory."""
    if os.getenv("RAG_BACKEND", "memory").lower() == "qdrant":
        from .embeddings import MiniLMEmbedder
        from .vectorstore import QdrantHybridIndex

        return QdrantHybridIndex(chunks, embedder or MiniLMEmbedder(), url=os.getenv("QDRANT_URL") or None)
    return HybridRAGIndex(chunks, embedder=embedder)


def create_rag_app(chunks: Iterable[DocumentChunk] | None = None, embedder: Embedder | None = None) -> FastAPI:
    index = build_retriever(
        list(chunks) if chunks is not None else default_corpus(),
        embedder if embedder is not None else embedder_from_env(),
    )
    agent = RAGAgent(index)
    app = FastAPI(title="RBAC Hybrid RAG Assistant", version="0.3.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> dict[str, object]:
        return {
            "chunks": len(index.chunks),
            "documents": len({c.doc_id for c in index.chunks}),
            "roles": sorted({r for c in index.chunks for r in c.allowed_roles}),
            "vector_backend": index.vector_backend,
            "llm": "live" if llm.load_config() else "off (extractive answers)",
        }

    @app.post("/ingest")
    def ingest_doc(req: IngestDocumentRequest) -> dict[str, object]:
        if any(c.doc_id == req.doc_id for c in index.chunks):
            raise HTTPException(status_code=409, detail=f"doc_id '{req.doc_id}' already exists")
        new_chunks = [
            DocumentChunk(f"{req.doc_id}#{i}", req.doc_id, req.title, part, tuple(req.allowed_roles))
            for i, part in enumerate(chunk_text(req.content))
        ]
        index.add_chunks(new_chunks)
        return {"ingested_chunks": len(new_chunks), "total_chunks": len(index.chunks)}

    @app.get("/evaluate")
    def evaluate_rag(k: int = Query(default=1, ge=1, le=10)) -> dict[str, dict[str, float]]:
        items = load_golden_dataset(GOLDEN_DATASET)
        results = {mode: evaluate_items(index, items, k=k, mode=mode)[0] for mode in RETRIEVAL_MODES}
        return {
            "before_vector_only": results["vector"],
            "bm25_only": results["bm25"],
            "after_hybrid_rrf": results["hybrid"],
            "agent": evaluate_agent(agent, items, k=max(k, 3))[0],
        }

    @app.post("/query")
    def query_rag(req: QueryRequest) -> dict[str, object]:
        if req.mode not in RETRIEVAL_MODES:
            raise HTTPException(status_code=400, detail=f"mode must be one of {list(RETRIEVAL_MODES)}")
        t0 = time.perf_counter()
        hits = index.search(req.query, role=req.role, top_k=req.top_k, mode=req.mode)
        return answer_from_hits(req.query, hits, req.role, req.mode, (time.perf_counter() - t0) * 1000.0)

    @app.post("/agent")
    def agent_query(req: AgentRequest) -> dict[str, Any]:
        """Corrective RAG: grade evidence, retry with a rewritten query, or abstain. Returns the step trace."""
        return agent.run(req.query, role=req.role, top_k=req.top_k)

    @app.get("/", response_class=HTMLResponse)
    def ui() -> HTMLResponse:
        from ui_pages import render_rag_page

        return HTMLResponse(render_rag_page())

    return app
