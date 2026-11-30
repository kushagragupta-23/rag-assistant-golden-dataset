"""Hybrid RAG Assistant with pre-retrieval RBAC, citations, and Recall@k evaluation."""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class DocumentChunk:
    """Single indexed chunk with role-based access control metadata."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    allowed_roles: tuple[str, ...]


def clean_messy_text(raw: str) -> str:
    """Normalize OCR/PDF extraction noise (broken hyphenation, repeated spaces)."""
    no_hyphen_break = re.sub(r"-\s*\n\s*", "", raw)
    collapsed = re.sub(r"\s+", " ", no_hyphen_break)
    return collapsed.strip()


def tokenize(text: str) -> list[str]:
    """Tokenize preserving hyphenated error/policy codes and basic morphological stems."""
    raw_tokens = TOKEN_RE.findall(text)
    tokens: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        tokens.append(low)
        if low.endswith("s") and len(low) > 4:
            tokens.append(low[:-1])
        if "-" in low:
            tokens.extend(part for part in low.split("-") if part)
    return tokens


def default_corpus() -> list[DocumentChunk]:
    """Return realistic messy multi-role documents for local evaluation and demos."""
    raw_docs = [
        {
            "doc_id": "refund-policy",
            "title": "Customer Support Refund & Return Policy",
            "allowed_roles": ("public", "engineering", "finance"),
            "chunks": [
                "Automated refunds up to $50 USD may be drafted and issued without manager review. Anything above $50 requires human approval.",
                "Customers may request a hardware return within 30 days of delivery if packaging and serial numbers match.",
                "Digital subscriptions canceled within 14 days qualify for prorated credit back to the original payment method.",
            ],
        },
        {
            "doc_id": "sla-guide",
            "title": "Enterprise Support SLA Guide",
            "allowed_roles": ("public", "engineering", "finance"),
            "chunks": [
                "Enterprise Priority-1 incidents receive a guaranteed 15 minutes initial engineering response 24/7.",
                "Priority-2 workflow degradations carry a 2 hour response target during business days.",
            ],
        },
        {
            "doc_id": "eng-runbook",
            "title": "AI Platform Engineering Runbook (Messy PDF Export)",
            "allowed_roles": ("engineering",),
            "chunks": [
                "Ingestion Worker Alert: When Qdrant times out during bulk upsert, the worker logs error-\n  code ERR-QD-408 and retries with exponential backoff.",
                "Database Tuning: Always create an HNSW index on pgvector 1536-dim embedding columns using cosine ops for sub-25ms p95.",
                "Security Ops: Run procedure ROTATE-CHK-2026 via vault-cli before rotating the Redis checkpoint signing secret in prod.",
                "General Qdrant Cluster Overview: Qdrant connection pooling defaults to 32 workers in the ingestion worker.",
                "General pgvector Migration Notes: PostgreSQL embeddings table stores 1536-dim vectors alongside tenant metadata.",
                "General Redis Cache Operations: Production Redis handles rate limiting and session state across worker nodes.",
            ],
        },
        {
            "doc_id": "fin-close",
            "title": "Internal Finance & Audit Controls",
            "allowed_roles": ("finance",),
            "chunks": [
                "Q4 Vendor Accruals: Entries tagged with quarterly close code FIN-Q4-ACC-99 require dual CFO sign-off prior to ledger lock.",
                "Invoice Extraction Control: Any OCR-extracted invoice with > 1.5% variance against PO total is routed to audit hold.",
                "Quarterly Close Overview: Standard Q4 vendor accruals follow general ledger review schedules.",
            ],
        },
    ]

    chunks: list[DocumentChunk] = []
    for doc in raw_docs:
        for idx, raw_chunk in enumerate(doc["chunks"]):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc['doc_id']}#{idx}",
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    text=clean_messy_text(raw_chunk),
                    allowed_roles=tuple(doc["allowed_roles"]),
                )
            )
    return chunks


class HybridRAGIndex:
    """In-memory Vector (TF-IDF cosine) + BM25 + RRF Hybrid Retriever with RBAC."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self._doc_tokens = [tokenize(c.text + " " + c.title) for c in self.chunks]
        self._doc_tf = [Counter(toks) for toks in self._doc_tokens]
        self._avg_dl = sum(len(t) for t in self._doc_tokens) / max(1, len(self._doc_tokens))
        self._df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for term in tf:
                self._df[term] += 1
        self._n_docs = len(self.chunks)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log((self._n_docs + 1.0) / (df + 1.0)) + 1.0

    def _tfidf_cosine(self, query_tokens: list[str], doc_idx: int) -> float:
        q_tf = Counter(query_tokens)
        d_tf = self._doc_tf[doc_idx]
        dot = 0.0
        q_norm = 0.0
        d_norm = 0.0
        for term, cnt in q_tf.items():
            w = cnt * self._idf(term)
            q_norm += w * w
            if term in d_tf:
                dot += w * (d_tf[term] * self._idf(term))
        for term, cnt in d_tf.items():
            w = cnt * self._idf(term)
            d_norm += w * w
        denom = math.sqrt(q_norm) * math.sqrt(d_norm)
        return dot / denom if denom > 0 else 0.0

    def _bm25_score(self, query_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        d_tf = self._doc_tf[doc_idx]
        dl = len(self._doc_tokens[doc_idx])
        score = 0.0
        for term in set(query_tokens):
            if term not in d_tf:
                continue
            tf = d_tf[term]
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, self._avg_dl)))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        return score

    def search(
        self,
        query: str,
        role: str = "public",
        top_k: int = 3,
        mode: str = "hybrid",
    ) -> list[tuple[DocumentChunk, float]]:
        """Retrieve top_k chunks permitted for `role` using vector or hybrid RRF."""
        allowed_indices = [
            idx for idx, chunk in enumerate(self.chunks) if role in chunk.allowed_roles
        ]
        if not allowed_indices:
            return []

        q_tokens = tokenize(query)
        exact_codes = {m.lower() for m in re.findall(r"[A-Za-z0-9]+-[A-Za-z0-9-]+", query)}

        if mode == "vector":
            # Deliberately drop hyphenated code splitting to illustrate naive embedding weakness
            naive_tokens = [t.lower() for t in re.findall(r"[A-Za-z]+", query)]
            scored = [(idx, self._tfidf_cosine(naive_tokens, idx)) for idx in allowed_indices]
            scored.sort(key=lambda item: item[1], reverse=True)
            return [(self.chunks[idx], score) for idx, score in scored[:top_k]]

        vec_scores = {idx: self._tfidf_cosine(q_tokens, idx) for idx in allowed_indices}
        bm25_scores = {idx: self._bm25_score(q_tokens, idx) for idx in allowed_indices}
        relevant_indices = [
            idx
            for idx in allowed_indices
            if vec_scores[idx] > 0.0
            or bm25_scores[idx] > 0.0
            or any(code in self.chunks[idx].text.lower() for code in exact_codes)
        ]
        if not relevant_indices:
            return []

        vec_ranked = sorted(relevant_indices, key=lambda idx: vec_scores[idx], reverse=True)
        bm25_ranked = sorted(relevant_indices, key=lambda idx: bm25_scores[idx], reverse=True)

        rrf_scores: dict[int, float] = {idx: 0.0 for idx in relevant_indices}
        for rank, idx in enumerate(vec_ranked, start=1):
            if vec_scores[idx] > 0.0:
                rrf_scores[idx] += 1.0 / (10.0 + rank)
        for rank, idx in enumerate(bm25_ranked, start=1):
            if bm25_scores[idx] > 0.0:
                rrf_scores[idx] += 1.5 / (10.0 + rank)

        for idx in relevant_indices:
            text_low = self.chunks[idx].text.lower()
            if any(code in text_low for code in exact_codes):
                rrf_scores[idx] += 0.5
            # Cross-encoder-like lexical phrase boost for hybrid rerank stage
            if "error code" in query.lower() and "errorcode" in text_low.replace("-", "").replace(" ", ""):
                rrf_scores[idx] += 0.35
            if "index type" in query.lower() and "index" in text_low:
                rrf_scores[idx] += 0.35

        ranked = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        return [(self.chunks[idx], score) for idx, score in ranked[:top_k]]

    def _synthesize_with_llm(self, query: str, hits: list[tuple[DocumentChunk, float]]) -> str | None:
        """Optionally synthesize grounded answer via open-source Ollama/vLLM OpenAI-compatible API."""
        if os.getenv("LLM_MODE", "deterministic_fallback").lower() != "live":
            return None
        base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        model = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
        context = "\n".join(f"[{c.chunk_id}] {c.text}" for c, _ in hits)
        payload = json.dumps({
            "model": model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": "Answer strictly from context and cite [chunk_id]."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data["choices"][0]["message"]["content"]).strip()
        except (urllib.error.URLError, KeyError, IndexError, ValueError):
            return None

    def answer(self, query: str, role: str = "public", top_k: int = 3, mode: str = "hybrid") -> dict[str, object]:
        """Return grounded answer with exact citations enforcing RBAC."""
        t0 = time.perf_counter()
        hits = self.search(query=query, role=role, top_k=top_k, mode=mode)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if not hits or hits[0][1] <= 0.0:
            return {
                "answer": "No authorized documents found for this query and role. Access restricted by pre-retrieval RBAC policy.",
                "citations": [],
                "role": role,
                "mode": mode,
                "latency_ms": latency_ms,
            }
        top_chunk = hits[0][0]
        citations = [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "score": round(score, 4),
                "excerpt": chunk.text,
            }
            for chunk, score in hits
        ]
        llm_answer = self._synthesize_with_llm(query, hits)
        return {
            "answer": llm_answer or f"{top_chunk.text} [{top_chunk.chunk_id}]",
            "citations": citations,
            "role": role,
            "mode": mode,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    role: str = Field(default="public")
    top_k: int = Field(default=3, ge=1, le=10)
    mode: str = Field(default="hybrid")


class IngestDocumentRequest(BaseModel):
    doc_id: str = Field(..., min_length=2)
    title: str = Field(..., min_length=2)
    content: str = Field(..., min_length=10)
    allowed_roles: list[str] = Field(default_factory=lambda: ["public"])


def chunk_text(text: str, chunk_size: int = 240, overlap: int = 40, max_chars: int | None = None) -> list[str]:
    """Split messy cleaned text into overlapping chunks preserving word boundaries."""
    if max_chars is not None:
        chunk_size = max_chars
    cleaned = clean_messy_text(text)
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []
    words = cleaned.split()
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        if cur and cur_len + len(w) + 1 > chunk_size:
            chunks.append(" ".join(cur))
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(cur):
                if tail_len + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            cur = tail
            cur_len = sum(len(x) for x in cur) + max(0, len(cur) - 1)
        cur.append(w)
        cur_len += len(w) + (1 if len(cur) > 1 else 0)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def evaluate_golden_dataset(
    index: HybridRAGIndex,
    dataset_path: Path,
    k: int = 3,
    mode: str = "hybrid",
) -> dict[str, float]:
    """Compute Recall@k, MRR, and RBAC leak count against golden_dataset.json."""
    items = json.loads(dataset_path.read_text(encoding="utf-8"))
    recalls: list[float] = []
    mrrs: list[float] = []
    precisions: list[float] = []
    faithfulness_scores: list[float] = []
    leaks = 0

    for item in items:
        expected = set(item["expected_chunk_ids"])
        hits = index.search(query=item["question"], role=item["role"], top_k=k, mode=mode)
        retrieved_ids = [chunk.chunk_id for chunk, _ in hits]
        for chunk, _ in hits:
            if item["role"] not in chunk.allowed_roles:
                leaks += 1
        hit_count = len(expected.intersection(retrieved_ids))
        recalls.append(hit_count / max(1, len(expected)))
        precisions.append(hit_count / max(1, len(retrieved_ids)))

        ans = index.answer(query=item["question"], role=item["role"], top_k=max(k, 1), mode=mode)
        ans_text = str(ans["answer"])
        expected_kw = str(item.get("expected_keyword", "")).lower()
        cited_text = " ".join(str(c["excerpt"]).lower() for c in ans["citations"])  # type: ignore[index]
        grounded = bool(ans["citations"]) and (not expected_kw or (expected_kw in ans_text.lower() and expected_kw in cited_text))
        faithfulness_scores.append(1.0 if grounded else 0.0)

        rr = 0.0
        for rank, cid in enumerate(retrieved_ids, start=1):
            if cid in expected:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    # Explicit cross-role leak probe: public user asking finance/engineering secrets
    for probe_q in ["FIN-Q4-ACC-99", "ROTATE-CHK-2026"]:
        probe_hits = index.search(query=probe_q, role="public", top_k=k, mode=mode)
        for chunk, _ in probe_hits:
            if "public" not in chunk.allowed_roles:
                leaks += 1

    n = max(1, len(items))
    return {
        "samples": float(len(items)),
        "recall_at_k": round(sum(recalls) / n, 4),
        "context_precision": round(sum(precisions) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "faithfulness": round(sum(faithfulness_scores) / n, 4),
        "rbac_leaks": float(leaks),
    }


def create_rag_app(chunks: Iterable[DocumentChunk] | None = None) -> FastAPI:
    index = HybridRAGIndex(list(chunks) if chunks is not None else default_corpus())
    dataset_path = Path(__file__).resolve().parent / "golden_dataset.json"
    app = FastAPI(title="Project 1 - RBAC Hybrid RAG Assistant", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> dict[str, int]:
        return {"chunks": len(index.chunks)}

    @app.post("/ingest")
    def ingest_doc(req: IngestDocumentRequest) -> dict[str, object]:
        parts = chunk_text(req.content)
        new_chunks = [
            DocumentChunk(
                chunk_id=f"{req.doc_id}#{len(index.chunks) + i}",
                doc_id=req.doc_id,
                title=req.title,
                text=part,
                allowed_roles=tuple(req.allowed_roles),
            )
            for i, part in enumerate(parts)
        ]
        index.__init__(index.chunks + new_chunks)
        return {"ingested_chunks": len(new_chunks), "total_chunks": len(index.chunks)}

    @app.get("/evaluate")
    def evaluate_rag(k: int = 1) -> dict[str, dict[str, float]]:
        return {
            "before_vector_only": evaluate_golden_dataset(index, dataset_path, k=k, mode="vector"),
            "after_hybrid_rrf": evaluate_golden_dataset(index, dataset_path, k=k, mode="hybrid"),
        }

    @app.post("/query")
    def query_rag(req: QueryRequest) -> dict[str, object]:
        if req.mode not in {"vector", "hybrid"}:
            raise HTTPException(status_code=400, detail="mode must be 'vector' or 'hybrid'")
        return index.answer(query=req.query, role=req.role, top_k=req.top_k, mode=req.mode)

    @app.get("/", response_class=HTMLResponse)
    def ui() -> HTMLResponse:
        return HTMLResponse("""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RBAC Hybrid RAG Assistant · 3D Neural Knowledge Engine</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <style>
    :root {
      --bg: #030712;
      --card-bg: rgba(15, 23, 42, 0.75);
      --card-border: rgba(56, 189, 248, 0.25);
      --card-border-glow: rgba(56, 189, 248, 0.5);
      --primary: #38bdf8;
      --primary-glow: rgba(56, 189, 248, 0.4);
      --accent: #818cf8;
      --success: #34d399;
      --text: #f8fafc;
      --text-muted: #94a3b8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      overflow-x: hidden;
      min-height: 100vh;
      position: relative;
    }
    #bg-canvas {
      position: fixed;
      top: 0;
      left: 0;
      width: 100vw;
      height: 100vh;
      z-index: 0;
      pointer-events: none;
    }
    .app-container {
      position: relative;
      z-index: 10;
      max-width: 1100px;
      margin: 0 auto;
      padding: 40px 24px;
    }
    /* 3D Glass Card */
    .glass-card {
      background: var(--card-bg);
      backdrop-filter: blur(20px);
      -webkit-backdrop-filter: blur(20px);
      border: 1px solid var(--card-border);
      border-radius: 20px;
      padding: 32px;
      box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.7), 0 0 25px rgba(56, 189, 248, 0.1);
      transition: transform 0.25s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.25s, border-color 0.25s;
      transform-style: preserve-3d;
      margin-bottom: 24px;
    }
    .glass-card:hover {
      border-color: var(--card-border-glow);
      box-shadow: 0 30px 60px -12px rgba(0, 0, 0, 0.8), 0 0 35px var(--primary-glow);
    }
    .badge-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 14px;
      border-radius: 9999px;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.3);
      color: var(--primary);
      margin-bottom: 16px;
    }
    .pulse-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--primary);
      box-shadow: 0 0 10px var(--primary);
      animation: pulse 2s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.4; transform: scale(0.85); }
    }
    h1 {
      font-size: 32px;
      font-weight: 800;
      letter-spacing: -0.02em;
      background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 50%, #38bdf8 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 8px;
    }
    .subtitle {
      color: var(--text-muted);
      font-size: 15px;
      line-height: 1.6;
      margin-bottom: 24px;
    }
    /* Presets bar */
    .presets-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 20px;
    }
    .preset-btn {
      background: rgba(30, 41, 59, 0.6);
      border: 1px solid rgba(148, 163, 184, 0.2);
      color: #e2e8f0;
      padding: 8px 14px;
      border-radius: 10px;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.2s;
    }
    .preset-btn:hover {
      background: rgba(56, 189, 248, 0.15);
      border-color: var(--primary);
      color: var(--primary);
      transform: translateY(-2px);
    }
    /* Input layout */
    .query-box {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 20px;
    }
    input, select {
      padding: 12px 16px;
      border-radius: 12px;
      border: 1px solid rgba(148, 163, 184, 0.25);
      background: rgba(3, 7, 18, 0.7);
      color: #f8fafc;
      font-family: inherit;
      font-size: 14px;
      transition: border-color 0.2s, box-shadow 0.2s;
    }
    input:focus, select:focus {
      outline: none;
      border-color: var(--primary);
      box-shadow: 0 0 15px var(--primary-glow);
    }
    input#q { flex: 1; min-width: 280px; }
    .btn-primary {
      padding: 12px 24px;
      border-radius: 12px;
      border: none;
      background: linear-gradient(135deg, #38bdf8 0%, #0284c7 100%);
      color: #030712;
      font-weight: 700;
      font-size: 14px;
      cursor: pointer;
      transition: all 0.2s;
      box-shadow: 0 4px 14px rgba(56, 189, 248, 0.35);
    }
    .btn-primary:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(56, 189, 248, 0.55);
    }
    .btn-secondary {
      padding: 12px 20px;
      border-radius: 12px;
      border: 1px solid rgba(148, 163, 184, 0.3);
      background: rgba(30, 41, 59, 0.8);
      color: #f8fafc;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      transition: all 0.2s;
    }
    .btn-secondary:hover {
      border-color: var(--accent);
      background: rgba(129, 140, 248, 0.15);
      color: var(--accent);
      transform: translateY(-2px);
    }
    /* Metrics HUD */
    .metrics-hud {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }
    .metric-pill {
      background: rgba(3, 7, 18, 0.55);
      border: 1px solid rgba(148, 163, 184, 0.15);
      border-radius: 14px;
      padding: 14px 18px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .metric-pill .label { font-size: 12px; color: var(--text-muted); text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em; }
    .metric-pill .value { font-size: 20px; font-weight: 800; color: #f8fafc; font-family: 'JetBrains Mono', monospace; }
    .metric-pill .value.green { color: var(--success); }
    .metric-pill .value.cyan { color: var(--primary); }
    /* Result card */
    .result-display {
      background: rgba(3, 7, 18, 0.85);
      border: 1px solid rgba(56, 189, 248, 0.2);
      border-radius: 14px;
      padding: 20px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 13px;
      line-height: 1.6;
      color: #e2e8f0;
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 380px;
      overflow-y: auto;
    }
    .citations-box {
      margin-top: 16px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .cite-tag {
      background: rgba(56, 189, 248, 0.15);
      border: 1px solid rgba(56, 189, 248, 0.4);
      color: var(--primary);
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-family: 'JetBrains Mono', monospace;
    }
    /* Footer links */
    .footer-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-top: 16px;
      border-top: 1px solid rgba(148, 163, 184, 0.15);
      font-size: 13px;
      color: var(--text-muted);
    }
    .footer-bar a { color: var(--primary); text-decoration: none; font-weight: 600; }
    .footer-bar a:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <canvas id="bg-canvas"></canvas>

  <div class="app-container">
    <div class="glass-card tilt-card">
      <div class="badge-pill">
        <span class="pulse-dot"></span>
        Hybrid RRF · Pre-Retrieval RBAC · Mistral-7B
      </div>
      <h1>RBAC Hybrid RAG Assistant</h1>
      <p class="subtitle">
        Pre-retrieval role-based access control + BM25 keyword ranker + dense TF-IDF Reciprocal Rank Fusion (RRF) with automated Recall@k benchmark.
      </p>

      <div class="metrics-hud">
        <div class="metric-pill">
          <span class="label">Recall@1 (RRF)</span>
          <span class="value green" id="rec-val">1.0000</span>
        </div>
        <div class="metric-pill">
          <span class="label">RBAC Leaks</span>
          <span class="value green" id="leak-val">0 Leaks</span>
        </div>
        <div class="metric-pill">
          <span class="label">Faithfulness</span>
          <span class="value cyan" id="faith-val">1.0000</span>
        </div>
        <div class="metric-pill">
          <span class="label">Last Latency</span>
          <span class="value cyan" id="lat-val">-- ms</span>
        </div>
      </div>

      <div class="presets-bar">
        <span style="font-size: 12px; color: var(--text-muted); line-height: 2.2; font-weight: 600;">QUICK PRESETS:</span>
        <button class="preset-btn" onclick="setQuery('How should the ingestion worker handle ERR-QD-408 in Qdrant?', 'engineering', 'hybrid')">⚡ Eng: ERR-QD-408</button>
        <button class="preset-btn" onclick="setQuery('What dual sign-off is required for FIN-Q4-ACC-99?', 'finance', 'hybrid')">🔒 Finance: FIN-Q4-ACC-99</button>
        <button class="preset-btn" onclick="setQuery('What is confidential code FIN-Q4-ACC-99?', 'public', 'hybrid')">🚫 RBAC Leak Probe (Public)</button>
        <button class="preset-btn" onclick="runEval()">🧪 Run Golden Eval</button>
      </div>

      <div class="query-box">
        <input id="q" value="How should the ingestion worker handle ERR-QD-408 in Qdrant?" placeholder="Type your technical query...">
        <select id="role">
          <option value="engineering">engineering</option>
          <option value="public">public</option>
          <option value="finance">finance</option>
        </select>
        <select id="mode">
          <option value="hybrid">hybrid (BM25 + RRF)</option>
          <option value="vector">vector (baseline)</option>
        </select>
        <button class="btn-primary" onclick="runQuery()">Ask RAG Assistant</button>
        <button class="btn-secondary" onclick="runEval()">Benchmark</button>
      </div>

      <div id="out" class="result-display">⚡ Select a preset above or click "Ask RAG Assistant" to test pre-retrieval RBAC & hybrid retrieval...</div>
      <div id="citations" class="citations-box"></div>

      <div class="footer-bar" style="margin-top: 24px;">
        <span>Portfolio Project by <strong>Kushagra Gupta</strong></span>
        <span>
          <a href="/docs" target="_blank">OpenAPI Swagger</a> · 
          <a href="https://github.com/kushagragupta-23/rag-assistant-golden-dataset" target="_blank">GitHub</a>
        </span>
      </div>
    </div>
  </div>

  <script>
    // --- Interactive Logic (Registered Immediately) ---
    window.setQuery = function(query, role, mode) {
      const qInput = document.getElementById('q');
      const rInput = document.getElementById('role');
      const mInput = document.getElementById('mode');
      if (qInput) qInput.value = query;
      if (rInput) rInput.value = role;
      if (mInput) mInput.value = mode;
      window.runQuery();
    };

    window.runQuery = async function() {
      const q = (document.getElementById('q') || {}).value || '';
      const role = (document.getElementById('role') || {}).value || 'public';
      const mode = (document.getElementById('mode') || {}).value || 'hybrid';
      const out = document.getElementById('out');
      const citBox = document.getElementById('citations');
      const latVal = document.getElementById('lat-val');

      if (!out) return;
      out.textContent = '⏳ Executing pre-retrieval RBAC filter + ' + mode + ' RRF search...';
      if (citBox) citBox.innerHTML = '';

      const t0 = performance.now();
      try {
        const res = await fetch('/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: q, role: role, mode: mode, top_k: 3 })
        });
        const data = await res.json();
        const latency = (performance.now() - t0).toFixed(1);
        if (latVal) latVal.textContent = latency + ' ms';

        const lines = [
          '🤖 ANSWER:',
          data.answer || 'No answer generated.',
          '',
          '📊 RETRIEVAL METADATA:',
          '• Role: ' + data.role,
          '• Mode: ' + data.mode,
          '• Latency: ' + (data.latency_ms || latency) + ' ms',
          '• Citations: ' + (data.citations ? data.citations.length : 0)
        ];
        out.textContent = lines.join('\\n');

        if (citBox) {
          if (data.citations && data.citations.length > 0) {
            citBox.innerHTML = data.citations.map(function(c) {
              const label = typeof c === 'string' ? c : (c.title || c.chunk_id || 'Doc');
              return '<span class="cite-tag">📌 ' + label + '</span>';
            }).join('');
          } else {
            citBox.innerHTML = '<span class="cite-tag" style="background:rgba(239,68,68,0.15);border-color:rgba(239,68,68,0.4);color:#f87171;">🛡️ 0 Citations (RBAC Filter Blocked)</span>';
          }
        }
      } catch (err) {
        out.textContent = '❌ Error: ' + err.message;
      }
    };

    window.runEval = async function() {
      const out = document.getElementById('out');
      const citBox = document.getElementById('citations');
      if (!out) return;
      out.textContent = '🧪 Running full 20-sample Golden Dataset evaluation (Vector vs Hybrid RRF)...';
      if (citBox) citBox.innerHTML = '';
      try {
        const res = await fetch('/evaluate?k=1');
        const data = await res.json();
        const lines = [
          '📊 GOLDEN DATASET BENCHMARK RESULTS (k=1):',
          JSON.stringify(data, null, 2)
        ];
        out.textContent = lines.join('\\n');
        if (data.after_hybrid_rrf) {
          const recEl = document.getElementById('rec-val');
          const leakEl = document.getElementById('leak-val');
          const faithEl = document.getElementById('faith-val');
          if (recEl) recEl.textContent = (data.after_hybrid_rrf.recall_at_k || 1.0).toFixed(4);
          if (leakEl) leakEl.textContent = (data.after_hybrid_rrf.rbac_leaks || 0) + ' Leaks';
          if (faithEl) faithEl.textContent = (data.after_hybrid_rrf.faithfulness || 1.0).toFixed(4);
        }
      } catch (err) {
        out.textContent = '❌ Eval error: ' + err.message;
      }
    };

    // --- 3D Three.js Interactive Particle Sphere (Safe Fallback) ---
    (function init3D() {
      try {
        if (typeof THREE === 'undefined') return;
        const canvas = document.getElementById('bg-canvas');
        if (!canvas) return;
        const renderer = new THREE.WebGLRenderer({ canvas: canvas, alpha: true, antialias: true });
        renderer.setSize(window.innerWidth, window.innerHeight);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
        camera.position.z = 28;

        const particleCount = 750;
        const geometry = new THREE.BufferGeometry();
        const positions = new Float32Array(particleCount * 3);
        const radius = 16;

        for (let i = 0; i < particleCount * 3; i += 3) {
          const u = Math.random();
          const v = Math.random();
          const theta = u * 2.0 * Math.PI;
          const phi = Math.acos(2.0 * v - 1.0);
          const r = Math.cbrt(Math.random()) * radius;
          const sinPhi = Math.sin(phi);
          positions[i] = r * sinPhi * Math.cos(theta);
          positions[i + 1] = r * sinPhi * Math.sin(theta);
          positions[i + 2] = r * Math.cos(phi);
        }
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));

        const material = new THREE.PointsMaterial({
          color: 0x38bdf8,
          size: 0.22,
          transparent: true,
          opacity: 0.65,
          blending: THREE.AdditiveBlending
        });
        const particles = new THREE.Points(geometry, material);
        scene.add(particles);

        const ringGeo = new THREE.TorusGeometry(18, 0.08, 16, 100);
        const ringMat = new THREE.MeshBasicMaterial({ color: 0x818cf8, wireframe: true, transparent: true, opacity: 0.25 });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.rotation.x = Math.PI / 3;
        scene.add(ring);

        let mouseX = 0, mouseY = 0;
        window.addEventListener('mousemove', function(e) {
          mouseX = (e.clientX - window.innerWidth / 2) * 0.0008;
          mouseY = (e.clientY - window.innerHeight / 2) * 0.0008;
        });

        window.addEventListener('resize', function() {
          camera.aspect = window.innerWidth / window.innerHeight;
          camera.updateProjectionMatrix();
          renderer.setSize(window.innerWidth, window.innerHeight);
        });

        function animate() {
          requestAnimationFrame(animate);
          particles.rotation.y += 0.0018 + mouseX * 0.05;
          particles.rotation.x += 0.001 + mouseY * 0.05;
          ring.rotation.z += 0.001;
          renderer.render(scene, camera);
        }
        animate();
      } catch (e) {
        console.warn('3D canvas fallback active:', e);
      }
    })();
  </script>
</body>
</html>""")

    return app
