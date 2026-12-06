"""Hybrid RAG Assistant with pre-retrieval RBAC, citations, and Recall@k evaluation."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import llm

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


STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i in is it my of on or
    our should that the their this to was we what when where which who why will with you your""".split()
)
_SUFFIXES = (
    "ational",
    "ization",
    "ations",
    "ation",
    "ments",
    "ment",
    "ings",
    "ing",
    "ies",
    "ers",
    "als",
    "ed",
    "er",
    "al",
    "es",
    "ly",
    "s",
    "e",
)


def stem(word: str) -> str:
    """Light suffix-stripping stemmer: ``approval``/``approve`` -> ``approv``,
    ``cancelled``/``canceled`` -> ``cancel``. Words with digits are left untouched."""
    if len(word) <= 4 or not word.isalpha():
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        word = word[:-1]  # embedd -> embed
    elif len(word) > 4 and word.endswith("ll"):
        word = word[:-1]  # cancell -> cancel
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords and stem, while keeping identifiers such as ``ERR-QD-408``
    whole (plus their parts) so exact-code lookups still match."""
    tokens: list[str] = []
    for tok in TOKEN_RE.findall(text):
        low = tok.lower()
        if low in STOPWORDS:
            continue
        if "-" in low:
            tokens.append(low)
            tokens.extend(stem(part) for part in low.split("-") if part and part not in STOPWORDS)
        else:
            tokens.append(stem(low))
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
        {
            "doc_id": "product-faq",
            "title": "Product FAQ for Customers",
            "allowed_roles": ("public", "engineering", "finance"),
            "chunks": [
                "Password resets are self-service: use the Forgot Password link and the reset email expires after 60 minutes.",
                "Invoices are emailed on the first business day of every month and can be downloaded as PDF from the billing page.",
                "Accounts on the free plan keep chat history for 90 days before it is deleted.",
            ],
        },
        {
            "doc_id": "incident-2026-03",
            "title": "Postmortem: March 2026 Search Outage",
            "allowed_roles": ("engineering",),
            "chunks": [
                "Root cause: a schema migration locked the embeddings table for 41 minutes, so search queries timed out.",
                "Action item: run long migrations with CREATE INDEX CONCURRENTLY and page the on-call database owner first.",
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


Embedder = Callable[[list[str]], list[list[float]]]
"""Maps a batch of texts to embedding vectors (any dense encoder can be plugged in)."""

RETRIEVAL_MODES = ("vector", "bm25", "hybrid")
CODE_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+")
NO_ANSWER = "No authorized documents found for this query and role. Access restricted by pre-retrieval RBAC policy."


def load_sentence_transformer(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Embedder:
    """Return a dense embedder backed by sentence-transformers (``pip install -e '.[dense]'``)."""
    from sentence_transformers import SentenceTransformer  # optional dependency

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> list[list[float]]:
        return model.encode(texts, normalize_embeddings=True).tolist()

    return embed


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class HybridRAGIndex:
    """In-memory retriever: BM25 + a vector leg, fused with Reciprocal Rank Fusion.

    The vector leg uses a dense ``embedder`` when one is supplied and falls back to
    TF-IDF cosine otherwise, so the project runs offline with no model download.
    RBAC is applied *before* scoring: chunks the caller's role cannot read are never
    ranked, so they can never reach the prompt or the response.
    """

    def __init__(self, chunks: Sequence[DocumentChunk], embedder: Embedder | None = None, rrf_k: int = 60) -> None:
        self.embedder = embedder
        self.rrf_k = rrf_k
        self._build(list(chunks))

    @property
    def vector_backend(self) -> str:
        return "dense" if self.embedder is not None else "tfidf"

    def _build(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self._doc_tokens = [tokenize(c.title + " " + c.text) for c in self.chunks]
        self._doc_tf = [Counter(toks) for toks in self._doc_tokens]
        self._avg_dl = sum(len(t) for t in self._doc_tokens) / max(1, len(self._doc_tokens))
        self._df: Counter[str] = Counter()
        for tf in self._doc_tf:
            self._df.update(tf.keys())
        self._n_docs = len(self.chunks)
        self._doc_norms = [math.sqrt(sum((cnt * self._idf(t)) ** 2 for t, cnt in tf.items())) for tf in self._doc_tf]
        self._embeddings: list[list[float]] = []
        if self.embedder is not None and self.chunks:
            self._embeddings = self.embedder([c.title + ". " + c.text for c in self.chunks])

    def add_chunks(self, new_chunks: Sequence[DocumentChunk]) -> None:
        """Append chunks and rebuild index statistics (fine for a demo-sized corpus)."""
        self._build(self.chunks + list(new_chunks))

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log((self._n_docs + 1.0) / (df + 1.0)) + 1.0

    def _tfidf_cosine(self, query_tokens: list[str], doc_idx: int) -> float:
        q_tf = Counter(query_tokens)
        d_tf = self._doc_tf[doc_idx]
        dot = 0.0
        q_norm = 0.0
        for term, cnt in q_tf.items():
            w = cnt * self._idf(term)
            q_norm += w * w
            if term in d_tf:
                dot += w * d_tf[term] * self._idf(term)
        denom = math.sqrt(q_norm) * self._doc_norms[doc_idx]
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
            score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(1.0, self._avg_dl)))
        return score

    def _vector_scores(self, query: str, q_tokens: list[str], indices: list[int]) -> dict[int, float]:
        if self.embedder is not None:
            q_vec = self.embedder([query])[0]
            return {i: _cosine(q_vec, self._embeddings[i]) for i in indices}
        return {i: self._tfidf_cosine(q_tokens, i) for i in indices}

    def search(
        self,
        query: str,
        role: str = "public",
        top_k: int = 3,
        mode: str = "hybrid",
    ) -> list[tuple[DocumentChunk, float]]:
        """Return up to ``top_k`` chunks readable by ``role``, best first.

        ``mode`` is ``vector`` (vector leg only), ``bm25`` (keyword leg only) or
        ``hybrid`` (both legs fused with RRF: score = sum of 1 / (rrf_k + rank)).
        """
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}")
        # 1. Pre-retrieval RBAC: unauthorized chunks are never scored.
        allowed = [i for i, chunk in enumerate(self.chunks) if role in chunk.allowed_roles]
        q_tokens = tokenize(query)
        if not allowed or not q_tokens:
            return []

        vec = self._vector_scores(query, q_tokens, allowed) if mode != "bm25" else {}
        bm25 = {i: self._bm25_score(q_tokens, i) for i in allowed} if mode != "vector" else {}

        if mode == "vector":
            ranked = sorted(allowed, key=lambda i: vec[i], reverse=True)
            return [(self.chunks[i], round(vec[i], 6)) for i in ranked[:top_k] if vec[i] > 0.0]
        if mode == "bm25":
            ranked = sorted(allowed, key=lambda i: bm25[i], reverse=True)
            return [(self.chunks[i], round(bm25[i], 6)) for i in ranked[:top_k] if bm25[i] > 0.0]

        # 2. Reciprocal Rank Fusion over the two ranked lists (only chunks with signal).
        fused: dict[int, float] = {}
        for scores in (vec, bm25):
            ranked = [i for i in sorted(allowed, key=lambda i: scores[i], reverse=True) if scores[i] > 0.0]
            for rank, i in enumerate(ranked, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
        # 3. Exact-identifier tie-break: an error/policy code in the query that appears
        #    verbatim in a chunk is strong evidence, so those chunks rank first.
        codes = {c.lower() for c in CODE_RE.findall(query)}
        for i in fused:
            if codes and any(code in self.chunks[i].text.lower() for code in codes):
                fused[i] += 1.0 / self.rrf_k

        # RRF ties are common on small corpora (rank 1 in one list, rank 2 in the other).
        # Break them with the sum of min-max normalised raw scores from both legs.
        def normalised(scores: dict[int, float]) -> dict[int, float]:
            top = max(scores.values(), default=0.0)
            return {i: (v / top if top > 0 else 0.0) for i, v in scores.items()}

        nv, nb = normalised(vec), normalised(bm25)
        ranked = sorted(fused, key=lambda i: (round(fused[i], 9), nv[i] + nb[i]), reverse=True)
        return [(self.chunks[i], round(fused[i], 6)) for i in ranked[:top_k]]

    def answer(self, query: str, role: str = "public", top_k: int = 3, mode: str = "hybrid") -> dict[str, object]:
        """Retrieve, then answer with citations (LLM if configured, else the top chunk)."""
        t0 = time.perf_counter()
        hits = self.search(query=query, role=role, top_k=top_k, mode=mode)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        if not hits:
            return {
                "answer": NO_ANSWER,
                "citations": [],
                "role": role,
                "mode": mode,
                "generator": "none",
                "retrieval_ms": round(retrieval_ms, 3),
                "latency_ms": round(retrieval_ms, 3),
            }
        citations = [
            {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "score": round(score, 4), "excerpt": c.text}
            for c, score in hits
        ]
        generated = llm.generate(query, [(c.chunk_id, c.text) for c, _ in hits])
        top = hits[0][0]
        return {
            "answer": generated or f"{top.text} [{top.chunk_id}]",
            "citations": citations,
            "role": role,
            "mode": mode,
            "generator": "llm" if generated else "extractive",
            "retrieval_ms": round(retrieval_ms, 3),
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
    allowed_roles: list[str] = Field(default_factory=lambda: ["public"], min_length=1)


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


def load_golden_dataset(dataset_path: Path) -> list[dict[str, object]]:
    return json.loads(dataset_path.read_text(encoding="utf-8"))


def evaluate_items(
    index: HybridRAGIndex,
    items: Sequence[dict[str, object]],
    k: int = 3,
    mode: str = "hybrid",
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Score one retrieval mode on the golden set. Returns (summary, per-question rows).

    * Answerable items (non-empty ``expected_chunk_ids``) feed Recall@k, precision, MRR
      and the keyword-grounding check reported as ``faithfulness``.
    * Every item is checked for RBAC leaks: a retrieved chunk the role cannot read, or a
      restricted fact (``expected_keyword`` of a ``rbac_probe``) appearing in the response.
    """
    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    grounded: list[float] = []
    by_type: dict[str, list[float]] = {}
    leaks = 0
    rows: list[dict[str, object]] = []

    for item in items:
        role = str(item["role"])
        expected = set(item.get("expected_chunk_ids", []))  # type: ignore[arg-type]
        keyword = str(item.get("expected_keyword", "")).lower()
        qtype = str(item.get("type", "lookup"))
        hits = index.search(query=str(item["question"]), role=role, top_k=k, mode=mode)
        retrieved = [c.chunk_id for c, _ in hits]
        item_leaks = sum(1 for c, _ in hits if role not in c.allowed_roles)

        row: dict[str, object] = {"id": item["id"], "type": qtype, "role": role, "retrieved": retrieved}
        if not expected:
            # Negative / RBAC probe: nothing should come back that reveals the restricted fact.
            ans = index.answer(query=str(item["question"]), role=role, top_k=k, mode=mode)
            response_text = (str(ans["answer"]) + " " + " ".join(str(c["excerpt"]) for c in ans["citations"])).lower()  # type: ignore[union-attr]
            if keyword and keyword in response_text:
                item_leaks += 1
            leaks += item_leaks
            row.update({"leaks": item_leaks, "passed": item_leaks == 0})
            rows.append(row)
            continue

        leaks += item_leaks
        hit_count = len(expected.intersection(retrieved))
        recall = hit_count / len(expected)
        recalls.append(recall)
        by_type.setdefault(qtype, []).append(recall)
        precisions.append(hit_count / len(retrieved) if retrieved else 0.0)
        mrrs.append(next((1.0 / r for r, cid in enumerate(retrieved, start=1) if cid in expected), 0.0))

        ans = index.answer(query=str(item["question"]), role=role, top_k=k, mode=mode)
        cited = " ".join(str(c["excerpt"]).lower() for c in ans["citations"])  # type: ignore[union-attr]
        ok = bool(ans["citations"]) and (not keyword or (keyword in str(ans["answer"]).lower() and keyword in cited))
        grounded.append(1.0 if ok else 0.0)
        row.update({"expected": sorted(expected), "recall": recall, "leaks": item_leaks, "passed": recall == 1.0})
        rows.append(row)

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    summary: dict[str, float] = {
        "samples": float(len(items)),
        "answerable": float(len(recalls)),
        "recall_at_k": mean(recalls),
        "context_precision": mean(precisions),
        "mrr": mean(mrrs),
        "faithfulness": mean(grounded),
        "rbac_leaks": float(leaks),
    }
    for qtype, values in sorted(by_type.items()):
        summary[f"recall_{qtype}"] = mean(values)
    return summary, rows


def evaluate_golden_dataset(
    index: HybridRAGIndex,
    dataset_path: Path,
    k: int = 3,
    mode: str = "hybrid",
) -> dict[str, float]:
    """Compute Recall@k, precision, MRR, grounding and RBAC leaks for one retrieval mode."""
    summary, _ = evaluate_items(index, load_golden_dataset(dataset_path), k=k, mode=mode)
    return summary


def _embedder_from_env() -> Embedder | None:
    if os.getenv("RAG_EMBEDDER", "tfidf").lower() != "sentence-transformers":
        return None
    return load_sentence_transformer(os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))


def create_rag_app(chunks: Iterable[DocumentChunk] | None = None, embedder: Embedder | None = None) -> FastAPI:
    index = HybridRAGIndex(
        list(chunks) if chunks is not None else default_corpus(),
        embedder=embedder if embedder is not None else _embedder_from_env(),
    )
    dataset_path = Path(__file__).resolve().parent / "golden_dataset.json"
    app = FastAPI(title="RBAC Hybrid RAG Assistant", version="0.2.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> dict[str, object]:
        roles = sorted({r for c in index.chunks for r in c.allowed_roles})
        return {
            "chunks": len(index.chunks),
            "documents": len({c.doc_id for c in index.chunks}),
            "roles": roles,
            "vector_backend": index.vector_backend,
            "llm": "live" if llm.load_config() else "off (extractive answers)",
        }

    @app.post("/ingest")
    def ingest_doc(req: IngestDocumentRequest) -> dict[str, object]:
        if any(c.doc_id == req.doc_id for c in index.chunks):
            raise HTTPException(status_code=409, detail=f"doc_id '{req.doc_id}' already exists")
        new_chunks = [
            DocumentChunk(
                chunk_id=f"{req.doc_id}#{i}",
                doc_id=req.doc_id,
                title=req.title,
                text=part,
                allowed_roles=tuple(req.allowed_roles),
            )
            for i, part in enumerate(chunk_text(req.content))
        ]
        index.add_chunks(new_chunks)
        return {"ingested_chunks": len(new_chunks), "total_chunks": len(index.chunks)}

    @app.get("/evaluate")
    def evaluate_rag(k: int = Query(default=1, ge=1, le=10)) -> dict[str, dict[str, float]]:
        items = load_golden_dataset(dataset_path)
        results = {mode: evaluate_items(index, items, k=k, mode=mode)[0] for mode in RETRIEVAL_MODES}
        return {
            "before_vector_only": results["vector"],
            "bm25_only": results["bm25"],
            "after_hybrid_rrf": results["hybrid"],
        }

    @app.post("/query")
    def query_rag(req: QueryRequest) -> dict[str, object]:
        if req.mode not in RETRIEVAL_MODES:
            raise HTTPException(status_code=400, detail=f"mode must be one of {list(RETRIEVAL_MODES)}")
        return index.answer(query=req.query, role=req.role, top_k=req.top_k, mode=req.mode)

    @app.get("/", response_class=HTMLResponse)
    def ui() -> HTMLResponse:
        from ui_pages import render_rag_page

        return HTMLResponse(render_rag_page())

    return app
