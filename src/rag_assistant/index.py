"""In-memory hybrid retriever: inverted-index BM25 + a vector leg, fused with RRF.

Access control is applied before scoring: a chunk the caller's role cannot read is
never scored, so it can never be ranked, cited or sent to an LLM.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import llm
from .corpus import DocumentChunk
from .embeddings import Embedder
from .text import CODE_RE, tokenize

RETRIEVAL_MODES = ("vector", "bm25", "hybrid")
NO_ANSWER = "I couldn't find this in the documents you have access to."
Hit = tuple[DocumentChunk, float]


def embedding_text(chunk: DocumentChunk) -> str:
    return chunk.title + ". " + chunk.text


def answer_from_hits(query: str, hits: list[Hit], role: str, mode: str, retrieval_ms: float) -> dict[str, Any]:
    """Turn retrieved chunks into a cited answer (LLM if configured, else the top chunk).

    The no-result message is the same whether nothing matched or the match is restricted,
    so the response never reveals that a restricted document exists.
    """
    t0 = time.perf_counter()
    base: dict[str, Any] = {"role": role, "mode": mode, "retrieval_ms": round(retrieval_ms, 3)}
    if not hits:
        return {**base, "answer": NO_ANSWER, "citations": [], "generator": "none", "latency_ms": round(retrieval_ms, 3)}
    citations = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "score": round(score, 4), "excerpt": c.text}
        for c, score in hits
    ]
    generated = llm.generate(query, [(c.chunk_id, c.text) for c, _ in hits])
    abstained = bool(generated) and str(generated).lower().startswith("i don't know")
    if generated and not abstained and not llm.citations_valid(generated, {c.chunk_id for c, _ in hits}):
        generated = None  # the model cited something it was not given: fall back to extractive
    top = hits[0][0]
    return {
        **base,
        "answer": generated or f"{top.text} [{top.chunk_id}]",
        "citations": citations,
        "generator": "llm" if generated else "extractive",
        "latency_ms": round(retrieval_ms + (time.perf_counter() - t0) * 1000.0, 3),
    }


class HybridRAGIndex:
    """BM25 (k1=1.5, b=0.75) and a vector leg over an inverted index, fused with RRF.

    The vector leg is dense (cosine over embeddings) when an ``embedder`` is given, and
    TF-IDF cosine otherwise, so tests and CI need no model download.
    """

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        k1: float = 1.5,
        b: float = 0.75,
        embeddings: np.ndarray | None = None,
        fusion_depth: int = 100,
    ) -> None:
        """``embeddings``: optional precomputed chunk vectors (same order as ``chunks``).
        ``fusion_depth``: candidates each leg passes to RRF (standard top-N-then-fuse)."""
        self.embedder = embedder
        self.fusion_depth = fusion_depth
        self._precomputed = embeddings
        self.rrf_k = rrf_k
        self.k1, self.b = k1, b
        self._build(list(chunks))

    # ------------------------------------------------------------------ indexing
    @property
    def vector_backend(self) -> str:
        return "dense" if self.embedder is not None else "tfidf"

    def _build(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self._n = len(chunks)
        self._doc_len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._by_role: dict[str, set[int]] = defaultdict(set)
        for i, chunk in enumerate(chunks):
            tf = Counter(tokenize(chunk.title + " " + chunk.text))
            self._doc_len.append(sum(tf.values()))
            for term, count in tf.items():
                self._postings[term].append((i, count))
            for role in chunk.allowed_roles:
                self._by_role[role].add(i)
        self._avg_dl = sum(self._doc_len) / max(1, self._n)
        self._bm25_idf = {
            t: math.log(1.0 + (self._n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()
        }
        self._tfidf_idf = {t: math.log((self._n + 1.0) / (len(p) + 1.0)) + 1.0 for t, p in self._postings.items()}
        norms = [0.0] * self._n
        for term, plist in self._postings.items():
            idf = self._tfidf_idf[term]
            for i, count in plist:
                norms[i] += (count * idf) ** 2
        self._doc_norm = [math.sqrt(x) for x in norms]
        # Vectorised postings: per term, doc ids plus precomputed BM25 and TF-IDF weights.
        dl = np.asarray(self._doc_len, dtype=np.float64)
        length_norm = self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self._avg_dl))
        doc_norm = np.asarray(self._doc_norm, dtype=np.float64)
        self._vec_postings: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for term, plist in self._postings.items():
            ids = np.fromiter((i for i, _ in plist), dtype=np.int64, count=len(plist))
            counts = np.fromiter((c for _, c in plist), dtype=np.float64, count=len(plist))
            bm25_w = self._bm25_idf[term] * counts * (self.k1 + 1.0) / (counts + length_norm[ids])
            tfidf_w = counts * self._tfidf_idf[term] / np.where(doc_norm[ids] > 0, doc_norm[ids], 1.0)
            self._vec_postings[term] = (ids, bm25_w, tfidf_w)
        self._query_cache: dict[str, np.ndarray] = {}
        self._role_mask: dict[str, np.ndarray] = {}
        for role, members in self._by_role.items():
            mask = np.zeros(self._n, dtype=bool)
            mask[list(members)] = True
            self._role_mask[role] = mask
        self._embeddings: np.ndarray | None = None
        if self._precomputed is not None and len(self._precomputed) == len(chunks):
            self._embeddings = np.asarray(self._precomputed, dtype=np.float32)
        elif self.embedder is not None and chunks:
            self._embeddings = np.asarray(self.embedder([embedding_text(c) for c in chunks]), dtype=np.float32)

    def add_chunks(self, new_chunks: Sequence[DocumentChunk]) -> None:
        """Append chunks and rebuild statistics (fine at demo scale; see README for production)."""
        self._build(self.chunks + list(new_chunks))

    def allowed(self, role: str) -> set[int]:
        return self._by_role.get(role, set())

    # ------------------------------------------------------------------- scoring
    def _mask(self, allowed: set[int] | np.ndarray) -> np.ndarray:
        if isinstance(allowed, np.ndarray):
            return allowed
        mask = np.zeros(self._n, dtype=bool)
        mask[np.fromiter(allowed, dtype=np.int64, count=len(allowed))] = True
        return mask

    @staticmethod
    def _top_dict(scores: np.ndarray, candidates: np.ndarray, limit: int | None) -> dict[int, float]:
        """Scores of ``candidates`` as a dict, keeping only the best ``limit`` (ties: lower index first)."""
        if limit is not None and len(candidates) > limit:
            vals = scores[candidates]
            keep = np.argpartition(-vals, limit - 1)[:limit]
            threshold = vals[keep].min()
            candidates = candidates[vals >= threshold]  # keep every tie at the cut-off
        return {int(i): float(scores[i]) for i in candidates}

    def _accumulate(
        self, terms: dict[str, float], allowed: set[int] | np.ndarray, which: int, limit: int | None = None
    ) -> dict[int, float]:
        scores = np.zeros(self._n, dtype=np.float64)
        for term, q_weight in terms.items():
            posting = self._vec_postings.get(term)
            if posting is not None:
                np.add.at(scores, posting[0], q_weight * posting[which])
        return self._top_dict(scores, np.flatnonzero((scores > 0.0) & self._mask(allowed)), limit)

    def bm25_scores(
        self, q_tokens: list[str], allowed: set[int] | np.ndarray, limit: int | None = None
    ) -> dict[int, float]:
        """Okapi BM25 for allowed chunks sharing a term with the query (best ``limit`` if given)."""
        if not len(allowed):
            return {}
        return self._accumulate(dict.fromkeys(q_tokens, 1.0), allowed, which=1, limit=limit)

    def tfidf_scores(
        self, q_tokens: list[str], allowed: set[int] | np.ndarray, limit: int | None = None
    ) -> dict[int, float]:
        """Cosine similarity between TF-IDF vectors of the query and each allowed chunk."""
        q_tf = Counter(t for t in q_tokens if t in self._tfidf_idf)
        q_norm = math.sqrt(sum((c * self._tfidf_idf[t]) ** 2 for t, c in q_tf.items()))
        if q_norm == 0.0 or not len(allowed):
            return {}
        weights = {t: c * self._tfidf_idf[t] / q_norm for t, c in q_tf.items()}
        return self._accumulate(weights, allowed, which=2, limit=limit)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query, with a small cache: the agent and hybrid search reuse the same query."""
        cached = self._query_cache.get(query)
        if cached is None:
            assert self.embedder is not None
            if len(self._query_cache) >= 50_000:
                self._query_cache.clear()
            cached = self._query_cache[query] = np.asarray(self.embedder([query]), dtype=np.float32)[0]
        return cached

    def dense_scores(self, query: str, allowed: set[int] | np.ndarray, limit: int | None = None) -> dict[int, float]:
        if self.embedder is None or self._embeddings is None or not len(allowed):
            return {}
        sims = (self._embeddings @ self.embed_query(query)).astype(np.float64)
        return self._top_dict(sims, np.flatnonzero((sims > 0.0) & self._mask(allowed)), limit)

    def vector_scores(
        self, query: str, q_tokens: list[str], allowed: set[int] | np.ndarray, limit: int | None = None
    ) -> dict[int, float]:
        if self.embedder is not None:
            return self.dense_scores(query, allowed, limit)
        return self.tfidf_scores(q_tokens, allowed, limit)

    # ------------------------------------------------------------------- search
    def search(self, query: str, role: str = "public", top_k: int = 3, mode: str = "hybrid") -> list[Hit]:
        """Return up to ``top_k`` chunks readable by ``role``, best first.

        ``mode``: ``vector`` (vector leg), ``bm25`` (keyword leg) or ``hybrid``
        (Reciprocal Rank Fusion of both: score = sum over legs of 1 / (rrf_k + rank)).
        """
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}")
        allowed = self._role_mask.get(role)  # 1. pre-retrieval RBAC (boolean mask over chunks)
        q_tokens = tokenize(query)
        if allowed is None or not q_tokens:
            return []
        if mode == "bm25":
            return self._top(self.bm25_scores(q_tokens, allowed, top_k), top_k)
        if mode == "vector":
            return self._top(self.vector_scores(query, q_tokens, allowed, top_k), top_k)

        depth = max(self.fusion_depth, top_k)  # each leg contributes its best `depth` candidates
        vec = self.vector_scores(query, q_tokens, allowed, depth)
        bm25 = self.bm25_scores(q_tokens, allowed, depth)
        fused: dict[int, float] = defaultdict(float)
        for scores in (vec, bm25):  # 2. Reciprocal Rank Fusion
            for rank, i in enumerate(self._ranked(scores), start=1):
                fused[i] += 1.0 / (self.rrf_k + rank)
        codes = {c.lower() for c in CODE_RE.findall(query)}
        if codes:  # 3. a verbatim identifier match counts as one extra rank-1 vote
            for i in fused:
                if any(code in self.chunks[i].text.lower() for code in codes):
                    fused[i] += 1.0 / (self.rrf_k + 1)

        def normalised(scores: dict[int, float]) -> dict[int, float]:
            top = max(scores.values(), default=0.0)
            return {i: v / top for i, v in scores.items()} if top > 0 else {}

        nv, nb = normalised(vec), normalised(bm25)  # 4. break RRF ties with raw-score evidence
        ranked = sorted(fused, key=lambda i: (round(fused[i], 9), nv.get(i, 0.0) + nb.get(i, 0.0), -i), reverse=True)
        return [(self.chunks[i], round(fused[i], 6)) for i in ranked[:top_k]]

    def answer(self, query: str, role: str = "public", top_k: int = 3, mode: str = "hybrid") -> dict[str, Any]:
        """Single-pass RAG: retrieve, then answer with citations."""
        t0 = time.perf_counter()
        hits = self.search(query=query, role=role, top_k=top_k, mode=mode)
        return answer_from_hits(query, hits, role, mode, (time.perf_counter() - t0) * 1000.0)

    @staticmethod
    def _ranked(scores: dict[int, float]) -> list[int]:
        return [i for i in sorted(scores, key=lambda i: (scores[i], -i), reverse=True) if scores[i] > 0.0]

    def _top(self, scores: dict[int, float], top_k: int) -> list[Hit]:
        return [(self.chunks[i], round(scores[i], 6)) for i in self._ranked(scores)[:top_k]]
