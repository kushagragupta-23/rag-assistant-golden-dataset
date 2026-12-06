"""Qdrant-backed hybrid retriever (dense + sparse BM25) with RBAC as a payload filter.

This is the production-shaped version of :class:`HybridRAGIndex`: the same ``search``
interface, but storage, filtering and fusion happen inside Qdrant.

* Dense vectors: any embedder (MiniLM by default), cosine distance.
* Sparse vectors: term frequencies over hashed term ids, with Qdrant's IDF modifier,
  so Qdrant computes BM25-style keyword scores server-side.
* RBAC: ``allowed_roles`` payload with a keyword index; the filter is applied inside
  both prefetches, before ranking, exactly like the in-memory index.
* Fusion: Qdrant's Query API with Reciprocal Rank Fusion.

Runs in-process with ``QdrantClient(":memory:")`` or against a server via ``url=``.
Install with ``pip install -e ".[qdrant]"``.
"""

from __future__ import annotations

import zlib
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from .corpus import DocumentChunk
from .embeddings import Embedder
from .index import RETRIEVAL_MODES, Hit, embedding_text
from .text import tokenize

COLLECTION = "chunks"


def _term_id(term: str) -> int:
    return zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF


def sparse_vector(
    text: str, avg_len: float | None = None, k1: float = 1.5, b: float = 0.75
) -> tuple[list[int], list[float]]:
    """Sparse vector over stable hashed term ids.

    Documents carry the BM25 term-frequency part, ``tf*(k1+1) / (tf + k1*(1-b+b*len/avg_len))``,
    and Qdrant's IDF modifier multiplies in the IDF at query time, so the dot product with a
    query of 1s is the BM25 score. Queries (``avg_len=None``) use plain term presence.
    """
    tf = Counter(_term_id(t) for t in tokenize(text))
    if avg_len is None:
        return list(tf.keys()), [1.0] * len(tf)
    length = sum(tf.values())
    norm = k1 * (1.0 - b + b * length / max(avg_len, 1.0))
    return list(tf.keys()), [v * (k1 + 1.0) / (v + norm) for v in tf.values()]


class QdrantHybridIndex:
    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        embedder: Embedder,
        url: str | None = None,
        path: str | None = None,
        collection: str = COLLECTION,
        embeddings: np.ndarray | None = None,
    ) -> None:
        from qdrant_client import QdrantClient, models

        self._m = models
        self.embedder = embedder
        self.collection = collection
        self.client = QdrantClient(url=url) if url else QdrantClient(path=path) if path else QdrantClient(":memory:")
        self.chunks: list[DocumentChunk] = []
        dim = int(np.asarray(embedder(["dimension probe"])).shape[1])
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)
        self.client.create_collection(
            collection,
            vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if url:  # payload indexes only matter on a Qdrant server
            self.client.create_payload_index(collection, "allowed_roles", models.PayloadSchemaType.KEYWORD)
        chunks = list(chunks)
        self.avg_len = sum(len(tokenize(c.title + " " + c.text)) for c in chunks) / max(1, len(chunks))
        self.add_chunks(chunks, embeddings=embeddings)

    @property
    def vector_backend(self) -> str:
        return "qdrant-dense"

    def add_chunks(
        self, new_chunks: Sequence[DocumentChunk], batch_size: int = 256, embeddings: np.ndarray | None = None
    ) -> None:
        m = self._m
        new = list(new_chunks)
        for start in range(0, len(new), batch_size):
            batch = new[start : start + batch_size]
            if embeddings is not None:
                vectors = np.asarray(embeddings[start : start + batch_size], dtype=np.float32)
            else:
                vectors = np.asarray(self.embedder([embedding_text(c) for c in batch]), dtype=np.float32)
            points = []
            for offset, (chunk, vec) in enumerate(zip(batch, vectors, strict=True)):
                idx, vals = sparse_vector(chunk.title + " " + chunk.text, avg_len=self.avg_len)
                points.append(
                    m.PointStruct(
                        id=len(self.chunks) + start + offset,
                        vector={"dense": vec.tolist(), "sparse": m.SparseVector(indices=idx, values=vals)},
                        payload={"allowed_roles": list(chunk.allowed_roles)},
                    )
                )
            self.client.upsert(self.collection, points)
        self.chunks.extend(new)

    def search(self, query: str, role: str = "public", top_k: int = 3, mode: str = "hybrid") -> list[Hit]:
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}")
        m = self._m
        idx, vals = sparse_vector(query)
        if not idx:
            return []
        rbac = m.Filter(must=[m.FieldCondition(key="allowed_roles", match=m.MatchValue(value=role))])
        dense_q = np.asarray(self.embedder([query]), dtype=np.float32)[0].tolist()
        sparse_q = m.SparseVector(indices=idx, values=vals)
        depth = max(50, top_k * 10)
        kwargs: dict[str, Any]
        if mode == "vector":
            kwargs = {"query": dense_q, "using": "dense", "query_filter": rbac}
        elif mode == "bm25":
            kwargs = {"query": sparse_q, "using": "sparse", "query_filter": rbac}
        else:
            kwargs = {
                "prefetch": [
                    m.Prefetch(query=dense_q, using="dense", filter=rbac, limit=depth),
                    m.Prefetch(query=sparse_q, using="sparse", filter=rbac, limit=depth),
                ],
                "query": m.FusionQuery(fusion=m.Fusion.RRF),
            }
        result = self.client.query_points(self.collection, limit=top_k, with_payload=False, **kwargs)
        return [(self.chunks[int(p.id)], round(float(p.score), 6)) for p in result.points if p.score > 0]
