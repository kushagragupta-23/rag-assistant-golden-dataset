"""Document model and the built-in multi-role demo corpus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .text import clean_messy_text


@dataclass(frozen=True)
class DocumentChunk:
    """Single indexed chunk with role-based access control metadata."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    allowed_roles: tuple[str, ...]


def default_corpus() -> list[DocumentChunk]:
    """Return realistic messy multi-role documents for local evaluation and demos."""
    raw_docs: list[dict[str, Any]] = [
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
