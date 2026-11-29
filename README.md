---
title: RAG Assistant With Golden Dataset & RBAC
emoji: 🔎
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
license: mit
pinned: false
---

# RAG Assistant With Golden Dataset & RBAC

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)
![Tests](https://img.shields.io/badge/Pytest-Passing-brightgreen.svg)
![Hugging Face Spaces](https://img.shields.io/badge/HF%20Spaces-Docker%207860-yellow.svg)

![Overview Banner](assets/overview-banner.png)

> **TL;DR:** An open-source, production-structured **Hybrid RAG Assistant** combining **pre-retrieval Role-Based Access Control (RBAC)**, **BM25 + Dense TF-IDF Reciprocal Rank Fusion (RRF)**, dynamic messy-PDF chunk ingestion (`POST /ingest`), and an automated **Golden Dataset Evaluation Suite** (`Recall@1: 0.75 → 1.00`, `Faithfulness: 0.75 → 1.00`, `0` RBAC leaks).

---

## Live Demo & Embedded Video

![Live Demo Walkthrough](assets/demo.gif)

<video src="assets/demo.mp4" controls muted playsinline width="100%"></video>

> [Watch / Download Full HD Demo Video (MP4)](assets/demo.mp4)

### Screenshots Gallery
| Interactive Web UI | Live Hybrid Query + Citations |
|---|---|
| ![Web UI](assets/ss-home.png) | ![Live Query](assets/ss-demo-run.png) |
| **Golden Dataset Eval (`Recall@1: 0.75 → 1.00`)** | **OpenAPI Endpoints (`/docs`)** |
| ![Golden Eval](assets/ss-benchmark.png) | ![OpenAPI](assets/ss-swagger-api.png) |

---

## Architecture & Engineering Trade-offs

```mermaid
flowchart LR
    Ingest["POST /ingest (Messy Text)"] --> Clean["Hyphenation & Whitespace Cleaner"]
    Clean --> Chunk["Sliding-Window Chunker (240w / 40w overlap)"]
    Chunk --> Store["Role-Tagged Chunk Store"]
    Q["POST /query (Query + Role)"] --> RBAC["Pre-Retrieval RBAC Gate"]
    Store --> RBAC
    RBAC -->|Authorized Chunks Only| V["TF-IDF Cosine"]
    RBAC -->|Authorized Chunks Only| B["BM25 Lexical"]
    V --> RRF["RRF Fusion + Exact-Code Boost"]
    B --> RRF
    RRF --> Ans["Grounded Answer + [doc_id#chunk] Citations"]
```

| Design Choice | Alternative Rejected | Why This Wins in Production |
|---|---|---|
| **Pre-retrieval RBAC filter** | Post-retrieval LLM prompt instruction | Prompt instructions can be bypassed via injection. Filtering `allowed_roles` *before* scoring makes cross-role data leakage mathematically impossible. |
| **Hybrid BM25 + Vector RRF** | Vector-only cosine search | Pure semantic embeddings miss exact error codes (`ERR-QD-408`), close codes (`FIN-Q4-ACC-99`), and runbook tokens (`ROTATE-CHK-2026`). |
| **Zero-overlap relevance gate** | Pure RRF rank scoring on all docs | Prevents RRF from assigning non-zero scores to unrelated public documents when an unauthorized query has zero lexical/vector overlap. |

---

## Verified Golden Dataset Benchmarks (`src/evaluate_recall.py`)

| Metric (`k=1` on `src/golden_dataset.json`) | Before (Vector Baseline) | After (Hybrid BM25 + RRF) | Delta |
|---|---|---|---|
| **Recall@1** | `0.7500` | **`1.0000`** | **`+0.2500`** |
| **Context Precision@1** | `0.7500` | **`1.0000`** | **`+0.2500`** |
| **MRR@1** | `0.7500` | **`1.0000`** | **`+0.2500`** |
| **Citation Faithfulness** | `0.7500` | **`1.0000`** | **`+0.2500`** |
| **Cross-Role RBAC Leaks** | `0` | **`0`** | Guaranteed |

---

## API Reference & Quick Examples

| Method & Path | Description |
|---|---|
| `GET /` | Interactive RAG, RBAC, and Golden Eval Web UI |
| `POST /query` | Query with `role` (`public` \| `engineering` \| `finance`), `mode` (`hybrid` \| `vector`), `top_k` |
| `POST /ingest` | Clean, chunk, and index new role-tagged documents at runtime |
| `GET /evaluate?k=1` | Run side-by-side `vector` vs `hybrid` evaluation on the golden dataset |
| `GET /stats` | Return total indexed chunk count |
| `GET /health` & `/docs` | Liveness probe and OpenAPI Swagger documentation |

```bash
# Query engineering runbook with citations
curl -s -X POST http://127.0.0.1:7860/query \
  -H "Content-Type: application/json" \
  -d '{"query":"How should the ingestion worker handle ERR-QD-408 in Qdrant?","role":"engineering","mode":"hybrid"}'

# Ingest a new engineering-only security doc
curl -s -X POST http://127.0.0.1:7860/ingest \
  -H "Content-Type: application/json" \
  -d '{"doc_id":"sec-policy","title":"Key Rotation","content":"Rotate KMS keys every 90 days via KMS-ROT-90.","allowed_roles":["engineering"]}'
```

---

## Failure Modes Caught & Fixed
- **RRF false positives on unauthorized queries:** Initially, RRF assigned `1/(10+rank)` to every permitted chunk even when `vec_score == 0` and `bm25_score == 0`, causing public callers asking about `FIN-Q4-ACC-99` to receive unrelated public chunks. Fixed by gating RRF on `vec_score > 0` or `bm25_score > 0` or exact-code match.
- **Broken PDF hyphenation:** Words split across lines (`error-\n  code`) failed exact token matching; normalized in `clean_messy_text()`.

---

## 2-Minute Interview Walkthrough
1. **Context:** *"Most RAG demos have no evaluation and leak restricted chunks across user roles."*
2. **Design:** *"I enforced pre-retrieval RBAC, added a messy-PDF cleaner and sliding-window chunker (`POST /ingest`), and built a golden evaluation dataset before tuning retrieval."*
3. **Impact:** *"Upgrading from vector-only to Hybrid BM25 + RRF improved `Recall@1` and `Faithfulness` from `0.75` to `1.00` with `0` RBAC leaks, verified automatically in pytest."*

---

## Setup & Deployment

```bash
# Local Python
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/python src/evaluate_recall.py
.venv/bin/uvicorn src.rag_engine:create_rag_app --factory --host 0.0.0.0 --port 7860

# Docker / Hugging Face Docker Space (port 7860, non-root uid 1000)
docker build -t rag-assistant-golden-dataset .
docker run -p 7860:7860 rag-assistant-golden-dataset
```

- **Environment:** Copy `.env.example` to `.env` (no secrets required for local deterministic mode; configure `LLM_BASE_URL` / `QDRANT_URL` for external services).
- **Author & License:** Built by **Kushagra Gupta** · MIT License ([LICENSE](LICENSE)).
