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

![Overview Banner](assets/overview-banner.png)

Production-structured open-source **Hybrid RAG Assistant** (**FastAPI + BM25 + TF-IDF Cosine RRF + Pre-Retrieval RBAC**) with a curated golden evaluation dataset (`Recall@k`, `Context Precision`, `MRR`, `Faithfulness`, `RBAC Leaks`) and an interactive Hugging Face Spaces Web UI.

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

## Architecture & Design Trade-offs

```mermaid
flowchart LR
    Q["User Query + Role"] --> RBAC["Pre-Retrieval RBAC Filter"]
    RBAC -->|Permitted Chunks Only| V["Dense / TF-IDF Cosine"]
    RBAC -->|Permitted Chunks Only| B["BM25 Lexical Score"]
    V --> RRF["Reciprocal Rank Fusion + Exact Code Boost"]
    B --> RRF
    RRF --> Ans["Grounded Answer + [doc_id#chunk] Citations"]
```

- **Why Pre-Retrieval RBAC instead of Prompt-Only Filtering?** Prompt instructions can be jailbroken. Filtering candidate chunks by `allowed_roles` *before* vector/BM25 scoring guarantees zero cross-role leakage (`finance` / `engineering` secrets never reach `public` callers).
- **Why Hybrid BM25 + Vector RRF?** Pure semantic embeddings underperform on exact error codes (`ERR-QD-408`), close codes (`FIN-Q4-ACC-99`), and runbook identifiers (`ROTATE-CHK-2026`). RRF fusion + exact-code boosting recovers top-1 precision without sacrificing natural-language queries.

## Measured Evaluation (`src/evaluate_recall.py`)

| Metric | Before (Vector Baseline) | After (Hybrid BM25 + RRF) |
|---|---|---|
| `Recall@1` | `0.75` | **`1.00`** (`+0.25`) |
| `Context Precision@1` | `0.75` | **`1.00`** (`+0.25`) |
| `MRR@1` | `0.75` | **`1.00`** (`+0.25`) |
| `Faithfulness` | `0.75` | **`1.00`** |
| `RBAC Leaks` | `0` | **`0`** |

## 2-Minute Interview Walkthrough
1. **Problem:** Messy PDF exports break hyphenated codes and naive RAG leaks role-restricted documents.
2. **Solution:** Cleaned text (`clean_messy_text`), enforced role filtering before retrieval, and benchmarked `vector` vs `hybrid` on `src/golden_dataset.json`.
3. **Proof:** Measurable `Recall@1` and `Faithfulness` jump (`0.75 → 1.00`) with `0` RBAC leaks verified in CI (`tests/test_rag.py`).

## Run Locally, Docker, or Hugging Face Spaces
```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/python src/evaluate_recall.py
.venv/bin/uvicorn src.rag_engine:create_rag_app --factory --host 0.0.0.0 --port 7860
```
