---
title: RAG Assistant With Golden Dataset & RBAC
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: mit
pinned: false
---

<div align="center">

# 🔎 RBAC Hybrid RAG Assistant

### Retrieval-Augmented Generation with pre-retrieval access control, BM25 + vector fusion, and a golden-dataset regression gate in CI

[![CI](https://github.com/kushagragupta-23/rag-assistant-golden-dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/kushagragupta-23/rag-assistant-golden-dataset/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3b82f6.svg?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![HF Spaces](https://img.shields.io/badge/🤗%20Live%20Demo-HF%20Spaces-FFD21E.svg)](https://huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset)

![Web UI](assets/ui-console.png)

</div>

## What this is

An internal-knowledge assistant where **different users may only see different documents**. A support agent (`public`), an engineer (`engineering`) and a finance analyst (`finance`) ask questions against the same corpus; each gets answers *only* from the chunks their role can read, with a citation for every answer.

The project is built around measurement: a versioned **golden dataset of 26 questions** (exact-code lookups, normal lookups, paraphrases and RBAC attack probes) runs on every commit, and CI fails if retrieval quality drops or anything leaks across roles.

```
query + role ─► RBAC filter ─► BM25 ranking ─┐
                    (before     vector ranking ┴─► RRF fusion ─► top-k chunks ─► answer + [citations]
                     scoring)   (TF-IDF or dense)                                (LLM or extractive)
```

## Results

Measured with `make eval` on the 26-question golden set ([full report](results/eval_report.md)). 20 questions have a known correct chunk; 6 are RBAC probes where the correct behaviour is to reveal nothing.

| Retriever | Recall@1 | MRR | Recall@3 | Exact codes R@1 | Paraphrase R@3 | RBAC leaks |
|---|---|---|---|---|---|---|
| Vector only (TF-IDF) | 0.85 | 0.85 | 0.90 | 1.00 | 0.71 | 0 |
| BM25 only | 0.90 | 0.90 | 0.90 | 1.00 | 0.71 | 0 |
| **Hybrid RRF** | **0.90** | **0.90** | **0.90** | **1.00** | **0.71** | **0** |

### What the error analysis showed

1. **Tokenisation mattered more than the ranking formula.** The first version used raw lowercase tokens, and Recall@1 was **0.70** for every retriever. Reading the misses showed `approve` vs `approval`, `cancelled` vs `canceled` and `create` vs `created` never matched. A light stemmer plus a stopword list lifted Recall@1 to **0.90**, with no question-specific rules.
2. **Hybrid fixes the vector leg's hard negative.** For *"Which PostgreSQL index type should be created for pgvector embeddings?"* TF-IDF prefers a migration-notes chunk that shares more words; BM25 ranks the right HNSW chunk first, and fusion keeps it on top.
3. **The two remaining misses need semantics, not keywords.** *"My login stopped working…"* (answer mentions *Forgot Password*) and *"How fast will someone pick up a critical outage…"* (answer says *Priority-1 incidents… 15 minutes*) share no words with their answers. Both legs here are lexical, which is why hybrid ties BM25 on this corpus. The vector leg is pluggable: `make install-dense && make eval-dense` swaps TF-IDF for a sentence-transformers encoder, which is exactly the case it exists for.

## How it works

| Stage | What happens | Where |
|---|---|---|
| **Access control** | Chunks the caller's role can't read are removed *before* scoring, so they can never be ranked, cited or sent to an LLM. | `HybridRAGIndex.search` |
| **Keyword leg** | Okapi BM25 (k1=1.5, b=0.75). Codes such as `ERR-QD-408` are kept whole *and* split, so exact and partial matches both work. | `_bm25_score`, `tokenize` |
| **Vector leg** | TF-IDF cosine by default (offline, no downloads), or any dense embedder passed as `embedder=` / `RAG_EMBEDDER=sentence-transformers`. | `_vector_scores` |
| **Fusion** | Reciprocal Rank Fusion, `score = Σ 1/(60 + rank)`; ties broken by normalised raw scores; a verbatim identifier match in a chunk adds one rank-1 bonus. | `search` |
| **Answer** | With `LLM_MODE=live`, an OpenAI-compatible chat endpoint (Hugging Face router, Ollama or vLLM) answers from the retrieved chunks and cites `[chunk_id]`. Otherwise, or if the call fails, the top chunk is returned with its citation. | `llm.py`, `answer` |
| **Evaluation** | Recall@k, MRR, precision@k, per-question-type recall, keyword-grounding check, and RBAC leak count (unauthorised chunk retrieved *or* restricted fact in the response). | `evaluate_items` |

**About the `faithfulness` number:** it is a cheap proxy (does the answer contain the expected fact, and is that fact in a cited chunk?), not an LLM-judged faithfulness score. With extractive answers it tracks Recall@1.

## Quick start

```bash
git clone https://github.com/kushagragupta-23/rag-assistant-golden-dataset
cd rag-assistant-golden-dataset
pip install -e ".[dev]"

make test    # 16 tests, including the golden-dataset regression gate
make eval    # writes results/eval_report.md
make run     # http://localhost:8000  (UI)  and  /docs  (Swagger)
```

Docker: `docker compose up --build` serves the app on http://localhost:7860.

**Turn on LLM answers** (optional): copy `.env.example` to `.env`, set `LLM_MODE=live`, then either set `HF_TOKEN` (uses `mistralai/Mistral-7B-Instruct-v0.3` through Hugging Face Inference Providers) or point `LLM_BASE_URL` at a local Ollama/vLLM server. `docker compose --profile llm up` starts Ollama alongside the app.

**Turn on dense retrieval** (optional): `make install-dense && make eval-dense` downloads `all-MiniLM-L6-v2` and writes `results/eval_report_dense.md`.

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | `{query, role, mode: hybrid\|bm25\|vector, top_k}` → answer, citations, latency |
| `GET` | `/evaluate?k=1` | Golden-set metrics for vector-only, BM25-only and hybrid |
| `POST` | `/ingest` | Chunk and index a new document with its `allowed_roles` (409 on duplicate `doc_id`) |
| `GET` | `/stats` | Chunk/document counts, roles, vector backend, LLM status |
| `GET` | `/health` | Liveness check |

```bash
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"query": "How to handle ERR-QD-408 in Qdrant?", "role": "engineering", "mode": "hybrid", "top_k": 3}'
```

## Project structure

```
src/
  rag_engine.py        retriever (RBAC, BM25, vector leg, RRF), evaluation, FastAPI app
  llm.py               OpenAI-compatible generation client (HF router / Ollama / vLLM)
  evaluate_recall.py   evaluation CLI and Markdown report
  golden_dataset.json  26 labelled questions (exact_code, lookup, paraphrase, rbac_probe)
  hf_llm.py            backwards-compatible Hugging Face helpers
  ui_pages.py, portfolio_ui.py, portfolio_theme.py   built-in web UI
tests/test_rag.py      unit, API and regression-gate tests
results/               generated evaluation reports
```

## Design decisions and trade-offs

| Decision | Alternative | Why |
|---|---|---|
| Filter by role **before** retrieval | Filter after retrieval, or ask the LLM to ignore restricted text | Post-filtering can still leak through scores, logs or the prompt. Pre-filtering makes a leak structurally impossible, and the golden set probes it on every commit. |
| **Rank fusion (RRF)** | Weighted sum of raw scores | BM25 and cosine scores live on different scales; RRF only needs ranks, so it needs no score calibration. |
| **TF-IDF as the default vector leg** | Always load an embedding model | Tests and CI run in seconds with no downloads or GPU. Dense retrieval is one flag away when semantics matter. |
| **Extractive fallback answer** | Fail when no LLM is configured | The service is always usable and evaluation is deterministic; the LLM is an upgrade, not a dependency. |
| **Golden set with question types** | One overall accuracy number | Per-type recall shows *where* retrieval fails (paraphrases), which is what tells you what to build next. |

## Limitations and next steps

- The corpus is a small synthetic set (19 chunks). Next: index a real public corpus such as [rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) and report the same metrics at scale.
- Replace the keyword-grounding proxy with an LLM-as-judge or RAGAS faithfulness score once LLM answers are on.
- Add a cross-encoder re-ranker after fusion and measure its lift on the paraphrase questions.
- The index is in memory and rebuilt on ingest; a production version would use a vector database with role metadata filters (Qdrant, pgvector).

## 2-minute demo walkthrough

1. Run `make run` (or open the [live demo](https://huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset)).
2. Role `public`, ask *"What is FIN-Q4-ACC-99?"* → no restricted chunk is returned.
3. Switch to `finance`, ask again → the answer cites `fin-close#0`.
4. Click **Run golden evaluation** → vector-only vs BM25-only vs hybrid on the same 26 questions, with 0 RBAC leaks.

| Query with citations | Golden evaluation |
|---|---|
| ![Query](assets/ss-demo-run.png) | ![Eval](assets/ss-benchmark.png) |

## Tech stack

`Python` · `FastAPI` · `Pydantic` · `BM25` · `TF-IDF` · `Reciprocal Rank Fusion` · `sentence-transformers (optional)` · `OpenAI-compatible LLM API` · `pytest` · `ruff` · `GitHub Actions` · `Docker`

## License

MIT © [Kushagra Gupta](https://github.com/kushagragupta-23)

## Open-source portfolio data

Part of Kushagra Gupta's six-repo AI engineering portfolio. Real-world open-source reference data lives at [kushagragupta1998/ai-portfolio-open-data](https://huggingface.co/datasets/kushagragupta1998/ai-portfolio-open-data), sourced from permissive upstream datasets including invoice extraction (CC-BY-4.0), customer-support tickets (MIT), and rag-mini-wikipedia (CC-BY-3.0).

### Sibling projects
- [Rag Assistant Golden Dataset](https://github.com/kushagragupta-23/rag-assistant-golden-dataset)
- [Guardrailed Support Agent](https://github.com/kushagragupta-23/guardrailed-support-agent)
- [Ai Automation Triage Workflow](https://github.com/kushagragupta-23/ai-automation-triage-workflow)
- [Document Extraction Pipeline](https://github.com/kushagragupta-23/document-extraction-pipeline)
- [Llm Eval Monitoring Dashboard](https://github.com/kushagragupta-23/llm-eval-monitoring-dashboard)
- [Mcp Safari Device Agent](https://github.com/kushagragupta-23/mcp-safari-device-agent)
