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

### Production-grade Retrieval-Augmented Generation with Role-Based Access Control, BM25+Vector Fusion & Automated Golden Dataset Evaluation

[![CI](https://github.com/kushagragupta-23/rag-assistant-golden-dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/kushagragupta-23/rag-assistant-golden-dataset/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg?style=for-the-badge)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3b82f6.svg?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Tests Passing](https://img.shields.io/badge/Tests-2%2F2%20Passing-brightgreen.svg?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![HF Spaces](https://img.shields.io/badge/🤗%20Live%20Demo-HF%20Spaces-FFD21E.svg?style=for-the-badge)](https://huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset)
[![Mistral-7B](https://img.shields.io/badge/LLM-Mistral--7B%20Instruct-blueviolet.svg?style=for-the-badge)](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)

<br/>

### 🟢 [**▶ Try the Live Demo on Hugging Face Spaces**](https://huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset)
> No setup needed — runs entirely in your browser. Ask questions, switch roles, and run the full golden dataset eval instantly.

![Updated UI console](assets/ui-console.png)

</div>

---

## 🚀 What This Does

A **fully open-source RAG system** that combines keyword search with semantic search — while enforcing **per-user role-based access control** at retrieval time, not just at the API layer. Powered by **Mistral-7B** for grounded, citation-backed answers.

```
User Query + Role  →  RBAC Filter  →  BM25 + TF-IDF RRF Fusion  →  Mistral-7B Answer  →  Citations
```

| Metric | Vector-Only Baseline | ✅ Hybrid RRF (This Project) |
|--------|---------------------|--------------------------|
| Recall@1 | 0.75 | **1.00** |
| Context Precision | 0.75 | **1.00** |
| MRR | 0.75 | **1.00** |
| Faithfulness | 0.75 | **1.00** |
| RBAC Leaks | 2 | **0** |

---

## 🤗 Hugging Face Spaces — Live Demo

> **[https://huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset](https://huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset)**

The live demo lets you:
- 💬 **Ask any question** against the multi-role document corpus
- 🔐 **Switch between roles** (`engineering`, `finance`, `public`) and see RBAC filtering live
- ⚡ **Toggle retrieval mode** between `vector` (baseline) and `hybrid BM25+RRF`
- 📊 **Run the full Golden Dataset Eval** — see Recall@1, MRR, Faithfulness scores side-by-side
- 🤖 **Get Mistral-7B answers** grounded in retrieved context with source citations

The Space runs a Docker container serving the FastAPI app on port 7860. No API key required to explore — add your own `HF_TOKEN` secret in Space settings to enable live LLM generation.

![Live Demo](assets/demo.gif)

---

## ✨ Key Features

| Feature | Detail |
|---------|--------|
| 🔐 **Pre-retrieval RBAC** | Role checked before any chunk is returned — zero leaks |
| ⚡ **BM25 + Vector RRF Fusion** | Keyword + semantic search fused via Reciprocal Rank Fusion |
| 🧪 **Golden Dataset Eval** | Automated Recall@k, MRR, Faithfulness, Precision scoring |
| 🤖 **Mistral-7B via HF API** | LLM-generated answers grounded in retrieved context |
| 📥 **Dynamic Ingestion** | `POST /ingest` → chunk, index, serve in real time |
| 🌐 **Interactive Web UI** | Built-in HTML UI — no frontend setup needed |
| 🐳 **Docker Ready** | Single `docker compose up` to run everything |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   FastAPI Server                     │
│                                                     │
│  POST /query  ──►  RBAC Filter  ──►  HybridRAGIndex │
│                                         │           │
│                              BM25 Scorer + TF-IDF   │
│                                         │           │
│                              RRF Fusion (k=60)      │
│                                         │           │
│                              Mistral-7B (HF API)    │
│                                         │           │
│  GET /evaluate ──► Golden Dataset ──► Recall@k      │
└─────────────────────────────────────────────────────┘
```

---

## ⚡ Quick Start

```bash
git clone https://github.com/kushagragupta-23/rag-assistant-golden-dataset
cd rag-assistant-golden-dataset

# Set your HF token (never commit this)
echo "HF_TOKEN=hf_your_token_here" > .env

pip install -e ".[dev]"
uvicorn src.rag_engine:create_rag_app --factory --reload
# Open http://localhost:8000
```

```bash
# Or with Docker
docker compose up
```

---

## 🧪 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Query with role + mode selection |
| `GET` | `/evaluate` | Run full golden dataset evaluation |
| `POST` | `/ingest` | Ingest new document chunks |
| `GET` | `/stats` | Corpus statistics |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive Swagger UI |

```bash
# Example: query as an engineer
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How to handle ERR-QD-408 in Qdrant?", "role": "engineering", "mode": "hybrid", "top_k": 3}'
```

---

## 📁 Project Structure

```
rag-assistant-golden-dataset/
├── src/
│   ├── rag_engine.py        # Core RAG: RBAC, BM25, RRF, FastAPI app
│   ├── hf_llm.py            # Mistral-7B via HF Inference API
│   └── golden_dataset.json  # 20-query evaluation benchmark
├── tests/
│   └── test_rag.py
├── assets/                  # Screenshots, demo GIF/MP4
├── Dockerfile
└── docker-compose.yml
```

---

## 🎬 Screenshots

| Interactive Web UI | Hybrid Query + Citations |
|---|---|
| ![UI](assets/ui-console.png) | ![Query](assets/ss-demo-run.png) |
| **Golden Eval (Recall@1: 0.75→1.00)** | **OpenAPI Docs** |
| ![Eval](assets/ss-benchmark.png) | ![Swagger](assets/ss-swagger-api.png) |

---


---

## 🧠 Engineering Decisions & Trade-offs (Systems Deep Dive)

| Decision | Chosen Architecture | Alternative Considered | Why & Trade-off |
|---|---|---|---|
| **Access Control** | **Pre-retrieval RBAC metadata filtering** | Post-retrieval LLM prompt filtering | Post-retrieval filtering wastes LLM context tokens and risks prompt leakage. Pre-retrieval guarantees mathematical zero data leaks before embeddings or ranks are computed. |
| **Search Strategy** | **BM25 + TF-IDF Reciprocal Rank Fusion (RRF, k=60)** | Dense vector-only (embeddings) | Pure cosine embedding fails on exact policy codes (e.g. , ). BM25 guarantees keyword recall; RRF combines both without manual score normalization. |
| **Evaluation Gate** | **Automated Golden Dataset (Recall@k, MRR, Faithfulness)** | Ad-hoc manual prompt inspection | Automated 20-sample regression suite runs in CI on every commit, preventing silent retrieval degradation. |
| **Inference Mode** | **Mistral-7B via HF Inference API + local fallback** | Heavy local model load / closed-source OpenAI | Zero GPU memory requirement on host machine; graceful offline degradation to structured context echo. |

---

## 🎯 2-Minute Interview Walkthrough (Show & Tell)

If you are demonstrating this project in an engineering interview, follow this exact 4-step sequence:

1. **Open the Live Demo**: Navigate to [huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset](https://huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset).
2. **Demonstrate RBAC Security**: Select role `public`, query `"What is FIN-Q4-ACC-99?"` → observe **0 citations returned** (confidential finance policy is completely isolated).
3. **Switch to Authorized Role**: Switch role to `finance`, run the same query → observe instant retrieval with exact citation and chunk ID.
4. **Run Golden Dataset Evaluation**: Click **"Run Golden Eval"** → walk through the metrics comparison table showing **Recall@1 jump from 0.75 → 1.00** and **0 RBAC leaks**.

## 🛠️ Tech Stack

`FastAPI` · `Pydantic` · `BM25` · `TF-IDF` · `Reciprocal Rank Fusion` · `Mistral-7B-Instruct` · `HF Inference API` · `pytest` · `Docker`

---

## 🔗 Links

| Resource | URL |
|----------|-----|
| 🤗 Live Demo | [huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset](https://huggingface.co/spaces/kushagragupta1998/rag-assistant-golden-dataset) |
| 📦 GitHub | [github.com/kushagragupta-23/rag-assistant-golden-dataset](https://github.com/kushagragupta-23/rag-assistant-golden-dataset) |
| 🤖 Mistral-7B Model | [huggingface.co/mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) |

---

## 📄 License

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
