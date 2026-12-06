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

### Agentic retrieval-augmented generation with pre-retrieval access control, BM25 + dense hybrid search, a Qdrant backend, and benchmarks on 10,570 real questions

[![CI](https://github.com/kushagragupta-23/rag-assistant-golden-dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/kushagragupta-23/rag-assistant-golden-dataset/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3b82f6.svg?logo=python&logoColor=white)](https://python.org)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-dc244c.svg)](https://qdrant.tech)

![Web UI](assets/ui-console.png)

</div>

**Preparing for an interview?** Read the [interview guide](#interview-guide-why-this-and-not-that) for the reasoning behind every design choice.

## What this is

An internal-knowledge assistant where **different users may only see different documents**. A support agent (`public`), an engineer (`engineering`) and a finance analyst (`finance`) ask questions against the same corpus; each gets answers *only* from chunks their role can read, with a citation for every answer, and the assistant **refuses** when the documents it may use don't contain the answer.

```
question + role
   │
   ▼
RBAC filter ──► BM25 (inverted index) ─┐
(before any     dense MiniLM vectors ──┴─► RRF fusion ─► top-k
 scoring)                                                  │
                                    ┌──────────────────────┘
                                    ▼
                           agent: grade evidence ── weak ──► rewrite query ─► search again
                                    │ relevant                                  │ still weak
                                    ▼                                           ▼
                        answer + [chunk_id] citations                      refuse (no leak)
                        (LLM, checked; or extractive)
```

Two storage backends share one interface: a fast in-memory index (numpy) and **Qdrant** (dense + sparse vectors, RBAC as a payload filter, server-side RRF).

## Results

### 1. Real benchmark: SQuAD v1.1 (10,570 questions, 20,963 Wikipedia paragraphs)

Every SQuAD question was written from one paragraph, so "find that paragraph" is a passage-retrieval test with known answers. The corpus is all dev paragraphs plus every train paragraph as a distractor, split across the 3 roles by article. Full report: [`results/squad_benchmark.md`](results/squad_benchmark.md).

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 latency | RBAC leaks |
|---|---|---|---|---|---|---|
| BM25 | **0.737** | 0.901 | 0.936 | **0.808** | 0.1 ms | 0 |
| TF-IDF cosine (old baseline) | 0.512 | 0.745 | 0.827 | 0.613 | 0.1 ms | 0 |
| Dense (MiniLM-L6) | 0.559 | 0.798 | 0.861 | 0.661 | 16 ms | 0 |
| Hybrid BM25 + TF-IDF (RRF) | 0.619 | 0.840 | 0.905 | 0.715 | 0.5 ms | 0 |
| **Hybrid BM25 + dense (RRF)** | 0.698 | **0.901** | **0.941** | 0.784 | 0.9 ms | 0 |
| Qdrant hybrid, dense + sparse (RRF) ¹ | 0.727 | 0.943 | 0.967 | 0.820 | in-process ¹ | 0 |

¹ Qdrant rows use the first 300 questions in Qdrant's in-process local mode (exhaustive scan in Python, about 0.7 s per query); a Qdrant server with HNSW is far faster. On the same 300 questions Qdrant's sparse BM25 alone scores R@5 0.917 and dense alone 0.827, so hybrid adds about 2.6 points at R@5. The dense row's latency includes embedding the query on CPU (about 15 ms); the hybrid row reuses that cached query embedding, so it shows search time only.

**What the numbers say (including where my approach loses):**
- **BM25 is the strongest single retriever on SQuAD, and it beats hybrid at Recall@1** (0.737 vs 0.698). SQuAD questions were written by people looking at the paragraph, so they reuse its words. This lexical bias of SQuAD is well known, and the DPR paper (Karpukhin et al., 2020) reported the same.
- **Hybrid matters at Recall@5 and @10**, which is what the LLM actually reads: it ties BM25 at R@5 and wins at R@10, and in Qdrant it beats both legs by about 2.6 points at R@5.
- **Dense alone is not enough.** MiniLM is 18 points behind BM25 at R@1. "Just use a vector DB" would have been the wrong call here.
- **Zero RBAC leaks in 7,781 restricted probes.** Questions were asked by a role that cannot read the answer's article, and the restricted paragraph never appeared in the top 10.
- **Agent on 1,000 questions:** right paragraph cited first 71.1% of the time, refused 4.0%. Asked as a role without access, it refused 49% of the time; the rest were answered from other paragraphs the role *can* read, never from the restricted one.

### 2. Golden dataset: 31 hand-labelled questions on internal policy documents

Exact error codes, plain lookups, paraphrases with no shared words, RBAC attack probes, and off-topic questions. Runs in CI on every commit. Reports: [TF-IDF](results/eval_report.md), [dense](results/eval_report_dense.md).

| Retriever (dense) | Recall@1 | Recall@3 | Exact codes R@1 | Paraphrase R@3 | RBAC leaks |
|---|---|---|---|---|---|
| BM25 only | 0.90 | 0.90 | 1.00 | 0.71 | 0 |
| Dense only (MiniLM) | 0.90 | 1.00 | 0.75 | 1.00 | 0 |
| Hybrid RRF | 0.85 | 0.95 | 1.00 | 0.86 | 0 |

| Agent | Answer accuracy | Wrongly refused | Correctly refused (off-topic + RBAC probes) | Leaks |
|---|---|---|---|---|
| Corrective RAG agent | 0.85 | 0.10 | **1.00** (11/11) | 0 |

Read together: dense alone misses an exact error code (`ERR-QD-408`) that BM25 never misses, and BM25 misses paraphrases that dense gets. Hybrid is the only retriever that is never worst. Without the agent, a single-pass pipeline answers *every* off-topic question from whatever ranks first; the agent refuses all of them.

## How it works

| Stage | What happens | Where |
|---|---|---|
| **Access control** | Chunks the role can't read are excluded *before* scoring (a boolean mask in memory, a payload filter in Qdrant), so they can never be ranked, cited or sent to an LLM. | `index.py`, `vectorstore.py` |
| **Keyword leg** | Okapi BM25 (k1=1.5, b=0.75) over a vectorised inverted index: about 0.1 ms per query over 21k paragraphs. Identifiers like `ERR-QD-408` stay whole. Light stemming + stopwords. | `index.py`, `text.py` |
| **Semantic leg** | `all-MiniLM-L6-v2` sentence embeddings run with ONNX Runtime (no PyTorch, no GPU), downloaded once with a pinned SHA-256. TF-IDF is the offline fallback. | `embeddings.py` |
| **Fusion** | Reciprocal Rank Fusion, `Σ 1/(60 + rank)`; ties broken by normalised raw scores; a verbatim identifier match adds one rank-1 vote. | `index.py` |
| **Vector database** | Qdrant collection with a dense vector, a sparse BM25 vector (IDF applied by Qdrant) and `allowed_roles` payload; hybrid query = two filtered prefetches fused by RRF. In-process (`:memory:`) or a server via `QDRANT_URL`. | `vectorstore.py` |
| **Agent** | Grades the top chunk (identifier match, query-term coverage, dense similarity, and an LLM yes/no check when an LLM is configured). If weak: rewrite the query (LLM or keywords), search again with the semantic leg. Still weak: refuse with a message that is identical whether nothing exists or it's restricted. Returns a step-by-step trace. | `agent.py` |
| **Generation** | Any OpenAI-compatible endpoint (Hugging Face router, Ollama, vLLM). The answer must cite retrieved `[chunk_id]`s; an answer citing anything else is rejected and replaced with the extractive answer. | `llm.py`, `index.py` |
| **Evaluation** | Golden set (Recall@k, MRR, per-type recall, leaks, agent accuracy/refusals) gated in CI; SQuAD benchmark; threshold calibration. | `evaluation.py`, `benchmarks/` |

## Quick start

```bash
git clone https://github.com/kushagragupta-23/rag-assistant-golden-dataset
cd rag-assistant-golden-dataset
pip install -e ".[dev,dense,qdrant]"

make test         # 26 tests: retrieval, BM25 vs brute force, agent, Qdrant, API, LLM mocks
make eval-dense   # golden set with real embeddings -> results/eval_report_dense.md
make bench        # SQuAD benchmark (first run embeds 21k paragraphs: ~10 min on a laptop CPU, then cached)
make demo         # Streamlit app
make run          # FastAPI website + API at http://localhost:8000 (/docs for Swagger)
```

Configuration (`.env.example`): `RAG_EMBEDDER=minilm` turns on dense retrieval, `RAG_BACKEND=qdrant` (+ optional `QDRANT_URL`) uses Qdrant, `LLM_MODE=live` with `HF_TOKEN` or `LLM_BASE_URL` turns on LLM answers. Docker: `docker compose up --build` (port 7860).

## Free live demo hosting

Both options are free with no credit card.

**1. Streamlit app (recommended for recruiters).** `streamlit_app.py` has four tabs: ask a question as any role, watch the agent's step-by-step trace, the golden evaluation, and the documents with their roles. Deploy on [Streamlit Community Cloud](https://share.streamlit.io): sign in with GitHub → **Create app** → this repo, branch `main`, file `streamlit_app.py` → **Deploy**. It reads `requirements.txt` and downloads the embedding model on first start. Free apps sleep after 12 hours without visitors.

![Streamlit demo](assets/ss-streamlit.png)

**2. The FastAPI website and API** on [Render](https://render.com): **New → Blueprint** → this repo (`render.yaml` included). Sleeps after 15 minutes idle; the first visit takes about a minute.

**Why not Cloudflare Workers?** The free plan allows 10 ms of CPU and 128 MB of memory per request, and Python runs in WebAssembly there. An embedding model alone doesn't fit.

Open the demo a few minutes before an interview so it's awake.

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | Single-pass RAG: `{query, role, mode: hybrid\|bm25\|vector, top_k}` → answer, citations, latency |
| `POST` | `/agent` | Agentic RAG: `{query, role, top_k}` → answer or refusal, `status`, step-by-step `trace` |
| `GET` | `/evaluate?k=1` | Golden-set metrics for each retriever and for the agent |
| `POST` | `/ingest` | Chunk and index a document with its `allowed_roles` (409 on duplicate `doc_id`) |
| `GET` | `/stats` | Chunk/document counts, roles, vector backend, LLM status |
| `GET` | `/health` | Liveness check |

## Project structure

```
src/rag_assistant/
  text.py          tokenising, stemming, chunking
  corpus.py        DocumentChunk and the demo corpus
  embeddings.py    MiniLM (ONNX) / sentence-transformers embedders
  index.py         in-memory hybrid retriever (vectorised BM25, TF-IDF, dense, RRF) + answer builder
  vectorstore.py   Qdrant hybrid retriever (dense + sparse, RBAC payload filter)
  agent.py         corrective RAG agent with trace
  llm.py           OpenAI-compatible client, citation check
  evaluation.py    golden-set and agent metrics
  api.py           FastAPI app
  data/golden_dataset.json
benchmarks/        squad_benchmark.py, calibrate_agent.py
results/           generated reports
streamlit_app.py   free-hostable demo
tests/             26 tests
```

## Interview guide: why this and not that

### 60-second pitch

> "I built a RAG assistant for internal documents where different users may see different things. Access control happens *before* retrieval, so restricted text is never scored, cited or sent to the LLM. Retrieval is hybrid: BM25 for exact terms like error codes, MiniLM embeddings for meaning, fused with Reciprocal Rank Fusion, with both an in-memory engine and a Qdrant backend. On top sits a corrective agent that grades the evidence, retries with a rewritten query, and refuses rather than answering from an irrelevant chunk. I benchmarked it on 10,570 SQuAD questions over 21,000 paragraphs, and I calibrated the agent's thresholds on SQuAD rather than on my own test set."

**Numbers to remember:** SQuAD: 10,570 questions over 20,963 paragraphs. BM25 R@1 0.737; hybrid R@10 0.941; Qdrant hybrid R@5 0.943 vs 0.917 for sparse alone. 0 leaks in 7,781 restricted probes. Pre-filter vs post-filter R@5: 0.901 vs 0.886. Golden set: agent refuses 11/11 off-topic and attack questions. Hybrid query under 1 ms over 21k paragraphs after embedding.

### Design choices

**Why RAG and not fine-tuning?**
The knowledge changes and differs per user. Fine-tuning bakes facts into weights: no citations, retraining for every update, and no way to hide a fact from one user while showing it to another.

**Why filter by role *before* retrieval?**
Options: post-filter results, tell the LLM to ignore restricted text, or pre-filter. Telling the LLM is a prompt-injection risk. Post-filtering lets restricted chunks take top-k slots (measured on SQuAD: Recall@5 drops from 0.901 to 0.886) and passes restricted text through scoring and logs. Pre-filtering makes leaks structurally impossible. In Qdrant this is a payload filter *inside* each prefetch, which is how production vector DBs do it.

**Why hybrid BM25 + dense, not pure dense?**
On the golden set dense misses an exact error code that BM25 never misses, and BM25 misses paraphrases that dense gets. On SQuAD the picture flips at the top: BM25 wins Recall@1, because SQuAD questions copy the paragraph's words. Hybrid ties or wins from Recall@5 on, and in Qdrant it adds 2.6 points at R@5 over either leg. Real user queries are less lexical than SQuAD, so hybrid is the safe default; a cross-encoder re-ranker is the next step to win back Recall@1.

**Why Reciprocal Rank Fusion, not a weighted sum?**
BM25 scores are unbounded and cosine is 0 to 1, so a weighted sum needs per-corpus calibration. RRF uses ranks only, `1/(60 + rank)`, with k=60 from the original paper (Cormack et al., 2009). *Trade-off:* it ignores how far ahead the top result was, so ties are broken with normalised raw scores.

**Why MiniLM through ONNX and not OpenAI embeddings or a big model?**
It is 22M parameters, 384 dimensions, runs on CPU without PyTorch, and is free and private: internal documents never leave the machine. *Cost:* it is weaker than large embedding models on hard queries; the embedder is an interface, so swapping it is one line.

**Why Qdrant (and also an in-memory index)?**
Qdrant gives filtered ANN search, sparse + dense vectors in one collection, and server-side fusion, which is what scales past one machine. The in-memory index keeps tests and CI fast and serves as a reference implementation to check Qdrant against. *Measured:* Qdrant's in-process mode scans in Python and is much slower than the numpy index; on a Qdrant server with HNSW it isn't.

**Why an agent instead of a fixed pipeline?**
A fixed pipeline always answers from the top chunk, even when nothing relevant exists. The agent adds three decisions: grade, retry, refuse. On the golden set it refuses 11/11 off-topic and RBAC-probe questions. *Why not a fully LLM-driven agent (ReAct)?* Every LLM call adds latency and cost, so the cheap checks run first and the LLM is only consulted when they disagree.

**Why must the refusal be identical for "doesn't exist" and "restricted"?**
Otherwise the message itself leaks that a restricted document exists.

**Why check the LLM's citations?**
A model can cite a chunk id it was never given. Any answer citing an id outside the retrieved set is rejected and replaced with the extractive answer.

**Why stemming and stopwords?**
From error analysis: `approve`/`approval`, `cancelled`/`canceled` never matched. A light stemmer lifted golden Recall@1 from 0.70 to 0.90 with no question-specific rules.

### Evaluation choices

**Why two evaluation sets?**
The golden set tests *this* product's risks (codes, RBAC probes, off-topic questions) in CI in about a second. SQuAD tests generalisation on real text at scale with ground truth I didn't write.

**How were the agent thresholds chosen?**
On SQuAD, not the golden set ([calibration table](results/agent_calibration.md)). The first pick (refuse the most while wrongly refusing ≤5%) dropped golden accuracy from 0.85 to 0.75, because short policy chunks share fewer words with questions than Wikipedia paragraphs do. The final pick wrongly refuses 2.2% of answerable SQuAD questions. Lesson: thresholds don't transfer across document types; re-calibrate per deployment.

**Why these metrics?**
Recall@k: is the right chunk in what the LLM sees? MRR: how high? Precision@k: how much noise? Leaks: does any response contain a restricted fact? Agent: answer accuracy, wrong refusals, correct refusals.

**"Your earlier version showed 1.00 everywhere. What changed?"**
The first golden set had 8 easy questions and scoring rules that only helped those questions. I removed the special cases, grew the set, added a real benchmark, and reported the real numbers. A perfect score on a small set usually means the test is too easy.

### Questions to expect

- **How would you scale to millions of documents?** Qdrant server with HNSW and payload indexes on roles, incremental ingestion, embeddings computed in batches offline, and a cache for repeated queries.
- **How would you improve accuracy further?** A cross-encoder re-ranker over the fused top 20, a stronger embedding model, and query rewriting by an LLM, each measured on both evaluation sets.
- **What about prompt injection in documents?** RBAC limits what can be retrieved, the model must cite retrieved ids, and the next step is to scan ingested text for instructions.
- **How do you know it isn't overfitted?** Thresholds come from SQuAD, retrieval has no question-specific rules, and every miss is published in `results/`.

## Limitations and next steps

- No cross-encoder re-ranker yet; it is the most likely next accuracy gain.
- LLM generation and the LLM grader are tested with mocks; run with `LLM_MODE=live` to measure answer faithfulness (e.g. RAGAS).
- The in-memory index rebuilds on ingest; Qdrant handles incremental updates.
- Agent thresholds should be re-calibrated on each deployment's own documents.

## Tech stack

`Python` · `FastAPI` · `Qdrant` · `ONNX Runtime` · `all-MiniLM-L6-v2` · `BM25` · `Reciprocal Rank Fusion` · `NumPy` · `Streamlit` · `OpenAI-compatible LLM API` · `pytest` · `mypy` · `ruff` · `GitHub Actions` · `Docker`

## License

MIT © [Kushagra Gupta](https://github.com/kushagragupta-23). SQuAD v1.1 is © Rajpurkar et al., CC BY-SA 4.0 (downloaded at benchmark time, not redistributed). all-MiniLM-L6-v2 is Apache-2.0.

## Open-source portfolio data

Part of Kushagra Gupta's six-repo AI engineering portfolio. Real-world open-source reference data lives at [kushagragupta1998/ai-portfolio-open-data](https://huggingface.co/datasets/kushagragupta1998/ai-portfolio-open-data), sourced from permissive upstream datasets including invoice extraction (CC-BY-4.0), customer-support tickets (MIT), and rag-mini-wikipedia (CC-BY-3.0).

### Sibling projects
- [Rag Assistant Golden Dataset](https://github.com/kushagragupta-23/rag-assistant-golden-dataset)
- [Guardrailed Support Agent](https://github.com/kushagragupta-23/guardrailed-support-agent)
- [Ai Automation Triage Workflow](https://github.com/kushagragupta-23/ai-automation-triage-workflow)
- [Document Extraction Pipeline](https://github.com/kushagragupta-23/document-extraction-pipeline)
- [Llm Eval Monitoring Dashboard](https://github.com/kushagragupta-23/llm-eval-monitoring-dashboard)
- [Mcp Safari Device Agent](https://github.com/kushagragupta-23/mcp-safari-device-agent)
