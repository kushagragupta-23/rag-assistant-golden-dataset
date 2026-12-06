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

![Web UI](assets/ui-console.png)

</div>

**Preparing for an interview?** Read the [interview guide](#interview-guide-why-this-and-not-that) for the reasoning behind every design choice.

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

Docker: `docker compose up --build` serves the app on http://localhost:7860. For a free public demo, see [hosting](#free-live-demo-hosting).

**Turn on LLM answers** (optional): copy `.env.example` to `.env`, set `LLM_MODE=live`, then either set `HF_TOKEN` (uses `mistralai/Mistral-7B-Instruct-v0.3` through Hugging Face Inference Providers) or point `LLM_BASE_URL` at a local Ollama/vLLM server. `docker compose --profile llm up` starts Ollama alongside the app.

**Turn on dense retrieval** (optional): `make install-dense && make eval-dense` downloads `all-MiniLM-L6-v2` and writes `results/eval_report_dense.md`.

## Free live demo hosting

Two ways to show the project, both free with no credit card:

**1. Streamlit app (recommended for recruiters).** `streamlit_app.py` runs the same retriever and evaluation in one process: ask questions as different roles, compare retrievers, and see the golden-dataset results and misses.

```bash
pip install -e ".[demo]" && streamlit run streamlit_app.py   # try it locally
```

Deploy on [Streamlit Community Cloud](https://share.streamlit.io): sign in with GitHub → **Create app** → pick this repo, branch `main`, main file `streamlit_app.py` → **Deploy**. It reads `requirements.txt`. Free apps sleep after 12 hours without visitors; the first visit after that shows a "wake up" button.

![Streamlit demo](assets/ss-streamlit.png)

**2. The full FastAPI website and API.** On [Render](https://render.com): **New → Blueprint** → this repo (`render.yaml` is included). Free, no card; it sleeps after 15 minutes idle and takes about a minute to wake. Google Cloud Run (`gcloud run deploy --source .`) also works but needs a billing account.

**Why not Cloudflare Workers?** The free plan allows 10 ms of CPU and 128 MB of memory per request, and Python runs there in WebAssembly. Running the golden evaluation takes far more than 10 ms, so it doesn't fit without a paid plan.

Before an interview, open the demo link a couple of minutes early so it is awake.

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
streamlit_app.py       free-hostable Streamlit demo
render.yaml            Render deploy blueprint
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

## Interview guide: why this and not that

### 60-second pitch

> "I built a RAG assistant for internal documents where different users are allowed to see different things. Access control happens *before* retrieval, so a restricted document can never be ranked, cited or sent to the LLM. Retrieval fuses BM25 and vector search with Reciprocal Rank Fusion. What I'm proudest of is the evaluation: a 26-question golden dataset with question types and attack probes runs in CI. Error analysis on it took Recall@1 from 0.70 to 0.90 and showed that the two remaining misses need dense embeddings, which is the next step."

**Numbers to remember:** 26 golden questions (20 answerable, 6 RBAC probes) · Recall@1 0.90 · MRR 0.90 · exact-code recall 1.00 · 0 leaks · 16 tests · 19 chunks across 6 documents and 3 roles.

### Design choices

**Why RAG and not fine-tuning?**
The knowledge changes (policies, runbooks) and differs per user. Fine-tuning bakes facts into weights: it can't cite a source, can't be updated without retraining, and can't hide a fact from one user while showing it to another. RAG updates by re-indexing and every answer points to its chunk.

**Why filter by role *before* retrieval, not after?**
Three options: (1) post-filter the results, (2) tell the LLM to ignore restricted text, (3) pre-filter. Option 2 is a prompt-injection risk. Option 1 still lets restricted chunks take top-k slots, so authorised results get crowded out, and the restricted text passes through scoring and logs. Pre-filtering makes leaks structurally impossible. *Alternative at scale:* one index per role is simple but duplicates shared documents; metadata filters in a vector DB (Qdrant payload filters, pgvector `WHERE`) are the production version of this design.

**Why hybrid BM25 + vector, not pure dense embeddings?**
Dense embeddings are good at meaning but weak on exact identifiers such as `ERR-QD-408` or `FIN-Q4-ACC-99`, which tokenise into fragments with no special meaning. BM25 is the opposite: exact terms are its strength, paraphrases its weakness. Enterprise questions mix both, so combine them. *Evidence from my eval:* on the pgvector question, the vector leg ranks a similar-looking migration chunk first and BM25 ranks the right one first; hybrid keeps the right one.

**Why Reciprocal Rank Fusion, not a weighted sum of scores?**
BM25 scores are unbounded (0 to ~20) and cosine is 0 to 1, so adding them needs normalisation and a tuned weight that shifts with every corpus. RRF uses only ranks, `1/(60 + rank)`, so there is nothing to calibrate. k=60 is the value from the original RRF paper (Cormack et al., 2009); it keeps rank 1 from dominating. *Trade-off:* RRF throws away how *much* better the top result was, so I break ties with normalised raw scores.

**Why TF-IDF as the default vector leg?**
So tests and CI run in under a second, with no model download or GPU. The vector leg is an interface: any embedder (`RAG_EMBEDDER=sentence-transformers`) plugs in. *Honest limitation:* with TF-IDF both legs are lexical, so on this corpus hybrid ties BM25. Its real value appears with a dense leg.

**Why stemming and stopwords?**
Error analysis, not guesswork. The misses were `approve`/`approval`, `cancelled`/`canceled`, `create`/`created`. A light suffix stemmer fixed them without question-specific rules (Recall@1 0.70 → 0.90). *Why not lemmatisation (spaCy)?* It is more accurate but adds a large dependency for no measured gain here.

**Why chunks of about 240 characters with 40 overlap?**
Policy documents state one fact per sentence or two. Small chunks make citations precise and keep the prompt short. The overlap stops a fact being cut in half at a boundary. *Trade-off:* questions that need several facts may need a larger top-k.

**Why Mistral-7B through an OpenAI-compatible API, and not GPT-4?**
Internal documents are sensitive. An open-weights model can be self-hosted (Ollama, vLLM) so data never leaves the company, and 7B runs on a single GPU. Using the OpenAI-compatible format means switching between the Hugging Face router, Ollama, vLLM or a hosted model is one environment variable. Temperature 0, cite `[chunk_id]`, and say "I don't know" when the context is missing reduce hallucination.

**Why an extractive fallback?**
The service must work when the LLM is down or not configured. Returning the top chunk with its citation is always grounded, and it keeps the evaluation deterministic.

### Evaluation choices

**Why a golden dataset and not manual testing?**
Manual spot checks don't catch regressions. A fixed, versioned set runs on every commit, and CI fails if quality drops below a floor (Recall@3 ≥ 0.85, exact codes 1.00, zero leaks). Thresholds instead of exact equality let the set grow without breaking the build every time.

**Why question types?**
One overall number hides *where* it fails. Per-type recall showed exact-code and lookup questions were solved and paraphrases were the gap, which pointed straight to dense embeddings.

**Why these metrics?**
Recall@k: is the right chunk in what the LLM sees? MRR: how high is it ranked (matters with small top-k)? Precision@k: how much noise goes into the prompt? Leaks: does any response contain a fact the role may not see?

**What the "faithfulness" number is and isn't.**
It is a keyword proxy (is the expected fact in the answer *and* in a cited chunk?), not an LLM-judged score. Next step: an LLM-as-judge or RAGAS faithfulness once generation is on.

**"Your earlier version showed 1.00 everywhere. What changed?"**
The first golden set had 8 easy questions, and the scoring had rules that only helped those questions. I grew the set to 26 with paraphrases and attack probes, removed the special-case rules, and reported the real numbers. A perfect score on a small set usually means the test is too easy.

### Questions to expect

- **How would you scale to a million documents?** Move to a vector DB with role metadata filters and an HNSW index, keep BM25 in Elasticsearch/OpenSearch or use the DB's sparse vectors, and ingest incrementally instead of rebuilding.
- **How would you improve the paraphrase misses?** Dense embeddings in the vector leg, then a cross-encoder re-ranker on the fused top 20, each measured on the golden set.
- **How do you handle a role change or a deleted document?** Roles are checked at query time, so a role change applies on the next query. There is no delete endpoint yet; it would remove a document's chunks by `doc_id` and rebuild the statistics (with a vector DB, a delete-by-filter).
- **What about prompt injection inside documents?** Pre-retrieval RBAC limits what an attacker's document can reach, and the system prompt restricts the model to answering from the passages with citations. Next steps: scan ingested text for instructions and check that every citation in an LLM answer is a retrieved chunk id.
- **How do you know it's not overfitted?** The set includes questions written to fail lexical search, the misses are published in `results/eval_report.md`, and no rule in the retriever mentions a specific question.

## Limitations and next steps

- The corpus is a small synthetic set (19 chunks). Next: index a real public corpus such as [rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) and report the same metrics at scale.
- Replace the keyword-grounding proxy with an LLM-as-judge or RAGAS faithfulness score once LLM answers are on.
- Add a cross-encoder re-ranker after fusion and measure its lift on the paraphrase questions.
- The index is in memory and rebuilt on ingest; a production version would use a vector database with role metadata filters (Qdrant, pgvector).

## 2-minute demo walkthrough

1. Open the Streamlit demo, or run `make run` for the full website.
2. Role `public`, ask *"What is FIN-Q4-ACC-99?"* → no restricted chunk is returned.
3. Switch to `finance`, ask again → the answer cites `fin-close#0`.
4. Open the **Golden evaluation** tab (or click **Run golden evaluation** on the website) → vector-only vs BM25-only vs hybrid on the same 26 questions, with 0 RBAC leaks.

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
