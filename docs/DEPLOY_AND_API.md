# Free hosting and API reference

[← Back to README](../README.md)

## Free live demo hosting

Both options are free with no credit card.

**1. Streamlit app (recommended for recruiters).** `streamlit_app.py` has four tabs: ask a question as any role, watch the agent's step-by-step trace, the golden evaluation, and the documents with their roles. Deploy on [Streamlit Community Cloud](https://share.streamlit.io): sign in with GitHub → **Create app** → this repo, branch `main`, file `streamlit_app.py` → **Deploy**. It reads `requirements.txt` and downloads the embedding model on first start. Free apps sleep after 12 hours without visitors.

![Streamlit demo](../assets/ss-streamlit.png)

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
