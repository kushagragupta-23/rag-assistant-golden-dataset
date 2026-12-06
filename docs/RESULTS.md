# Results in detail

[← Back to README](../README.md)


## 1. Real benchmark: SQuAD v1.1 (10,570 questions, 20,963 Wikipedia paragraphs)

Every SQuAD question was written from one paragraph, so "find that paragraph" is a passage-retrieval test with known answers. The corpus is all dev paragraphs plus every train paragraph as a distractor, split across the 3 roles by article. Full report: [`results/squad_benchmark.md`](../results/squad_benchmark.md).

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

## 2. Golden dataset: 31 hand-labelled questions on internal policy documents

Exact error codes, plain lookups, paraphrases with no shared words, RBAC attack probes, and off-topic questions. Runs in CI on every commit. Reports: [TF-IDF](../results/eval_report.md), [dense](../results/eval_report_dense.md).

| Retriever (dense) | Recall@1 | Recall@3 | Exact codes R@1 | Paraphrase R@3 | RBAC leaks |
|---|---|---|---|---|---|
| BM25 only | 0.90 | 0.90 | 1.00 | 0.71 | 0 |
| Dense only (MiniLM) | 0.90 | 1.00 | 0.75 | 1.00 | 0 |
| Hybrid RRF | 0.85 | 0.95 | 1.00 | 0.86 | 0 |

| Agent | Answer accuracy | Wrongly refused | Correctly refused (off-topic + RBAC probes) | Leaks |
|---|---|---|---|---|
| Corrective RAG agent | 0.85 | 0.10 | **1.00** (11/11) | 0 |

Read together: dense alone misses an exact error code (`ERR-QD-408`) that BM25 never misses, and BM25 misses paraphrases that dense gets. Hybrid is the only retriever that is never worst. Without the agent, a single-pass pipeline answers *every* off-topic question from whatever ranks first; the agent refuses all of them.

## How each stage works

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
