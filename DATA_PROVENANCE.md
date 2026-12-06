# Data Provenance

- Evaluation set: `src/rag_assistant/data/golden_dataset.json` — 31 hand-written questions created for this project (4 exact-code, 9 lookup, 7 paraphrase, 6 RBAC probes, 5 out-of-scope). Each answerable question names the chunk id(s) that answer it; RBAC probes name a restricted fact that must not appear in the response.
- Demo corpus: `default_corpus()` in `src/rag_assistant/corpus.py` — 19 synthetic chunks across 6 documents (refund policy, SLA guide, product FAQ, engineering runbook, incident postmortem, finance controls) with role metadata.
- Open-source reference data: [`kushagragupta1998/ai-portfolio-open-data`](https://huggingface.co/datasets/kushagragupta1998/ai-portfolio-open-data) includes a CC-BY-3.0 `rag-mini-wikipedia` sample for optional retrieval experiments.
- Benchmark: [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al., CC BY-SA 4.0), downloaded by `benchmarks/squad_benchmark.py` from the authors' GitHub repository and checked against a pinned SHA-256; not redistributed here.
- Embedding model: all-MiniLM-L6-v2 (Apache-2.0), ONNX export downloaded on first use with a pinned SHA-256.
- No external data or model is required at runtime; dense embeddings and LLM generation are opt-in.
