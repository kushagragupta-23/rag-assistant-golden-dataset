# Data Provenance

- Evaluation set: `src/golden_dataset.json` — 26 hand-written questions created for this project (4 exact-code, 9 lookup, 7 paraphrase, 6 RBAC probes). Each answerable question names the chunk id(s) that answer it; RBAC probes name a restricted fact that must not appear in the response.
- Demo corpus: `default_corpus()` in `src/rag_engine.py` — 19 synthetic chunks across 6 documents (refund policy, SLA guide, product FAQ, engineering runbook, incident postmortem, finance controls) with role metadata.
- Open-source reference data: [`kushagragupta1998/ai-portfolio-open-data`](https://huggingface.co/datasets/kushagragupta1998/ai-portfolio-open-data) includes a CC-BY-3.0 `rag-mini-wikipedia` sample for optional retrieval experiments.
- No external data or model is required at runtime; dense embeddings and LLM generation are opt-in.
