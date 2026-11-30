# Data Provenance

- Primary evaluation corpus: `src/golden_dataset.json` — a deterministic 8-query golden set created for this project to measure Recall@k, MRR, faithfulness, and RBAC leakage.
- Demo corpus: `default_corpus()` in `src/rag_engine.py` — synthetic multi-role documents (refund policy, SLA guide, engineering runbook, finance controls) designed to exercise RBAC + hybrid retrieval.
- Open-source reference data: [`kushagragupta1998/ai-portfolio-open-data`](https://huggingface.co/datasets/kushagragupta1998/ai-portfolio-open-data) includes a CC-BY-3.0 `rag-mini-wikipedia` sample for optional retrieval experiments.
- No external dataset is required at runtime; the service is deterministic and offline-friendly.
