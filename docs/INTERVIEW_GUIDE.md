# Interview guide: why this and not that

[← Back to README](../README.md)


## 60-second pitch

> "I built a RAG assistant for internal documents where different users may see different things. Access control happens *before* retrieval, so restricted text is never scored, cited or sent to the LLM. Retrieval is hybrid: BM25 for exact terms like error codes, MiniLM embeddings for meaning, fused with Reciprocal Rank Fusion, with both an in-memory engine and a Qdrant backend. On top sits a corrective agent that grades the evidence, retries with a rewritten query, and refuses rather than answering from an irrelevant chunk. I benchmarked it on 10,570 SQuAD questions over 21,000 paragraphs, and I calibrated the agent's thresholds on SQuAD rather than on my own test set."

**Numbers to remember:** SQuAD: 10,570 questions over 20,963 paragraphs. BM25 R@1 0.737; hybrid R@10 0.941; Qdrant hybrid R@5 0.943 vs 0.917 for sparse alone. 0 leaks in 7,781 restricted probes. Pre-filter vs post-filter R@5: 0.901 vs 0.886. Golden set: agent refuses 11/11 off-topic and attack questions. Hybrid query under 1 ms over 21k paragraphs after embedding.

## Design choices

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

## Evaluation choices

**Why two evaluation sets?**
The golden set tests *this* product's risks (codes, RBAC probes, off-topic questions) in CI in about a second. SQuAD tests generalisation on real text at scale with ground truth I didn't write.

**How were the agent thresholds chosen?**
On SQuAD, not the golden set ([calibration table](../results/agent_calibration.md)). The first pick (refuse the most while wrongly refusing ≤5%) dropped golden accuracy from 0.85 to 0.75, because short policy chunks share fewer words with questions than Wikipedia paragraphs do. The final pick wrongly refuses 2.2% of answerable SQuAD questions. Lesson: thresholds don't transfer across document types; re-calibrate per deployment.

**Why these metrics?**
Recall@k: is the right chunk in what the LLM sees? MRR: how high? Precision@k: how much noise? Leaks: does any response contain a restricted fact? Agent: answer accuracy, wrong refusals, correct refusals.

**"Your earlier version showed 1.00 everywhere. What changed?"**
The first golden set had 8 easy questions and scoring rules that only helped those questions. I removed the special cases, grew the set, added a real benchmark, and reported the real numbers. A perfect score on a small set usually means the test is too easy.

## Questions to expect

- **How would you scale to millions of documents?** Qdrant server with HNSW and payload indexes on roles, incremental ingestion, embeddings computed in batches offline, and a cache for repeated queries.
- **How would you improve accuracy further?** A cross-encoder re-ranker over the fused top 20, a stronger embedding model, and query rewriting by an LLM, each measured on both evaluation sets.
- **What about prompt injection in documents?** RBAC limits what can be retrieved, the model must cite retrieved ids, and the next step is to scan ingested text for instructions.
- **How do you know it isn't overfitted?** Thresholds come from SQuAD, retrieval has no question-specific rules, and every miss is published in `results/`.

## Limitations and next steps

- No cross-encoder re-ranker yet; it is the most likely next accuracy gain.
- LLM generation and the LLM grader are tested with mocks; run with `LLM_MODE=live` to measure answer faithfulness (e.g. RAGAS).
- The in-memory index rebuilds on ingest; Qdrant handles incremental updates.
- Agent thresholds should be re-calibrated on each deployment's own documents.
