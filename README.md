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

**A question-answering assistant for company documents that only answers from what each user is allowed to see, cites its sources, and says "I don't know" instead of guessing.**

[![CI](https://github.com/kushagragupta-23/rag-assistant-golden-dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/kushagragupta-23/rag-assistant-golden-dataset/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3b82f6.svg?logo=python&logoColor=white)](https://python.org)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-dc244c.svg)](https://qdrant.tech)

[Results](docs/RESULTS.md) · [Interview guide](docs/INTERVIEW_GUIDE.md) · [Hosting & API](docs/DEPLOY_AND_API.md)

</div>

<p align="center"><img src="assets/demo-walkthrough.gif" alt="Demo: a finance user gets a cited answer, a public user asking the same question is refused, and an off-topic question is refused" width="900"></p>

## In 30 seconds

- **Problem.** In a company, a support agent, an engineer and a finance analyst should not see the same documents. A normal chatbot over all documents leaks restricted information and makes up answers when it finds nothing.
- **Approach.** Filter by the user's role *before* searching, so restricted text can never be found. Search two ways at once (keyword search for exact terms like error codes, and meaning-based search for paraphrases) and merge the results. An agent then checks the evidence, retries with a rewritten question if it's weak, and refuses if it's still weak.
- **Proof.** Tested on **10,570 real questions over 20,963 Wikipedia paragraphs** (SQuAD) and a 31-question hand-written test set that runs on every commit.
- **Honest result.** Combined search finds the right paragraph in the top 10 **94% of the time** with **zero access-control leaks**. Plain keyword search still wins at ranking it *first*; that trade-off is explained, not hidden.

## Headline numbers

| | Result |
|---|---|
| Right paragraph in top 10 (hybrid search, 10,570 questions) | **0.941** |
| Right paragraph in top 5 (Qdrant hybrid vs keyword only, 300 questions) | **0.943** vs 0.917 |
| Restricted paragraphs shown to users without access (7,781 attempts) | **0** |
| Off-topic / attack questions correctly refused (golden set) | **11 / 11** |
| Search time over 21k paragraphs (after embedding the question) | **< 1 ms** |

<details>
<summary><b>Full SQuAD table: every method, including where mine loses</b></summary>

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 latency | Leaks |
|---|---|---|---|---|---|---|
| BM25 | **0.737** | 0.901 | 0.936 | **0.808** | 0.1 ms | 0 |
| TF-IDF cosine (old baseline) | 0.512 | 0.745 | 0.827 | 0.613 | 0.1 ms | 0 |
| Dense (MiniLM-L6) | 0.559 | 0.798 | 0.861 | 0.661 | 16 ms | 0 |
| **Hybrid BM25 + dense (RRF)** | 0.698 | **0.901** | **0.941** | 0.784 | 0.9 ms | 0 |
| Qdrant hybrid (300 questions) | 0.727 | 0.943 | 0.967 | 0.820 | in-process | 0 |

BM25 wins first place because SQuAD questions reuse the paragraph's words (the DPR paper saw the same). Hybrid ties BM25 at the top 5 and wins at the top 10, which is what the LLM actually reads.
</details>

<details>
<summary><b>Golden set: 31 hand-written questions that run on every commit</b></summary>

| Retriever | Recall@1 | Recall@3 | Exact codes | Paraphrases | Leaks |
|---|---|---|---|---|---|
| BM25 only | 0.90 | 0.90 | 1.00 | 0.71 | 0 |
| Dense only | 0.90 | 1.00 | 0.75 | 1.00 | 0 |
| Hybrid | 0.85 | 0.95 | 1.00 | 0.86 | 0 |

Agent: 85% answered correctly, 10% wrongly refused, **11/11** off-topic and role-attack questions refused, 0 leaks.
</details>

Full tables, including where each method loses: **[docs/RESULTS.md](docs/RESULTS.md)**.

## How it works

![Architecture: ingestion into Qdrant, role filter, BM25 + dense search, RRF fusion, agent that grades, retries or refuses, and the evaluation suite](assets/architecture.png)

<details>
<summary><b>Click for the step-by-step flow (interactive diagram)</b></summary>

```mermaid
flowchart LR
    Q["Question + user role"] --> F["1. Role filter<br/>(before any search)"]
    F --> K["2a. Keyword search<br/>BM25"]
    F --> D["2b. Meaning search<br/>MiniLM embeddings"]
    K --> R["3. Merge rankings<br/>Reciprocal Rank Fusion"]
    D --> R
    R --> A{"4. Agent:<br/>is the evidence relevant?"}
    A -- yes --> ANS["Answer with citations"]
    A -- no --> RW["Rewrite question,<br/>search again"]
    RW --> A2{"Relevant now?"}
    A2 -- yes --> ANS
    A2 -- no --> REF["Refuse politely<br/>(no hint that a hidden document exists)"]
```

</details>

The same search runs on two storage engines: a fast in-memory index (NumPy) and the **Qdrant** vector database (role filter applied inside the database query).

## Interview corner

<details><summary><b>Why filter by role before searching, not after?</b></summary>

Filtering after search lets restricted chunks take the top slots and pass through scoring and logs. Measured on SQuAD, top-5 recall drops from 0.901 to 0.886 with post-filtering. Filtering first makes a leak impossible by design; in Qdrant it is a payload filter inside the query.
</details>

<details><summary><b>Why hybrid instead of just a vector database?</b></summary>

Dense search alone missed an exact error code (`ERR-QD-408`) that keyword search never misses, and keyword search missed paraphrases. On 10,570 SQuAD questions, dense alone is 18 points behind BM25 at rank 1. Merging both with Reciprocal Rank Fusion is never the worst option.
</details>

<details><summary><b>What makes it "agentic"?</b></summary>

A normal pipeline always answers from the top result, even when it is irrelevant. The agent makes three decisions: grade the evidence, rewrite and retry if it is weak, and refuse if it is still weak. Its thresholds were tuned on SQuAD, not on the test set.
</details>

<details><summary><b>Where does it fall short?</b></summary>

Keyword search still ranks the right paragraph first more often (0.737 vs 0.698). The fix is a re-ranking model over the merged top 20, measured on both test sets.
</details>

More questions and a 60-second pitch: **[docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)**.

## Run it

```bash
git clone https://github.com/kushagragupta-23/rag-assistant-golden-dataset
cd rag-assistant-golden-dataset
pip install -e ".[dev,dense,qdrant]"

make demo         # Streamlit app in your browser
make test         # 26 automated tests
make eval-dense   # score the 31-question golden set
make bench        # full SQuAD benchmark (first run ~10 min, then cached)
make run          # FastAPI website + API at http://localhost:8000
```

Live demo: deploy free on Streamlit Community Cloud in two minutes ([steps](docs/DEPLOY_AND_API.md)).

## Built with

`Python` · `FastAPI` · `Qdrant` · `ONNX Runtime` · `all-MiniLM-L6-v2` · `BM25` · `Reciprocal Rank Fusion` · `NumPy` · `Streamlit` · `OpenAI-compatible LLM API` · `pytest` · `mypy` · `ruff` · `GitHub Actions` · `Docker`

## What's next

A re-ranking model to win back first-place accuracy, measuring LLM answer faithfulness with a live model, and re-tuning the agent on each company's own documents. Details in the [interview guide](docs/INTERVIEW_GUIDE.md).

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
