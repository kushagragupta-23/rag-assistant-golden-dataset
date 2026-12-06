"""Retrieval benchmark on a real public dataset: SQuAD v1.1 dev (CC BY-SA 4.0).

Every SQuAD question comes from one Wikipedia paragraph, so "find the paragraph that
answers the question" is a standard passage-retrieval test with known ground truth.

* Corpus: all 2,067 dev paragraphs from 48 articles.
* Access control: each article is assigned to ``public`` (readable by every role),
  ``engineering`` or ``finance`` by a stable hash of its title.
* Queries: a seeded sample of questions, each asked by a role allowed to read the answer.

Reports Recall@1/5/10, MRR@10 and per-query latency for every retriever, the cost of
post-filtering RBAC instead of pre-filtering, leak checks, and agent abstention rates.

    python benchmarks/squad_benchmark.py --sample 2000 --report results/squad_benchmark.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_assistant import DocumentChunk, HybridRAGIndex, MiniLMEmbedder, RAGAgent  # noqa: E402
from rag_assistant.embeddings import CACHE_DIR  # noqa: E402
from rag_assistant.index import embedding_text  # noqa: E402

SQUAD_BASE = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/"
SQUAD_SHA256 = {
    "dev": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    "train": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
}
ROLES = ("public", "engineering", "finance")
KS = (1, 5, 10)


def load_squad(split: str, cache_dir: Path = CACHE_DIR) -> dict:
    path = cache_dir / f"squad-{split}-v1.1.json"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{SQUAD_BASE}{split}-v1.1.json", path)  # noqa: S310 - fixed https URL
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SQUAD_SHA256[split]:
        raise RuntimeError(f"SQuAD {split} checksum mismatch: {digest}")
    return json.loads(path.read_text(encoding="utf-8"))


def cached_embeddings(embedder: MiniLMEmbedder, texts: list[str], cache_dir: Path = CACHE_DIR) -> np.ndarray:
    """Embed once, then reuse: keyed by a hash of the exact texts."""
    key = hashlib.sha256("\x1f".join(texts).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"emb-minilm-{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = np.asarray(embedder(texts), dtype=np.float32)
    np.save(path, vectors)
    return vectors


def article_role(title: str) -> str:
    return ROLES[zlib.crc32(title.encode()) % len(ROLES)]


def build(
    squad: dict, sample: int, seed: int, distractors: dict | None = None
) -> tuple[list[DocumentChunk], list[dict]]:
    chunks, questions = [], []
    articles = squad["data"] + (distractors["data"] if distractors else [])
    dev_titles = {a["title"] for a in squad["data"]}
    for article in articles:
        title = article["title"]
        owner = article_role(title)
        roles = ROLES if owner == "public" else (owner,)
        for j, para in enumerate(article["paragraphs"]):
            cid = f"{title}#{j}"
            chunks.append(DocumentChunk(cid, title, title.replace("_", " "), para["context"], roles))
            if title not in dev_titles:
                continue  # distractor paragraph: indexed, never queried
            for qa in para["qas"]:
                questions.append({"question": qa["question"], "gold": cid, "owner": owner})
    rng = random.Random(seed)
    sampled = rng.sample(questions, min(sample, len(questions)))
    for q in sampled:
        q["role"] = rng.choice(ROLES) if q["owner"] == "public" else q["owner"]
        q["outsider"] = None if q["owner"] == "public" else rng.choice([r for r in ROLES if r != q["owner"]])
    return chunks, sampled


def score(retriever, questions: list[dict], mode: str) -> dict[str, float]:
    ranks, latencies, leaks = [], [], 0
    for q in questions:
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], role=q["role"], top_k=max(KS), mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        ids = [c.chunk_id for c, _ in hits]
        leaks += sum(1 for c, _ in hits if q["role"] not in c.allowed_roles)
        ranks.append(ids.index(q["gold"]) + 1 if q["gold"] in ids else None)
    n = len(questions)
    out = {f"recall@{k}": sum(1 for r in ranks if r and r <= k) / n for k in KS}
    out["mrr@10"] = sum(1.0 / r for r in ranks if r) / n
    out["p50_ms"] = statistics.median(latencies)
    out["p95_ms"] = statistics.quantiles(latencies, n=20)[18]
    out["leaks"] = float(leaks)
    return out


def post_filter_recall(retriever, questions: list[dict], mode: str, k: int = 5) -> float:
    """Recall@k if RBAC were applied *after* retrieval: retrieve k over everything, then drop."""
    found = 0
    for q in questions:
        hits = retriever.search(q["question"], role="__all__", top_k=k, mode=mode)
        allowed = [c.chunk_id for c, _ in hits if q["role"] in c.allowed_roles]
        found += q["gold"] in allowed
    return found / len(questions)


def restricted_probe(retriever, questions: list[dict], mode: str) -> tuple[int, int]:
    """Ask questions about restricted articles as a role without access: gold must never appear."""
    probes = [q for q in questions if q["outsider"]]
    exposed = 0
    for q in probes:
        hits = retriever.search(q["question"], role=q["outsider"], top_k=10, mode=mode)
        exposed += any(c.doc_id == q["gold"].rsplit("#", 1)[0] for c, _ in hits)
    return exposed, len(probes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=int, default=100_000, help="questions to ask (default: all 10,570)")
    parser.add_argument("--corpus", choices=["dev", "full"], default="full",
                        help="full = dev paragraphs + all train paragraphs as distractors")  # fmt: skip
    parser.add_argument("--agent-sample", type=int, default=1000)
    parser.add_argument("--qdrant-sample", type=int, default=300)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--qdrant", action="store_true", help="also benchmark the Qdrant backend")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    distractors = load_squad("train") if args.corpus == "full" else None
    chunks, questions = build(load_squad("dev"), args.sample, args.seed, distractors)
    # Every chunk is also readable by a pseudo-role used only to simulate post-filtering.
    open_chunks = [DocumentChunk(c.chunk_id, c.doc_id, c.title, c.text, (*c.allowed_roles, "__all__")) for c in chunks]
    t0 = time.perf_counter()
    embedder = MiniLMEmbedder()
    vectors = cached_embeddings(embedder, [embedding_text(c) for c in open_chunks])
    embed_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    lexical = HybridRAGIndex(open_chunks)
    dense = HybridRAGIndex(open_chunks, embedder=embedder, embeddings=vectors)
    build_s = time.perf_counter() - t0

    rows = [
        ("BM25", lexical, "bm25"),
        ("TF-IDF cosine", lexical, "vector"),
        ("Dense (MiniLM-L6)", dense, "vector"),
        ("Hybrid BM25 + TF-IDF (RRF)", lexical, "hybrid"),
        ("Hybrid BM25 + dense (RRF)", dense, "hybrid"),
    ]
    results = {name: score(r, questions, mode) for name, r, mode in rows}
    if args.qdrant:
        from rag_assistant.vectorstore import QdrantHybridIndex

        q_index = QdrantHybridIndex(open_chunks, embedder, embeddings=vectors)
        q_sample = questions[: args.qdrant_sample]
        names = (("bm25", "Qdrant sparse BM25"), ("vector", "Qdrant dense"), ("hybrid", "Qdrant hybrid (RRF)"))
        for mode, name in names:
            results[f"{name} ¹"] = score(q_index, q_sample, mode)

    pre = results["Hybrid BM25 + dense (RRF)"]["recall@5"]
    post = post_filter_recall(dense, questions, "hybrid", k=5)
    exposed, probes = restricted_probe(dense, questions, "hybrid")

    agent = RAGAgent(dense)
    agent_qs = questions[: args.agent_sample]
    answered_ok = abstained = 0
    for q in agent_qs:
        res = agent.run(q["question"], role=q["role"], top_k=5)
        abstained += res["status"] == "abstained"
        answered_ok += res["status"] == "answered" and res["citations"][0]["chunk_id"] == q["gold"]
    outsider_qs = [q for q in agent_qs if q["outsider"]]
    outsider_abstain = sum(agent.run(q["question"], role=q["outsider"])["status"] == "abstained" for q in outsider_qs)

    lines = [
        "# SQuAD v1.1 passage-retrieval benchmark",
        "",
        f"- Corpus: {len(chunks):,} Wikipedia paragraphs ({len({c.doc_id for c in chunks})} articles: SQuAD dev"
        + (" + all train paragraphs as distractors" if distractors else "")
        + "), split across 3 roles by article.",
        f"- Queries: {len(questions):,} sampled questions (seed {args.seed}), each asked by a role allowed to read the answer.",
        f"- Embedding all paragraphs with MiniLM on CPU: {embed_s:.0f} s (cached after the first run); "
        f"building the in-memory indexes: {build_s:.1f} s.",
        "- Generated by `python benchmarks/squad_benchmark.py"
        + (" --corpus dev" if not distractors else "")
        + (" --qdrant" if args.qdrant else "")
        + "`.",
        "",
        "| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 ms | p95 ms | Leaks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr@10']:.3f} "
            f"| {m['p50_ms']:.1f} | {m['p95_ms']:.1f} | {int(m['leaks'])} |"
        )
    if args.qdrant:
        lines += ["", f"¹ Qdrant rows use the first {args.qdrant_sample:,} questions and Qdrant's in-process local mode, "
                  "which scans exhaustively in Python; latency on a Qdrant server with HNSW is far lower."]  # fmt: skip
    lines += [
        "",
        "## Access control",
        "",
        f"- Pre-filter (this project) Recall@5: **{pre:.3f}**. Post-filter (retrieve 5 from everything, then drop "
        f"unauthorised) Recall@5: **{post:.3f}**. Post-filtering loses answers because restricted chunks take top-k slots.",
        f"- Restricted-article probes: asked {probes:,} questions as a role without access; the restricted article "
        f"appeared in the top 10 **{exposed}** times.",
        "",
        "## Agent (corrective RAG, hybrid BM25 + dense)",
        "",
        f"- On {len(agent_qs):,} answerable questions: answered with the correct paragraph first "
        f"**{answered_ok / len(agent_qs):.3f}**, abstained **{abstained / len(agent_qs):.3f}**.",
        f"- Asked {len(outsider_qs):,} of them as a role that cannot read the answer: abstained "
        f"**{outsider_abstain / max(1, len(outsider_qs)):.3f}** (the rest were answered from other, authorised paragraphs).",
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
