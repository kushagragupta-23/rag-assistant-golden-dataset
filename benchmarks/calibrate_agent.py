"""Calibrate the agent's relevance thresholds on SQuAD, not on the golden set.

Positives: a question paired with the top hybrid hit when that hit is the gold paragraph.
Negatives: the same question asked by a role that cannot read the gold article, paired
with the top *authorised* hit, which is by construction not the answer.

For each threshold pair it reports how often the agent would wrongly refuse an
answerable question and how often it would correctly refuse an unanswerable one.

    python benchmarks/calibrate_agent.py --sample 2000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from squad_benchmark import build, cached_embeddings, load_squad  # noqa: E402

from rag_assistant import HybridRAGIndex, MiniLMEmbedder, RAGAgent  # noqa: E402
from rag_assistant.index import embedding_text  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()

    chunks, questions = build(load_squad("dev"), args.sample, args.seed, load_squad("train"))
    embedder = MiniLMEmbedder()
    index = HybridRAGIndex(
        chunks, embedder=embedder, embeddings=cached_embeddings(embedder, [embedding_text(c) for c in chunks])
    )
    probe = RAGAgent(index)
    pos, neg = [], []
    for q in questions:
        hits = index.search(q["question"], role=q["role"], top_k=1)
        if hits and hits[0][0].chunk_id == q["gold"]:
            g = probe.grade(q["question"], hits[0][0])
            pos.append((g.coverage, g.dense_similarity or 0.0, g.code_match))
        if q["outsider"]:
            hits = index.search(q["question"], role=q["outsider"], top_k=1)
            if hits:
                g = probe.grade(q["question"], hits[0][0])
                neg.append((g.coverage, g.dense_similarity or 0.0, g.code_match))
    p, n = np.array(pos), np.array(neg)
    print(f"positives {len(p)}, negatives {len(n)}")
    print("| min coverage | min similarity | wrongly refuses answerable | correctly refuses unanswerable |")
    print("|---|---|---|---|")
    for cov in (0.4, 0.5, 0.6, 0.7):
        for sim in (0.4, 0.45, 0.5, 0.55, 0.6):
            accept_p = (p[:, 0] >= cov) | (p[:, 1] >= sim) | (p[:, 2] > 0)
            accept_n = (n[:, 0] >= cov) | (n[:, 1] >= sim) | (n[:, 2] > 0)
            print(f"| {cov} | {sim} | {1 - accept_p.mean():.3f} | {1 - accept_n.mean():.3f} |")


if __name__ == "__main__":
    main()
