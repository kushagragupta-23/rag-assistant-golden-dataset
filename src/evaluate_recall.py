"""Run Recall@k comparison before (vector-only) vs after (hybrid BM25 + RRF)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from rag_engine import HybridRAGIndex, default_corpus, evaluate_golden_dataset


def run_comparison(k: int = 3) -> dict[str, dict[str, float]]:
    """Run baseline vector-only vs hybrid BM25+RRF evaluation on the golden dataset."""
    index = HybridRAGIndex(default_corpus())
    dataset_path = PROJECT_DIR / "golden_dataset.json"
    baseline = evaluate_golden_dataset(index, dataset_path, k=k, mode="vector")
    improved = evaluate_golden_dataset(index, dataset_path, k=k, mode="hybrid")
    return {
        "before_vector_only": baseline,
        "after_hybrid_rrf": improved,
    }


if __name__ == "__main__":
    results = {
        "recall_at_1": run_comparison(k=1),
        "recall_at_3": run_comparison(k=3),
    }
    print(json.dumps(results, indent=2))
