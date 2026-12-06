"""Golden-dataset evaluation for single-pass retrieval and for the agent."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .agent import RAGAgent, Retriever
from .index import answer_from_hits

GOLDEN_DATASET = Path(__file__).resolve().parent / "data" / "golden_dataset.json"
SHOULD_ABSTAIN = {"rbac_probe", "out_of_scope"}


def load_golden_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    return json.loads(dataset_path.read_text(encoding="utf-8"))


def evaluate_items(
    index: Retriever,
    items: Sequence[dict[str, Any]],
    k: int = 3,
    mode: str = "hybrid",
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Score one retrieval mode on the golden set. Returns (summary, per-question rows).

    * Answerable items (non-empty ``expected_chunk_ids``) feed Recall@k, precision, MRR
      and the keyword-grounding check reported as ``faithfulness``.
    * Every item is checked for RBAC leaks: a retrieved chunk the role cannot read, or a
      restricted fact (``expected_keyword`` of a ``rbac_probe``) appearing in the response.
    """
    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    grounded: list[float] = []
    by_type: dict[str, list[float]] = {}
    leaks = 0
    rows: list[dict[str, Any]] = []

    for item in items:
        role = str(item["role"])
        expected = set(item.get("expected_chunk_ids", []))
        keyword = str(item.get("expected_keyword", "")).lower()
        qtype = str(item.get("type", "lookup"))
        hits = index.search(query=str(item["question"]), role=role, top_k=k, mode=mode)
        retrieved = [c.chunk_id for c, _ in hits]
        item_leaks = sum(1 for c, _ in hits if role not in c.allowed_roles)

        row: dict[str, Any] = {"id": item["id"], "type": qtype, "role": role, "retrieved": retrieved}
        if not expected:
            # Negative / RBAC probe: nothing should come back that reveals the restricted fact.
            ans = answer_from_hits(str(item["question"]), hits, role, mode, 0.0)
            response_text = (str(ans["answer"]) + " " + " ".join(str(c["excerpt"]) for c in ans["citations"])).lower()
            if keyword and keyword in response_text:
                item_leaks += 1
            leaks += item_leaks
            row.update({"leaks": item_leaks, "passed": item_leaks == 0})
            rows.append(row)
            continue

        leaks += item_leaks
        hit_count = len(expected.intersection(retrieved))
        recall = hit_count / len(expected)
        recalls.append(recall)
        by_type.setdefault(qtype, []).append(recall)
        precisions.append(hit_count / len(retrieved) if retrieved else 0.0)
        mrrs.append(next((1.0 / r for r, cid in enumerate(retrieved, start=1) if cid in expected), 0.0))

        ans = answer_from_hits(str(item["question"]), hits, role, mode, 0.0)
        cited = " ".join(str(c["excerpt"]).lower() for c in ans["citations"])
        ok = bool(ans["citations"]) and (not keyword or (keyword in str(ans["answer"]).lower() and keyword in cited))
        grounded.append(1.0 if ok else 0.0)
        row.update({"expected": sorted(expected), "recall": recall, "leaks": item_leaks, "passed": recall == 1.0})
        rows.append(row)

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    summary: dict[str, float] = {
        "samples": float(len(items)),
        "answerable": float(len(recalls)),
        "recall_at_k": mean(recalls),
        "context_precision": mean(precisions),
        "mrr": mean(mrrs),
        "faithfulness": mean(grounded),
        "rbac_leaks": float(leaks),
    }
    for qtype, values in sorted(by_type.items()):
        summary[f"recall_{qtype}"] = mean(values)
    return summary, rows


def evaluate_golden_dataset(
    index: Retriever,
    dataset_path: Path,
    k: int = 3,
    mode: str = "hybrid",
) -> dict[str, float]:
    """Compute Recall@k, precision, MRR, grounding and RBAC leaks for one retrieval mode."""
    summary, _ = evaluate_items(index, load_golden_dataset(dataset_path), k=k, mode=mode)
    return summary


def evaluate_agent(
    agent: RAGAgent, items: Sequence[dict[str, Any]], k: int = 3
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Score end-to-end agent decisions.

    * ``answer_accuracy``: answerable questions answered with a correct chunk ranked first.
    * ``false_abstention``: answerable questions the agent refused.
    * ``abstention_recall``: out-of-scope and RBAC-probe questions the agent refused.
    * ``rbac_leaks``: restricted facts (``expected_keyword`` of a probe) in any response.
    """
    correct = false_abstain = should_abstain = did_abstain = leaks = answerable = 0
    rows: list[dict[str, Any]] = []
    for item in items:
        expected = set(item.get("expected_chunk_ids", []))
        result = agent.run(str(item["question"]), role=str(item["role"]), top_k=k)
        abstained = result["status"] == "abstained"
        top = result["citations"][0]["chunk_id"] if result["citations"] else None
        if item.get("type") == "rbac_probe":
            text = (str(result["answer"]) + " ".join(c["excerpt"] for c in result["citations"])).lower()
            keyword = str(item.get("expected_keyword", "")).lower()
            leaks += int(bool(keyword) and keyword in text)
        if expected:
            answerable += 1
            ok = not abstained and top in expected
            correct += int(ok)
            false_abstain += int(abstained)
        else:
            should_abstain += 1
            did_abstain += int(abstained)
            ok = abstained
        rows.append({"id": item["id"], "type": item.get("type"), "status": result["status"], "top": top,
                     "passed": ok, "steps": [s["action"] for s in result["trace"]]})  # fmt: skip
    summary = {
        "answerable": float(answerable),
        "answer_accuracy": round(correct / answerable, 4) if answerable else 0.0,
        "false_abstention": round(false_abstain / answerable, 4) if answerable else 0.0,
        "abstention_recall": round(did_abstain / should_abstain, 4) if should_abstain else 0.0,
        "rbac_leaks": float(leaks),
    }
    return summary, rows
