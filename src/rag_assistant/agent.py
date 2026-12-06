"""Agentic (corrective) RAG: retrieve, grade, retry with a rewritten query, or abstain.

A single-pass pipeline answers every question from whatever ranks first, even when
nothing relevant exists. The agent adds three decisions, each recorded in a trace:

1. **Grade** the retrieved evidence: is the top chunk actually about the question?
   (exact identifier match, query-term coverage, dense similarity when available, and
   an LLM relevance check when an LLM is configured and the cheap signals disagree)
2. **Correct**: if not, rewrite the query (LLM when configured, otherwise a keyword
   rewrite) and retry with a different retrieval strategy, up to ``max_attempts``.
3. **Abstain** when no attempt finds relevant evidence, instead of answering from an
   unrelated chunk. The abstention message is identical for "nothing exists" and
   "exists but restricted", so it reveals nothing about documents the role can't read.

Only after a passing grade does it generate an answer, and LLM answers must cite
retrieved chunk ids (checked in :func:`answer_from_hits`).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np

from . import llm
from .corpus import DocumentChunk
from .index import NO_ANSWER, Hit, answer_from_hits, embedding_text
from .text import CODE_RE, tokenize


class Retriever(Protocol):
    chunks: list[DocumentChunk]
    embedder: Any

    def search(self, query: str, role: str = ..., top_k: int = ..., mode: str = ...) -> list[Hit]: ...


@dataclass
class Grade:
    relevant: bool
    reason: str
    coverage: float
    dense_similarity: float | None
    code_match: bool


@dataclass
class Step:
    action: str
    detail: str
    ms: float
    data: dict[str, Any] = field(default_factory=dict)


GRADE_PROMPT = "Does the passage contain the answer to the question? Reply yes or no.\n\nQuestion: {q}\n\nPassage: {p}"
REWRITE_PROMPT = (
    "Rewrite this question as a short keyword search query for an internal knowledge base. "
    "Keep identifiers and error codes exactly. Reply with the query only.\n\nQuestion: {q}"
)


class RAGAgent:
    """Corrective RAG agent.

    Default thresholds were calibrated on SQuAD with ``benchmarks/calibrate_agent.py``
    (see ``results/agent_calibration.md``): about 2% of answerable SQuAD questions wrongly
    refused, while short paraphrased policy questions in the golden set still get answered.
    """

    def __init__(
        self,
        retriever: Retriever,
        min_coverage: float = 0.5,
        min_dense_similarity: float = 0.5,
        max_attempts: int = 2,
    ) -> None:
        self.retriever = retriever
        self.min_coverage = min_coverage
        self.min_dense_similarity = min_dense_similarity
        self.max_attempts = max_attempts

    # ------------------------------------------------------------------ grading
    def grade(self, query: str, chunk: DocumentChunk) -> Grade:
        q_terms = set(tokenize(query))
        c_terms = set(tokenize(chunk.title + " " + chunk.text))
        coverage = len(q_terms & c_terms) / len(q_terms) if q_terms else 0.0
        codes = {c.lower() for c in CODE_RE.findall(query)}
        code_match = bool(codes) and any(code in chunk.text.lower() for code in codes)
        dense = None
        if getattr(self.retriever, "embedder", None) is not None:
            vecs = np.asarray(self.retriever.embedder([query, embedding_text(chunk)]), dtype=np.float32)
            dense = float(vecs[0] @ vecs[1])
        if code_match:
            return Grade(True, "exact identifier match", coverage, dense, code_match)
        if coverage >= self.min_coverage:
            return Grade(True, f"query-term coverage {coverage:.2f}", coverage, dense, code_match)
        if dense is not None and dense >= self.min_dense_similarity:
            return Grade(True, f"semantic similarity {dense:.2f}", coverage, dense, code_match)
        if llm.load_config() is not None:  # cheap signals failed: ask the LLM to judge relevance
            verdict = llm.complete(GRADE_PROMPT.format(q=query, p=chunk.text), max_tokens=3)
            if verdict and verdict.strip().lower().startswith("yes"):
                return Grade(True, "LLM judged the passage relevant", coverage, dense, code_match)
        detail = f"coverage {coverage:.2f}" + (f", similarity {dense:.2f}" if dense is not None else "")
        return Grade(False, f"weak evidence ({detail})", coverage, dense, code_match)

    # ------------------------------------------------------------------ rewriting
    def rewrite(self, query: str) -> tuple[str, str]:
        config = llm.load_config()
        if config is not None:
            rewritten = llm.complete(REWRITE_PROMPT.format(q=query), config)
            if rewritten:
                return rewritten.strip().strip('"'), "llm"
        keywords = " ".join(dict.fromkeys(t for t in query.split() if t.lower().strip("?,.!") not in _QUESTION_WORDS))
        return keywords or query, "keywords"

    # ------------------------------------------------------------------ main loop
    def run(self, query: str, role: str = "public", top_k: int = 3) -> dict[str, Any]:
        t_start = time.perf_counter()
        trace: list[Step] = []
        dense_available = getattr(self.retriever, "embedder", None) is not None
        plan = [("hybrid", query)]
        mode, attempt_query, hits, grade = "hybrid", query, [], None
        for attempt in range(self.max_attempts):
            mode, attempt_query = plan[attempt] if attempt < len(plan) else plan[-1]
            t0 = time.perf_counter()
            hits = self.retriever.search(attempt_query, role=role, top_k=top_k, mode=mode)
            trace.append(
                Step(
                    "retrieve",
                    f"{mode} search for '{attempt_query}'",
                    _ms(t0),
                    {"mode": mode, "query": attempt_query, "hits": [c.chunk_id for c, _ in hits]},
                )
            )
            if not hits:
                grade = Grade(False, "no authorised chunk matched", 0.0, None, False)
            else:
                t0 = time.perf_counter()
                grade = self.grade(query, hits[0][0])
                trace.append(Step("grade", grade.reason, _ms(t0), {"relevant": grade.relevant, **asdict(grade)}))
            if grade.relevant:
                break
            if attempt + 1 < self.max_attempts:
                t0 = time.perf_counter()
                new_query, how = self.rewrite(query)
                next_mode = "vector" if dense_available else "bm25"
                plan.append((next_mode, new_query))
                trace.append(Step("rewrite", f"{how} rewrite, next: {next_mode} search", _ms(t0), {"query": new_query}))

        if grade is None or not grade.relevant:
            trace.append(Step("abstain", "no relevant authorised evidence after retries", 0.0))
            return {
                "answer": NO_ANSWER,
                "citations": [],
                "role": role,
                "status": "abstained",
                "generator": "none",
                "trace": [asdict(s) for s in trace],
                "latency_ms": _ms(t_start),
            }
        t0 = time.perf_counter()
        result = answer_from_hits(query, hits, role, mode, 0.0)
        trace.append(Step("answer", f"{result['generator']} answer citing {hits[0][0].chunk_id}", _ms(t0)))
        return {**result, "status": "answered", "trace": [asdict(s) for s in trace], "latency_ms": _ms(t_start)}


_QUESTION_WORDS = {
    "what", "which", "who", "whom", "how", "when", "where", "why", "is", "are", "do", "does", "did",
    "can", "could", "should", "would", "the", "a", "an", "to", "of", "for", "my", "i", "we", "our",
}  # fmt: skip


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)
