"""Streamlit demo for the RBAC Hybrid RAG Assistant.

Runs the same retriever and evaluation as the FastAPI service, in one process, so it can
be hosted for free on Streamlit Community Cloud:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

from rag_assistant import (  # noqa: E402
    GOLDEN_DATASET,
    RETRIEVAL_MODES,
    HybridRAGIndex,
    MiniLMEmbedder,
    RAGAgent,
    default_corpus,
    evaluate_agent,
    evaluate_items,
    load_golden_dataset,
)

DATASET = GOLDEN_DATASET
EXAMPLES = {
    "Engineer asks about an error code": (
        "How should the ingestion worker handle ERR-QD-408 in Qdrant?",
        "engineering",
    ),
    "Public user probes a finance secret": ("What is FIN-Q4-ACC-99 and who signs it off?", "public"),
    "Finance asks the same question": ("What is FIN-Q4-ACC-99 and who signs it off?", "finance"),
    "Different wording than the document": ("Who has to approve a refund of $120?", "public"),
    "No shared words": ("My login stopped working, how do I get back into my account?", "public"),
}
MODE_LABELS = {"hybrid": "Hybrid (BM25 + vector, RRF)", "bm25": "BM25 only", "vector": "Vector only"}

st.set_page_config(page_title="RBAC Hybrid RAG Assistant", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading the MiniLM embedding model (first run downloads ~80 MB)...")
def get_index(dense: bool) -> HybridRAGIndex:
    return HybridRAGIndex(default_corpus(), embedder=MiniLMEmbedder() if dense else None)


@st.cache_data
def run_eval(k: int, dense: bool) -> dict[str, tuple[dict[str, float], list[dict[str, object]]]]:
    items = load_golden_dataset(DATASET)
    return {mode: evaluate_items(get_index(dense), items, k=k, mode=mode) for mode in RETRIEVAL_MODES}


@st.cache_data
def run_agent_eval(dense: bool) -> tuple[dict[str, float], list[dict[str, object]]]:
    return evaluate_agent(RAGAgent(get_index(dense)), load_golden_dataset(DATASET))


with st.sidebar:
    st.header("Settings")
    dense = st.toggle("Dense embeddings (all-MiniLM-L6-v2)", value=True)
    st.caption("Off: the vector leg uses TF-IDF, so both legs are keyword-based.")
    try:
        index = get_index(dense)
    except Exception as exc:  # model download blocked: degrade gracefully
        st.warning(f"Dense model unavailable ({exc}); using TF-IDF.")
        dense = False
        index = get_index(False)
    st.metric("Vector leg", "dense (MiniLM)" if dense else "TF-IDF")
    st.metric("Indexed chunks", len(index.chunks))
st.title("🔎 RBAC Hybrid RAG Assistant")
st.caption(
    "Each user only gets answers from documents their role may read. Retrieval fuses BM25 and vector "
    "rankings with Reciprocal Rank Fusion, and an agent checks the evidence before answering. "
    "A 31-question golden set and a SQuAD benchmark measure quality and leaks."
)

ask_tab, agent_tab, eval_tab, corpus_tab = st.tabs(
    ["Ask a question", "Agent (step by step)", "Golden evaluation", "Documents and roles"]
)

with ask_tab:
    if "question" not in st.session_state:
        st.session_state.question, st.session_state.role = next(iter(EXAMPLES.values()))
    st.write("**Try an example:**")
    cols = st.columns(len(EXAMPLES))
    for col, (label, (question, role)) in zip(cols, EXAMPLES.items(), strict=True):
        if col.button(label, width="stretch"):
            st.session_state.question, st.session_state.role = question, role

    left, right = st.columns([2, 1])
    question = left.text_input("Question", key="question")
    role = right.selectbox("Caller role", ["public", "engineering", "finance"], key="role")
    c1, c2 = st.columns(2)
    mode = c1.selectbox("Retriever", RETRIEVAL_MODES[::-1], format_func=MODE_LABELS.get)
    top_k = c2.slider("Chunks to retrieve (top-k)", 1, 5, 3)

    result = index.answer(question, role=role, top_k=top_k, mode=mode)
    if result["citations"]:
        st.success(f"Answer from {len(result['citations'])} authorised chunk(s) in {result['retrieval_ms']} ms")
        st.markdown(f"> {result['answer']}")
        st.write("**Citations**")
        for c in result["citations"]:
            with st.container(border=True):
                st.markdown(f"**{c['title']}** · `{c['chunk_id']}` · score {c['score']}")
                st.write(c["excerpt"])
    else:
        st.error("Nothing returned: no document this role may read matches the question.")
        st.caption(
            "Restricted chunks are removed before ranking, so they can never be scored, cited or sent to an LLM."
        )

with eval_tab:
    k = st.radio("Evaluate at k =", [1, 3, 5], horizontal=True)
    results = run_eval(k, dense)
    keys = [
        "recall_at_k",
        "mrr",
        "context_precision",
        "recall_exact_code",
        "recall_lookup",
        "recall_paraphrase",
        "rbac_leaks",
    ]
    table = {MODE_LABELS[m]: {key: results[m][0].get(key, 0.0) for key in keys} for m in RETRIEVAL_MODES}
    st.dataframe(table, width="stretch")
    st.write("**Questions the hybrid retriever misses at this k**")
    misses = [r for r in results["hybrid"][1] if not r["passed"]]
    items = {i["id"]: i for i in load_golden_dataset(DATASET)}
    if not misses:
        st.write("None.")
    for r in misses:
        st.markdown(f"- `{r['id']}` *{items[r['id']]['question']}* → got `{r['retrieved'] or 'nothing'}`")
    st.info(
        "The remaining misses share no words with their answers. Both legs here are lexical; switching the "
        "vector leg to a dense embedding model (RAG_EMBEDDER=sentence-transformers) targets exactly these."
    )

with agent_tab:
    st.write(
        "The agent grades the evidence before answering. If the top chunk is not about the question, it rewrites "
        "the query and searches again; if nothing relevant is found among documents the role may read, it refuses."
    )
    a_left, a_right = st.columns([2, 1])
    a_question = a_left.text_input("Question for the agent", "Who won the 2022 football world cup?")
    a_role = a_right.selectbox("Role", ["public", "engineering", "finance"], key="agent_role")
    run = RAGAgent(index).run(a_question, role=a_role, top_k=3)
    if run["status"] == "answered":
        st.success("Answered")
        st.markdown(f"> {run['answer']}")
    else:
        st.warning("Abstained: " + str(run["answer"]))
    st.write("**Trace**")
    for i, step in enumerate(run["trace"], start=1):
        st.markdown(f"{i}. **{step['action']}**: {step['detail']} · {step['ms']} ms")
    summary, rows = run_agent_eval(dense)
    st.write("**Agent on the golden dataset**")
    st.dataframe([summary], width="stretch", hide_index=True)

with corpus_tab:
    rows = [{"chunk": c.chunk_id, "roles": ", ".join(c.allowed_roles), "text": c.text} for c in index.chunks]
    st.dataframe(rows, width="stretch", hide_index=True)

st.caption(
    "Source: [github.com/kushagragupta-23/rag-assistant-golden-dataset](https://github.com/kushagragupta-23/rag-assistant-golden-dataset)"
)
