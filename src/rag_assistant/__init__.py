"""RBAC hybrid RAG assistant: pre-retrieval access control, BM25 + dense fusion, agentic answering."""

from .agent import RAGAgent
from .corpus import DocumentChunk, default_corpus
from .embeddings import Embedder, MiniLMEmbedder, embedder_from_env, load_sentence_transformer
from .evaluation import GOLDEN_DATASET, evaluate_agent, evaluate_golden_dataset, evaluate_items, load_golden_dataset
from .index import NO_ANSWER, RETRIEVAL_MODES, HybridRAGIndex, answer_from_hits
from .text import chunk_text, clean_messy_text, stem, tokenize

__all__ = [
    "GOLDEN_DATASET", "NO_ANSWER", "RETRIEVAL_MODES", "DocumentChunk", "Embedder", "HybridRAGIndex",
    "MiniLMEmbedder", "RAGAgent", "answer_from_hits", "chunk_text", "clean_messy_text", "default_corpus",
    "embedder_from_env", "evaluate_agent", "evaluate_golden_dataset", "evaluate_items", "load_golden_dataset",
    "load_sentence_transformer", "stem", "tokenize",
]  # fmt: skip
