"""Dense text embedders for the vector leg.

The default dense model is ``all-MiniLM-L6-v2`` (384-dim sentence-transformers model,
Apache-2.0), run through ONNX Runtime so it needs no PyTorch. The ONNX export is
downloaded once (~80 MB) from Chroma's public model bucket, checked against a pinned
SHA-256, and cached in ``~/.cache/rag-assistant``.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

Embedder = Callable[[list[str]], Any]
"""Maps a batch of texts to an (n, dim) array of L2-normalised embeddings."""

MINILM_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MINILM_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
CACHE_DIR = Path(os.getenv("RAG_CACHE_DIR", Path.home() / ".cache" / "rag-assistant"))


def _download_minilm(cache_dir: Path = CACHE_DIR) -> Path:
    model_dir = cache_dir / "onnx"
    if (model_dir / "model.onnx").exists():
        return model_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "minilm.tar.gz"
    urllib.request.urlretrieve(MINILM_URL, archive)  # noqa: S310 - fixed https URL
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != MINILM_SHA256:
        archive.unlink()
        raise RuntimeError(f"MiniLM archive checksum mismatch: {digest}")
    with tarfile.open(archive) as tar:
        tar.extractall(cache_dir, filter="data")
    return model_dir


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 sentence embeddings with ONNX Runtime (mean pooling + L2 norm)."""

    dim = 384

    def __init__(self, model_dir: Path | None = None, max_length: int = 256, batch_size: int = 64) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = model_dir or _download_minilm()
        self._np = np
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}
        self.batch_size = batch_size

    def __call__(self, texts: list[str]) -> Any:
        np = self._np
        out = []
        for start in range(0, len(texts), self.batch_size):
            batch = self._tokenizer.encode_batch(texts[start : start + self.batch_size])
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, feeds)[0]
            summed = (hidden * mask[..., None]).sum(axis=1)
            pooled = summed / np.clip(mask.sum(axis=1, keepdims=True), 1e-9, None)
            out.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
        return np.vstack(out) if out else np.zeros((0, self.dim), dtype=np.float32)


def load_sentence_transformer(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Embedder:
    """Any sentence-transformers model (needs ``pip install -e '.[st]'`` and PyTorch)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> Any:
        return model.encode(texts, normalize_embeddings=True)

    return embed


def embedder_from_env() -> Embedder | None:
    """``RAG_EMBEDDER``: ``minilm`` (ONNX), ``sentence-transformers`` or ``tfidf`` (no dense leg)."""
    choice = os.getenv("RAG_EMBEDDER", "tfidf").lower()
    if choice == "minilm":
        return MiniLMEmbedder()
    if choice == "sentence-transformers":
        return load_sentence_transformer(os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    return None


def as_rows(vectors: Any) -> Sequence[Sequence[float]]:
    """Accept numpy arrays or nested lists from any embedder."""
    return vectors.tolist() if hasattr(vectors, "tolist") else vectors
