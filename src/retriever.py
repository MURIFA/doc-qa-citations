from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Protocol

import numpy as np

from src.chunker import TextChunk


class Embedder(Protocol):
    """Minimal interface for text embedding providers."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return a 2D float matrix of shape (len(texts), embedding_dim)."""
        ...


class SentenceTransformerEmbedder:
    """Local CPU-friendly embedding adapter backed by sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0.")
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for local neural embeddings. "
                    "Install it with: pip install sentence-transformers"
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("texts must not be empty.")
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


@dataclass(frozen=True)
class RetrievedChunk:
    """A ranked chunk paired with its cosine similarity score."""

    chunk: TextChunk
    score: float


@dataclass(frozen=True)
class RetrievalOutcome:
    """Structured retrieval response with confidence gate and latency metrics."""

    query: str
    results: list[RetrievedChunk]
    top_score: float | None
    min_score: float
    latency_ms: float

    @property
    def has_sufficient_evidence(self) -> bool:
        return len(self.results) > 0


def _validate_and_normalize(matrix: np.ndarray, expected_rows: int) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape {arr.shape}.")
    if arr.shape[0] != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} embedding rows, got {arr.shape[0]}."
        )
    if arr.shape[1] == 0:
        raise ValueError("Embedding dimension must be greater than 0.")
    if not np.isfinite(arr).all():
        raise ValueError("Embedding matrix contains NaN or infinite values.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Embedding vectors must have non-zero norm.")
    return arr / norms


class VectorStore:
    """Local exact cosine-similarity vector store with score-threshold gating."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._chunks: list[TextChunk] = []
        self._embeddings: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def dimension(self) -> int | None:
        if self._embeddings is None:
            return None
        return int(self._embeddings.shape[1])

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """Embed and append TextChunk objects to the store."""
        if not chunks:
            return 0

        raw_matrix = self._embedder.embed_texts([chunk.text for chunk in chunks])
        normalized = _validate_and_normalize(raw_matrix, expected_rows=len(chunks))

        if self._embeddings is None:
            self._embeddings = normalized
        else:
            if normalized.shape[1] != self._embeddings.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._embeddings.shape[1]}, "
                    f"got {normalized.shape[1]}."
                )
            self._embeddings = np.vstack([self._embeddings, normalized])

        self._chunks.extend(chunks)
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.25,
    ) -> RetrievalOutcome:
        """Retrieve top-k chunks passing the cosine similarity threshold."""
        if not query or not query.strip():
            raise ValueError("query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        if not (-1.0 <= min_score <= 1.0):
            raise ValueError("min_score must be between -1.0 and 1.0.")

        start = time.perf_counter()
        if self._embeddings is None or not self._chunks:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
            return RetrievalOutcome(
                query=query,
                results=[],
                top_score=None,
                min_score=min_score,
                latency_ms=elapsed_ms,
            )

        raw_query = self._embedder.embed_texts([query])
        query_matrix = _validate_and_normalize(raw_query, expected_rows=1)
        if query_matrix.shape[1] != self._embeddings.shape[1]:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self._embeddings.shape[1]}, "
                f"got {query_matrix.shape[1]}."
            )

        query_vec = query_matrix[0]
        scores = np.clip(self._embeddings @ query_vec, -1.0, 1.0)
        k = min(top_k, len(self._chunks))
        ranked_indices = np.argsort(scores)[::-1][:k]

        top_score = float(scores[ranked_indices[0]])
        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score >= min_score:
                results.append(
                    RetrievedChunk(chunk=self._chunks[int(idx)], score=round(score, 6))
                )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
        return RetrievalOutcome(
            query=query,
            results=results,
            top_score=round(top_score, 6),
            min_score=min_score,
            latency_ms=elapsed_ms,
        )

    def save(self, index_dir: str | Path) -> Path:
        """Persist normalized embeddings and chunk metadata safely without pickle."""
        if self._embeddings is None or not self._chunks:
            raise ValueError("Cannot save an empty VectorStore.")

        directory = Path(index_dir)
        directory.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            directory / "vectors.npz",
            embeddings=self._embeddings,
        )
        payload = {
            "dimension": self.dimension,
            "count": len(self._chunks),
            "chunks": [asdict(chunk) for chunk in self._chunks],
        }
        (directory / "metadata.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return directory

    @classmethod
    def load(cls, index_dir: str | Path, embedder: Embedder) -> VectorStore:
        """Load a persisted VectorStore index and verify integrity."""
        directory = Path(index_dir)
        vectors_path = directory / "vectors.npz"
        metadata_path = directory / "metadata.json"

        if not vectors_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Index files not found in '{directory}'. "
                "Expected vectors.npz and metadata.json."
            )

        with np.load(vectors_path, allow_pickle=False) as archive:
            if "embeddings" not in archive:
                raise ValueError("Invalid vectors.npz: missing 'embeddings' array.")
            embeddings = archive["embeddings"]

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        raw_chunks = metadata.get("chunks")
        if not isinstance(raw_chunks, list) or not raw_chunks:
            raise ValueError(
                "Invalid metadata.json: 'chunks' must be a non-empty list."
            )

        chunks = [TextChunk(**entry) for entry in raw_chunks]
        normalized = _validate_and_normalize(embeddings, expected_rows=len(chunks))

        expected_dim = metadata.get("dimension")
        if expected_dim is not None and expected_dim != normalized.shape[1]:
            raise ValueError(
                f"Metadata dimension ({expected_dim}) does not match "
                f"vector array dimension ({normalized.shape[1]})."
            )

        store = cls(embedder=embedder)
        store._chunks = chunks
        store._embeddings = normalized
        return store