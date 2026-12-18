from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.chunker import TextChunk
from src.retriever import VectorStore


class _KeywordEmbedder:
    """Deterministic local embedder strictly for fast offline unit testing."""

    _TOPICS = (
        ("retrieval", "vector", "citation"),
        ("chunk", "overlap", "window"),
        ("cooking", "recipe", "pasta"),
    )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in texts:
            tokens = set(text.lower().split())
            vec = [
                float(sum(1 for kw in group if kw in tokens))
                for group in self._TOPICS
            ]
            fallback = 1.0 if sum(vec) == 0.0 else 0.0
            vec.append(fallback)
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


class _ZeroEmbedder:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), 3), dtype=np.float32)


class _ConstantEmbedder:
    def __init__(self, dim: int) -> None:
        self._dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), self._dim), dtype=np.float32)


def _make_chunk(source: str, page: int, text: str, idx: int = 0) -> TextChunk:
    return TextChunk(
        chunk_id=f"{source}:p{page}:c{idx}",
        source_file=source,
        page_number=page,
        chunk_index=idx,
        text=text,
    )


class TestVectorStore(unittest.TestCase):
    def test_add_and_search_ranks_by_cosine_similarity(self) -> None:
        store = VectorStore(embedder=_KeywordEmbedder())
        store.add_chunks(
            [
                _make_chunk("a.pdf", 1, "retrieval vector citation"),
                _make_chunk("b.pdf", 2, "chunk overlap window"),
                _make_chunk("c.pdf", 3, "cooking recipe pasta"),
                _make_chunk("d.pdf", 4, "retrieval chunk"),
            ]
        )

        outcome = store.search("retrieval", top_k=3, min_score=0.5)

        self.assertTrue(outcome.has_sufficient_evidence)
        self.assertEqual(len(outcome.results), 2)
        self.assertEqual(outcome.results[0].chunk.chunk_id, "a.pdf:p1:c0")
        self.assertAlmostEqual(outcome.results[0].score, 1.0, places=5)
        self.assertEqual(outcome.results[1].chunk.chunk_id, "d.pdf:p4:c0")
        self.assertGreater(outcome.results[0].score, outcome.results[1].score)
        self.assertGreaterEqual(outcome.latency_ms, 0.0)

    def test_score_threshold_gate_triggers_refusal(self) -> None:
        store = VectorStore(embedder=_KeywordEmbedder())
        store.add_chunks(
            [
                _make_chunk("a.pdf", 1, "retrieval vector citation"),
                _make_chunk("b.pdf", 2, "chunk overlap window"),
            ]
        )

        outcome = store.search("quantum astronomy", top_k=2, min_score=0.5)

        self.assertFalse(outcome.has_sufficient_evidence)
        self.assertEqual(outcome.results, [])
        self.assertAlmostEqual(outcome.top_score or 0.0, 0.0, places=5)

    def test_search_on_empty_store_returns_empty_outcome(self) -> None:
        store = VectorStore(embedder=_KeywordEmbedder())

        outcome = store.search("retrieval", top_k=3, min_score=0.2)

        self.assertFalse(outcome.has_sufficient_evidence)
        self.assertEqual(outcome.results, [])
        self.assertIsNone(outcome.top_score)

    def test_save_and_load_round_trip(self) -> None:
        store = VectorStore(embedder=_KeywordEmbedder())
        store.add_chunks(
            [
                _make_chunk("a.pdf", 1, "retrieval vector citation"),
                _make_chunk("b.pdf", 2, "chunk overlap window"),
                _make_chunk("c.pdf", 3, "cooking recipe pasta"),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            index_path = Path(tmp_dir) / "doccite_index"
            store.save(index_path)

            self.assertTrue((index_path / "vectors.npz").is_file())
            self.assertTrue((index_path / "metadata.json").is_file())

            reloaded = VectorStore.load(index_path, embedder=_KeywordEmbedder())
            self.assertEqual(len(reloaded), 3)
            self.assertEqual(reloaded.dimension, 4)

            outcome = reloaded.search("chunk overlap", top_k=2, min_score=0.5)
            self.assertTrue(outcome.has_sufficient_evidence)
            self.assertEqual(outcome.results[0].chunk.chunk_id, "b.pdf:p2:c0")
            self.assertAlmostEqual(outcome.results[0].score, 1.0, places=5)

    def test_persistence_errors_on_empty_save_and_missing_dir(self) -> None:
        empty_store = VectorStore(embedder=_KeywordEmbedder())
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(ValueError):
                empty_store.save(Path(tmp_dir) / "empty")
            with self.assertRaises(FileNotFoundError):
                VectorStore.load(
                    Path(tmp_dir) / "missing",
                    embedder=_KeywordEmbedder(),
                )

    def test_zero_norm_and_dimension_mismatch_raise_value_error(self) -> None:
        zero_store = VectorStore(embedder=_ZeroEmbedder())
        with self.assertRaises(ValueError):
            zero_store.add_chunks([_make_chunk("z.pdf", 1, "text")])

        store = VectorStore(embedder=_KeywordEmbedder())
        store.add_chunks([_make_chunk("a.pdf", 1, "retrieval vector")])
        store._embedder = _ConstantEmbedder(dim=2)
        with self.assertRaises(ValueError):
            store.add_chunks([_make_chunk("b.pdf", 2, "chunk overlap")])
        with self.assertRaises(ValueError):
            store.search("retrieval")

    def test_invalid_search_parameters_raise_value_error(self) -> None:
        store = VectorStore(embedder=_KeywordEmbedder())
        with self.assertRaises(ValueError):
            store.search("   ")
        with self.assertRaises(ValueError):
            store.search("retrieval", top_k=0)
        with self.assertRaises(ValueError):
            store.search("retrieval", min_score=1.5)


if __name__ == "__main__":
    unittest.main()