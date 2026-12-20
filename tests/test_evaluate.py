import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eval.evaluate import (
    EvalCase,
    compare_chunk_presets,
    evaluate_retriever,
    format_markdown_table,
    load_eval_cases,
    load_pages_from_paths,
    serialize_reports,
)
from src.chunker import TextChunk
from src.parser import PageDocument
from src.retriever import VectorStore


class _DictEmbedder:
    """Deterministic embedder mapping exact strings to configured vectors."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self._vectors[text] for text in texts], dtype=np.float32)


class _KeywordBinaryEmbedder:
    def __init__(self, keyword: str) -> None:
        self._keyword = keyword.lower()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = [
            [1.0, 0.0] if self._keyword in text.lower() else [0.0, 1.0]
            for text in texts
        ]
        return np.asarray(rows, dtype=np.float32)


def _chunk(source: str, page: int, text: str) -> TextChunk:
    return TextChunk(
        chunk_id=f"{source}:p{page}:c0",
        source_file=source,
        page_number=page,
        chunk_index=0,
        text=text,
    )


class TestEvaluateModule(unittest.TestCase):
    def test_repo_test_set_schema_is_valid(self) -> None:
        cases = load_eval_cases("eval/test_set.json")

        self.assertEqual(len(cases), 20)
        self.assertEqual(sum(1 for c in cases if c.answerable), 16)
        self.assertEqual(sum(1 for c in cases if not c.answerable), 4)

    def test_evaluate_retriever_metrics_and_refusal_accuracy(self) -> None:
        embedder = _DictEmbedder(
            {
                "d1": [1.0, 0.0, 0.0],
                "d2": [0.9, 0.1, 0.0],
                "d3": [0.8, 0.2, 0.0],
                "target_r4": [0.6, 0.8, 0.0],
                "target_r1": [0.0, 1.0, 0.0],
                "q_r1": [0.0, 1.0, 0.0],
                "q_r4": [1.0, 0.0, 0.0],
                "q_miss": [0.0, 0.0, 1.0],
                "q_refuse_ok": [0.0, 0.0, 1.0],
                "q_refuse_fail": [1.0, 0.0, 0.0],
            }
        )
        store = VectorStore(embedder=embedder)
        store.add_chunks(
            [
                _chunk("guide.pdf", 1, "d1"),
                _chunk("guide.pdf", 2, "d2"),
                _chunk("guide.pdf", 3, "d3"),
                _chunk("guide.pdf", 4, "target_r4"),
                _chunk("guide.pdf", 5, "target_r1"),
            ]
        )

        cases = [
            EvalCase("c1", "q_r1", True, "guide.pdf", (5,), "ans1"),
            EvalCase("c2", "q_r4", True, "guide.pdf", (4,), "ans2"),
            EvalCase("c3", "q_miss", True, "guide.pdf", (9,), "ans3"),
            EvalCase("c4", "q_refuse_ok", False, None, (), "I don't know."),
            EvalCase("c5", "q_refuse_fail", False, None, (), "I don't know."),
        ]

        report = evaluate_retriever(store, cases, preset="medium", top_k=5, min_score=0.25)

        self.assertEqual(report.total_cases, 5)
        self.assertEqual(report.answerable_cases, 3)
        self.assertEqual(report.unanswerable_cases, 2)
        self.assertAlmostEqual(report.hit_rate_at_3 or 0.0, 0.3333, places=4)
        self.assertAlmostEqual(report.hit_rate_at_5 or 0.0, 0.6667, places=4)
        self.assertAlmostEqual(report.mrr or 0.0, 0.4167, places=4)
        self.assertAlmostEqual(report.refusal_accuracy or 0.0, 0.5, places=4)
        self.assertGreaterEqual(report.avg_latency_ms, 0.0)
        self.assertEqual(report.case_results[1].first_hit_rank, 4)
        self.assertFalse(report.case_results[1].hit_at_3)
        self.assertTrue(report.case_results[1].hit_at_5)
        self.assertTrue(report.case_results[3].refusal_correct)
        self.assertFalse(report.case_results[4].refusal_correct)

    def test_compare_chunk_presets_and_markdown_table(self) -> None:
        pages = [
            PageDocument("doc.pdf", 1, " ".join(["filler"] * 350)),
            PageDocument("doc.pdf", 2, " ".join(["targetword"] * 50 + ["filler"] * 100)),
        ]
        cases = [
            EvalCase("c1", "targetword", True, "doc.pdf", (2,), "found"),
        ]

        reports = compare_chunk_presets(
            pages=pages,
            cases=cases,
            embedder=_KeywordBinaryEmbedder("targetword"),
            min_score=0.5,
        )

        self.assertEqual([r.preset for r in reports], ["small", "medium", "large"])
        self.assertEqual([r.chunk_count for r in reports], [3, 2, 2])
        self.assertTrue(all(r.hit_rate_at_3 == 1.0 for r in reports))
        self.assertTrue(all(r.mrr == 1.0 for r in reports))
        self.assertTrue(all(r.refusal_accuracy is None for r in reports))

        table = format_markdown_table(reports)
        self.assertIn("| `small` | 300 | 50 | 3 | 100.0% | 100.0% | 1.0000 | — |", table)

        payload = serialize_reports(reports, min_score=0.5, top_k=5)
        self.assertEqual(payload["min_score"], 0.5)
        self.assertEqual(len(payload["presets"]), 3)
        # Confirm JSON serializability
        json.dumps(payload)

    def test_load_eval_cases_rejects_invalid_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                load_eval_cases(tmp_path / "missing.json")

            invalid_cases = [
                (
                    "dup.json",
                    [
                        {
                            "id": "q1",
                            "question": "A?",
                            "answerable": False,
                            "expected_source": None,
                            "expected_pages": [],
                        },
                        {
                            "id": "q1",
                            "question": "B?",
                            "answerable": False,
                            "expected_source": None,
                            "expected_pages": [],
                        },
                    ],
                ),
                (
                    "no_pages.json",
                    [
                        {
                            "id": "q1",
                            "question": "A?",
                            "answerable": True,
                            "expected_source": "a.pdf",
                            "expected_pages": [],
                        }
                    ],
                ),
                (
                    "bool_page.json",
                    [
                        {
                            "id": "q1",
                            "question": "A?",
                            "answerable": True,
                            "expected_source": "a.pdf",
                            "expected_pages": [True],
                        }
                    ],
                ),
            ]
            for filename, data in invalid_cases:
                target = tmp_path / filename
                target.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_eval_cases(target)

    def test_evaluator_and_loader_edge_errors(self) -> None:
        store = VectorStore(embedder=_KeywordBinaryEmbedder("alpha"))
        case = EvalCase("c1", "alpha", True, "a.pdf", (1,), "ans")

        with self.assertRaises(ValueError):
            evaluate_retriever(store, [])
        with self.assertRaises(ValueError):
            evaluate_retriever(store, [case], top_k=3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            empty_dir = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                load_pages_from_paths(pdf_dir=empty_dir / "nope")
            with self.assertRaises(ValueError):
                load_pages_from_paths(pdf_dir=empty_dir)


if __name__ == "__main__":
    unittest.main()