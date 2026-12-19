import unittest

import numpy as np

from src.chunker import TextChunk
from src.generator import (
    REFUSAL_MESSAGE,
    CitationGenerator,
    build_user_prompt,
    extract_inline_citations,
    verify_citations,
)
from src.retriever import RetrievalOutcome, RetrievedChunk, VectorStore


class _StubLLM:
    """Deterministic LLM double that records calls for offline testing."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.call_count = 0
        self.last_system_prompt = ""
        self.last_user_prompt = ""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.call_count += 1
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self.response


class _TinyEmbedder:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in texts:
            tokens = set(text.lower().split())
            c = 1.0 if "citation" in tokens else 0.0
            f = 1.0 if "coffee" in tokens else 0.0
            other = 1.0 if (c == 0.0 and f == 0.0) else 0.0
            rows.append([c, f, other])
        return np.asarray(rows, dtype=np.float32)


def _retrieved(source: str, page: int, score: float, text: str, idx: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=TextChunk(
            chunk_id=f"{source}:p{page}:c{idx}",
            source_file=source,
            page_number=page,
            chunk_index=idx,
            text=text,
        ),
        score=score,
    )


class TestCitationGenerator(unittest.TestCase):
    def test_refuses_without_calling_llm_when_evidence_insufficient(self) -> None:
        llm = _StubLLM("Should never be returned [doc.pdf, p. 1].")
        generator = CitationGenerator(llm_client=llm)
        outcome = RetrievalOutcome(
            query="Unrelated question",
            results=[],
            top_score=0.08,
            min_score=0.25,
            latency_ms=1.5,
        )

        result = generator.generate(outcome)

        self.assertEqual(llm.call_count, 0)
        self.assertTrue(result.refused)
        self.assertEqual(result.refusal_reason, "low_retrieval_score")
        self.assertEqual(result.answer, REFUSAL_MESSAGE)
        self.assertEqual(result.citations, [])
        self.assertEqual(result.generation_latency_ms, 0.0)
        self.assertEqual(result.total_latency_ms, 1.5)

    def test_grounded_answer_parses_and_deduplicates_citations(self) -> None:
        chunks = [
            _retrieved("doc_a.pdf", 2, 0.85, "Primary claim evidence.", idx=0),
            _retrieved("doc_a.pdf", 2, 0.60, "Secondary snippet same page.", idx=1),
            _retrieved("doc_b.pdf", 5, 0.72, "Supporting detail.", idx=0),
        ]
        llm = _StubLLM(
            "Fact A [doc_a.pdf, p. 2] repeated [doc_a.pdf, p. 2]. Fact B [doc_b.pdf, p. 5]."
        )
        generator = CitationGenerator(llm_client=llm)
        outcome = RetrievalOutcome(
            query="What are Facts A and B?",
            results=chunks,
            top_score=0.85,
            min_score=0.25,
            latency_ms=2.0,
        )

        result = generator.generate(outcome)

        self.assertFalse(result.refused)
        self.assertIsNone(result.refusal_reason)
        self.assertEqual(result.unverified_citations, [])
        self.assertEqual(len(result.citations), 2)
        self.assertEqual(result.citations[0].chunk_id, "doc_a.pdf:p2:c0")
        self.assertAlmostEqual(result.citations[0].score, 0.85, places=5)
        self.assertEqual(result.citations[1].label, "[doc_b.pdf, p. 5]")
        self.assertIn("[doc_a.pdf, p. 2]", llm.last_user_prompt)
        self.assertIn("What are Facts A and B?", llm.last_user_prompt)

    def test_model_self_refusal_sets_refused_flag(self) -> None:
        llm = _StubLLM("I don't know based on the provided context.")
        generator = CitationGenerator(llm_client=llm)
        outcome = RetrievalOutcome(
            query="Missing specific number?",
            results=[_retrieved("spec.pdf", 1, 0.42, "General overview only.")],
            top_score=0.42,
            min_score=0.25,
            latency_ms=1.0,
        )

        result = generator.generate(outcome)

        self.assertTrue(result.refused)
        self.assertEqual(result.refusal_reason, "model_refusal")
        self.assertEqual(result.answer, REFUSAL_MESSAGE)
        self.assertEqual(result.citations, [])

    def test_hallucinated_citation_blocked_in_strict_mode(self) -> None:
        llm = _StubLLM("Unsupported reference [doc_a.pdf, p. 99].")
        generator = CitationGenerator(llm_client=llm, strict_citations=True)
        outcome = RetrievalOutcome(
            query="Cite page?",
            results=[_retrieved("doc_a.pdf", 2, 0.75, "Actual content on page 2.")],
            top_score=0.75,
            min_score=0.25,
            latency_ms=1.0,
        )

        result = generator.generate(outcome)

        self.assertTrue(result.refused)
        self.assertEqual(result.refusal_reason, "invalid_citation")
        self.assertEqual(result.answer, REFUSAL_MESSAGE)
        self.assertEqual(result.citations, [])
        self.assertEqual(result.unverified_citations, [("doc_a.pdf", 99)])

    def test_missing_citation_blocked_in_strict_mode(self) -> None:
        llm = _StubLLM("This answer forgot to cite any source.")
        generator = CitationGenerator(llm_client=llm, strict_citations=True)
        outcome = RetrievalOutcome(
            query="Explain rule",
            results=[_retrieved("doc_a.pdf", 2, 0.75, "Actual rule text.")],
            top_score=0.75,
            min_score=0.25,
            latency_ms=1.0,
        )

        result = generator.generate(outcome)

        self.assertTrue(result.refused)
        self.assertEqual(result.refusal_reason, "missing_citation")
        self.assertEqual(result.answer, REFUSAL_MESSAGE)
        self.assertEqual(result.citations, [])

    def test_non_strict_mode_keeps_answer_and_reports_unverified(self) -> None:
        llm = _StubLLM("Verified [doc_a.pdf, p. 2] and extra [other.pdf, p. 7].")
        generator = CitationGenerator(llm_client=llm, strict_citations=False)
        outcome = RetrievalOutcome(
            query="Summarize",
            results=[_retrieved("doc_a.pdf", 2, 0.75, "Actual rule text.")],
            top_score=0.75,
            min_score=0.25,
            latency_ms=1.0,
        )

        result = generator.generate(outcome)

        self.assertFalse(result.refused)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.unverified_citations, [("other.pdf", 7)])

    def test_end_to_end_ask_with_vector_store(self) -> None:
        store = VectorStore(embedder=_TinyEmbedder())
        store.add_chunks(
            [
                TextChunk("spec.pdf:p3:c0", "spec.pdf", 3, 0, "citation page metadata"),
                TextChunk("misc.pdf:p1:c0", "misc.pdf", 1, 0, "coffee brewing notes"),
            ]
        )
        llm = _StubLLM("Inline citations preserve page attribution [spec.pdf, p. 3].")
        generator = CitationGenerator(llm_client=llm)

        hit = generator.ask(store, "citation", top_k=2, min_score=0.5)
        miss = generator.ask(store, "astronomy", top_k=2, min_score=0.5)

        self.assertFalse(hit.refused)
        self.assertEqual(hit.citations[0].label, "[spec.pdf, p. 3]")
        self.assertTrue(miss.refused)
        self.assertEqual(miss.refusal_reason, "low_retrieval_score")
        self.assertEqual(llm.call_count, 1)

    def test_empty_query_and_blank_model_response(self) -> None:
        with self.assertRaises(ValueError):
            build_user_prompt("   ", [])

        self.assertEqual(
            extract_inline_citations("Check [report v1.pdf, p. 04] and [report v1.pdf, p. 4]."),
            [("report v1.pdf", 4)],
        )
        valid, invalid = verify_citations("Ref [missing.pdf, p. 1]", [])
        self.assertEqual(valid, [])
        self.assertEqual(invalid, [("missing.pdf", 1)])

        llm = _StubLLM("   ")
        generator = CitationGenerator(llm_client=llm)
        outcome = RetrievalOutcome(
            query="Question?",
            results=[_retrieved("spec.pdf", 1, 0.9, "Evidence text.")],
            top_score=0.9,
            min_score=0.25,
            latency_ms=1.0,
        )
        result = generator.generate(outcome)
        self.assertTrue(result.refused)
        self.assertEqual(result.refusal_reason, "empty_model_response")


if __name__ == "__main__":
    unittest.main()