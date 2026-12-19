from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Protocol

from src.retriever import RetrievalOutcome, RetrievedChunk

REFUSAL_MESSAGE = "I don't know."

SYSTEM_PROMPT = (
    "You are a precise document question-answering assistant. "
    "Answer the user's question using ONLY the provided context passages. "
    "Do not rely on outside knowledge or extrapolate beyond the text.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using the exact format [filename, p. X].\n"
    "2. Copy filenames and page numbers exactly as shown in the context headers.\n"
    f"3. If the context does not contain enough evidence to answer, respond strictly with: {REFUSAL_MESSAGE}"
)


class LLMClient(Protocol):
    """Minimal interface for text-generation model adapters."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's text response for the given system and user prompts."""
        ...


@dataclass(frozen=True)
class Citation:
    """A verified source reference backed by a retrieved document chunk."""

    source_file: str
    page_number: int
    chunk_id: str
    score: float

    @property
    def label(self) -> str:
        return f"[{self.source_file}, p. {self.page_number}]"


@dataclass(frozen=True)
class GenerationResult:
    """Grounded answer payload including citations, refusal state, and latency breakdown."""

    query: str
    answer: str
    citations: list[Citation]
    refused: bool
    refusal_reason: str | None
    retrieved_chunks: list[RetrievedChunk]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    unverified_citations: list[tuple[str, int]] = field(default_factory=list)


def format_context_blocks(results: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit citation headers for prompt grounding."""
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        chunk = item.chunk
        header = (
            f"Source {idx}: [{chunk.source_file}, p. {chunk.page_number}] "
            f"(score={item.score:.4f})"
        )
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, results: list[RetrievedChunk]) -> str:
    """Construct the grounded user prompt pairing context blocks with the query."""
    if not query or not query.strip():
        raise ValueError("query must not be empty.")
    context = format_context_blocks(results)
    return (
        "Context Passages:\n"
        f"{context}\n\n"
        f"Question: {query.strip()}\n\n"
        "Answer using only the context above and include inline [filename, p. X] citations."
    )


def _unique_citations(results: list[RetrievedChunk]) -> list[Citation]:
    """Deduplicate retrieved chunks by (source_file, page_number), keeping highest score."""
    best_by_source: dict[tuple[str, int], RetrievedChunk] = {}
    for item in results:
        key = (item.chunk.source_file, item.chunk.page_number)
        existing = best_by_source.get(key)
        if existing is None or item.score > existing.score:
            best_by_source[key] = item
    return [
        Citation(
            source_file=item.chunk.source_file,
            page_number=item.chunk.page_number,
            chunk_id=item.chunk.chunk_id,
            score=item.score,
        )
        for item in best_by_source.values()
    ]


class CitationGenerator:
    """Generates grounded answers from retrieval outcomes with refusal gating."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    def generate(self, outcome: RetrievalOutcome) -> GenerationResult:
        """Short-circuit on weak retrieval or invoke the LLM with strict context prompts."""
        if not outcome.has_sufficient_evidence:
            return GenerationResult(
                query=outcome.query,
                answer=REFUSAL_MESSAGE,
                citations=[],
                refused=True,
                refusal_reason="low_retrieval_score",
                retrieved_chunks=[],
                retrieval_latency_ms=outcome.latency_ms,
                generation_latency_ms=0.0,
                total_latency_ms=round(outcome.latency_ms, 3),
            )

        user_prompt = build_user_prompt(outcome.query, outcome.results)
        gen_start = time.perf_counter()
        raw_answer = self._llm.generate(SYSTEM_PROMPT, user_prompt)
        gen_latency_ms = round((time.perf_counter() - gen_start) * 1000, 3)
        total_latency_ms = round(outcome.latency_ms + gen_latency_ms, 3)

        cleaned_answer = (raw_answer or "").strip()
        if not cleaned_answer:
            return GenerationResult(
                query=outcome.query,
                answer=REFUSAL_MESSAGE,
                citations=[],
                refused=True,
                refusal_reason="empty_model_response",
                retrieved_chunks=outcome.results,
                retrieval_latency_ms=outcome.latency_ms,
                generation_latency_ms=gen_latency_ms,
                total_latency_ms=total_latency_ms,
            )

        return GenerationResult(
            query=outcome.query,
            answer=cleaned_answer,
            citations=_unique_citations(outcome.results),
            refused=False,
            refusal_reason=None,
            retrieved_chunks=outcome.results,
            retrieval_latency_ms=outcome.latency_ms,
            generation_latency_ms=gen_latency_ms,
            total_latency_ms=total_latency_ms,
        )