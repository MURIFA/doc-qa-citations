from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Protocol

from src.retriever import RetrievalOutcome, RetrievedChunk, VectorStore

REFUSAL_MESSAGE = "I don't know."

CITATION_PATTERN = re.compile(r"\[([^\[\],]+),\s*p\.\s*(\d+)\]", re.IGNORECASE)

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


def extract_inline_citations(text: str) -> list[tuple[str, int]]:
    """Extract unique (source_file, page_number) references in order of appearance."""
    seen: set[tuple[str, int]] = set()
    extracted: list[tuple[str, int]] = []
    for match in CITATION_PATTERN.finditer(text):
        key = (match.group(1).strip(), int(match.group(2)))
        if key not in seen:
            seen.add(key)
            extracted.append(key)
    return extracted


def verify_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[list[Citation], list[tuple[str, int]]]:
    """Validate inline citations against retrieved chunks, returning (valid, unverified)."""
    best_by_source: dict[tuple[str, int], RetrievedChunk] = {}
    for item in retrieved_chunks:
        key = (item.chunk.source_file, item.chunk.page_number)
        existing = best_by_source.get(key)
        if existing is None or item.score > existing.score:
            best_by_source[key] = item

    valid: list[Citation] = []
    unverified: list[tuple[str, int]] = []
    for source_file, page_number in extract_inline_citations(answer):
        matched = best_by_source.get((source_file, page_number))
        if matched is None:
            unverified.append((source_file, page_number))
        else:
            valid.append(
                Citation(
                    source_file=matched.chunk.source_file,
                    page_number=matched.chunk.page_number,
                    chunk_id=matched.chunk.chunk_id,
                    score=matched.score,
                )
            )
    return valid, unverified


def _is_refusal_response(text: str) -> bool:
    """Detect whether the model explicitly declined to answer due to missing evidence."""
    normalized = " ".join(text.strip().lower().split())
    return normalized.startswith("i don't know") or normalized.startswith(
        "i do not know"
    )


class CitationGenerator:
    """Generates grounded answers with pre- and post-generation citation verification."""

    def __init__(self, llm_client: LLMClient, strict_citations: bool = True) -> None:
        self._llm = llm_client
        self.strict_citations = strict_citations

    def generate(self, outcome: RetrievalOutcome) -> GenerationResult:
        """Produce a grounded GenerationResult from a VectorStore RetrievalOutcome."""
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

        if _is_refusal_response(cleaned_answer):
            return GenerationResult(
                query=outcome.query,
                answer=REFUSAL_MESSAGE,
                citations=[],
                refused=True,
                refusal_reason="model_refusal",
                retrieved_chunks=outcome.results,
                retrieval_latency_ms=outcome.latency_ms,
                generation_latency_ms=gen_latency_ms,
                total_latency_ms=total_latency_ms,
            )

        valid_citations, unverified = verify_citations(cleaned_answer, outcome.results)

        if self.strict_citations and unverified:
            return GenerationResult(
                query=outcome.query,
                answer=REFUSAL_MESSAGE,
                citations=[],
                refused=True,
                refusal_reason="invalid_citation",
                retrieved_chunks=outcome.results,
                retrieval_latency_ms=outcome.latency_ms,
                generation_latency_ms=gen_latency_ms,
                total_latency_ms=total_latency_ms,
                unverified_citations=unverified,
            )

        if self.strict_citations and not valid_citations:
            return GenerationResult(
                query=outcome.query,
                answer=REFUSAL_MESSAGE,
                citations=[],
                refused=True,
                refusal_reason="missing_citation",
                retrieved_chunks=outcome.results,
                retrieval_latency_ms=outcome.latency_ms,
                generation_latency_ms=gen_latency_ms,
                total_latency_ms=total_latency_ms,
            )

        return GenerationResult(
            query=outcome.query,
            answer=cleaned_answer,
            citations=valid_citations,
            refused=False,
            refusal_reason=None,
            retrieved_chunks=outcome.results,
            retrieval_latency_ms=outcome.latency_ms,
            generation_latency_ms=gen_latency_ms,
            total_latency_ms=total_latency_ms,
            unverified_citations=unverified,
        )

    def ask(
        self,
        store: VectorStore,
        query: str,
        top_k: int = 5,
        min_score: float = 0.25,
    ) -> GenerationResult:
        """Run end-to-end retrieval and grounded generation against a VectorStore."""
        outcome = store.search(query=query, top_k=top_k, min_score=min_score)
        return self.generate(outcome)