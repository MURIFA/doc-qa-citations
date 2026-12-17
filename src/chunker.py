from __future__ import annotations

from dataclasses import dataclass

from src.parser import PageDocument


@dataclass(frozen=True)
class TextChunk:
    """A contiguous slice of page text bound to its parent source metadata."""

    chunk_id: str
    source_file: str
    page_number: int
    chunk_index: int
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def chunk_page(
    page: PageDocument,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[TextChunk]:
    """Split a single PageDocument into overlapping word-window chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    words = page.text.split()
    if not words:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[TextChunk] = []

    for chunk_index, start in enumerate(range(0, len(words), step)):
        window = words[start : start + chunk_size]
        chunk_text = " ".join(window)
        chunk_id = f"{page.source_file}:p{page.page_number}:c{chunk_index}"

        chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                source_file=page.source_file,
                page_number=page.page_number,
                chunk_index=chunk_index,
                text=chunk_text,
            )
        )

        if start + chunk_size >= len(words):
            break

    return chunks


def chunk_documents(
    pages: list[PageDocument],
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[TextChunk]:
    """Split multiple PageDocument objects while preserving page-level attribution."""
    all_chunks: list[TextChunk] = []
    for page in pages:
        all_chunks.extend(
            chunk_page(
                page=page,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks