from __future__ import annotations

from dataclasses import dataclass

from src.parser import PageDocument


@dataclass(frozen=True)
class ChunkConfig:
    """Configuration parameters for sliding-window text chunking."""

    chunk_size: int = 500
    chunk_overlap: int = 75

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")


CHUNKING_PRESETS: dict[str, ChunkConfig] = {
    "small": ChunkConfig(chunk_size=300, chunk_overlap=50),
    "medium": ChunkConfig(chunk_size=500, chunk_overlap=75),
    "large": ChunkConfig(chunk_size=800, chunk_overlap=100),
}


def get_chunk_config(preset: str = "medium") -> ChunkConfig:
    """Retrieve a validated ChunkConfig preset by name."""
    key = preset.strip().lower()
    if key not in CHUNKING_PRESETS:
        available = ", ".join(sorted(CHUNKING_PRESETS))
        raise ValueError(f"Unknown preset '{preset}'. Available presets: {available}")
    return CHUNKING_PRESETS[key]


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
    config = ChunkConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    words = page.text.split()
    if not words:
        return []

    step = config.chunk_size - config.chunk_overlap
    chunks: list[TextChunk] = []

    for chunk_index, start in enumerate(range(0, len(words), step)):
        window = words[start : start + config.chunk_size]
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

        if start + config.chunk_size >= len(words):
            break

    return chunks


def chunk_documents(
    pages: list[PageDocument],
    config: ChunkConfig | None = None,
) -> list[TextChunk]:
    """Split multiple PageDocument objects using the provided ChunkConfig."""
    active_config = config or ChunkConfig()
    all_chunks: list[TextChunk] = []
    for page in pages:
        all_chunks.extend(
            chunk_page(
                page=page,
                chunk_size=active_config.chunk_size,
                chunk_overlap=active_config.chunk_overlap,
            )
        )
    return all_chunks