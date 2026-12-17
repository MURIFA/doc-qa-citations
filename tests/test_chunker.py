import unittest

from src.chunker import (
    ChunkConfig,
    chunk_documents,
    chunk_page,
    get_chunk_config,
)
from src.parser import PageDocument


class TestTextChunker(unittest.TestCase):
    def test_sliding_window_overlap_and_metadata(self) -> None:
        words = [f"token{i}" for i in range(10)]
        page = PageDocument(
            source_file="architecture_spec.pdf",
            page_number=4,
            text=" ".join(words),
        )

        chunks = chunk_page(page, chunk_size=4, chunk_overlap=2)

        # Window indices: [0..3], [2..5], [4..7], [6..9] -> 4 chunks
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0].text, "token0 token1 token2 token3")
        self.assertEqual(chunks[1].text, "token2 token3 token4 token5")
        self.assertEqual(chunks[-1].text, "token6 token7 token8 token9")

        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.source_file, "architecture_spec.pdf")
            self.assertEqual(chunk.page_number, 4)
            self.assertEqual(chunk.chunk_index, idx)
            self.assertEqual(chunk.chunk_id, f"architecture_spec.pdf:p4:c{idx}")

    def test_single_chunk_when_text_shorter_than_window(self) -> None:
        page = PageDocument(
            source_file="brief.pdf",
            page_number=1,
            text="Short paragraph that fits inside one window.",
        )

        chunks = chunk_page(page, chunk_size=100, chunk_overlap=20)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].word_count, 7)

    def test_chunk_documents_with_preset_config(self) -> None:
        pages = [
            PageDocument("doc.pdf", 1, " ".join(["alpha"] * 350)),
            PageDocument("doc.pdf", 2, " ".join(["beta"] * 120)),
        ]
        config = get_chunk_config("small")

        chunks = chunk_documents(pages, config=config)

        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.page_number for c in chunks], [1, 1, 2])

    def test_invalid_chunk_parameters_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ChunkConfig(chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            ChunkConfig(chunk_size=100, chunk_overlap=-5)
        with self.assertRaises(ValueError):
            ChunkConfig(chunk_size=100, chunk_overlap=100)
        with self.assertRaises(ValueError):
            get_chunk_config("extra-large")


if __name__ == "__main__":
    unittest.main()