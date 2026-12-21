import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples.create_sample_pdf import create_sample_handbook
from src.app import ExtractiveLLMClient, LexicalHashEmbedder, main as app_main
from src.chunker import TextChunk
from src.generator import REFUSAL_MESSAGE, SYSTEM_PROMPT, build_user_prompt
from src.retriever import RetrievedChunk


class TestAppCLI(unittest.TestCase):
    def test_lexical_hash_embedder_is_deterministic_and_handles_symbols(self) -> None:
        embedder_a = LexicalHashEmbedder(dim=128)
        embedder_b = LexicalHashEmbedder(dim=128)

        vec_a = embedder_a.embed_texts(["Refund window policy", "--- ???"])
        vec_b = embedder_b.embed_texts(["Refund window policy", "--- ???"])

        self.assertEqual(vec_a.shape, (2, 128))
        np.testing.assert_allclose(vec_a, vec_b, rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(vec_a[1])), 1.0, places=5)

        with self.assertRaises(ValueError):
            LexicalHashEmbedder(dim=0)
        with self.assertRaises(ValueError):
            embedder_a.embed_texts([])

    def test_extractive_llm_quotes_relevant_sentence_with_citation(self) -> None:
        chunks = [
            RetrievedChunk(
                chunk=TextChunk(
                    chunk_id="handbook.pdf:p1:c0",
                    source_file="handbook.pdf",
                    page_number=1,
                    chunk_index=0,
                    text=(
                        "Standard refunds are eligible within a 30-day window after purchase. "
                        "Every claim requires an invoice number."
                    ),
                ),
                score=0.72,
            )
        ]
        user_prompt = build_user_prompt("What is the refund window?", chunks)

        answer = ExtractiveLLMClient(max_sentences=1).generate(SYSTEM_PROMPT, user_prompt)

        self.assertIn("30-day window", answer)
        self.assertIn("[handbook.pdf, p. 1]", answer)

    def test_extractive_llm_refuses_without_lexical_overlap(self) -> None:
        chunks = [
            RetrievedChunk(
                chunk=TextChunk(
                    chunk_id="handbook.pdf:p1:c0",
                    source_file="handbook.pdf",
                    page_number=1,
                    chunk_index=0,
                    text="Automated security backups execute daily at 02:00 UTC.",
                ),
                score=0.50,
            )
        ]
        user_prompt = build_user_prompt("How do I bake sourdough bread?", chunks)

        answer = ExtractiveLLMClient().generate(SYSTEM_PROMPT, user_prompt)

        self.assertEqual(answer, REFUSAL_MESSAGE)

    def test_cli_index_info_ask_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            pdf_path = create_sample_handbook(root / "sample_handbook.pdf")
            index_dir = root / "index"

            index_buf = io.StringIO()
            with contextlib.redirect_stdout(index_buf):
                rc = app_main(
                    [
                        "index",
                        "--pdf",
                        str(pdf_path),
                        "--index-dir",
                        str(index_dir),
                        "--preset",
                        "small",
                        "--embedder",
                        "lexical",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            index_payload = json.loads(index_buf.getvalue())
            self.assertEqual(index_payload["chunk_count"], 4)
            self.assertEqual(index_payload["embedder"], "lexical")
            self.assertTrue((index_dir / "vectors.npz").is_file())
            self.assertTrue((index_dir / "metadata.json").is_file())
            self.assertTrue((index_dir / "index_config.json").is_file())

            info_buf = io.StringIO()
            with contextlib.redirect_stdout(info_buf):
                rc = app_main(["info", "--index-dir", str(index_dir), "--json"])
            self.assertEqual(rc, 0)
            info_payload = json.loads(info_buf.getvalue())
            self.assertEqual(info_payload["sources"], ["sample_handbook.pdf"])
            self.assertEqual(info_payload["preset"], "small")

            hit_buf = io.StringIO()
            with contextlib.redirect_stdout(hit_buf):
                rc = app_main(
                    [
                        "ask",
                        "What is the refund window?",
                        "--index-dir",
                        str(index_dir),
                        "--min-score",
                        "0.20",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            hit_payload = json.loads(hit_buf.getvalue())
            self.assertFalse(hit_payload["refused"])
            self.assertEqual(hit_payload["citations"][0]["label"], "[sample_handbook.pdf, p. 1]")
            self.assertIn("30-day window", hit_payload["answer"])

            miss_buf = io.StringIO()
            with contextlib.redirect_stdout(miss_buf):
                rc = app_main(
                    [
                        "ask",
                        "How do I bake authentic Neapolitan pizza dough?",
                        "--index-dir",
                        str(index_dir),
                        "--min-score",
                        "0.20",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            miss_payload = json.loads(miss_buf.getvalue())
            self.assertTrue(miss_payload["refused"])
            self.assertEqual(miss_payload["answer"], REFUSAL_MESSAGE)

    def test_cli_chat_and_missing_index_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            pdf_path = create_sample_handbook(root / "sample_handbook.pdf")
            index_dir = root / "index"

            with contextlib.redirect_stdout(io.StringIO()):
                app_main(
                    [
                        "index",
                        "--pdf",
                        str(pdf_path),
                        "--index-dir",
                        str(index_dir),
                        "--embedder",
                        "lexical",
                    ]
                )

            chat_buf = io.StringIO()
            with (
                patch("builtins.input", side_effect=["What is the refund window?", "exit"]),
                contextlib.redirect_stdout(chat_buf),
            ):
                rc = app_main(["chat", "--index-dir", str(index_dir), "--min-score", "0.20"])
            self.assertEqual(rc, 0)
            self.assertIn("[sample_handbook.pdf, p. 1]", chat_buf.getvalue())

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = app_main(["info", "--index-dir", str(root / "missing")])
            self.assertEqual(rc, 1)
            self.assertIn("Error:", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()