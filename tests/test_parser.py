from pathlib import Path
import tempfile
import unittest
import pymupdf

from src.parser import extract_directory_pdfs, extract_pdf_pages


def _create_sample_pdf(target_path: Path, page_texts: list[str]) -> None:
    """Membuat file PDF multi-halaman untuk kebutuhan unit testing."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(target_path)
    doc.close()


class TestPDFParser(unittest.TestCase):
    def test_extract_multipage_pdf_preserves_metadata_and_skips_blank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "sample_paper.pdf"
            _create_sample_pdf(
                pdf_path,
                [
                    "Introduction to Retrieval-Augmented Generation.",
                    "",  # Halaman 2 sengaja dikosongkan
                    "Every answer must cite its exact file and page number.",
                ],
            )

            pages = extract_pdf_pages(pdf_path)

            self.assertEqual(len(pages), 2)
            self.assertEqual(pages[0].source_file, "sample_paper.pdf")
            self.assertEqual(pages[0].page_number, 1)
            self.assertIn("Retrieval-Augmented Generation", pages[0].text)

            # Halaman 3 harus tetap tercatat sebagai halaman 3 meskipun halaman 2 kosong
            self.assertEqual(pages[1].page_number, 3)
            self.assertIn("exact file and page number", pages[1].text)

    def test_extract_directory_pdfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            _create_sample_pdf(tmp_path / "doc_a.pdf", ["Content A"])
            _create_sample_pdf(tmp_path / "doc_b.pdf", ["Content B"])

            pages = extract_directory_pdfs(tmp_path)

            self.assertEqual(len(pages), 2)
            self.assertEqual([p.source_file for p in pages], ["doc_a.pdf", "doc_b.pdf"])

    def test_missing_file_raises_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            extract_pdf_pages("tidak_ada.pdf")

    def test_invalid_extension_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            txt_path = Path(tmp_dir) / "notes.txt"
            txt_path.write_text("Bukan file PDF", encoding="utf-8")
            with self.assertRaises(ValueError):
                extract_pdf_pages(txt_path)


if __name__ == "__main__":
    unittest.main()