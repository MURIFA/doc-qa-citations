from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pymupdf


@dataclass(frozen=True)
class PageDocument:
    """Representasi teks satu halaman PDF beserta metadata sumber untuk sitasi."""

    source_file: str
    page_number: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


def _clean_page_text(raw_text: str) -> str:
    """Membersihkan spasi berlebih sambil mempertahankan struktur baris/paragraf."""
    lines = [" ".join(line.split()) for line in raw_text.splitlines()]
    non_empty_lines = [line for line in lines if line]
    return "\n".join(non_empty_lines)


def extract_pdf_pages(file_path: str | Path) -> list[PageDocument]:
    """Mengekstrak teks dan metadata (nama file, nomor halaman) dari satu file PDF."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File PDF tidak ditemukan: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Format file harus .pdf, diterima: {path.suffix}")

    pages: list[PageDocument] = []
    with pymupdf.open(path) as doc:
        for index, page in enumerate(doc):
            cleaned_text = _clean_page_text(page.get_text("text"))
            if not cleaned_text:
                continue
            pages.append(
                PageDocument(
                    source_file=path.name,
                    page_number=index + 1,
                    text=cleaned_text,
                )
            )
    return pages


def extract_directory_pdfs(directory_path: str | Path) -> list[PageDocument]:
    """Mengekstrak seluruh file PDF di dalam sebuah direktori secara berurutan."""
    directory = Path(directory_path)
    if not directory.is_dir():
        raise NotADirectoryError(f"Direktori tidak ditemukan: {directory_path}")

    all_pages: list[PageDocument] = []
    for pdf_file in sorted(directory.glob("*.pdf")):
        all_pages.extend(extract_pdf_pages(pdf_file))
    return all_pages