# Document Q&A with Citations (RAG Project 01/10)

Sistem tanya-jawab berbasis dokumen PDF (*Retrieval-Augmented Generation*) yang menjawab pertanyaan secara ketat berdasarkan isi dokumen, menyertakan sitasi nama file serta nomor halaman pada setiap jawaban, dan menolak menjawab (*"I don't know"*) ketika bukti pendukung di bawah ambang skor relevansi.

## Arsitektur & Tahapan Pembangunan

1. **PDF Metadata Extraction (`src/parser.py`)** — Ekstraksi teks per halaman dengan `PyMuPDF` sambil mempertahankan nama file dan nomor halaman.
2. **Overlap Chunking (`src/chunker.py`)** — Pemecahan teks menjadi potongan berukuran 300–800 token dengan *overlap* dan pewarisan metadata sumber.
3. **Local Vector Indexing (`src/retriever.py`)** — *Embedding* potongan teks ke *vector store* (`FAISS` / `Chroma`) beserta filter skor kemiripan minimum.
4. **Grounded Generation & Refusal Rule (`src/generator.py`)** — Sintesis jawaban berbasis konteks dengan sitasi eksplisit dan aturan penolakan halusinasi.
5. **Evaluation Suite (`eval/`)** — Pengujian 20 pertanyaan standar untuk mengukur *Hit Rate@k*, perbandingan 3 ukuran *chunk*, serta latensi per kueri.

## Cara Menjalankan

Aktifkan *virtual environment* dan instal dependensi:
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt