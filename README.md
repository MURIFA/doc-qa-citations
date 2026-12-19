# DocCite — Grounded PDF Q&A with Page-Level Citations

**DocCite** is a lightweight, citation-first Retrieval-Augmented Generation (RAG) engine for querying PDF documents. Every response is strictly grounded in retrieved document passages, accompanied by exact source filenames and page citations, and governed by pre- and post-generation refusal checks that return `"I don't know."` when supporting evidence or valid citations are missing.

## Key Features

- **Page-Accurate Metadata Extraction (`src/parser.py`):** Parses multi-page PDFs via `PyMuPDF` while preserving exact filenames and 1-indexed page numbers, skipping empty pages without shifting page indices.
- **Configurable Sliding-Window Chunking (`src/chunker.py`):** Splits each page into overlapping word-based windows (`small`: 300/50, `medium`: 500/75, `large`: 800/100) so context across paragraph boundaries remains intact alongside parent page metadata.
- **Pluggable Vector Store & Score Gate (`src/retriever.py`):** Runs exact L2-normalized cosine similarity search (`numpy`) behind a minimal `Embedder` protocol, includes a lazy-loaded `SentenceTransformerEmbedder` for local CPU embeddings, logs per-query latency (`ms`), persists indexes safely as `.npz` + `metadata.json` (`allow_pickle=False`), and suppresses matches below `min_score`.
- **Strict Grounding & Citation Validation (`src/generator.py`):** Uses a pluggable `LLMClient` protocol to enforce inline `[filename, p. X]` citations, short-circuits LLM calls when retrieval confidence falls below `min_score`, detects model self-refusals, validates every inline citation against retrieved chunks, and tracks retrieval/generation latency breakdowns.
- **Built-In Evaluation Harness (`eval/`):** Planned 20-question benchmark runner to compare chunking presets on `Hit Rate@k`, answer faithfulness, and end-to-end query latency.

## Architecture

```text
PDF Documents ─▶ Page Extractor ─▶ Overlap Chunker ─▶ Vector Store (.npz + JSON)
                                                               │
User Query ────────────────────────────────────────▶ Top-k Retriever (Score Gate)
                                                               │
                                                ┌──────────────┴──────────────┐
                                          [Score >= Min]                [Score < Min]
                                                ▼                             ▼
                                     Grounded LLM + Citation Gate       "I don't know."
                                                │
                                 [Verified] ────┴──── [Invalid / Missing / Refusal]
                                     ▼                              ▼
                           Answer + Citations                 "I don't know."
```

## Quickstart

### 1. Clone & Set Up Environment
```bash
git clone [https://github.com/MURIFA/doc-qa-citations.git](https://github.com/MURIFA/doc-qa-citations.git)
cd doc-qa-citations
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt

# Optional: enable local neural embeddings via sentence-transformers
pip install sentence-transformers
```

### 3. Plug Into Any `LLMClient` & Query
```python
from src.chunker import chunk_documents, get_chunk_config
from src.generator import CitationGenerator
from src.parser import extract_pdf_pages
from src.retriever import SentenceTransformerEmbedder, VectorStore

class MyLLMClient:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        # Call your preferred API or local model here
        raise NotImplementedError

pages = extract_pdf_pages("sample.pdf")
chunks = chunk_documents(pages, config=get_chunk_config("medium"))

store = VectorStore(embedder=SentenceTransformerEmbedder())
store.add_chunks(chunks)

generator = CitationGenerator(llm_client=MyLLMClient(), strict_citations=True)
result = generator.ask(store, "What is the refund window?", top_k=5, min_score=0.35)
print(result.answer)
print([c.label for c in result.citations])
```

### 4. Run the Test Suite
```bash
python -m unittest discover -s tests -v
```

## Project Layout

```text
doc-qa-citations/
├── src/
│   ├── parser.py        # Page-level PDF text & metadata extractor
│   ├── chunker.py       # Sliding-window text splitter with preset configs
│   ├── retriever.py     # Embedder protocol, cosine search, score gate & .npz persistence
│   ├── generator.py     # LLMClient protocol, prompt builder, citation gate & refusal logic
│   └── app.py           # Interactive CLI / web interface (planned)
├── eval/
│   ├── test_set.json    # Benchmark queries with ground-truth pages & answers (planned)
│   └── evaluate.py      # Hit Rate@k and latency evaluation script (planned)
├── tests/               # Offline unit tests for parser, chunker, retriever, and generator
├── requirements.txt
└── README.md
```

## Benchmarks

Empirical retrieval and latency metrics across chunking presets (to be populated after running the 20-question evaluation suite):

| Preset | Window Size (Words) | Overlap | Hit Rate@3 | Hit Rate@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `small` | 300 | 50 | — | — | — |
| `medium` | 500 | 75 | — | — | — |
| `large` | 800 | 100 | — | — | — |