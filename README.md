# DocCite — Grounded PDF Q&A with Page-Level Citations

**DocCite** is a lightweight, citation-first Retrieval-Augmented Generation (RAG) engine for querying PDF documents. Every response is strictly grounded in retrieved document passages, accompanied by exact source filenames and page citations, and governed by a confidence threshold that returns `"I don't know"` when supporting evidence is missing.

## Key Features

- **Page-Accurate Metadata Extraction (`src/parser.py`):** Parses multi-page PDFs via `PyMuPDF` while preserving exact filenames and 1-indexed page numbers, skipping empty pages without shifting page indices.
- **Configurable Sliding-Window Chunking (`src/chunker.py`):** Splits each page into overlapping word-based windows (`small`: 300/50, `medium`: 500/75, `large`: 800/100) so context across paragraph boundaries remains intact alongside parent page metadata.
- **Pluggable Vector Store & Score Gate (`src/retriever.py`):** Runs exact L2-normalized cosine similarity search (`numpy`) behind a minimal `Embedder` protocol, includes a lazy-loaded `SentenceTransformerEmbedder` for local CPU embeddings, logs per-query latency (`ms`), persists indexes safely as `.npz` + `metadata.json` (`allow_pickle=False`), and suppresses matches below `min_score`.
- **Strict Grounding & Refusal Guardrail (`src/generator.py`):** Enforces inline `[filename, p. X]` citations on every claim and refuses to speculate when retrieval confidence falls below threshold.
- **Built-In Evaluation Harness (`eval/`):** Benchmarks chunking configurations against a 20-question golden test set tracking `Hit Rate@k`, answer faithfulness, and end-to-end query latency.

## Architecture

```text
PDF Documents ─▶ Page Extractor ─▶ Overlap Chunker ─▶ Vector Store (.npz + JSON)
                                                               │
User Query ────────────────────────────────────────▶ Top-k Retriever (Score Gate)
                                                               │
                                                ┌──────────────┴──────────────┐
                                          [Score >= Min]                [Score < Min]
                                                ▼                             ▼
                                     Grounded Answer + Citations       "I don't know."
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

### 3. Run the Test Suite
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
│   ├── generator.py     # Citation-enforced prompt builder & refusal handler
│   └── app.py           # Interactive CLI / web interface
├── eval/
│   ├── test_set.json    # Benchmark queries with ground-truth pages & answers
│   └── evaluate.py      # Hit Rate@k and latency evaluation script
├── tests/               # Offline unit tests for parser, chunker, and retriever
├── requirements.txt
└── README.md
```

## Benchmarks

Empirical retrieval and latency metrics across chunking presets (evaluated on the 20-question test suite):

| Preset | Window Size (Words) | Overlap | Hit Rate@3 | Hit Rate@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `small` | 300 | 50 | — | — | — |
| `medium` | 500 | 75 | — | — | — |
| `large` | 800 | 100 | — | — | — |