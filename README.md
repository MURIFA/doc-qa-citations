# DocCite — Grounded PDF Q&A with Page-Level Citations

[![CI](https://github.com/MURIFA/doc-qa-citations/actions/workflows/ci.yml/badge.svg)](https://github.com/MURIFA/doc-qa-citations/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**DocCite** is a lightweight, citation-first Retrieval-Augmented Generation (RAG) engine and CLI for querying PDF documents. Every response is strictly grounded in retrieved document passages, accompanied by exact source filenames and page citations, and governed by pre- and post-generation refusal checks that return `"I don't know."` when supporting evidence or valid citations are missing.

## Key Features

- **Page-Accurate Metadata Extraction (`src/parser.py`):** Parses multi-page PDFs via `PyMuPDF` while preserving exact filenames and 1-indexed page numbers, skipping empty pages without shifting page indices.
- **Configurable Sliding-Window Chunking (`src/chunker.py`):** Splits each page into overlapping word-based windows (`small`: 300/50, `medium`: 500/75, `large`: 800/100) so context across paragraph boundaries remains intact alongside parent page metadata.
- **Pluggable Vector Store & Score Gate (`src/retriever.py`):** Runs exact L2-normalized cosine similarity search (`numpy`) behind a minimal `Embedder` protocol, includes a lazy-loaded `SentenceTransformerEmbedder` for local CPU embeddings, logs per-query latency (`ms`), persists indexes safely as `.npz` + `metadata.json` (`allow_pickle=False`), and suppresses matches below `min_score`.
- **Strict Grounding & Citation Validation (`src/generator.py`):** Uses a pluggable `LLMClient` protocol to enforce inline `[filename, p. X]` citations, short-circuits LLM calls when retrieval confidence falls below `min_score`, detects model self-refusals, validates every inline citation against retrieved chunks, and tracks retrieval/generation latency breakdowns.
- **Zero-Friction CLI (`src/app.py`):** Provides `index`, `info`, `ask`, and interactive `chat` commands with `--json` output and automatic `index_config.json` matching. Defaults to dense `sentence-transformers` embeddings for semantic search, with optional `--embedder lexical` (`blake2b` feature hashing) and an extractive responder for zero-download, zero-API-key smoke tests.
- **Built-In Evaluation Harness (`eval/evaluate.py`):** Benchmarks chunking presets against a validated JSON test set (`eval/test_set.json`), reporting `Hit Rate@3`, `Hit Rate@5`, `MRR`, `Refusal Accuracy`, and average query latency in Markdown and JSON formats.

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

# Recommended for semantic neural embeddings:
pip install sentence-transformers
```

### 3. Try the CLI Immediately (No API Key Required)
Generate a 4-page sample handbook, build an index, inspect it, and run grounded queries:

```bash
python -m examples.create_sample_pdf

# Fast offline baseline (zero model downloads)
python -m src.app index --pdf examples/sample_handbook.pdf --embedder lexical --preset medium
python -m src.app info
python -m src.app ask "What is the refund window?"
python -m src.app ask "What is the recipe for Neapolitan pizza?" --json
python -m src.app chat
```

> **Semantic Search Tip:** Omit `--embedder lexical` (after installing `sentence-transformers`) to use `sentence-transformers/all-MiniLM-L6-v2` embeddings. The CLI records the chosen backend in `data/index/index_config.json` and reloads it automatically on subsequent queries.

### 4. Plug Into Any `LLMClient`
```python
from src.chunker import chunk_documents, get_chunk_config
from src.generator import CitationGenerator
from src.parser import extract_pdf_pages
from src.retriever import SentenceTransformerEmbedder, VectorStore

class MyLLMClient:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        # Call your preferred API or local model here
        raise NotImplementedError

pages = extract_pdf_pages("examples/sample_handbook.pdf")
chunks = chunk_documents(pages, config=get_chunk_config("medium"))

store = VectorStore(embedder=SentenceTransformerEmbedder())
store.add_chunks(chunks)

generator = CitationGenerator(llm_client=MyLLMClient(), strict_citations=True)
result = generator.ask(store, "What is the refund window?", top_k=5, min_score=0.35)
print(result.answer)
print([c.label for c in result.citations])
```

### 5. Run Retrieval Benchmarks
Edit `eval/test_set.json` to match your target PDFs (20-question template: 16 answerable and 4 out-of-scope refusal checks), then run:

```bash
python -m eval.evaluate \
  --pdf-dir ./docs \
  --test-set eval/test_set.json \
  --min-score 0.25 \
  --output eval/results.md \
  --json-output eval/results.json
```

### 6. Run the Test Suite
```bash
python -m unittest discover -s tests -v
```

## Project Layout

```text
doc-qa-citations/
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions: offline tests & CLI smoke check
├── src/
│   ├── parser.py             # Page-level PDF text & metadata extractor
│   ├── chunker.py            # Sliding-window text splitter with preset configs
│   ├── retriever.py          # Embedder protocol, cosine search, score gate & .npz persistence
│   ├── generator.py          # LLMClient protocol, prompt builder, citation gate & refusal logic
│   └── app.py                # CLI (index, info, ask, chat) + lexical/extractive offline adapters
├── eval/
│   ├── test_set.json         # 20-question labeled benchmark schema template
│   └── evaluate.py           # Hit Rate@k, MRR, refusal accuracy & CLI runner
├── examples/
│   └── create_sample_pdf.py  # Generates a 4-page handbook PDF for quickstart demos
├── tests/                    # Offline unit tests for parser, chunker, retriever, generator, eval & CLI
├── CHANGELOG.md
├── LICENSE
├── requirements.txt
└── README.md
```

## Benchmarks

Empirical retrieval and latency metrics across chunking presets (populate by running `python -m eval.evaluate` against your PDF corpus and `sentence-transformers` model):

| Preset | Window (Words) | Overlap | Chunks | Hit Rate@3 | Hit Rate@5 | MRR | Refusal Acc | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `small` | 300 | 50 | — | — | — | — | — | — |
| `medium` | 500 | 75 | — | — | — | — | — | — |
| `large` | 800 | 100 | — | — | — | — | — | — |

## Release & License

- **Changelog:** See [CHANGELOG.md](CHANGELOG.md) for release history starting at `v1.0.0`.
- **License:** Distributed under the [MIT License](LICENSE).