# Changelog

All notable changes to **DocCite** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-22

### Added
- **Page-level PDF parser (`src/parser.py`):** Extracts text via `PyMuPDF` with exact filenames and 1-indexed page numbers while skipping blank pages without shifting page indices.
- **Sliding-window chunker (`src/chunker.py`):** Adds `ChunkConfig` validation, overlapping word-based presets (`small`: 300/50, `medium`: 500/75, `large`: 800/100), and parent page metadata inheritance.
- **Threshold-gated vector store (`src/retriever.py`):** Implements the `Embedder` protocol, lazy-loaded `SentenceTransformerEmbedder`, exact L2-normalized cosine similarity search (`numpy`), `min_score` gating, query latency tracking, and pickle-free `.npz` + `metadata.json` persistence (`allow_pickle=False`).
- **Citation-enforced generator (`src/generator.py`):** Implements the `LLMClient` protocol, strict context prompts, pre- and post-generation refusal checks (`"I don't know."`), inline `[filename, p. X]` regex verification, strict vs. non-strict citation modes, latency breakdowns, and the end-to-end `ask()` helper.
- **Evaluation harness (`eval/evaluate.py`, `eval/test_set.json`):** Validates a 20-question benchmark schema (16 answerable, 4 out-of-scope) and measures `Hit Rate@3`, `Hit Rate@5`, `MRR`, `Refusal Accuracy`, and average latency with Markdown and JSON export.
- **CLI & quickstart sample (`src/app.py`, `examples/create_sample_pdf.py`):** Adds `index`, `info`, `ask`, and interactive `chat` commands with `--json` output, automatic `index_config.json` matching, deterministic `blake2b` lexical hashing (`--embedder lexical`), an extractive responder, and a 4-page sample PDF generator.
- **Offline test suite & CI (`tests/`, `.github/workflows/ci.yml`):** Adds offline `unittest` coverage for every module and automated GitHub Actions verification across Python 3.11 and 3.12 with least-privilege `contents: read` permissions.