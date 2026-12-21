from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

from src.chunker import CHUNKING_PRESETS, chunk_documents, get_chunk_config
from src.generator import CitationGenerator, GenerationResult, REFUSAL_MESSAGE
from src.parser import PageDocument, extract_pdf_pages
from src.retriever import Embedder, SentenceTransformerEmbedder, VectorStore

DEFAULT_INDEX_DIR = "data/index"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_CONFIG_FILE = "index_config.json"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONTEXT_BLOCK_RE = re.compile(
    r"Source\s+\d+:\s*\[([^\[\],]+),\s*p\.\s*(\d+)\]\s*\(score=[0-9.eE+-]+\)\n(.*?)(?=\n\nSource\s+\d+:|\n\nQuestion:|\Z)",
    re.DOTALL,
)
_QUESTION_RE = re.compile(r"\n\nQuestion:\s*(.*?)\n\nAnswer using only", re.DOTALL)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)


def _stem_token(token: str) -> str:
    if len(token) >= 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_tokens(text: str) -> list[str]:
    raw = _TOKEN_RE.findall(text.lower())
    filtered = [_stem_token(tok) for tok in raw if tok not in _STOPWORDS]
    if filtered:
        return filtered
    return [_stem_token(tok) for tok in raw]


def _stable_bucket(token: str, dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % dim


class LexicalHashEmbedder:
    """Deterministic local feature-hashing baseline requiring zero model downloads."""

    def __init__(self, dim: int = 2048) -> None:
        if dim <= 0:
            raise ValueError("dim must be greater than 0.")
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("texts must not be empty.")

        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _content_tokens(text)
            if not tokens:
                bucket = _stable_bucket(text.strip() or "empty", self.dim)
                matrix[row_idx, bucket] = 1.0
                continue

            for token in tokens:
                bucket = _stable_bucket(token, self.dim)
                matrix[row_idx, bucket] += 1.0

            np.log1p(matrix[row_idx], out=matrix[row_idx])
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm

        return matrix


class ExtractiveLLMClient:
    """Zero-API-key extractive responder that quotes top matching sentences with citations."""

    def __init__(self, max_sentences: int = 2) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be greater than 0.")
        self.max_sentences = max_sentences

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        question_match = _QUESTION_RE.search(user_prompt)
        if not question_match:
            return REFUSAL_MESSAGE

        query_tokens = set(_content_tokens(question_match.group(1)))
        if not query_tokens:
            return REFUSAL_MESSAGE

        scored_sentences: list[tuple[float, str, str, int]] = []
        seen_normalized: set[str] = set()

        for block_index, match in enumerate(_CONTEXT_BLOCK_RE.finditer(user_prompt)):
            source_file = match.group(1).strip()
            page_number = int(match.group(2))
            passage = match.group(3).strip()

            for sentence in _SENTENCE_SPLIT_RE.split(passage):
                cleaned = " ".join(sentence.split())
                if not cleaned:
                    continue
                norm_key = cleaned.lower()
                if norm_key in seen_normalized:
                    continue
                sent_tokens = set(_content_tokens(cleaned))
                overlap = len(query_tokens & sent_tokens)
                if overlap == 0:
                    continue
                seen_normalized.add(norm_key)
                rank_score = (overlap / len(query_tokens)) - (block_index * 0.01)
                scored_sentences.append((rank_score, cleaned, source_file, page_number))

        if not scored_sentences:
            return REFUSAL_MESSAGE

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        selected = scored_sentences[: self.max_sentences]
        return " ".join(
            f"{sentence} [{source_file}, p. {page_number}]"
            for _, sentence, source_file, page_number in selected
        )


def _collect_pdf_pages(
    pdf_files: Sequence[str | Path] = (),
    pdf_dir: str | Path | None = None,
) -> list[PageDocument]:
    resolved: list[Path] = []
    seen: set[Path] = set()

    for raw_path in pdf_files:
        path = Path(raw_path).resolve()
        if path not in seen:
            seen.add(path)
            resolved.append(path)

    if pdf_dir is not None:
        directory = Path(pdf_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"PDF directory not found: {directory}")
        for pdf_path in sorted(directory.glob("*.pdf")):
            path = pdf_path.resolve()
            if path not in seen:
                seen.add(path)
                resolved.append(path)

    if not resolved:
        raise ValueError("No PDF files provided. Pass --pdf or --pdf-dir.")

    pages: list[PageDocument] = []
    for path in resolved:
        pages.extend(extract_pdf_pages(path))
    return pages


def _build_embedder(backend: str, model_name: str) -> Embedder:
    key = backend.strip().lower()
    if key == "lexical":
        return LexicalHashEmbedder()
    if key == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name=model_name)
    raise ValueError(
        f"Unsupported embedder '{backend}'. Choose 'sentence-transformers' or 'lexical'."
    )


def _default_min_score(embedder_backend: str) -> float:
    return 0.20 if embedder_backend == "lexical" else 0.25


def index_documents(
    *,
    pdf_files: Sequence[str | Path] = (),
    pdf_dir: str | Path | None = None,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    preset: str = "medium",
    embedder_backend: str = "sentence-transformers",
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Extract PDF pages, chunk them, build a VectorStore, and persist index artifacts."""
    pages = _collect_pdf_pages(pdf_files=pdf_files, pdf_dir=pdf_dir)
    if not pages:
        raise ValueError("No extractable text found in the provided PDF files.")

    config = get_chunk_config(preset)
    chunks = chunk_documents(pages, config=config)
    embedder = _build_embedder(embedder_backend, model_name)

    store = VectorStore(embedder=embedder)
    store.add_chunks(chunks)
    saved_dir = store.save(index_dir)

    index_meta = {
        "embedder": embedder_backend.strip().lower(),
        "model": model_name if embedder_backend.strip().lower() == "sentence-transformers" else None,
        "preset": preset.strip().lower(),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "dimension": store.dimension,
        "page_count": len(pages),
        "chunk_count": len(store),
        "sources": sorted({page.source_file for page in pages}),
        "index_dir": str(saved_dir),
    }
    (saved_dir / INDEX_CONFIG_FILE).write_text(
        json.dumps(index_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return index_meta


def _read_index_config(index_dir: Path) -> dict[str, Any]:
    config_path = index_dir / INDEX_CONFIG_FILE
    if not config_path.is_file():
        return {}
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_store_with_config(
    index_dir: str | Path,
    *,
    embedder_override: str | None = None,
    model_override: str | None = None,
) -> tuple[VectorStore, dict[str, Any]]:
    """Load a persisted VectorStore matching its saved embedder configuration."""
    directory = Path(index_dir)
    saved_config = _read_index_config(directory)

    embedder_backend = (
        embedder_override
        or saved_config.get("embedder")
        or "sentence-transformers"
    )
    model_name = model_override or saved_config.get("model") or DEFAULT_MODEL
    embedder = _build_embedder(embedder_backend, model_name)
    store = VectorStore.load(directory, embedder=embedder)

    resolved = dict(saved_config)
    resolved["embedder"] = embedder_backend.strip().lower()
    resolved["model"] = (
        model_name if resolved["embedder"] == "sentence-transformers" else None
    )
    return store, resolved


def inspect_index(index_dir: str | Path = DEFAULT_INDEX_DIR) -> dict[str, Any]:
    """Read summary metadata from a persisted DocCite index directory."""
    directory = Path(index_dir)
    metadata_path = directory / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Index metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    chunks = metadata.get("chunks", [])
    sources = sorted({entry["source_file"] for entry in chunks if "source_file" in entry})
    config = _read_index_config(directory)

    return {
        "index_dir": str(directory),
        "chunk_count": metadata.get("count", len(chunks)),
        "dimension": metadata.get("dimension"),
        "sources": sources,
        "embedder": config.get("embedder", "unknown"),
        "model": config.get("model"),
        "preset": config.get("preset", "unknown"),
        "chunk_size": config.get("chunk_size"),
        "chunk_overlap": config.get("chunk_overlap"),
    }


def _result_to_dict(result: GenerationResult, *, embedder: str) -> dict[str, Any]:
    return {
        "query": result.query,
        "answer": result.answer,
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "citations": [
            {
                **asdict(citation),
                "label": citation.label,
            }
            for citation in result.citations
        ],
        "unverified_citations": [
            {"source_file": src, "page_number": page}
            for src, page in result.unverified_citations
        ],
        "latency_ms": {
            "retrieval": result.retrieval_latency_ms,
            "generation": result.generation_latency_ms,
            "total": result.total_latency_ms,
        },
        "mode": {
            "embedder": embedder,
            "generator": "extractive",
        },
    }


def _format_answer_text(result: GenerationResult) -> str:
    lines = [result.answer]
    if result.citations:
        labels = ", ".join(citation.label for citation in result.citations)
        lines.append(f"Sources: {labels}")
    elif result.refused and result.refusal_reason:
        lines.append(f"Refusal reason: {result.refusal_reason}")
    lines.append(
        f"Latency: {result.total_latency_ms:.3f} ms "
        f"(retrieval={result.retrieval_latency_ms:.3f} ms, "
        f"generation={result.generation_latency_ms:.3f} ms)"
    )
    return "\n".join(lines)


def _run_chat_loop(
    *,
    store: VectorStore,
    generator: CitationGenerator,
    top_k: int,
    min_score: float,
    embedder_backend: str,
) -> int:
    print(
        f"DocCite interactive shell ({len(store)} chunks, embedder={embedder_backend}, "
        f"min_score={min_score}). Type 'exit' or 'quit' to stop."
    )
    while True:
        try:
            raw_query = input("doccite> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not raw_query:
            continue
        if raw_query.lower() in {"exit", "quit"}:
            return 0

        result = generator.ask(store, raw_query, top_k=top_k, min_score=min_score)
        print(_format_answer_text(result))
        print()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="doccite",
        description="DocCite CLI: index PDFs and run citation-grounded Q&A locally.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Extract, chunk, and index PDF files.")
    index_parser.add_argument("--pdf", action="append", default=[], help="PDF path (repeatable).")
    index_parser.add_argument("--pdf-dir", default=None, help="Directory containing PDF files.")
    index_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="Output index directory.")
    index_parser.add_argument(
        "--preset",
        choices=sorted(CHUNKING_PRESETS.keys()),
        default="medium",
        help="Chunking preset size (default: medium).",
    )
    index_parser.add_argument(
        "--embedder",
        choices=("sentence-transformers", "lexical"),
        default="sentence-transformers",
        help="Embedding backend ('lexical' runs offline with zero model downloads).",
    )
    index_parser.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model name.")
    index_parser.add_argument("--json", action="store_true", help="Output summary as JSON.")

    ask_parser = subparsers.add_parser("ask", help="Query a saved DocCite index.")
    ask_parser.add_argument("question", help="Question to answer from indexed documents.")
    ask_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="Saved index directory.")
    ask_parser.add_argument(
        "--embedder",
        choices=("sentence-transformers", "lexical"),
        default=None,
        help="Override embedder backend recorded in index_config.json.",
    )
    ask_parser.add_argument("--model", default=None, help="Override sentence-transformers model name.")
    ask_parser.add_argument("--top-k", type=int, default=5, help="Maximum chunks to retrieve.")
    ask_parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Cosine similarity threshold (default: 0.20 lexical, 0.25 dense).",
    )
    ask_parser.add_argument(
        "--non-strict",
        action="store_true",
        help="Disable strict citation refusal checks.",
    )
    ask_parser.add_argument("--json", action="store_true", help="Output structured JSON.")

    chat_parser = subparsers.add_parser("chat", help="Start an interactive Q&A shell.")
    chat_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="Saved index directory.")
    chat_parser.add_argument(
        "--embedder",
        choices=("sentence-transformers", "lexical"),
        default=None,
        help="Override embedder backend recorded in index_config.json.",
    )
    chat_parser.add_argument("--model", default=None, help="Override sentence-transformers model name.")
    chat_parser.add_argument("--top-k", type=int, default=5, help="Maximum chunks to retrieve.")
    chat_parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Cosine similarity threshold (default: 0.20 lexical, 0.25 dense).",
    )
    chat_parser.add_argument(
        "--non-strict",
        action="store_true",
        help="Disable strict citation refusal checks.",
    )

    info_parser = subparsers.add_parser("info", help="Inspect a saved index directory.")
    info_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="Saved index directory.")
    info_parser.add_argument("--json", action="store_true", help="Output metadata as JSON.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "index":
            summary = index_documents(
                pdf_files=args.pdf,
                pdf_dir=args.pdf_dir,
                index_dir=args.index_dir,
                preset=args.preset,
                embedder_backend=args.embedder,
                model_name=args.model,
            )
            if args.json:
                print(json.dumps(summary, indent=2, ensure_ascii=False))
            else:
                print(
                    f"Indexed {summary['page_count']} page(s) into {summary['chunk_count']} chunk(s) "
                    f"(dim={summary['dimension']}, preset={summary['preset']}, "
                    f"embedder={summary['embedder']}) -> {summary['index_dir']}"
                )
            return 0

        if args.command == "info":
            details = inspect_index(args.index_dir)
            if args.json:
                print(json.dumps(details, indent=2, ensure_ascii=False))
            else:
                sources_label = ", ".join(details["sources"]) or "none"
                print(f"Index directory: {details['index_dir']}")
                print(f"Chunks: {details['chunk_count']} (dim={details['dimension']})")
                print(f"Embedder: {details['embedder']}")
                print(f"Preset: {details['preset']}")
                print(f"Sources: {sources_label}")
            return 0

        if args.command in {"ask", "chat"}:
            store, config = load_store_with_config(
                args.index_dir,
                embedder_override=args.embedder,
                model_override=args.model,
            )
            min_score = (
                args.min_score
                if args.min_score is not None
                else _default_min_score(config["embedder"])
            )
            generator = CitationGenerator(
                llm_client=ExtractiveLLMClient(),
                strict_citations=not args.non_strict,
            )

            if args.command == "ask":
                result = generator.ask(
                    store=store,
                    query=args.question,
                    top_k=args.top_k,
                    min_score=min_score,
                )
                if args.json:
                    print(
                        json.dumps(
                            _result_to_dict(result, embedder=config["embedder"]),
                            indent=2,
                            ensure_ascii=False,
                        )
                    )
                else:
                    print(_format_answer_text(result))
                return 0

            return _run_chat_loop(
                store=store,
                generator=generator,
                top_k=args.top_k,
                min_score=min_score,
                embedder_backend=config["embedder"],
            )

    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())