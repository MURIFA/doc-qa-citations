from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from src.chunker import CHUNKING_PRESETS, chunk_documents, get_chunk_config
from src.parser import PageDocument, extract_pdf_pages
from src.retriever import Embedder, SentenceTransformerEmbedder, VectorStore


@dataclass(frozen=True)
class EvalCase:
    """A single labeled benchmark query with expected source attribution."""

    id: str
    question: str
    answerable: bool
    expected_source: str | None
    expected_pages: tuple[int, ...]
    expected_answer: str


@dataclass(frozen=True)
class CaseResult:
    """Per-query evaluation outcome produced by a retriever run."""

    case_id: str
    answerable: bool
    hit_at_3: bool | None
    hit_at_5: bool | None
    first_hit_rank: int | None
    reciprocal_rank: float | None
    refusal_correct: bool | None
    top_score: float | None
    latency_ms: float


@dataclass(frozen=True)
class PresetReport:
    """Aggregated retrieval and latency metrics for one chunking preset."""

    preset: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    hit_rate_at_3: float | None
    hit_rate_at_5: float | None
    mrr: float | None
    refusal_accuracy: float | None
    avg_latency_ms: float
    case_results: list[CaseResult]


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load and validate benchmark cases from a JSON array file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Evaluation test set not found: {file_path}")

    raw_data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list) or not raw_data:
        raise ValueError("Evaluation test set must be a non-empty JSON array.")

    seen_ids: set[str] = set()
    cases: list[EvalCase] = []

    for index, entry in enumerate(raw_data):
        if not isinstance(entry, dict):
            raise ValueError(f"Entry at index {index} must be a JSON object.")

        case_id = entry.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Entry at index {index} requires a non-empty string 'id'.")
        case_id = case_id.strip()
        if case_id in seen_ids:
            raise ValueError(f"Duplicate evaluation case id: '{case_id}'.")
        seen_ids.add(case_id)

        question = entry.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Case '{case_id}' requires a non-empty string 'question'.")

        answerable = entry.get("answerable")
        if not isinstance(answerable, bool):
            raise ValueError(f"Case '{case_id}' requires boolean field 'answerable'.")

        expected_answer = entry.get("expected_answer", "")
        if not isinstance(expected_answer, str):
            raise ValueError(f"Case '{case_id}' field 'expected_answer' must be a string.")

        raw_source = entry.get("expected_source")
        raw_pages = entry.get("expected_pages", [])
        if not isinstance(raw_pages, list) or not all(
            _is_positive_int(p) for p in raw_pages
        ):
            raise ValueError(
                f"Case '{case_id}' field 'expected_pages' must be a list of positive integers."
            )

        if answerable:
            if not isinstance(raw_source, str) or not raw_source.strip():
                raise ValueError(
                    f"Answerable case '{case_id}' requires a non-empty 'expected_source'."
                )
            if not raw_pages:
                raise ValueError(
                    f"Answerable case '{case_id}' requires at least one page in 'expected_pages'."
                )
            expected_source: str | None = raw_source.strip()
            expected_pages = tuple(raw_pages)
        else:
            if raw_source is not None and not isinstance(raw_source, str):
                raise ValueError(
                    f"Unanswerable case '{case_id}' field 'expected_source' must be a string or null."
                )
            expected_source = raw_source.strip() if isinstance(raw_source, str) else None
            expected_pages = tuple(raw_pages)

        cases.append(
            EvalCase(
                id=case_id,
                question=question.strip(),
                answerable=answerable,
                expected_source=expected_source,
                expected_pages=expected_pages,
                expected_answer=expected_answer.strip(),
            )
        )

    return cases


def load_pages_from_paths(
    pdf_files: Sequence[str | Path] = (),
    pdf_dir: str | Path | None = None,
) -> list[PageDocument]:
    """Collect and parse pages from explicit PDF paths and/or a directory."""
    resolved_files: list[Path] = []
    seen: set[Path] = set()

    for raw_path in pdf_files:
        path = Path(raw_path).resolve()
        if path not in seen:
            seen.add(path)
            resolved_files.append(path)

    if pdf_dir is not None:
        directory = Path(pdf_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"PDF directory not found: {directory}")
        for pdf_path in sorted(directory.glob("*.pdf")):
            resolved = pdf_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                resolved_files.append(resolved)

    if not resolved_files:
        raise ValueError("No PDF files provided. Pass --pdf or --pdf-dir containing PDFs.")

    pages: list[PageDocument] = []
    for path in resolved_files:
        pages.extend(extract_pdf_pages(path))
    return pages


def evaluate_retriever(
    store: VectorStore,
    cases: Sequence[EvalCase],
    *,
    preset: str = "custom",
    chunk_size: int = 0,
    chunk_overlap: int = 0,
    top_k: int = 5,
    min_score: float = 0.25,
) -> PresetReport:
    """Measure Hit Rate@3, Hit Rate@5, MRR, refusal accuracy, and latency on a VectorStore."""
    if not cases:
        raise ValueError("cases must not be empty.")
    if top_k < 5:
        raise ValueError("top_k must be at least 5 to evaluate Hit Rate@3 and Hit Rate@5.")

    case_results: list[CaseResult] = []
    answerable_hits_3 = 0
    answerable_hits_5 = 0
    answerable_rr_sum = 0.0
    answerable_count = 0
    refusal_correct_count = 0
    unanswerable_count = 0
    latency_sum = 0.0

    for case in cases:
        outcome = store.search(query=case.question, top_k=top_k, min_score=min_score)
        latency_sum += outcome.latency_ms

        if case.answerable:
            answerable_count += 1
            targets = {
                (case.expected_source, page) for page in case.expected_pages
            }
            first_hit_rank: int | None = None
            for rank, item in enumerate(outcome.results[:5], start=1):
                key = (item.chunk.source_file, item.chunk.page_number)
                if key in targets:
                    first_hit_rank = rank
                    break

            hit_at_3 = first_hit_rank is not None and first_hit_rank <= 3
            hit_at_5 = first_hit_rank is not None and first_hit_rank <= 5
            reciprocal_rank = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

            if hit_at_3:
                answerable_hits_3 += 1
            if hit_at_5:
                answerable_hits_5 += 1
            answerable_rr_sum += reciprocal_rank

            case_results.append(
                CaseResult(
                    case_id=case.id,
                    answerable=True,
                    hit_at_3=hit_at_3,
                    hit_at_5=hit_at_5,
                    first_hit_rank=first_hit_rank,
                    reciprocal_rank=round(reciprocal_rank, 4),
                    refusal_correct=None,
                    top_score=outcome.top_score,
                    latency_ms=outcome.latency_ms,
                )
            )
        else:
            unanswerable_count += 1
            refused = not outcome.has_sufficient_evidence
            if refused:
                refusal_correct_count += 1

            case_results.append(
                CaseResult(
                    case_id=case.id,
                    answerable=False,
                    hit_at_3=None,
                    hit_at_5=None,
                    first_hit_rank=None,
                    reciprocal_rank=None,
                    refusal_correct=refused,
                    top_score=outcome.top_score,
                    latency_ms=outcome.latency_ms,
                )
            )

    hit_rate_3 = (
        round(answerable_hits_3 / answerable_count, 4)
        if answerable_count > 0
        else None
    )
    hit_rate_5 = (
        round(answerable_hits_5 / answerable_count, 4)
        if answerable_count > 0
        else None
    )
    mrr = (
        round(answerable_rr_sum / answerable_count, 4)
        if answerable_count > 0
        else None
    )
    refusal_acc = (
        round(refusal_correct_count / unanswerable_count, 4)
        if unanswerable_count > 0
        else None
    )

    return PresetReport(
        preset=preset,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_count=len(store),
        total_cases=len(cases),
        answerable_cases=answerable_count,
        unanswerable_cases=unanswerable_count,
        hit_rate_at_3=hit_rate_3,
        hit_rate_at_5=hit_rate_5,
        mrr=mrr,
        refusal_accuracy=refusal_acc,
        avg_latency_ms=round(latency_sum / len(cases), 3),
        case_results=case_results,
    )


def compare_chunk_presets(
    pages: list[PageDocument],
    cases: Sequence[EvalCase],
    embedder: Embedder,
    *,
    presets: Sequence[str] | None = None,
    top_k: int = 5,
    min_score: float = 0.25,
) -> list[PresetReport]:
    """Benchmark multiple chunking presets on the same pages and evaluation suite."""
    selected = list(presets) if presets is not None else list(CHUNKING_PRESETS.keys())
    if not selected:
        raise ValueError("presets must not be empty.")

    reports: list[PresetReport] = []
    for preset_name in selected:
        config = get_chunk_config(preset_name)
        chunks = chunk_documents(pages, config=config)
        store = VectorStore(embedder=embedder)
        store.add_chunks(chunks)
        reports.append(
            evaluate_retriever(
                store=store,
                cases=cases,
                preset=preset_name.strip().lower(),
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                top_k=top_k,
                min_score=min_score,
            )
        )
    return reports


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _fmt_float(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def format_markdown_table(reports: Sequence[PresetReport]) -> str:
    """Render preset evaluation reports as a GitHub-flavored Markdown table."""
    lines = [
        "| Preset | Window (Words) | Overlap | Chunks | Hit Rate@3 | Hit Rate@5 | MRR | Refusal Acc | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for report in reports:
        lines.append(
            f"| `{report.preset}` | {report.chunk_size} | {report.chunk_overlap} | "
            f"{report.chunk_count} | {_fmt_pct(report.hit_rate_at_3)} | "
            f"{_fmt_pct(report.hit_rate_at_5)} | {_fmt_float(report.mrr, 4)} | "
            f"{_fmt_pct(report.refusal_accuracy)} | {report.avg_latency_ms:.3f} |"
        )
    return "\n".join(lines)


def serialize_reports(
    reports: Sequence[PresetReport],
    *,
    min_score: float,
    top_k: int,
) -> dict[str, Any]:
    """Convert evaluation reports into a JSON-serializable payload."""
    return {
        "min_score": min_score,
        "top_k": top_k,
        "presets": [asdict(report) for report in reports],
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark DocCite chunking presets on a labeled JSON test suite."
    )
    parser.add_argument(
        "--pdf",
        action="append",
        default=[],
        help="Path to a PDF file to index (may be passed multiple times).",
    )
    parser.add_argument(
        "--pdf-dir",
        default=None,
        help="Directory containing PDF files to index.",
    )
    parser.add_argument(
        "--test-set",
        default="eval/test_set.json",
        help="Path to the labeled JSON evaluation set (default: eval/test_set.json).",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=list(CHUNKING_PRESETS.keys()),
        help="Chunking presets to benchmark (default: small medium large).",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Local sentence-transformers model name.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per query (minimum: 5).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.25,
        help="Minimum cosine similarity score required to accept a match.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional file path to write the Markdown benchmark table.",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="Optional file path to write detailed JSON results.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    pages = load_pages_from_paths(pdf_files=args.pdf, pdf_dir=args.pdf_dir)
    cases = load_eval_cases(args.test_set)
    embedder = SentenceTransformerEmbedder(model_name=args.model)

    reports = compare_chunk_presets(
        pages=pages,
        cases=cases,
        embedder=embedder,
        presets=args.presets,
        top_k=args.top_k,
        min_score=args.min_score,
    )
    table = format_markdown_table(reports)
    print(table)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(table + "\n", encoding="utf-8")

    if args.json_output:
        json_path = Path(args.json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = serialize_reports(
            reports,
            min_score=args.min_score,
            top_k=args.top_k,
        )
        json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())