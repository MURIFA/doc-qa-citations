from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path

from src.chunker import CHUNKING_PRESETS, chunk_documents, get_chunk_config
from src.parser import PageDocument
from src.retriever import Embedder, VectorStore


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