"""Evaluate document search against a labeled question set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from stumble.cleaner import Document, clean, load_documents
from stumble.engine import SearchEngine
from stumble.semantic import get_encoder

_STRATA = ("verbatim", "paraphrase", "colloquial", "impossible")
_ALL_QUESTIONS_LABEL = "All questions"
_ANSWERABLE_LABEL = "answerable"
_DETAIL_FIELDS = (
    "question_id",
    "stratum",
    "strategy",
    "expected_rank",
    "reciprocal_rank",
    "expected_score",
    "score_margin_to_next",
    "content_term_coverage",
    "top1_filename",
)


@dataclass(frozen=True)
class BenchmarkQuestion:
    """A query and the filenames considered relevant to it."""

    identifier: int
    query: str
    stratum: str
    expected_file: str | None
    also_acceptable: tuple[str, ...]


@dataclass(frozen=True)
class MetricSummary:
    """Aggregate ranking metrics for a set of benchmark questions."""

    accuracy_at_1: float
    accuracy_at_3: float
    mrr: float
    recall_at_3: float


class _SearchResult(Protocol):
    """The result fields required by the benchmark evaluator."""

    @property
    def filename(self) -> str:
        """Return the result filename."""
        ...

    @property
    def score(self) -> float:
        """Return the normalized relevance score."""
        ...


class _SearchEngine(Protocol):
    """The search interface required by the benchmark evaluator."""

    def search(self, query: str, top_k: int = 3) -> Sequence[_SearchResult]:
        """Return ranked results for a query."""
        ...

    @property
    def last_gate_eligible_count(self) -> int:
        """Return the number of documents admitted by the last lexical gate."""
        ...

    @property
    def last_gate_excluded_count(self) -> int:
        """Return the number of documents excluded by the last lexical gate."""
        ...


def load_questions(path: str | Path) -> list[BenchmarkQuestion]:
    """Load and validate benchmark questions from a JSON file."""
    questions, _ = _read_question_file(Path(path))
    return questions


def calculate_metrics(
    questions: Sequence[BenchmarkQuestion],
    engine: _SearchEngine,
    top_k: int = 3,
) -> dict[str, MetricSummary]:
    """Calculate overall and per-stratum accuracy, MRR, and recall."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    scored_questions = [
        (question, _calculate_question_metrics(question, engine, top_k))
        for question in questions
    ]
    summaries = {
        _ALL_QUESTIONS_LABEL: _average_metrics(
            [metrics for _, metrics in scored_questions]
        )
    }
    for stratum in _STRATA:
        summaries[stratum] = _average_metrics(
            [
                metrics
                for question, metrics in scored_questions
                if question.stratum == stratum
            ]
        )
    return summaries


def render_report(
    summaries: dict[str, MetricSummary],
    question_counts: dict[str, int] | None = None,
    configuration: str | None = None,
    *,
    question_set_file: str | None = None,
    question_set_sha256: str | None = None,
    strategy: str | None = None,
    corpus_document_count: int | None = None,
    run_date: str | None = None,
    gate_summary: str | None = None,
) -> str:
    """Render benchmark metric summaries as a Markdown table."""
    labels = (
        (_ANSWERABLE_LABEL, *_STRATA)
        if question_counts is not None
        else (_ALL_QUESTIONS_LABEL, *_STRATA)
    )
    header = "| Stratum |"
    if question_counts is not None:
        header += " questions |"
    header += " accuracy@1 | accuracy@3 | MRR | recall@3 |"
    lines = [f"Configuration: {configuration}"] if configuration else []
    if question_set_file is not None:
        lines.append(f"Question set: {question_set_file}")
    if question_set_sha256 is not None:
        lines.append(f"Question set SHA-256: {question_set_sha256}")
    if strategy is not None:
        lines.append(f"Strategy: {strategy}")
    if corpus_document_count is not None:
        lines.append(f"Corpus documents: {corpus_document_count}")
    if run_date is not None:
        lines.append(f"Run date: {run_date}")
    if gate_summary is not None:
        lines.append(gate_summary)
    if lines:
        lines.append("")
    lines.append(header)
    count_separator = " ---: |" if question_counts is not None else ""
    lines.append(f"| --- |{count_separator} ---: | ---: | ---: | ---: |")
    for label in labels:
        summary_label = _ALL_QUESTIONS_LABEL if label == _ANSWERABLE_LABEL else label
        summary = summaries[summary_label]
        line = f"| {label} |"
        if question_counts is not None:
            line += f" {question_counts[label]} |"
        lines.append(
            f"{line} {summary.accuracy_at_1:.3f} | "
            f"{summary.accuracy_at_3:.3f} | {summary.mrr:.3f} | "
            f"{summary.recall_at_3:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark CLI and write results.md."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        help="document directory (defaults to the corpus named in the questions file)",
    )
    parser.add_argument(
        "--questions",
        default="data/sample/test_questions.json",
        help="benchmark questions JSON file",
    )
    parser.add_argument(
        "--strategy",
        choices=("overlap", "bm25", "tfidf"),
        help="lexical ranking strategy (default: overlap)",
    )
    parser.add_argument(
        "--semantic",
        choices=("glove", "minilm"),
        default=None,
        help=(
            "semantic backend: glove, or minilm (downloads ~90MB once during "
            "setup; runs offline afterward and sends no query data off-device)"
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="minimum number of ranked results to evaluate per question",
    )
    expansion_group = parser.add_mutually_exclusive_group()
    expansion_group.add_argument(
        "--expand-synonyms",
        action="store_true",
        help="expand synonyms for lexical strategies only",
    )
    expansion_group.add_argument(
        "--no-synonyms",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    arguments = parser.parse_args(argv)
    if arguments.top_k < 1:
        parser.error("--top-k must be at least 1")
    if arguments.semantic is not None and arguments.strategy is not None:
        parser.error(
            f"choose either --strategy {arguments.strategy} or --semantic "
            f"{arguments.semantic}, not both"
        )
    question_path = Path(arguments.questions)
    try:
        questions, corpus_name = _read_question_file(question_path)
        corpus_path = _resolve_corpus_path(arguments.corpus, corpus_name, question_path)
        documents = load_documents(corpus_path)
        strategy = (
            "embedding"
            if arguments.semantic in {"glove", "minilm"}
            else arguments.strategy or "overlap"
        )
        expand_synonyms = arguments.expand_synonyms and not arguments.no_synonyms
        encoder = get_encoder() if arguments.semantic == "minilm" else None
        engine = SearchEngine(
            documents,
            strategy=strategy,
            expand_synonyms=expand_synonyms,
            encoder=encoder,
        )
        summaries, detail_rows, gate_counts = _calculate_metrics_and_details(
            questions, engine, arguments.top_k, documents, strategy
        )
        question_counts = {
            _ANSWERABLE_LABEL: len(questions),
            **{
                stratum: sum(question.stratum == stratum for question in questions)
                for stratum in _STRATA
            },
        }
        expansion_status = (
            "ignored"
            if arguments.semantic is not None
            else "on"
            if expand_synonyms
            else "off"
        )
        semantic_backend = (
            f"glove-{engine._embedding_dim}d"
            if arguments.semantic == "glove" and engine._embedding_dim is not None
            else arguments.semantic or "none"
        )
        configuration = (
            f"expansion={expansion_status} "
            f"semantic={semantic_backend} strategy={strategy}"
        )
        gate_summary = (
            f"Lexical gate: {gate_counts[0]} eligible document-query pairs; "
            f"{gate_counts[1]} excluded."
            if arguments.semantic is not None
            else None
        )
        report = render_report(
            summaries,
            question_counts,
            configuration,
            question_set_file=question_path.name,
            question_set_sha256=hashlib.sha256(question_path.read_bytes()).hexdigest(),
            strategy=strategy,
            corpus_document_count=len(documents),
            run_date=datetime.now(UTC).date().isoformat(),
            gate_summary=gate_summary,
        )
        Path("results.md").write_text(report, encoding="utf-8")
        _write_details(Path("results_detail.csv"), detail_rows)
    except (ImportError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(report, end="")
    return 0


def _read_question_file(
    path: Path,
) -> tuple[list[BenchmarkQuestion], str | None]:
    """Read question entries and the optional corpus path from JSON."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read questions file {path}: {error}") from error

    if not isinstance(data, dict):
        raise TypeError(f"Questions file must contain a JSON object: {path}")
    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list):
        raise TypeError(f"Questions file must contain a questions list: {path}")

    corpus_name = data.get("corpus")
    if corpus_name is not None and not isinstance(corpus_name, str):
        raise TypeError(f"Questions file corpus must be a string: {path}")

    questions: list[BenchmarkQuestion] = []
    for position, raw_question in enumerate(raw_questions, start=1):
        if not isinstance(raw_question, dict):
            raise TypeError(f"Question {position} in {path} must be a JSON object")
        identifier = raw_question.get("id", position)
        question_label = (
            f"question id {identifier}"
            if isinstance(identifier, int) and not isinstance(identifier, bool)
            else f"question at position {position}"
        )
        query = raw_question.get("query")
        stratum = raw_question.get("stratum")
        expected_file = raw_question.get("expected_file")
        acceptable = raw_question.get("also_acceptable", [])
        if not isinstance(identifier, int) or isinstance(identifier, bool):
            raise TypeError(f"Question {position} id must be an integer")
        if not isinstance(query, str) or not query:
            raise TypeError(f"Question {position} query must be a non-empty string")
        if not isinstance(stratum, str) or stratum not in _STRATA:
            field_status = "missing" if "stratum" not in raw_question else "invalid"
            raise ValueError(
                f"Questions file {path}: {question_label} has {field_status} "
                f"field 'stratum'; expected one of {', '.join(_STRATA)}"
            )
        if stratum == "impossible" and expected_file is None:
            validated_expected_file = None
        elif isinstance(expected_file, str) and expected_file:
            validated_expected_file = expected_file
        else:
            raise TypeError(
                f"Questions file {path}: {question_label} expected_file must be "
                "a non-empty string (or null for an impossible question)"
            )
        if not isinstance(acceptable, list) or not all(
            isinstance(filename, str) and filename for filename in acceptable
        ):
            raise TypeError(
                f"Question {position} also_acceptable must be a list of filenames"
            )
        questions.append(
            BenchmarkQuestion(
                identifier=identifier,
                query=query,
                stratum=stratum,
                expected_file=validated_expected_file,
                also_acceptable=tuple(acceptable),
            )
        )
    return questions, corpus_name


def _resolve_corpus_path(
    override: str | None, corpus_name: str | None, questions_path: Path
) -> Path:
    """Resolve the corpus override or path named in the questions file."""
    if override is not None:
        return Path(override)
    if corpus_name is None:
        raise ValueError(
            "Specify --corpus or include a corpus path in the questions file"
        )

    corpus_path = Path(corpus_name)
    if corpus_path.exists():
        return corpus_path
    relative_to_questions = questions_path.parent / corpus_path
    if relative_to_questions.exists():
        return relative_to_questions
    raise FileNotFoundError(
        f"Corpus directory does not exist: {corpus_path} "
        f"(also checked {relative_to_questions})"
    )


def _calculate_question_metrics(
    question: BenchmarkQuestion, engine: _SearchEngine, top_k: int
) -> MetricSummary:
    """Compute the four benchmark metrics for one question."""
    requested_results = max(3, top_k)
    results = engine.search(question.query, top_k=requested_results)
    return _metrics_for_results(question, results)


def _metrics_for_results(
    question: BenchmarkQuestion, results: Sequence[_SearchResult]
) -> MetricSummary:
    """Compute the four benchmark metrics from an existing ranked result list."""
    relevant = {question.expected_file, *question.also_acceptable}
    filenames = [result.filename for result in results]
    top_three = filenames[:3]
    reciprocal_rank = 0.0
    for rank, filename in enumerate(filenames, start=1):
        if filename in relevant:
            reciprocal_rank = 1.0 / rank
            break
    return MetricSummary(
        accuracy_at_1=float(bool(filenames and filenames[0] in relevant)),
        accuracy_at_3=float(bool(relevant.intersection(top_three))),
        mrr=reciprocal_rank,
        recall_at_3=len(relevant.intersection(top_three)) / len(relevant),
    )


def _calculate_metrics_and_details(
    questions: Sequence[BenchmarkQuestion],
    engine: _SearchEngine,
    top_k: int,
    documents: Sequence[Document],
    strategy: str,
) -> tuple[
    dict[str, MetricSummary],
    list[dict[str, str | int]],
    tuple[int, int],
]:
    """Evaluate each question once and return aggregate metrics and evidence rows."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    content_vocabulary = {
        term for document in documents for term in clean(document.text)
    }
    scored_questions: list[tuple[BenchmarkQuestion, MetricSummary]] = []
    detail_rows: list[dict[str, str | int]] = []
    gate_eligible = 0
    gate_excluded = 0
    requested_results = max(3, top_k)
    for question in questions:
        results = engine.search(question.query, top_k=requested_results)
        gate_eligible += engine.last_gate_eligible_count
        gate_excluded += engine.last_gate_excluded_count
        scored_questions.append((question, _metrics_for_results(question, results)))
        detail_rows.append(_detail_row(question, results, content_vocabulary, strategy))
    summaries = _summarize_questions(scored_questions)
    return summaries, detail_rows, (gate_eligible, gate_excluded)


def _summarize_questions(
    scored_questions: Sequence[tuple[BenchmarkQuestion, MetricSummary]],
) -> dict[str, MetricSummary]:
    """Average aggregate and per-stratum metrics."""
    summaries = {
        _ALL_QUESTIONS_LABEL: _average_metrics(
            [metrics for _, metrics in scored_questions]
        )
    }
    for stratum in _STRATA:
        summaries[stratum] = _average_metrics(
            [
                metrics
                for question, metrics in scored_questions
                if question.stratum == stratum
            ]
        )
    return summaries


def _detail_row(
    question: BenchmarkQuestion,
    results: Sequence[_SearchResult],
    content_vocabulary: set[str],
    strategy: str,
) -> dict[str, str | int]:
    """Build deterministic evidence for one question's ranked results."""
    filenames = [result.filename for result in results]
    query_terms = clean(question.query)
    rank: int | str = "n/a"
    reciprocal_rank = 0.0
    expected_score = "n/a"
    score_margin = "n/a"

    if question.stratum != "impossible" and question.expected_file is not None:
        try:
            expected_index = filenames.index(question.expected_file)
        except ValueError:
            pass
        else:
            rank = expected_index + 1
            reciprocal_rank = 1.0 / rank
            expected_score = f"{results[expected_index].score:.6f}"
            if expected_index + 1 < len(results):
                score_margin = f"{results[expected_index].score - results[expected_index + 1].score:.6f}"

    resolved_count = sum(term in content_vocabulary for term in query_terms)
    return {
        "question_id": question.identifier,
        "stratum": question.stratum,
        "strategy": strategy,
        "expected_rank": rank,
        "reciprocal_rank": f"{reciprocal_rank:.6f}",
        "expected_score": expected_score,
        "score_margin_to_next": score_margin,
        "content_term_coverage": f"{resolved_count}/{len(query_terms)}",
        "top1_filename": filenames[0] if filenames else "n/a",
    }


def _write_details(path: Path, rows: Sequence[dict[str, str | int]]) -> None:
    """Write per-question evidence as stable UTF-8 CSV."""
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=_DETAIL_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _average_metrics(metrics: Sequence[MetricSummary]) -> MetricSummary:
    """Average per-question metric values, returning zero for an empty group."""
    if not metrics:
        return MetricSummary(0.0, 0.0, 0.0, 0.0)

    question_count = len(metrics)
    return MetricSummary(
        accuracy_at_1=sum(item.accuracy_at_1 for item in metrics) / question_count,
        accuracy_at_3=sum(item.accuracy_at_3 for item in metrics) / question_count,
        mrr=sum(item.mrr for item in metrics) / question_count,
        recall_at_3=sum(item.recall_at_3 for item in metrics) / question_count,
    )


if __name__ == "__main__":
    raise SystemExit(main())
